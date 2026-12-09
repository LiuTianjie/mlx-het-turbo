"""Resident multi-model engine with safe unloading, warm-up Ready state, and telemetry."""

from __future__ import annotations

import atexit
import base64
import concurrent.futures
import gc
import io
import json
import secrets
import shutil
import sys
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, TypeVar

from PIL import Image

from mlx_het_turbo.adapters import ADAPTER_REGISTRY, MODEL_SPECS, BaseImageAdapter, GenerationResult
from mlx_het_turbo.adapters.base import resolve_model_dir
from mlx_het_turbo.adapters.minimax_h3_turbo import is_minimax_h3_model_ready
from mlx_het_turbo.core.video_het import MINIMAX_H3_SPEC, select_video_het_policy
from mlx_het_turbo.optimizations.ane_het import get_hardware_info
from mlx_het_turbo.optimizations.memory import configure_metal_memory, release_memory
from mlx_het_turbo.optimizations.qwen21_ane_ffn import is_ane_cache_ready
from mlx_het_turbo.optimizations.ssd_flash import evict_os_page_cache
from mlx_het_turbo.optimizations.zimage_ane import is_zimage_ane_cache_ready

_T = TypeVar("_T")


class ResidentEngine:
    """Thread-safe resident inference manager.

    Keeps exactly one model resident in unified memory at a time. Switching models cleanly
    unloads the active adapter, clears the Metal allocator pool, loads the requested adapter,
    and executes a prompt-independent warm-up before transitioning back to `ready`.
    """

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.models_root = project_root / "models"
        self.outputs_root = project_root / "outputs"
        self.outputs_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        # Pin ALL MLX/Metal/ANE operations (load, warmup, generate, unload) to ONE dedicated
        # OS worker thread so mx.compile() thread-local streams never collide across FastAPI
        # threadpool workers (`RuntimeError: There is no Stream(cpu, 1) in current thread`).
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-engine")
        self._worker_tid: int | None = None
        self._run_on_worker(self._init_worker_thread)

        self._adapter: BaseImageAdapter | None = None
        self._active_model_id: str | None = None
        self._state: str = "idle"  # idle | loading | warming | ready | generating | error
        self._status_detail: str = "Engine online — select a model to load"
        self._progress: dict[str, Any] = {"step": 0, "total": 0, "stage": "", "percent": 0}
        self._op_started_at: float | None = None
        self._warmup_s: float | None = None
        self._last_error: str | None = None
        self._last_traceback: str | None = None
        self._closed: bool = False
        self.hardware = get_hardware_info()
        atexit.register(self.shutdown)

    def _init_worker_thread(self) -> None:
        self._worker_tid = threading.get_ident()
        configure_metal_memory()

    def _run_on_worker(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        if self._worker_tid is not None and threading.get_ident() == self._worker_tid:
            return fn(*args, **kwargs)
        return self._executor.submit(fn, *args, **kwargs).result()

    def _is_minimax_ane_ready(self) -> bool:
        h3_dir = self.models_root / "MiniMax-H3-int8"
        if not h3_dir.is_dir():
            return False
        for cdir in h3_dir.glob("MiniMax-H3-ane-int8*"):
            if (cdir / "manifest.json").is_file() and (cdir / "ffn_00.mlmodelc").is_dir():
                return True
        return False

    def is_model_downloaded(self, model_id: str) -> bool:
        adapter_cls = ADAPTER_REGISTRY.get(model_id)
        if adapter_cls is None:
            return False
        if model_id == "minimax-h3-turbo":
            return is_minimax_h3_model_ready(self.models_root)
        resolved, _source = resolve_model_dir(adapter_cls.spec, self.models_root)
        return resolved is not None

    def list_models(self) -> list[dict[str, Any]]:
        items = []
        for spec in MODEL_SPECS:
            resolved, source = resolve_model_dir(spec, self.models_root)
            downloaded = is_minimax_h3_model_ready(self.models_root) if spec.id == "minimax-h3-turbo" else (resolved is not None)
            if spec.id == "qwen-image-2.1-turbo":
                ane_ready = is_ane_cache_ready(self.models_root)
            elif spec.id == "z-image-turbo":
                ane_ready = is_zimage_ane_cache_ready(self.models_root)
            elif spec.id == "minimax-h3-turbo":
                ane_ready = self._is_minimax_ane_ready()
            else:
                ane_ready = False

            entry: dict[str, Any] = {
                "id": spec.id,
                "name": spec.name,
                "tagline": spec.tagline,
                "modality": spec.modality,
                "hf_repo": spec.hf_repo,
                "parameters": spec.parameters,
                "downloaded": downloaded,
                "model_source": source if downloaded else "missing",
                "model_path": str(resolved) if downloaded and resolved is not None else None,
                "active": spec.id == self._active_model_id,
                "default_width": spec.default_width,
                "default_height": spec.default_height,
                "supported_sizes": [{"width": w, "height": h} for w, h in spec.supported_sizes],
                "default_preset": spec.default_preset,
                "presets": [asdict(p) for p in spec.presets],
                "optimizations": list(spec.optimizations),
                "capabilities": list(spec.capabilities),
                "ane_cache_ready": ane_ready,
                "default_num_frames": spec.default_num_frames,
                "default_fps": spec.default_fps,
                "supported_durations": [asdict(d) for d in spec.supported_durations],
            }
            if spec.modality == "video":
                try:
                    entry["recommended_policy"] = select_video_het_policy(MINIMAX_H3_SPEC).to_dict()
                except Exception:
                    pass
            items.append(entry)
        return items

    def _resolve_mcp_command(self) -> str:
        candidate = Path(sys.executable).resolve().parent / "mlx-het-turbo"
        if candidate.exists():
            return str(candidate)
        return shutil.which("mlx-het-turbo") or "mlx-het-turbo"

    def get_status(self) -> dict[str, Any]:
        elapsed = round(time.perf_counter() - self._op_started_at, 1) if self._op_started_at is not None else None
        ane_active = bool(getattr(self._adapter, "ane_active", False))
        return {
            "state": self._state,
            "detail": self._status_detail,
            "active_model": self._active_model_id,
            "warmup_s": round(self._warmup_s, 2) if self._warmup_s is not None else None,
            "elapsed_s": elapsed,
            "progress": dict(self._progress),
            "last_error": self._last_error,
            "last_traceback": self._last_traceback,
            "mcp_command": self._resolve_mcp_command(),
            "ane_cache_ready": is_ane_cache_ready(self.models_root)
            or is_zimage_ane_cache_ready(self.models_root)
            or self._is_minimax_ane_ready(),
            "ane_active": ane_active,
            "hardware": asdict(self.hardware),
        }

    def unload_model(self) -> dict[str, Any]:
        return self._run_on_worker(self._unload_model_impl)

    def _unload_model_impl(self) -> dict[str, Any]:
        with self._lock:
            if self._adapter is not None:
                self._adapter.unload()
                self._adapter = None
                self._active_model_id = None
            release_memory()
            self._state = "idle"
            self._warmup_s = None
            self._last_error = None
            self._last_traceback = None
            self._status_detail = "Model unloaded; unified memory released"
            return self.get_status()

    def load_model(self, model_id: str) -> dict[str, Any]:
        return self._run_on_worker(self._load_model_impl, model_id)

    def _load_model_impl(self, model_id: str) -> dict[str, Any]:
        if model_id not in ADAPTER_REGISTRY:
            raise ValueError(f"Unknown model_id: {model_id}")

        with self._lock:
            if self._active_model_id == model_id and self._adapter is not None and self._state == "ready":
                return self.get_status()

            self._last_error = None
            self._last_traceback = None
            self._op_started_at = time.perf_counter()
            self._state = "loading"
            self._progress = {"step": 0, "total": 3, "stage": f"Loading {model_id}", "percent": 15}
            self._status_detail = f"Switching to {model_id}..."

            try:
                if self._adapter is not None:
                    self._status_detail = f"Unloading {self._active_model_id}..."
                    self._adapter.unload()
                    self._adapter = None
                    self._active_model_id = None
                    release_memory()

                adapter = ADAPTER_REGISTRY[model_id]()

                def _on_load(msg: str) -> None:
                    self._status_detail = msg
                    self._progress = {"step": 1, "total": 3, "stage": msg, "percent": 45}

                adapter.load(self.models_root, progress_cb=_on_load)
                self._state = "warming"
                self._progress = {"step": 2, "total": 3, "stage": f"Warming up {adapter.spec.name}", "percent": 75}
                self._status_detail = f"Warming up Metal pipelines for {adapter.spec.name}..."
                self._warmup_s = adapter.warmup()

                self._adapter = adapter
                self._active_model_id = model_id
                self._state = "ready"
                self._op_started_at = None
                self._progress = {"step": 3, "total": 3, "stage": "Ready", "percent": 100}
                self._status_detail = f"{adapter.spec.name} ready ({self._warmup_s:.1f}s warm-up)"
                return self.get_status()
            except Exception as exc:
                self._state = "error"
                self._op_started_at = None
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_traceback = traceback.format_exc()
                self._status_detail = f"Load failed: {self._last_error}"
                traceback.print_exc()
                raise

    def generate(
        self,
        prompt: str,
        model_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        seed: int | None = None,
        num_frames: int | None = None,
        fps: int | None = None,
        audio_prompt: str | None = None,
    ) -> dict[str, Any]:
        return self._run_on_worker(
            self._generate_impl,
            prompt=prompt,
            model_id=model_id,
            width=width,
            height=height,
            preset_id=preset_id,
            seed=seed,
            num_frames=num_frames,
            fps=fps,
            audio_prompt=audio_prompt,
        )

    def _generate_impl(
        self,
        prompt: str,
        model_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        seed: int | None = None,
        num_frames: int | None = None,
        fps: int | None = None,
        audio_prompt: str | None = None,
    ) -> dict[str, Any]:
        target_model = model_id or self._active_model_id
        if target_model is None:
            # Pick first downloaded model
            for spec in MODEL_SPECS:
                if self.is_model_downloaded(spec.id):
                    target_model = spec.id
                    break
        if target_model is None:
            raise RuntimeError("No downloaded models found under models/.")

        if target_model != self._active_model_id or self._adapter is None:
            self.load_model(target_model)

        with self._lock:
            assert self._adapter is not None
            spec = self._adapter.spec
            w = width or spec.default_width
            h = height or spec.default_height
            actual_seed = seed if seed is not None and seed >= 0 else secrets.randbelow(2**31 - 1)

            self._last_error = None
            self._last_traceback = None
            self._op_started_at = time.perf_counter()
            self._state = "generating"
            is_video = spec.modality == "video"
            self._status_detail = (
                f"Generating {w}x{h} video ({num_frames or spec.default_num_frames}f) with {spec.name}..."
                if is_video
                else f"Generating {w}x{h} with {spec.name}..."
            )
            self._progress = {"step": 0, "total": 0, "stage": "Encoding prompt", "percent": 5}

            def _on_step(step: int, total: int, stage: str) -> None:
                if "Encoding" in stage or "Compiling" in stage or "Loading" in stage:
                    pct = 8
                elif "BigVGAN" in stage or "Audio" in stage or "Mux" in stage:
                    pct = 96
                elif "VAE" in stage or "Decoding Video" in stage:
                    pct = 90
                elif total > 0:
                    pct = min(88, 12 + int(((step + 0.5) / total) * 76))
                else:
                    pct = 10
                self._progress = {"step": step, "total": total, "stage": stage, "percent": pct}
                self._status_detail = stage

            try:
                if is_video:
                    ts_id = int(time.time() * 1000)
                    pre_id = f"{ts_id}_{spec.id}_{actual_seed}"
                    pre_mp4 = self.outputs_root / f"{pre_id}.mp4"
                    result: GenerationResult = self._adapter.generate_video(
                        prompt=prompt,
                        width=w,
                        height=h,
                        seed=actual_seed,
                        preset_id=preset_id,
                        num_frames=num_frames,
                        fps=fps,
                        audio_prompt=audio_prompt,
                        output_video_path=pre_mp4,
                        progress_cb=_on_step,
                    )
                    record = self._persist_result(result, forced_id=pre_id)
                else:
                    result = self._adapter.generate(
                        prompt=prompt,
                        width=w,
                        height=h,
                        seed=actual_seed,
                        preset_id=preset_id,
                        progress_cb=_on_step,
                    )
                    record = self._persist_result(result)
                self._state = "ready"
                self._op_started_at = None
                self._status_detail = f"Completed in {result.telemetry.total_s:.2f}s"
                self._progress = {
                    "step": result.telemetry.total_steps,
                    "total": result.telemetry.total_steps,
                    "stage": "Done",
                    "percent": 100,
                }
                return record
            except Exception as exc:
                self._state = "error"
                self._op_started_at = None
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_traceback = traceback.format_exc()
                self._status_detail = f"Generation failed: {self._last_error}"
                traceback.print_exc()
                raise

    def _resolve_edit_model_id(self, requested: str | None) -> str:
        if requested:
            if requested not in ADAPTER_REGISTRY:
                raise ValueError(f"Unknown model_id: {requested}")
            if "edit" not in ADAPTER_REGISTRY[requested].spec.capabilities:
                raise ValueError(f"Model `{requested}` does not support native image editing.")
            return requested
        if (
            self._active_model_id is not None
            and self._active_model_id in ADAPTER_REGISTRY
            and "edit" in ADAPTER_REGISTRY[self._active_model_id].spec.capabilities
        ):
            return self._active_model_id
        for spec in MODEL_SPECS:
            if "edit" in spec.capabilities and self.is_model_downloaded(spec.id):
                return spec.id
        raise RuntimeError("No downloaded edit-capable models found under models/.")

    def load_gallery_image(self, item_id: str) -> Image.Image:
        if not self._is_safe_gallery_id(item_id):
            raise ValueError(f"Invalid gallery item id: {item_id!r}")
        outputs_resolved = self.outputs_root.resolve()
        meta_path = (self.outputs_root / f"{item_id}.json").resolve()
        png_path = (self.outputs_root / f"{item_id}.png").resolve()
        if meta_path.parent != outputs_resolved or png_path.parent != outputs_resolved:
            raise ValueError(f"Invalid gallery item path: {item_id!r}")
        target = png_path
        if meta_path.is_file():
            try:
                rec = json.loads(meta_path.read_text(encoding="utf-8"))
                fname = str(rec.get("filename") or "").strip()
                if fname and "/" not in fname and "\\" not in fname and ".." not in fname:
                    cand = (self.outputs_root / fname).resolve()
                    if cand.parent == outputs_resolved and cand.is_file():
                        target = cand
            except Exception:
                pass
        if not target.is_file():
            raise FileNotFoundError(f"Gallery image not found: {item_id}")
        with Image.open(target) as im:
            return im.copy()

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        model_id: str | None = None,
        mask_image: Image.Image | None = None,
        auto_mask: str | None = None,
        mask_feather: int = 8,
        strength: float = 1.0,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        seed: int | None = None,
        enhance_prompt: bool = False,
        source_image_id: str | None = None,
    ) -> dict[str, Any]:
        return self._run_on_worker(
            self._edit_impl,
            prompt=prompt,
            images=images,
            model_id=model_id,
            mask_image=mask_image,
            auto_mask=auto_mask,
            mask_feather=mask_feather,
            strength=strength,
            width=width,
            height=height,
            preset_id=preset_id,
            seed=seed,
            enhance_prompt=enhance_prompt,
            source_image_id=source_image_id,
        )

    def _edit_impl(
        self,
        prompt: str,
        images: list[Image.Image],
        model_id: str | None = None,
        mask_image: Image.Image | None = None,
        auto_mask: str | None = None,
        mask_feather: int = 8,
        strength: float = 1.0,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        seed: int | None = None,
        enhance_prompt: bool = False,
        source_image_id: str | None = None,
    ) -> dict[str, Any]:
        target_model = self._resolve_edit_model_id(model_id)
        if target_model != self._active_model_id or self._adapter is None:
            self.load_model(target_model)

        with self._lock:
            assert self._adapter is not None
            spec = self._adapter.spec
            actual_seed = seed if seed is not None and seed >= 0 else secrets.randbelow(2**31 - 1)

            self._last_error = None
            self._last_traceback = None
            self._op_started_at = time.perf_counter()
            self._state = "generating"
            self._status_detail = f"Editing image with {spec.name}..."
            self._progress = {"step": 0, "total": 0, "stage": "Encoding prompt & reference images", "percent": 5}

            def _on_step(step: int, total: int, stage: str) -> None:
                if "Rewriting" in stage or "Locating" in stage:
                    pct = 6
                elif "Encoding prompt" in stage:
                    pct = 12
                elif "reference latents" in stage:
                    pct = 18
                elif "Prefix KV" in stage:
                    pct = 26
                elif "Decoding VAE" in stage:
                    pct = 93
                elif total > 0:
                    pct = min(91, 28 + int(((step + 0.5) / total) * 63))
                else:
                    pct = 15
                self._progress = {"step": step, "total": total, "stage": stage, "percent": pct}
                self._status_detail = stage

            try:
                result: GenerationResult = self._adapter.edit(
                    prompt=prompt,
                    images=images,
                    seed=actual_seed,
                    width=width,
                    height=height,
                    preset_id=preset_id,
                    mask_image=mask_image,
                    auto_mask=auto_mask,
                    mask_feather=mask_feather,
                    strength=strength,
                    enhance_prompt=enhance_prompt,
                    progress_cb=_on_step,
                )
                record = self._persist_result(
                    result,
                    source_image_id=source_image_id,
                    before_image=images[0] if images else None,
                )
                self._state = "ready"
                self._op_started_at = None
                self._status_detail = f"Edit completed in {result.telemetry.total_s:.2f}s"
                self._progress = {
                    "step": result.telemetry.total_steps,
                    "total": result.telemetry.total_steps,
                    "stage": "Done",
                    "percent": 100,
                }
                return record
            except Exception as exc:
                self._state = "error"
                self._op_started_at = None
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_traceback = traceback.format_exc()
                self._status_detail = f"Edit failed: {self._last_error}"
                traceback.print_exc()
                raise

    def auto_mask(
        self,
        image: Image.Image,
        query: str,
        model_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        return self._run_on_worker(
            self._auto_mask_impl,
            image=image,
            query=query,
            model_id=model_id,
            width=width,
            height=height,
        )

    def _auto_mask_impl(
        self,
        image: Image.Image,
        query: str,
        model_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        target_model = self._resolve_edit_model_id(model_id)
        if target_model != self._active_model_id or self._adapter is None:
            self.load_model(target_model)

        with self._lock:
            assert self._adapter is not None
            self._last_error = None
            self._last_traceback = None
            self._op_started_at = time.perf_counter()
            self._state = "generating"
            self._status_detail = f"Locating '{query}' with Qwen3-VL..."
            self._progress = {"step": 0, "total": 1, "stage": f"Locating '{query}' with Qwen3-VL", "percent": 35}
            try:
                mask_img, bbox = self._adapter.auto_mask(image=image, query=query, width=width, height=height)
                buf = io.BytesIO()
                mask_img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                elapsed = round(time.perf_counter() - (self._op_started_at or time.perf_counter()), 3)
                self._state = "ready"
                self._op_started_at = None
                self._status_detail = f"Located '{query}' in {elapsed:.2f}s"
                self._progress = {"step": 1, "total": 1, "stage": "Done", "percent": 100}
                return {
                    "ok": True,
                    "query": query,
                    "bbox": [round(float(v), 4) for v in bbox],
                    "mask_b64": f"data:image/png;base64,{b64}",
                    "width": mask_img.width,
                    "height": mask_img.height,
                    "elapsed_s": elapsed,
                }
            except Exception as exc:
                self._state = "error"
                self._op_started_at = None
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_traceback = traceback.format_exc()
                self._status_detail = f"Auto-mask failed: {self._last_error}"
                traceback.print_exc()
                raise

    def enhance_prompt(
        self,
        prompt: str,
        images: list[Image.Image],
        model_id: str | None = None,
        mask_image: Image.Image | None = None,
    ) -> dict[str, Any]:
        return self._run_on_worker(
            self._enhance_prompt_impl,
            prompt=prompt,
            images=images,
            model_id=model_id,
            mask_image=mask_image,
        )

    def _enhance_prompt_impl(
        self,
        prompt: str,
        images: list[Image.Image],
        model_id: str | None = None,
        mask_image: Image.Image | None = None,
    ) -> dict[str, Any]:
        target_model = self._resolve_edit_model_id(model_id)
        if target_model != self._active_model_id or self._adapter is None:
            self.load_model(target_model)

        with self._lock:
            assert self._adapter is not None
            t0 = time.perf_counter()
            rewritten = self._adapter.enhance_prompt(prompt=prompt, images=images, mask_image=mask_image)
            return {
                "ok": True,
                "original_prompt": prompt,
                "rewritten_prompt": rewritten,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

    def _persist_result(
        self,
        result: GenerationResult,
        source_image_id: str | None = None,
        forced_id: str | None = None,
        before_image: Image.Image | None = None,
    ) -> dict[str, Any]:
        ts = int(time.time() * 1000)
        item_id = forced_id or f"{ts}_{result.model_id}_{result.seed}"
        meta_path = self.outputs_root / f"{item_id}.json"

        if result.media_type == "video":
            filename = f"{item_id}.mp4"
            dest_mp4 = self.outputs_root / filename
            if result.video_path is not None and result.video_path.resolve() != dest_mp4.resolve():
                shutil.move(str(result.video_path), str(dest_mp4))
            poster_filename = f"{item_id}.poster.jpg"
            poster_path = self.outputs_root / poster_filename
            if result.image is not None:
                result.image.convert("RGB").save(poster_path, format="JPEG", quality=90)
            record: dict[str, Any] = {
                "id": item_id,
                "media_type": "video",
                "filename": filename,
                "url": f"/outputs/{filename}",
                "poster_filename": poster_filename if poster_path.is_file() else None,
                "poster_url": f"/outputs/{poster_filename}" if poster_path.is_file() else None,
                "created_at": ts,
                "model_id": result.model_id,
                "preset_id": result.preset_id,
                "prompt": result.prompt,
                "width": result.width,
                "height": result.height,
                "seed": result.seed,
                "mode": result.mode,
                "num_frames": result.num_frames,
                "fps": result.fps,
                "duration_s": result.duration_s,
                "has_audio": result.has_audio,
                "audio_sample_rate": result.audio_sample_rate,
                "telemetry": asdict(result.telemetry),
            }
        else:
            filename = f"{item_id}.png"
            image_path = self.outputs_root / filename
            result.image.save(image_path)
            record = {
                "id": item_id,
                "media_type": "image",
                "filename": filename,
                "url": f"/outputs/{filename}",
                "created_at": ts,
                "model_id": result.model_id,
                "preset_id": result.preset_id,
                "prompt": result.prompt,
                "width": result.width,
                "height": result.height,
                "seed": result.seed,
                "mode": result.mode,
                "telemetry": asdict(result.telemetry),
            }
        if source_image_id:
            record["source_image_id"] = source_image_id
        if result.mode == "edit" and before_image is not None:
            before_filename = f"{item_id}.before.png"
            before_path = self.outputs_root / before_filename
            try:
                before_image.convert("RGB").save(before_path, format="PNG")
                record["before_filename"] = before_filename
                record["before_url"] = f"/outputs/{before_filename}"
            except Exception:
                pass
        if result.mask_used:
            record["mask_used"] = True
        if result.strength < 1.0:
            record["strength"] = round(float(result.strength), 3)
        if result.rewritten_prompt:
            record["rewritten_prompt"] = result.rewritten_prompt
        if result.auto_mask_bbox is not None:
            record["auto_mask_bbox"] = [round(float(v), 4) for v in result.auto_mask_bbox]
        meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def shutdown(self, evict_file_cache: bool = True) -> dict[str, Any]:
        """Idempotent graceful teardown: destroy ANE IOSurface pools, free Metal cache & OS page cache."""
        with self._shutdown_lock:
            if self._closed:
                return {
                    "ok": True,
                    "state": "stopped",
                    "detail": "Engine already stopped",
                    "evicted_files": 0,
                }
            self._closed = True
        try:
            self._run_on_worker(self._shutdown_worker_impl)
        except Exception:
            pass
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        evicted = evict_os_page_cache(self.models_root) if evict_file_cache else 0
        gc.collect()
        self._state = "stopped"
        self._status_detail = "Engine gracefully stopped; GPU, ANE & cache memory released"
        return {
            "ok": True,
            "state": "stopped",
            "detail": self._status_detail,
            "evicted_files": evicted,
        }

    def _shutdown_worker_impl(self) -> None:
        import mlx.core as mx

        with self._lock:
            if self._adapter is not None:
                self._adapter.unload()
                self._adapter = None
                self._active_model_id = None
            mx.set_cache_limit(0)
            if hasattr(mx, "set_wired_limit"):
                try:
                    mx.set_wired_limit(0)
                except Exception:
                    pass
            release_memory()

    def list_gallery(self, limit: int = 120) -> list[dict[str, Any]]:
        metas = sorted(self.outputs_root.glob("*.json"), reverse=True)[:limit]
        items = []
        for path in metas:
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                filename = rec.get("filename") or f"{path.stem}.png"
                if (self.outputs_root / filename).is_file():
                    items.append(rec)
            except Exception:
                continue
        return items

    @staticmethod
    def _is_safe_gallery_id(item_id: str) -> bool:
        cleaned = item_id.strip()
        if not cleaned or cleaned in {".", ".."}:
            return False
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
            return False
        return True

    def delete_gallery_item(self, item_id: str) -> bool:
        if not self._is_safe_gallery_id(item_id):
            raise ValueError(f"Invalid gallery item id: {item_id!r}")

        outputs_resolved = self.outputs_root.resolve()
        meta_path = (self.outputs_root / f"{item_id}.json").resolve()
        png_path = (self.outputs_root / f"{item_id}.png").resolve()
        mp4_path = (self.outputs_root / f"{item_id}.mp4").resolve()
        poster_path = (self.outputs_root / f"{item_id}.poster.jpg").resolve()
        before_path = (self.outputs_root / f"{item_id}.before.png").resolve()
        if meta_path.parent != outputs_resolved or png_path.parent != outputs_resolved:
            raise ValueError(f"Invalid gallery item path: {item_id!r}")

        extra_targets: list[Path] = []
        if meta_path.is_file():
            try:
                rec = json.loads(meta_path.read_text(encoding="utf-8"))
                for key in ("filename", "poster_filename", "before_filename"):
                    fname = str(rec.get(key) or "").strip()
                    if fname and "/" not in fname and "\\" not in fname and ".." not in fname:
                        cand = (self.outputs_root / fname).resolve()
                        if cand.parent == outputs_resolved:
                            extra_targets.append(cand)
            except Exception:
                pass

        removed_any = False
        for target in (meta_path, png_path, mp4_path, poster_path, before_path, *extra_targets):
            if target is not None and target.is_file():
                target.unlink(missing_ok=True)
                removed_any = True
        return removed_any

    def delete_gallery_items(self, item_ids: list[str]) -> dict[str, Any]:
        deleted: list[str] = []
        for raw_id in item_ids:
            if self.delete_gallery_item(raw_id):
                deleted.append(raw_id)
        return {"ok": True, "deleted": deleted, "count": len(deleted)}


def download_model_with_progress(
    model_id: str,
    models_root: Path,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Download model weights from Hugging Face Hub with byte-level streaming progress."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download, try_to_load_from_cache
    from tqdm.auto import tqdm

    adapter_cls = ADAPTER_REGISTRY.get(model_id)
    if adapter_cls is None:
        raise ValueError(f"Unknown model_id: {model_id}")

    spec = adapter_cls.spec
    if spec.download_files:
        # Curated composite multi-repo download (e.g. MiniMax-H3 pruned INT8 + Sol-H3-VAE + Turbo LoRAs)
        target_root = models_root / spec.local_dir
        target_root.mkdir(parents=True, exist_ok=True)
        total_files = len(spec.download_files)
        started_at = time.perf_counter()
        done_bytes_total = 0
        for idx, (repo_id, remote_file, rel_dest) in enumerate(spec.download_files):
            dest_file = target_root / rel_dest
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            if dest_file.is_file():
                done_bytes_total += dest_file.stat().st_size
                if progress_cb is not None:
                    progress_cb({
                        "event": "progress",
                        "model_id": model_id,
                        "percent": round(((idx + 1) / total_files) * 100.0, 1),
                        "downloaded_bytes": done_bytes_total,
                        "total_bytes": max(done_bytes_total, 1),
                        "speed_mbps": 0.0,
                        "current_file": rel_dest,
                        "files_done": idx + 1,
                        "files_total": total_files,
                    })
                continue
            local_dl = hf_hub_download(repo_id=repo_id, filename=remote_file, local_dir=str(target_root))
            dl_path = Path(local_dl)
            if dl_path.resolve() != dest_file.resolve() and dl_path.is_file():
                shutil.move(str(dl_path), str(dest_file))
            if dest_file.is_file():
                done_bytes_total += dest_file.stat().st_size
            elapsed = max(time.perf_counter() - started_at, 1e-3)
            if progress_cb is not None:
                progress_cb({
                    "event": "progress",
                    "model_id": model_id,
                    "percent": round(((idx + 1) / total_files) * 100.0, 1),
                    "downloaded_bytes": done_bytes_total,
                    "total_bytes": max(done_bytes_total, 1),
                    "speed_mbps": round((done_bytes_total / (1024.0 * 1024.0)) / elapsed, 2),
                    "current_file": rel_dest,
                    "files_done": idx + 1,
                    "files_total": total_files,
                })
        return target_root

    existing, _source = resolve_model_dir(spec, models_root)
    if existing is not None:
        if progress_cb is not None:
            progress_cb({
                "event": "progress",
                "model_id": model_id,
                "percent": 100.0,
                "downloaded_bytes": 1,
                "total_bytes": 1,
                "speed_mbps": 0.0,
                "current_file": existing.name,
                "files_done": 1,
                "files_total": 1,
            })
        return existing

    api = HfApi()
    info = api.model_info(spec.hf_repo, files_metadata=True)
    siblings = [
        s for s in (info.siblings or [])
        if s.rfilename and not s.rfilename.startswith(".git")
    ]
    if not siblings:
        path_str = snapshot_download(repo_id=spec.hf_repo)
        return Path(path_str)

    total_bytes = sum(int(getattr(s, "size", 0) or 0) for s in siblings)
    completed_bytes = 0
    started_at = time.perf_counter()
    last_emit = 0.0
    total_files = len(siblings)

    def _emit(current_in_file: int, filename: str, files_done: int, force: bool = False) -> None:
        nonlocal last_emit
        if progress_cb is None:
            return
        now = time.perf_counter()
        if not force and (now - last_emit) < 0.12:
            return
        last_emit = now
        done_bytes = min(max(completed_bytes + current_in_file, 0), max(total_bytes, 1))
        pct = (done_bytes / total_bytes * 100.0) if total_bytes > 0 else (files_done / max(total_files, 1) * 100.0)
        elapsed = max(now - started_at, 1e-3)
        speed_mbps = (done_bytes / (1024.0 * 1024.0)) / elapsed
        progress_cb({
            "event": "progress",
            "model_id": model_id,
            "percent": round(min(max(pct, 0.0), 100.0), 1),
            "downloaded_bytes": int(done_bytes),
            "total_bytes": int(total_bytes),
            "speed_mbps": round(max(speed_mbps, 0.0), 2),
            "current_file": filename,
            "files_done": files_done,
            "files_total": total_files,
        })

    _emit(0, siblings[0].rfilename, 0, force=True)

    revision = info.sha or "main"
    last_downloaded_path: Path | None = None

    for idx, sibling in enumerate(siblings):
        fname = sibling.rfilename
        fsize = int(getattr(sibling, "size", 0) or 0)
        cached = try_to_load_from_cache(repo_id=spec.hf_repo, filename=fname, revision=revision)
        if isinstance(cached, str) and Path(cached).is_file():
            completed_bytes += fsize
            last_downloaded_path = Path(cached)
            _emit(0, fname, idx + 1, force=(idx == total_files - 1))
            continue

        file_tracker = {"n": 0}

        class _ByteProgressTqdm(tqdm):  # type: ignore[misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["disable"] = False
                kwargs.setdefault("file", io.StringIO())
                super().__init__(*args, **kwargs)

            def update(self, n: int | float = 1) -> bool | None:
                res = super().update(n)
                file_tracker["n"] = int(self.n)
                _emit(file_tracker["n"], fname, idx, force=False)
                return res

        import io

        local_file = hf_hub_download(
            repo_id=spec.hf_repo,
            filename=fname,
            revision=revision,
            tqdm_class=_ByteProgressTqdm,
        )
        last_downloaded_path = Path(local_file)
        completed_bytes += max(fsize, file_tracker["n"])
        _emit(0, fname, idx + 1, force=True)

    resolved, _ = resolve_model_dir(spec, models_root)
    if resolved is not None:
        return resolved
    if last_downloaded_path is not None:
        return last_downloaded_path.parent
    return Path(snapshot_download(repo_id=spec.hf_repo, local_files_only=True))
