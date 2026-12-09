"""Resident multi-model engine with safe unloading, warm-up Ready state, and telemetry."""

from __future__ import annotations

import atexit
import concurrent.futures
import gc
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

from mlx_het_turbo.adapters import ADAPTER_REGISTRY, MODEL_SPECS, BaseImageAdapter, GenerationResult
from mlx_het_turbo.adapters.base import resolve_model_dir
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
        # Pin ALL MLX/Metal/ANE operations (load, warmup, generate, unload) to ONE dedicated
        # OS worker thread so mx.compile() thread-local streams never collide across FastAPI
        # threadpool workers (`RuntimeError: There is no Stream(cpu, 1) in current thread`).
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-engine")
        self._worker_tid: int | None = None
        self._run_on_worker(self._init_worker_thread)

        self._adapter: BaseImageAdapter | None = None
        self._active_model_id: str | None = None
        self._state: str = "idle"  # idle | loading | warming | ready | generating | error
        self._status_detail: str = "Engine initialized"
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

    def is_model_downloaded(self, model_id: str) -> bool:
        adapter_cls = ADAPTER_REGISTRY.get(model_id)
        if adapter_cls is None:
            return False
        resolved, _source = resolve_model_dir(adapter_cls.spec, self.models_root)
        return resolved is not None

    def list_models(self) -> list[dict[str, Any]]:
        items = []
        for spec in MODEL_SPECS:
            resolved, source = resolve_model_dir(spec, self.models_root)
            items.append({
                "id": spec.id,
                "name": spec.name,
                "tagline": spec.tagline,
                "hf_repo": spec.hf_repo,
                "parameters": spec.parameters,
                "downloaded": resolved is not None,
                "model_source": source,
                "model_path": str(resolved) if resolved is not None else None,
                "active": spec.id == self._active_model_id,
                "default_width": spec.default_width,
                "default_height": spec.default_height,
                "supported_sizes": [{"width": w, "height": h} for w, h in spec.supported_sizes],
                "default_preset": spec.default_preset,
                "presets": [asdict(p) for p in spec.presets],
                "optimizations": list(spec.optimizations),
            })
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
            "ane_cache_ready": is_ane_cache_ready(self.models_root) or is_zimage_ane_cache_ready(self.models_root),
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
    ) -> dict[str, Any]:
        return self._run_on_worker(
            self._generate_impl,
            prompt=prompt,
            model_id=model_id,
            width=width,
            height=height,
            preset_id=preset_id,
            seed=seed,
        )

    def _generate_impl(
        self,
        prompt: str,
        model_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        seed: int | None = None,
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
            self._status_detail = f"Generating {w}x{h} with {spec.name}..."
            self._progress = {"step": 0, "total": 0, "stage": "Encoding prompt", "percent": 5}

            def _on_step(step: int, total: int, stage: str) -> None:
                if "Encoding" in stage:
                    pct = 8
                elif "VAE" in stage:
                    pct = 92
                elif total > 0:
                    pct = min(90, 12 + int(((step + 0.5) / total) * 78))
                else:
                    pct = 10
                self._progress = {"step": step, "total": total, "stage": stage, "percent": pct}
                self._status_detail = stage

            try:
                result: GenerationResult = self._adapter.generate(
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

    def _persist_result(self, result: GenerationResult) -> dict[str, Any]:
        ts = int(time.time() * 1000)
        image_id = f"{ts}_{result.model_id}_{result.seed}"
        filename = f"{image_id}.png"
        image_path = self.outputs_root / filename
        meta_path = self.outputs_root / f"{image_id}.json"

        result.image.save(image_path)
        record = {
            "id": image_id,
            "filename": filename,
            "url": f"/outputs/{filename}",
            "created_at": ts,
            "model_id": result.model_id,
            "preset_id": result.preset_id,
            "prompt": result.prompt,
            "width": result.width,
            "height": result.height,
            "seed": result.seed,
            "telemetry": asdict(result.telemetry),
        }
        meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def shutdown(self, evict_file_cache: bool = True) -> dict[str, Any]:
        """Idempotent graceful teardown: destroy ANE IOSurface pools, free Metal cache & OS page cache."""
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

    def list_gallery(self, limit: int = 30) -> list[dict[str, Any]]:
        metas = sorted(self.outputs_root.glob("*.json"), reverse=True)[:limit]
        items = []
        for path in metas:
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return items
