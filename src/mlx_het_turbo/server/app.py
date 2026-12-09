"""FastAPI application for mlx-het-turbo Studio + OpenAI-compatible /v1/images/generations."""

from __future__ import annotations

import base64
from email.parser import BytesParser
from email.policy import default as email_default_policy
import io
import os
import signal
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from mlx_het_turbo.engine import ResidentEngine
from mlx_het_turbo.optimizations.ssd_flash import evict_os_page_cache
from mlx_het_turbo.server.watchdog import ParentProcessWatchdog, start_parent_watchdog_from_env


def _decode_b64_image(raw: str) -> Image.Image:
    payload = raw.strip()
    if "," in payload and payload[:64].lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    data = base64.b64decode(payload)
    with Image.open(io.BytesIO(data)) as im:
        return im.copy()


def _parse_multipart_stdlib(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, list[bytes]]]:
    """Parse multipart/form-data with Python stdlib (no python-multipart dependency required)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + body)
    fields: dict[str, str] = {}
    files: dict[str, list[bytes]] = {}
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files.setdefault(name, []).append(payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


class LoadModelRequest(BaseModel):
    model_id: str


class BatchDeleteGalleryRequest(BaseModel):
    ids: list[str] = Field(default_factory=list, max_length=500)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    model_id: str | None = None
    preset_id: str | None = None
    width: int | None = Field(default=None, ge=256, le=1536)
    height: int | None = Field(default=None, ge=256, le=1536)
    seed: int | None = Field(default=None, ge=-1)
    num_frames: int | None = Field(default=None, ge=5, le=200)
    fps: int | None = Field(default=None, ge=8, le=60)
    audio_prompt: str | None = Field(default=None, max_length=2000)


class GenerateVideoRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    audio_prompt: str | None = Field(default=None, max_length=2000)
    model_id: str = "minimax-h3-turbo"
    preset_id: str | None = None
    width: int = Field(default=960, ge=256, le=1536)
    height: int = Field(default=544, ge=256, le=1536)
    num_frames: int = Field(default=73, ge=5, le=200)
    fps: int = Field(default=24, ge=8, le=60)
    seed: int | None = Field(default=None, ge=-1)


class OpenAIVideoRequest(BaseModel):
    model: str = "minimax-h3-turbo"
    prompt: str = Field(..., min_length=1, max_length=4000)
    audio_prompt: str | None = Field(default=None, max_length=2000)
    size: str = "960x544"
    seconds: float = Field(default=3.0, ge=1.0, le=8.0)
    quality: str = "fast"
    seed: int | None = Field(default=None, ge=-1)


class OpenAIImageRequest(BaseModel):
    model: str = "qwen-image-2.1-turbo"
    prompt: str = Field(..., min_length=1, max_length=4000)
    n: int = Field(default=1, ge=1, le=4)
    size: str = "768x768"
    quality: str = "balanced"
    response_format: Literal["b64_json", "url"] = "b64_json"


class EditRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    source_image_b64: str | None = None
    source_image_id: str | None = None
    reference_images_b64: list[str] = Field(default_factory=list, max_length=9)
    mask_image_b64: str | None = None
    auto_mask: str | None = Field(default=None, max_length=256)
    mask_feather: int = Field(default=8, ge=0, le=64)
    strength: float = Field(default=1.0, gt=0.0, le=1.0)
    enhance_prompt: bool = False
    model_id: str | None = None
    preset_id: str | None = None
    width: int | None = Field(default=None, ge=256, le=1536)
    height: int | None = Field(default=None, ge=256, le=1536)
    seed: int | None = Field(default=None, ge=-1)


class AutoMaskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=256)
    source_image_b64: str | None = None
    source_image_id: str | None = None
    model_id: str | None = None
    width: int | None = Field(default=None, ge=256, le=1536)
    height: int | None = Field(default=None, ge=256, le=1536)


class EnhancePromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    source_image_b64: str | None = None
    source_image_id: str | None = None
    reference_images_b64: list[str] = Field(default_factory=list, max_length=9)
    mask_image_b64: str | None = None
    model_id: str | None = None


def create_app(project_root: Path, autoload_model: str | None = None) -> FastAPI:
    engine = ResidentEngine(project_root)
    watchdog_ref: list[ParentProcessWatchdog | None] = [None]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        pid_file = project_root / ".mlx_het_turbo.pid"
        try:
            pid_file.write_text(str(os.getpid()), encoding="utf-8")
        except Exception:
            pass

        def _on_parent_exit(reason: str) -> None:
            print(
                f"[mlx-het-turbo] Parent app exited ({reason}) — unloading models and releasing GPU/ANE/RAM...",
                flush=True,
            )
            try:
                engine.shutdown(evict_file_cache=True)
            finally:
                pid_file.unlink(missing_ok=True)
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                except OSError:
                    pass

        def _on_hard_timeout() -> None:
            print(
                "[mlx-het-turbo] Graceful teardown timed out after parent exit — evicting caches and forcing exit.",
                flush=True,
            )
            try:
                evict_os_page_cache(engine.models_root)
            except Exception:
                pass
            pid_file.unlink(missing_ok=True)

        watchdog_ref[0] = start_parent_watchdog_from_env(
            on_parent_exit=_on_parent_exit,
            on_hard_timeout=_on_hard_timeout,
            force_exit_timeout_s=4.0,
        )

        if (
            autoload_model
            and str(autoload_model).strip().lower() not in {"none", "off", "false"}
            and engine.is_model_downloaded(autoload_model)
        ):
            # Warm up in background so the UI loads immediately with live status indicator
            threading.Thread(target=engine.load_model, args=(autoload_model,), daemon=True).start()
        try:
            yield
        finally:
            if watchdog_ref[0] is not None:
                watchdog_ref[0].disarm()
            engine.shutdown(evict_file_cache=True)
            pid_file.unlink(missing_ok=True)

    app = FastAPI(title="mlx-het-turbo", version="0.6.5", lifespan=lifespan)
    app.mount("/outputs", StaticFiles(directory=str(engine.outputs_root)), name="outputs")
    static_dir = Path(__file__).parent / "static"

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return FileResponse(static_dir / "index.html")

    @app.get("/api/status")
    async def status():
        return engine.get_status()

    @app.get("/api/hardware")
    def hardware_info():
        from dataclasses import asdict
        from mlx_het_turbo.core.chip import detect_chip_profile
        from mlx_het_turbo.core.tuner import load_calibrated_profile
        from mlx_het_turbo.core.video_het import MINIMAX_H3_SPEC, select_video_het_policy

        chip = detect_chip_profile()
        calibrated = load_calibrated_profile(chip)
        video_policy = select_video_het_policy(MINIMAX_H3_SPEC, chip=chip, calibrated=calibrated)
        return {
            "chip": asdict(chip),
            "chip_label": chip.label,
            "calibrated": asdict(calibrated) if calibrated is not None else None,
            "video_policy": video_policy.to_dict(),
            "status": engine.get_status(),
        }

    @app.post("/api/calibrate")
    def calibrate_silicon():
        from dataclasses import asdict
        from mlx_het_turbo.core.tuner import calibrate_host_silicon

        try:
            prof = engine._run_on_worker(calibrate_host_silicon, engine.models_root, True)
            return {"ok": True, "profile": asdict(prof)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/models")
    async def models():
        return {"models": engine.list_models(), "status": engine.get_status()}

    @app.post("/api/models/load")
    def load_model(req: LoadModelRequest):
        try:
            return engine.load_model(req.model_id)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    @app.post("/api/models/unload")
    def unload_model():
        return engine.unload_model()

    @app.post("/api/shutdown")
    def shutdown_server():
        if watchdog_ref[0] is not None:
            watchdog_ref[0].disarm()
        info = engine.shutdown(evict_file_cache=True)

        def _terminate() -> None:
            time.sleep(0.15)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=_terminate, daemon=True).start()
        return info

    @app.post("/api/generate")
    def generate(req: GenerateRequest):
        try:
            return engine.generate(
                prompt=req.prompt,
                model_id=req.model_id,
                width=req.width,
                height=req.height,
                preset_id=req.preset_id,
                seed=req.seed,
                num_frames=req.num_frames,
                fps=req.fps,
                audio_prompt=req.audio_prompt,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    @app.post("/api/generate/video")
    def generate_video(req: GenerateVideoRequest):
        try:
            return engine.generate(
                prompt=req.prompt,
                model_id=req.model_id,
                width=req.width,
                height=req.height,
                preset_id=req.preset_id,
                seed=req.seed,
                num_frames=req.num_frames,
                fps=req.fps,
                audio_prompt=req.audio_prompt,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    def _resolve_source_image(source_b64: str | None, source_id: str | None) -> Image.Image:
        if source_b64:
            return _decode_b64_image(source_b64)
        if source_id:
            return engine.load_gallery_image(source_id)
        raise ValueError("Provide either `source_image_b64` or `source_image_id`.")

    @app.post("/api/edit")
    def edit_image(req: EditRequest):
        try:
            source = _resolve_source_image(req.source_image_b64, req.source_image_id)
            images = [source] + [_decode_b64_image(b) for b in req.reference_images_b64]
            mask = _decode_b64_image(req.mask_image_b64) if req.mask_image_b64 else None
            return engine.edit(
                prompt=req.prompt,
                images=images,
                model_id=req.model_id,
                mask_image=mask,
                auto_mask=req.auto_mask,
                mask_feather=req.mask_feather,
                strength=req.strength,
                width=req.width,
                height=req.height,
                preset_id=req.preset_id,
                seed=req.seed,
                enhance_prompt=req.enhance_prompt,
                source_image_id=req.source_image_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"message": str(exc)}) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    @app.post("/api/auto-mask")
    def auto_mask(req: AutoMaskRequest):
        try:
            source = _resolve_source_image(req.source_image_b64, req.source_image_id)
            return engine.auto_mask(
                image=source,
                query=req.query,
                model_id=req.model_id,
                width=req.width,
                height=req.height,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"message": str(exc)}) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    @app.post("/api/enhance-prompt")
    def enhance_prompt(req: EnhancePromptRequest):
        try:
            source = _resolve_source_image(req.source_image_b64, req.source_image_id)
            images = [source] + [_decode_b64_image(b) for b in req.reference_images_b64]
            mask = _decode_b64_image(req.mask_image_b64) if req.mask_image_b64 else None
            return engine.enhance_prompt(prompt=req.prompt, images=images, model_id=req.model_id, mask_image=mask)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"message": str(exc)}) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    @app.get("/api/gallery")
    async def gallery(limit: int = 120):
        return {"items": engine.list_gallery(limit=limit)}

    @app.delete("/api/gallery/{item_id}")
    def delete_gallery_item(item_id: str):
        try:
            deleted = engine.delete_gallery_item(item_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Gallery item not found: {item_id}")
        return {"ok": True, "id": item_id}

    @app.post("/api/gallery/delete")
    def batch_delete_gallery(req: BatchDeleteGalleryRequest):
        try:
            return engine.delete_gallery_items(req.ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/models")
    async def openai_list_models():
        """OpenAI-compatible model listing for Open WebUI, Cherry Studio, LobeChat, etc."""
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": m["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": "mlx-het-turbo",
                    "ready": m["downloaded"],
                }
                for m in engine.list_models()
            ],
        }

    @app.post("/v1/images/generations")
    def openai_images_generations(req: OpenAIImageRequest):
        """OpenAI-compatible image generation endpoint."""
        try:
            w_str, h_str = req.size.lower().split("x")
            width, height = int(w_str), int(h_str)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid size format: {req.size}") from exc

        preset_map = {"low": "fast", "standard": "balanced", "hd": "exact", "fast": "fast", "balanced": "balanced", "exact": "exact"}
        preset_id = preset_map.get(req.quality.lower(), "balanced")

        data = []
        for _ in range(req.n):
            rec = engine.generate(
                prompt=req.prompt,
                model_id=req.model,
                width=width,
                height=height,
                preset_id=preset_id,
            )
            if req.response_format == "url":
                data.append({"url": rec["url"], "revised_prompt": req.prompt})
            else:
                raw = (engine.outputs_root / rec["filename"]).read_bytes()
                data.append({"b64_json": base64.b64encode(raw).decode("ascii"), "revised_prompt": req.prompt})

        return {"created": int(time.time()), "data": data}

    @app.post("/v1/images/edits")
    async def openai_images_edits(request: Request):
        """OpenAI-compatible image edit endpoint supporting both multipart/form-data and JSON."""
        ct = request.headers.get("content-type", "")
        images: list[Image.Image] = []
        mask: Image.Image | None = None
        if ct.lower().startswith("multipart/form-data"):
            body = await request.body()
            fields, files = _parse_multipart_stdlib(ct, body)
            prompt = fields.get("prompt", "").strip()
            model_id = fields.get("model", "qwen-image-2.1-turbo").strip() or "qwen-image-2.1-turbo"
            size = fields.get("size", "")
            quality = fields.get("quality", "exact")
            response_format = fields.get("response_format", "b64_json")
            n = max(1, min(4, int(fields.get("n", "1") or "1")))
            strength = float(fields.get("strength", "1.0") or "1.0")
            auto_mask_q = fields.get("auto_mask") or None
            img_blobs = files.get("image") or files.get("image[]") or []
            for blob in img_blobs:
                with Image.open(io.BytesIO(blob)) as im:
                    images.append(im.copy())
            if files.get("mask"):
                with Image.open(io.BytesIO(files["mask"][0])) as m_im:
                    # OpenAI mask convention: transparent alpha (0) means repaint; grayscale white (255) also supported.
                    if m_im.mode in ("RGBA", "LA") and m_im.getextrema()[-1][0] < 255:
                        alpha = m_im.getchannel("A")
                        mask = Image.eval(alpha, lambda a: 255 - a)
                    else:
                        mask = m_im.convert("L").copy()
        else:
            payload = await request.json()
            prompt = str(payload.get("prompt", "")).strip()
            model_id = str(payload.get("model", "qwen-image-2.1-turbo")).strip() or "qwen-image-2.1-turbo"
            size = str(payload.get("size", ""))
            quality = str(payload.get("quality", "exact"))
            response_format = str(payload.get("response_format", "b64_json"))
            n = max(1, min(4, int(payload.get("n", 1))))
            strength = float(payload.get("strength", 1.0))
            auto_mask_q = payload.get("auto_mask") or None
            raw_imgs = payload.get("images") or ([payload["image"]] if payload.get("image") else [])
            images = [_decode_b64_image(s) for s in raw_imgs]
            if payload.get("mask"):
                mask = _decode_b64_image(payload["mask"])

        if not prompt:
            raise HTTPException(status_code=400, detail="Missing required `prompt` field.")
        if not images:
            raise HTTPException(status_code=400, detail="Missing required `image` field.")

        width: int | None = None
        height: int | None = None
        if size and "x" in size.lower():
            try:
                w_str, h_str = size.lower().split("x", 1)
                width, height = int(w_str), int(h_str)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid size format: {size}") from exc

        preset_map = {"low": "fast", "standard": "balanced", "hd": "exact", "fast": "fast", "balanced": "balanced", "exact": "exact"}
        preset_id = preset_map.get(quality.lower(), "exact")

        data = []
        for _ in range(n):
            rec = engine.edit(
                prompt=prompt,
                images=images,
                model_id=model_id,
                mask_image=mask,
                auto_mask=auto_mask_q,
                strength=strength,
                width=width,
                height=height,
                preset_id=preset_id,
            )
            if response_format == "url":
                data.append({"url": rec["url"], "revised_prompt": rec.get("rewritten_prompt") or prompt})
            else:
                raw = (engine.outputs_root / rec["filename"]).read_bytes()
                data.append({
                    "b64_json": base64.b64encode(raw).decode("ascii"),
                    "revised_prompt": rec.get("rewritten_prompt") or prompt,
                })

        return {"created": int(time.time()), "data": data}

    @app.post("/v1/videos/generations")
    def openai_videos_generations(req: OpenAIVideoRequest):
        """OpenAI-compatible synchronized audio-video generation endpoint (MiniMax-H3)."""
        try:
            w_str, h_str = req.size.lower().split("x", 1)
            width, height = int(w_str), int(h_str)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid size format: {req.size}") from exc

        preset_map = {"low": "fast", "fast": "fast", "standard": "fast", "hd": "exact", "exact": "exact"}
        preset_id = preset_map.get(req.quality.lower(), "fast")
        num_frames = max(22, int(round(req.seconds * 24.0)))
        rec = engine.generate(
            prompt=req.prompt,
            model_id=req.model,
            width=width,
            height=height,
            preset_id=preset_id,
            seed=req.seed,
            num_frames=num_frames,
            fps=24,
            audio_prompt=req.audio_prompt,
        )
        return {
            "created": int(time.time()),
            "data": [
                {
                    "id": rec["id"],
                    "url": rec["url"],
                    "poster_url": rec.get("poster_url"),
                    "duration_s": rec.get("duration_s"),
                    "num_frames": rec.get("num_frames"),
                    "fps": rec.get("fps", 24),
                    "has_audio": rec.get("has_audio", True),
                    "telemetry": rec.get("telemetry"),
                }
            ],
        }

    return app
