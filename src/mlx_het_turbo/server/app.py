"""FastAPI application for mlx-het-turbo Studio + OpenAI-compatible /v1/images/generations."""

from __future__ import annotations

import base64
import io
import os
import signal
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mlx_het_turbo.engine import ResidentEngine


class LoadModelRequest(BaseModel):
    model_id: str


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    model_id: str | None = None
    preset_id: str | None = None
    width: int | None = Field(default=None, ge=256, le=1536)
    height: int | None = Field(default=None, ge=256, le=1536)
    seed: int | None = Field(default=None, ge=-1)


class OpenAIImageRequest(BaseModel):
    model: str = "qwen-image-2.1-turbo"
    prompt: str = Field(..., min_length=1, max_length=4000)
    n: int = Field(default=1, ge=1, le=4)
    size: str = "768x768"
    quality: str = "balanced"
    response_format: Literal["b64_json", "url"] = "b64_json"


def create_app(project_root: Path, autoload_model: str | None = "qwen-image-2.1-turbo") -> FastAPI:
    engine = ResidentEngine(project_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        pid_file = project_root / ".mlx_het_turbo.pid"
        try:
            pid_file.write_text(str(os.getpid()), encoding="utf-8")
        except Exception:
            pass
        if autoload_model and engine.is_model_downloaded(autoload_model):
            # Warm up in background so the UI loads immediately with live status indicator
            threading.Thread(target=engine.load_model, args=(autoload_model,), daemon=True).start()
        try:
            yield
        finally:
            engine.shutdown()
            pid_file.unlink(missing_ok=True)

    app = FastAPI(title="mlx-het-turbo", version="0.4.0", lifespan=lifespan)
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

        chip = detect_chip_profile()
        calibrated = load_calibrated_profile(chip)
        return {
            "chip": asdict(chip),
            "chip_label": chip.label,
            "calibrated": asdict(calibrated) if calibrated is not None else None,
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
        info = engine.shutdown()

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
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"{type(exc).__name__}: {exc}", "traceback": engine._last_traceback},
            ) from exc

    @app.get("/api/gallery")
    async def gallery(limit: int = 30):
        return {"items": engine.list_gallery(limit=limit)}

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

    return app
