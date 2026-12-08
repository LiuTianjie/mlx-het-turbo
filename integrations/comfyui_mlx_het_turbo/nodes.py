"""ComfyUI node definitions communicating with a local mlx-het-turbo HTTP server."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_SERVER_URL = "http://127.0.0.1:8088"
SUPPORTED_MODELS = [
    "z-image-turbo",
    "qwen-image-2.1-turbo",
    "flux1-schnell-turbo",
]
SUPPORTED_PRESETS = [
    "fast",
    "balanced",
    "exact",
    "turbo",
]


def _normalize_server_url(server_url: str) -> str:
    url = (server_url or DEFAULT_SERVER_URL).strip().rstrip("/")
    if not url:
        return DEFAULT_SERVER_URL
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    return url


def _http_request(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json, image/png, */*"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"mlx-het-turbo server returned HTTP {exc.code} for {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach mlx-het-turbo server at {url}. "
            "Start it first with `mlx-het-turbo serve --host 127.0.0.1 --port 8088`."
        ) from exc


def http_get_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    raw = _http_request(url, payload=None, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    raw = _http_request(url, payload=payload, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def http_get_bytes(url: str, timeout: float = 60.0) -> bytes:
    return _http_request(url, payload=None, timeout=timeout)


def decode_png_to_comfy_image(png_bytes: bytes, prefer_torch: bool = True) -> Any:
    """Decode PNG/image bytes into a ComfyUI `IMAGE` tensor of shape `[1, H, W, 3]`, float32 in `[0, 1]`.

    Returns a `torch.Tensor` when PyTorch is available and `prefer_torch=True`, otherwise falls back
    to a contiguous `numpy.ndarray` with the identical `[1, H, W, 3]` float32 `[0, 1]` contract.
    """
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    batch = np.ascontiguousarray(np.clip(arr[None, :, :, :], 0.0, 1.0), dtype=np.float32)
    if prefer_torch:
        try:
            import torch

            return torch.from_numpy(batch)
        except ImportError:
            pass
    return batch


class MLXHetTurboGenerate:
    """Generate an image via a resident mlx-het-turbo Metal GPU + ANE server."""

    CATEGORY = "mlx-het-turbo"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "telemetry_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A cinematic photograph of a neon-lit Kyoto alley in the rain, 85mm lens",
                    },
                ),
                "model_id": (SUPPORTED_MODELS, {"default": "z-image-turbo"}),
                "preset_id": (SUPPORTED_PRESETS, {"default": "fast"}),
                "width": ("INT", {"default": 768, "min": 256, "max": 1536, "step": 64}),
                "height": ("INT", {"default": 768, "min": 256, "max": 1536, "step": 64}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
            "optional": {
                "timeout_s": ("FLOAT", {"default": 300.0, "min": 10.0, "max": 1800.0, "step": 10.0}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt: str,
        model_id: str,
        preset_id: str,
        width: int,
        height: int,
        seed: int,
        server_url: str,
        timeout_s: float = 300.0,
    ) -> Any:
        if seed < 0:
            return float("nan")
        return (prompt, model_id, preset_id, width, height, seed, _normalize_server_url(server_url))

    def generate(
        self,
        prompt: str,
        model_id: str = "z-image-turbo",
        preset_id: str = "fast",
        width: int = 768,
        height: int = 768,
        seed: int = -1,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_s: float = 300.0,
    ) -> tuple[Any, str]:
        base = _normalize_server_url(server_url)
        payload = {
            "prompt": prompt,
            "model_id": model_id,
            "preset_id": preset_id,
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
        }
        record = http_post_json(f"{base}/api/generate", payload=payload, timeout=float(timeout_s))

        image_rel = record.get("url")
        if not image_rel:
            filename = record.get("filename")
            if filename:
                image_rel = f"/outputs/{filename}"
            else:
                raise RuntimeError(f"Server response missing image URL/filename: {record}")

        image_url = urllib.parse.urljoin(f"{base}/", str(image_rel))
        png_bytes = http_get_bytes(image_url, timeout=min(float(timeout_s), 120.0))
        image_tensor = decode_png_to_comfy_image(png_bytes, prefer_torch=True)

        telemetry_out = {
            "id": record.get("id"),
            "filename": record.get("filename"),
            "url": image_url,
            "model_id": record.get("model_id", model_id),
            "preset_id": record.get("preset_id", preset_id),
            "width": record.get("width", int(width)),
            "height": record.get("height", int(height)),
            "seed": record.get("seed", int(seed)),
            "telemetry": record.get("telemetry", {}),
        }
        return (image_tensor, json.dumps(telemetry_out, ensure_ascii=False, indent=2))


class MLXHetTurboStatus:
    """Query live state, loaded model, and ANE acceleration telemetry from mlx-het-turbo."""

    CATEGORY = "mlx-het-turbo"
    FUNCTION = "check_status"
    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("state", "active_model", "ane_active", "status_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
            "optional": {
                "timeout_s": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 60.0, "step": 1.0}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, server_url: str, timeout_s: float = 10.0) -> Any:
        return float("nan")

    def check_status(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_s: float = 10.0,
    ) -> tuple[str, str, bool, str]:
        base = _normalize_server_url(server_url)
        try:
            data = http_get_json(f"{base}/api/status", timeout=float(timeout_s))
            state = str(data.get("state", "unknown"))
            active_model = str(data.get("active_model") or "")
            ane_active = bool(data.get("ane_active", False))
            return (state, active_model, ane_active, json.dumps(data, ensure_ascii=False, indent=2))
        except Exception as exc:
            offline = {
                "state": "offline",
                "server_url": base,
                "error": str(exc),
            }
            return ("offline", "", False, json.dumps(offline, ensure_ascii=False, indent=2))


NODE_CLASS_MAPPINGS: dict[str, type[Any]] = {
    "MLXHetTurboGenerate": MLXHetTurboGenerate,
    "MLXHetTurboStatus": MLXHetTurboStatus,
}

NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "MLXHetTurboGenerate": "MLX Het Turbo Generate (GPU+ANE)",
    "MLXHetTurboStatus": "MLX Het Turbo Status",
}
