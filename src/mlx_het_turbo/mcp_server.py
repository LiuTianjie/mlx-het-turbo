"""Lightweight zero-dependency stdio MCP (Model Context Protocol) server for mlx-het-turbo.

Allows Claude Code, Cursor, Codex, Antigravity, and any MCP-compatible AI agent to
generate local images directly via your resident mlx-het-turbo server (or on-demand).

Usage:
    mlx-het-turbo mcp --server-url http://127.0.0.1:8088
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request
from typing import Any


TOOLS = [
    {
        "name": "list_image_models",
        "description": "List available local Apple Silicon image & audio-video models (Qwen-Image-2.1-Turbo, MiniMax-H3-Turbo, Z-Image-Turbo, FLUX.1-schnell-Turbo) and engine status.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "generate_local_video",
        "description": "Generate a cinema-grade synchronized video + 32 kHz stereo audio MP4 locally on Apple Silicon using MiniMax-H3-Turbo (Sol-H3-VAE + Zero-Swap GPU/ANE).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed visual scene prompt (or MiniMax-H3 multimodal prompt).",
                },
                "audio_prompt": {
                    "type": "string",
                    "description": "Optional ambient soundscape / foley description synchronized at 32 kHz stereo.",
                },
                "model_id": {
                    "type": "string",
                    "enum": ["minimax-h3-turbo"],
                    "default": "minimax-h3-turbo",
                },
                "preset_id": {
                    "type": "string",
                    "enum": ["fast", "exact"],
                    "default": "fast",
                    "description": "fast = 4-step v1.3 (~5.8m on M3 Max); exact = 8-step v1.2 (~10.7m).",
                },
                "width": {"type": "integer", "default": 960},
                "height": {"type": "integer", "default": 544},
                "num_frames": {"type": "integer", "default": 73, "description": "Snapped to 17*n+5 (56=2.3s, 73=3.0s, 124=5.2s)."},
                "seed": {"type": "integer", "default": -1},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "generate_local_image",
        "description": "Generate an image locally on Apple Silicon using mlx-het-turbo and return the saved file path and latency telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed image prompt in Chinese or English.",
                },
                "model_id": {
                    "type": "string",
                    "enum": ["qwen-image-2.1-turbo", "z-image-turbo", "flux1-schnell-turbo"],
                    "default": "qwen-image-2.1-turbo",
                    "description": "Model to use. Qwen-Image-2.1-Turbo excels at typography/realism; Z-Image-Turbo is fastest; FLUX.1-schnell-Turbo is 4-step FLUX.",
                },
                "preset_id": {
                    "type": "string",
                    "enum": ["fast", "balanced", "exact"],
                    "default": "balanced",
                },
                "width": {"type": "integer", "default": 768},
                "height": {"type": "integer", "default": 768},
                "seed": {"type": "integer", "default": -1},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "edit_local_image",
        "description": "Edit or locally inpaint an image on Apple Silicon using Qwen-Image-2.1-Turbo (supports brush/box mask PNG, VLM auto_mask object grounding, multi-reference images, and partial strength).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Edit instruction in Chinese or English.",
                },
                "image_path": {
                    "type": "string",
                    "description": "Absolute or local path to the source image to edit (optional if source_image_id is provided).",
                },
                "source_image_id": {
                    "type": "string",
                    "description": "Gallery image ID to edit directly without uploading.",
                },
                "mask_path": {
                    "type": "string",
                    "description": "Optional path to grayscale mask PNG (white=repaint, black=preserve).",
                },
                "auto_mask": {
                    "type": "string",
                    "description": "Optional object name to automatically locate via Qwen3-VL grounding and mask.",
                },
                "reference_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra reference image paths (up to 9).",
                },
                "strength": {"type": "number", "default": 1.0},
                "preset_id": {"type": "string", "enum": ["fast", "balanced", "exact"], "default": "exact"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "seed": {"type": "integer", "default": -1},
                "enhance_prompt": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_hardware_telemetry",
        "description": "Inspect live Apple Silicon chip microarchitecture (M1–M6+, GPU-NAX, Dual-ANE), active model state, ANE cache status, and calibrated Nash split ratios.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "calibrate_apple_silicon",
        "description": "Run the 5-second on-device Auto-Nash calibrator measuring live Metal GPU (incl. M5/M6 NAX) and CoreML ANE throughput, updating optimal GPU/ANE split ratios.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "unload_model",
        "description": "Immediately unload the resident image generation model from Apple Silicon Unified Memory and release GPU/ANE caches.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "list_recent_images",
        "description": "List recently generated local images from the Studio gallery with prompts, seeds, resolutions, and latency telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "default": 10,
                    "description": "Maximum number of recent gallery records to return (1–50).",
                },
            },
        },
    },
]


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach mlx-het-turbo server at {url}. Start it first with `make serve` or `./start.command`."
        ) from exc


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def serve_mcp_stdio(server_url: str = "http://127.0.0.1:8088", outputs_dir: str = "outputs") -> None:
    base = server_url.rstrip("/")
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mlx-het-turbo", "version": "0.5.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}
            try:
                if tool_name == "list_image_models":
                    res = _http_json(f"{base}/api/models")
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "generate_local_image":
                    res = _http_json(f"{base}/api/generate", payload=args)
                    res["local_path"] = f"{outputs_dir.rstrip('/')}/{res['filename']}"
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "generate_local_video":
                    payload_v = {
                        "prompt": args["prompt"],
                        "model_id": args.get("model_id", "minimax-h3-turbo"),
                        "preset_id": args.get("preset_id", "fast"),
                        "width": int(args.get("width", 960)),
                        "height": int(args.get("height", 544)),
                        "num_frames": int(args.get("num_frames", 73)),
                        "seed": int(args.get("seed", -1)),
                    }
                    if args.get("audio_prompt"):
                        payload_v["audio_prompt"] = str(args["audio_prompt"])
                    res = _http_json(f"{base}/api/generate/video", payload=payload_v, timeout=1800.0)
                    res["local_path"] = f"{outputs_dir.rstrip('/')}/{res['filename']}"
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "edit_local_image":
                    payload: dict[str, Any] = {
                        "prompt": args["prompt"],
                        "preset_id": args.get("preset_id", "exact"),
                        "strength": float(args.get("strength", 1.0)),
                        "seed": int(args.get("seed", -1)),
                        "enhance_prompt": bool(args.get("enhance_prompt", False)),
                    }
                    if args.get("width"):
                        payload["width"] = int(args["width"])
                    if args.get("height"):
                        payload["height"] = int(args["height"])
                    if args.get("auto_mask"):
                        payload["auto_mask"] = str(args["auto_mask"])
                    if args.get("source_image_id"):
                        payload["source_image_id"] = str(args["source_image_id"])
                    if args.get("image_path"):
                        payload["source_image_b64"] = base64.b64encode(Path(args["image_path"]).read_bytes()).decode("ascii")
                    if args.get("mask_path"):
                        payload["mask_image_b64"] = base64.b64encode(Path(args["mask_path"]).read_bytes()).decode("ascii")
                    if args.get("reference_paths"):
                        payload["reference_images_b64"] = [
                            base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in args["reference_paths"]
                        ]
                    res = _http_json(f"{base}/api/edit", payload=payload)
                    res["local_path"] = f"{outputs_dir.rstrip('/')}/{res['filename']}"
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "get_hardware_telemetry":
                    res = _http_json(f"{base}/api/hardware")
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "calibrate_apple_silicon":
                    res = _http_json(f"{base}/api/calibrate", payload={})
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "unload_model":
                    res = _http_json(f"{base}/api/models/unload", payload={})
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                elif tool_name == "list_recent_images":
                    limit = max(1, min(50, int(args.get("limit", 10))))
                    res = _http_json(f"{base}/api/gallery?limit={limit}")
                    text = json.dumps(res, ensure_ascii=False, indent=2)
                else:
                    raise ValueError(f"Unknown tool: {tool_name}")
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": text}]},
                })
            except Exception as exc:
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": str(exc)}],
                    },
                })
        elif req_id is not None:
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
