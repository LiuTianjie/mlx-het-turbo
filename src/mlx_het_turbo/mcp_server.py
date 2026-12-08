"""Lightweight zero-dependency stdio MCP (Model Context Protocol) server for mlx-het-turbo.

Allows Claude Code, Cursor, Codex, Antigravity, and any MCP-compatible AI agent to
generate local images directly via your resident mlx-het-turbo server (or on-demand).

Usage:
    mlx-het-turbo mcp --server-url http://127.0.0.1:8088
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any


TOOLS = [
    {
        "name": "list_image_models",
        "description": "List available local Apple Silicon image generation models (Qwen-Image-2.1-Turbo, Z-Image-Turbo, FLUX.1-schnell-Turbo) and engine status.",
        "inputSchema": {
            "type": "object",
            "properties": {},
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
                    "serverInfo": {"name": "mlx-het-turbo", "version": "0.4.0"},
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
