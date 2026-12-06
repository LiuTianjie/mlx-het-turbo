"""API route, OpenAI compatibility, and stdio MCP server smoke tests."""

import io
import json
from pathlib import Path
from fastapi.testclient import TestClient

from mlx_het_turbo import mcp_server
from mlx_het_turbo.server.app import create_app


def test_studio_and_api_routes(tmp_path: Path):
    (tmp_path / "models").mkdir()
    app = create_app(tmp_path, autoload_model=None)
    with TestClient(app) as client:
        res_ui = client.get("/")
        assert res_ui.status_code == 200
        assert "mlx-het-turbo" in res_ui.text

        res_status = client.get("/api/status")
        assert res_status.status_code == 200
        st = res_status.json()
        assert st["state"] == "idle"
        assert "hardware" in st
        assert "mcp_command" in st
        assert "progress" in st

        res_models = client.get("/api/models")
        assert res_models.status_code == 200
        ids = [m["id"] for m in res_models.json()["models"]]
        assert "qwen-image-2.1-turbo" in ids
        assert "z-image-turbo" in ids

        res_gallery = client.get("/api/gallery")
        assert res_gallery.status_code == 200
        assert res_gallery.json()["items"] == []

        res_oai_models = client.get("/v1/models")
        assert res_oai_models.status_code == 200
        assert res_oai_models.json()["object"] == "list"
        assert len(res_oai_models.json()["data"]) == 2

        res_unload = client.post("/api/models/unload")
        assert res_unload.status_code == 200
        assert res_unload.json()["state"] == "idle"

        # Invalid OpenAI size format should return 400 cleanly
        res_bad = client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "test", "size": "badsize"},
        )
        assert res_bad.status_code == 400


def test_mcp_stdio_handshake_and_tools(monkeypatch):
    req_lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "unknown/method", "params": {}}),
    ]) + "\n"
    buf_out = io.StringIO()
    monkeypatch.setattr(mcp_server.sys, "stdin", io.StringIO(req_lines))
    monkeypatch.setattr(mcp_server.sys, "stdout", buf_out)

    mcp_server.serve_mcp_stdio(server_url="http://127.0.0.1:8088", outputs_dir="outputs")

    responses = [json.loads(line) for line in buf_out.getvalue().strip().splitlines()]
    assert len(responses) == 3
    assert responses[0]["result"]["serverInfo"]["name"] == "mlx-het-turbo"
    tool_names = [t["name"] for t in responses[1]["result"]["tools"]]
    assert tool_names == ["list_image_models", "generate_local_image"]
    assert responses[2]["error"]["code"] == -32601
