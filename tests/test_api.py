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
        assert "flux1-schnell-turbo" in ids

        res_hw = client.get("/api/hardware")
        assert res_hw.status_code == 200
        hw_body = res_hw.json()
        assert "chip" in hw_body and "chip_label" in hw_body

        res_gallery = client.get("/api/gallery")
        assert res_gallery.status_code == 200
        assert res_gallery.json()["items"] == []

        res_oai_models = client.get("/v1/models")
        assert res_oai_models.status_code == 200
        assert res_oai_models.json()["object"] == "list"
        assert len(res_oai_models.json()["data"]) == 3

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
    assert tool_names == [
        "list_image_models",
        "generate_local_image",
        "get_hardware_telemetry",
        "calibrate_apple_silicon",
        "unload_model",
        "list_recent_images",
    ]
    assert responses[2]["error"]["code"] == -32601


def test_engine_pins_mlx_compiled_ops_to_single_worker_thread(tmp_path: Path):
    """Regression test for `RuntimeError: There is no Stream(cpu, 1) in current thread`."""
    import threading
    import mlx.core as mx
    from mlx_het_turbo.engine import ResidentEngine

    (tmp_path / "models").mkdir()
    engine = ResidentEngine(tmp_path)
    tids: list[int] = []
    compiled_fn = None

    def _compile_step():
        nonlocal compiled_fn
        tids.append(threading.get_ident())
        compiled_fn = mx.compile(lambda x: x * 2.0 + 1.0)
        out = compiled_fn(mx.ones((4, 4)))
        mx.eval(out)
        return float(out[0, 0].item())

    def _run_step():
        tids.append(threading.get_ident())
        out = compiled_fn(mx.ones((4, 4)) * 3.0)
        mx.eval(out)
        return float(out[0, 0].item())

    results: list[float] = []
    t1 = threading.Thread(target=lambda: results.append(engine._run_on_worker(_compile_step)))
    t1.start()
    t1.join()
    t2 = threading.Thread(target=lambda: results.append(engine._run_on_worker(_run_step)))
    t2.start()
    t2.join()

    assert results == [3.0, 7.0]
    assert tids[0] == tids[1] == engine._worker_tid

