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
        models = res_models.json()["models"]
        ids = [m["id"] for m in models]
        assert "qwen-image-2.1-turbo" in ids
        assert "minimax-h3-turbo" in ids
        assert "z-image-turbo" in ids
        assert "flux1-schnell-turbo" in ids
        q21 = next(m for m in models if m["id"] == "qwen-image-2.1-turbo")
        assert "edit" in q21["capabilities"]
        assert "inpaint" in q21["capabilities"]
        assert "auto_mask" in q21["capabilities"]
        h3 = next(m for m in models if m["id"] == "minimax-h3-turbo")
        assert h3["modality"] == "video"
        assert "txt2vid" in h3["capabilities"] and "audio_video" in h3["capabilities"]
        assert len(h3["supported_durations"]) >= 3

        res_hw = client.get("/api/hardware")
        assert res_hw.status_code == 200
        hw_body = res_hw.json()
        assert "chip" in hw_body and "chip_label" in hw_body and "video_policy" in hw_body

        res_gallery = client.get("/api/gallery")
        assert res_gallery.status_code == 200
        assert res_gallery.json()["items"] == []

        # Create synthetic gallery items and verify single + batch deletion + traversal guard
        outputs = tmp_path / "outputs"
        for item_id in ("sample_1", "sample_2", "sample_3"):
            (outputs / f"{item_id}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (outputs / f"{item_id}.json").write_text(
                json.dumps({"id": item_id, "filename": f"{item_id}.png", "prompt": "test"}),
                encoding="utf-8",
            )
        assert len(client.get("/api/gallery").json()["items"]) == 3

        res_del_one = client.delete("/api/gallery/sample_1")
        assert res_del_one.status_code == 200
        assert res_del_one.json()["ok"] is True
        assert not (outputs / "sample_1.png").exists()
        assert not (outputs / "sample_1.json").exists()

        res_del_missing = client.delete("/api/gallery/sample_1")
        assert res_del_missing.status_code == 404

        res_del_batch = client.post("/api/gallery/delete", json={"ids": ["sample_2", "sample_3"]})
        assert res_del_batch.status_code == 200
        assert res_del_batch.json()["count"] == 2
        assert client.get("/api/gallery").json()["items"] == []

        res_bad_id = client.post("/api/gallery/delete", json={"ids": ["../outside"]})
        assert res_bad_id.status_code == 400

        # Also verify video gallery item (.mp4 + .poster.jpg + .json) lifecycle
        (outputs / "vid_1.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        (outputs / "vid_1.poster.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (outputs / "vid_1.json").write_text(
            json.dumps({
                "id": "vid_1",
                "media_type": "video",
                "filename": "vid_1.mp4",
                "poster_filename": "vid_1.poster.jpg",
                "model_id": "minimax-h3-turbo",
                "prompt": "Kyoto rain",
            }),
            encoding="utf-8",
        )
        assert len(client.get("/api/gallery").json()["items"]) == 1
        assert client.delete("/api/gallery/vid_1").status_code == 200
        assert not (outputs / "vid_1.mp4").exists() and not (outputs / "vid_1.poster.jpg").exists()

        res_oai_models = client.get("/v1/models")
        assert res_oai_models.status_code == 200
        assert res_oai_models.json()["object"] == "list"
        assert len(res_oai_models.json()["data"]) == 4

        res_unload = client.post("/api/models/unload")
        assert res_unload.status_code == 200
        assert res_unload.json()["state"] == "idle"

        # Invalid OpenAI size format should return 400 cleanly
        res_bad = client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "test", "size": "badsize"},
        )
        assert res_bad.status_code == 400

        # Edit & auto-mask API validation guards
        res_edit_no_src = client.post("/api/edit", json={"prompt": "change lighting"})
        assert res_edit_no_src.status_code == 400
        res_edit_missing_id = client.post("/api/edit", json={"prompt": "change lighting", "source_image_id": "nonexistent"})
        assert res_edit_missing_id.status_code == 404
        res_am_no_src = client.post("/api/auto-mask", json={"query": "jacket"})
        assert res_am_no_src.status_code == 400
        res_oai_edit_missing = client.post("/v1/images/edits", json={"prompt": "change sky"})
        assert res_oai_edit_missing.status_code == 400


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
        "generate_local_video",
        "generate_local_image",
        "edit_local_image",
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


def test_edit_and_automask_routes_end_to_end_mocked(tmp_path: Path, monkeypatch):
    """End-to-end test of /api/edit, /api/auto-mask, and /v1/images/edits (JSON + multipart)."""
    import base64
    from PIL import Image
    from mlx_het_turbo.adapters.base import BaseImageAdapter, GenerationResult, StepTelemetry
    from mlx_het_turbo.adapters.qwen21_turbo import QWEN21_SPEC
    import mlx_het_turbo.engine as engine_mod

    (tmp_path / "models").mkdir()

    class _MockEditAdapter(BaseImageAdapter):
        spec = QWEN21_SPEC

        def load(self, models_root, progress_cb=None):
            pass

        def warmup(self):
            return 0.01

        def generate(self, prompt, width, height, seed, preset_id=None, progress_cb=None):
            return GenerationResult(
                image=Image.new("RGB", (width, height), (40, 80, 120)),
                seed=seed,
                width=width,
                height=height,
                model_id=self.spec.id,
                preset_id=preset_id or "exact",
                prompt=prompt,
                telemetry=StepTelemetry(0.1, 0.2, 0.05, 0.35, 1.0, 4, 8),
            )

        def edit(self, prompt, images, seed, width=None, height=None, preset_id=None, mask_image=None,
                 auto_mask=None, mask_feather=8, strength=1.0, enhance_prompt=False, progress_cb=None):
            w = width or images[0].width
            h = height or images[0].height
            return GenerationResult(
                image=Image.new("RGB", (w, h), (220, 150, 80)),
                seed=seed,
                width=w,
                height=h,
                model_id=self.spec.id,
                preset_id=preset_id or "exact",
                prompt=prompt,
                mode="inpaint" if (mask_image is not None or auto_mask) else "edit",
                mask_used=mask_image is not None or bool(auto_mask),
                strength=strength,
                telemetry=StepTelemetry(0.1, 0.5, 0.05, 0.65, 2.0, 8, 8, prefix_cache_hit=True),
            )

        def auto_mask(self, image, query, width=None, height=None):
            w = width or image.width
            h = height or image.height
            return Image.new("L", (w, h), 128), (0.2, 0.2, 0.8, 0.8)

        def unload(self):
            pass

    monkeypatch.setitem(engine_mod.ADAPTER_REGISTRY, "qwen-image-2.1-turbo", _MockEditAdapter)
    monkeypatch.setattr(engine_mod.ResidentEngine, "is_model_downloaded", lambda self, mid: mid == "qwen-image-2.1-turbo")

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
    src_bytes = buf.getvalue()
    src_b64 = "data:image/png;base64," + base64.b64encode(src_bytes).decode("ascii")

    mbuf = io.BytesIO()
    Image.new("L", (64, 64), 255).save(mbuf, format="PNG")
    mask_b64 = "data:image/png;base64," + base64.b64encode(mbuf.getvalue()).decode("ascii")

    app = create_app(tmp_path, autoload_model=None)
    with TestClient(app) as client:
        # 1. /api/auto-mask
        r_am = client.post("/api/auto-mask", json={"query": "jacket", "source_image_b64": src_b64, "width": 512, "height": 512})
        assert r_am.status_code == 200
        am_body = r_am.json()
        assert am_body["ok"] is True
        assert am_body["bbox"] == [0.2, 0.2, 0.8, 0.8]
        assert am_body["mask_b64"].startswith("data:image/png;base64,")

        # 2. /api/edit with mask
        r_ed = client.post("/api/edit", json={
            "prompt": "make jacket red",
            "source_image_b64": src_b64,
            "mask_image_b64": mask_b64,
            "width": 512,
            "height": 512,
            "strength": 0.85,
            "seed": 7,
        })
        assert r_ed.status_code == 200
        ed_body = r_ed.json()
        assert ed_body["mode"] == "inpaint"
        assert ed_body["mask_used"] is True
        assert ed_body["telemetry"]["prefix_cache_hit"] is True

        # 3. Edit directly from gallery item id!
        r_ed2 = client.post("/api/edit", json={
            "prompt": "add warm rim light",
            "source_image_id": ed_body["id"],
            "width": 512,
            "height": 512,
        })
        assert r_ed2.status_code == 200
        assert r_ed2.json()["source_image_id"] == ed_body["id"]

        # 4. OpenAI /v1/images/edits via multipart/form-data (stdlib parser, zero python-multipart!)
        r_oai = client.post(
            "/v1/images/edits",
            data={"prompt": "cinematic golden hour", "model": "qwen-image-2.1-turbo", "size": "512x512", "response_format": "url"},
            files={"image": ("src.png", src_bytes, "image/png"), "mask": ("mask.png", mbuf.getvalue(), "image/png")},
        )
        assert r_oai.status_code == 200
        oai_body = r_oai.json()
        assert len(oai_body["data"]) == 1
        assert oai_body["data"][0]["url"].startswith("/outputs/")


def test_server_default_no_forced_preload(tmp_path: Path):
    """Verify `create_app(root)` defaults to instant on-demand startup (no forced model preload)."""
    app = create_app(tmp_path)
    with TestClient(app) as client:
        r = client.get("/api/status")
        assert r.status_code == 200
        body = r.json()
        assert body["state"] == "idle"
        assert body["active_model"] is None



