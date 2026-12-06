"""API route and OpenAI compatibility smoke tests."""

from pathlib import Path
from fastapi.testclient import TestClient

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

        res_models = client.get("/api/models")
        assert res_models.status_code == 200
        ids = [m["id"] for m in res_models.json()["models"]]
        assert "qwen-image-2.1-turbo" in ids
        assert "z-image-turbo" in ids

        res_gallery = client.get("/api/gallery")
        assert res_gallery.status_code == 200
        assert res_gallery.json()["items"] == []

        # Invalid OpenAI size format should return 400 cleanly
        res_bad = client.post(
            "/v1/images/generations",
            json={"model": "qwen-image-2.1-turbo", "prompt": "test", "size": "badsize"},
        )
        assert res_bad.status_code == 400
