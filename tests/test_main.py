import pytest
from fastapi.testclient import TestClient

from defectsvc.main import build_app
from test_app import png, post


def test_build_app_from_env(model_dir):
    env = {"MODELS_ROOT": str(model_dir.parent.parent), "DEFAULT_MODEL": "tiny/1"}
    with TestClient(build_app(env)) as c:
        assert post(c, png(0.9)).json()["model"] == "tiny/1"
        assert c.get("/admin/v1/state").status_code == 404


def test_default_model_is_required():
    with pytest.raises(SystemExit):
        build_app({})


def test_review_loop_is_served_when_configured(model_dir, tmp_path):
    env = {
        "MODELS_ROOT": str(model_dir.parent.parent),
        "DEFAULT_MODEL": "tiny/1",
        "ADMIN_TOKEN": "tok",
        "REVIEW_DIR": str(tmp_path / "review"),
        "REVIEW_THRESHOLD": "0.0",
        "REVIEW_RATE": "1",
    }
    auth = {"Authorization": "Bearer tok"}
    with TestClient(build_app(env)) as c:
        assert c.get("/review/v1/next").status_code == 401
        assert c.get("/review/v1/next", headers=auth).status_code == 200
        assert post(c, png(0.9)).status_code == 200
        body = c.get("/review/v1/next", headers=auth)
        assert body.status_code == 200 and body.json()["item"]["model"] == "tiny/1"


def test_review_loop_is_off_by_default(model_dir):
    env = {
        "MODELS_ROOT": str(model_dir.parent.parent),
        "DEFAULT_MODEL": "tiny/1",
        "ADMIN_TOKEN": "t",
    }
    with TestClient(build_app(env)) as c:
        assert c.get("/review/v1/next", headers={"Authorization": "Bearer t"}).status_code == 404


def test_ort_threads_setting_is_accepted(model_dir):
    env = {
        "MODELS_ROOT": str(model_dir.parent.parent),
        "DEFAULT_MODEL": "tiny/1",
        "ORT_THREADS": "2",
    }
    with TestClient(build_app(env)) as c:
        assert post(c, png(0.9)).status_code == 200


def test_review_stores_the_decoded_png_even_for_a_jpeg_upload(model_dir, tmp_path):
    import io

    import numpy as np
    from PIL import Image

    env = {
        "MODELS_ROOT": str(model_dir.parent.parent), "DEFAULT_MODEL": "tiny/1",
        "ADMIN_TOKEN": "tok", "REVIEW_DIR": str(tmp_path / "r"),
        "REVIEW_THRESHOLD": "0.0", "REVIEW_RATE": "1",
    }  # fmt: skip
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 400), 230, dtype=np.uint8)).save(buf, "JPEG")
    with TestClient(build_app(env)) as c:
        r = c.post("/v1/inspect", params={"resize": "true"},
                   files={"file": ("a.jpg", buf.getvalue(), "image/jpeg")})  # fmt: skip
        assert r.status_code == 200
        item = c.get("/review/v1/next", headers={"Authorization": "Bearer tok"}).json()["item"]
        img = c.get(f"/review/v1/items/{item['id']}/image", headers={"Authorization": "Bearer tok"})
        stored = Image.open(io.BytesIO(img.content))
        assert stored.format == "PNG" and stored.size == (800, 128)
