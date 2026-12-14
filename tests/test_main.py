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
