import numpy as np
import pytest
from fastapi.testclient import TestClient

from defectsvc.app import create_app
from defectsvc.drift import build_profile, save_profile
from test_app import png, post


@pytest.fixture
def drift_dir(model_dir):
    rng = np.random.default_rng(0)
    rows = [{"brightness": float(b)} for b in rng.uniform(0.4, 0.6, 400)]
    save_profile(build_profile(rows), model_dir / "drift_profile.json")
    return model_dir


def psi_metric(c):
    for line in c.get("/metrics").text.splitlines():
        if line.startswith('drift_psi{feature="brightness"}'):
            return float(line.split()[-1])
    return None


def run(model_dir, values):
    app = create_app(model_dir, drift_window=150, drift_min_rows=100)
    with TestClient(app) as c:
        for v in values:
            assert post(c, png(v)).status_code == 200
        return psi_metric(c)


def test_shifted_inputs_raise_the_gauge(drift_dir):
    assert run(drift_dir, [0.9] * 150) > 0.25


def test_inputs_like_the_reference_keep_it_low(drift_dir):
    values = np.random.default_rng(1).uniform(0.4, 0.6, 150)
    assert run(drift_dir, values) < 0.25


def test_no_profile_means_no_drift_series(model_dir):
    assert run(model_dir, [0.9] * 150) is None
