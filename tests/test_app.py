import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defectsvc import HEIGHT, WIDTH
from defectsvc.app import create_app


def png(value: float, size=(WIDTH, HEIGHT)) -> bytes:
    b = io.BytesIO()
    Image.fromarray(np.full((size[1], size[0]), int(value * 255), dtype=np.uint8)).save(b, "PNG")
    return b.getvalue()


@pytest.fixture
def client(model_dir):
    with TestClient(create_app(model_dir.parent.parent / "tiny" / "1")) as c:
        yield c


def post(c, data, name="a.png", **params):
    return c.post("/v1/inspect", files={"file": (name, data, "image/png")}, params=params)


def test_inspect_returns_masks_and_model_version(client):
    r = post(client, png(0.9))
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "tiny/1" and body["demo_model"] is True
    assert body["classes"]["defect_a"]["present"] is True
    assert body["classes"]["defect_b"]["present"] is False
    assert body["classes"]["defect_a"]["rle"] == f"1 {HEIGHT * WIDTH}"


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "alive"}
    assert client.get("/readyz").json()["model"] == "tiny/1"


@pytest.mark.parametrize(
    ("data", "params", "status"),
    [
        (b"GIF89a" + b"0" * 40, {}, 415),
        (b"\x89PNG\r\n\x1a\n" + b"0" * 40, {}, 422),
        (png(0.5, (400, 64)), {}, 422),
        (b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024), {}, 413),
    ],
)
def test_bad_inputs_get_4xx(client, data, params, status):
    assert post(client, data, **params).status_code == status


def test_resize_accepts_other_sizes(client):
    assert post(client, png(0.9, (400, 64)), resize="true").status_code == 200


def test_missing_file_is_422(client):
    assert client.post("/v1/inspect").status_code == 422


def test_batch_limit_and_results_in_order(client):
    files = [
        ("files", (f"{i}.png", png(0.9 if i % 2 == 0 else 0.1), "image/png")) for i in range(6)
    ]
    r = client.post("/v1/inspect/batch", files=files)
    assert r.status_code == 200
    present = [x["classes"]["defect_a"]["present"] for x in r.json()["results"]]
    assert present == [True, False, True, False, True, False]
    too_many = [("files", ("x.png", png(0.5), "image/png"))] * 33
    assert client.post("/v1/inspect/batch", files=too_many).status_code == 413


def test_concurrent_requests_each_get_their_own_answer(client):
    def one(i):
        r = post(client, png(0.9 if i % 2 == 0 else 0.1))
        return r.json()["classes"]["defect_a"]["present"]

    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(one, range(48)))
    assert out == [i % 2 == 0 for i in range(48)]


def test_metrics_count_requests_and_batches(client):
    post(client, png(0.9))
    post(client, b"junk")
    text = client.get("/metrics").text
    assert 'inspect_requests_total{status="200"} 1.0' in text
    assert 'inspect_requests_total{status="415"} 1.0' in text
    assert "batch_size_count 1.0" in text and "queue_depth 0.0" in text


def test_huge_body_is_refused_before_it_is_read(client):
    big = b"0" * (33 * 2 * 1024 * 1024)
    r = client.post("/v1/inspect", files={"file": ("a.png", big, "image/png")})
    assert r.status_code == 413


def test_streamed_body_without_length_is_cut_off(client):
    def chunks():
        for _ in range(40):
            yield b"0" * (2 * 1024 * 1024)

    r = client.post(
        "/v1/inspect", content=chunks(), headers={"content-type": "multipart/form-data; boundary=x"}
    )
    assert r.status_code == 413
