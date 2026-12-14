import numpy as np
import pytest
from fastapi.testclient import TestClient

from defectsvc import CLASSES, HEIGHT, WIDTH
from defectsvc import rle as rle_codec
from defectsvc.app import create_app
from defectsvc.review import Gate, MemoryReviewStore
from test_app import png, post

AUTH = {"Authorization": "Bearer s3cret"}


@pytest.fixture
def parts(model_dir, tmp_path):
    store = MemoryReviewStore(tmp_path / "img")
    gate = Gate(store, threshold=0.3, rate=1.0, window=100)
    app = create_app(
        model_dir, admin_token="s3cret", review_store=store, review_gate=gate,
        snapshot_dir=tmp_path / "snaps",
    )  # fmt: skip
    with TestClient(app) as c:
        yield c, store, tmp_path


def test_uncertain_images_reach_the_queue_and_certain_ones_do_not(parts):
    c, store, _ = parts
    post(c, png(0.9))  # tiny model: pixels far from 0.5 are sure, so nothing queued
    assert store.counts()["queued"] == 0
    post(c, png(0.5))  # on the boundary
    assert store.counts()["queued"] == 1


def test_review_endpoints_need_the_token(parts):
    c, *_ = parts
    assert c.get("/review/v1/next").status_code == 401
    assert c.get("/review/v1/next", headers=AUTH).status_code == 200


def test_page_and_assets_are_served(parts):
    c, *_ = parts
    page = c.get("/review")
    assert page.status_code == 200 and "Review queue" in page.text
    assert c.get("/review/static/review.js").status_code == 200
    assert c.get("/review/static/..%2fapp.py").status_code == 404


def test_full_loop_next_image_correct_snapshot(parts):
    c, store, tmp = parts
    post(c, png(0.5))
    nxt = c.get("/review/v1/next", headers=AUTH).json()
    item = nxt["item"]
    assert nxt["counts"]["queued"] == 1 and nxt["demo_model"] is True
    img = c.get(f"/review/v1/items/{item['id']}/image", headers=AUTH)
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"

    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    m[10:20, 30:60] = 1
    masks = {k: "" for k in CLASSES} | {"defect_b": rle_codec.encode(m)}
    r = c.post(
        f"/review/v1/items/{item['id']}/decision", headers=AUTH,
        json={"status": "corrected", "masks": masks, "labeller": "ana"},
    )  # fmt: skip
    assert r.status_code == 200 and r.json()["final"]["defect_b"] == masks["defect_b"]
    assert c.get("/review/v1/next", headers=AUTH).json()["item"] is None

    s1 = c.post("/review/v1/snapshot", headers=AUTH).json()
    s2 = c.post("/review/v1/snapshot", headers=AUTH).json()
    assert s1 == s2 and s1["count"] == 1 and s1["exported"] is True
    assert (tmp / "snaps" / s1["id"] / "manifest.json").is_file()
    assert 'review_items{status="corrected"} 1.0' in c.get("/metrics").text


@pytest.mark.parametrize(
    "body",
    [
        {"status": "corrected", "labeller": "a"},
        {"status": "corrected", "labeller": "a", "masks": {"defect_a": ""}},
        {"status": "corrected", "labeller": "a", "masks": {k: "1 99999999" for k in CLASSES}},
        {"status": "approved", "labeller": "a"},
    ],
)
def test_bad_decisions_are_422_and_leave_the_item_queued(parts, body):
    c, store, _ = parts
    post(c, png(0.5))
    item = c.get("/review/v1/next", headers=AUTH).json()["item"]
    r = c.post(f"/review/v1/items/{item['id']}/decision", headers=AUTH, json=body)
    assert r.status_code == 422
    assert store.counts()["queued"] == 1


def test_deciding_twice_is_a_conflict_and_unknown_is_404(parts):
    c, *_ = parts
    post(c, png(0.5))
    item = c.get("/review/v1/next", headers=AUTH).json()["item"]
    url = f"/review/v1/items/{item['id']}/decision"
    assert (
        c.post(url, headers=AUTH, json={"status": "accepted", "labeller": "a"}).status_code == 200
    )
    assert (
        c.post(url, headers=AUTH, json={"status": "accepted", "labeller": "b"}).status_code == 409
    )
    assert (
        c.post(
            "/review/v1/items/" + "0" * 64 + "/decision",
            headers=AUTH,
            json={"status": "skipped", "labeller": "a"},
        ).status_code
        == 404
    )
    assert c.get("/review/v1/items/not-a-hash/image", headers=AUTH).status_code == 404
