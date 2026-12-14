import hashlib
import json
import os

import numpy as np
import pytest

from defectsvc import CLASSES, HEIGHT, WIDTH
from defectsvc import rle as rle_codec
from defectsvc.review import (
    ACCEPTED,
    CORRECTED,
    QUEUED,
    SKIPPED,
    Gate,
    Item,
    MemoryReviewStore,
    PgReviewStore,
    ReviewError,
    export_snapshot,
    snapshot,
)

DSN = os.environ.get("DEFECT_TEST_DSN")
EMPTY = {c: "" for c in CLASSES}


def block(x0, x1):
    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    m[:, x0:x1] = 1
    return rle_codec.encode(m)


@pytest.fixture(params=["memory", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryReviewStore(tmp_path / "img")
    if not DSN:
        pytest.skip("set DEFECT_TEST_DSN to run against Postgres")
    import psycopg

    with psycopg.connect(DSN) as c:
        c.execute("DROP TABLE IF EXISTS review_items")
    return PgReviewStore(DSN, tmp_path / "img")


def img(n: int) -> bytes:
    return f"image-{n}".encode()


def add(store, n, unc=0.9):
    item_id = hashlib.sha256(img(n)).hexdigest()
    store.add(Item(item_id, "m/1", unc, QUEUED, EMPTY), img(n))
    return item_id


def test_same_image_is_queued_once(store):
    add(store, 1)
    assert (
        store.add(Item(hashlib.sha256(img(1)).hexdigest(), "m/1", 0.9, QUEUED, EMPTY), img(1))
        is False
    )
    assert store.counts()[QUEUED] == 1


def test_next_is_most_uncertain_first(store):
    add(store, 1, 0.7)
    top = add(store, 2, 0.95)
    add(store, 3, 0.8)
    assert store.next_queued().id == top


def test_accept_keeps_original_masks(store):
    i = add(store, 1)
    done = store.decide(i, ACCEPTED, None, "ana")
    assert done.final == EMPTY and done.labeller == "ana" and done.decided_at


def test_correction_is_validated(store):
    i = add(store, 1)
    with pytest.raises(ReviewError):
        store.decide(i, CORRECTED, {"defect_a": ""}, "ana")  # missing classes
    with pytest.raises(ReviewError):
        store.decide(i, CORRECTED, EMPTY | {"defect_a": "999999999 5"}, "ana")  # outside the image
    with pytest.raises(ReviewError):
        store.decide(i, CORRECTED, None, "ana")
    assert store.get(i).status == QUEUED


def test_decided_items_are_final(store):
    i = add(store, 1)
    store.decide(i, SKIPPED, None, "ana")
    store.decide(i, CORRECTED, EMPTY, "ana")
    with pytest.raises(ReviewError):
        store.decide(i, ACCEPTED, None, "bob")


def test_skipped_items_are_not_in_snapshots(store):
    store.decide(add(store, 1), SKIPPED, None, "a")
    assert snapshot(store)["count"] == 0


def test_snapshot_id_depends_only_on_content(store, tmp_path):
    a, b = add(store, 1), add(store, 2)
    store.decide(a, CORRECTED, EMPTY | {"defect_a": block(10, 20)}, "ana")
    store.decide(b, ACCEPTED, None, "ana")
    s1 = snapshot(store)
    other = MemoryReviewStore(tmp_path / "other")  # always memory: also proves the stores agree
    for n in (2, 1):  # other order, other people, other time
        other.add(Item(hashlib.sha256(img(n)).hexdigest(), "m/9", 0.1, QUEUED, EMPTY), img(n))
    other.decide(hashlib.sha256(img(2)).hexdigest(), ACCEPTED, None, "zed")
    other.decide(
        hashlib.sha256(img(1)).hexdigest(), CORRECTED, EMPTY | {"defect_a": block(10, 20)}, "yan"
    )
    assert snapshot(other)["id"] == s1["id"]


def test_snapshot_changes_when_a_mask_changes(store):
    i = add(store, 1)
    store.decide(i, CORRECTED, EMPTY | {"defect_a": block(10, 20)}, "ana")
    first = snapshot(store)["id"]
    j = add(store, 2)
    store.decide(j, ACCEPTED, None, "ana")
    assert snapshot(store)["id"] != first


def test_export_writes_manifest_and_verified_images(store, tmp_path):
    i = add(store, 1)
    store.decide(i, CORRECTED, EMPTY | {"defect_b": block(0, 5)}, "ana")
    snap = export_snapshot(store, tmp_path / "out")
    d = tmp_path / "out" / snap["id"]
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["entries"][0]["masks"]["defect_b"] == block(0, 5)
    assert hashlib.sha256((d / "images" / f"{i}.png").read_bytes()).hexdigest() == i


def test_gate_ignores_certain_images(store):
    g = Gate(store, threshold=0.6)
    assert g.offer(img(1), "m/1", 0.1, EMPTY) is False
    assert store.counts()[QUEUED] == 0


def test_gate_caps_the_rate_and_keeps_the_most_uncertain(store):
    g = Gate(store, threshold=0.5, rate=0.1, window=50)  # budget 5 in the last 50
    for n in range(5):
        assert g.offer(img(n), "m/1", 0.6 + n * 0.01, EMPTY)
    assert g.offer(img(10), "m/1", 0.55, EMPTY) is False
    assert g.offer(img(11), "m/1", 0.99, EMPTY) is True  # displaces the least uncertain (0.60)
    kept = sorted(round(i.uncertainty, 2) for i in store.queued())
    assert kept == [0.61, 0.62, 0.63, 0.64, 0.99]


def test_gate_budget_frees_up_as_the_window_moves(store):
    g = Gate(store, threshold=0.5, rate=0.1, window=20)  # budget 2
    assert g.offer(img(1), "m/1", 0.9, EMPTY) and g.offer(img(2), "m/1", 0.9, EMPTY)
    assert not g.offer(img(3), "m/1", 0.9, EMPTY)
    for n in range(100, 120):
        g.offer(img(n), "m/1", 0.0, EMPTY)
    assert g.offer(img(4), "m/1", 0.9, EMPTY)
