import json

import numpy as np
import pytest

from defectsvc import CLASSES, HEIGHT, WIDTH
from defectsvc.engine import Engine
from defectsvc.manifest import ManifestError, load


def test_bright_image_fires_classes_a_and_c_and_dark_fires_b_and_d(model_dir):
    e = Engine(model_dir)
    bright = np.full((HEIGHT, WIDTH), 0.9, dtype=np.float32)
    dark = np.full((HEIGHT, WIDTH), 0.1, dtype=np.float32)
    rb, rd = e.predict(np.stack([bright, dark]))
    assert [rb.classes[c].present for c in CLASSES] == [True, False, True, False]
    assert [rd.classes[c].present for c in CLASSES] == [False, True, False, True]
    assert rb.classes["defect_a"].area == HEIGHT * WIDTH
    assert rb.classes["defect_a"].rle == f"1 {HEIGHT * WIDTH}"
    assert rb.classes["defect_b"].rle == ""


def test_batch_result_equals_single_results(model_dir):
    e = Engine(model_dir)
    rng = np.random.default_rng(0)
    imgs = rng.uniform(0.2, 0.8, size=(5, HEIGHT, WIDTH)).astype(np.float32)
    together = e.predict(imgs)
    alone = [e.predict(imgs[i : i + 1])[0] for i in range(5)]
    assert together == alone


def test_uncertainty_is_high_near_the_gate_and_low_far_from_it(model_dir):
    e = Engine(model_dir)
    sure = e.predict(np.full((1, HEIGHT, WIDTH), 0.95, dtype=np.float32))[0]
    unsure = e.predict(np.full((1, HEIGHT, WIDTH), 0.5, dtype=np.float32))[0]
    assert unsure.uncertainty > 0.99
    assert sure.uncertainty < 0.01


def test_manifest_checksum_mismatch_is_refused(model_dir):
    (model_dir / "model.onnx").write_bytes(b"not the model")
    with pytest.raises(ManifestError):
        load(model_dir)


def test_manifest_missing_class_is_refused(model_dir):
    raw = json.loads((model_dir / "manifest.json").read_text())
    del raw["params"]["defect_d"]
    (model_dir / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ManifestError):
        load(model_dir)
