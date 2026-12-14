import numpy as np
import pytest
from scipy import ndimage

from defectsvc import CLASSES
from defectsvc.drift import (
    DriftMonitor,
    build_profile,
    image_features,
    load_profile,
    output_features,
    psi,
    save_profile,
)
from defectsvc.synth import make_sample


def feats(seed, **kw):
    img, _ = make_sample(seed, **kw)
    return image_features(img.astype(np.float32) / 255.0)


@pytest.fixture(scope="module")
def reference():
    return build_profile([feats(i) for i in range(300)])


def test_psi_basics():
    same = [0.25] * 4
    assert psi(same, same) == 0.0
    assert psi(same, [0.7, 0.1, 0.1, 0.1]) > 0.25
    assert psi([0.5, 0.5], [0.0, 1.0]) < float("inf")  # empty bin is floored, not infinite


def test_features_respond_to_brightness_and_blur():
    img = make_sample(1)[0].astype(np.float32) / 255.0
    base = image_features(img)
    assert image_features(np.clip(img + 0.2, 0, 1))["brightness"] > base["brightness"] + 0.15
    assert image_features(ndimage.gaussian_filter(img, 2))["sharpness"] < base["sharpness"] / 2


def test_profile_round_trip_and_shares_sum_to_one(reference, tmp_path):
    for ref in reference.values():
        assert abs(sum(ref.expected) - 1) < 1e-9
    save_profile(reference, tmp_path / "p.json")
    assert load_profile(tmp_path / "p.json") == reference


def test_profile_needs_enough_images():
    with pytest.raises(ValueError):
        build_profile([feats(i) for i in range(10)])


def test_no_scores_before_min_rows(reference):
    m = DriftMonitor(reference, window=300, min_rows=100)
    for i in range(99):
        m.add(feats(1000 + i))
    assert m.scores() == {}
    m.add(feats(2000))
    assert m.scores()


def test_unshifted_stream_stays_below_alert_level(reference):
    m = DriftMonitor(reference, window=300, min_rows=300)
    for i in range(300):
        m.add(feats(10_000 + i))
    # sampling noise with 10 bins and 300 + 300 images is about 0.05 to 0.13, so alert at 0.25
    assert max(m.scores().values()) < 0.25


def test_brightness_shift_is_flagged(reference):
    m = DriftMonitor(reference, window=300, min_rows=300)
    for i in range(300):
        f = feats(20_000 + i)
        f["brightness"] += 0.12
        m.add(f)
    s = m.scores()
    assert s["brightness"] > 0.25 and s["contrast"] < 0.1


def test_output_features_shape():
    classes = {c: {"present": True, "area": 10, "score": 0.9} for c in CLASSES}
    f = output_features(classes)
    assert len(f) == 12 and f["defect_a.present"] == 1.0 and f["defect_d.area"] == 10.0


def test_defect_rate_shift_shows_in_presence_feature():
    def row(present):
        return {"defect_a.present": float(present)}

    rng = np.random.default_rng(0)
    ref = build_profile([row(rng.random() < 0.3) for _ in range(500)])
    m = DriftMonitor(ref, window=300, min_rows=300)
    for _ in range(300):
        m.add(row(rng.random() < 0.7))
    assert m.scores()["defect_a.present"] > 0.25
