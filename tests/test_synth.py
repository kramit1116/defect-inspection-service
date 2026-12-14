import numpy as np

from defectsvc import HEIGHT, WIDTH
from defectsvc.synth import make_sample


def test_same_seed_same_bytes() -> None:
    a, ma = make_sample(7)
    b, mb = make_sample(7)
    assert a.tobytes() == b.tobytes()
    assert ma.tobytes() == mb.tobytes()


def test_different_seed_differs() -> None:
    assert make_sample(1)[0].tobytes() != make_sample(2)[0].tobytes()


def test_shape_and_dtype() -> None:
    img, masks = make_sample(3)
    assert img.shape == (HEIGHT, WIDTH) and img.dtype == np.uint8
    assert masks.shape == (4, HEIGHT, WIDTH) and set(np.unique(masks)) <= {0, 1}


def test_all_four_classes_appear() -> None:
    seen = np.zeros(4, dtype=bool)
    for s in range(40):
        seen |= make_sample(s, defect_rate=0.5)[1].reshape(4, -1).any(axis=1)
    assert seen.all()


def test_defect_rate_zero_gives_empty_masks() -> None:
    assert make_sample(5, defect_rate=0.0)[1].sum() == 0


def test_defect_pixels_are_distinguishable() -> None:
    img, masks = make_sample(11, defect_rate=1.0)
    for k in range(4):
        inside = img[masks[k] > 0].mean()
        outside = img[masks.sum(axis=0) == 0].mean()
        assert abs(inside - outside) > 10
