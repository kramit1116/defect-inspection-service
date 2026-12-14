import numpy as np

from defectsvc import HEIGHT, WIDTH
from defectsvc.postprocess import Params, gate_score, hysteresis, remove_small_components

P = Params(cls_thr=0.5, high_thr=0.8, low_thr=0.4, min_area=20, min_cc_area=10)


def blank():
    return np.zeros((HEIGHT, WIDTH), dtype=np.float32)


def test_low_gate_gives_empty_mask():
    m = blank()
    m[10:20, 10:20] = 0.95
    assert hysteresis(m, 0.49, P).sum() == 0
    assert hysteresis(m, 0.5, P).sum() == 100


def test_needs_a_confident_core_of_min_area():
    m = blank()
    m[10:12, 10:20] = 0.9  # 20 confident pixels: enough
    assert hysteresis(m, 1.0, P).sum() == 20
    m[10:12, 10:20] = 0.0
    m[10:12, 10:19] = 0.9  # 18: not enough
    assert hysteresis(m, 1.0, P).sum() == 0


def test_low_threshold_grows_the_mask_around_the_core():
    m = blank()
    m[20:30, 20:30] = 0.5  # halo above low, below high
    m[23:27, 23:27] = 0.9  # core, 16 px
    p = Params(0.5, 0.8, 0.4, min_area=16, min_cc_area=10)
    assert hysteresis(m, 1.0, p).sum() == 100


def test_small_components_are_dropped_with_eight_connectivity():
    m = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    m[0, 0] = m[1, 1] = m[2, 2] = 1  # diagonal: one 8-connected component of 3
    m[50:60, 50:60] = 1
    out = remove_small_components(m, 4)
    assert out[0:3, 0:3].sum() == 0 and out.sum() == 100
    assert remove_small_components(m, 3).sum() == 103


def test_gate_score_matches_formula():
    prob = np.zeros((1, 4, HEIGHT, WIDTH), dtype=np.float32)
    prob[0, 1, :1, :100] = 1.0  # top-100 mean 1.0, max 1.0
    cls = np.array([[0.0, 0.5, 0.0, 0.0]])
    g = gate_score(prob, cls)
    assert g.shape == (1, 4)
    assert np.isclose(g[0, 1], 0.45 * 0.5 + 0.35 * 1.0 + 0.20 * 1.0)
    assert g[0, 0] == 0
