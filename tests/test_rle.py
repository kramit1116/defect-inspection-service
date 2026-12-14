import numpy as np
import pytest

from defectsvc import HEIGHT, WIDTH, rle
from defectsvc.synth import make_sample


def test_known_encoding_is_column_major_and_one_based():
    m = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    m[0:3, 0] = 1  # first column, rows 0..2 -> start 1, length 3
    m[5, 1] = 1  # second column, row 5 -> flat index 128 + 5 = 133 -> start 134
    assert rle.encode(m) == "1 3 134 1"


def test_empty_mask_is_empty_string_and_round_trips():
    m = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    assert rle.encode(m) == ""
    assert rle.decode("").sum() == 0


def test_full_mask_is_one_run():
    m = np.ones((HEIGHT, WIDTH), dtype=np.uint8)
    assert rle.encode(m) == f"1 {HEIGHT * WIDTH}"


@pytest.mark.parametrize("seed", range(10))
def test_round_trip_on_synthetic_masks(seed):
    _, masks = make_sample(seed, defect_rate=0.9)
    for k in range(4):
        assert np.array_equal(rle.decode(rle.encode(masks[k])), masks[k])


@pytest.mark.parametrize("bad", ["1", "0 5", "1 0", f"{HEIGHT * WIDTH} 2", "a b"])
def test_decode_rejects_malformed_runs(bad):
    with pytest.raises(ValueError):
        rle.decode(bad)


def test_encode_rejects_wrong_shape():
    with pytest.raises(ValueError):
        rle.encode(np.zeros((10, 10)))


def _reference_encode(mask):
    """The competition notebook's encoder, kept here to prove the two agree."""
    pixels = np.concatenate([[0], mask.T.flatten(), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(r) for r in runs)


def test_matches_the_reference_encoder():
    for seed in range(20):
        _, masks = make_sample(seed, defect_rate=0.8)
        for k in range(4):
            assert rle.encode(masks[k]) == _reference_encode(masks[k])
