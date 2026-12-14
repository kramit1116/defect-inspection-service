import numpy as np

from defectsvc import CLASSES, HEIGHT, WIDTH
from defectsvc import rle as rle_codec
from defectsvc.compare import compare, mask_iou
from defectsvc.engine import ClassResult, Result


def mask(x0, x1):
    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    m[:, x0:x1] = 1
    return m


def result(masks):
    return Result(
        {
            c: ClassResult(bool(m.any()), 0.9, int(m.sum()), rle_codec.encode(m))
            for c, m in zip(CLASSES, masks, strict=True)
        },
        0.0,
    )


def test_iou_values():
    assert mask_iou(rle_codec.encode(mask(0, 100)), rle_codec.encode(mask(0, 100))) == 1.0
    assert mask_iou(rle_codec.encode(mask(0, 100)), rle_codec.encode(mask(50, 150))) == 1 / 3
    assert mask_iou("", "") == 1.0
    assert mask_iou(rle_codec.encode(mask(0, 10)), "") == 0.0


def test_compare_reports_flips_and_iou():
    empty = mask(0, 0)
    a = result([mask(0, 100), empty, mask(0, 10), empty])
    b = result([mask(0, 100), mask(0, 10), mask(0, 10), empty])
    d = compare(a, b)
    assert d.presence_flips == ("defect_b",)
    assert d.iou == {"defect_a": 1.0, "defect_b": 0.0, "defect_c": 1.0, "defect_d": 1.0}
