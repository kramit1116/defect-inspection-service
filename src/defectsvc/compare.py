"""How much two models disagree on one image (used for shadow traffic)."""

from __future__ import annotations

from dataclasses import dataclass

from . import CLASSES
from . import rle as rle_codec
from .engine import Result


@dataclass(frozen=True)
class Disagreement:
    iou: dict[str, float]  # per class; 1.0 when both masks are empty
    presence_flips: tuple[str, ...]  # classes where one model says present and the other not


def mask_iou(a_rle: str, b_rle: str) -> float:
    a, b = rle_codec.decode(a_rle).astype(bool), rle_codec.decode(b_rle).astype(bool)
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum()) / union


def compare(served: Result, shadow: Result) -> Disagreement:
    iou = {c: mask_iou(served.classes[c].rle, shadow.classes[c].rle) for c in CLASSES}
    flips = tuple(c for c in CLASSES if served.classes[c].present != shadow.classes[c].present)
    return Disagreement(iou, flips)
