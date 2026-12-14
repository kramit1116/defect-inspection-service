"""Turn model probabilities into masks with the per-class hysteresis rule.

The rule and the presence gate follow the source project's inference code. Thresholds live in the
model manifest (`Params`), not here, so a re-tuned student needs no code change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

_EIGHT = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Params:
    cls_thr: float  # presence gate must reach this, else the mask is empty
    high_thr: float  # pixels above this must number at least min_area (a confident core)
    low_thr: float  # the mask is every pixel above this ...
    min_area: int
    min_cc_area: int  # ... after dropping 8-connected components smaller than this


def gate_score(prob: np.ndarray, cls_prob: np.ndarray, top_k: int = 100) -> np.ndarray:
    """Presence score: 0.45 class head + 0.35 mean of the top-k pixels + 0.20 max pixel.

    `prob` is (B, 4, H, W), `cls_prob` is (B, 4). Returns (B, 4).
    """
    flat = prob.reshape(prob.shape[0], prob.shape[1], -1)
    top = np.partition(flat, -top_k, axis=-1)[:, :, -top_k:].mean(axis=-1)
    return np.asarray(0.45 * cls_prob + 0.35 * top + 0.20 * flat.max(axis=-1))


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or not mask.any():
        return mask
    labels, n = ndimage.label(mask, structure=_EIGHT)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    out: np.ndarray = keep[labels].astype(np.uint8)
    return out


def hysteresis(prob_map: np.ndarray, gate: float, p: Params) -> np.ndarray:
    """Mask (uint8) for one class of one image, or all zeros when any stage rejects it."""
    empty = np.zeros(prob_map.shape, dtype=np.uint8)
    if gate < p.cls_thr:
        return empty
    if int((prob_map > p.high_thr).sum()) < p.min_area:
        return empty
    mask = remove_small_components((prob_map > p.low_thr).astype(np.uint8), p.min_cc_area)
    if int(mask.sum()) < max(15, p.min_area // 2):
        return empty
    return mask
