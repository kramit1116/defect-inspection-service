"""Input and output drift: Population Stability Index (PSI) over a sliding window.

The reference profile holds, for each feature, bin edges and the share of reference images per
bin: aggregate statistics only, never images. PSI = sum((a - e) * ln(a / e)) over bins, with a
small floor so an empty bin does not give infinity. Usual reading: below 0.1 stable, 0.1 to 0.25
moderate, above 0.25 a clear shift. Blind spots: PSI sees one feature at a time (a change in how
features relate is invisible), depends on the bins, and needs a window of a few hundred images.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import CLASSES

EPS = 1e-4
BINS = 10
_LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def image_features(image: np.ndarray) -> dict[str, float]:
    """image: (H, W) float in [0, 1]. Brightness, contrast, sharpness, dark/bright pixel shares."""
    lap = ndimage.convolve(image.astype(np.float32), _LAPLACE, mode="nearest")
    return {
        "brightness": float(image.mean()),
        "contrast": float(image.std()),
        "sharpness": float(lap.var()),
        "dark_share": float((image < 0.25).mean()),
        "bright_share": float((image > 0.75).mean()),
    }


def output_features(classes: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """From one inspection answer: per class presence (0/1), area and gate score."""
    out: dict[str, float] = {}
    for c in CLASSES:
        r = classes[c]
        out[f"{c}.present"] = float(bool(r["present"]))
        out[f"{c}.area"] = float(r["area"])
        out[f"{c}.score"] = float(r["score"])
    return out


@dataclass(frozen=True)
class FeatureRef:
    edges: tuple[float, ...]  # interior bin edges, ascending; len(edges) + 1 bins
    expected: tuple[float, ...]  # share of reference images per bin


def _binary(values: np.ndarray) -> bool:
    return set(np.unique(values).tolist()) <= {0.0, 1.0}


def build_profile(rows: Sequence[Mapping[str, float]]) -> dict[str, FeatureRef]:
    """Decile bins from the reference rows (one dict of features per image)."""
    if len(rows) < 50:
        raise ValueError("a reference profile needs at least 50 images")
    prof: dict[str, FeatureRef] = {}
    for name in rows[0]:
        v = np.array([r[name] for r in rows], dtype=np.float64)
        edges = [0.5] if _binary(v) else _decile_edges(v)
        prof[name] = FeatureRef(tuple(float(e) for e in edges), tuple(_shares(v, edges)))
    return prof


def _decile_edges(v: np.ndarray) -> list[float]:
    return sorted({float(q) for q in np.quantile(v, np.linspace(0, 1, BINS + 1)[1:-1])})


def _shares(values: np.ndarray, edges: Sequence[float]) -> list[float]:
    idx = np.searchsorted(np.asarray(edges), values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return [float(c) / max(1, int(counts.sum())) for c in counts]


def psi(expected: Sequence[float], actual: Sequence[float]) -> float:
    e = np.maximum(np.asarray(expected, dtype=np.float64), EPS)
    a = np.maximum(np.asarray(actual, dtype=np.float64), EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def save_profile(prof: Mapping[str, FeatureRef], path: Path) -> None:
    path.write_text(
        json.dumps(
            {k: {"edges": v.edges, "expected": v.expected} for k, v in prof.items()}, indent=1
        )
    )


def load_profile(path: Path) -> dict[str, FeatureRef]:
    raw = json.loads(path.read_text())
    return {k: FeatureRef(tuple(v["edges"]), tuple(v["expected"])) for k, v in raw.items()}


class DriftMonitor:
    """Keeps the last `window` rows. Scores appear once `min_rows` rows are in."""

    def __init__(
        self, profile: Mapping[str, FeatureRef], window: int = 500, min_rows: int = 200
    ) -> None:
        self.profile = dict(profile)
        self.window = window
        self.min_rows = min_rows
        self._rows: deque[Mapping[str, float]] = deque(maxlen=window)

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, row: Mapping[str, float]) -> None:
        self._rows.append(row)

    def scores(self) -> dict[str, float]:
        if len(self._rows) < self.min_rows:
            return {}
        out: dict[str, float] = {}
        for name, ref in self.profile.items():
            v = np.array([r[name] for r in self._rows if name in r], dtype=np.float64)
            if len(v):
                out[name] = psi(ref.expected, _shares(v, ref.edges))
        return out
