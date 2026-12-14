"""Deterministic synthetic surface images with four synthetic defect types.

Everything produced here is synthetic. It exists so that the service, tests and
demo run without the competition data, which never enters this repo.
"""

from __future__ import annotations

import numpy as np

from . import HEIGHT, WIDTH


def _background(rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(90, 150)
    rows = rng.normal(0, 3, size=(HEIGHT, 1))
    noise = rng.normal(0, 4, size=(HEIGHT, WIDTH))
    return np.clip(base + rows + noise, 0, 255)


def _add(mask: np.ndarray, rng: np.random.Generator, kind: int) -> None:
    """Draw one defect of the given kind into mask (bool, H x W)."""
    if kind == 0:  # a: thin vertical scratch
        x = int(rng.integers(20, WIDTH - 20))
        w = int(rng.integers(2, 4))
        y0 = int(rng.integers(0, HEIGHT // 2))
        mask[y0 : y0 + int(rng.integers(50, HEIGHT - y0)), x : x + w] = True
    elif kind == 1:  # b: small round pit
        cy, cx = int(rng.integers(10, HEIGHT - 10)), int(rng.integers(20, WIDTH - 20))
        r = int(rng.integers(4, 9))
        yy, xx = np.ogrid[:HEIGHT, :WIDTH]
        mask |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    elif kind == 2:  # c: wide horizontal band patch
        x = int(rng.integers(0, WIDTH - 200))
        y = int(rng.integers(0, HEIGHT - 40))
        mask[y : y + int(rng.integers(15, 40)), x : x + int(rng.integers(100, 200))] = True
    else:  # d: large blob
        cy, cx = int(rng.integers(30, HEIGHT - 30)), int(rng.integers(80, WIDTH - 80))
        ry, rx = int(rng.integers(15, 30)), int(rng.integers(40, 80))
        yy, xx = np.ogrid[:HEIGHT, :WIDTH]
        mask |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


_SHIFT = (-45.0, -60.0, 30.0, -35.0)


def make_sample(seed: int, defect_rate: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return (image uint8 H x W, masks uint8 4 x H x W). Same seed gives same output."""
    rng = np.random.default_rng(seed)
    img = _background(rng)
    masks = np.zeros((4, HEIGHT, WIDTH), dtype=bool)
    for k in range(4):
        if rng.random() < defect_rate:
            _add(masks[k], rng, k)
    for k in range(4):
        img = img + masks[k] * _SHIFT[k]
    img = np.clip(img + rng.normal(0, 2, size=img.shape), 0, 255)
    return img.astype(np.uint8), masks.astype(np.uint8)
