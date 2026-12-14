"""Run-length encoding in the competition format: column-major, 1-based starts, (start, length) pairs."""

from __future__ import annotations

import numpy as np

from . import HEIGHT, WIDTH


def encode(mask: np.ndarray) -> str:
    """Encode an H x W mask. An empty mask gives an empty string."""
    if mask.shape != (HEIGHT, WIDTH):
        raise ValueError(f"mask must be {HEIGHT}x{WIDTH}, got {mask.shape}")
    pixels = np.concatenate([[0], (mask.T != 0).reshape(-1).astype(np.int8), [0]])
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(r)) for r in runs)


def decode(rle: str) -> np.ndarray:
    """Decode to an H x W uint8 mask. Raises ValueError on a run that leaves the image."""
    flat = np.zeros(HEIGHT * WIDTH, dtype=np.uint8)
    nums = [int(x) for x in rle.split()]
    if len(nums) % 2:
        raise ValueError("odd number of values in RLE")
    for start, length in zip(nums[0::2], nums[1::2], strict=True):
        if start < 1 or length < 1 or start - 1 + length > flat.size:
            raise ValueError(f"run {start} {length} is outside the image")
        flat[start - 1 : start - 1 + length] = 1
    return flat.reshape((HEIGHT, WIDTH), order="F")
