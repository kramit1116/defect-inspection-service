"""Checks on an uploaded image before anything expensive happens.

PNG or JPEG by magic bytes, at most 2 MB, exactly 800x128 unless `resize` is asked for, and a
pixel-count limit read from the header so a decompression bomb is never decoded.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import HEIGHT, WIDTH

MAX_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 4 * WIDTH * HEIGHT  # looked at before decoding, only when resize is allowed
MAX_BATCH = 32
_PNG = b"\x89PNG\r\n\x1a\n"
_JPEG = b"\xff\xd8\xff"


class InvalidImage(ValueError):
    """The caller sent something we refuse. `status` is the HTTP code to answer with."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def decode_image(data: bytes, *, resize: bool = False) -> np.ndarray:
    """Return float32 H x W in [0, 1] (colour images are converted to grey)."""
    if len(data) > MAX_BYTES:
        raise InvalidImage(f"image is larger than {MAX_BYTES} bytes", 413)
    if not (data.startswith(_PNG) or data.startswith(_JPEG)):
        raise InvalidImage("only PNG and JPEG are accepted", 415)
    try:
        img = Image.open(io.BytesIO(data))
        w, h = img.size  # header only
    except Image.DecompressionBombError as e:
        raise InvalidImage("image has far too many pixels", 413) from e
    except (UnidentifiedImageError, OSError) as e:
        raise InvalidImage("the file is not a readable image") from e
    if w * h > MAX_PIXELS:
        raise InvalidImage(f"image has {w * h} pixels, the limit is {MAX_PIXELS}", 413)
    if (w, h) != (WIDTH, HEIGHT) and not resize:
        raise InvalidImage(f"image must be {WIDTH}x{HEIGHT}, got {w}x{h} (resize=true to rescale)")
    if img.mode not in ("L", "RGB", "RGBA", "P", "LA", "I;16"):
        raise InvalidImage(f"unsupported colour mode {img.mode}")
    try:
        grey = img.convert("L")
        if (w, h) != (WIDTH, HEIGHT):
            grey = grey.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        arr = np.asarray(grey, dtype=np.float32) / 255.0
    except (
        OSError,
        ValueError,
        SyntaxError,
    ) as e:  # truncated or corrupt data found while decoding
        raise InvalidImage("the file is not a readable image") from e
    return arr
