import io
import zlib

import numpy as np
import pytest
from PIL import Image

from defectsvc import HEIGHT, WIDTH
from defectsvc.inputs import MAX_BYTES, InvalidImage, decode_image
from defectsvc.synth import make_sample


def png(arr_or_img, fmt="PNG"):
    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    b = io.BytesIO()
    img.save(b, fmt)
    return b.getvalue()


def test_valid_png_and_jpeg_decode_to_unit_floats():
    img, _ = make_sample(1)
    for fmt in ("PNG", "JPEG"):
        out = decode_image(png(img, fmt))
        assert out.shape == (HEIGHT, WIDTH) and out.dtype == np.float32
        assert 0.0 <= out.min() and out.max() <= 1.0
    assert np.allclose(decode_image(png(img)), img / 255.0)


def test_colour_is_converted_to_grey():
    rgb = np.stack([make_sample(2)[0]] * 3, axis=-1)
    assert decode_image(png(rgb)).shape == (HEIGHT, WIDTH)


def test_wrong_type_is_415():
    with pytest.raises(InvalidImage) as e:
        decode_image(b"GIF89a" + b"0" * 50)
    assert e.value.status == 415


def test_wrong_size_is_422_unless_resize():
    small = png(np.zeros((64, 400), dtype=np.uint8))
    with pytest.raises(InvalidImage) as e:
        decode_image(small)
    assert e.value.status == 422
    assert decode_image(small, resize=True).shape == (HEIGHT, WIDTH)


def test_too_many_bytes_is_413():
    with pytest.raises(InvalidImage) as e:
        decode_image(b"\x89PNG\r\n\x1a\n" + b"0" * MAX_BYTES)
    assert e.value.status == 413


def test_decompression_bomb_is_refused_from_the_header():
    # a 20000 x 20000 grey PNG compresses to a few KB; it must be refused without decoding it
    w = h = 20000
    header = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes([8, 0, 0, 0, 0]))
        + _chunk(b"IDAT", zlib.compress(b"\x00" * 100))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(InvalidImage) as e:
        decode_image(header, resize=True)
    assert e.value.status == 413


def _chunk(kind: bytes, body: bytes) -> bytes:
    crc = zlib.crc32(kind + body).to_bytes(4, "big")
    return len(body).to_bytes(4, "big") + kind + body + crc


def test_truncated_file_is_422_not_a_crash():
    data = png(make_sample(3)[0])
    with pytest.raises(InvalidImage):
        decode_image(data[: len(data) // 2])
