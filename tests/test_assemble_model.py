import importlib.util
import json
import os
from pathlib import Path

import pytest

from defectsvc import manifest

spec = importlib.util.spec_from_file_location(
    "assemble_model", Path(__file__).resolve().parents[1] / "scripts/assemble_model.py"
)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

PARAMS = {
    c: dict(cls_thr=0.3, high_thr=0.5, low_thr=0.35, min_area=50, min_cc_area=25)
    for c in ("defect_a", "defect_b", "defect_c", "defect_d")
}


def kernel_output(tmp: Path, size: int = 5000) -> Path:
    src = tmp / "out"
    src.mkdir()
    blob = os.urandom(size)
    parts = []
    for k in range(0, size, 2000):
        f = src / f"m.onnx.part{k // 2000:02d}"
        f.write_bytes(blob[k : k + 2000])
        parts.append(dict(file=f.name, sha256=manifest.sha256_file(f), bytes=f.stat().st_size))
    import hashlib

    (src / "manifest.json").write_text(
        json.dumps(
            dict(
                name="x",
                version="0",
                onnx_file="m.onnx",
                onnx_sha256=hashlib.sha256(blob).hexdigest(),
                params=PARAMS,
                kind="real",
                notes="",
                parts=parts,
            )
        )  # fmt: skip
    )
    return src


def test_parts_are_joined_and_the_directory_loads(tmp_path: Path) -> None:
    target = mod.assemble(kernel_output(tmp_path), "student", "1", tmp_path / "models")
    m = manifest.load(target)
    assert m.key == "student/1"
    assert "parts" not in json.loads((target / "manifest.json").read_text())


def test_a_damaged_part_leaves_nothing_behind(tmp_path: Path) -> None:
    src = kernel_output(tmp_path)
    (src / "m.onnx.part01").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        mod.assemble(src, "student", "1", tmp_path / "models")
    assert not (tmp_path / "models" / "student").exists()


def test_a_version_is_never_overwritten(tmp_path: Path) -> None:
    src = kernel_output(tmp_path)
    mod.assemble(src, "student", "1", tmp_path / "models")
    with pytest.raises(FileExistsError):
        mod.assemble(src, "student", "1", tmp_path / "models")
