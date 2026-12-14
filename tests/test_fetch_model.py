import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from conftest import write_model_dir
from defectsvc.manifest import ManifestError

_spec = importlib.util.spec_from_file_location(
    "fetch_model", Path(__file__).parents[1] / "scripts" / "fetch_model.py"
)
assert _spec and _spec.loader
fetch_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_model)


def source(tmp_path: Path) -> Path:
    built = write_model_dir(tmp_path / "built")
    return built


def test_fetch_copies_a_verified_version(tmp_path):
    src = source(tmp_path)
    target = fetch_model.fetch(str(src), "tiny", "7", tmp_path / "models")
    assert (target / "manifest.json").is_file()
    assert target == tmp_path / "models" / "tiny" / "7"


def test_a_wrong_checksum_leaves_nothing_behind(tmp_path):
    src = source(tmp_path)
    onnx = next(src.glob("*.onnx"))
    onnx.write_bytes(onnx.read_bytes() + b"x")
    with pytest.raises(ManifestError):
        fetch_model.fetch(str(src), "tiny", "7", tmp_path / "models")
    assert list((tmp_path / "models").rglob("*")) == []


def test_versions_are_immutable(tmp_path):
    src = source(tmp_path)
    fetch_model.fetch(str(src), "tiny", "7", tmp_path / "models")
    with pytest.raises(FileExistsError):
        fetch_model.fetch(str(src), "tiny", "7", tmp_path / "models")


def test_manifest_cannot_point_outside_its_directory(tmp_path):
    src = source(tmp_path)
    m = json.loads((src / "manifest.json").read_text())
    m["onnx_file"] = "../evil.onnx"
    (src / "manifest.json").write_text(json.dumps(m))
    shutil.copy(next(src.glob("*.onnx")), tmp_path / "evil.onnx")
    with pytest.raises(ValueError):
        fetch_model.fetch(str(src), "tiny", "7", tmp_path / "models")
