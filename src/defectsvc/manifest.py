"""`models/<name>/<version>/manifest.json`: what is needed to serve and judge one model version."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import CLASSES
from .postprocess import Params


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class Manifest:
    name: str
    version: str
    onnx_file: str
    onnx_sha256: str
    params: dict[str, Params]  # per class name
    kind: str = "real"  # "demo" for the synthetic model: the UI shows a banner
    notes: str = ""

    @property
    def key(self) -> str:
        return f"{self.name}/{self.version}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(directory: Path) -> Manifest:
    """Read and verify a model directory. The ONNX file must match the recorded checksum."""
    try:
        raw = json.loads((directory / "manifest.json").read_text())
        params = {c: Params(**raw["params"][c]) for c in CLASSES}
        m = Manifest(
            name=raw["name"], version=str(raw["version"]), onnx_file=raw["onnx_file"],
            onnx_sha256=raw["onnx_sha256"], params=params, kind=raw.get("kind", "real"),
            notes=raw.get("notes", ""),
        )  # fmt: skip
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as e:
        raise ManifestError(f"bad manifest in {directory}: {e!r}") from e
    onnx = directory / m.onnx_file
    if not onnx.is_file() or sha256_file(onnx) != m.onnx_sha256:
        raise ManifestError(f"{onnx} is missing or does not match the checksum in the manifest")
    return m
