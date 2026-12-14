"""Fetch a model version into models/<name>/<version>/ and verify it against its manifest.

usage: python scripts/fetch_model.py <base_url_or_dir> <name> <version> [--models models]

The source holds `manifest.json` and the file it names (`onnx_file`). Nothing is trusted until the
ONNX file matches `onnx_sha256` in the manifest, and a failed download leaves nothing behind. Files
are never committed (`models/` is ignored); the source is a Kaggle output, a release asset or a
local directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from defectsvc import manifest


def _get(source: str, name: str, dest: Path) -> None:
    if "://" in source:
        url = f"{source.rstrip('/')}/{name}"
        with urllib.request.urlopen(url, timeout=60) as r, dest.open("wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f)
    else:
        shutil.copyfile(Path(source) / name, dest)


def fetch(source: str, name: str, version: str, models: Path) -> Path:
    target = models / name / version
    if target.exists():
        raise FileExistsError(f"{target} exists; versions are immutable, choose a new version")
    models.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        tmp_dir = Path(tmp)
        _get(source, "manifest.json", tmp_dir / "manifest.json")
        onnx_file = json.loads((tmp_dir / "manifest.json").read_text())["onnx_file"]
        if Path(onnx_file).name != onnx_file:
            raise ValueError("onnx_file must be a plain file name")
        _get(source, onnx_file, tmp_dir / onnx_file)
        manifest.load(tmp_dir)  # raises ManifestError when the checksum does not match
        shutil.move(str(tmp_dir), target)
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("name")
    ap.add_argument("version")
    ap.add_argument("--models", default="models")
    a = ap.parse_args()
    try:
        print("ok:", fetch(a.source, a.name, a.version, Path(a.models)))
    except (OSError, ValueError) as e:
        print(f"fetch failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
