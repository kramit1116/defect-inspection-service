"""Join the parts a Kaggle kernel wrote into a servable model directory.

usage: python scripts/assemble_model.py <kernel_output_dir> <name> <version> [--models models]

Every part is checked against its checksum in `manifest.json`, the joined file against
`onnx_sha256`,
and the result must load through `defectsvc.manifest.load`. Nothing is written when a check fails.
Versions are immutable.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from defectsvc import manifest


def assemble(src: Path, name: str, version: str, models: Path) -> Path:
    target = models / name / version
    if target.exists():
        raise FileExistsError(f"{target} exists; versions are immutable, choose a new version")
    raw = json.loads((src / "manifest.json").read_text())
    models.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        tmp_dir = Path(tmp)
        blob = bytearray()
        for part in raw["parts"]:
            p = src / part["file"]
            if manifest.sha256_file(p) != part["sha256"]:
                raise ValueError(f"part {part['file']} does not match its checksum")
            blob += p.read_bytes()
        (tmp_dir / raw["onnx_file"]).write_bytes(bytes(blob))
        raw.pop("parts")
        raw["name"], raw["version"] = name, version
        (tmp_dir / "manifest.json").write_text(json.dumps(raw, indent=1))
        if (src / "drift_profile.json").is_file():
            shutil.copyfile(src / "drift_profile.json", tmp_dir / "drift_profile.json")
        manifest.load(tmp_dir)  # raises when the joined file does not match onnx_sha256
        shutil.move(str(tmp_dir), target)
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("name")
    ap.add_argument("version")
    ap.add_argument("--models", type=Path, default=Path("models"))
    a = ap.parse_args()
    try:
        print(assemble(a.src, a.name, a.version, a.models))
    except (OSError, ValueError, manifest.ManifestError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
