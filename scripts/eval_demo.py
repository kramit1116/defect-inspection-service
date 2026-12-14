"""Score a model directory on held-out synthetic images: Dice per class, latency on CPU.

usage: python scripts/eval_demo.py models/demo/1 results/demo_model.json [n_images]
Held-out seeds start at 1,000,000 (training uses 100,000 and up in steps, never reaching that).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from defectsvc import CLASSES, rle
from defectsvc.engine import Engine
from defectsvc.synth import make_sample


def dice(p: np.ndarray, g: np.ndarray) -> float:
    s = int(p.sum()) + int(g.sum())
    return 1.0 if s == 0 else 2.0 * int((p & g).sum()) / s


def main() -> None:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    eng = Engine(d)
    eng.warm()
    samples = [make_sample(1_000_000 + i) for i in range(n)]
    imgs = np.stack([s[0] for s in samples]).astype(np.float32) / 255.0
    gts = np.stack([s[1] for s in samples]).astype(bool)
    preds, lat = [], []
    for i in range(0, n, 8):
        t = time.perf_counter()
        res = eng.predict(imgs[i : i + 8])
        lat.append((time.perf_counter() - t) / len(res))
        preds += [np.stack([rle.decode(r.classes[c].rle) for c in CLASSES]) for r in res]
    pr = np.stack(preds).astype(bool)
    per = {
        c: float(np.mean([dice(pr[i, k], gts[i, k]) for i in range(n)]))
        for k, c in enumerate(CLASSES)
    }
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    out.write_text(json.dumps({
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": commit, "model": eng.manifest.key,
        "data": f"{n} synthetic held-out images (seeds 1,000,000+), defect rate 0.5 per class",
        "dice_per_class": per, "dice_mean": float(np.mean(list(per.values()))),
        "ms_per_image_batch8_cpu_1thread": float(np.median(lat) * 1000),
        "machine": f"{platform.machine()}, {platform.platform()}",
    }, indent=1))  # fmt: skip
    print(out.read_text())


if __name__ == "__main__":
    main()
