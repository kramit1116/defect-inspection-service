"""Start the service with the demo model and a review queue filled with synthetic images.

usage: python scripts/review_demo.py [models/demo/1] [port] [n_images]
Admin token is `demo`. Everything shown is synthetic; this is for the UI test and screenshots.
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import uvicorn
from PIL import Image

from defectsvc.app import create_app
from defectsvc.engine import Engine
from defectsvc.review import Gate, MemoryReviewStore
from defectsvc.synth import make_sample


def main() -> None:
    model = Path(sys.argv[1] if len(sys.argv) > 1 else "models/demo/1")
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8123
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    work = Path(tempfile.mkdtemp(prefix="review-demo-"))
    store = MemoryReviewStore(work / "images")
    gate = Gate(store, threshold=0.0, rate=1.0, window=1000)
    eng = Engine(model)
    for seed in range(7_000_000, 7_000_000 + n):
        img, _ = make_sample(seed)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "PNG")
        res = eng.predict(img.astype(np.float32)[None] / 255.0)[0]
        gate.offer(buf.getvalue(), eng.manifest.key, max(res.uncertainty, 0.5),
                   {k: v.rle for k, v in res.classes.items()})  # fmt: skip
    app = create_app(model, admin_token="demo", review_store=store, review_gate=gate,
                     snapshot_dir=work / "snapshots")  # fmt: skip
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
