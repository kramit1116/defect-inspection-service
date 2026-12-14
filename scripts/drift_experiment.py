"""Detection delay and false alarms of the drift monitor on synthetic streams.

usage: python scripts/drift_experiment.py models/demo/1 results/drift_synthetic.json
All images are synthetic (src/defectsvc/synth.py). Alert rule: any feature PSI above 0.25 at two
checks in a row; a check happens every 10 images over a window of 300.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from defectsvc.drift import DriftMonitor, build_profile, image_features, output_features
from defectsvc.engine import Engine
from defectsvc.synth import make_sample

WINDOW, EVERY, LEVEL, N_REF = 300, 10, 0.25, 600
CLEAN_LEN, SHIFT_LEN = 300, 900


def rows_for(eng: Engine, images: list[np.ndarray]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for i in range(0, len(images), 8):
        chunk = images[i : i + 8]
        for img, res in zip(chunk, eng.predict(np.stack(chunk)), strict=True):
            classes = {
                k: {"present": v.present, "area": v.area, "score": v.score}
                for k, v in res.classes.items()
            }
            out.append(image_features(img) | output_features(classes))
    return out


def stream(
    seed0: int, n: int, rate: float, tweak: Callable[[np.ndarray], np.ndarray]
) -> list[np.ndarray]:
    return [tweak(make_sample(seed0 + i, rate)[0].astype(np.float32) / 255.0) for i in range(n)]


def first_alert(
    monitor: DriftMonitor, rows: list[dict[str, float]], start: int
) -> tuple[int | None, int]:
    """Returns (images after `start` until the first alert, number of alerting checks)."""
    streak, alerts, first = 0, 0, None
    for i, row in enumerate(rows):
        monitor.add(row)
        if (i + 1) % EVERY:
            continue
        s = monitor.scores()
        hot = bool(s) and max(s.values()) > LEVEL
        streak = streak + 1 if hot else 0
        alerts += hot
        if streak >= 2 and first is None and i >= start:
            first = i + 1 - start
    return first, alerts


def main() -> None:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    eng = Engine(d)
    eng.warm()
    ident = lambda x: x  # noqa: E731
    ref = rows_for(eng, stream(0, N_REF, 0.5, ident))
    profile = build_profile(ref)
    shifts: dict[str, tuple[float, Callable[[np.ndarray], np.ndarray]]] = {
        "brightness_plus_0.08": (0.5, lambda x: np.clip(x + 0.08, 0, 1)),
        "blur_sigma_1.5": (0.5, lambda x: ndimage.gaussian_filter(x, 1.5)),
        "defect_rate_0.5_to_0.8": (0.8, ident),
    }
    result: dict[str, object] = {}
    # false alarms: long unshifted stream from seeds never used in the reference
    rows = rows_for(eng, stream(50_000, 3000, 0.5, ident))
    mon = DriftMonitor(profile, WINDOW, WINDOW)
    _, alerts = first_alert(mon, rows, start=10**9)
    checks = (len(rows) - WINDOW) // EVERY
    result["unshifted"] = {
        "images": len(rows),
        "checks": checks,
        "alerting_checks": alerts,
        "alert_check_rate": round(alerts / checks, 4),
    }
    for name, (rate, tweak) in shifts.items():
        clean = rows_for(eng, stream(100_000, CLEAN_LEN, 0.5, ident))
        shifted = rows_for(eng, stream(200_000, SHIFT_LEN, rate, tweak))
        mon = DriftMonitor(profile, WINDOW, WINDOW)
        delay, _ = first_alert(mon, clean + shifted, start=CLEAN_LEN)
        scores = mon.scores()
        result[name] = {
            "detected": delay is not None,
            "images_until_alert": delay,
            "top_features": dict(sorted(scores.items(), key=lambda kv: -kv[1])[:3]),
        }
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    out.write_text(
        json.dumps(
            {
                "synthetic": True,
                "date": datetime.now(UTC).date().isoformat(),
                "commit": commit,
                "hardware": platform.processor() or platform.machine(),
                "model": f"{d.parent.name}/{d.name}",
                "window": WINDOW,
                "check_every": EVERY,
                "psi_level": LEVEL,
                "reference_images": N_REF,
                "results": result,
            },
            indent=1,
        )
    )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
