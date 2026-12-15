"""Closed-loop load: N workers send synthetic images as fast as answers come back.
usage: python scripts/load.py URL [--seconds 30] [--concurrency 16] [--out results/file.json]
Prints throughput and latency percentiles; with --out also writes them (with date and hardware)."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from defectsvc.synth import make_sample


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def png(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(make_sample(seed)[0]).save(buf, "PNG")
    return buf.getvalue()


async def worker(client: httpx.AsyncClient, images: list[bytes], end: float, k: int,
                 lat: list[float], codes: dict[int, int],
                 errors: dict[str, int]) -> None:  # fmt: skip
    i = k
    while time.perf_counter() < end:
        t = time.perf_counter()
        try:
            r = await client.post(
                "/v1/inspect", files={"file": ("a.png", images[i % len(images)], "image/png")}
            )
            code = r.status_code
        except httpx.HTTPError as e:
            code = 0
            errors[type(e).__name__] = errors.get(type(e).__name__, 0) + 1
            await asyncio.sleep(0.05)  # do not spin on connection errors
        codes[code] = codes.get(code, 0) + 1
        if code == 200:
            lat.append(time.perf_counter() - t)
        i += 7


async def run(url: str, seconds: float, concurrency: int) -> dict[str, object]:
    images = [png(900_000 + i) for i in range(32)]
    lat: list[float] = []
    codes: dict[int, int] = {}
    errors: dict[str, int] = {}
    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=30, limits=limits) as client:
        end = time.perf_counter() + seconds
        t0 = time.perf_counter()
        await asyncio.gather(
            *(worker(client, images, end, k, lat, codes, errors) for k in range(concurrency))
        )
        wall = time.perf_counter() - t0
    a = np.array(lat) * 1000 if lat else np.array([0.0])
    return {
        "url_kind": "service", "seconds": round(wall, 1), "concurrency": concurrency,
        "requests_ok": len(lat), "status_codes": {str(k): v for k, v in sorted(codes.items())},
        "transport_errors": errors,
        "images_per_second": round(len(lat) / wall, 2),
        "latency_ms": {"p50": round(float(np.percentile(a, 50)), 1),
                       "p95": round(float(np.percentile(a, 95)), 1),
                       "p99": round(float(np.percentile(a, 99)), 1)},
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument(
        "--note", default="", help="settings of the server, e.g. 'model=student/1 ORT_THREADS=4'"
    )
    a = ap.parse_args()
    res = asyncio.run(run(a.url, a.seconds, a.concurrency))
    res |= {"date": datetime.now(UTC).date().isoformat(), "machine": platform.machine(),
            "processor": platform.processor(), "commit": git_commit(), "server_settings": a.note,
            "cpus": os.cpu_count()}  # fmt: skip
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
