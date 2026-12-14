"""Smoke test against a running service: health, one inspection, metrics.
usage: python scripts/smoke.py http://localhost:8000"""

from __future__ import annotations

import io
import sys

import httpx
from PIL import Image

from defectsvc.synth import make_sample


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    with httpx.Client(base_url=base, timeout=10) as c:
        assert c.get("/healthz").json()["status"] == "alive"
        ready = c.get("/readyz")
        assert ready.status_code == 200, ready.text
        buf = io.BytesIO()
        Image.fromarray(make_sample(1)[0]).save(buf, "PNG")
        r = c.post("/v1/inspect", files={"file": ("a.png", buf.getvalue(), "image/png")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body["classes"]) == {"defect_a", "defect_b", "defect_c", "defect_d"}
        assert "inspect_requests_total" in c.get("/metrics").text
        print("smoke ok:", body["model"], body["route"])


if __name__ == "__main__":
    main()
