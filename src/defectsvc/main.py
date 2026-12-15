"""Process entry point: `python -m defectsvc.main`. Configuration comes from environment variables.

MODELS_ROOT      directory with <name>/<version>/ model folders          (default: models)
DEFAULT_MODEL    `name/version` used the first time, when no state exists (required)
DATABASE_URL     Postgres DSN for the shared release state; memory if unset
ADMIN_TOKEN      enables the admin API when set
PORT             listen port (default 8000)
REVIEW_DIR       directory for review images; setting it (with ADMIN_TOKEN) turns the review loop on
REVIEW_THRESHOLD uncertainty at or above which an answer may be queued (default 0.6)
REVIEW_RATE      at most this share of the last REVIEW_WINDOW images is queued (default 0.05)
REVIEW_WINDOW    window for the rate (default 200)
ORT_THREADS      ONNX Runtime intra-op threads per model (default 0 = ONNX Runtime decides)
SNAPSHOT_DIR     where review snapshots (training sets) go (default REVIEW_DIR/snapshots)
The review screen is protected by ADMIN_TOKEN, so it needs both. With DATABASE_URL the queue is in
Postgres, and pods that share the database must share REVIEW_DIR.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from .app import create_app
from .engine import Engine
from .review import Gate, MemoryReviewStore, PgReviewStore, ReviewStore
from .router import ReleaseState
from .store import MemoryStore, PgStore, StateStore


def build_app(env: dict[str, str] | None = None) -> FastAPI:
    e = dict(os.environ if env is None else env)
    default = e.get("DEFAULT_MODEL")
    if not default:
        raise SystemExit("DEFAULT_MODEL is required, for example demo/1")
    initial = ReleaseState(default)
    store: StateStore = (
        PgStore(e["DATABASE_URL"], initial) if e.get("DATABASE_URL") else MemoryStore(initial)
    )
    admin_token = e.get("ADMIN_TOKEN") or None
    review_store: ReviewStore | None = None
    gate: Gate | None = None
    snapshots: Path | None = None
    if e.get("REVIEW_DIR") and admin_token:
        root = Path(e["REVIEW_DIR"])
        review_store = (
            PgReviewStore(e["DATABASE_URL"], root / "images")
            if e.get("DATABASE_URL")
            else MemoryReviewStore(root / "images")
        )
        gate = Gate(
            review_store,
            threshold=float(e.get("REVIEW_THRESHOLD", "0.6")),
            rate=float(e.get("REVIEW_RATE", "0.05")),
            window=int(e.get("REVIEW_WINDOW", "200")),
        )
        snapshots = Path(e.get("SNAPSHOT_DIR") or root / "snapshots")
    threads = int(e.get("ORT_THREADS", "0"))
    return create_app(
        engine_factory=lambda d: Engine(d, threads=threads),
        models_root=Path(e.get("MODELS_ROOT", "models")), store=store,
        admin_token=admin_token,
        review_store=review_store, review_gate=gate, snapshot_dir=snapshots,
        max_batch=int(e.get("MAX_BATCH", "8")), max_wait_ms=float(e.get("MAX_WAIT_MS", "5")),
        max_queue=int(e.get("MAX_QUEUE", "64")),
    )  # fmt: skip


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))  # noqa: S104


if __name__ == "__main__":
    main()
