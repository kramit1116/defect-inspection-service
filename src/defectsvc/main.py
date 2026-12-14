"""Process entry point: `python -m defectsvc.main`. Configuration comes from environment variables.

MODELS_ROOT      directory with <name>/<version>/ model folders          (default: models)
DEFAULT_MODEL    `name/version` used the first time, when no state exists (required)
DATABASE_URL     Postgres DSN for the shared release state; memory if unset
ADMIN_TOKEN      enables the admin API when set
PORT             listen port (default 8000)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from .app import create_app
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
    return create_app(
        models_root=Path(e.get("MODELS_ROOT", "models")), store=store,
        admin_token=e.get("ADMIN_TOKEN") or None,
        max_batch=int(e.get("MAX_BATCH", "8")), max_wait_ms=float(e.get("MAX_WAIT_MS", "5")),
        max_queue=int(e.get("MAX_QUEUE", "64")),
    )  # fmt: skip


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))  # noqa: S104


if __name__ == "__main__":
    main()
