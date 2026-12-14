"""HTTP API: POST /v1/inspect, /healthz, /readyz, /metrics (one model; routing comes in M5)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .batcher import Batcher, QueueFull
from .engine import Engine, Result
from .inputs import MAX_BATCH, MAX_BYTES, InvalidImage, decode_image

log = logging.getLogger("defectsvc")


def log_json(event: str, **fields: Any) -> None:
    log.info(json.dumps({"event": event, **fields}, separators=(",", ":")))


def create_app(
    model_dir: Path, *, max_batch: int = 8, max_wait_ms: float = 5.0, max_queue: int = 64
) -> FastAPI:
    reg = CollectorRegistry()
    m_req = Counter("inspect_requests_total", "Requests by status", ["status"], registry=reg)
    m_lat = Histogram(
        "inspect_latency_seconds", "End to end latency of one image", registry=reg,
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
    )  # fmt: skip
    m_batch = Histogram(
        "batch_size", "Images per model call", registry=reg, buckets=(1, 2, 4, 8, 16, 32)
    )
    m_depth = Gauge("queue_depth", "Images waiting for the model", registry=reg)
    state: dict[str, Any] = {"engine": None, "batcher": None}

    def on_batch(size: int, depth: int) -> None:
        m_batch.observe(size)
        m_depth.set(depth)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine = Engine(model_dir)
        engine.warm()
        batcher: Batcher[np.ndarray, Result] = Batcher(
            lambda xs: engine.predict(np.stack(xs)),
            max_batch=max_batch, max_wait_ms=max_wait_ms, max_queue=max_queue, on_batch=on_batch,
        )  # fmt: skip
        await batcher.start()
        state.update(engine=engine, batcher=batcher)
        log_json("model_loaded", model=engine.manifest.key, kind=engine.manifest.kind)
        yield
        await batcher.stop()

    app = FastAPI(title="defect inspection service", lifespan=lifespan)

    @app.exception_handler(InvalidImage)
    async def bad_image(_: Request, e: InvalidImage) -> JSONResponse:
        m_req.labels(str(e.status)).inc()
        return JSONResponse({"detail": str(e)}, status_code=e.status)

    async def run_one(data: bytes, resize: bool, rid: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        image = decode_image(data, resize=resize)
        batcher: Batcher[np.ndarray, Result] = state["batcher"]
        engine: Engine = state["engine"]
        try:
            res = await batcher.submit(image)
        except QueueFull:
            m_req.labels("503").inc()
            raise HTTPException(503, "busy, retry shortly", headers={"Retry-After": "1"}) from None
        dt = time.perf_counter() - t0
        m_lat.observe(dt)
        m_req.labels("200").inc()
        log_json("inspect", request_id=rid, model=engine.manifest.key, ms=round(dt * 1000, 2))
        return {
            "request_id": rid, "model": engine.manifest.key,
            "demo_model": engine.manifest.kind == "demo",
            "uncertainty": res.uncertainty,
            "classes": {k: asdict(v) for k, v in res.classes.items()},
        }  # fmt: skip

    async def read_limited(f: UploadFile) -> bytes:
        data = await f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise InvalidImage(f"image is larger than {MAX_BYTES} bytes", 413)
        return data

    @app.post("/v1/inspect")
    async def inspect(file: UploadFile = File(...), resize: bool = False) -> dict[str, Any]:  # noqa: B008
        return await run_one(await read_limited(file), resize, uuid.uuid4().hex)

    @app.post("/v1/inspect/batch")
    async def inspect_batch(
        files: list[UploadFile] = File(...),  # noqa: B008
        resize: bool = False,
    ) -> dict[str, Any]:
        if len(files) > MAX_BATCH:
            m_req.labels("413").inc()
            raise HTTPException(413, f"at most {MAX_BATCH} images per request")
        datas = [await read_limited(f) for f in files]
        rid = uuid.uuid4().hex
        results = await asyncio.gather(
            *(run_one(d, resize, f"{rid}-{i}") for i, d in enumerate(datas))
        )
        return {"request_id": rid, "results": results}

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz")
    async def readyz() -> dict[str, str]:
        if state["engine"] is None:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready", "model": state["engine"].manifest.key}

    @app.get("/metrics")
    async def metrics() -> Response:
        m_depth.set(state["batcher"].depth if state["batcher"] else 0)
        return Response(generate_latest(reg), media_type="text/plain; version=0.0.4")

    return app
