"""HTTP API: inspection, release control (primary / canary / shadow / rollback), health, metrics."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import io
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from . import CLASSES
from .batcher import QueueFull, Stopped
from .bodylimit import BodyLimit
from .compare import compare
from .drift import DriftMonitor, image_features, output_features
from .engine import Engine, Result
from .fleet import EngineFactory, Fleet, Loaded, UnknownModel
from .inputs import MAX_BATCH, MAX_BYTES, InvalidImage, decode_image
from .review import Gate, ReviewStore
from .review_api import review_router
from .rollout import Monitor, Rule
from .router import ReleaseState, StateError, route
from .store import Conflict, MemoryStore, StateStore

log = logging.getLogger("defectsvc")


def log_json(event: str, **fields: Any) -> None:
    log.info(json.dumps({"event": event, **fields}, separators=(",", ":")))


class ReleaseRequest(BaseModel):
    """Fields left out keep their value. `canary: ""` clears the canary, `shadow: ""` the shadow."""

    primary: str | None = None
    canary: str | None = None
    canary_percent: float | None = None
    shadow: str | None = None
    reason: str = ""
    expected_version: int | None = None


def create_app(
    model_dir: Path | None = None, *, models_root: Path | None = None,
    store: StateStore | None = None, admin_token: str | None = None, poll_seconds: float = 3.0,
    max_batch: int = 8, max_wait_ms: float = 5.0, max_queue: int = 64,
    rule: Rule | None = None, engine_factory: EngineFactory = Engine,
    drift_window: int = 500, drift_min_rows: int = 200,
    review_store: ReviewStore | None = None, review_gate: Gate | None = None,
    snapshot_dir: Path | None = None,
) -> FastAPI:  # fmt: skip
    """Give `model_dir` (models/<name>/<version>) for a single model, or `models_root` and a `store`
    that says which versions are live. With no `admin_token` the admin API does not exist."""
    if model_dir is not None:
        models_root = models_root or model_dir.parent.parent
        initial_key = f"{model_dir.parent.name}/{model_dir.name}"
    elif models_root is None or store is None:
        raise ValueError("give model_dir, or both models_root and store")
    else:
        initial_key = ""
    store = store or MemoryStore(ReleaseState(initial_key))
    assert models_root is not None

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
    m_route = Counter("route_requests_total", "Served requests", ["role", "model"], registry=reg)
    m_fallback = Counter("canary_fallback_total", "Canary failed, primary answered", registry=reg)
    m_shadow = Counter("shadow_total", "Shadow runs by outcome", ["outcome"], registry=reg)
    m_flip = Counter(
        "shadow_presence_flips_total", "Shadow disagreed on presence", ["class"], registry=reg
    )
    m_iou = Histogram(
        "shadow_mask_iou", "Mask IoU between served and shadow answers", ["class"], registry=reg,
        buckets=(0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
    )  # fmt: skip
    m_version = Gauge("release_state_version", "Version of the release state", registry=reg)
    m_rollback = Counter("auto_rollback_total", "Automatic rollbacks", registry=reg)
    m_drift = Gauge(
        "drift_psi", "PSI of a feature over the last window vs reference", ["feature"], registry=reg
    )
    m_review = Gauge("review_items", "Review items by status", ["status"], registry=reg)
    drift: dict[str, Any] = {"monitor": None, "n": 0, "features": set()}

    def on_batch(_key: str, size: int, depth: int) -> None:
        m_batch.observe(size)
        m_depth.set(fleet.depth())

    fleet = Fleet(
        models_root, factory=engine_factory, max_batch=max_batch, max_wait_ms=max_wait_ms,
        max_queue=max_queue, on_batch=on_batch,
    )  # fmt: skip
    monitor = Monitor(rule or Rule())
    st: dict[str, Any] = {"release": None, "version": 0}
    shadow_tasks: set[asyncio.Task[None]] = set()

    async def apply(release: ReleaseState, version: int) -> None:
        """Load what the state needs, then swap it in; if a load fails, the old state stays."""
        keys = {release.primary}
        keys |= {k for k in (release.canary, release.shadow) if k}
        for k in sorted(keys):
            await fleet.ensure(k)
        old: ReleaseState | None = st["release"]
        if old is None or (old.canary, old.primary) != (release.canary, release.primary):
            monitor.reset()
        if old is None or old.primary != release.primary:
            profile = fleet.get(release.primary).engine.drift_profile  # type: ignore[union-attr]
            drift["monitor"] = (
                DriftMonitor(profile, drift_window, drift_min_rows) if profile else None
            )
            for f in list(m_drift._metrics):  # noqa: SLF001  clear stale series of the old model
                m_drift.remove(*f)
        st["release"], st["version"] = release, version
        m_version.set(version)
        await fleet.retain(keys)

    async def refresh() -> None:
        release, version = await asyncio.to_thread(store.get)
        if version != st["version"]:
            await apply(release, version)
            log_json("release_state", version=version, **asdict(release))

    async def poll() -> None:
        while True:
            await asyncio.sleep(poll_seconds)
            try:
                await refresh()
            except Exception as e:  # noqa: BLE001  keep serving the last good state
                log_json("release_poll_failed", error=repr(e))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await refresh()
        task = asyncio.create_task(poll())
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        for t in list(shadow_tasks):
            t.cancel()
        await fleet.stop()

    app = FastAPI(title="defect inspection service", lifespan=lifespan)
    app.add_middleware(BodyLimit, max_bytes=MAX_BATCH * MAX_BYTES + 64 * 1024)

    def is_demo(key: str) -> bool:
        loaded = fleet.get(key)
        return loaded is not None and loaded.engine.manifest.kind == "demo"

    @app.exception_handler(InvalidImage)
    async def bad_image(_: Request, e: InvalidImage) -> JSONResponse:
        m_req.labels(str(e.status)).inc()
        return JSONResponse({"detail": str(e)}, status_code=e.status)

    async def rollback_if_needed() -> None:
        reason = monitor.verdict()
        release: ReleaseState = st["release"]
        if reason is None or release.canary is None:
            return
        monitor.reset()  # one decision per canary, even if the write below is slow
        new = replace(release, canary=None, canary_percent=0.0)
        try:
            await asyncio.to_thread(
                store.set,
                new,
                expected_version=st["version"],
                actor="auto-rollback",
                action="rollback",
                reason=reason,
            )
        except Conflict:
            await refresh()  # someone else changed the state first: nothing was rolled back here
            return
        m_rollback.inc()
        log_json("auto_rollback", canary=release.canary, reason=reason)
        await refresh()

    async def run_shadow(key: str, image: np.ndarray, served: Result) -> None:
        try:
            loaded = fleet.get(key)
            if loaded is None:
                m_shadow.labels("not_loaded").inc()
                return
            res = await loaded.batcher.submit(image)
            d = compare(served, res)
            for c in CLASSES:
                m_iou.labels(c).observe(d.iou[c])
            for c in d.presence_flips:
                m_flip.labels(c).inc()
            m_shadow.labels("ok").inc()
        except QueueFull:
            m_shadow.labels("dropped").inc()
        except Exception as e:  # noqa: BLE001  a shadow failure never reaches a caller
            m_shadow.labels("error").inc()
            log_json("shadow_failed", model=key, error=repr(e))

    async def run_one(data: bytes, resize: bool, rid: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        image = decode_image(data, resize=resize)
        release: ReleaseState = st["release"]
        r = route(rid, release)
        served_key, role = r.serve, r.role
        loaded: Loaded
        try:
            for attempt in (0, 1):
                found = fleet.get(served_key)
                if found is None:
                    raise RuntimeError(f"{served_key} is not loaded")
                loaded = found
                t1 = time.perf_counter()
                try:
                    res = await loaded.batcher.submit(image)
                except Stopped:
                    # a release swapped the models between routing and submit: route again once
                    if attempt:
                        raise
                    release = st["release"]
                    r = route(rid, release)
                    served_key, role = r.serve, r.role
                    continue
                break
            monitor.record(role, True, (time.perf_counter() - t1) * 1000)
        except QueueFull:
            m_req.labels("503").inc()
            raise HTTPException(503, "busy, retry shortly", headers={"Retry-After": "1"}) from None
        except Exception as e:  # noqa: BLE001
            if role != "canary":
                monitor.record("primary", False, (time.perf_counter() - t0) * 1000)
                raise
            monitor.record("canary", False, (time.perf_counter() - t0) * 1000)
            m_fallback.inc()
            log_json("canary_failed", request_id=rid, model=served_key, error=repr(e))
            served_key, role = release.primary, "primary"
            primary = fleet.get(served_key)
            assert primary is not None
            try:
                res = await primary.batcher.submit(image)
                loaded = primary
            except QueueFull:
                m_req.labels("503").inc()
                raise HTTPException(
                    503, "busy, retry shortly", headers={"Retry-After": "1"}
                ) from None
        dm: DriftMonitor | None = drift["monitor"]
        if dm is not None and role == "primary":
            row = image_features(image) | output_features(
                {k: asdict(v) for k, v in res.classes.items()}
            )
            dm.add(row)
            drift["n"] += 1
            if drift["n"] % 25 == 0:
                for feature, score in dm.scores().items():
                    m_drift.labels(feature).set(score)
                    drift["features"].add(feature)
        if review_gate is not None and role == "primary":
            masks = {k: v.rle for k, v in res.classes.items()}
            await asyncio.to_thread(
                review_gate.offer, to_png(image), served_key, res.uncertainty, masks
            )
        if r.shadow:
            t = asyncio.create_task(run_shadow(r.shadow, image, res))
            shadow_tasks.add(t)
            t.add_done_callback(shadow_tasks.discard)
        await rollback_if_needed()
        dt = time.perf_counter() - t0
        m_lat.observe(dt)
        m_req.labels("200").inc()
        m_route.labels(role, served_key).inc()
        log_json("inspect", request_id=rid, model=served_key, role=role, ms=round(dt * 1000, 2))
        return {
            "request_id": rid, "model": served_key, "route": role,
            "demo_model": loaded.engine.manifest.kind == "demo",
            "uncertainty": res.uncertainty,
            "classes": {k: asdict(v) for k, v in res.classes.items()},
        }  # fmt: skip

    def to_png(image: np.ndarray) -> bytes:
        """The decoded grey image (what the model saw and the masks refer to), as PNG."""
        buf = io.BytesIO()
        Image.fromarray(np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)).save(buf, "PNG")
        return buf.getvalue()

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
        release: ReleaseState | None = st["release"]
        if release is None or fleet.get(release.primary) is None:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready", "model": release.primary}

    @app.get("/metrics")
    async def metrics() -> Response:
        m_depth.set(fleet.depth())
        if review_store is not None:
            counts = await asyncio.to_thread(review_store.counts)
            for status, n in counts.items():
                m_review.labels(status).set(n)
        return Response(generate_latest(reg), media_type="text/plain; version=0.0.4")

    # ---- admin: release control -------------------------------------------------------------
    if admin_token:

        def auth(authorization: str = Header(default="")) -> str:
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                token.encode(), admin_token.encode()
            ):
                raise HTTPException(401, "admin token required")
            return "admin"

        if review_store is not None:
            app.include_router(review_router(review_store, auth, snapshot_dir, is_demo))

        @app.get("/admin/v1/state")
        async def get_state(_: str = Depends(auth)) -> dict[str, Any]:
            release, version = await asyncio.to_thread(store.get)
            return {"version": version, **asdict(release)}

        @app.get("/admin/v1/models")
        async def list_models(_: str = Depends(auth)) -> dict[str, Any]:
            return {"models": fleet.versions()}

        @app.get("/admin/v1/audit")
        async def get_audit(limit: int = 50, _: str = Depends(auth)) -> dict[str, Any]:
            entries = await asyncio.to_thread(store.audit, min(max(limit, 1), 500))
            return {"entries": [asdict(e) for e in entries]}

        async def change(new: ReleaseState, expected: int | None, action: str, reason: str) -> Any:
            try:
                new.validate()
                for k in {new.primary, new.canary, new.shadow} - {None, ""}:
                    assert k is not None
                    await fleet.ensure(k)  # a version that will not load is refused here
                version = await asyncio.to_thread(
                    store.set,
                    new,
                    expected_version=expected,
                    actor="admin",
                    action=action,
                    reason=reason,
                )
            except (StateError, UnknownModel) as e:
                raise HTTPException(422, str(e)) from e
            except Conflict as e:
                raise HTTPException(409, str(e)) from e
            await refresh()
            return {"version": version, **asdict(new)}

        @app.post("/admin/v1/release")
        async def release(body: ReleaseRequest, _: str = Depends(auth)) -> Any:
            cur: ReleaseState = (await asyncio.to_thread(store.get))[0]
            canary = cur.canary if body.canary is None else (body.canary or None)
            pct = cur.canary_percent if body.canary_percent is None else body.canary_percent
            new = ReleaseState(
                primary=body.primary or cur.primary, canary=canary,
                canary_percent=pct if canary else 0.0,
                shadow=cur.shadow if body.shadow is None else (body.shadow or None),
            )  # fmt: skip
            return await change(new, body.expected_version, "release", body.reason)

        @app.post("/admin/v1/rollback")
        async def rollback(reason: str = "", _: str = Depends(auth)) -> Any:
            """One call: drop the canary and the shadow. Primary is untouched."""
            cur = (await asyncio.to_thread(store.get))[0]
            return await change(
                replace(cur, canary=None, canary_percent=0.0, shadow=None), None, "rollback", reason
            )

    return app
