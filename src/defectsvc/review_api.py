"""HTTP side of the review loop: next image, decide, snapshot, and the labelling page."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .review import ReviewError, ReviewStore, export_snapshot, item_json, snapshot

STATIC = Path(__file__).parent / "static"


class Decision(BaseModel):
    status: Literal["accepted", "corrected", "skipped"]
    masks: dict[str, str] | None = None  # RLE per class, required for "corrected"
    labeller: str


def review_router(
    store: ReviewStore,
    auth: Callable[..., str],
    snapshot_dir: Path | None,
    is_demo: Callable[[str], bool] = lambda _key: False,
) -> APIRouter:
    r = APIRouter()

    @r.get("/review")
    async def page() -> FileResponse:
        return FileResponse(STATIC / "review.html", media_type="text/html")

    @r.get("/review/static/{name}")
    async def asset(name: str) -> FileResponse:
        p = (STATIC / name).resolve()
        if p.parent != STATIC.resolve() or not p.is_file():
            raise HTTPException(404)
        return FileResponse(p)

    @r.get("/review/v1/next")
    async def next_item(_: str = Depends(auth)) -> dict[str, Any]:
        item = await asyncio.to_thread(store.next_queued)
        counts = await asyncio.to_thread(store.counts)
        return {
            "item": item_json(item) if item else None,
            "counts": counts,
            "demo_model": bool(item and is_demo(item.model)),
        }

    @r.get("/review/v1/items/{item_id}/image")
    async def image(item_id: str, _: str = Depends(auth)) -> Response:
        data = await asyncio.to_thread(store.image, item_id)
        if data is None:
            raise HTTPException(404, "no such image")
        return Response(data, media_type="image/png")

    @r.post("/review/v1/items/{item_id}/decision")
    async def decide(item_id: str, body: Decision, _: str = Depends(auth)) -> dict[str, Any]:
        try:
            item = await asyncio.to_thread(
                store.decide, item_id, body.status, body.masks, body.labeller.strip()[:64] or "anon"
            )
        except KeyError:
            raise HTTPException(404, "no such item") from None
        except ReviewError as e:
            raise HTTPException(409 if "already" in str(e) else 422, str(e)) from e
        return item_json(item)

    @r.post("/review/v1/snapshot")
    async def make_snapshot(_: str = Depends(auth)) -> dict[str, Any]:
        def go() -> dict[str, Any]:
            snap = export_snapshot(store, snapshot_dir) if snapshot_dir else snapshot(store)
            return {"id": snap["id"], "count": snap["count"], "exported": bool(snapshot_dir)}

        return await asyncio.to_thread(go)

    return r
