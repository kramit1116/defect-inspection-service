"""Review loop: pick uncertain images, keep them with their model masks, record human corrections.

Images are stored by content hash (the same picture is never queued twice). A decision keeps who
made it, which model produced the original masks and the final masks as RLE per class.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import deque
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from . import CLASSES
from . import rle as rle_codec

QUEUED, ACCEPTED, CORRECTED, SKIPPED = "queued", "accepted", "corrected", "skipped"
DECIDED = (ACCEPTED, CORRECTED)


class ReviewError(ValueError):
    pass


@dataclass(frozen=True)
class Item:
    id: str  # sha256 of the image file
    model: str  # model key that produced `original`
    uncertainty: float
    status: str
    original: dict[str, str]  # class -> RLE as returned by the model
    final: dict[str, str] | None = None  # class -> RLE after review
    labeller: str = ""
    created_at: str = ""
    decided_at: str = ""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate_masks(masks: dict[str, str]) -> dict[str, str]:
    """All four classes present and every RLE decodes inside the image."""
    if set(masks) != set(CLASSES):
        raise ReviewError(f"masks must have exactly the classes {list(CLASSES)}")
    for c, r in masks.items():
        try:
            rle_codec.decode(r)
        except ValueError as e:
            raise ReviewError(f"{c}: {e}") from e
    return masks


class ReviewStore(Protocol):
    def add(self, item: Item, image: bytes) -> bool: ...
    def get(self, item_id: str) -> Item | None: ...
    def image(self, item_id: str) -> bytes | None: ...
    def next_queued(self) -> Item | None: ...
    def counts(self) -> dict[str, int]: ...
    def decide(
        self, item_id: str, status: str, final: dict[str, str] | None, labeller: str
    ) -> Item: ...
    def drop(self, item_id: str) -> None: ...
    def queued(self) -> list[Item]: ...
    def decided(self) -> list[Item]: ...


def _store_image(root: Path, item_id: str, data: bytes) -> None:
    p = root / item_id[:2] / f"{item_id}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)


def _read_image(root: Path, item_id: str) -> bytes | None:
    if len(item_id) != 64 or any(ch not in "0123456789abcdef" for ch in item_id):
        return None
    p = root / item_id[:2] / f"{item_id}.png"
    return p.read_bytes() if p.is_file() else None


def decision(item: Item, status: str, final: dict[str, str] | None, labeller: str) -> Item:
    if item.status in DECIDED:
        raise ReviewError("already decided")
    if status == ACCEPTED:
        final = item.original
    elif status == CORRECTED:
        if final is None:
            raise ReviewError("a correction needs masks")
        final = validate_masks(final)
    elif status != SKIPPED:
        raise ReviewError(f"unknown status {status!r}")
    return replace(item, status=status, final=final if status != SKIPPED else None,
                   labeller=labeller, decided_at=now())  # fmt: skip


class MemoryReviewStore:
    def __init__(self, image_root: Path) -> None:
        self._root = image_root
        self._items: dict[str, Item] = {}
        self._lock = threading.Lock()

    def add(self, item: Item, image: bytes) -> bool:
        with self._lock:
            if item.id in self._items:
                return False
            _store_image(self._root, item.id, image)
            self._items[item.id] = replace(item, created_at=item.created_at or now())
            return True

    def get(self, item_id: str) -> Item | None:
        return self._items.get(item_id)

    def image(self, item_id: str) -> bytes | None:
        return _read_image(self._root, item_id)

    def queued(self) -> list[Item]:
        with self._lock:
            q = [i for i in self._items.values() if i.status == QUEUED]
        return sorted(q, key=lambda i: (-i.uncertainty, i.id))

    def next_queued(self) -> Item | None:
        q = self.queued()
        return q[0] if q else None

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in (QUEUED, ACCEPTED, CORRECTED, SKIPPED)}
        for i in self._items.values():
            out[i.status] += 1
        return out

    def decide(
        self, item_id: str, status: str, final: dict[str, str] | None, labeller: str
    ) -> Item:
        with self._lock:
            cur = self._items.get(item_id)
            if cur is None:
                raise KeyError(item_id)
            self._items[item_id] = new = decision(cur, status, final, labeller)
            return new

    def drop(self, item_id: str) -> None:
        with self._lock:
            if (i := self._items.get(item_id)) and i.status == QUEUED:
                del self._items[item_id]

    def decided(self) -> list[Item]:
        return sorted((i for i in self._items.values() if i.status in DECIDED), key=lambda i: i.id)


class Gate:
    """Decides which answers go to review: uncertainty at least `threshold`, and at most `rate`
    of the last `window` images. When the budget is used up, a more uncertain image replaces the
    least uncertain one still waiting, so the most uncertain images win."""

    def __init__(
        self, store: ReviewStore, *, threshold: float = 0.6, rate: float = 0.05, window: int = 200
    ) -> None:
        self.store, self.threshold = store, threshold
        self.budget = max(1, math.ceil(rate * window))
        self._window: deque[str | None] = deque(maxlen=window)  # id of an admitted image, else None
        self._lock = threading.Lock()

    def offer(self, image: bytes, model: str, uncertainty: float, original: dict[str, str]) -> bool:
        item_id = hashlib.sha256(image).hexdigest()
        with self._lock:
            if uncertainty < self.threshold:
                self._window.append(None)
                return False
            if sum(x is not None for x in self._window) >= self.budget:
                waiting = [
                    i for x in self._window if x and (i := self.store.get(x)) and i.status == QUEUED
                ]
                worst = min(waiting, key=lambda i: i.uncertainty, default=None)
                if worst is None or worst.uncertainty >= uncertainty:
                    self._window.append(None)
                    return False
                self.store.drop(worst.id)
                self._window = deque((None if x == worst.id else x for x in self._window),
                                     maxlen=self._window.maxlen)  # fmt: skip
            added = self.store.add(
                Item(item_id, model, uncertainty, QUEUED, original, created_at=now()), image
            )
            self._window.append(item_id if added else None)
            return added


def item_json(i: Item) -> dict[str, Any]:
    return asdict(i)


def canonical(entries: list[dict[str, Any]]) -> bytes:
    return json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()


def snapshot(store: ReviewStore) -> dict[str, Any]:
    """Freeze the accepted and corrected items. The id hashes only the content (image hash and
    final masks), so the same corrections always give the same id and a snapshot never changes."""
    entries = [{"image_sha256": i.id, "masks": i.final} for i in store.decided()]
    sid = hashlib.sha256(canonical(entries)).hexdigest()[:16]
    return {"id": sid, "count": len(entries), "entries": entries}


def export_snapshot(store: ReviewStore, out_dir: Path) -> dict[str, Any]:
    """Write `<out>/<id>/manifest.json` and the images, for a retraining job to read."""
    snap = snapshot(store)
    d = out_dir / snap["id"]
    (d / "images").mkdir(parents=True, exist_ok=True)
    for e in snap["entries"]:
        data = store.image(e["image_sha256"])
        if data is None or hashlib.sha256(data).hexdigest() != e["image_sha256"]:
            raise ReviewError(f"image {e['image_sha256']} is missing or changed")
        (d / "images" / f"{e['image_sha256']}.png").write_bytes(data)
    (d / "manifest.json").write_text(json.dumps(snap, indent=1, sort_keys=True))
    return snap


REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS review_items (
    id text PRIMARY KEY,
    model text NOT NULL,
    uncertainty double precision NOT NULL,
    status text NOT NULL,
    original jsonb NOT NULL,
    final jsonb,
    labeller text NOT NULL DEFAULT '',
    created_at text NOT NULL,
    decided_at text NOT NULL DEFAULT ''
);
"""
_COLS = "id, model, uncertainty, status, original, final, labeller, created_at, decided_at"


def _row(r: tuple[Any, ...]) -> Item:
    return Item(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])


class PgReviewStore:
    """Rows in Postgres, images as files; pods sharing the database must share the image volume."""

    def __init__(self, dsn: str, image_root: Path) -> None:
        import psycopg

        self._pg, self._dsn, self._root = psycopg, dsn, image_root
        with psycopg.connect(dsn) as c:
            c.execute(REVIEW_SCHEMA)

    def _q(self, sql: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._pg.connect(self._dsn) as c:
            cur = c.execute(sql, args)
            return cur.fetchall() if cur.description else []

    def add(self, item: Item, image: bytes) -> bool:
        _store_image(self._root, item.id, image)
        rows = self._q(
            f"INSERT INTO review_items ({_COLS}) VALUES (%s,%s,%s,%s,%s,NULL,'',%s,'') "
            "ON CONFLICT (id) DO NOTHING RETURNING id",
            (item.id, item.model, item.uncertainty, item.status, json.dumps(item.original),
             item.created_at or now()),
        )  # fmt: skip
        return bool(rows)

    def get(self, item_id: str) -> Item | None:
        rows = self._q(f"SELECT {_COLS} FROM review_items WHERE id = %s", (item_id,))
        return _row(rows[0]) if rows else None

    def image(self, item_id: str) -> bytes | None:
        return _read_image(self._root, item_id)

    def queued(self) -> list[Item]:
        rows = self._q(
            f"SELECT {_COLS} FROM review_items WHERE status = 'queued' "
            "ORDER BY uncertainty DESC, id"
        )
        return [_row(r) for r in rows]

    def next_queued(self) -> Item | None:
        rows = self._q(
            f"SELECT {_COLS} FROM review_items WHERE status = 'queued' "
            "ORDER BY uncertainty DESC, id LIMIT 1"
        )
        return _row(rows[0]) if rows else None

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in (QUEUED, ACCEPTED, CORRECTED, SKIPPED)}
        for status, n in self._q("SELECT status, count(*) FROM review_items GROUP BY status"):
            out[status] = int(n)
        return out

    def decide(
        self, item_id: str, status: str, final: dict[str, str] | None, labeller: str
    ) -> Item:
        cur = self.get(item_id)
        if cur is None:
            raise KeyError(item_id)
        new = decision(cur, status, final, labeller)
        rows = self._q(  # the status check makes two simultaneous decisions safe: one wins
            "UPDATE review_items SET status=%s, final=%s, labeller=%s, decided_at=%s "
            "WHERE id=%s AND status NOT IN ('accepted','corrected') RETURNING id",
            (new.status, json.dumps(new.final) if new.final else None, new.labeller,
             new.decided_at, item_id),
        )  # fmt: skip
        if not rows:
            raise ReviewError("already decided")
        return new

    def drop(self, item_id: str) -> None:
        self._q("DELETE FROM review_items WHERE id = %s AND status = 'queued'", (item_id,))

    def decided(self) -> list[Item]:
        rows = self._q(
            f"SELECT {_COLS} FROM review_items WHERE status IN ('accepted','corrected') ORDER BY id"
        )
        return [_row(r) for r in rows]
