"""Where the release state lives, so every pod agrees, and the audit trail of each change.

`MemoryStore` is for tests and for a single process without a database; `PgStore` is the shared one.
Both keep a version number: a writer says which version it saw, and a stale write is refused instead
of silently overwriting someone else's change.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from .router import ReleaseState


class Conflict(Exception):
    """The state changed since the caller read it."""


@dataclass(frozen=True)
class AuditEntry:
    id: int
    at: str
    actor: str
    action: str
    reason: str
    before: dict[str, Any]
    after: dict[str, Any]


class StateStore(Protocol):
    def get(self) -> tuple[ReleaseState, int]: ...
    def set(
        self,
        state: ReleaseState,
        *,
        expected_version: int | None,
        actor: str,
        action: str,
        reason: str = "",
    ) -> int: ...
    def audit(self, limit: int = 50) -> list[AuditEntry]: ...


class MemoryStore:
    def __init__(self, initial: ReleaseState) -> None:
        initial.validate()
        self._state, self._version = initial, 1
        self._audit: list[AuditEntry] = []
        self._lock = threading.Lock()

    def get(self) -> tuple[ReleaseState, int]:
        with self._lock:
            return self._state, self._version

    def set(
        self,
        state: ReleaseState,
        *,
        expected_version: int | None,
        actor: str,
        action: str,
        reason: str = "",
    ) -> int:
        state.validate()
        with self._lock:
            if expected_version is not None and expected_version != self._version:
                raise Conflict(f"at version {self._version}, caller saw {expected_version}")
            self._audit.append(AuditEntry(
                len(self._audit) + 1, datetime.now(UTC).isoformat(), actor, action, reason,
                asdict(self._state), asdict(state),
            ))  # fmt: skip
            self._state, self._version = state, self._version + 1
            return self._version

    def audit(self, limit: int = 50) -> list[AuditEntry]:
        with self._lock:
            return list(reversed(self._audit))[:limit]


SCHEMA = """
CREATE TABLE IF NOT EXISTS release_state (
    id int PRIMARY KEY CHECK (id = 1),
    version int NOT NULL,
    state jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS release_audit (
    id bigserial PRIMARY KEY,
    at timestamptz NOT NULL DEFAULT now(),
    actor text NOT NULL,
    action text NOT NULL,
    reason text NOT NULL DEFAULT '',
    before jsonb NOT NULL,
    after jsonb NOT NULL
);
"""


class PgStore:
    """One row holds the state; an UPDATE ... WHERE version = x makes the write atomic."""

    def __init__(self, dsn: str, initial: ReleaseState) -> None:
        import psycopg  # imported here so the package works without a database driver

        self._psycopg = psycopg
        self._dsn = dsn
        initial.validate()
        with psycopg.connect(dsn) as conn:
            conn.execute(SCHEMA)
            conn.execute(
                "INSERT INTO release_state (id, version, state) VALUES (1, 1, %s) "
                "ON CONFLICT (id) DO NOTHING",
                (json.dumps(asdict(initial)),),
            )

    def get(self) -> tuple[ReleaseState, int]:
        with self._psycopg.connect(self._dsn) as conn:
            row = conn.execute("SELECT state, version FROM release_state WHERE id = 1").fetchone()
        assert row is not None
        return ReleaseState(**row[0]), int(row[1])

    def set(
        self,
        state: ReleaseState,
        *,
        expected_version: int | None,
        actor: str,
        action: str,
        reason: str = "",
    ) -> int:
        state.validate()
        with self._psycopg.connect(self._dsn) as conn:
            cur = conn.execute(
                "SELECT state, version FROM release_state WHERE id = 1 FOR UPDATE"
            ).fetchone()
            assert cur is not None
            before, version = cur[0], int(cur[1])
            if expected_version is not None and expected_version != version:
                raise Conflict(f"state is at version {version}, caller saw {expected_version}")
            conn.execute(
                "UPDATE release_state SET state = %s, version = %s WHERE id = 1",
                (json.dumps(asdict(state)), version + 1),
            )
            conn.execute(
                "INSERT INTO release_audit (actor, action, reason, before, after) "
                "VALUES (%s, %s, %s, %s, %s)",
                (actor, action, reason, json.dumps(before), json.dumps(asdict(state))),
            )
            return version + 1

    def audit(self, limit: int = 50) -> list[AuditEntry]:
        with self._psycopg.connect(self._dsn) as conn:
            rows = conn.execute(
                "SELECT id, at, actor, action, reason, before, after FROM release_audit "
                "ORDER BY id DESC LIMIT %s",
                (limit,),
            ).fetchall()
        return [AuditEntry(r[0], r[1].isoformat(), r[2], r[3], r[4], r[5], r[6]) for r in rows]
