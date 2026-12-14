"""Which model answers a request: primary, canary, and which one is shadowed.

The decision is a pure function of the request id and the release state. A stable hash
(not `random`) sends a retried request the same way and lets a test count the share exactly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


class StateError(ValueError):
    pass


@dataclass(frozen=True)
class ReleaseState:
    """Model keys are `name/version`. `canary_percent` is 0 to 100 and may have one decimal."""

    primary: str
    canary: str | None = None
    canary_percent: float = 0.0
    shadow: str | None = None

    def validate(self) -> None:
        if not self.primary:
            raise StateError("primary is required")
        if not 0 <= self.canary_percent <= 100:
            raise StateError("canary_percent must be between 0 and 100")
        if self.canary is None and self.canary_percent:
            raise StateError("canary_percent set without a canary model")
        if self.canary == self.primary:
            raise StateError("canary must differ from primary")
        if self.shadow == self.primary:
            raise StateError("shadow must differ from primary")


@dataclass(frozen=True)
class Route:
    serve: str  # model key whose answer is returned
    role: str  # "primary" or "canary"
    shadow: str | None  # model key to run on a copy, never returned


def bucket(request_id: str) -> int:
    """Stable number in 0..9999 for a request id."""
    return int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:8], "big") % 10_000


def route(request_id: str, state: ReleaseState) -> Route:
    if state.canary and bucket(request_id) < state.canary_percent * 100:
        return Route(state.canary, "canary", state.shadow)
    return Route(state.primary, "primary", state.shadow)
