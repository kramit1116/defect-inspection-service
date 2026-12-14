"""Automatic rollback rule: compare the canary with the primary over their last N requests each."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    window: int = 200  # last N requests of each route
    min_samples: int = 50  # canary requests needed before any decision
    error_margin: float = 0.02  # canary error rate may exceed primary's by this much (absolute)
    p95_factor: float = 1.5  # canary p95 may be this many times the primary's p95
    p95_slack_ms: float = 5.0  # plus this much, so tiny primary latencies do not trip it


def p95(values: list[float]) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


class Window:
    def __init__(self, size: int) -> None:
        self._d: deque[tuple[bool, float]] = deque(maxlen=size)

    def add(self, ok: bool, ms: float) -> None:
        self._d.append((ok, ms))

    def __len__(self) -> int:
        return len(self._d)

    def error_rate(self) -> float:
        return sum(not ok for ok, _ in self._d) / len(self._d) if self._d else 0.0

    def p95_ms(self) -> float:
        return p95([ms for ok, ms in self._d if ok]) if any(ok for ok, _ in self._d) else 0.0


class Monitor:
    """Feed it every served request; `verdict()` returns a reason to roll back, or None.
    It forgets everything when the canary changes (`reset`), so an old canary cannot condemn
    a new one."""

    def __init__(self, rule: Rule = Rule()) -> None:  # noqa: B008  Rule is frozen
        self.rule = rule
        self.reset()

    def reset(self) -> None:
        self.primary = Window(self.rule.window)
        self.canary = Window(self.rule.window)

    def record(self, role: str, ok: bool, ms: float) -> None:
        (self.canary if role == "canary" else self.primary).add(ok, ms)

    def verdict(self) -> str | None:
        r = self.rule
        if len(self.canary) < r.min_samples:
            return None
        ce, pe = self.canary.error_rate(), self.primary.error_rate()
        if ce > pe + r.error_margin:
            return f"canary error rate {ce:.1%} vs primary {pe:.1%} (margin {r.error_margin:.1%})"
        if len(self.primary) >= r.min_samples:
            cl, pl = self.canary.p95_ms(), self.primary.p95_ms()
            if cl > pl * r.p95_factor + r.p95_slack_ms:
                return f"canary p95 {cl:.1f} ms vs primary {pl:.1f} ms (limit x{r.p95_factor})"
        return None
