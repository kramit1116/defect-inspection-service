"""The loaded models: one ONNX session and one batcher for each model key in use."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .batcher import Batcher
from .engine import Engine, Result

EngineFactory = Callable[[Path], Engine]


@dataclass
class Loaded:
    engine: Engine
    batcher: Batcher[np.ndarray, Result]


class UnknownModel(ValueError):
    pass


class Fleet:
    def __init__(
        self, root: Path, *, factory: EngineFactory = Engine, max_batch: int = 8,
        max_wait_ms: float = 5.0, max_queue: int = 64,
        on_batch: Callable[[str, int, int], None] | None = None,
    ) -> None:  # fmt: skip
        self.root = root
        self._factory = factory
        self._kw = {"max_batch": max_batch, "max_wait_ms": max_wait_ms, "max_queue": max_queue}
        self._on_batch = on_batch
        self._loaded: dict[str, Loaded] = {}
        self._lock = asyncio.Lock()

    def directory(self, key: str) -> Path:
        name, _, version = key.partition("/")
        if not name or not version or ".." in key or key.count("/") != 1:
            raise UnknownModel(f"bad model key {key!r}")
        return self.root / name / version

    def versions(self) -> list[str]:
        out = []
        for m in sorted(self.root.glob("*/*/manifest.json")):
            out.append(f"{m.parent.parent.name}/{m.parent.name}")
        return out

    def get(self, key: str) -> Loaded | None:
        return self._loaded.get(key)

    async def ensure(self, key: str) -> Loaded:
        """Load a model (checksum verified, warmed up) if it is not loaded yet."""
        async with self._lock:
            if key in self._loaded:
                return self._loaded[key]
            d = self.directory(key)
            if not (d / "manifest.json").is_file():
                raise UnknownModel(f"no model {key!r}")

            def load() -> Engine:
                e = self._factory(d)
                e.warm()
                return e

            engine = await asyncio.to_thread(load)

            def on_batch(size: int, depth: int, _k: str = key) -> None:
                if self._on_batch:
                    self._on_batch(_k, size, depth)

            batcher: Batcher[np.ndarray, Result] = Batcher(
                lambda xs: engine.predict(np.stack(xs)),
                on_batch=on_batch,
                **self._kw,  # type: ignore[arg-type]
            )
            await batcher.start()
            self._loaded[key] = Loaded(engine, batcher)
            return self._loaded[key]

    async def retain(self, keys: set[str]) -> None:
        """Stop and drop every model not in `keys`."""
        async with self._lock:
            for k in [k for k in self._loaded if k not in keys]:
                await self._loaded.pop(k).batcher.stop()

    async def stop(self) -> None:
        await self.retain(set())

    def depth(self) -> int:
        return sum(m.batcher.depth for m in self._loaded.values())
