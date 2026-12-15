"""ONNX Runtime session for one model version, and the step from probabilities to answers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import CLASSES, HEIGHT, WIDTH
from . import rle as rle_codec
from .drift import FeatureRef, load_profile
from .manifest import Manifest
from .manifest import load as load_manifest
from .postprocess import gate_score, hysteresis


@dataclass(frozen=True)
class ClassResult:
    present: bool
    score: float  # presence gate score
    area: int
    rle: str


@dataclass(frozen=True)
class Result:
    classes: dict[str, ClassResult]
    uncertainty: float  # 0 = sure, 1 = on the decision boundary; used to pick images for review


class Engine:
    """Input `image` (B,1,H,W) in [0,1]; outputs `seg` (B,4,H,W) and `cls` (B,4), probabilities."""

    def __init__(self, directory: Path, threads: int = 0) -> None:
        self.manifest: Manifest = load_manifest(directory)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0: ONNX Runtime picks the number of physical cores
        self._sess = ort.InferenceSession(
            str(directory / self.manifest.onnx_file), opts, providers=["CPUExecutionProvider"]
        )
        profile = directory / "drift_profile.json"  # optional: aggregate reference statistics
        self.drift_profile: dict[str, FeatureRef] | None = (
            load_profile(profile) if profile.is_file() else None
        )
        names = {o.name for o in self._sess.get_outputs()}
        if names != {"seg", "cls"}:
            raise ValueError(f"model outputs must be seg and cls, got {sorted(names)}")

    def probabilities(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """images: (B,H,W) float32. Returns (seg (B,4,H,W), cls (B,4))."""
        x = np.ascontiguousarray(images[:, None, :, :], dtype=np.float32)
        seg, cls = self._sess.run(["seg", "cls"], {"image": x})
        return np.asarray(seg), np.asarray(cls)

    def predict(self, images: np.ndarray) -> list[Result]:
        seg, cls = self.probabilities(images)
        return postprocess(self.manifest, seg, cls)

    def warm(self) -> None:
        self.probabilities(np.zeros((1, HEIGHT, WIDTH), dtype=np.float32))


def postprocess(m: Manifest, seg: np.ndarray, cls: np.ndarray) -> list[Result]:
    gates = gate_score(seg, cls)
    out: list[Result] = []
    for b in range(seg.shape[0]):
        per: dict[str, ClassResult] = {}
        unc = 0.0
        for k, name in enumerate(CLASSES):
            p = m.params[name]
            mask = hysteresis(seg[b, k], float(gates[b, k]), p)
            per[name] = ClassResult(
                present=bool(mask.any()), score=float(gates[b, k]), area=int(mask.sum()),
                rle=rle_codec.encode(mask),
            )  # fmt: skip
            # 1.0 when the gate score sits exactly on the threshold, falling to 0 half a unit away
            unc = max(unc, 1.0 - min(1.0, abs(float(gates[b, k]) - p.cls_thr) / 0.5))
        out.append(Result(per, unc))
    return out
