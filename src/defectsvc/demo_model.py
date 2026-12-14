"""Train a tiny segmentation model on synthetic images and export it as a servable model directory.

Only for demos and tests: it learns the four synthetic defect shapes of `synth.py`, nothing
else. Needs torch (`pip install -e ".[train]"`).
Usage: python -m defectsvc.demo_model --out models --steps 250
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import CLASSES, HEIGHT, WIDTH
from .manifest import sha256_file
from .synth import make_sample


class TinyNet(nn.Module):
    """Small U-Net-like model: 1x128x800 in, 4 mask and 4 presence probabilities out."""

    def __init__(self, w: int = 12) -> None:
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.e1 = block(1, w)
        self.e2 = block(w, 2 * w)
        self.e3 = block(2 * w, 4 * w)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.d2 = block(6 * w, 2 * w)
        self.d1 = block(3 * w, w)
        self.seg = nn.Conv2d(w, 4, 1)
        self.cls = nn.Linear(4 * w, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        d = self.d2(torch.cat([self.up(c), b], 1))
        d = self.d1(torch.cat([self.up(d), a], 1))
        seg = torch.sigmoid(self.seg(d))
        cls = torch.sigmoid(self.cls(c.amax(dim=(2, 3))))
        return seg, cls


def batch(seeds: list[int], rate: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ms = zip(*(make_sample(s, rate) for s in seeds), strict=True)
    x = torch.from_numpy(np.stack(xs)).float().div(255).unsqueeze(1)
    m = torch.from_numpy(np.stack(ms)).float()
    return x, m, (m.amax(dim=(2, 3)) > 0).float()


def dice_loss(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    inter = (p * t).sum(dim=(2, 3))
    return (1 - (2 * inter + 1) / (p.sum(dim=(2, 3)) + t.sum(dim=(2, 3)) + 1)).mean()


def train(steps: int, bs: int = 8, seed: int = 0) -> TinyNet:
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    net = TinyNet()
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    bce = nn.BCELoss()
    t0 = time.time()
    for step in range(steps):
        x, m, c = batch(
            [100_000 + step * bs + i for i in range(bs)]
        )  # training seeds start at 100000
        seg, cls = net(x)
        loss = bce(seg, m) + dice_loss(seg, m) + bce(cls, c)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return net.eval()


def export(net: TinyNet, directory: Path, name: str, version: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 1, HEIGHT, WIDTH)
    torch.onnx.export(
        net, (dummy,), str(directory / "model.onnx"), input_names=["image"],
        output_names=["seg", "cls"], opset_version=18, dynamo=False,
        dynamic_axes={"image": {0: "B"}, "seg": {0: "B"}, "cls": {0: "B"}},
    )  # fmt: skip
    params = {
        c: {"cls_thr": 0.5, "high_thr": 0.6, "low_thr": 0.4, "min_area": 30, "min_cc_area": 15}
        for c in CLASSES
    }
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "version": version,
                "kind": "demo",
                "onnx_file": "model.onnx",
                "onnx_sha256": sha256_file(directory / "model.onnx"),
                "params": params,
                "notes": "tiny model trained on synthetic images only (defectsvc.demo_model)",
            },
            indent=1,
        )
    )
    return directory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--name", default="demo")
    ap.add_argument("--version", default="1")
    a = ap.parse_args()
    net = train(a.steps)
    print("wrote", export(net, a.out / a.name / a.version, a.name, a.version))


if __name__ == "__main__":
    main()
