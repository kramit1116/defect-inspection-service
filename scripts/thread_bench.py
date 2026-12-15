"""Does ONNX Runtime use more than one core here? A mechanism check, not a model result.

Builds a convolutional ONNX network (random weights, 800x128 input) and times it with 1 thread and
with N threads, for batch sizes 1, 4 and 8.
usage: python scripts/thread_bench.py [--threads 4] [--out results/file.json]
The real model has not been measured this way yet (its weights are only on Kaggle); see the README."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def conv_net(channels: int = 32, layers: int = 6) -> onnx.ModelProto:
    rng = np.random.default_rng(0)
    nodes, inits, prev, cin = [], [], "x", 1
    for i in range(layers):
        w = rng.normal(0, 0.1, (channels, cin, 3, 3)).astype(np.float32)
        inits.append(numpy_helper.from_array(w, f"w{i}"))
        nodes.append(helper.make_node("Conv", [prev, f"w{i}"], [f"c{i}"], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        prev, cin = f"r{i}", channels
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 1, 128, 800])
    y = helper.make_tensor_value_info(prev, TensorProto.FLOAT, None)
    m = helper.make_model(
        helper.make_graph(nodes, "bench", [x], [y], inits),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    m.ir_version = 9
    return m


def time_it(model: onnx.ModelProto, threads: int, batch: int, repeats: int = 5) -> float:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    s = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1).random((batch, 1, 128, 800), dtype=np.float32)
    s.run(None, {"x": x})
    t = time.perf_counter()
    for _ in range(repeats):
        s.run(None, {"x": x})
    return (time.perf_counter() - t) / repeats / batch * 1000  # ms per image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    model = conv_net()
    rows = [
        {"threads": t, "batch": b, "ms_per_image": round(time_it(model, t, b), 1)}
        for t in (1, a.threads)
        for b in (1, 4, 8)
    ]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    res = {
        "what": "synthetic conv network, random weights, 800x128; NOT the defect model",
        "date": datetime.now(UTC).date().isoformat(), "machine": platform.machine(),
        "cpus": os.cpu_count(), "onnxruntime": ort.__version__,
        "commit": commit.stdout.strip(), "rows": rows,
    }  # fmt: skip
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
