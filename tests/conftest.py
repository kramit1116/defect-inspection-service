"""A tiny hand-built ONNX model, so the serving code is tested without torch or real weights."""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from defectsvc import CLASSES, HEIGHT, WIDTH
from defectsvc.manifest import sha256_file

# seg_k = sigmoid(scale_k * (image - 0.5)); cls = max over pixels of seg.
# Bright images fire classes 0 and 2, dark images fire classes 1 and 3 (negative scale).
SCALES = np.array([30.0, -30.0, 30.0, -30.0], dtype=np.float32).reshape(4, 1, 1)


def build_tiny_model() -> onnx.ModelProto:
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, ["B", 1, HEIGHT, WIDTH])
    seg = helper.make_tensor_value_info("seg", TensorProto.FLOAT, ["B", 4, HEIGHT, WIDTH])
    cls = helper.make_tensor_value_info("cls", TensorProto.FLOAT, ["B", 4])
    inits = [
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "half"),
        numpy_helper.from_array(SCALES, "scales"),
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes"),
    ]
    nodes = [
        helper.make_node("Sub", ["image", "half"], ["centred"]),
        helper.make_node("Mul", ["centred", "scales"], ["scaled"]),
        helper.make_node("Sigmoid", ["scaled"], ["seg"]),
        helper.make_node("ReduceMax", ["seg", "axes"], ["cls"], keepdims=0),
    ]
    g = helper.make_graph(nodes, "tiny", [image], [seg, cls], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


def write_model_dir(root: Path, name="tiny", version="1", kind="demo") -> Path:
    d = root / name / version
    d.mkdir(parents=True)
    onnx.save(build_tiny_model(), str(d / "model.onnx"))
    params = {
        c: {"cls_thr": 0.5, "high_thr": 0.8, "low_thr": 0.5, "min_area": 100, "min_cc_area": 50}
        for c in CLASSES
    }
    (d / "manifest.json").write_text(json.dumps({
        "name": name, "version": version, "onnx_file": "model.onnx", "kind": kind,
        "onnx_sha256": sha256_file(d / "model.onnx"), "params": params,
    }))  # fmt: skip
    return d


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    return write_model_dir(tmp_path / "models")


def write_variant(root: Path, name: str, version: str, scales: list[float]) -> Path:
    """Another version of the tiny model whose classes respond differently (for release tests)."""

    d = write_model_dir(root, name, version)
    m = build_tiny_model()
    for init in m.graph.initializer:
        if init.name == "scales":
            arr = np.array(scales, np.float32).reshape(4, 1, 1)
            init.CopyFrom(numpy_helper.from_array(arr, "scales"))
    onnx.save(m, str(d / "model.onnx"))
    raw = json.loads((d / "manifest.json").read_text())
    raw["onnx_sha256"] = sha256_file(d / "model.onnx")
    (d / "manifest.json").write_text(json.dumps(raw))
    return d
