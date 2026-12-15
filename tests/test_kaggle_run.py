"""Kaggle kernel helpers (kaggle/distill/run.py) must agree with the service code."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from defectsvc import drift, postprocess, rle
from defectsvc.synth import make_sample

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kernel_run", ROOT / "kaggle/distill/run.py")
assert spec and spec.loader
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_rle_matches_service_codec_both_ways() -> None:
    _, masks = make_sample(3, 1.0)
    for k in range(4):
        text = rle.encode(masks[k])
        assert run.rle_encode(masks[k]) == text
        assert np.array_equal(run.rle_decode(text), masks[k])


def test_split_is_deterministic_stratified_and_disjoint() -> None:
    rng = np.random.default_rng(0)
    has = rng.random((2000, 4)) < np.array([0.1, 0.03, 0.4, 0.2])
    tr, va = run.stratified_split(has)
    tr2, va2 = run.stratified_split(has)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)
    assert not set(tr) & set(va) and len(tr) + len(va) == len(has)
    assert abs(len(va) / len(has) - 0.15) < 0.02
    # a rare class keeps its share in both parts (within a few points)
    assert abs(has[va, 1].mean() - has[tr, 1].mean()) < 0.03


def test_split_hash_ignores_order() -> None:
    assert run.id_hash(["b", "a"]) == run.id_hash(["a", "b"]) != run.id_hash(["a", "c"])


@pytest.mark.parametrize("seed", range(6))
def test_threshold_rule_equals_the_service_rule(seed: int) -> None:
    rng = np.random.default_rng(seed)
    p = np.clip(rng.normal(0.3, 0.3, (128, 800)), 0, 1).astype(np.float32)
    p[40:60, 100:300] = 0.9
    prm = dict(cls_thr=0.3, high_thr=0.6, min_area=50, low_thr=0.35, min_cc_area=25)
    for gate in (0.1, 0.6):
        mine = run.apply_rule(p, gate, prm)
        theirs = postprocess.hysteresis(p, gate, postprocess.Params(**prm))
        assert np.array_equal(mine, theirs)


def test_gate_score_equals_the_service_gate() -> None:
    rng = np.random.default_rng(1)
    prob = rng.random((3, 4, 128, 800)).astype(np.float32)
    cls = rng.random((3, 4)).astype(np.float32)
    assert np.allclose(run.gate_score(prob, cls), postprocess.gate_score(prob, cls), atol=1e-6)


def test_tables_reproduce_the_real_rule_dice() -> None:
    """The fast tuning tables must give the Dice that applying the rule to the masks gives."""
    imgs, masks, probs = [], [], []
    for s in range(12):
        img, m = make_sample(s, 0.6)
        masks.append(m)
        noise = np.random.default_rng(s).random(m.shape) * 0.4
        probs.append(np.clip(m * 0.6 + noise, 0, 1).astype(np.float32))
        imgs.append(img)
    P, G = np.stack(probs), np.stack(masks)
    gate = run.gate_score(P, G.reshape(12, 4, -1).max(2).astype(np.float32))
    tabs = run.build_tables(P, gate, G)
    params = {
        n: dict(cls_thr=0.3, high_thr=0.5, min_area=50, low_thr=0.35, min_cc_area=25)
        for n in run.CLASSES
    }
    got = run.score(tabs, np.arange(12), params)
    for c, name in enumerate(run.CLASSES):
        ds = []
        for i in range(12):
            if G[i, c].any():
                m = run.apply_rule(P[i, c], float(gate[i, c]), params[name])
                ds.append(2 * (m & G[i, c]).sum() / max(m.sum() + G[i, c].sum(), 1))
        if ds:
            assert got["dice"][c] == pytest.approx(float(np.mean(ds)), abs=1e-4)


def test_tuning_beats_a_bad_fixed_rule_and_honest_score_is_lower_or_equal() -> None:
    P, G = [], []
    for s in range(40):
        _, m = make_sample(100 + s, 0.5)
        G.append(m)
        P.append(
            np.clip(m * 0.7 + np.random.default_rng(s).random(m.shape) * 0.35, 0, 1).astype(
                np.float32
            )
        )
    P, G = np.stack(P), np.stack(G)
    gate = run.gate_score(P, G.reshape(40, 4, -1).max(2).astype(np.float32))
    tabs = run.build_tables(P, gate, G)
    rows = np.arange(40)
    bad = {
        n: dict(cls_thr=0.7, high_thr=0.7, min_area=300, low_thr=0.45, min_cc_area=80)
        for n in run.CLASSES
    }
    tuned = run.score(tabs, rows, run.tune(tabs, rows))
    assert tuned["micro_score"] >= run.score(tabs, rows, bad)["micro_score"]
    assert run.honest_score(tabs, 40)["micro_score"] <= tuned["micro_score"] + 1e-9


def test_shards_roundtrip_and_stay_under_the_collect_limit(tmp_path: Path) -> None:
    f = tmp_path / "m.onnx"
    f.write_bytes(os.urandom(6_100_000))
    parts = run.shards(f, tmp_path)
    assert len(parts) == 3 and all(p["bytes"] <= 2_500_000 for p in parts)
    joined = b"".join((tmp_path / p["file"]).read_bytes() for p in parts)
    assert joined == f.read_bytes()
    assert all(run.sha256_file(tmp_path / p["file"]) == p["sha256"] for p in parts)


def test_drift_features_and_profile_equal_the_service_ones() -> None:
    img = make_sample(5, 0.5)[0].astype(np.float32) / 255
    assert run.image_features(img) == pytest.approx(drift.image_features(img), rel=1e-5)
    rows = [
        drift.image_features(make_sample(s, 0.5)[0].astype(np.float32) / 255) for s in range(60)
    ]
    mine = run.drift_profile(rows)
    ref = drift.build_profile(rows)
    for k, v in ref.items():
        assert mine[k]["edges"] == pytest.approx(list(v.edges))
        assert mine[k]["expected"] == pytest.approx(list(v.expected))


@pytest.mark.skipif(
    os.environ.get("RUN_KAGGLE_SMOKE") != "1", reason="slow; needs torch, smp and onnx"
)
def test_smoke_run_produces_a_loadable_model(tmp_path: Path) -> None:
    pytest.importorskip("segmentation_models_pytorch")
    cfg = {
        "mode": "smoke",
        "out_dir": str(tmp_path),
        "teacher": {"arch": "Unet", "enc": "resnet18", "scale": 1, "members": []},
        "student": {
            "arch": "Unet",
            "enc": "resnet18",
            "pretrained": False,
            "lr": 0.003,
            "steps": 6,
            "batch": 4,
            "temperature": 2.0,
            "alpha": 1.0,
            "max_minutes": 5,
        },
        "calibration_images": 8,
        "latency_runs": 2,
    }
    env = {**os.environ, "DEFECT_KERNEL_CONFIG": json.dumps(cfg)}
    done = subprocess.run(
        [sys.executable, str(ROOT / "kaggle/distill/run.py")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    summary = json.loads((tmp_path / "summary.json").read_text())
    # the probability diagnostics tell a collapsed student from a threshold grid that is too high
    assert set(summary["students"]["student_gt_only"]["diagnostics"]) == {
        "max_prob",
        "mean_max_prob_per_image",
        "gate_mean",
        "pixels_over_0_5",
        "truth_pixels",
    }
    # 6 steps from random weights leave large, unsaturated activations (the loss uses logits now),
    # so this is looser than the 1e-4 asked of the real model (2.2e-5 measured)
    assert summary["onnx_parity"]["max_abs_diff_seg"] < 5e-2
    # the assembled directory loads in the real engine: parts joined, checksum verified
    from defectsvc import manifest

    m = json.loads((tmp_path / "manifest.json").read_text())
    (tmp_path / m["onnx_file"]).write_bytes(
        b"".join((tmp_path / p["file"]).read_bytes() for p in m["parts"])
    )
    assert manifest.load(tmp_path).onnx_sha256 == m["onnx_sha256"]
