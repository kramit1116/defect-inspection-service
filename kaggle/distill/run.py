"""Kaggle kernel: probe the teacher, distil it into one small student, export ONNX and INT8.

Everything is in one file because a Kaggle script kernel uploads nothing else (the configuration is the CONFIG dict). The pure helpers
(RLE, split, threshold rule, tuning, sharding) are imported and tested on CPU by tests/test_kaggle_run.py.

mode "probe": locate the teacher weights, rebuild the split, score the teacher on validation, stop.
mode "full":  probe, then teacher probabilities, two students (ground truth only, distilled), ONNX, INT8, report.
mode "smoke": the same as "full" on synthetic images with a tiny random teacher (CPU, a few minutes). Used by the tests.

No competition image, label or teacher weight is ever copied to the output: only metrics, thresholds, the student
model and aggregate drift statistics are written to /kaggle/working (or `out_dir`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
SEED = 42
VAL_FRAC = 0.15
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
HERE = Path(__file__).resolve().parent
T0 = time.time()


def log(*a: object) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


# --------------------------------------------------------------------------------------- data helpers


def rle_decode(rle: str) -> np.ndarray:
    flat = np.zeros(H * W, dtype=np.uint8)
    nums = [int(x) for x in str(rle).split()]
    for s, n in zip(nums[0::2], nums[1::2], strict=True):
        flat[s - 1 : s - 1 + n] = 1
    return flat.reshape((H, W), order="F")


def rle_encode(mask: np.ndarray) -> str:
    pixels = np.concatenate([[0], (mask.T != 0).reshape(-1).astype(np.int8), [0]])
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(r)) for r in runs)


def stratified_split(has: np.ndarray, seed: int = SEED, frac: float = VAL_FRAC) -> tuple[np.ndarray, np.ndarray]:
    """Same rule as the source notebook: bucket by the combination of defects present, hold out `frac` of each."""
    buckets: dict[tuple[int, ...], list[int]] = {}
    for k in range(len(has)):
        buckets.setdefault(tuple(has[k].astype(int)), []).append(k)
    rng = random.Random(seed)
    val, train = [], []
    for _, ids in sorted(buckets.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * frac))) if len(ids) >= 4 else 0
        val += ids[:n_val]
        train += ids[n_val:]
    return np.array(train, dtype=np.int64), np.array(sorted(val), dtype=np.int64)


def id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------ post-processing and tuning
# `apply_rule` must equal defectsvc.postprocess.hysteresis (a test checks it): the thresholds tuned here are
# the ones the service applies.


def gate_score(prob: np.ndarray, cls_prob: np.ndarray, top_k: int = 100) -> np.ndarray:
    flat = prob.reshape(prob.shape[0], prob.shape[1], -1).astype(np.float32)
    top = np.partition(flat, -top_k, axis=-1)[:, :, -top_k:].mean(axis=-1)
    return np.asarray(0.45 * cls_prob + 0.35 * top + 0.20 * flat.max(axis=-1), dtype=np.float32)


def _small_blobs_removed(mask: np.ndarray, min_area: int) -> np.ndarray:
    import cv2

    if min_area <= 0 or not mask.any():
        return mask
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def apply_rule(p: np.ndarray, gate: float, prm: dict) -> np.ndarray:
    empty = np.zeros(p.shape, dtype=np.uint8)
    if gate < prm["cls_thr"] or int((p > prm["high_thr"]).sum()) < prm["min_area"]:
        return empty
    mask = _small_blobs_removed((p > prm["low_thr"]).astype(np.uint8), prm["min_cc_area"])
    return mask if int(mask.sum()) >= max(15, prm["min_area"] // 2) else empty


GATE_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
HIGH_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]  # 0.2 and 0.3 were added after a student scored 0 on the old grid (see summary diagnostics)
LOW_GRID = [0.1, 0.2, 0.25, 0.35, 0.45]
MCC_GRID = [0, 25, 80]
MINA_GRID = {0: [0, 25, 50, 100], 1: [0, 25, 50, 100], 2: [0, 50, 150, 300], 3: [0, 50, 150, 300]}


def build_tables(P: np.ndarray, gate: np.ndarray, gt: np.ndarray) -> list[dict]:
    """Per class and image: pixels above each high threshold, and area/intersection after each (low, min blob)
    choice. Tuning then only combines numbers, it never touches a mask again."""
    import cv2

    n = len(P)
    tabs = []
    for c in range(4):
        g = gt[:, c].astype(bool)
        garea = g.reshape(n, -1).sum(1).astype(np.int64)
        nhi = {ht: np.zeros(n, dtype=np.int64) for ht in HIGH_GRID}
        area = np.zeros((len(LOW_GRID), len(MCC_GRID), n), dtype=np.int64)
        inter = np.zeros_like(area)
        for i in range(n):
            p = P[i, c].astype(np.float32)
            for ht in HIGH_GRID:
                nhi[ht][i] = int((p > ht).sum())
            pmax = float(p.max())
            for li, lt in enumerate(LOW_GRID):
                if pmax <= lt:
                    continue
                k, lab, stats, _ = cv2.connectedComponentsWithStats((p > lt).astype(np.uint8), connectivity=8)
                ca = stats[:, cv2.CC_STAT_AREA]
                ci = np.bincount(lab[g[i]], minlength=k) if garea[i] > 0 else np.zeros(k, dtype=np.int64)
                for mi, mcc in enumerate(MCC_GRID):
                    keep = ca >= mcc
                    keep[0] = False
                    area[li, mi, i] = ca[keep].sum()
                    inter[li, mi, i] = ci[keep].sum()
        tabs.append(dict(gate=gate[:, c], nhi=nhi, area=area, inter=inter, garea=garea))
    return tabs


def eval_config(t: dict, rows: np.ndarray, prm: dict) -> tuple[float, float, float, int, int]:
    """(sum of per-image Dice over defective images, sum of FP score, count of correct empties, n_fg, n_em)."""
    ga = t["garea"][rows]
    li, mi = LOW_GRID.index(prm["low_thr"]), MCC_GRID.index(prm["min_cc_area"])
    ar = t["area"][li, mi][rows]
    it = t["inter"][li, mi][rows]
    acc = (t["gate"][rows] >= prm["cls_thr"]) & (t["nhi"][prm["high_thr"]][rows] >= prm["min_area"])
    acc &= ar >= max(15, prm["min_area"] // 2)  # the service's last rule
    fg, em = ga > 0, ga == 0
    dice = np.where(acc & fg, 2.0 * it / np.maximum(ar + ga, 1), 0.0)
    fp = np.where(em, np.where(acc, np.maximum(0.0, 1.0 - ar / (H * W)), 1.0), 0.0)
    return float(dice[fg].sum()), float(fp[em].sum()), float((~acc[em]).sum()), int(fg.sum()), int(em.sum())


def tune(tabs: list[dict], rows: np.ndarray) -> dict:
    """Per class, maximise the class's share of the micro score 0.7 Dice + 0.2 FP + 0.1 empty accuracy."""
    n_fg = sum(int((t["garea"][rows] > 0).sum()) for t in tabs)
    n_em = sum(int((t["garea"][rows] == 0).sum()) for t in tabs)
    best: dict = {}
    for c, t in enumerate(tabs):
        top, cfg = -1.0, None
        for ct in GATE_GRID:
            for ht in HIGH_GRID:
                for ma in MINA_GRID[c]:
                    for lt in LOW_GRID:
                        if lt > ht:
                            continue
                        for mcc in MCC_GRID:
                            prm = dict(cls_thr=ct, high_thr=ht, min_area=ma, low_thr=lt, min_cc_area=mcc)
                            d, fp, e, _, _ = eval_config(t, rows, prm)
                            obj = 0.7 * d / max(n_fg, 1) + (0.2 * fp + 0.1 * e) / max(n_em, 1)
                            if obj > top:
                                top, cfg = obj, prm
        assert cfg is not None
        best[CLASSES[c]] = cfg
    return best


def score(tabs: list[dict], rows: np.ndarray, params: dict) -> dict:
    """Per-class foreground Dice, empty accuracy, and the micro competition-style score."""
    dice, empty, d_sum, fp_sum, e_sum, nf, ne = [], [], 0.0, 0.0, 0.0, 0, 0
    for c, t in enumerate(tabs):
        d, fp, e, f, m = eval_config(t, rows, params[CLASSES[c]])
        dice.append(d / f if f else float("nan"))
        empty.append(e / m if m else float("nan"))
        d_sum, fp_sum, e_sum, nf, ne = d_sum + d, fp_sum + fp, e_sum + e, nf + f, ne + m
    micro = 0.7 * d_sum / max(nf, 1) + 0.2 * fp_sum / max(ne, 1) + 0.1 * e_sum / max(ne, 1)
    return dict(dice=[round(x, 4) for x in dice], empty_acc=[round(x, 4) for x in empty], micro_score=round(micro, 4))


def honest_score(tabs: list[dict], n: int, seed: int = 0) -> dict:
    """2-fold: tune on one half, score on the other, so the thresholds never see the images they are scored on."""
    idx = np.random.default_rng(seed).permutation(n)
    halves = [np.sort(idx[: n // 2]), np.sort(idx[n // 2 :])]
    parts = []
    for a, b in ((0, 1), (1, 0)):
        parts.append(score(tabs, halves[b], tune(tabs, halves[a])))
    return dict(
        dice=[round(float(np.nanmean([p["dice"][c] for p in parts])), 4) for c in range(4)],
        empty_acc=[round(float(np.nanmean([p["empty_acc"][c] for p in parts])), 4) for c in range(4)],
        micro_score=round(float(np.mean([p["micro_score"] for p in parts])), 4),
    )


def shards(path: Path, out_dir: Path, size: int = 2_500_000) -> list[dict]:
    """Split a file into parts under the 3 MB collect limit; the manifest lists their checksums."""
    data = path.read_bytes()
    parts = []
    for k in range(max(1, math.ceil(len(data) / size))):
        p = out_dir / f"{path.name}.part{k:02d}"
        p.write_bytes(data[k * size : (k + 1) * size])
        parts.append(dict(file=p.name, sha256=sha256_file(p), bytes=p.stat().st_size))
    return parts


def image_features(img: np.ndarray) -> dict[str, float]:
    """Same five features as defectsvc.drift.image_features (a test compares them). img: (H, W) in [0, 1]."""
    from scipy import ndimage

    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    lap = ndimage.convolve(img.astype(np.float32), k, mode="nearest")
    return {
        "brightness": float(img.mean()),
        "contrast": float(img.std()),
        "sharpness": float(lap.var()),
        "dark_share": float((img < 0.25).mean()),
        "bright_share": float((img > 0.75).mean()),
    }


def drift_profile(rows: list[dict[str, float]]) -> dict:
    prof = {}
    for name in rows[0]:
        v = np.array([r[name] for r in rows], dtype=np.float64)
        edges = sorted({float(q) for q in np.quantile(v, np.linspace(0, 1, 11)[1:-1])})
        idx = np.searchsorted(np.asarray(edges), v, side="right")
        counts = np.bincount(idx, minlength=len(edges) + 1)
        prof[name] = {"edges": edges, "expected": [float(c) / counts.sum() for c in counts]}
    return prof


# ----------------------------------------------------------------------------------- models (need torch)


def ensure_smp():
    """The Kaggle image has no segmentation_models_pytorch; install it once (internet is on for this kernel)."""
    try:
        import segmentation_models_pytorch  # noqa: F401
    except ModuleNotFoundError:
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)


def ensure_onnx():
    """The Kaggle image has no onnxruntime (the first full run lost its export stage to that); install it with onnx."""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ModuleNotFoundError:
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)


def build_net(arch: str, enc: str, weights: str | None):
    ensure_smp()
    import segmentation_models_pytorch as smp

    cls = getattr(smp, arch)
    kw: dict = dict(encoder_name=enc, encoder_weights=weights, in_channels=3, classes=4,
                    aux_params=dict(classes=4, dropout=0.2))
    if arch in ("Unet", "UnetPlusPlus"):
        kw["decoder_attention_type"] = "scse"
    return cls(**kw)


def try_build_student(spec: dict) -> tuple[object, str]:
    """Pretrained encoder if it can be downloaded, else random weights (recorded, never silent)."""
    if not spec.get("pretrained", True):
        return build_net(spec["arch"], spec["enc"], None), "none"
    try:
        return build_net(spec["arch"], spec["enc"], "imagenet"), "imagenet"
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: no pretrained weights for {spec['enc']} ({repr(e)[:120]}); training from scratch")
        return build_net(spec["arch"], spec["enc"], None), "none"


def student_wrapper(net):
    """The served graph: image (B,1,H,W) in [0,1] -> probabilities seg (B,4,H,W) and cls (B,4)."""
    import torch
    from torch import nn

    class Wrap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

        def logits(self, x):
            """Raw outputs, for training: the loss is computed on logits so that a pixel that is
            confidently wrong still gets a gradient (a sigmoid in fp16 gives exactly 0 below -17)."""
            x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
            return self.inner(x)

        def forward(self, x):
            seg, cls = self.logits(x)
            return torch.sigmoid(seg), torch.sigmoid(cls)

    return Wrap(net)


# ------------------------------------------------------------------------------------------------ main


# A Kaggle script kernel uploads only this file, so the configuration lives here. "mode" is the one value
# changed between submissions: "probe" first, then "full".
CONFIG = {
    "mode": "full",
    "version": "1",
    "teacher": {
        "arch": "Segformer",
        "enc": "mit_b5",
        "scale": 2,
        "members": [
            "b5_plain_a.pt",
            "b5_iw_a.pt"
        ]
    },
    "views": [
        [
            False,
            False
        ],
        [
            True,
            False
        ]
    ],
    "teacher_batch": 8,
    "teacher_max_train": None,
    "use_test_images": True,
    "max_images": None,
    "max_test": None,
    "student": {
        "arch": "Unet",
        "enc": "tu-mobilenetv3_large_100",
        "lr": 0.002,
        "steps": 6000,
        "batch": 16,
        "temperature": 2.0,
        "alpha": 1.0,
        "max_minutes": 75
    },
    "opset": 17,
    "calibration_images": 256,
    "latency_runs": 30,
    "smoke_images": 60,
    "smoke_test": 12
}


def load_config() -> dict:
    cfg = json.loads(json.dumps(CONFIG))
    if os.environ.get("DEFECT_KERNEL_CONFIG"):
        cfg.update(json.loads(os.environ["DEFECT_KERNEL_CONFIG"]))
    return cfg


def find_data() -> Path:
    cands = [Path("/kaggle/input/competitions/industrial-surface-defect-detection/public"),
             Path("/kaggle/input/industrial-surface-defect-detection/public"),
             Path("/kaggle/input/industrial-surface-defect-detection")]
    for p in cands:
        if (p / "train.csv").exists():
            return p
    hits = list(Path("/kaggle/input").rglob("train.csv"))
    if not hits:
        raise SystemExit("train.csv not found: the competition is not attached to this kernel")
    return hits[0].parent


def find_teacher_files() -> dict[str, Path]:
    found = {}
    for p in sorted(Path("/kaggle/input").rglob("*")):
        if p.is_file() and p.suffix in (".pt", ".onnx", ".pth"):
            found[str(p.relative_to("/kaggle/input"))] = p
    return found


def load_real_data(cfg: dict) -> dict:
    import cv2
    import pandas as pd

    base = find_data()
    df = pd.read_csv(base / "train.csv", keep_default_na=False)
    ids = sorted(df["image_id"].unique())
    rle = {(r.image_id, r.defect_type): r.mask_rle for r in df.itertuples()}
    cap = cfg.get("max_images")
    if cap:
        ids = ids[: int(cap)]
    imgs = np.empty((len(ids), H, W), dtype=np.uint8)
    masks = np.zeros((len(ids), 4, H, W), dtype=np.uint8)
    for k, i in enumerate(ids):
        im = cv2.imread(str(base / "train" / f"{i}.jpg"))
        assert im is not None and im.shape[:2] == (H, W), i
        imgs[k] = im[..., 0]  # gray stored as RGB
        for c, name in enumerate(CLASSES):
            s = rle.get((i, name), "")
            if str(s).strip():
                masks[k, c] = rle_decode(s)
    test_ids = sorted(f.stem for f in (base / "test").glob("*.jpg"))
    if cfg.get("max_test") is not None:
        test_ids = test_ids[: int(cfg["max_test"])]
    timgs = np.empty((len(test_ids), H, W), dtype=np.uint8)
    for k, i in enumerate(test_ids):
        timgs[k] = cv2.imread(str(base / "test" / f"{i}.jpg"))[..., 0]
    return dict(ids=ids, imgs=imgs, masks=masks, test_imgs=timgs)


def load_smoke_data(cfg: dict) -> dict:
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from defectsvc.synth import make_sample

    n, nt = int(cfg["smoke_images"]), int(cfg["smoke_test"])
    imgs = np.empty((n, H, W), dtype=np.uint8)
    masks = np.empty((n, 4, H, W), dtype=np.uint8)
    for k in range(n):
        imgs[k], masks[k] = make_sample(1000 + k, 0.6)
    timgs = np.stack([make_sample(900000 + k, 0.6)[0] for k in range(nt)])
    return dict(ids=[f"s{k:05d}" for k in range(n)], imgs=imgs, masks=masks, test_imgs=timgs)


def teacher_predict(nets: list, imgs: np.ndarray, scale: int, views: list[tuple[bool, bool]], bs: int, device: str):
    """Average over members and flip views. Returns probs uint8 (N,4,H,W) (x255) and class probs (N,4)."""
    import torch
    import torch.nn.functional as F

    n = len(imgs)
    probs = np.zeros((n, 4, H, W), dtype=np.uint8)
    cls = np.zeros((n, 4), dtype=np.float32)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    amp = device == "cuda"
    with torch.no_grad():
        for s in range(0, n, bs):
            x = torch.from_numpy(imgs[s : s + bs]).to(device).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
            x = (x - mean) / std
            if scale != 1:
                x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
            acc, cacc, cnt = 0.0, 0.0, 0
            for net in nets:
                for fh, fv in views:
                    xv = x.flip(3) if fh else x
                    xv = xv.flip(2) if fv else xv
                    with torch.autocast("cuda", enabled=amp):
                        seg, c = net(xv)
                    p = torch.sigmoid(seg.float())
                    p = p.flip(3) if fh else p
                    p = p.flip(2) if fv else p
                    acc = acc + p
                    cacc = cacc + torch.sigmoid(c.float())
                    cnt += 1
            acc = acc / cnt
            if scale != 1:
                acc = F.avg_pool2d(acc, scale)
            probs[s : s + bs] = (acc.clamp(0, 1) * 255).round().byte().cpu().numpy()
            cls[s : s + bs] = (cacc / cnt).cpu().numpy()
    return probs, cls


def load_teacher(cfg: dict, files: dict[str, Path], device: str):
    import torch

    members, used = [], []
    spec = cfg["teacher"]
    for want in spec["members"]:
        hit = [p for k, p in files.items() if Path(k).name == want and p.suffix in (".pt", ".pth")]
        if not hit:
            log(f"teacher member {want} not found among {sorted(files)[:12]}")
            continue
        net = build_net(spec["arch"], spec["enc"], None)
        state = torch.load(hit[0], map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        net.load_state_dict(state)
        members.append(net.to(device).eval())
        used.append(dict(file=want, sha256=sha256_file(hit[0]), bytes=hit[0].stat().st_size))
    return members, used


def main() -> int:
    cfg = load_config()
    mode = cfg["mode"]
    out = Path(cfg.get("out_dir") or ("/kaggle/working" if Path("/kaggle/working").exists() else "out"))
    out.mkdir(parents=True, exist_ok=True)
    report: dict = dict(mode=mode, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), stages={})

    def save() -> None:
        (out / "summary.json").write_text(json.dumps(report, indent=1, default=str))

    def stage(name: str, fn):
        try:
            t = time.time()
            r = fn()
            report["stages"][name] = dict(ok=True, seconds=round(time.time() - t, 1))
            return r
        except Exception as e:  # noqa: BLE001  the report must survive a failing stage
            report["stages"][name] = dict(ok=False, error=repr(e)[:500], trace=traceback.format_exc()[-1500:])
            log(f"STAGE {name} FAILED: {e!r}")
            save()
            raise
        finally:
            save()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    report["environment"] = dict(device=device, torch=torch.__version__,
                                 gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)
    log("device", device)

    # ---- data and split
    data = stage("data", lambda: load_smoke_data(cfg) if mode == "smoke" else load_real_data(cfg))
    imgs, masks, ids = data["imgs"], data["masks"], data["ids"]
    has = masks.reshape(len(ids), 4, -1).any(axis=2)
    tr, va = stratified_split(has)
    report["split"] = dict(n_images=len(ids), n_train=len(tr), n_val=len(va), val_id_sha256=id_hash([ids[i] for i in va]),
                           train_id_sha256=id_hash([ids[i] for i in tr]),
                           val_positives=has[va].sum(0).tolist(), seed=SEED, val_fraction=VAL_FRAC,
                           n_test_images=len(data["test_imgs"]))
    log("split", report["split"])
    save()

    # ---- teacher
    tcfg = cfg["teacher"]
    files = find_teacher_files() if mode != "smoke" else {}
    report["teacher_files_visible"] = sorted(files)[:60]
    if mode == "smoke":
        tnet = build_net(tcfg["arch"], tcfg["enc"], None).to(device).eval()
        members, used = [tnet], [dict(file="random-smoke-teacher")]
    else:
        members, used = stage("teacher_load", lambda: load_teacher(cfg, files, device))
    report["teacher_members_used"] = used
    if not members:
        report["verdict"] = "no teacher weights found: see teacher_files_visible"
        save()
        return 2
    views = [tuple(v) for v in cfg["views"]]
    scale = int(tcfg["scale"])
    bs = int(cfg["teacher_batch"])

    def run_teacher(rows_imgs):
        return teacher_predict(members, rows_imgs, scale, views, bs, device)

    def tabs_for(P: np.ndarray, C: np.ndarray, rows: np.ndarray) -> list[dict]:
        Pf = P.astype(np.float32) / 255.0 if P.dtype == np.uint8 else P
        return build_tables(Pf, gate_score(Pf, C), masks[rows])

    def teacher_val():
        P, C = run_teacher(imgs[va])
        tabs = tabs_for(P, C, va)
        allrows = np.arange(len(va))
        return P, C, dict(tuned_on_val=score(tabs, allrows, tune(tabs, allrows)), honest_2fold=honest_score(tabs, len(va)))

    Pv_t, Cv_t, teacher_res = stage("teacher_val", teacher_val)
    report["teacher"] = dict(members=len(members), views=len(views), scale=scale, **teacher_res,
                             note="honest_2fold tunes thresholds on half of validation and scores the other half; tuned_on_val is optimistic")
    log("teacher", report["teacher"])
    save()
    if mode == "probe":
        report["verdict"] = "probe finished"
        save()
        return 0

    # ---- teacher probabilities for the distillation set
    cap_tr = cfg.get("teacher_max_train")
    tr_used = tr if not cap_tr else tr[: int(cap_tr)]
    use_test = bool(cfg.get("use_test_images", True))
    Pt_tr, Ct_tr = stage("teacher_train", lambda: run_teacher(imgs[tr_used]))
    if use_test:
        Pt_te, Ct_te = stage("teacher_test", lambda: run_teacher(data["test_imgs"]))
    del members
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---- students
    import torch.nn.functional as F

    scfg = cfg["student"]
    n_lab = len(tr_used)
    all_imgs = np.concatenate([imgs[tr_used], data["test_imgs"]]) if use_test else imgs[tr_used]
    all_P = np.concatenate([Pt_tr, Pt_te]) if use_test else Pt_tr
    all_C = np.concatenate([Ct_tr, Ct_te]) if use_test else Ct_tr
    all_masks = masks[tr_used]
    pos_w = torch.tensor([2.0, 3.2, 1.0, 1.4], device=device).view(1, 4, 1, 1)
    sample_w = np.ones(len(all_imgs))
    sample_w[:n_lab] += 2.0 * has[tr_used][:, 1] + 1.0 * has[tr_used][:, 0]  # rare classes seen more often
    sample_w /= sample_w.sum()

    def train_student(name: str, alpha: float):
        net, init = try_build_student(scfg)
        model = student_wrapper(net).to(device)
        opt = torch.optim.AdamW(model.inner.parameters(), lr=float(scfg["lr"]), weight_decay=1e-4)
        steps = int(scfg["steps"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(scfg["lr"]), total_steps=steps, pct_start=0.1)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        rng = np.random.default_rng(SEED)
        T = float(scfg["temperature"])
        t_start, bsz = time.time(), int(scfg["batch"])
        budget = float(scfg["max_minutes"]) * 60
        hist = []
        model.train()
        for step in range(steps):
            idx = rng.choice(len(all_imgs), size=bsz, p=sample_w)
            x = torch.from_numpy(all_imgs[idx]).to(device).float().div(255).unsqueeze(1)
            lab = torch.from_numpy((idx < n_lab).astype(np.float32)).to(device)
            y = torch.zeros(bsz, 4, H, W, device=device)
            li = idx[idx < n_lab]
            if len(li):
                y[torch.from_numpy(np.flatnonzero(idx < n_lab)).to(device)] = torch.from_numpy(all_masks[li]).to(device).float()
            pt = torch.from_numpy(all_P[idx]).to(device).float().div(255)
            ct = torch.from_numpy(all_C[idx]).to(device)
            if rng.random() < 0.5:
                x, y, pt = x.flip(3), y.flip(3), pt.flip(3)
            if rng.random() < 0.5:
                x, y, pt = x.flip(2), y.flip(2), pt.flip(2)
            x = (x * (1 + 0.15 * (torch.rand(bsz, 1, 1, 1, device=device) - 0.5)) + 0.08 * (torch.rand(bsz, 1, 1, 1, device=device) - 0.5)).clamp(0, 1)
            with torch.autocast("cuda", enabled=device == "cuda"):
                logit, clogit = model.logits(x)
            logit, clogit = logit.float(), clogit.float()
            prob, cprob = torch.sigmoid(logit), torch.sigmoid(clogit)  # fp32, outside autocast
            # ground truth part, only on labelled images
            bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w, reduction="none").mean((1, 2, 3))
            inter = (prob * y).sum((2, 3))
            dice = 1 - (2 * inter + 1) / (prob.sum((2, 3)) + y.sum((2, 3)) + 1)
            has_y = (y.sum((2, 3)) > 0).float()
            pres = F.binary_cross_entropy_with_logits(clogit, has_y, reduction="none").mean(1)
            gt_loss = ((bce + dice.mean(1) + 0.3 * pres) * lab).sum() / lab.sum().clamp(min=1)
            loss = gt_loss
            if alpha > 0:
                tl = torch.log(pt.clamp(1 / 255, 1 - 1 / 255) / (1 - pt.clamp(1 / 255, 1 - 1 / 255)))
                soft = torch.sigmoid(tl / T)
                kd = F.binary_cross_entropy_with_logits(logit / T, soft).mean() * T * T
                kd_c = F.binary_cross_entropy_with_logits(clogit, ct.clamp(0, 1))
                loss = gt_loss + alpha * (kd + 0.3 * kd_c)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 50 == 0:
                hist.append((step, round(float(loss.detach()), 4)))
                log(f"[{name}] step {step}/{steps} loss {float(loss):.4f}")
            if time.time() - t_start > budget:
                log(f"[{name}] time budget hit at step {step}")
                break
        model.eval()
        return model, dict(init=init, steps_done=step + 1, steps_planned=steps, alpha=alpha, loss_trace=hist[-10:],
                           seconds=round(time.time() - t_start))

    @torch.no_grad()
    def student_val(model):
        P = np.zeros((len(va), 4, H, W), dtype=np.float32)
        C = np.zeros((len(va), 4), dtype=np.float32)
        for s in range(0, len(va), 16):
            x = torch.from_numpy(imgs[va[s : s + 16]]).to(device).float().div(255).unsqueeze(1)
            p, c = model(x)
            P[s : s + 16], C[s : s + 16] = p.float().cpu().numpy(), c.float().cpu().numpy()
        return P, C

    results: dict = {}
    models: dict = {}
    for name, alpha in (("student_gt_only", 0.0), ("student_distilled", float(scfg["alpha"]))):
        model, info = stage(f"train_{name}", lambda name=name, alpha=alpha: train_student(name, alpha))
        P, C = student_val(model)
        tabs = tabs_for(P, C, va)
        allrows = np.arange(len(va))
        params = tune(tabs, allrows)
        diag = dict(max_prob=[round(float(P[:, k].max()), 4) for k in range(4)],
                    mean_max_prob_per_image=[round(float(P[:, k].reshape(len(va), -1).max(1).mean()), 4) for k in range(4)],
                    gate_mean=[round(float(C[:, k].mean()), 4) for k in range(4)],
                    pixels_over_0_5=[int((P[:, k] > 0.5).sum()) for k in range(4)],
                    truth_pixels=[int(masks[va][:, k].sum()) for k in range(4)])  # tells a collapsed model from a bad threshold grid
        results[name] = dict(train=info, tuned_on_val=score(tabs, allrows, params), honest_2fold=honest_score(tabs, len(va)),
                             params=params, diagnostics=diag)
        models[name] = (model, params, tabs)
        report["students"] = results
        save()
        log(name, results[name]["honest_2fold"])

    # ---- choose, export, quantise
    pick = max(results, key=lambda k: results[k]["honest_2fold"]["micro_score"])
    report["chosen_student"] = pick
    model, params, fp32_tabs = models[pick]
    model.cpu().eval()
    onnx_path = out / "student_fp32.onnx"
    ensure_onnx()
    # The second full run was killed (out of memory) in int8_eval: the teacher's probabilities for every training and test
    # image (several GB) were still alive next to two full float32 validation arrays. Only the validation images, masks and
    # the fp32 tables are needed from here on.
    Pt_tr = Ct_tr = Pt_te = Ct_te = Pv_t = Cv_t = None
    all_P = all_C = None
    import gc

    gc.collect()

    def export():
        x = torch.zeros(1, 1, H, W)
        torch.onnx.export(model, x, str(onnx_path), input_names=["image"], output_names=["seg", "cls"],
                          dynamic_axes={"image": {0: "b"}, "seg": {0: "b"}, "cls": {0: "b"}}, opset_version=int(cfg["opset"]),
                          dynamo=False)
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        xs = torch.from_numpy(imgs[va[:16]]).float().div(255).unsqueeze(1)
        with torch.no_grad():
            ps, pc = model(xs)
        os_, oc = sess.run(["seg", "cls"], {"image": xs.numpy()})
        return dict(max_abs_diff_seg=float(np.abs(os_ - ps.numpy()).max()), max_abs_diff_cls=float(np.abs(oc - pc.numpy()).max()))

    report["onnx_parity"] = stage("export", export)

    def quantise():
        import onnxruntime as ort
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = out / "student_fp32_pre.onnx"
        try:
            quant_pre_process(str(onnx_path), str(pre))
            src = pre
        except Exception as e:  # noqa: BLE001
            log("pre-process skipped", repr(e)[:100])
            src = onnx_path
        calib = imgs[tr_used[: int(cfg["calibration_images"])]]

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter(range(len(calib)))

            def get_next(self):
                k = next(self.it, None)
                return None if k is None else {"image": (calib[k].astype(np.float32) / 255.0)[None, None]}

        q = out / "student_int8.onnx"
        quantize_static(str(src), str(q), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
        if pre.exists():
            pre.unlink()
        return q

    q_path = stage("quantise", quantise)

    def onnx_probs(path: Path):
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        P = np.zeros((len(va), 4, H, W), dtype=np.float32)
        C = np.zeros((len(va), 4), dtype=np.float32)
        for s in range(0, len(va), 8):
            x = (imgs[va[s : s + 8]].astype(np.float32) / 255.0)[:, None]
            a, b = sess.run(["seg", "cls"], {"image": x})
            P[s : s + 8], C[s : s + 8] = a, b
        return P, C

    def latency(path: Path) -> dict:
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        out_ = {}
        for b in (1, 8):
            x = (imgs[va[:b]].astype(np.float32) / 255.0)[:, None]
            for _ in range(3):
                sess.run(None, {"image": x})
            ts = []
            for _ in range(int(cfg["latency_runs"])):
                t = time.perf_counter()
                sess.run(None, {"image": x})
                ts.append((time.perf_counter() - t) * 1000)
            out_[f"batch{b}"] = dict(p50_ms=round(float(np.percentile(ts, 50)), 1), p95_ms=round(float(np.percentile(ts, 95)), 1))
        return out_

    def int8_eval():
        allrows = np.arange(len(va))
        P8, C8 = onnx_probs(q_path)
        tabs8 = tabs_for(P8, C8, va)
        same_params = score(tabs8, allrows, params)  # thresholds tuned for fp32, applied to int8
        retuned = score(tabs8, allrows, tune(tabs8, allrows))
        fp32 = score(fp32_tabs, allrows, params)
        drop = [round(a - b, 4) for a, b in zip(fp32["dice"], same_params["dice"], strict=True)]
        agree = []
        for c in range(4):
            pa, pb = models_P32[:, c], (P8[:, c] > 0.5)
            u = (pa | pb).sum()
            agree.append(round(float((pa & pb).sum() / u) if u else 1.0, 4))
        return dict(fp32=fp32, int8_same_thresholds=same_params, int8_retuned=retuned, dice_drop_per_class=drop,
                    mask_iou_fp32_vs_int8=agree, int8_is_default=bool(max(drop) <= 0.02),
                    size_bytes=dict(fp32=onnx_path.stat().st_size, int8=q_path.stat().st_size),
                    latency_this_machine=dict(fp32=latency(onnx_path), int8=latency(q_path)))

    models_P32 = onnx_probs(onnx_path)[0] > 0.5  # fp32 ONNX masks (bool, a quarter of the memory), the reference for the INT8 agreement
    report["int8"] = stage("int8_eval", int8_eval)
    save()

    # ---- package: manifest, parts, drift profile (aggregate statistics only)
    default_int8 = report["int8"]["int8_is_default"]
    final = q_path if default_int8 else onnx_path
    report["served_file"] = final.name
    parts = shards(final, out)
    manifest = dict(name="defect-student", version=cfg.get("version", "1"), onnx_file=final.name,
                    onnx_sha256=sha256_file(final), params=params, kind="real",
                    notes=f"student {scfg['arch']}/{scfg['enc']} ({pick}); teacher members used: {len(used)}; "
                          f"{'INT8' if default_int8 else 'FP32'} served",
                    parts=parts)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    rows = [image_features(imgs[i].astype(np.float32) / 255.0) for i in tr[: min(len(tr), 2000)]]
    (out / "drift_profile.json").write_text(json.dumps(drift_profile(rows), indent=1))
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    report["verdict"] = "full run finished"
    save()
    for big in (onnx_path, q_path):  # whole files are over the collect limit; the parts carry them
        if big.stat().st_size > 2_900_000:
            big.unlink()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:  # noqa: BLE001  the failing stage is already in summary.json
        traceback.print_exc()
        code = 1
    sys.exit(code)
