# defect-inspection-service

A CPU inference service for surface-defect segmentation on 800x128 images (four defect types), with versioned
models, shadow and canary releases, rollback, drift monitoring, a labelling screen for uncertain images, and
Kubernetes manifests with autoscaling on queue depth.

Status: built and tested. The real model is a MobileNetV3-large U-Net distilled from the owner's SegFormer-B5
ensemble on Kaggle (private data, never in this repo). It is clearly weaker than its teacher (see Results), and
the INT8 version lost too much accuracy to be used. Autoscaling on queue depth passed on kind in CI (below), with the demo model only.

## What it does

```
 client --POST /v1/inspect--> input checks --> router --> primary  (answer returned)
                                                  |  --> canary   (answer returned for a share of ids)
                                                  |  --> shadow   (compared, never returned)
                                                  v
                                  batcher --> ONNX Runtime (CPU) --> masks as RLE + per-class score
                                    |
                                    +--> drift monitor (PSI on input and output statistics) --> /metrics
                                    +--> uncertain images --> review queue --> labelling UI --> dataset snapshot
 Prometheus --> Grafana, alerts;  KEDA scales the api on queue depth
```

- Input checks: type from magic bytes, size limit, pixel limit read from the header before decoding, 4xx for bad input.
- Dynamic batching: a bounded queue, per-caller results, one bad image does not fail the others.
- Model versions are immutable directories with a manifest; the service refuses a file whose SHA-256 differs.
- Release: shadow, canary by hash of the request id, automatic rollback rule, audit log (memory or Postgres).
- Drift: population stability index on brightness, contrast, sharpness and output statistics; alert rules in
  `deploy/prometheus/alerts.yml`.
- Review loop: uncertain images go to a labelling page (mask painting, undo, keyboard use); corrections are
  saved as content-hashed dataset snapshots.

Screenshot of the labelling page (synthetic images): `docs/img/review-1440.png`; 390 px and 820 px versions and an
empty state are in the same folder.

## Quickstart

```
pip install -e ".[train,dev]"     # torch only for the demo model; serving needs none
make demo-model                   # about 4 minutes on 4 CPUs; writes models/demo/1
docker compose up --build         # api :8000, postgres, prometheus :9090, grafana :3000
python scripts/smoke.py http://localhost:8000
```

Without Docker: `ADMIN_TOKEN=x REVIEW_DIR=/tmp/review DEFAULT_MODEL=demo/1 MODELS_ROOT=models python -m defectsvc.main`.
With `REVIEW_DIR` and `ADMIN_TOKEN` set (compose and the Kubernetes base do), uncertain answers are queued and the labelling
screen is at `/review`; thresholds are `REVIEW_THRESHOLD`, `REVIEW_RATE`, `REVIEW_WINDOW` (see `src/defectsvc/main.py`).
With several replicas the image directory must be shared (ReadWriteMany); the base manifest uses a per-pod `emptyDir`.
The labelling demo with synthetic images: `python scripts/review_demo.py` (admin token `demo`), then open `/review`.

`docker compose up` is checked by CI, not by a person on a laptop. Model files are never committed (`models/` is
ignored); `scripts/fetch_model.py` installs a version from a directory or URL after verifying its checksum.

## Tests

`make check` runs ruff, mypy (strict) and pytest (157 tests without Postgres, 191 with it; the Postgres ones run when `DEFECT_TEST_DSN` is
set). `make ui-check` rebuilds the labelling page and fails if the committed build differs. The browser test is
`ui/e2e/review.cjs` (Playwright, 390, 820 and 1440 px, keyboard-only painting).

CI (`.github/workflows/ci.yml`) runs on `main` and `claude/ci` only. On `claude/ci`, run 49671457215 (commit c21ef45) passed
all five jobs: `check`, `demo-model`, `ui-e2e`, `compose` and `kind`. In `kind`, 64 concurrent clients for 90 s against the demo
model (1 CPU limit, `ORT_THREADS=1`) made KEDA ask for 5 replicas of the api on `avg(queue_depth)` above 4: 3 pods became ready and 2 stayed Pending ("Insufficient cpu" on the kind node), and it
returned to 1 afterwards. During the load 1,106 requests were answered (11.8 images/s, p50 4.5 s, p95 9.7 s: one CPU per
pod and a deliberately overloaded queue) with no transport errors. This tests the scaling mechanism, not the real model.
The first kind runs failed for two reasons that the diagnostics added in the fix stage made visible: the load went through
`kubectl port-forward`, and then the api pod was OOMKilled at the kind overlay's 512Mi limit (now 1536Mi).

## Results

Raw files are in `results/` and `results/real/`. The real-data numbers come from one Kaggle run (T4 GPU, 114 minutes,
seed 42, 11,393 training images, 1,708 held-out validation images, 3,000 test images that were only used for the
teacher's probabilities). Source: `results/real/distill_full_2026-12-15.json` (code in `kaggle/`).

Dice per defect class on validation, thresholds tuned on one half and scored on the other (two folds, so not
optimistic):

| Model | a | b | c | d | micro score |
|---|---|---|---|---|---|
| Teacher: 2 SegFormer-B5 members, 2 views, scale 2 | 0.533 | 0.544 | 0.720 | 0.809 | 0.786 |
| Student, distilled (served) | 0.407 | 0.415 | 0.638 | 0.708 | 0.720 |
| Student, ground truth only | 0.0 | 0.0 | 0.0 | 0.0 | 0.30 |

- The student keeps about 92% of the teacher's micro score and is much smaller (FP32 ONNX 27.5 MB), but it is worse on every
  class. Classes a and b (rare: 161 and 47 positive validation images) are weak for both models; the student loses
  about 0.13 Dice there. Class b has 47 positive images, so its numbers are noisy.
- The ground-truth-only student **failed to train** with this recipe in two full runs: its probabilities were 0 on all of
  validation. The cause found in review (R5), not yet confirmed by a run: the training loss rebuilt logits from fp16
  sigmoid outputs clamped to [1e-6, 1-1e-6]; below about -17 the fp16 sigmoid is exactly 0 and the clamp passes no
  gradient, so such pixels never recovered. The training code now computes the loss on logits (`student_wrapper.logits`,
  `kaggle/distill/run.py`). Neither student has been retrained with it, so the numbers in this table come from the old loss
  and the distilled student may also be weaker because of it. So there is no measured gap between distilling and not distilling, and the table row is a failed baseline, not evidence for distillation.
- ONNX export is faithful: largest difference to PyTorch 2.2e-5 (segmentation) and 3.6e-7 (class score).
- INT8 (static quantisation) is **not usable**: micro score 0.58 with the FP32 thresholds and 0.59 after re-tuning,
  against 0.73 for FP32 on the same split (Dice drop 0.12 to 0.42 by class). The size is 7.6 MB, but it was not served and
  it was not faster on the Kaggle CPU (batch 1 p50 111 ms against 107 ms for FP32). FP32 is the served model.

Service load, real model, FP32, on a 4-vCPU container with the load generator on the same machine (so a lower bound),
40 s each, synthetic 800x128 PNGs (`scripts/load.py`, files `results/real/load_student_c*.json`):

| Concurrency | Throughput | p50 | p95 |
|---|---|---|---|
| 1 | 7.2 images/s | 138 ms | 146 ms |
| 8 | 7.1 images/s | 1,117 ms | 1,232 ms |

Correction (review finding R4): these two runs used one ONNX Runtime thread per model, because the engine's thread
count defaulted to 1 and nothing set it. So the load numbers above measure one core out of four, and the earlier
sentence "the model already uses the cores" was wrong: c1 is one image at a time on one core, and the c8 p50 of 1,117 ms
is about 8 x 138 ms because requests wait for that one core. `ORT_THREADS` (default 0, ONNX Runtime decides) now sets it.

What is measured about threads: `scripts/thread_bench.py` on a synthetic convolutional network (not the defect model, random
weights) on this 4-vCPU machine takes 66 ms per image with 1 thread and 24 to 32 ms with 4 threads
(`results/thread_scaling_synthetic.json`). The real model has not been re-measured with more threads, because its weights
are only on Kaggle: the load table above is **pending a rerun** with `ORT_THREADS=4` (and batch sizes), and the cost figure
below is an upper bound, probably up to 2 to 4 times too high, until then.

Cost per 1,000 images follows from the throughput: 1,000 / 7.2 = about 139 seconds of one 4-vCPU machine (one core in use).
At an **assumed** price of 0.20 USD per hour for such a machine (a placeholder, not a quote), that is about 0.008 USD per
1,000 images at full load; at 30% utilisation it is about 0.03 USD. Change the price to your own.

Synthetic-data results (the demo model, only to test the serving and release code):

| What | Result | Source |
|---|---|---|
| Demo model Dice a / b / c / d (120 synthetic held-out images) | 0.48 / 0.41 / 0.63 / 0.80 | `results/demo_model.json` |
| Drift detection on a synthetic stream: no alert in 270 unshifted checks; detected after 70 images (blur), 140 (defect rate 0.5 to 0.8), 150 (brightness +0.08) | see file | `results/drift_synthetic.json` |

The drift alert level is PSI 0.25 because the noise with 10 bins and 300 images is 0.05 to 0.13. The
drift profile of the real model comes from validation images (`results/real/drift_profile_2026-12-15.json`).

Not measured: the real model on real review traffic (there is none), latency under Kubernetes.

## What is not done

- A better student: more steps, a larger backbone, or a fixed ground-truth baseline would be the next experiments.
  The weights live on Kaggle and are installed with `scripts/assemble_model.py` (checksum-verified).
- Autoscaling was tested on kind with the demo model only; the real model's memory and CPU needs there are not measured.
- No real users, no production traffic; one process per pod; the review queue and release state are small and
  single-tenant.

## Layout

```
src/defectsvc/   service: app, batcher, engine, manifest, router, rollout, store, drift, review, synth
ui/              TypeScript source of the labelling page (built output is committed in src/defectsvc/static)
deploy/          prometheus rules, grafana dashboard, kubernetes base and kind overlay, KEDA ScaledObject
scripts/         smoke, load, drift experiment, review demo, fetch_model, kind test
docs/design.md   decisions, rejected options, risks, milestones
results/         raw measurement files
```

MIT licence, see `LICENSE`.
