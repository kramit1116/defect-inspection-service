# defect-inspection-service

[![CI](https://github.com/kramit1116/defect-inspection-service/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kramit1116/defect-inspection-service/actions/workflows/ci.yml)

A CPU inference service for surface-defect segmentation on 800x128 images (four defect types), with versioned
models, shadow and canary releases, rollback, drift monitoring, a labelling screen for uncertain images, and
Kubernetes manifests with autoscaling on queue depth.

Status: built and tested. The real model is a MobileNetV3-large U-Net distilled from a SegFormer-B5
ensemble (from a course project) on Kaggle (private data, never in this repo). It is clearly weaker than its teacher (see Results), and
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

`docker compose up` is checked in CI (badge above). Model files are never committed (`models/` is
ignored); `scripts/fetch_model.py` installs a version from a directory or URL after verifying its checksum.

The real model (`student/2`, 27.5 MB) is on Hugging Face at
[kramit1116/defect-inspection-student](https://huggingface.co/kramit1116/defect-inspection-student):

```
python scripts/fetch_model.py https://huggingface.co/kramit1116/defect-inspection-student/resolve/main student 2
ADMIN_TOKEN=x REVIEW_DIR=/tmp/review DEFAULT_MODEL=student/2 MODELS_ROOT=models python -m defectsvc.main
```

## Tests

`make check` runs ruff, mypy (strict) and pytest (157 tests without Postgres, 191 with it; the Postgres ones run when `DEFECT_TEST_DSN` is
set). `make ui-check` rebuilds the labelling page and fails if the committed build differs. The browser test is
`ui/e2e/review.cjs` (Playwright, 390, 820 and 1440 px, keyboard-only painting).

CI (`.github/workflows/ci.yml`) runs on `main` and on pull requests (badge above). [A run](https://github.com/kramit1116/defect-inspection-service/actions/runs/49671457215) passed
all five jobs: `check`, `demo-model`, `ui-e2e`, `compose` and `kind`. In `kind`, 64 concurrent clients for 90 s against the demo
model (1 CPU limit, `ORT_THREADS=1`) made KEDA ask for 5 replicas of the api on `avg(queue_depth)` above 4: 3 pods became ready and 2 stayed Pending ("Insufficient cpu" on the kind node), and it
returned to 1 afterwards. During the load 1,106 requests were answered (11.8 images/s, p50 4.5 s, p95 9.7 s: one CPU per
pod and a deliberately overloaded queue) with no transport errors. This tests the scaling mechanism, not the real model.
The first kind runs failed for two reasons: the load went through
`kubectl port-forward`, and then the api pod was OOMKilled at the kind overlay's 512Mi limit (now 1536Mi).

## Results

Raw files are in `results/` and `results/real/`. The real-data numbers come from one Kaggle run (T4 GPU, about 2 hours,
seed 42, 11,393 training images, 1,708 held-out validation images, 3,000 test images that were only used for the
teacher's probabilities), run after the training loss was changed to work on logits. Source:
`results/real/distill_full_logits_2026-12-16.json` (code in `kaggle/`). The earlier run with the old loss is kept in
`results/real/distill_full_2026-12-15.json`; its distilled student scored the same (micro 0.721).

Dice per defect class on validation, thresholds tuned on one half and scored on the other (two folds, so not
optimistic):

| Model | a | b | c | d | micro score |
|---|---|---|---|---|---|
| Teacher: 2 SegFormer-B5 members, 2 views, scale 2 | 0.533 | 0.544 | 0.720 | 0.809 | 0.786 |
| Student, distilled (served, `student/2`) | 0.356 | 0.473 | 0.646 | 0.718 | 0.721 |
| Student, ground truth only | 0.0 | 0.0 | 0.237 | 0.441 | 0.467 |

- The student keeps about 92% of the teacher's micro score and is much smaller (FP32 ONNX 27.5 MB), but it is worse on every
  class. Classes a and b (rare: 161 and 47 positive validation images) are weak for both models; the student loses
  0.18 Dice on a and 0.07 on b. Class b has 47 positive images, so its numbers are noisy.
- The ground-truth-only student is much worse than the distilled one (0.467 against 0.721 micro), but it is not a clean
  baseline. With the logits loss it now learns classes c and d (Dice 0.24 and 0.44), yet its probabilities for a and b are
  still 0 on all of validation (Dice 0.0). The earlier explanation (fp16 sigmoid underflow) was therefore not the whole
  cause, and the cause of the dead a and b outputs is not known. Read the gap as "distillation helped a lot with this
  recipe and this training budget", one seed, not as a tuned comparison.
- ONNX export is faithful: largest difference to PyTorch 1.4e-5 (segmentation) and 5.7e-7 (class score).
- INT8 (static quantisation) is **not usable**: micro score 0.645 with the FP32 thresholds and 0.660 after re-tuning,
  against 0.725 for FP32 on the same (tuned) split; Dice drop by class 0.15 / 0.26 / 0.09 / 0.14. The size is 7.6 MB, but it was
  not faster on the Kaggle CPU (batch 1 p50 146 ms against 144 ms for FP32). FP32 is the served model.

Service load, real model (`student/2`), FP32, `ORT_THREADS=4`, on a 4-vCPU container with the load generator on the same
machine (so a lower bound), 40 s each, synthetic 800x128 PNGs (`scripts/load.py`, files
`results/real/load_student2_threads4_*.json`, which record the commit and server settings):

| MAX_BATCH | Concurrency | Throughput | p50 | p95 |
|---|---|---|---|---|
| 8 | 1 | 15.8 images/s | 61 ms | 77 ms |
| 8 | 8 | 22.1 images/s | 359 ms | 406 ms |
| 4 | 8 | 21.3 images/s | 375 ms | 418 ms |
| 1 | 8 | 19.5 images/s | 405 ms | 457 ms |

Dynamic batching gives about 13% more throughput than no batching at concurrency 8 (22.1 against 19.5 images/s), and
more threads about doubled single-image speed. These runs were done once each; differences of a few percent between the
batch sizes are within what repeated runs could change.

The first real-model load runs (`results/real/load_student_c1.json`, `load_student_c8.json`; earlier model version, 7.2 and
7.1 images/s) used one ONNX Runtime thread because the engine's thread count defaulted to 1 and nothing set it. They are kept as a record of that mistake and are superseded by the table above. `ORT_THREADS` (default 0,
ONNX Runtime decides) now sets it. On a synthetic convolutional network (random weights, not the defect model)
`scripts/thread_bench.py` showed the same direction: 66 ms per image with 1 thread, 24 to 32 ms with 4
(`results/thread_scaling_synthetic.json`).

Cost per 1,000 images follows from the throughput: 1,000 / 22.1 = about 45 seconds of one 4-vCPU machine at full load.
At an **assumed** price of 0.20 USD per hour for such a machine (a placeholder, not a quote), that is about 0.0025 USD per
1,000 images at full load; at 30% utilisation it is about 0.008 USD. Change the price to your own.

Synthetic-data results (the demo model, only to test the serving and release code):

| What | Result | Source |
|---|---|---|
| Demo model Dice a / b / c / d (120 synthetic held-out images) | 0.48 / 0.41 / 0.63 / 0.80 | `results/demo_model.json` |
| Drift detection on a synthetic stream: no alert in 270 unshifted checks; detected after 70 images (blur), 140 (defect rate 0.5 to 0.8), 150 (brightness +0.08) | see file | `results/drift_synthetic.json` |

The drift alert level is PSI 0.25 because the noise with 10 bins and 300 images is 0.05 to 0.13. The
drift profile of the real model comes from validation images (`results/real/drift_profile_2026-12-16.json`).

Not measured: the real model on real review traffic (there is none), latency under Kubernetes.

## What is not done

- A better student: more steps, a larger backbone, or a ground-truth baseline whose a and b outputs train would be the next experiments.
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
