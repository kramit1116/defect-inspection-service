# Design

Status: written before implementation (2026-12-14) and updated when a decision changed. Section 10
records what failed.

## 1. The problem

A line camera takes 800x128 pictures of a metal surface. For each picture we want a pixel mask for each of four
defect types (`defect_a` to `defect_d`), fast enough to keep up with the line, on ordinary CPUs, with a way to
see when the camera or the material changes and a way for people to correct the model where it is unsure.

The modelling part was already solved in a course project (`DL-GenAI-Project`): an ensemble of
four SegFormer-B5 models, 2x input upsampling, flip TTA and per-class hysteresis thresholds. It scored 0.75136 on
the competition's public leaderboard. Per-class Dice on its honest validation split was 0.552 / 0.553 / 0.731 /
0.809: classes a and b are weak. That ensemble is far too slow for a CPU service (four B5 models at 2x scale with
four flips is 16 large forward passes per image).

This project turns that work into a service:

1. **Model:** distil the ensemble into one small CNN, export it to ONNX, quantize it to INT8 and prove that the
   exported and quantized models give the same masks as the PyTorch model, within stated limits.
2. **Service:** FastAPI and ONNX Runtime with dynamic batching, strict input checks, versioned models, shadow and
   canary releases and rollback.
3. **Operations:** Kubernetes manifests tested on kind, autoscaling on queue depth, Prometheus and Grafana,
   drift detection on inputs and outputs.
4. **Review loop:** images the model is unsure about go to a labelling screen where a person edits the masks;
   corrections become a versioned training set.

Fixed assumptions:

- The competition data never enters this repo, not even a single image. Real training and evaluation run only
  inside Kaggle, where the data is attached to the kernel. The repo holds code, a synthetic image generator and
  aggregate numbers (Dice, latency) that Kaggle runs return.
- No GPU at serving time. The target is a 2-4 vCPU pod.
- No API keys, and weights are never committed. Every part must run from a fresh clone (see 3.4).
- Scale target: one production line, about 10-50 images per second at peak, a few pods. Not a fleet.

## 2. The rules that shape everything

1. **One split, fixed forever.** The SegFormer notebook split train/validation with seed 42, 15 % held out,
   stratified by the set of defects present. The teacher never trained on those validation images (it did
   pseudo-label the unlabelled test images, which is allowed). The student uses exactly the same split, rebuilt
   by the same function and checked by a hash of the sorted validation ids. If the hash does not match, the
   kernel stops. Otherwise a student "better than the teacher" would just be leakage.
2. **Every model is compared on the same images with the same metric code.** Teacher, student (PyTorch),
   student (ONNX FP32) and student (ONNX INT8) are all scored by one function on the same validation set, and
   the thresholds of each are tuned with the same honest 2-fold procedure as the source project.
3. **A model version is an immutable directory with a manifest** (sha256 of the ONNX file, input contract,
   thresholds, validation numbers, training-set version). The service refuses to load a model whose file does
   not match its manifest.
4. **Releases never change a response silently.** Shadow traffic is compared but never returned; canary traffic
   is a stated percentage chosen by a stable hash of the request id; rollback is one pointer change and is
   also triggered automatically by stated rules.
5. **Synthetic is labelled synthetic.** Anything measured on generated images says so in its file name and in
   the README.

## 3. Architecture

```
 camera / client                                     labeller (browser)
   | POST /v1/inspect (PNG/JPEG)                         |
   v                                                     v
 inspect API (FastAPI) --> input checks --> router ---> review UI + API
   |                                          |  primary  (returned)
   |                                          |  canary   (returned for x % of ids)
   |                                          |  shadow   (compared, never returned)
   v                                          v
 batcher (asyncio queue, per model) --> ONNX Runtime session (CPU, INT8)
   |
   +--> drift monitor (input stats + output stats, sliding windows)
   +--> uncertainty gate --> review queue (Postgres rows + image files)
   +--> /metrics (Prometheus) --> Grafana; KEDA scales on queue depth
                                     |
 corrected masks --> dataset snapshots (content-hashed, immutable) --> Kaggle retrain kernel
```

### 3.1 Model

- **Teacher.** The SegFormer-B5 ensemble from the author's Kaggle notebook. Its checkpoints (`b5_*.pt`) were
  written to the notebook's `/kaggle/working`, so a new kernel can attach that notebook's output as a source.
  Fallbacks in order: the single SegFormer-B5 on the author's Hugging Face model page; the earlier CNN ensemble
  (U-Net ResNet34 + U-Net++ EfficientNet-B2) if it is uploaded as a private Kaggle dataset. Milestone 1
  finds out which one exists; the README names the teacher that was actually used.
- **Student.** U-Net with an ImageNet-pretrained lightweight encoder, at native 128x800 (no upsampling), four
  sigmoid mask outputs and a four-way presence head (as in the source project, the presence head gates empty
  images). First candidate: MobileNetV3-Large encoder with a slim decoder; second: ResNet18. M2 picks one by
  measured validation Dice and CPU latency, and records both. Target: at most 5 MB as INT8 ONNX, so it also fits
  the 3 MB-per-file collect limit when split into parts.
- **Distillation.** Teacher probabilities are computed once (with its flip TTA) for train and test images and
  stored as uint8 on the kernel's disk. Loss = ground-truth BCE + soft Dice (as in the source loss) on labelled
  images + BCE against teacher soft probabilities on all images (temperature 2, weight tuned on a small grid) +
  presence BCE. A student trained on ground truth only, same recipe and budget, is the baseline that shows
  whether distillation helped. If it did not help, the README says so.
- **Export and quantization.** `torch.onnx.export` (opset pinned), then ONNX Runtime static quantization (QDQ,
  per-channel weights) calibrated on 256 training images inside Kaggle. Dynamic quantization is rejected
  because it only touches MatMul/Linear, and this model is almost all convolutions.
- **Output match tests.** PyTorch vs ONNX FP32: max absolute probability difference below 1e-4 on the same
  inputs. FP32 vs INT8: per-class mask IoU agreement and validation Dice drop reported; the INT8 model becomes
  the default only if no class loses more than 0.02 Dice. Otherwise FP32 stays the default and the README says
  why. The same tests run in CI on the synthetic demo model with looser, stated limits.
- **Post-processing.** The source's per-class hysteresis thresholds (presence gate, high/low threshold, minimum
  component area) are reused as code and re-tuned for the student. They live in the model manifest, not in code.

### 3.2 Service

- **Inputs.** PNG or JPEG only, checked by magic bytes, at most 2 MB, decoded size exactly 800x128 (other sizes
  are rejected with 422 unless the caller asks for `resize=true`), 1 or 3 channels, decompression-bomb guard
  (pixel count checked before full decode). Batch endpoint takes up to 32 images.
- **Dynamic batching.** One asyncio queue per loaded model. A worker takes up to `max_batch` (default 8) items
  or waits at most `max_wait_ms` (default 5 ms), runs one ONNX call in a thread, and resolves each request's
  future. The queue has a bounded size; when full, the API answers 503 with `Retry-After`. Queue depth and batch
  size are metrics. Tests check that every result goes back to the request that sent it under concurrency.
- **Output.** Per class: presence probability, RLE mask (same RLE as the competition), pixel area; plus an
  uncertainty score, model version and which route served the request.
- **Model registry.** `models/<name>/<version>/{model.onnx, manifest.json}` on a volume. An admin API (token
  from an environment variable, off when unset) lists versions and sets `primary`, `canary` (with percent) and
  `shadow`. State is kept in Postgres so all pods agree; each pod polls it every few seconds.
- **Shadow.** The shadow model gets a copy of the request after the primary has answered; disagreement (mask
  IoU, presence flips) and latency are recorded as metrics. A shadow failure can never fail a request.
- **Canary and rollback.** Canary share chosen by hash of the request id, so retries go the same way.
  Automatic rollback when, over the last N canary requests, the error rate or p95 latency is worse than primary
  by a stated margin. Manual rollback is one admin call. Every change is written to an audit table.
- **Observability.** JSON logs with request id, model version and timings; `/healthz` (process alive) and
  `/readyz` (model loaded and warm); Prometheus metrics for latency histograms, batch size, queue depth, route,
  drift scores and review-queue size.

### 3.3 Operations

- **docker compose:** api, postgres, prometheus, grafana (dashboards provisioned from files).
- **Kubernetes:** kustomize base and a `kind` overlay. A script creates a kind cluster, loads the image, deploys
  everything and runs a smoke test and a short load test.
- **Autoscaling on queue depth:** KEDA `ScaledObject` with the Prometheus scaler on the average queue depth per
  pod. The kind test raises load and checks that replicas go up, then come back down.
- **Drift.** Inputs: per-image brightness, contrast, sharpness (variance of the Laplacian) and a coarse
  intensity histogram. Outputs: per-class presence rate, mean predicted area and mean confidence. Each is
  compared with a reference profile (stored with the model version; computed in Kaggle from the training
  images, as aggregate statistics only) using PSI over a sliding window of the last N images. Scores are
  metrics; Prometheus alert rules fire above stated thresholds. Tested with streams where brightness, blur or
  defect rate are shifted on purpose, and with an unshifted stream to measure false alarms.

### 3.4 Running without weights

Real weights cannot be committed and nothing can be published from these runs. So:

- `make demo-model` generates synthetic surface images with four synthetic defect shapes, trains a tiny student
  on CPU in a few minutes, exports and quantizes it, and registers it as version `demo-1`. `docker compose up`
  uses it when no real model is present. Everything (service, canary, drift, review loop, kind test) works on
  it. Its masks are only good on synthetic images, and the UI shows a "demo model" banner.
- `scripts/fetch_model.py` downloads a real model version by URL and checks its sha256 from a pinned manifest.
  It stays inactive until the weights are published.

### 3.5 Review loop

- **Who goes to review:** images whose uncertainty is above a threshold: presence probability near the class's
  gate, or a large share of mask pixels between the low and high thresholds. The rate is capped (for example 5 %
  of traffic) so labellers are not flooded; when the cap is hit the most uncertain images win.
- **Labelling screen:** the image, the four masks as toggled overlays, brush and eraser per class with size
  control, undo, keyboard shortcuts, "accept as is", "save correction", "skip". Built with plain TypeScript and
  canvas, served by the API, tested with Playwright.
- **Versioned training set:** a correction is stored with who/when, the model version that produced the original
  and the final masks. A snapshot freezes the current set of accepted corrections into a manifest (image sha256
  + RLE per class); its version id is the hash of the manifest, so the same content always gives the same id and
  a snapshot never changes. An export command writes a snapshot as files that a retrain kernel can read. The
  model manifest records which snapshot it was trained on.

## 4. Choices and rejected options

| Decision | Chosen | Rejected and why |
|---|---|---|
| Student architecture | U-Net, light CNN encoder | SegFormer-B0: attention and LayerNorm quantize worse to INT8 and are slower on CPU at 128x800 for the same Dice range; may be tried if the CNN student is far behind |
| Distillation target | teacher probabilities (with TTA) + ground truth | feature distillation: needs matching intermediate shapes across very different networks, more code for an uncertain gain |
| Serving runtime | ONNX Runtime, CPU | Triton: what one would use at large scale, but it hides the batching logic this project should show and is heavy for kind; TorchServe: in limited maintenance; TensorRT/OpenVINO: GPU-only or Intel-specific |
| Quantization | static QDQ, per-channel | dynamic: does not quantize convolutions; QAT: more training time on Kaggle, only if static loses too much |
| Batching | in-process asyncio queue per model | external queue (Redis, Kafka): adds a hop and a service for a single-model, low-latency path |
| Canary / shadow | in the app router | Istio or Argo Rollouts: the production choice with a mesh, but cannot run in compose and is harder to test; documented as the next step |
| Autoscaling | KEDA Prometheus scaler | HPA on CPU: lags behind queue build-up; prometheus-adapter: more config for the same result |
| Labelling | own small canvas editor | Label Studio / CVAT: complete tools, but heavy, and the brief asks for the loop to be built and explained |
| Image storage | content-addressed files on a volume | MinIO/S3: realistic but one more service; the storage is behind an interface so it can be swapped |
| Drift statistic | PSI on binned features, sliding window | per-feature KS tests: p-values become meaningless with large windows; learned drift detectors: harder to explain |

## 5. Measurements (all into `results/` with date, hardware and commit)

- **Quality (Kaggle, real validation split):** Dice per class and micro/macro, plus the competition-style score,
  for teacher, ground-truth-only student, distilled student FP32 and INT8. Weak classes (a and b, judging by the
  source project) reported plainly with examples of what goes wrong, described in words only.
- **Size:** parameters and file size of FP32 and INT8 ONNX.
- **Latency and throughput (CPU):** p50/p95 per image at batch 1, and throughput through the service with
  dynamic batching at several concurrency levels, using a fixed load script. Hardware and thread settings
  recorded. Real-model numbers come from a Kaggle CPU kernel (and a local machine, if the model parts can be
  collected); demo-model numbers are labelled as such.
- **Cost per 1,000 images:** measured throughput per vCPU times a stated on-demand vCPU-hour price (source and
  date in the results file), by a script; no number written by hand.
- **Drift:** detection delay (images until alert) for each shifted stream and false-alarm rate on an unshifted
  stream, on synthetic images.

## 6. Risks

| Risk | Effect | What we do |
|---|---|---|
| Teacher checkpoints not in the old notebook output, and Hugging Face not reachable from Kaggle | no distillation | fallback list in 3.1; if none works, ask the author to publish one (one exact step) and meanwhile train the student on ground truth only, labelled as such |
| Split mismatch with the teacher | leakage, inflated student numbers | id-hash check in the kernel (rule 1) |
| Teacher inference over all images is too slow (4 B5 models x 4 flips x 2x scale) | Kaggle 12 h / weekly GPU quota | run teacher once, store uint8 probabilities, reuse; drop TTA or members if needed and report it |
| INT8 hurts thin and small defects (a, b) most | silent quality loss | per-class Dice drop gate (3.1); FP32 fallback |
| Results files over 3 MB cannot be collected | no local benchmark of the real model | small student target; split model into parts with sha256 |
| CPU latency numbers are noisy on shared machines | misleading results | many repetitions, warm-up, report p50/p95 and hardware; do not compare numbers across machines |
| Synthetic demo is mistaken for real quality | dishonest README | rule 5; synthetic numbers live in separate files and tables |
| kind / KEDA images cannot be pulled in the development environment | autoscaling untested | run that check in CI, within the CI budget |
| Leaking private material from the source project | privacy | copy code ideas, never the reports, student ids, notebooks or any competition image |

## 7. Milestones, each with a check

| # | Milestone | Check that proves it |
|---|---|---|
| M0 | Repo scaffold: package layout, pyproject with pinned tools, ruff, mypy, pytest, Makefile; synthetic image generator | `make check` passes; generator is deterministic (same seed gives same bytes, test) and produces all four classes |
| M1 | Teacher probe kernel on Kaggle: locate teacher weights, rebuild the split, score teacher on validation | `results/teacher_probe.json` with weight checksums, split hash and per-class Dice within 0.01 of the source notebook's numbers (or a written reason) |
| M2 | Distillation kernel (CPU tiny-sample run first): teacher probabilities, ground-truth-only and distilled student, ONNX export, INT8, threshold tuning | `results/distill_*.json` with all four model rows; PyTorch vs ONNX max diff < 1e-4; INT8 rule from 3.1 applied and recorded |
| M3 | Demo model path: `make demo-model` on CPU | runs in under 5 minutes from a fresh clone; its manifest validates; parity tests pass on it |
| M4 | Inference core and API: pre/post-processing, batcher, input checks, health, metrics, logs | unit tests for RLE and post-processing match the source behaviour; concurrency test for the batcher; bad inputs (wrong type, size, bomb, too many) give 4xx; e2e test through HTTP |
| M5 | Registry, shadow, canary, rollback, audit | integration tests with Postgres: canary share within ±3 % over 2,000 ids; shadow failure never fails a request; a deliberately broken canary is rolled back automatically |
| M6 | Drift monitor and alert rules | tests on shifted and unshifted synthetic streams; detection delay and false alarms saved to `results/drift_synthetic.json` |
| M7 | Review queue, labelling UI, dataset snapshots | Playwright: open queued image, paint, save, snapshot contains the edit; same content gives same snapshot id; UI checked at 390/820/1440 px and with keyboard only |
| M8 | docker compose, Grafana dashboards, k8s manifests, kind + KEDA test | `docker compose up` then smoke script passes; kind script shows replicas rising under load and falling after |
| M9 | Measurements and docs: latency/throughput, cost, real-model numbers from Kaggle, README with screenshot and diagram, CI | every README number traceable to a `results/` file; CI green in under 10 minutes |

## 8. Interview angles the design must support

Why distil instead of serving the ensemble; why the split hash matters; why static not dynamic quantization;
how the batcher trades latency for throughput; why canary routing hashes the request id; what PSI measures
and its blind spots; why uncertain images, not random ones, go to labelling (and the bias that adds).

## 9. Open questions

- Which teacher was actually available (M1).
- Which student encoder won (M2).
- Whether INT8 is the default (M2).

## 10. What failed

- **Ground-truth-only student collapsed (two full runs).** Its probabilities were 0 everywhere on validation while the
  training loss was still 0.25 to 0.65. Cause: the wrapper applied `sigmoid` inside fp16 autocast and the
  loss rebuilt logits as `log(p / (1 - p))` from probabilities clamped to `[1e-6, 1 - 1e-6]`. An fp16 sigmoid is exactly 0
  below about -17, and `clamp` has zero gradient outside its range, so a pixel pushed that far negative never got a gradient
  again. Fix: train on logits
  (`binary_cross_entropy_with_logits`, sigmoid in fp32 only for Dice). Rerun on Kaggle (2026-12-16): the distilled student was unchanged (micro 0.721, so no lower-bound effect), and the
  ground-truth-only student now learns classes c and d (micro 0.467) but still outputs probability 0 for a and b. So the fp16
  explanation was incomplete and the remaining cause is unknown.
- **Load explanation.** The first README said throughput did not grow because the model used all cores. The engine used one
  ONNX Runtime thread (default 1), so the load runs measured one core. `ORT_THREADS` now exists; the real model was re-measured
  with 4 threads: 15.8 images/s at concurrency 1 and 22.1 at concurrency 8 (README).
- **Release swap hung requests.** The batcher cancelled its worker on stop and never answered the running batch. It now drains.
- **Autoscaling on kind** first failed under load in CI (59 answers, 1,963 transport errors, no scale-up): the load went through `kubectl port-forward` and the api pod was OOMKilled. After both fixes it passed with the demo model (see the README, CI section).
