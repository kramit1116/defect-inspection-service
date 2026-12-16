# Progress

## Done
- Design written (docs/design.md).
- M0: package scaffold (pyproject, ruff, mypy strict, pytest, Makefile) and deterministic synthetic
  image generator (`src/defectsvc/synth.py`) with tests. `make check` passes.

- M4 (core, no model yet): `rle.py` (cross-checked against the source encoder), `postprocess.py` (presence gate,
  hysteresis, thresholds from a `Params` object), `inputs.py` (magic bytes, size, header pixel limit, 413/415/422),
  `batcher.py` (bounded queue, per-caller results, failure isolation). 43 tests pass.
- `.github/workflows/ci.yml` written with the pinned SHAs (not yet run; push `claude/ci` at a stage end).

- M4 complete: `manifest.py` (checksum-verified), `engine.py` (ONNX session, presence/uncertainty), `app.py`
  (`/v1/inspect`, `/v1/inspect/batch`, `/healthz`, `/readyz`, `/metrics`, JSON logs). 59 tests pass, including HTTP
  tests on a hand-built ONNX model (`tests/conftest.py`), concurrency and bad-input cases.

- M3: `make demo-model` (about 4 minutes on 4 CPUs, 250 steps) trains `TinyNet` on synthetic images and writes
  `models/demo/1`; parity test PyTorch vs ONNX below 1e-4 (`tests/test_demo_model.py`, skipped without torch).
  `make eval-demo` gives `results/demo_model.json`: Dice a 0.48, b 0.41, c 0.63, d 0.80 (mean 0.58) on 120 held-out
  synthetic images, 62 ms per image at batch 8 on one thread. Weak on the thin and small shapes (a, b); it is a demo
  model, not the distilled student. That file was produced before the code was committed, so rerun `make eval-demo`
  to refresh it with a clean commit hash.

- M5: `router.py` (hash routing), `store.py` (versioned state + audit; memory and Postgres, racing writers tested),
  `rollout.py` (rollback rule), `compare.py`, `fleet.py`, release logic and admin API in `app.py`, env entry point
  `main.py`. Canary failure falls back to primary so callers see no error; shadow failures are swallowed and counted.
  Postgres tests run when `DEFECT_TEST_DSN` is set (skipped otherwise; CI must set it with a postgres service).

- M6: `drift.py` (PSI over brightness, contrast, sharpness, dark/bright share, per-class presence/area/score;
  profile = aggregate bin shares only), gauges `drift_psi{feature}` in the app, `deploy/prometheus/alerts.yml`
  (tested against the exported metric names), `scripts/drift_experiment.py` -> `results/drift_synthetic.json`
  (synthetic stream, demo model): no alert in 270 checks on an unshifted stream; detection after 70 images (blur),
  140 (defect rate 0.5 to 0.8) and 150 (brightness +0.08). Note: PSI noise with 10 bins and 300 images is 0.05 to
  0.13, which is why the alert level is 0.25.

- M7: `review.py` (gate with rate cap, decisions, content-hashed snapshots and export, memory + Postgres stores),
  `review_api.py`, labelling page (`ui/src/*.ts` built to `src/defectsvc/static/`, committed so no node is needed
  to run). `ui/e2e/review.cjs` (Playwright) covers wrong token, painting, undo/redo, save, keyboard-only
  painting, skip/accept, snapshot twice with the same id, empty state, 390/820 px without sideways scroll.
  It found a real bug (CSS `display:grid` overrode the `hidden` attribute). Screenshots in `docs/img/`.

- M8 (files written, not yet run): `Dockerfile`, `docker-compose.yml` (api, postgres, prometheus, grafana),
  `deploy/prometheus`, provisioned Grafana dashboard (tests check every queried metric exists), `deploy/k8s`
  (kustomize base, kind overlay, KEDA ScaledObject on `avg(queue_depth)`), `scripts/kind_test.sh`, `smoke.py`,
  `load.py`. Docker builds and kind cannot run in the session: they must run in CI on `claude/ci`.
  First load run of the demo model through the service (1 thread, load generator on the same 4 CPUs):
  17 img/s, p50 0.9 s at concurrency 16. Not a result to publish; M9 measures properly.

## Next
- ci.yml: add a Postgres service and `DEFECT_TEST_DSN`, `make ui-check`, the Playwright UI test, then a compose smoke
  job and the kind job; push `claude/ci` once and fix what breaks (max 3 pushes a day).
- M1/M2 Kaggle notebooks in `kaggle/` (teacher probe, then distillation and ONNX/INT8 export), submit via control
  repo `jobs/`. Teacher weights location is still unconfirmed (design 3.1).
- M9: latency/throughput and cost scripts (results/), README with screenshot (docs/img/review-1440.png exists),
  architecture diagram, limitations; interview notes in the control repo; fetch_model.py.
- Registry: `scripts/fetch_model.py` and a "register model" doc.

## Known problems
- Teacher weights location not yet confirmed (see design 3.1 and M1).

## Update 2026-12-14 (later run)

- CI rewritten: Postgres service for the store tests, `make ui-check`, a cached demo-model job, Playwright UI test,
  compose smoke and the kind/KEDA job. First push to `claude/ci` showed that `ruff format --check` and `mypy` had never
  passed in a lint-only environment (formatting, torch missing); both fixed.
- `scripts/fetch_model.py` (+ tests): installs a model version from a directory or URL only if the ONNX checksum
  matches its manifest; versions are immutable.
- Still open: M1/M2 Kaggle kernels. They need the teacher weights (design 3.1) and the competition data attached
  to the owner's Kaggle account; neither can be checked from the session. M9 measurements of the real model depend on them.

## 2026-12-15 teacher probe collected

Kernel defect-distill (mode probe, Tesla T4): teacher loads from the attached notebook output (members b5_plain_a.pt and
b5_iw_a.pt, 2 views, scale 2). Validation split 1,708 images (seed 42, 15%). Teacher Dice per class 0.533/0.544/0.720/0.809
(honest 2-fold thresholds), micro 0.786; tuned on all of validation it is 0.791 (optimistic). Matches the source notebook
(0.788). Raw: results/real/teacher_probe_2026-12-15.json. Next: mode full (students, ONNX, INT8), submitted as a later job.

## 2026-12-15 first full kernel run (collected)
- Kernel defect-distill mode full, T4, 114 min. Teacher (2 members, 2 views, scale 2): micro 0.786 honest 2-fold. Distilled student (MobileNetV3-large Unet, 6000 steps): micro 0.7207 honest 2-fold (per-class Dice 0.41/0.42/0.64/0.71). Ground-truth-only student: micro 0.30 = predicted nothing on any class (Dice 0), i.e. it either collapsed or never crossed the threshold grid (lowest 0.25); that baseline is therefore not a valid comparison yet.
- The export stage failed: `onnxruntime` is not in the Kaggle image. Weights are not in the collectable output (over 3 MB), so the run had to be repeated.
- Fixes: install onnx and onnxruntime inside the kernel; threshold grid extended downwards (high 0.2/0.3, low 0.1/0.2); per-student probability diagnostics in summary.json. Smoke run on CPU passes. Rerun submitted next (about 2 hours).

## 2026-12-15 second full run (collected, job -8)
- Training, ONNX export (parity max abs diff 2.2e-5 seg) and INT8 quantisation all worked. Then the process was killed (out of memory) in `int8_eval`: the teacher's probabilities for every training and test image were still in memory next to two full float32 validation arrays. Fix: free them before export, keep the fp32 reference as a bool mask. Nothing was collectable (no parts written), so the kernel was resubmitted (job -9).
- Distilled student again 0.72 micro (honest 2-fold). The ground-truth-only student collapsed again: max probability 0.0 on validation for all four classes, with the extended threshold grid. Same recipe, same seed: the distilled student trains, the gt-only one does not. Likely cause: sigmoid saturation under fp16 autocast (probability underflows, clamp gives no gradient). Report it as "gt-only baseline failed to train with this recipe", not as a measured gap.

## 2026-12-15 measure stage
- Real run collected (job -10). Student assembled with `scripts/assemble_model.py` and served; load results in `results/real/load_student_c*.json`; README results table replaced (no "pending" left). INT8 rejected (Dice drop). Gt-only baseline failed to train (reported as such).
- Next: ci/review on `claude/ci` for the final check, then hand to final.

## 2026-12-15 fix stage (review a14aa59)
- R1 batcher drains on stop; requests re-route once if a release swaps the model; regression tests (batcher and API).
- R2 kind: probes with timeouts and thresholds, `ORT_THREADS` matched to the CPU limit, `load.py` records the exception class,
  `kind_test.sh` prints pods, events, logs, Prometheus value and HPA. Needs a green run on `claude/ci`; until then the README says
  autoscaling is untested.
- R3 review loop wired in `main.py` (`REVIEW_DIR`, `REVIEW_THRESHOLD`, `REVIEW_RATE`, `REVIEW_WINDOW`), compose volume, k8s env.
- R4 `ORT_THREADS`; README corrected; the real model must be re-measured with 4 threads (weights only on Kaggle): pending.
- R5 training now uses logits (not clamped fp16 probabilities); no Kaggle rerun yet, so README numbers are from the old loss.
- R6 `BodyLimit` middleware (413 before parsing). R7 format fixed. R8 fixed. R10 review stores the decoded PNG.
- R9: old `results/real/load_*.json` have no commit field; `load.py` now records commit, settings and CPU count.

## 2026-12-16 measure stage (logits loss rerun)
- Kernel defect-distill rerun with the logits loss (job -11) collected (job -12). Distilled student micro 0.721 (honest 2-fold), same as before; gt-only student now trains for c and d (micro 0.467) but a and b stay at probability 0, cause unknown. INT8 still rejected.
- Assembled `student/2` with `scripts/assemble_model.py`, served with `ORT_THREADS=4`: 15.8 img/s at c1 (p50 61 ms), 22.1 img/s at c8 (p50 359 ms); MAX_BATCH 1/4/8 compared. README load table, cost line and R5/R4 notes updated; no "pending" left.
- Next: final review stage.
