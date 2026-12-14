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

## Next
- M1 Kaggle teacher probe notebook in `kaggle/`, submit via control repo `jobs/`.
- M8 compose/k8s, M9 measurements, README.
- Push `claude/ci` once when a stage ends.

## Known problems
- Teacher weights location not yet confirmed (see design 3.1 and M1).
