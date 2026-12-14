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

## Next
- M3 demo model: `make demo-model` (torch installs from PyPI in the session, CPU only): train tiny student on synth
  images, export ONNX, write manifest, parity test PyTorch vs ONNX.
- M1 Kaggle teacher probe notebook in `kaggle/`, submit via control repo `jobs/`.
- M5 registry/shadow/canary/rollback (Postgres), M6 drift, M7 review UI, M8 compose/k8s, M9 measurements, README.
- Push `claude/ci` once when a stage ends.

## Known problems
- Teacher weights location not yet confirmed (see design 3.1 and M1).
