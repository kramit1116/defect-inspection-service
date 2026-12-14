# Progress

## Done
- Design written (docs/design.md).
- M0: package scaffold (pyproject, ruff, mypy strict, pytest, Makefile) and deterministic synthetic
  image generator (`src/defectsvc/synth.py`) with tests. `make check` passes.

- M4 (core, no model yet): `rle.py` (cross-checked against the source encoder), `postprocess.py` (presence gate,
  hysteresis, thresholds from a `Params` object), `inputs.py` (magic bytes, size, header pixel limit, 413/415/422),
  `batcher.py` (bounded queue, per-caller results, failure isolation). 43 tests pass.
- `.github/workflows/ci.yml` written with the pinned SHAs (not yet run; push `claude/ci` at a stage end).

## Next
- M4 rest: model manifest, ONNX session wrapper, FastAPI app (`/v1/inspect`, `/healthz`, `/readyz`, `/metrics`,
  JSON logs), e2e HTTP test. Needs the demo model (M3, needs torch: check it installs) or a hand-built tiny ONNX.
- M1: teacher probe kernel on Kaggle (locate teacher weights, rebuild split, score teacher). Notebook goes in
  `kaggle/`, tested on CPU with a tiny sample first, submitted through `jobs/` in portfolio-control.
- M3/M4 can proceed in the session meanwhile (demo model, inference core).

## Known problems
- Teacher weights location not yet confirmed (see design 3.1 and M1).
