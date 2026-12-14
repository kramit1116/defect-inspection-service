# Progress

## Done
- Design written (docs/design.md).
- M0: package scaffold (pyproject, ruff, mypy strict, pytest, Makefile) and deterministic synthetic
  image generator (`src/defectsvc/synth.py`) with tests. `make check` passes.

## Next
- M1: teacher probe kernel on Kaggle (locate teacher weights, rebuild split, score teacher). Notebook goes in
  `kaggle/`, tested on CPU with a tiny sample first, submitted through `jobs/` in portfolio-control.
- M3/M4 can proceed in the session meanwhile (demo model, inference core).
- `.github/workflows/ci.yml` still missing: actions must be pinned to commit SHAs, and the GitHub API for
  actions/* repos is not reachable from the session. Look up SHAs another way (or ask owner).

## Known problems
- Teacher weights location not yet confirmed (see design 3.1 and M1).
