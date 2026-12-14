# defect-inspection-service

A CPU inference service for surface-defect segmentation on 800x128 images (four defect types), with versioned
models, shadow and canary releases, rollback, drift monitoring, a labelling screen for uncertain images, and
Kubernetes manifests with autoscaling on queue depth.

Status: the service, release control, drift monitor, review loop and deployment files are built and tested. The
real model is **not** trained yet: everything measured so far uses a small synthetic demo model, and every result
below says so. The distillation from the owner's SegFormer work (the point of the project) still has to run on
Kaggle; see "What is not done".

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

Without Docker: `ADMIN_TOKEN=x DEFAULT_MODEL=demo/1 MODELS_ROOT=models python -m defectsvc.main`.
The labelling demo with synthetic images: `python scripts/review_demo.py` (admin token `demo`), then open `/review`.

`docker compose up` is checked by CI, not by a person on a laptop. Model files are never committed (`models/` is
ignored); `scripts/fetch_model.py` installs a version from a directory or URL after verifying its checksum.

## Tests

`make check` runs ruff, mypy (strict) and pytest (about 150 tests; the Postgres ones run when `DEFECT_TEST_DSN` is
set). `make ui-check` rebuilds the labelling page and fails if the committed build differs. The browser test is
`ui/e2e/review.cjs` (Playwright, 390, 820 and 1440 px, keyboard-only painting).

CI (`.github/workflows/ci.yml`) runs on `main` and `claude/ci` only. On `claude/ci`, run 49357778622 passed the
`check`, `demo-model`, `ui-e2e` and `compose` jobs. The `kind` job (autoscaling) got as far as deploying KEDA,
the service and the smoke test; its first load phase failed because the load went through `kubectl port-forward`.
That was changed to a NodePort in a later commit that CI has not run yet, so autoscaling is **untested**.

## Results

All measured numbers are in `results/`. Only synthetic-data results exist so far.

| What | Result | Source |
|---|---|---|
| Demo model Dice per class a / b / c / d (120 synthetic held-out images) | 0.48 / 0.41 / 0.63 / 0.80, mean 0.58 | `results/demo_model.json` |
| Demo model CPU time per image (batch 8, one thread) | 62 ms | same file |
| Drift detection on a synthetic stream: no alert in 270 unshifted checks; detected after 70 images (blur), 140 (defect rate 0.5 to 0.8), 150 (brightness +0.08) | see file | `results/drift_synthetic.json` |

Notes: the demo model is a tiny network trained for 250 steps on generated images. It is weak on the thin and
small shapes (a, b) and is there to test the serving and release code, not to say anything about real quality.
The drift alert level is PSI 0.25 because the noise with 10 bins and 300 images is 0.05 to 0.13.

Not measured yet: teacher and student Dice on the real data, INT8 against FP32, p50/p95 latency and throughput
of the real model through the service, cost per 1,000 images.

## What is not done

- **The real model.** Distillation of the SegFormer-B5 ensemble (or, failing its weights, the earlier CNN
  ensemble) into one small ONNX model has to run on Kaggle, with the competition data attached there. The data and
  weights never enter this repo. Kaggle notebooks for the teacher probe and the distillation are not written yet.
- Autoscaling on kind (see Tests). Service load and latency numbers.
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
