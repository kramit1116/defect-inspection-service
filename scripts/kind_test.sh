#!/usr/bin/env bash
# Autoscaling test on kind: replicas must rise under load and fall after it.
# Needs docker, kind, kubectl and a trained model in ./models (make demo-model).
# Not runnable in the build session (images cannot be pulled there); CI runs it on claude/ci.
set -euo pipefail
KEDA_VERSION=2.17.2
CLUSTER=defectsvc
cd "$(dirname "$0")/.."
[ -f models/demo/1/manifest.json ] || { echo "run make demo-model first"; exit 1; }

kind create cluster --name "$CLUSTER" --config deploy/k8s/kind-config.yaml
trap 'kind delete cluster --name "$CLUSTER"' EXIT
docker build -t defectsvc:dev .
kind load docker-image defectsvc:dev --name "$CLUSTER"

kubectl apply --server-side -f "https://github.com/kedacore/keda/releases/download/v${KEDA_VERSION}/keda-${KEDA_VERSION}.yaml"
kubectl -n keda rollout status deploy/keda-operator --timeout=180s
kubectl -n keda rollout status deploy/keda-operator-metrics-apiserver --timeout=180s
kubectl apply -f deploy/k8s/prometheus.yaml
kubectl -n monitoring rollout status deploy/prometheus --timeout=120s
kubectl apply -k deploy/k8s/overlays/kind
kubectl -n defectsvc rollout status statefulset/postgres --timeout=120s
kubectl -n defectsvc rollout status deploy/api --timeout=180s

kubectl -n defectsvc port-forward svc/api 8000:8000 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true; kind delete cluster --name "$CLUSTER"' EXIT
for _ in $(seq 30); do curl -fs localhost:8000/readyz >/dev/null && break || sleep 2; done
python scripts/smoke.py http://localhost:8000

replicas() { kubectl -n defectsvc get deploy/api -o jsonpath='{.status.readyReplicas}'; }
echo "replicas before load: $(replicas)"
python scripts/load.py http://localhost:8000 --seconds 90 --concurrency 64 &
LOAD=$!
peak=1
for _ in $(seq 24); do
  sleep 5
  r=$(replicas || echo 1); r=${r:-1}
  [ "$r" -gt "$peak" ] && peak=$r
done
wait $LOAD || true
echo "peak replicas: $peak"
[ "$peak" -gt 1 ] || { echo "FAIL: no scale up"; exit 1; }
for _ in $(seq 40); do
  sleep 5
  [ "$(replicas || echo 1)" = "1" ] && { echo "scaled back to 1: ok"; exit 0; }
done
echo "FAIL: did not scale down"; exit 1
