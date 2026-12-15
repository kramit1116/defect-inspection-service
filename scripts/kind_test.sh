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
kubectl -n keda rollout status deploy/keda-metrics-apiserver --timeout=180s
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

diag() {  # what the cluster looked like: enough to tell probe failures from a missing metric
  echo "---- diagnostics ($1)"
  kubectl -n defectsvc get pods -o wide || true
  kubectl -n defectsvc describe pods -l app=api | grep -E "Restart Count|Last State|Reason|Liveness|Readiness|Warning" || true
  kubectl -n defectsvc get events --sort-by=.lastTimestamp | tail -15 || true
  kubectl -n defectsvc logs deploy/api --tail=15 || true
  kubectl -n monitoring exec deploy/prometheus -- wget -qO- \
    'http://localhost:9090/api/v1/query?query=avg(queue_depth)' || true
  echo
  kubectl get scaledobject,hpa -n defectsvc || true
  kubectl top pods -n defectsvc 2>/dev/null || true
}

replicas() { kubectl -n defectsvc get deploy/api -o jsonpath='{.status.readyReplicas}'; }
echo "replicas before load: $(replicas)"
python scripts/load.py http://localhost:8080 --seconds 90 --concurrency 64 \
  --note "kind, 1 CPU limit, ORT_THREADS=1" --out results/kind_load.json &
LOAD=$!
peak=1
for i in $(seq 24); do
  sleep 5
  r=$(replicas || echo 1); r=${r:-1}
  [ "$r" -gt "$peak" ] && peak=$r
  if [ "$i" = 4 ] || [ "$i" = 10 ] || [ "$i" = 16 ]; then diag "during load, peak $peak"; fi
done
wait $LOAD || true
cat results/kind_load.json || true
echo "peak replicas: $peak"
[ "$peak" -gt 1 ] || { diag "no scale up"; echo "FAIL: no scale up"; exit 1; }
for _ in $(seq 40); do
  sleep 5
  [ "$(replicas || echo 1)" = "1" ] && { echo "scaled back to 1: ok"; exit 0; }
done
diag "no scale down"; echo "FAIL: did not scale down"; exit 1
