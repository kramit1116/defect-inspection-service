import json
import re
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from defectsvc.app import create_app
from test_app import png, post

ROOT = Path(__file__).parent.parent


def test_compose_and_prometheus_files_parse_and_agree():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert {"postgres", "api", "prometheus", "grafana"} <= set(compose["services"])
    prom = yaml.safe_load((ROOT / "deploy/prometheus/prometheus.yml").read_text())
    target = prom["scrape_configs"][0]["static_configs"][0]["targets"][0]
    assert target == "api:8000" and "api" in compose["services"]
    ds = yaml.safe_load(
        (ROOT / "deploy/grafana/provisioning/datasources/prometheus.yml").read_text()
    )
    dash = json.loads((ROOT / "deploy/grafana/dashboards/defectsvc.json").read_text())
    uids = {p["datasource"]["uid"] for p in dash["panels"]}
    assert uids == {ds["datasources"][0]["uid"]}


def test_dashboard_queries_only_use_exported_metrics(model_dir):
    dash = json.loads((ROOT / "deploy/grafana/dashboards/defectsvc.json").read_text())
    exprs = [t["expr"] for p in dash["panels"] for t in p["targets"]]
    used = {m for e in exprs for m in re.findall(r"\b([a-z]+(?:_[a-z]+)+)\b", e)} - {
        "sum_by",
        "histogram_quantile",
    }
    used = {re.sub(r"_(bucket|sum|count)$", "", m) for m in used}
    used = {m for m in used if m not in {"by", "le"}}
    with TestClient(create_app(model_dir)) as c:
        post(c, png(0.9))
        text = c.get("/metrics").text
    families = set(re.findall(r"^# TYPE (\S+)", text, re.M))
    families |= {f[: -len("_total")] for f in families if f.endswith("_total")}
    unknown = {m for m in used if m not in families and m + "_total" not in families}
    assert not unknown, unknown
