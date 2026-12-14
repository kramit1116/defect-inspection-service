import re
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from defectsvc.app import create_app
from test_app import png, post

RULES = Path(__file__).parent.parent / "deploy" / "prometheus" / "alerts.yml"


def test_every_metric_named_in_an_alert_is_exported(model_dir):
    doc = yaml.safe_load(RULES.read_text())
    exprs = [r["expr"] for g in doc["groups"] for r in g["rules"]]
    assert len(exprs) >= 4
    names = {m for e in exprs for m in re.findall(r"\b([a-z_]+(?:_total|_psi|_depth))\b", e)}
    with TestClient(create_app(model_dir)) as c:
        post(c, png(0.9))
        exported = c.get("/metrics").text
    # labelled series appear only after first use; the metric family line always does
    for n in names:
        assert f"# TYPE {n}" in exported or n.replace("_total", "") in exported, n
