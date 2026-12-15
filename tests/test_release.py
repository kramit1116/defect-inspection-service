import os
import time

import pytest
from fastapi.testclient import TestClient

from conftest import write_model_dir, write_variant
from defectsvc.app import create_app
from defectsvc.engine import Engine
from defectsvc.rollout import Rule
from defectsvc.router import ReleaseState, route
from defectsvc.store import MemoryStore, PgStore
from test_app import png, post

AUTH = {"Authorization": "Bearer s3cret"}
SAME = [30.0, -30.0, 30.0, -30.0]
FLIPPED = [-30.0, 30.0, -30.0, 30.0]  # answers the opposite of the primary on every class


def flaky_factory(d):
    """Loads normally, but a version named 'boom' fails on every prediction."""
    e = Engine(d)
    if e.manifest.version == "boom":

        def fail(_images):
            raise RuntimeError("model exploded")

        e.predict = fail  # type: ignore[method-assign]
    return e


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "models"
    write_model_dir(r, "m", "1")
    write_variant(r, "m", "2", FLIPPED)
    write_variant(r, "m", "boom", SAME)
    return r


def make(root, store, **kw):
    return TestClient(
        create_app(
            models_root=root,
            store=store,
            admin_token="s3cret",
            poll_seconds=0.05,
            engine_factory=flaky_factory,
            **kw,
        )
    )


def metric(c, name):
    for line in c.get("/metrics").text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[-1])
    return 0.0


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_canary_requests_follow_the_router_and_answer_from_the_canary(root):
    state = ReleaseState("m/1", "m/2", 50)
    with make(root, MemoryStore(state)) as c:
        seen = set()
        for _ in range(60):
            body = post(c, png(0.9)).json()
            expected = route(body["request_id"], state)
            assert body["model"] == expected.serve and body["route"] == expected.role
            # the canary answers the opposite way on this image, so we can tell who served it
            assert body["classes"]["defect_a"]["present"] is (body["route"] == "primary")
            seen.add(body["route"])
        assert seen == {"primary", "canary"}


def test_shadow_is_compared_but_never_returned(root):
    with make(root, MemoryStore(ReleaseState("m/1", shadow="m/2"))) as c:
        for _ in range(5):
            body = post(c, png(0.9)).json()
            assert body["model"] == "m/1" and body["route"] == "primary"
        assert wait_for(lambda: metric(c, 'shadow_total{outcome="ok"}') == 5.0)
        assert metric(c, 'shadow_presence_flips_total{class="defect_a"}') == 5.0


def test_shadow_failure_never_fails_a_request(root):
    with make(root, MemoryStore(ReleaseState("m/1", shadow="m/boom"))) as c:
        assert all(post(c, png(0.9)).status_code == 200 for _ in range(10))
        assert wait_for(lambda: metric(c, 'shadow_total{outcome="error"}') == 10.0)


def test_broken_canary_is_rolled_back_and_no_caller_sees_an_error(root):
    store = MemoryStore(ReleaseState("m/1", "m/boom", 100))
    with make(root, store, rule=Rule(window=50, min_samples=10)) as c:
        codes = [post(c, png(0.9)).status_code for _ in range(30)]
        assert set(codes) == {200}
        state, _ = store.get()
        assert state.canary is None and state.primary == "m/1"
        (entry,) = store.audit()
        assert entry.actor == "auto-rollback" and "error rate" in entry.reason
        assert metric(c, "auto_rollback_total") == 1.0
        assert post(c, png(0.9)).json()["route"] == "primary"


def test_admin_api_is_absent_without_a_token(root):
    with TestClient(create_app(models_root=root, store=MemoryStore(ReleaseState("m/1")))) as c:
        assert c.get("/admin/v1/state").status_code == 404


def test_admin_needs_the_token(root):
    with make(root, MemoryStore(ReleaseState("m/1"))) as c:
        assert c.get("/admin/v1/state").status_code == 401
        assert c.get("/admin/v1/state", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/admin/v1/state", headers=AUTH).json()["primary"] == "m/1"


def test_release_then_manual_rollback_with_audit(root):
    with make(root, MemoryStore(ReleaseState("m/1"))) as c:
        assert "m/2" in c.get("/admin/v1/models", headers=AUTH).json()["models"]
        r = c.post(
            "/admin/v1/release",
            headers=AUTH,
            json={"canary": "m/2", "canary_percent": 100, "reason": "try 2"},
        )
        assert r.status_code == 200 and r.json()["version"] == 2
        assert post(c, png(0.9)).json()["model"] == "m/2"
        r = c.post("/admin/v1/rollback", headers=AUTH, params={"reason": "bad masks"})
        assert r.json()["canary"] is None
        assert post(c, png(0.9)).json()["model"] == "m/1"
        entries = c.get("/admin/v1/audit", headers=AUTH).json()["entries"]
        assert [e["action"] for e in entries] == ["rollback", "release"]
        assert entries[0]["reason"] == "bad masks"


@pytest.mark.parametrize(
    "body",
    [
        {"canary": "nope/9", "canary_percent": 5},
        {"canary": "m/1", "canary_percent": 5},
        {"canary": "m/2", "canary_percent": 500},
        {"primary": "../etc/x"},
    ],
)
def test_bad_release_requests_are_refused_and_change_nothing(root, body):
    store = MemoryStore(ReleaseState("m/1"))
    with make(root, store) as c:
        assert c.post("/admin/v1/release", headers=AUTH, json=body).status_code == 422
        assert store.get() == (ReleaseState("m/1"), 1)


def test_stale_expected_version_is_a_conflict(root):
    with make(root, MemoryStore(ReleaseState("m/1"))) as c:
        first = {"shadow": "m/2", "expected_version": 1}
        ok = c.post("/admin/v1/release", headers=AUTH, json=first)
        assert ok.status_code == 200
        stale = c.post("/admin/v1/release", headers=AUTH, json=first | {"shadow": ""})
        assert stale.status_code == 409


def test_a_second_pod_follows_the_shared_state(root):
    store = MemoryStore(ReleaseState("m/1"))
    with make(root, store) as a, make(root, store) as b:
        a.post("/admin/v1/release", headers=AUTH, json={"canary": "m/2", "canary_percent": 100})
        assert wait_for(lambda: post(b, png(0.9)).json()["model"] == "m/2")


@pytest.mark.skipif(not os.environ.get("DEFECT_TEST_DSN"), reason="needs Postgres")
def test_release_state_survives_a_restart_in_postgres(root):
    import psycopg

    dsn = os.environ["DEFECT_TEST_DSN"]
    with psycopg.connect(dsn) as conn:
        conn.execute("DROP TABLE IF EXISTS release_state, release_audit")
    with make(root, PgStore(dsn, ReleaseState("m/1"))) as c:
        c.post("/admin/v1/release", headers=AUTH, json={"primary": "m/2"})
    with make(root, PgStore(dsn, ReleaseState("m/1"))) as c:  # initial is ignored: state exists
        assert post(c, png(0.9)).json()["model"] == "m/2"


def slow_factory(d):
    e = flaky_factory(d)
    real = e.predict

    def slow(images):
        time.sleep(0.6)
        return real(images)

    e.predict = slow  # type: ignore[method-assign]
    return e


def test_release_that_drops_the_primary_does_not_hang_requests_in_flight(root):
    from concurrent.futures import ThreadPoolExecutor

    with TestClient(
        create_app(
            models_root=root,
            store=MemoryStore(ReleaseState("m/1")),
            admin_token="s3cret",
            poll_seconds=0.05,
            engine_factory=slow_factory,
        )
    ) as c:
        with ThreadPoolExecutor(4) as pool:
            futs = [pool.submit(post, c, png(0.9)) for _ in range(4)]
            time.sleep(0.2)  # the first batch is computing
            r = c.post("/admin/v1/release", headers=AUTH, json={"primary": "m/2"})
            assert r.status_code == 200
            codes = [f.result(timeout=10).status_code for f in futs]
        assert codes == [200] * 4
