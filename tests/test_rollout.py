from defectsvc.rollout import Monitor, Rule, p95

RULE = Rule(window=100, min_samples=20)


def feed(m, role, n, ok=True, ms=10.0):
    for _ in range(n):
        m.record(role, ok, ms)


def test_p95():
    assert p95([float(i) for i in range(1, 101)]) == 95.0
    assert p95([7.0]) == 7.0


def test_no_verdict_before_enough_canary_samples():
    m = Monitor(RULE)
    feed(m, "canary", 19, ok=False)
    assert m.verdict() is None


def test_healthy_canary_is_left_alone():
    m = Monitor(RULE)
    feed(m, "primary", 100)
    feed(m, "canary", 100, ms=12.0)
    assert m.verdict() is None


def test_failing_canary_triggers_on_error_rate():
    m = Monitor(RULE)
    feed(m, "primary", 100)
    feed(m, "canary", 15)
    feed(m, "canary", 10, ok=False)
    assert "error rate" in (m.verdict() or "")


def test_errors_shared_with_primary_do_not_blame_canary():
    m = Monitor(RULE)
    for role in ("primary", "canary"):
        feed(m, role, 90)
        feed(m, role, 10, ok=False)
    assert m.verdict() is None


def test_slow_canary_triggers_on_p95():
    m = Monitor(RULE)
    feed(m, "primary", 100, ms=10.0)
    feed(m, "canary", 100, ms=40.0)
    assert "p95" in (m.verdict() or "")


def test_reset_forgets_the_old_canary():
    m = Monitor(RULE)
    feed(m, "canary", 50, ok=False)
    assert m.verdict()
    m.reset()
    assert m.verdict() is None
