import uuid

import pytest

from defectsvc.router import ReleaseState, StateError, bucket, route


def test_no_canary_always_primary():
    s = ReleaseState("m/1")
    assert all(route(uuid.uuid4().hex, s).role == "primary" for _ in range(200))


def test_same_id_same_route():
    s = ReleaseState("m/1", "m/2", 30)
    for _ in range(100):
        rid = uuid.uuid4().hex
        assert route(rid, s) == route(rid, s)


@pytest.mark.parametrize("percent", [1, 5, 10, 50])
def test_canary_share_within_three_points_over_2000_ids(percent):
    s = ReleaseState("m/1", "m/2", percent)
    ids = [f"req-{i}" for i in range(2000)]
    share = 100 * sum(route(i, s).role == "canary" for i in ids) / len(ids)
    assert abs(share - percent) <= 3


def test_zero_and_hundred_percent_are_exact():
    ids = [f"r{i}" for i in range(500)]
    assert all(route(i, ReleaseState("a/1", "b/1", 0)).role == "primary" for i in ids)
    assert all(route(i, ReleaseState("a/1", "b/1", 100)).role == "canary" for i in ids)


def test_raising_percent_only_adds_requests_to_canary():
    ids = [f"r{i}" for i in range(1000)]
    low = {i for i in ids if route(i, ReleaseState("a/1", "b/1", 5)).role == "canary"}
    high = {i for i in ids if route(i, ReleaseState("a/1", "b/1", 20)).role == "canary"}
    assert low <= high


def test_shadow_is_carried_on_both_routes():
    s = ReleaseState("a/1", "b/1", 50, shadow="c/1")
    assert {route(f"r{i}", s).shadow for i in range(50)} == {"c/1"}


def test_bucket_range():
    assert all(0 <= bucket(str(i)) < 10_000 for i in range(1000))


@pytest.mark.parametrize(
    "state",
    [
        ReleaseState(""),
        ReleaseState("a/1", None, 5),
        ReleaseState("a/1", "a/1", 5),
        ReleaseState("a/1", "b/1", 101),
        ReleaseState("a/1", shadow="a/1"),
    ],
)
def test_invalid_states_rejected(state):
    with pytest.raises(StateError):
        state.validate()
