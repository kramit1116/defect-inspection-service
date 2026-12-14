import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from defectsvc.router import ReleaseState, StateError
from defectsvc.store import Conflict, MemoryStore, PgStore

DSN = os.environ.get("DEFECT_TEST_DSN")
INITIAL = ReleaseState("m/1")


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    if request.param == "memory":
        return MemoryStore(INITIAL)
    if not DSN:
        pytest.skip("set DEFECT_TEST_DSN to run against Postgres")
    import psycopg

    with psycopg.connect(DSN) as c:
        c.execute("DROP TABLE IF EXISTS release_state, release_audit")
    return PgStore(DSN, INITIAL)


def test_initial_state_and_version(store):
    assert store.get() == (INITIAL, 1)


def test_set_bumps_version_and_is_audited(store):
    new = ReleaseState("m/1", "m/2", 10)
    v = store.set(new, expected_version=1, actor="alice", action="canary", reason="try m/2")
    assert v == 2 and store.get() == (new, 2)
    (entry,) = store.audit()
    assert (entry.actor, entry.action, entry.reason) == ("alice", "canary", "try m/2")
    assert entry.before["primary"] == "m/1" and entry.after["canary"] == "m/2"


def test_stale_write_is_refused_and_not_audited(store):
    store.set(ReleaseState("m/2"), expected_version=1, actor="a", action="promote")
    with pytest.raises(Conflict):
        store.set(ReleaseState("m/3"), expected_version=1, actor="b", action="promote")
    assert store.get()[0].primary == "m/2" and len(store.audit()) == 1


def test_invalid_state_is_refused(store):
    with pytest.raises(StateError):
        store.set(ReleaseState("m/1", "m/1", 5), expected_version=1, actor="a", action="x")
    assert store.get() == (INITIAL, 1)


def test_audit_is_newest_first(store):
    for i in range(3):
        _, v = store.get()
        store.set(ReleaseState(f"m/{i + 2}"), expected_version=v, actor="a", action=f"s{i}")
    assert [e.action for e in store.audit()] == ["s2", "s1", "s0"]


def test_only_one_of_many_racing_writers_wins(store):
    def write(i: int) -> bool:
        try:
            store.set(ReleaseState(f"w/{i}"), expected_version=1, actor=str(i), action="race")
            return True
        except Conflict:
            return False

    with ThreadPoolExecutor(8) as ex:
        wins = list(ex.map(write, range(8)))
    assert sum(wins) == 1 and len(store.audit()) == 1
