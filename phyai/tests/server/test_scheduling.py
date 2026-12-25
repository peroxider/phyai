"""Deterministic queue tests with controllable replica execution."""

from concurrent.futures import wait
from threading import Event, Thread
from time import monotonic

import pytest

from phyai.server.lifecycle import EngineUnavailableError
from phyai.server.scheduling import RequestScheduler, SchedulingConfig


class Replica:
    def __init__(self, replica_id=0):
        self.replica_id = replica_id
        self.healthy = True
        self.started = Event()
        self.release = Event()
        self.calls = []

    def step(self, request):
        self.calls.append(request)
        if request == "block":
            self.started.set()
            assert self.release.wait(3)
        if request == "fail":
            raise ValueError("invalid request")
        return request


class Adapter:
    def key(self, request):
        return request[0] if isinstance(request, tuple) else None

    def merge(self, requests):
        return requests

    def split(self, result, count):
        return result


@pytest.fixture
def queue():
    replica = Replica()
    scheduler = RequestScheduler(
        [replica], SchedulingConfig(max_batch_size=2, max_pending=8), Adapter()
    )
    try:
        yield scheduler, replica
    finally:
        replica.release.set()
        scheduler.close()


def test_priority_deadline_order_and_compatible_batch(queue):
    scheduler, replica = queue
    active = scheduler.submit("block")
    assert replica.started.wait(1)
    first = scheduler.submit(("a", 1))
    other = scheduler.submit(("b", 1))
    last = scheduler.submit(("a", 2))
    high = scheduler.submit("high", priority=2)
    late = scheduler.submit("late", deadline=monotonic() + 10)
    early = scheduler.submit("early", deadline=monotonic() + 5)
    replica.release.set()
    assert not wait([first, other, last, high, active, late, early], timeout=2).not_done
    assert replica.calls == [
        "block",
        "high",
        "early",
        "late",
        [("a", 1), ("a", 2)],
        ("b", 1),
    ]
    assert first.result() == ("a", 1) and last.result() == ("a", 2)
    for item in (first, last):
        assert item.dispatch.replica_id == 0
        assert item.dispatch.batch_size == 2
        assert item.dispatch.queue_s >= 0
    assert first.dispatch.queue_s >= last.dispatch.queue_s
    assert other.dispatch.batch_size == 1


def test_expired_and_cancelled_items_never_escape(queue):
    scheduler, replica = queue
    active = scheduler.submit("block", deadline=monotonic() + 0.25)
    assert replica.started.wait(1)
    pending = scheduler.submit("expired", deadline=monotonic() + 0.05)
    cancelled = scheduler.submit("cancelled")
    assert cancelled.cancel()
    assert cancelled.dispatch is None
    assert active.dispatch.replica_id == replica.replica_id
    assert active.dispatch.batch_size == 1
    with pytest.raises(TimeoutError, match="expired"):
        pending.result(1)
    with pytest.raises(TimeoutError, match="expired"):
        active.result(1)
    assert not wait([cancelled], timeout=1).not_done
    assert pending.dispatch is None
    replica.release.set()
    assert scheduler.submit("next").result(1) == "next"
    assert replica.calls == ["block", "next"]
    with pytest.raises(TimeoutError, match="expired"):
        active.result()


def test_cancel_running_and_recover_after_request_failure(queue):
    scheduler, replica = queue
    active = scheduler.submit("block")
    assert replica.started.wait(1)
    assert active.cancel()
    replica.release.set()
    with pytest.raises(ValueError, match="invalid request"):
        scheduler.submit("fail").result(1)
    assert scheduler.submit("next").result(1) == "next"
    assert active.cancelled()


def test_affinity_does_not_fall_back_to_another_replica():
    first, second = Replica(0), Replica(1)
    first.healthy = False
    scheduler = RequestScheduler([first, second], SchedulingConfig(), None)
    try:
        with pytest.raises(EngineUnavailableError):
            scheduler.submit("a", replica_id=0).result(1)
        rejected = scheduler.submit("b", replica_id=8)
        with pytest.raises(ValueError, match="Unknown replica"):
            rejected.result(1)
        assert rejected.dispatch is None
        assigned = scheduler.submit("c", replica_id=1)
        assert assigned.result(1) == "c"
        assert assigned.dispatch.replica_id == 1
        with pytest.raises(AttributeError):
            assigned.dispatch.replica_id = 2
        assert scheduler.submit("d").result(1) == "d"
        assert second.calls == ["c", "d"] and not first.calls
    finally:
        scheduler.close()


def test_full_queue_cancel_and_close(queue):
    scheduler, replica = queue
    active = scheduler.submit("block")
    assert replica.started.wait(1)
    pending = [scheduler.submit(i) for i in range(8)]
    rejected = scheduler.submit(9)
    with pytest.raises(EngineUnavailableError, match="full"):
        rejected.result(1)
    assert rejected.dispatch is None
    assert pending[2].cancel()
    scheduler.submit(10)
    replica.release.set()
    assert active.result(1) == "block"
    scheduler.close()
    with pytest.raises(EngineUnavailableError):
        scheduler.submit("late").result(1)


def test_reserved_slots_survive_offline_flood_and_cancellation():
    replica = Replica()
    config = SchedulingConfig(max_pending=3, reserved_deadline_slots=1)
    scheduler = RequestScheduler([replica], config, None)
    try:
        active = scheduler.submit("block")
        assert replica.started.wait(1)
        offline = [scheduler.submit(i) for i in range(2)]
        with pytest.raises(EngineUnavailableError, match="Offline"):
            scheduler.submit(3, priority=100).result(1)
        online = scheduler.submit("urgent", deadline=monotonic() + 10)
        with pytest.raises(EngineUnavailableError, match="full"):
            scheduler.submit("overflow", deadline=monotonic() + 10).result(1)
        assert offline[0].cancel()
        replacement = scheduler.submit("replacement")
        replica.release.set()
        assert online.result(1) == "urgent"
        assert replacement.result(1) == "replacement"
        assert active.result(1) == "block" and offline[1].result(1) == 1
        assert replica.calls == ["block", "urgent", 1, "replacement"]
    finally:
        replica.release.set()
        scheduler.close()


def test_deadline_partition_handles_blocked_and_unhealthy_peers():
    online, offline = Replica(0), Replica(1)
    config = SchedulingConfig(
        deadline_replicas=(0,), max_pending=2, reserved_deadline_slots=1
    )
    scheduler = RequestScheduler([online, offline], config, None)
    try:
        active = scheduler.submit("block")
        assert offline.started.wait(1)
        pending = scheduler.submit("offline")
        for i in range(100):
            assert scheduler.submit(i, deadline=monotonic() + 2).result(1) == i
        assert online.calls == list(range(100))
        assert not pending.done()
        with pytest.raises(ValueError, match="affinity"):
            scheduler.submit("wrong", replica_id=0).result(1)
        with pytest.raises(ValueError, match="affinity"):
            scheduler.submit("wrong", replica_id=1, deadline=monotonic() + 2).result(1)
        offline.release.set()
        assert active.result(1) == "block" and pending.result(1) == "offline"
        online.healthy = False
        with pytest.raises(EngineUnavailableError, match="unavailable"):
            scheduler.submit("urgent", deadline=monotonic() + 2).result(1)
        assert offline.calls == ["block", "offline"]
    finally:
        offline.release.set()
        scheduler.close()


def test_close_preserves_deadline_for_inflight_work(queue):
    scheduler, replica = queue
    active = scheduler.submit("block", deadline=monotonic() + 0.25)
    assert replica.started.wait(1)
    pending = scheduler.submit("pending")
    closing = Thread(target=scheduler.close)
    closing.start()
    try:
        assert not wait([pending], timeout=1).not_done and pending.cancelled()
        with pytest.raises(TimeoutError, match="expired"):
            active.result(1)
        assert closing.is_alive()
    finally:
        replica.release.set()
        closing.join(1)
    assert not closing.is_alive()


@pytest.mark.parametrize(
    "options",
    [
        {"reserved_deadline_slots": -1},
        {"reserved_deadline_slots": True},
        {"reserved_deadline_slots": 128},
        {"deadline_replicas": (0, 0)},
        {"deadline_replicas": (True,)},
        {"deadline_replicas": (7,)},
        {"deadline_replicas": (0, 1)},
    ],
)
def test_invalid_reservations(options):
    with pytest.raises(ValueError):
        RequestScheduler([Replica(0), Replica(1)], SchedulingConfig(**options), None)
