"""Lifecycle tests for streamed Engine weight updates."""

from __future__ import annotations

import threading
from time import monotonic

import pytest
from phyai.engine import EngineCore, _WeightUpdateState
from phyai.server.lifecycle import EngineUnavailableError
from phyai.server.executor import InlineExecutor
from phyai.server.scheduling import RequestScheduler, SchedulingConfig


class _Entry:
    def __init__(
        self,
        *,
        fail_update: bool = False,
        fail_finish: bool = False,
        fail_abort: bool = False,
    ) -> None:
        self.fail_update = fail_update
        self.fail_finish = fail_finish
        self.fail_abort = fail_abort
        self.events = []

    def begin_weight_update(self):
        self.events.append("begin")

    def update_weights(self, weights):
        self.events.append(("update", weights))
        if self.fail_update:
            raise RuntimeError("partial update failed")

    def finish_weight_update(self):
        self.events.append("finish")
        if self.fail_finish:
            raise RuntimeError("strict update failed")
        return "report"

    def abort_weight_update(self):
        self.events.append("abort")
        if self.fail_abort:
            raise RuntimeError("abort failed")

    def close(self):
        self.events.append("close")


class _BlockingEntry(_Entry):
    def __init__(self) -> None:
        super().__init__()
        self.update_started = threading.Event()
        self.release_update = threading.Event()

    def update_weights(self, weights):
        self.events.append(("update", weights))
        self.update_started.set()
        assert self.release_update.wait(timeout=1)


class _BlockingBeginEntry(_Entry):
    def __init__(self) -> None:
        super().__init__()
        self.begin_started = threading.Event()
        self.release_begin = threading.Event()

    def begin_weight_update(self):
        self.events.append("begin")
        self.begin_started.set()
        assert self.release_begin.wait(timeout=1)


def _engine(entry: _Entry) -> EngineCore:
    engine = object.__new__(EngineCore)
    engine.entry = entry
    engine._model_lock = threading.Lock()
    engine._weight_update_lock = threading.Lock()
    engine._weight_update_state = _WeightUpdateState.IDLE
    engine._version = 0
    engine._dumper = None
    engine._closed = False
    engine._replica_world_size = 1
    engine._owns_pg = False
    return engine


@pytest.fixture
def locked_scheduler():
    class Adapter:
        def key(self, request):
            return "batch" if isinstance(request, int) else None

        def merge(self, requests):
            return requests

        def split(self, result, count):
            return result

    entry = _Entry()
    entry.step = lambda request: entry.events.append(request) or request
    core = _engine(entry)
    waiting = threading.Event()
    original = core.step

    def step(request):
        waiting.set()
        return original(request)

    core.step = step
    executor = InlineExecutor(lambda _: core, None)
    queue = RequestScheduler(
        [executor], SchedulingConfig(max_batch_size=2, batch_wait_s=1), Adapter()
    )
    core.begin_weight_update()
    try:
        yield core, queue, waiting
    finally:
        core.abort_weight_update()
        queue.close()
        executor.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_scheduled_work_rechecked_after_weight_lock(locked_scheduler, cancel):
    core, queue, waiting = locked_scheduler
    stale = queue.submit("stale", deadline=monotonic() + (10 if cancel else 0.25))
    assert waiting.wait(1)
    if cancel:
        assert stale.cancel()
    else:
        with pytest.raises(TimeoutError, match="expired"):
            stale.result(2)
    core.finish_weight_update()
    assert queue.submit("fresh").result(2) == "fresh"
    assert core.entry.events == ["begin", "finish", "fresh"]


@pytest.mark.parametrize("cancel_both", [False, True])
def test_batch_waiting_for_model_lock_preserves_live_rows(
    locked_scheduler, cancel_both
):
    core, queue, waiting = locked_scheduler
    first, second = queue.submit(1), queue.submit(2)
    assert waiting.wait(2)
    assert first.cancel()
    if cancel_both:
        assert second.cancel()
    core.abort_weight_update()
    if not cancel_both:
        assert second.result(1) == 2
    assert queue.submit("fresh").result(1) == "fresh"
    expected = [] if cancel_both else [[1, 2]]
    assert core.entry.events == ["begin", "abort", *expected, "fresh"]


def test_pair_publication_requires_idle_core():
    from phyai.runtime import PolicyPair

    entry = _Entry()
    engine = _engine(entry)
    pair = PolicyPair(0, 0, 0)
    with pytest.raises(NotImplementedError):
        engine.accept_policy_pair(pair)
    seen = []
    entry.accept_policy_pair = seen.append
    engine.begin_weight_update()
    with pytest.raises(EngineUnavailableError):
        engine.accept_policy_pair(pair)
    engine.abort_weight_update()
    engine.accept_policy_pair(pair)
    assert seen == [pair]
    engine.close()
    with pytest.raises(EngineUnavailableError):
        engine.accept_policy_pair(pair)


def test_validation_cannot_be_ignored_by_legacy_entry():
    entry = _Entry()
    engine = _engine(entry)
    engine.begin_weight_update()
    engine.update_weights({})
    with pytest.raises(TypeError, match="versioned weight validation"):
        engine.finish_weight_update(expected_shard=object())
    assert entry.events == ["begin", ("update", {}), "abort"]
    assert engine.version == 0
    assert not engine._model_lock.locked()


def test_versioned_entry_validates_before_commit():
    entry = _Entry()
    engine = _engine(entry)

    def finish(version, *, expected_shard):
        assert engine.version == 0
        return version, expected_shard

    entry.finish_versioned_weight_update = finish
    engine.begin_weight_update()
    engine.update_weights({})
    assert engine.finish_weight_update(9, expected_shard="local") == (9, "local")
    assert engine.version == 9


@pytest.mark.parametrize("version", [True, 1.5, "2"])
def test_versioned_entry_rejects_lossy_version_conversion(version):
    entry = _Entry()
    entry.finish_versioned_weight_update = lambda version: pytest.fail(
        "premature commit"
    )
    engine = _engine(entry)
    engine.begin_weight_update()
    engine.update_weights({})
    with pytest.raises(TypeError, match="integer version"):
        engine.finish_weight_update(version=version)
    assert engine.version == 0
    assert entry.events[-1] == "abort"
    assert engine._weight_update_state is _WeightUpdateState.POISONED


def test_version_commits_only_after_successful_update():
    engine = _engine(_Entry())

    engine.begin_weight_update()
    engine.update_weights({"weight": 1})
    assert engine.finish_weight_update(version=7) == "report"

    assert engine.version == 7
    engine.begin_weight_update()
    engine.abort_weight_update()


def test_finish_waits_for_inflight_update():
    entry = _BlockingEntry()
    engine = _engine(entry)
    engine.begin_weight_update()

    update_thread = threading.Thread(
        target=engine.update_weights, args=({"weight": 1},)
    )
    update_thread.start()
    assert entry.update_started.wait(timeout=1)

    finish_done = threading.Event()
    finish_thread = threading.Thread(
        target=lambda: (engine.finish_weight_update(), finish_done.set())
    )
    finish_thread.start()
    assert not finish_done.wait(timeout=0.05)

    entry.release_update.set()
    update_thread.join(timeout=1)
    finish_thread.join(timeout=1)

    assert finish_done.is_set()
    assert entry.events == ["begin", ("update", {"weight": 1}), "finish"]


def test_failed_finish_keeps_version_and_poison_engine():
    engine = _engine(_Entry(fail_finish=True))

    engine.begin_weight_update()
    engine.update_weights({"weight": 1})
    with pytest.raises(RuntimeError, match="strict update failed"):
        engine.finish_weight_update(version=7)

    assert engine.version == 0
    with pytest.raises(RuntimeError, match="partially applied"):
        engine.step(1)


def test_failed_update_poison_engine_after_abort():
    engine = _engine(_Entry(fail_update=True))

    engine.begin_weight_update()
    with pytest.raises(RuntimeError, match="partial update failed"):
        engine.update_weights({"weight": 1})
    engine.abort_weight_update()

    assert engine.version == 0
    with pytest.raises(RuntimeError, match="partially applied"):
        engine.step(1)


def test_failed_bucket_cannot_commit_even_if_caller_forgets_abort():
    entry = _Entry(fail_update=True)
    engine = _engine(entry)
    engine.begin_weight_update()
    with pytest.raises(RuntimeError, match="partial update failed"):
        engine.update_weights({"weight": 1})
    with pytest.raises(RuntimeError, match="No weight update"):
        engine.finish_weight_update(version=9)
    assert entry.events[-1] == "abort"
    assert not engine._model_lock.locked()
    assert engine.version == 0
    with pytest.raises(RuntimeError, match="partially applied"):
        engine.rollout_step(None)


def test_versioned_entry_acknowledges_under_model_lock():
    entry = _Entry()
    engine = _engine(entry)

    def finish(version):
        assert engine._model_lock.locked()
        assert engine.version < version
        return {"version": version}

    entry.finish_versioned_weight_update = finish
    for requested, expected in [(4, 4), (None, 5)]:
        engine.begin_weight_update()
        engine.update_weights({"weight": 1})
        assert engine.finish_weight_update(requested) == {"version": expected}
        assert engine.version == expected


def test_abort_failure_still_poison_engine_and_release_session():
    engine = _engine(_Entry(fail_abort=True))

    engine.begin_weight_update()
    engine.update_weights({"weight": 1})
    with pytest.raises(RuntimeError, match="abort failed"):
        engine.abort_weight_update()

    with pytest.raises(RuntimeError, match="partially applied"):
        engine.step(1)
    assert engine._model_lock.acquire(blocking=False)


def test_close_serializes_with_weight_update_start(monkeypatch):
    monkeypatch.setattr("phyai.engine.reset_kernel_selector", lambda: None)
    monkeypatch.setattr("phyai.engine.release_global_fi_workspaces", lambda: None)
    entry = _BlockingBeginEntry()
    engine = _engine(entry)

    begin_thread = threading.Thread(target=engine.begin_weight_update)
    begin_thread.start()
    assert entry.begin_started.wait(timeout=1)

    close_done = threading.Event()
    close_thread = threading.Thread(target=lambda: (engine.close(), close_done.set()))
    close_thread.start()
    assert not close_done.wait(timeout=0.05)

    entry.release_begin.set()
    begin_thread.join(timeout=1)
    close_thread.join(timeout=1)

    assert close_done.is_set()
    assert entry.events == ["begin", "abort", "close"]
    with pytest.raises(EngineUnavailableError, match="closed EngineCore"):
        engine.begin_weight_update()
