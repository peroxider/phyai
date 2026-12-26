"""Opt-in request admission, microbatching and expiry across replica executors."""

from __future__ import annotations

import math
import threading
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass
from itertools import chain
from time import monotonic
from typing import Any, Hashable, Protocol, Sequence

from phyai.server.executor import ReplicaExecutor
from phyai.server.lifecycle import EngineUnavailableError, scheduled_dispatch


class InsufficientBudgetError(TimeoutError):
    """The request cannot start with the requested execution time remaining."""


class BatchAdapter(Protocol):
    def key(self, request: Any) -> Hashable | None: ...
    def merge(self, requests: list[Any]) -> Any: ...
    def split(self, result: Any, count: int) -> list[Any]: ...


@dataclass(frozen=True)
class DispatchInfo:
    """Scheduler assignment, including any wait to form a compatible batch."""

    replica_id: int
    batch_size: int
    queue_s: float
    assigned_at: float | None = None


class ScheduledFuture(Future):
    """A scheduled request has no assignment until a replica takes it."""

    _dispatch: DispatchInfo | None = None
    _started_at: float | None = None

    @property
    def dispatch(self) -> DispatchInfo | None:
        return self._dispatch

    @property
    def started_at(self) -> float | None:
        """Parent monotonic time at the final inference or rank fan-out check."""
        return self._started_at


@dataclass(frozen=True)
class SchedulingConfig:
    max_batch_size: int = 1
    batch_wait_s: float = 0.0
    max_pending: int = 128
    # Leave room for deadline requests even when offline producers saturate the queue.
    reserved_deadline_slots: int = 0
    # When set, separate deadline traffic from non-preemptible offline steps.
    deadline_replicas: tuple[int, ...] = ()
    # Let a full offline batch run while the oldest shape is still filling.
    prefer_full_batches: bool = False

    def __post_init__(self):
        if type(self.prefer_full_batches) is not bool:
            raise ValueError("prefer_full_batches must be a bool")
        if any(
            type(n) is not int or n < 1 for n in (self.max_batch_size, self.max_pending)
        ):
            raise ValueError("Batch size and queue capacity must be positive integers")
        if not math.isfinite(self.batch_wait_s) or self.batch_wait_s < 0:
            raise ValueError("Batch wait must be finite and nonnegative")
        if type(self.reserved_deadline_slots) is not int or not (
            0 <= self.reserved_deadline_slots < self.max_pending
        ):
            raise ValueError("Reserved deadline slots must be in [0, max_pending)")
        ids = self.deadline_replicas
        if (
            not isinstance(ids, tuple)
            or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Deadline replicas must be a tuple of unique replica IDs")


@dataclass(eq=False)
class _Work:
    request: Any
    key: Hashable | None
    priority: int
    deadline: float
    expires_at: float
    replica_id: int | None
    arrival: float
    future: ScheduledFuture

    def deliver(self, value=None, *, error=None):
        try:
            if self.expires_at < self.deadline and monotonic() >= self.expires_at:
                self.future.set_exception(
                    InsufficientBudgetError(
                        "Execution budget exhausted before dispatch"
                    )
                )
            elif monotonic() >= self.deadline:
                self.future.set_exception(TimeoutError("Inference deadline expired"))
            elif error is not None:
                self.future.set_exception(error)
            else:
                self.future.set_result(value)
        except InvalidStateError:
            # Expiry or cancellation won the race with a running batch.
            pass


class RequestScheduler:
    """One worker per replica. Deadlines use absolute monotonic seconds.

    Larger priorities run first. Cancelling an in-flight request discards its
    result without interrupting a collective shared with other batch members.
    """

    def __init__(
        self,
        executors: Sequence[ReplicaExecutor],
        config: SchedulingConfig,
        adapter: BatchAdapter | None,
    ):
        self.config = config
        self.adapter = adapter
        self.executors = tuple(executors)
        if not self.executors:
            raise ValueError("Scheduling requires at least one executor")
        self._replica_ids = frozenset(e.replica_id for e in self.executors)
        self._deadline_ids = frozenset(config.deadline_replicas)
        if self._deadline_ids and not self._deadline_ids < self._replica_ids:
            raise ValueError(
                "Deadline replicas must be a proper subset of the replicas"
            )
        # Capacity is global. Workers only wake for their own traffic class
        # when deadline replicas are isolated.
        self._lock = threading.RLock()
        self._offline_ready = threading.Condition(self._lock)
        self._online_ready = (
            threading.Condition(self._lock)
            if self._deadline_ids
            else self._offline_ready
        )
        self._timer = threading.Condition(self._lock)
        # The dispatch check runs under an executor lock. Taking _lock
        # there would invert the lock order used by _take to inspect health.
        self._start_lock = threading.Lock()
        self._offline: dict[Future, _Work] = {}
        self._online: dict[Future, _Work] = {}
        self._deadlines: dict[Future, _Work] = {}
        # A lower bound. Cancellation and dispatch can only move expiry later.
        self._next_expiry = math.inf
        self._closed = False
        self._threads = [
            threading.Thread(
                target=self._run,
                args=(executor,),
                daemon=True,
                name=f"phyai-replica-{executor.replica_id}",
            )
            for executor in self.executors
        ]
        self._threads.append(
            threading.Thread(target=self._expire, daemon=True, name="phyai-deadlines")
        )
        for thread in self._threads:
            thread.start()

    def submit(
        self,
        request: Any,
        *,
        priority: int = 0,
        deadline: float | None = None,
        min_execution_s: float = 0.0,
        replica_id: int | None = None,
    ) -> ScheduledFuture:
        future = ScheduledFuture()
        try:
            if type(priority) is not int or (
                deadline is not None and not math.isfinite(deadline)
            ):
                raise ValueError("Expected integer priority and finite deadline")
            if (
                type(min_execution_s) not in (float, int)
                or not math.isfinite(min_execution_s)
                or min_execution_s < 0
                or (min_execution_s and deadline is None)
            ):
                raise ValueError(
                    "Expected a nonnegative finite execution budget and a deadline for positive budgets"
                )
            if replica_id is not None:
                if type(replica_id) is not int or replica_id not in self._replica_ids:
                    raise ValueError(f"Unknown replica {replica_id}")
                if self._deadline_ids and (replica_id in self._deadline_ids) != (
                    deadline is not None
                ):
                    raise ValueError("Replica affinity conflicts with deadline routing")
            start_by = math.inf if deadline is None else deadline - min_execution_s
            key = None
            if (
                deadline is None
                and self.adapter is not None
                and self.config.max_batch_size > 1
            ):
                key = self.adapter.key(request)
            work = _Work(
                request,
                key,
                priority,
                math.inf if deadline is None else deadline,
                start_by,
                replica_id,
                monotonic(),
                future,
            )
            with self._lock:
                if deadline is not None:
                    now = monotonic()
                    if deadline <= now:
                        raise TimeoutError("Inference deadline expired")
                    if start_by <= now:
                        raise InsufficientBudgetError(
                            "Execution budget exhausted before admission"
                        )
                if self._closed:
                    raise EngineUnavailableError("Request scheduler closed")
                if len(self._offline) + len(self._online) >= self.config.max_pending:
                    raise EngineUnavailableError("Request queue full")
                if deadline is None:
                    if (
                        len(self._offline)
                        >= self.config.max_pending - self.config.reserved_deadline_slots
                    ):
                        raise EngineUnavailableError("Offline request queue full")
                    self._offline[future] = work
                    future.add_done_callback(self._offline_done)
                    self._offline_ready.notify_all()
                else:
                    self._online[future] = work
                    self._deadlines[future] = work
                    future.add_done_callback(self._online_done)
                    self._online_ready.notify_all()
                    if start_by < self._next_expiry:
                        self._next_expiry = start_by
                        self._timer.notify()
        except Exception as error:
            future.set_exception(error)
        return future

    def _offline_done(self, future: Future):
        if future.cancelled():
            with self._lock:
                if self._offline.pop(future, None) is not None:
                    self._offline_ready.notify_all()
                future.set_running_or_notify_cancel()

    def _online_done(self, future: Future):
        with self._lock:
            self._deadlines.pop(future, None)
            if self._closed and not self._deadlines:
                self._timer.notify()
            if future.cancelled():
                if self._online.pop(future, None) is not None:
                    self._online_ready.notify_all()
                future.set_running_or_notify_cancel()

    def _expire(self):
        # Drop all references to request payloads before the next timer wait.
        while self._expire_once():
            pass

    def _expire_once(self) -> bool:
        with self._timer:
            if self._closed and not self._deadlines:
                return False
            now = monotonic()
            wake = self._next_expiry
            if wake > now:
                self._timer.wait(
                    None if math.isinf(wake) else min(wake - now, threading.TIMEOUT_MAX)
                )
                return True
            expired = []
            self._next_expiry = math.inf
            with self._start_lock:
                for work in self._deadlines.values():
                    if work.expires_at <= now:
                        expired.append(work)
                    elif work.expires_at < self._next_expiry:
                        self._next_expiry = work.expires_at
            for work in expired:
                self._online.pop(work.future, None)
                del self._deadlines[work.future]
        for work in expired:
            work.deliver()
        return True

    def _full_batch(self, candidates: list[_Work], priority: int) -> list[_Work]:
        """Pick the oldest full group at this priority, preserving row order."""
        limit = self.config.max_batch_size
        if not self.config.prefer_full_batches or len(candidates) <= limit:
            return []
        groups: dict[Hashable, list[_Work]] = {}
        for work in candidates:
            if (
                work.priority != priority
                or work.key is None
                or not math.isinf(work.deadline)
            ):
                continue
            try:
                group = groups.setdefault(work.key, [])
            except TypeError:
                # Legacy adapters may provide equality-only keys.
                continue
            if len(group) < limit:
                group.append(work)
        return next((group for group in groups.values() if len(group) == limit), [])

    def _take(self, executor: ReplicaExecutor) -> list[_Work]:
        deadline_only = executor.replica_id in self._deadline_ids
        peers = [
            other
            for other in self.executors
            if (other.replica_id in self._deadline_ids) == deadline_only
        ]
        ready = self._online_ready if deadline_only else self._offline_ready
        queues = (self._online, self._offline)
        if self._deadline_ids:
            queues = (self._online,) if deadline_only else (self._offline,)
        with ready:
            while not self._closed:
                now = monotonic()
                candidates = [
                    w
                    for queue in queues
                    for w in queue.values()
                    if w.replica_id in (None, executor.replica_id)
                    and not w.future.done()
                    and w.expires_at > now
                ]
                healthy = bool(candidates) and executor.healthy
                if candidates and not healthy and any(e.healthy for e in peers):
                    candidates = [w for w in candidates if w.replica_id is not None]
                if not candidates:
                    ready.wait()
                    continue
                first = min(
                    candidates, key=lambda w: (-w.priority, w.expires_at, w.deadline)
                )
                batch = [first]
                if healthy and first.key is not None and math.isinf(first.deadline):
                    batch = [
                        w
                        for w in candidates
                        if w.key == first.key
                        and w.priority == first.priority
                        and math.isinf(w.deadline)
                    ][: self.config.max_batch_size]
                    delay = first.arrival + self.config.batch_wait_s - now
                    if len(batch) < self.config.max_batch_size and delay > 0:
                        batch = self._full_batch(candidates, first.priority)
                        if not batch:
                            del first, batch, candidates
                            ready.wait(min(delay, threading.TIMEOUT_MAX))
                            continue
                taken = monotonic()
                for work in batch:
                    work.future._dispatch = DispatchInfo(
                        executor.replica_id, len(batch), taken - work.arrival, taken
                    )
                    queue = self._offline if math.isinf(work.deadline) else self._online
                    del queue[work.future]
                return batch
        return []

    def _start(self, work: _Work) -> bool:
        if work.expires_at == work.deadline:
            now = monotonic()
            if work.future.done() or now >= work.deadline:
                return False
            work.future._started_at = now
            return True
        with self._start_lock:
            now = monotonic()
            if work.future.done() or now >= work.expires_at:
                return False
            # Once admitted at the model or rank fan-out boundary, allow the
            # full remaining time. The expiry thread may wake early and recheck.
            work.expires_at = work.deadline
            work.future._started_at = now
            return True

    @staticmethod
    def _start_batch(batch: list[_Work]) -> bool:
        now = monotonic()
        ready = False
        for work in batch:
            if not work.future.done():
                work.future._started_at = now
                ready = True
        return ready

    def _execute(self, executor: ReplicaExecutor, batch: list[_Work]) -> None:
        if not executor.healthy:
            raise EngineUnavailableError(f"Replica {executor.replica_id} unavailable")
        if len(batch) == 1:
            work = batch[0]
            if work.future.done() or monotonic() >= work.expires_at:
                work.deliver()
                return
            with scheduled_dispatch(lambda: self._start(work)):
                results = [executor.step(work.request)]
        else:
            assert self.adapter is not None
            merged = self.adapter.merge([w.request for w in batch])
            with scheduled_dispatch(lambda: self._start_batch(batch)):
                output = executor.step(merged)
            results = self.adapter.split(output, len(batch))
            if len(results) != len(batch):
                raise RuntimeError("Batch result count mismatch")
        for work, result in zip(batch, results, strict=True):
            work.deliver(result)

    def _run(self, executor: ReplicaExecutor):
        while batch := self._take(executor):
            try:
                self._execute(executor, batch)
            except BaseException as error:
                for work in batch:
                    work.deliver(error=error)
                del work
                # A failed replica may change which peers can take queued work.
                with self._lock:
                    if self._offline:
                        self._offline_ready.notify_all()
                    if self._online:
                        self._online_ready.notify_all()
            finally:
                del batch

    def close(self):
        with self._lock:
            self._closed = True
            pending = list(chain(self._online.values(), self._offline.values()))
            self._offline.clear()
            self._online.clear()
            self._offline_ready.notify_all()
            self._online_ready.notify_all()
            self._timer.notify()
        for work in pending:
            work.future.cancel()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join()
