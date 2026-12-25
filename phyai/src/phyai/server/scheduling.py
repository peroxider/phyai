"""Opt-in request admission, microbatching and expiry across replica executors."""

from __future__ import annotations

import math
import threading
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass
from time import monotonic
from typing import Any, Hashable, Protocol, Sequence

from phyai.server.executor import ReplicaExecutor
from phyai.server.lifecycle import EngineUnavailableError, scheduled_dispatch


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


class ScheduledFuture(Future):
    """A scheduled request has no assignment until a replica takes it."""

    _dispatch: DispatchInfo | None = None

    @property
    def dispatch(self) -> DispatchInfo | None:
        return self._dispatch


@dataclass(frozen=True)
class SchedulingConfig:
    max_batch_size: int = 1
    batch_wait_s: float = 0.0
    max_pending: int = 128
    # Leave room for deadline requests even when offline producers saturate the queue.
    reserved_deadline_slots: int = 0
    # When set, separate deadline traffic from non-preemptible offline steps.
    deadline_replicas: tuple[int, ...] = ()

    def __post_init__(self):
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
    replica_id: int | None
    arrival: float
    future: ScheduledFuture

    def deliver(self, value=None, *, error=None):
        try:
            if monotonic() >= self.deadline:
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
        self._condition = threading.Condition()
        self._pending: list[_Work] = []
        self._active: set[_Work] = set()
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
        replica_id: int | None = None,
    ) -> ScheduledFuture:
        future = ScheduledFuture()
        try:
            if type(priority) is not int or (
                deadline is not None and not math.isfinite(deadline)
            ):
                raise ValueError("Expected integer priority and finite deadline")
            if replica_id is not None:
                if type(replica_id) is not int or replica_id not in self._replica_ids:
                    raise ValueError(f"Unknown replica {replica_id}")
                if self._deadline_ids and (replica_id in self._deadline_ids) != (
                    deadline is not None
                ):
                    raise ValueError("Replica affinity conflicts with deadline routing")
            if deadline is not None and deadline <= monotonic():
                raise TimeoutError("Inference deadline expired")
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
                replica_id,
                monotonic(),
                future,
            )
            with self._condition:
                if self._closed:
                    raise EngineUnavailableError("Request scheduler closed")
                if len(self._pending) >= self.config.max_pending:
                    raise EngineUnavailableError("Request queue full")
                if deadline is None and self.config.reserved_deadline_slots:
                    offline_limit = (
                        self.config.max_pending - self.config.reserved_deadline_slots
                    )
                    if (
                        sum(math.isinf(w.deadline) for w in self._pending)
                        >= offline_limit
                    ):
                        raise EngineUnavailableError("Offline request queue full")
                self._pending.append(work)
                future.add_done_callback(self._notify)
                self._condition.notify_all()
        except Exception as error:
            future.set_exception(error)
        return future

    def _notify(self, future: Future):
        with self._condition:
            if future.cancelled():
                self._pending[:] = [w for w in self._pending if w.future is not future]
                future.set_running_or_notify_cancel()
            self._condition.notify_all()

    def _expire(self):
        while True:
            with self._condition:
                outstanding = [
                    w
                    for w in (*self._pending, *self._active)
                    if math.isfinite(w.deadline) and not w.future.done()
                ]
                if self._closed and not outstanding:
                    return
                now = monotonic()
                expired = [w for w in outstanding if w.deadline <= now]
                if not expired:
                    wake = min((w.deadline for w in outstanding), default=math.inf)
                    self._condition.wait(
                        None
                        if math.isinf(wake)
                        else min(wake - now, threading.TIMEOUT_MAX)
                    )
                    continue
                self._pending[:] = [w for w in self._pending if w.deadline > now]
            for work in expired:
                work.deliver()
            # The next wait can be unbounded. Release the last expired payload.
            del work

    def _take(self, executor: ReplicaExecutor) -> list[_Work]:
        deadline_only = executor.replica_id in self._deadline_ids
        peers = [
            other
            for other in self.executors
            if (other.replica_id in self._deadline_ids) == deadline_only
        ]
        with self._condition:
            while not self._closed:
                now = monotonic()
                candidates = [
                    w
                    for w in self._pending
                    if w.replica_id in (None, executor.replica_id)
                    and (
                        not self._deadline_ids
                        or math.isfinite(w.deadline) == deadline_only
                    )
                    and not w.future.done()
                    and w.deadline > now
                ]
                if not executor.healthy and any(e.healthy for e in peers):
                    candidates = [w for w in candidates if w.replica_id is not None]
                if not candidates:
                    self._condition.wait()
                    continue
                first = min(candidates, key=lambda w: (-w.priority, w.deadline))
                batch = [first]
                if (
                    executor.healthy
                    and first.key is not None
                    and math.isinf(first.deadline)
                ):
                    batch = [
                        w
                        for w in candidates
                        if w.key == first.key
                        and w.priority == first.priority
                        and math.isinf(w.deadline)
                    ][: self.config.max_batch_size]
                    delay = first.arrival + self.config.batch_wait_s - now
                    if len(batch) < self.config.max_batch_size and delay > 0:
                        del first, batch, candidates
                        self._condition.wait(min(delay, threading.TIMEOUT_MAX))
                        continue
                taken = monotonic()
                for work in batch:
                    work.future._dispatch = DispatchInfo(
                        executor.replica_id, len(batch), taken - work.arrival
                    )
                self._active.update(batch)
                self._pending[:] = [w for w in self._pending if w not in self._active]
                return batch
        return []

    def _execute(self, executor: ReplicaExecutor, batch: list[_Work]) -> None:
        if not executor.healthy:
            raise EngineUnavailableError(f"Replica {executor.replica_id} unavailable")
        if len(batch) == 1:
            work = batch[0]
            if work.future.done() or monotonic() >= work.deadline:
                work.deliver()
                return
            with scheduled_dispatch(
                lambda: not work.future.done() and monotonic() < work.deadline
            ):
                results = [executor.step(work.request)]
        else:
            assert self.adapter is not None
            merged = self.adapter.merge([w.request for w in batch])
            with scheduled_dispatch(lambda: any(not w.future.done() for w in batch)):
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
            finally:
                with self._condition:
                    self._active.difference_update(batch)
                    self._condition.notify_all()
                del batch

    def close(self):
        with self._condition:
            self._closed = True
            pending, self._pending = self._pending, []
            self._condition.notify_all()
        for work in pending:
            work.future.cancel()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join()
