"""Rank-local consumption of policy pairs published by an external coordinator."""

from dataclasses import dataclass


def _index(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class PolicyPair:
    """A coordinator publication. Advance revision even on rollback or reset."""

    revision: int
    high_version: int
    low_version: int

    def __post_init__(self):
        _index("revision", self.revision)
        _index("high_version", self.high_version)
        _index("low_version", self.low_version)


@dataclass(frozen=True)
class PolicyCommand:
    """Command identity is (revision, group, sequence), ordered within each group."""

    pair: PolicyPair
    group: int
    sequence: int
    trajectory_id: str
    subgoal_id: str

    def __post_init__(self):
        if not isinstance(self.pair, PolicyPair):
            raise TypeError("Expected a PolicyPair")
        _index("group", self.group)
        _index("sequence", self.sequence)
        for value in (self.trajectory_id, self.subgoal_id):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Trajectory and subgoal IDs are required")


class PolicyPairGate:
    """Access under EngineCore's model lock. No publication authority or durable state.

    The coordinator must route a group consistently, drain all ranks before a
    publication, and fence stale work with a fresh revision after restart/reset.
    """

    def __init__(self):
        self._pair: PolicyPair | None = None
        self._last: dict[int, int] = {}

    def accept(self, pair: PolicyPair, loaded_version: int) -> None:
        if not isinstance(pair, PolicyPair):
            raise TypeError("Expected a PolicyPair")
        if pair.low_version != loaded_version:
            raise RuntimeError("Published policy does not match local weights")
        if self._pair == pair:
            return
        if self._pair is not None and pair.revision <= self._pair.revision:
            raise RuntimeError("Stale or conflicting policy publication")
        self._pair = pair
        self._last.clear()

    def validate(self, command: PolicyCommand, loaded_version: int) -> None:
        """Check readiness without consuming a sequence before rank agreement."""
        if (
            not isinstance(command, PolicyCommand)
            or command.pair != self._pair
            or command.pair.low_version != loaded_version
        ):
            raise RuntimeError("Command requires an active committed policy pair")
        if self._last.get(command.group, -1) >= command.sequence:
            raise RuntimeError("Duplicate or out-of-order policy command")

    def claim(self, command: PolicyCommand, loaded_version: int) -> None:
        self.validate(command, loaded_version)
        # Keep the fence even if inference fails or the caller times out.
        self._last[command.group] = command.sequence
