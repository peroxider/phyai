from dataclasses import replace

import pytest

from phyai.runtime import PolicyCommand, PolicyPair
from phyai.runtime.policy_pair import PolicyPairGate


def test_publication_fences():
    gate = PolicyPairGate()
    pair = PolicyPair(5, 3, 2)
    cmd = PolicyCommand(pair, 0, 0, "episode", "goal")
    with pytest.raises(RuntimeError):
        gate.claim(cmd, 2)
    with pytest.raises(RuntimeError):
        gate.accept(pair, 1)
    gate.accept(pair, 2)
    gate.claim(cmd, 2)
    gate.accept(pair, 2)
    with pytest.raises(RuntimeError):
        gate.claim(cmd, 2)
    for stale in [replace(pair, revision=4), replace(pair, high_version=6)]:
        with pytest.raises(RuntimeError):
            gate.accept(stale, 2)
    with pytest.raises(RuntimeError):
        gate.claim(replace(cmd, sequence=1), 3)
    reset = replace(pair, revision=6)
    gate.accept(reset, 2)
    with pytest.raises(RuntimeError):
        gate.claim(replace(cmd, sequence=1), 2)
    gate.claim(replace(cmd, pair=reset), 2)


@pytest.mark.parametrize("bad", [-1, True, 0.1, None])
def test_invalid_version(bad):
    with pytest.raises(ValueError):
        PolicyPair(0, bad, 0)


@pytest.mark.parametrize("field", ["trajectory_id", "subgoal_id"])
def test_missing_link(field):
    cmd = PolicyCommand(PolicyPair(0, 0, 0), 0, 0, "e", "s")
    with pytest.raises(ValueError):
        replace(cmd, **{field: " "})
