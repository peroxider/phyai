"""Eager collective wrappers bypass custom-op dispatch without changing graphs."""

from __future__ import annotations

from types import SimpleNamespace

import torch

import phyai.parallel.ops as ops
from phyai.parallel.state import graph_capture


class _FakeCustomOp:
    def __init__(self, result, calls, name):
        self.result = result
        self.calls = calls
        self.name = name

    def default(self, *args):
        self.calls.append((self.name, args))
        return self.result


def _fake_ops(calls):
    return SimpleNamespace(
        phyai=SimpleNamespace(
            all_reduce=_FakeCustomOp("op-ar", calls, "ar"),
            all_gather=_FakeCustomOp("op-ag", calls, "ag"),
            reduce_scatter=_FakeCustomOp("op-rs", calls, "rs"),
        )
    )


def test_eager_wrappers_call_implementations_directly(monkeypatch):
    calls = []
    implementations = {
        "all_reduce": lambda *args: "impl-ar",
        "all_gather": lambda *args: "impl-ag",
        "reduce_scatter": lambda *args: "impl-rs",
    }
    for name, impl in implementations.items():
        monkeypatch.setattr(ops, f"_{name}_impl", impl)
    monkeypatch.setattr(ops.torch, "ops", _fake_ops(calls))
    x = torch.ones(2)

    assert ops.all_reduce(x, group="world") == "impl-ar"
    assert ops.all_gather(x, group="world", dim=-1) == "impl-ag"
    assert ops.reduce_scatter(x, group="world", dim=0) == "impl-rs"
    assert calls == []


def test_graph_capture_keeps_custom_op_dispatch(monkeypatch):
    calls = []
    for name in ("all_reduce", "all_gather", "reduce_scatter"):
        monkeypatch.setattr(
            ops, f"_{name}_impl", lambda *args: (_ for _ in ()).throw(AssertionError())
        )
    monkeypatch.setattr(ops.torch, "ops", _fake_ops(calls))
    x = torch.ones(2)

    with graph_capture():
        assert ops.all_reduce(x, group="world") == "op-ar"
        assert ops.all_gather(x, group="world", dim=-1) == "op-ag"
        assert ops.reduce_scatter(x, group="world", dim=0) == "op-rs"
    assert [name for name, _ in calls] == ["ar", "ag", "rs"]
