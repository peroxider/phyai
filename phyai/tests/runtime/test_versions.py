"""Runtime software stack snapshots used by benchmark and check reports."""

import sys
import types

import torch

from phyai.runtime import runtime_versions


def test_runtime_versions_cpu_targets_only_report_torch():
    assert runtime_versions("cpu") == {"torch": str(torch.__version__)}
    assert runtime_versions(torch.device("cpu")) == {"torch": str(torch.__version__)}


def test_runtime_versions_npu_without_torch_npu(monkeypatch):
    for name in list(sys.modules):
        if name.startswith("torch_npu."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    # A None entry blocks import even when torch_npu is installed.
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    versions = runtime_versions("npu:0")
    assert versions == {
        "torch": str(torch.__version__),
        "torch_npu": None,
        "CANN": None,
        "HCCL": None,
        "DRIVER": None,
        "OPP": None,
    }


def test_runtime_versions_npu_reports_components_and_missing_queries(monkeypatch):
    package = types.ModuleType("torch_npu")
    package.__version__ = "2.11.0"
    package.__path__ = []
    npu = types.ModuleType("torch_npu.npu")
    npu.__path__ = []
    utils = types.ModuleType("torch_npu.npu.utils")

    def get_cann_version(component):
        if component == "HCCL":
            raise RuntimeError("query unavailable")
        return {"CANN": "8.0.RC1", "DRIVER": None, "OPP": "1.0"}[component]

    utils.get_cann_version = get_cann_version
    monkeypatch.setitem(sys.modules, "torch_npu", package)
    monkeypatch.setitem(sys.modules, "torch_npu.npu", npu)
    monkeypatch.setitem(sys.modules, "torch_npu.npu.utils", utils)

    versions = runtime_versions("npu:0")
    assert versions == {
        "torch": str(torch.__version__),
        "torch_npu": "2.11.0",
        "CANN": "8.0.RC1",
        "HCCL": None,
        "DRIVER": None,
        "OPP": "1.0",
    }


def test_cosmos3_execution_receipt_caches_runtime_versions(monkeypatch):
    import phyai.models.cosmos3.model_runner_cosmos3 as runner_module

    calls = []

    def fake_versions(device):
        calls.append(str(device))
        return {"torch": "test"}

    monkeypatch.setattr(runner_module, "runtime_versions", fake_versions)
    transformer = types.SimpleNamespace(
        tp_size=1,
        cp_size=1,
        sequence_parallel=False,
    )
    runner = runner_module.Cosmos3T2VRunner(transformer, device="cpu")
    first = runner.execution_receipt(1)
    second = runner.execution_receipt(2)
    assert first["runtime_versions"] == {"torch": "test"}
    assert second["runtime_versions"] == {"torch": "test"}
    assert calls == ["cpu"]
