"""FP32 GEMM reference selection and accumulation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from phyai.kernel.bootstrap import resolve_policy
from phyai.kernel.config import KernelConfig
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery


def _selector() -> Selector:
    catalog = build_catalog()
    return Selector(catalog, resolve_policy(KernelConfig(), catalog), device="cpu")


def _query(output: str) -> KernelQuery:
    return KernelQuery.build(
        "gemm",
        role="replicated",
        dtype={"input": "fp32", "weight": "fp32", "output": output},
        quant={"format": "bf16", "layout": None},
        attrs={"bias": True},
    )


@pytest.mark.parametrize("output", ["fp32", "bf16"])
def test_fp32_gemm_row_is_selected(output):
    selection = _selector().select(_query(output))
    assert selection.kernel_id == "torch.gemm.fp32"


@pytest.mark.parametrize("output", ["fp32", "bf16"])
def test_fp32_gemm_row_computes_in_fp32_then_casts(output):
    selection = _selector().select(_query(output))
    layer = SimpleNamespace(
        weight=torch.randn(4, 3, dtype=torch.float32),
        bias=torch.randn(4, dtype=torch.float32),
    )
    x = torch.randn(2, 3, dtype=torch.float32)
    expected = F.linear(x, layer.weight, layer.bias)
    if output == "bf16":
        expected = expected.to(torch.bfloat16)
    actual = selection.execute(layer, x, layer.bias)
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected)
