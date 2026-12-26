"""Ascend selector and adapter contracts, runnable without CANN."""

import sys
from types import SimpleNamespace

import pytest
import torch

from phyai.kernel.bootstrap import kernel_selector_scope
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.nocache.base import AttnCtx, AttnMetadata
from phyai.layers.layer_norm import RMSNorm
from phyai.layers.rotary_embedding import (
    apply_rope,
    apply_rope_precomputed,
    apply_rope_precomputed_k,
    gather_cos_sin,
)


def _attention_query(*, shape=None, attrs=None, dtype=None):
    return KernelQuery.build(
        "attention",
        shape=dict(tokens=32, kv_tokens=49, heads=8, kv_heads=2, head_dim=128)
        | (shape or {}),
        dtype=dict(input="bf16", key="bf16", value="bf16") | (dtype or {}),
        attrs=dict(
            layout="padded",
            causal=False,
            mask_kind=None,
            has_attn_bias=False,
            sliding_window=None,
            logits_soft_cap=None,
        )
        | (attrs or {}),
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(shape={"head_dim": 16}),
        dict(shape={"tokens": 0}),
        dict(attrs={"causal": True}),
        dict(attrs={"layout": "ragged"}),
        dict(attrs={"mask_kind": "lengths"}),
        dict(attrs={"masked": True}),
        dict(attrs={"has_attn_bias": True}),
        dict(attrs={"sliding_window": 128}),
        dict(attrs={"logits_soft_cap": 20}),
        dict(dtype={"key": "fp16"}),
        dict(dtype={"input": "fp32", "key": "fp32", "value": "fp32"}),
    ],
)
def test_ascend_attention_excludes_unsupported_queries(monkeypatch, changes):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=object),
    )
    selector = Selector(build_catalog(), device="ascend:ascend910b")
    assert selector.explain(_attention_query(**changes)).selected != "ascend.attention"


def test_ascend_attention_requires_own_capability(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=object))
    assert (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(_attention_query())
        .selected
        == "sdpa.attention"
    )
    # The training-only fusion operator must not satisfy the inference row.
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=object)
    )
    assert (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(_attention_query())
        .selected
        == "sdpa.attention"
    )
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=object),
    )
    assert (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(_attention_query())
        .selected
        == "ascend.attention"
    )
    assert (
        Selector(build_catalog(), device="cpu").explain(_attention_query()).selected
        == "sdpa.attention"
    )


@pytest.mark.parametrize("causal", [True, False])
def test_ascend_attention_gqa_contract(monkeypatch, causal):
    length = 32 if causal else 49
    calls = []

    def inference(
        query,
        key,
        value,
        *,
        atten_mask,
        num_heads,
        scale,
        input_layout,
        num_key_value_heads,
        sparse_mode,
    ):
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        assert (atten_mask is not None) == causal
        calls.append((num_heads, num_key_value_heads, input_layout, scale, sparse_mode))
        mask = None if atten_mask is None else ~atten_mask
        result = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            scale=scale,
            attn_mask=mask,
            enable_gqa=True,
        )
        return result.transpose(1, 2), None

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=inference),
    )
    selector = Selector(build_catalog(), device="ascend:ascend910b")
    selected = selector.select(
        _attention_query(shape={"kv_tokens": length}, attrs={"causal": causal})
    )
    assert selected.kernel_id == "ascend.attention"
    backend = selected.execute()
    assert backend.supports_capture()
    mode, layout = AttnMode.PREFILL, AttnLayout.PADDED_4D
    plan = backend.init_forward_metadata(
        AttnMetadata(mode=mode, layout=layout, batch_size=1, num_query_tokens=32)
    )
    ctx = AttnCtx(backend, plan, mode, layout)
    layer = SimpleNamespace(
        num_heads=8,
        num_kv_heads=2,
        causal=causal,
        scale=0.09,
        sliding_window=None,
        logits_soft_cap=None,
    )
    q = torch.randn(1, 8, 32, 128).bfloat16()
    k, v = torch.randn(2, 1, 2, length, 128).bfloat16()
    out = backend.forward(
        layer, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), ctx
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=causal, scale=0.09, enable_gqa=True
    )
    torch.testing.assert_close(out, expected.transpose(1, 2))
    assert calls == [(8, 2, "BSND", 0.09, 0)]


@pytest.mark.parametrize("causal", [True, False])
def test_ascend_attention_training_uses_differentiable_sdpa(monkeypatch, causal):
    calls = []

    def inference(*args, **kwargs):
        calls.append(True)
        raise AssertionError("inference attention must not run without a backward")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=inference),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _attention_query(
            shape={"tokens": 16, "kv_tokens": 16, "head_dim": 64},
            attrs={"causal": causal},
        )
    )
    assert selected.kernel_id == "ascend.attention"
    backend = selected.execute()
    mode, layout = AttnMode.PREFILL, AttnLayout.PADDED_4D
    plan = backend.init_forward_metadata(
        AttnMetadata(mode=mode, layout=layout, batch_size=1, num_query_tokens=16)
    )
    ctx = AttnCtx(backend, plan, mode, layout)
    layer = SimpleNamespace(
        num_heads=8,
        num_kv_heads=2,
        causal=causal,
        scale=0.09,
        sliding_window=None,
        logits_soft_cap=None,
    )
    q = torch.randn(1, 16, 8, 64, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16, requires_grad=True)
    out = backend.forward(layer, q, k, v, ctx)
    assert not calls
    assert out.requires_grad
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=causal,
        scale=0.09,
        enable_gqa=True,
    ).transpose(1, 2)
    torch.testing.assert_close(out, expected)
    out.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


def test_ascend_attention_selects_long_causal(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=object),
    )
    selection = Selector(build_catalog(), device="ascend:ascend910b").select(
        _attention_query(
            shape={"tokens": 3000, "kv_tokens": 3000},
            attrs={"causal": True},
        )
    )
    assert selection.kernel_id == "ascend.attention"


def test_ascend_attention_long_causal_uses_optimized_mask(monkeypatch):
    calls = []

    def inference(
        query,
        key,
        value,
        *,
        atten_mask,
        num_heads,
        scale,
        input_layout,
        num_key_value_heads,
        sparse_mode,
    ):
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        assert sparse_mode == 3
        assert atten_mask is not None
        assert atten_mask.shape == (1, 1, 2048, 2048)
        assert atten_mask.dtype == torch.bool
        assert torch.equal(
            atten_mask,
            torch.triu(torch.ones_like(atten_mask), diagonal=1),
        )
        calls.append((num_heads, num_key_value_heads, input_layout, scale, sparse_mode))
        result = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            scale=scale,
            is_causal=True,
            enable_gqa=True,
        )
        return result.transpose(1, 2), None

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fused_infer_attention_score=inference),
    )
    length = 2049
    selector = Selector(build_catalog(), device="ascend:ascend910b")
    selected = selector.select(
        _attention_query(
            shape={"tokens": length, "kv_tokens": length},
            attrs={"causal": True},
        )
    )
    assert selected.kernel_id == "ascend.attention"
    backend = selected.execute()
    mode, layout = AttnMode.PREFILL, AttnLayout.PADDED_4D
    plan = backend.init_forward_metadata(
        AttnMetadata(mode=mode, layout=layout, batch_size=1, num_query_tokens=length)
    )
    ctx = AttnCtx(backend, plan, mode, layout)
    layer = SimpleNamespace(
        num_heads=1,
        num_kv_heads=1,
        causal=True,
        scale=0.09,
        sliding_window=None,
        logits_soft_cap=None,
    )
    q = torch.randn(1, 1, length, 64).bfloat16()
    k, v = torch.randn(2, 1, 1, length, 64).bfloat16()
    out = backend.forward(
        layer, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), ctx
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=True,
        scale=0.09,
        enable_gqa=True,
    )
    torch.testing.assert_close(out, expected.transpose(1, 2))
    assert calls == [(1, 1, "BSND", 0.09, 3)]


@pytest.mark.parametrize(
    ("vendor", "available", "variant", "weight", "eligible"),
    [
        ("ascend:ascend910b", True, "standard", "bf16", True),
        ("ascend:ascend910b", True, "gemma", "bf16", False),
        ("ascend:ascend910b", True, "standard", "fp32", False),
        ("ascend:ascend910b", False, "standard", "bf16", False),
        ("nvidia:sm90", True, "standard", "bf16", False),
    ],
)
def test_ascend_rmsnorm_selection(
    monkeypatch, vendor, available, variant, weight, eligible
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if available else None),
    )
    query = KernelQuery.build(
        "rmsnorm",
        dtype={"input": "bf16", "weight": weight},
        shape={"tokens": 8, "hidden": 256},
        attrs={"variant": variant, "rank": 3},
    )
    selected = Selector(build_catalog(), device=vendor).explain(query).selected
    assert selected is not None
    assert (selected == "ascend.rmsnorm") == eligible


def test_ascend_rmsnorm_preserves_layout_and_epsilon(monkeypatch):
    def fused(x, weight, *, epsilon):
        assert x.shape == (6, 32) and x.is_contiguous()
        assert weight.is_contiguous() and epsilon == 1e-5
        return x * weight, None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=fused))
    fn = build_catalog().get("ascend.rmsnorm").prepare(None, {})
    x = torch.randn(2, 3, 32).transpose(0, 1)
    weight = torch.randn(64)[::2]
    torch.testing.assert_close(fn(x, weight, 1e-5), x * weight)


def _activation_query(
    *, activation="silu", gated=True, hidden=512, tokens=32, dtype="bf16"
):
    return KernelQuery.build(
        "activation",
        dtype={"input": dtype},
        shape={"tokens": tokens, "hidden": hidden},
        attrs={"activation": activation, "gated": gated},
    )


def _activation_capabilities(**overrides):
    values = {
        "npu_rms_norm": object,
        "npu_swiglu": object,
        "npu_gelu_mul": object,
        "npu_silu": object,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("activation", "gated", "hidden", "dtype", "missing", "expected"),
    [
        ("silu", True, 512, "bf16", None, "ascend.activation.silu_and_mul"),
        ("silu", True, 512, "fp16", None, "ascend.activation.silu_and_mul"),
        ("silu", True, 512, "fp32", None, "ascend.activation.silu_and_mul"),
        ("silu", True, 513, "bf16", None, "torch.activation.silu_and_mul"),
        (
            "silu",
            True,
            512,
            "bf16",
            "npu_swiglu",
            "torch.activation.silu_and_mul",
        ),
        ("silu", False, 512, "fp32", None, "ascend.activation.silu"),
        ("silu", False, 512, "bf16", None, "torch.activation.silu"),
        ("silu", False, 512, "fp32", "npu_silu", "ascend.activation.silu"),
        ("gelu", True, 512, "bf16", None, "ascend.activation.gelu_and_mul"),
        (
            "gelu_tanh",
            True,
            512,
            "fp16",
            None,
            "ascend.activation.gelu_tanh_and_mul",
        ),
        ("gelu", True, 2048, "bf16", None, "torch.activation.gelu_and_mul"),
        (
            "gelu",
            True,
            512,
            "bf16",
            "npu_gelu_mul",
            "torch.activation.gelu_and_mul",
        ),
    ],
)
def test_ascend_activation_selection(
    monkeypatch, activation, gated, hidden, dtype, missing, expected
):
    capabilities = {
        "npu_rms_norm": object,
        "npu_swiglu": object,
        "npu_gelu_mul": object,
        "npu_silu": object,
    }
    if missing is not None:
        capabilities.pop(missing)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(**capabilities))
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(
            _activation_query(
                activation=activation, gated=gated, hidden=hidden, dtype=dtype
            )
        )
        .selected
    )
    assert selected == expected


def test_ascend_swiglu_execution(monkeypatch):
    def swiglu(value, dim=-1):
        assert dim == -1
        lhs, rhs = value.chunk(2, dim=-1)
        return torch.nn.functional.silu(lhs) * rhs

    monkeypatch.setitem(
        sys.modules, "torch_npu", _activation_capabilities(npu_swiglu=swiglu)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _activation_query()
    )
    assert selected.kernel_id == "ascend.activation.silu_and_mul"
    value = torch.randn(32, 512).bfloat16()
    lhs, rhs = value.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(lhs) * rhs
    torch.testing.assert_close(selected.execute(value), expected)


@pytest.mark.parametrize(
    ("activation", "approximate"),
    (("gelu", "none"), ("gelu_tanh", "tanh")),
)
def test_ascend_gelu_mul_execution(monkeypatch, activation, approximate):
    def gelu_mul(value, *, approximate="none"):
        lhs, rhs = value.chunk(2, dim=-1)
        return torch.nn.functional.gelu(lhs, approximate=approximate) * rhs

    monkeypatch.setitem(
        sys.modules, "torch_npu", _activation_capabilities(npu_gelu_mul=gelu_mul)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _activation_query(activation=activation)
    )
    assert selected.kernel_id == f"ascend.activation.{activation}_and_mul"
    value = torch.randn(32, 512).bfloat16()
    lhs, rhs = value.chunk(2, dim=-1)
    expected = torch.nn.functional.gelu(lhs, approximate=approximate) * rhs
    torch.testing.assert_close(selected.execute(value), expected)


def test_ascend_silu_execution(monkeypatch):
    def silu(value):
        return torch.nn.functional.silu(value)

    monkeypatch.setitem(
        sys.modules, "torch_npu", _activation_capabilities(npu_silu=silu)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _activation_query(gated=False, dtype="fp32")
    )
    assert selected.kernel_id == "ascend.activation.silu"
    value = torch.randn(32, 256)
    torch.testing.assert_close(selected.execute(value), torch.nn.functional.silu(value))


def _layernorm_query(*, bias=False, weight="bf16", dtype="bf16"):
    dtypes = {"input": dtype, "weight": weight}
    if bias:
        dtypes["bias"] = dtype
    return KernelQuery.build(
        "layernorm",
        dtype=dtypes,
        shape={"tokens": 8, "hidden": 256},
        attrs={"bias": bias},
    )


@pytest.mark.parametrize("bias", [False, True])
def test_ascend_layernorm_selection_and_execution(monkeypatch, bias):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=object))
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _layernorm_query(bias=bias)
    )
    assert selected.kernel_id == "ascend.layernorm"
    x = torch.randn(8, 256).bfloat16()
    weight = torch.randn(256).bfloat16()
    bias_tensor = torch.randn(256).bfloat16() if bias else None
    expected = torch.nn.functional.layer_norm(x, (256,), weight, bias_tensor, 1e-5)
    torch.testing.assert_close(selected.execute(x, weight, bias_tensor, 1e-5), expected)


@pytest.mark.parametrize(
    ("variant", "capabilities", "expected"),
    [
        ("gemma", {"npu_gemma_rms_norm": object}, "ascend.rmsnorm"),
        ("gemma", {"npu_rms_norm": object}, "torch.rmsnorm"),
        ("standard", {"npu_gemma_rms_norm": object}, "torch.rmsnorm"),
        ("standard", {"npu_rms_norm": object}, "ascend.rmsnorm"),
    ],
)
def test_ascend_gemma_rmsnorm_capability(monkeypatch, variant, capabilities, expected):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(**capabilities))
    query = KernelQuery.build(
        "rmsnorm",
        dtype={"input": "bf16", "weight": "bf16"},
        shape={"tokens": 8, "hidden": 256},
        attrs={"variant": variant, "rank": 3},
    )
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b").explain(query).selected
    )
    assert selected == expected


def test_ascend_gemma_rmsnorm_execution(monkeypatch):
    def gemma_rms_norm(x, weight, *, epsilon):
        return torch.nn.functional.rms_norm(
            x, (x.shape[-1],), 1.0 + weight, epsilon
        ), None

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object, npu_gemma_rms_norm=gemma_rms_norm),
    )
    query = KernelQuery.build(
        "rmsnorm",
        dtype={"input": "bf16", "weight": "bf16"},
        shape={"tokens": 8, "hidden": 256},
        attrs={"variant": "gemma", "rank": 3},
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(query)
    assert selected.kernel_id == "ascend.rmsnorm"
    x = torch.randn(2, 4, 256).bfloat16()
    weight = torch.randn(256).bfloat16()
    expected = torch.nn.functional.rms_norm(x, (256,), 1.0 + weight, 1e-5)
    result = selected.execute(x, weight, 1e-5)
    assert result.shape == x.shape
    torch.testing.assert_close(result, expected)


def _reference_rmsnorm_add(x, residual, weight, eps):
    residual = residual.clone()
    residual.add_(x)
    promoted = residual.float()
    normalized = (
        promoted
        * torch.rsqrt(promoted.square().mean(dim=-1, keepdim=True) + eps)
        * weight.float()
    ).to(x.dtype)
    return normalized, residual


def _fake_add_rmsnorm_v2_functional(x1, x2, gamma, *, epsilon):
    summed = x1 + x2
    promoted = summed.float()
    rstd = torch.rsqrt(promoted.square().mean(dim=-1, keepdim=True) + epsilon)
    normalized = (promoted * rstd * gamma.float()).to(x1.dtype)
    return rstd, normalized, summed


def _fake_rmsnorm_backward(dy, x, gamma, rstd):
    promoted = x.float()
    grad = dy.float() * gamma.float()
    rstd = rstd.float()
    dx = grad * rstd - (
        rstd.pow(3)
        * promoted
        * (grad * promoted).sum(dim=-1, keepdim=True)
        / x.shape[-1]
    )
    dgamma = (dy.float() * promoted * rstd).sum(dim=tuple(range(x.dim() - 1)))
    return dx.to(x.dtype), dgamma


def _check_rmsnorm_add_gradients(selected, x, residual, weight, eps=1e-5):
    x_ref = x.detach().clone().requires_grad_(True)
    residual_ref = residual.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    out, res = selected.execute(x, residual, weight, eps)
    expected_out, expected_res = _reference_rmsnorm_add(
        x_ref, residual_ref, weight_ref, eps
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(res, expected_res)
    grad_out = torch.randn_like(out)
    grad_res = torch.randn_like(res)
    ((out * grad_out).sum() + (res * grad_res).sum()).backward()
    ((expected_out * grad_out).sum() + (expected_res * grad_res).sum()).backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(residual.grad, residual_ref.grad)
    torch.testing.assert_close(weight.grad, weight_ref.grad)


def _rmsnorm_add_query(
    *,
    variant="rms",
    dtype="bf16",
    weight_dtype=None,
    residual_dtype=None,
    tokens=8,
    hidden=256,
):
    return KernelQuery.build(
        "rmsnorm_add",
        dtype={
            "input": dtype,
            "weight": dtype if weight_dtype is None else weight_dtype,
            "residual": dtype if residual_dtype is None else residual_dtype,
        },
        shape={"tokens": tokens, "hidden": hidden},
        attrs={"variant": variant},
    )


@pytest.mark.parametrize(
    (
        "variant",
        "dtype",
        "weight_dtype",
        "residual_dtype",
        "tokens",
        "hidden",
        "eligible",
    ),
    [
        ("rms", "bf16", None, None, 8, 256, True),
        ("rms", "fp16", None, None, 8, 256, True),
        ("rms", "fp32", None, None, 8, 256, True),
        ("gemma", "bf16", None, None, 8, 256, False),
        ("rms", "bf16", "fp32", None, 8, 256, False),
        ("rms", "bf16", None, "fp32", 8, 256, False),
        ("rms", "fp8", None, None, 8, 256, False),
        ("rms", "bf16", None, None, 0, 256, False),
        ("rms", "bf16", None, None, 8, 0, False),
    ],
)
def test_ascend_rmsnorm_add_selection(
    monkeypatch, variant, dtype, weight_dtype, residual_dtype, tokens, hidden, eligible
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_add_rms_norm_v2=object),
    )
    query = _rmsnorm_add_query(
        variant=variant,
        dtype=dtype,
        weight_dtype=weight_dtype,
        residual_dtype=residual_dtype,
        tokens=tokens,
        hidden=hidden,
    )
    selected = (
        Selector(build_catalog(), device="ascend:ascend950dt").explain(query).selected
    )
    assert selected is not None
    assert selected == ("ascend.rmsnorm_add" if eligible else "torch.rmsnorm_add")


def test_ascend_rmsnorm_add_requires_native_op(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(_rmsnorm_add_query())
        .selected
    )
    assert selected == "torch.rmsnorm_add"


@pytest.mark.parametrize(
    ("device", "selected"),
    [
        ("ascend:ascend910b", "torch.rmsnorm_add"),
        ("ascend:ascend910c", "torch.rmsnorm_add"),
        ("ascend:ascend950dt", "ascend.rmsnorm_add"),
        ("ascend:ascend950pr", "ascend.rmsnorm_add"),
    ],
)
def test_ascend_rmsnorm_add_requires_950_architecture(monkeypatch, device, selected):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_add_rms_norm_v2=object),
    )
    actual = (
        Selector(build_catalog(), device=device).explain(_rmsnorm_add_query()).selected
    )
    assert actual == selected


def test_ascend_rmsnorm_add_execution(monkeypatch):
    calls = []

    def add_rms_norm(x1, x2, gamma, *, epsilon):
        calls.append((tuple(x1.shape), tuple(x2.shape), tuple(gamma.shape), epsilon))
        summed = x1 + x2
        promoted = summed.float()
        rstd = torch.rsqrt(promoted.square().mean(dim=-1, keepdim=True) + epsilon)
        normalized = (promoted * rstd * gamma.float()).to(x1.dtype)
        x1.copy_(normalized)
        x2.copy_(summed)
        return rstd

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_add_rms_norm_v2=add_rms_norm),
    )
    selected = Selector(build_catalog(), device="ascend:ascend950dt").select(
        _rmsnorm_add_query()
    )
    assert selected.kernel_id == "ascend.rmsnorm_add"
    x = torch.randn(2, 4, 256).bfloat16()
    residual = torch.randn_like(x)
    weight = torch.randn(256).bfloat16()
    expected_out, expected_residual = _reference_rmsnorm_add(x, residual, weight, 1e-5)
    out, res = selected.execute(x, residual, weight, 1e-5)
    assert out is x
    assert res is residual
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(res, expected_residual)
    assert calls == [((8, 256), (8, 256), (256,), 1e-5)]


def test_ascend_rmsnorm_add_training_uses_functional_autograd(monkeypatch):
    calls = []

    def inplace(*args, **kwargs):
        raise AssertionError("in-place v2 must not run with gradients")

    def functional(x1, x2, gamma, *, epsilon):
        calls.append(("forward", tuple(x1.shape), epsilon))
        return _fake_add_rmsnorm_v2_functional(x1, x2, gamma, epsilon=epsilon)

    def backward(dy, x, gamma, rstd):
        calls.append(("backward", tuple(dy.shape)))
        return _fake_rmsnorm_backward(dy, x, gamma, rstd)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_add_rms_norm_v2=inplace,
            npu_add_rms_norm_v2_functional=functional,
            npu_rms_norm_backward=backward,
        ),
    )
    selected = Selector(build_catalog(), device="ascend:ascend950dt").select(
        _rmsnorm_add_query(dtype="fp32")
    )
    assert selected.kernel_id == "ascend.rmsnorm_add"
    x = torch.randn(8, 256, dtype=torch.float32, requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(256, dtype=torch.float32, requires_grad=True)
    _check_rmsnorm_add_gradients(selected, x, residual, weight)
    assert [call[0] for call in calls] == ["forward", "backward"]


def test_ascend_rmsnorm_add_training_falls_back_without_functional_ops(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("in-place v2 must not run for training")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_add_rms_norm_v2=unexpected),
    )
    selected = Selector(build_catalog(), device="ascend:ascend950dt").select(
        _rmsnorm_add_query(dtype="fp32")
    )
    assert selected.kernel_id == "ascend.rmsnorm_add"
    x = torch.randn(8, 256, dtype=torch.float32, requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(256, dtype=torch.float32, requires_grad=True)
    _check_rmsnorm_add_gradients(selected, x, residual, weight)


@pytest.mark.parametrize(
    "case",
    ["non_contiguous", "alias", "empty", "weight_dtype", "weight_rank", "rank"],
)
def test_ascend_rmsnorm_add_runtime_fallbacks(monkeypatch, case):
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(1)
        raise AssertionError("native op must not run for an invalid call")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_add_rms_norm_v2=unexpected),
    )
    selected = Selector(build_catalog(), device="ascend:ascend950dt").select(
        _rmsnorm_add_query()
    )
    x = torch.randn(8, 256).bfloat16()
    residual = torch.randn_like(x)
    weight = torch.randn(256).bfloat16()
    if case == "non_contiguous":
        x = torch.randn(256, 8).bfloat16().t()
    elif case == "alias":
        residual = x
    elif case == "empty":
        x = torch.empty(0, 256, dtype=torch.bfloat16)
        residual = torch.empty_like(x)
    elif case == "weight_dtype":
        weight = weight.float()
    elif case == "weight_rank":
        weight = weight.reshape(1, 256)
    elif case == "rank":
        x = x[0]
        residual = residual[0]
    expected_out, expected_residual = _reference_rmsnorm_add(x, residual, weight, 1e-5)
    out, res = selected.execute(x, residual, weight, 1e-5)
    assert calls == []
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(res, expected_residual)


def test_rmsnorm_layer_selects_rmsnorm_add_row():
    class RecordingSelector(Selector):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.norm_ops = []

        def select(self, query, **kwargs):
            if query.op == "rmsnorm_add":
                self.norm_ops.append(query.op)
            return super().select(query, **kwargs)

    selector = RecordingSelector(build_catalog(), device="cpu")
    layer = RMSNorm(64, eps=1e-5, dtype=torch.bfloat16, device="cpu")
    x = torch.randn(2, 4, 64).bfloat16()
    residual = torch.randn_like(x)
    expected_out, expected_residual = _reference_rmsnorm_add(
        x, residual, layer.weight.data, 1e-5
    )
    with kernel_selector_scope(selector):
        out, res = layer(x, residual)
    assert selector.norm_ops == ["rmsnorm_add"]
    assert out.shape == x.shape
    assert res.shape == x.shape
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(res, expected_residual)


def _adarms_query(*, dtype="bf16", modulation_dtype="bf16"):
    return KernelQuery.build(
        "adarmsnorm",
        dtype={"input": dtype, "modulation": modulation_dtype},
        shape={"tokens": 12, "hidden": 32, "cond_dim": 32},
    )


def _adarms_reference(x, modulation, eps=1e-6):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    scale, shift, gate = modulation.chunk(3, dim=-1)
    out = (normalized * (1 + scale.float()) + shift.float()).to(x.dtype)
    return out, gate.to(x.dtype)


def _fake_npu_rms_norm(calls):
    def rms_norm(value, gamma, epsilon=1e-6):
        calls.append((tuple(value.shape), tuple(gamma.shape), gamma.dtype, value.dtype))
        assert value.dtype == torch.float32 and gamma.dtype == torch.float32
        normalized = value * torch.rsqrt(
            value.square().mean(dim=-1, keepdim=True) + epsilon
        )
        return normalized * gamma, None

    return rms_norm


@pytest.mark.parametrize(
    ("x_shape", "modulation_shape"),
    [
        ((12, 32), (12, 96)),
        ((2, 6, 32), (2, 1, 96)),
        ((2, 6, 32), (2, 6, 96)),
        ((2, 6, 32), (96,)),
    ],
)
def test_ascend_adarmsnorm_uses_native_rmsnorm(monkeypatch, x_shape, modulation_shape):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=_fake_npu_rms_norm(calls)),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _adarms_query()
    )
    assert selected.kernel_id == "ascend.adarmsnorm"
    x = torch.randn(x_shape).bfloat16()
    modulation = torch.randn(modulation_shape).bfloat16()
    out, gate = selected.execute(x, modulation, 1e-6)
    expected_out, expected_gate = _adarms_reference(x, modulation)
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(gate, expected_gate)
    tokens = x.numel() // x.shape[-1]
    assert calls == [((tokens, 32), (32,), torch.float32, torch.float32)]


def test_ascend_adarmsnorm_mixed_dtype(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=_fake_npu_rms_norm(calls)),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _adarms_query(dtype="bf16", modulation_dtype="fp32")
    )
    assert selected.kernel_id == "ascend.adarmsnorm"
    x = torch.randn(4, 32).bfloat16()
    modulation = torch.randn(4, 96).float()
    out, gate = selected.execute(x, modulation, 1e-6)
    expected_out, expected_gate = _adarms_reference(x, modulation)
    assert out.dtype == x.dtype
    assert gate.dtype == x.dtype
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(gate, expected_gate)
    assert calls == [((4, 32), (32,), torch.float32, torch.float32)]


def test_ascend_adarmsnorm_training_uses_reference(monkeypatch):
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(True)
        raise AssertionError("npu_rms_norm should not be called during training")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=unexpected),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _adarms_query(dtype="fp32", modulation_dtype="fp32")
    )
    assert selected.kernel_id == "ascend.adarmsnorm"
    x = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    modulation = torch.randn(4, 96, dtype=torch.float32, requires_grad=True)
    out, gate = selected.execute(x, modulation, 1e-6)
    assert calls == []
    expected_out, expected_gate = _adarms_reference(x, modulation)
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(gate, expected_gate)
    (out.sum() + gate.sum()).backward()

    reference_x = x.detach().clone().requires_grad_(True)
    reference_modulation = modulation.detach().clone().requires_grad_(True)
    reference_out, reference_gate = _adarms_reference(reference_x, reference_modulation)
    (reference_out.sum() + reference_gate.sum()).backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(modulation.grad, reference_modulation.grad)


def test_ascend_adarmsnorm_falls_back_for_unsupported_inputs(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_rms_norm should not be called")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=unexpected),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _adarms_query()
    )
    # The selected row still guards runtime inputs that bypass the query facts.
    x = torch.randn(32).bfloat16()
    modulation = torch.randn(96).bfloat16()
    out, gate = selected.execute(x, modulation, 1e-6)
    expected_out, expected_gate = _adarms_reference(x, modulation)
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(gate, expected_gate)
    assert out.shape == x.shape
    assert gate.shape == modulation.chunk(3, dim=-1)[2].shape


def _gated_norm_query(*, dtype="bf16", weight_dtype=None, tokens=8, hidden=32):
    return KernelQuery.build(
        "rmsnorm_silu_mul",
        dtype={
            "input": dtype,
            "weight": dtype if weight_dtype is None else weight_dtype,
        },
        shape={"tokens": tokens, "hidden": hidden},
    )


def _gated_norm_reference(x, gate, weight, eps=1e-5):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    return (normalized * weight.float()).to(x.dtype) * torch.nn.functional.silu(
        gate.float()
    ).to(x.dtype)


@pytest.mark.parametrize(
    (
        "device",
        "npu_rms",
        "dtype",
        "weight_dtype",
        "tokens",
        "hidden",
        "eligible",
    ),
    [
        ("ascend:ascend910b", True, "bf16", "fp32", 8, 32, True),
        ("ascend:ascend910b", True, "fp16", "fp16", 8, 32, True),
        ("ascend:ascend910b", True, "fp32", "bf16", 8, 32, True),
        ("ascend:ascend910b", False, "bf16", "fp32", 8, 32, False),
        ("ascend:ascend910b", True, "fp8", "fp32", 8, 32, False),
        ("ascend:ascend910b", True, "bf16", "fp8", 8, 32, False),
        ("ascend:ascend910b", True, "bf16", "fp32", 0, 32, False),
        ("ascend:ascend910b", True, "bf16", "fp32", 8, 0, False),
        ("nvidia:sm90", True, "bf16", "fp32", 8, 32, False),
    ],
)
def test_ascend_rmsnorm_silu_mul_selection(
    monkeypatch,
    device,
    npu_rms,
    dtype,
    weight_dtype,
    tokens,
    hidden,
    eligible,
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if npu_rms else None),
    )
    query = _gated_norm_query(
        dtype=dtype,
        weight_dtype=weight_dtype,
        tokens=tokens,
        hidden=hidden,
    )
    selected = Selector(build_catalog(), device=device).explain(query).selected
    assert selected is not None
    assert (selected == "ascend.rmsnorm_silu_mul") == eligible


def test_ascend_rmsnorm_silu_mul_execution(monkeypatch):
    rms_calls = []

    def unexpected(*args, **kwargs):
        raise AssertionError("Deprecated npu_silu should not run")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rms_norm=_fake_npu_rms_norm(rms_calls),
            npu_silu=unexpected,
        ),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _gated_norm_query(weight_dtype="fp32")
    )
    assert selected.kernel_id == "ascend.rmsnorm_silu_mul"
    x = torch.randn(2, 4, 32).bfloat16()
    gate = torch.randn_like(x)
    weight = torch.randn(32, dtype=torch.float32)
    out = selected.execute(x, gate, weight, 1e-5)
    expected = _gated_norm_reference(x, gate, weight)
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, expected)
    assert rms_calls == [((8, 32), (32,), torch.float32, torch.float32)]


def test_ascend_rmsnorm_silu_mul_training_uses_reference(monkeypatch):
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Native gated norm should not run during training")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rms_norm=unexpected,
            npu_silu=unexpected,
        ),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _gated_norm_query(dtype="fp32", weight_dtype="fp32")
    )
    assert selected.kernel_id == "ascend.rmsnorm_silu_mul"
    x = torch.randn(2, 4, 32, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(32, requires_grad=True)
    out = selected.execute(x, gate, weight, 1e-5)
    assert calls == []
    expected = _gated_norm_reference(x, gate, weight)
    torch.testing.assert_close(out, expected)
    grad = torch.randn_like(out)
    (out * grad).sum().backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_gate = gate.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_out = _gated_norm_reference(reference_x, reference_gate, reference_weight)
    (reference_out * grad).sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(gate.grad, reference_gate.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)


@pytest.mark.parametrize(
    ("gate_dtype", "gate_shape", "weight_dtype"),
    [
        (torch.float64, (2, 4, 32), torch.float32),
        (torch.bfloat16, (2, 1, 32), torch.float32),
        (torch.bfloat16, (2, 4, 32), torch.float64),
    ],
)
def test_ascend_rmsnorm_silu_mul_falls_back_for_unsupported_inputs(
    monkeypatch, gate_dtype, gate_shape, weight_dtype
):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native gated norm should not run for this input")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_rms_norm=unexpected,
            npu_silu=unexpected,
        ),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _gated_norm_query()
    )
    assert selected.kernel_id == "ascend.rmsnorm_silu_mul"
    x = torch.randn(2, 4, 32).bfloat16()
    gate = torch.randn(gate_shape).to(gate_dtype)
    weight = torch.randn(32).to(weight_dtype)
    out = selected.execute(x, gate, weight, 1e-5)
    expected = _gated_norm_reference(x, gate, weight)
    torch.testing.assert_close(out, expected)


def _rope_query(*, interleave=False, head_dim=64, rotary_dim=64, dtype="bf16"):
    return KernelQuery.build(
        "rope",
        dtype={"input": dtype},
        shape={
            "tokens": 10,
            "head_dim": head_dim,
            "rotary_dim": rotary_dim,
            "heads_q": 4,
            "heads_k": 2,
        },
        attrs={"rope_type": "default", "interleave": interleave, "rank": 3},
    )


def _rotary_cache(max_pos=16, rotary_dim=64):
    angles = torch.randn(max_pos, rotary_dim // 2)
    return torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()


def _rotary_reference(positions, q, k, cache, *, interleave=False, rotary_dim=None):
    cos, sin = gather_cos_sin(cache, positions, interleave=interleave)
    return apply_rope(q, k, cos, sin, interleave=interleave, rotary_dim=rotary_dim)


def _rotary_mul(input, r1, r2, mode="half"):
    if mode == "half":
        half = input.shape[-1] // 2
        rotated = torch.cat((-input[..., half:], input[..., :half]), dim=-1)
    else:
        even, odd = input[..., 0::2], input[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
    return input * r1 + rotated * r2


@pytest.mark.parametrize(
    ("interleave", "rank", "rotary_dim"),
    [
        (False, 3, 64),
        (True, 3, 64),
        (False, 3, 32),
        (False, 4, 64),
        (True, 4, 64),
    ],
)
def test_ascend_rope_execution(monkeypatch, interleave, rank, rotary_dim):
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=_rotary_mul)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_query(interleave=interleave, rotary_dim=rotary_dim)
    )
    assert selected.kernel_id == "ascend.rope"
    tokens = 10
    cache = _rotary_cache(16, rotary_dim)
    if rank == 3:
        positions = torch.arange(tokens, dtype=torch.int32)
        q = torch.randn(tokens, 4, 64).bfloat16()
        k = torch.randn(tokens, 2, 64).bfloat16()
    else:
        positions = (
            torch.arange(tokens, dtype=torch.int32).expand(2, tokens).contiguous()
        )
        q = torch.randn(2, tokens, 4, 64).bfloat16()
        k = torch.randn(2, tokens, 2, 64).bfloat16()
    expected_q, expected_k = _rotary_reference(
        positions, q, k, cache, interleave=interleave, rotary_dim=rotary_dim
    )
    out_q, out_k = selected.execute(positions, q, k, cache)
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)


def test_ascend_rope_falls_back_for_non_contiguous_key(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_rotary_mul should not be called")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_query()
    )
    assert selected.kernel_id == "ascend.rope"
    positions = torch.arange(10, dtype=torch.int32)
    q = torch.randn(10, 4, 64).bfloat16()
    k = torch.randn(2, 10, 64).bfloat16().transpose(0, 1)
    cache = _rotary_cache()
    expected_q, expected_k = _rotary_reference(positions, q, k, cache)
    out_q, out_k = selected.execute(positions, q, k, cache)
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)


@pytest.mark.parametrize(
    "changes",
    [
        dict(head_dim=896),
        dict(head_dim=63),
        dict(rotary_dim=128),
        dict(rotary_dim=63),
    ],
)
def test_ascend_rope_excludes_unsupported_queries(monkeypatch, changes):
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=object)
    )
    query = _rope_query(**changes)
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b").explain(query).selected
    )
    assert selected != "ascend.rope"


def test_ascend_gelu_mul_falls_back_for_one_dimensional_input(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_gelu_mul should not be called")

    monkeypatch.setitem(
        sys.modules, "torch_npu", _activation_capabilities(npu_gelu_mul=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _activation_query(activation="gelu")
    )
    assert selected.kernel_id == "ascend.activation.gelu_and_mul"
    value = torch.randn(512).bfloat16()
    lhs, rhs = value.chunk(2, dim=-1)
    expected = torch.nn.functional.gelu(lhs, approximate="none") * rhs
    torch.testing.assert_close(selected.execute(value), expected)


def test_ascend_rope_falls_back_beyond_batch_heads_contract(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_rotary_mul should not be called")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_query(interleave=True)
    )
    assert selected.kernel_id == "ascend.rope"
    positions = torch.arange(10, dtype=torch.int32)
    q = torch.randn(1000, 10, 1, 64).bfloat16()
    k = torch.randn(1000, 10, 1, 64).bfloat16()
    cache = _rotary_cache()
    expected_q, expected_k = _rotary_reference(positions, q, k, cache, interleave=True)
    out_q, out_k = selected.execute(positions, q, k, cache)
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)


def _rope_precomputed_query(
    *,
    interleave=False,
    head_dim=64,
    rotary_dim=64,
    dtype="bf16",
    cos_dtype=None,
    sin_dtype=None,
    batch=2,
    tokens=10,
    heads_q=4,
    heads_k=2,
):
    return KernelQuery.build(
        "rope_precomputed",
        dtype={
            "input": dtype,
            "cos": dtype if cos_dtype is None else cos_dtype,
            "sin": dtype if sin_dtype is None else sin_dtype,
        },
        shape={
            "batch": batch,
            "tokens": tokens,
            "head_dim": head_dim,
            "rotary_dim": rotary_dim,
            "heads_q": heads_q,
            "heads_k": heads_k,
        },
        attrs={"interleave": interleave},
    )


def _precomputed_reference(q, k, cos, sin, *, interleave=False, rotary_dim=None):
    if cos.ndim == q.ndim and cos.shape[-2] == 1:
        cos = cos.squeeze(-2)
        sin = sin.squeeze(-2)
    return apply_rope(q, k, cos, sin, interleave=interleave, rotary_dim=rotary_dim)


@pytest.mark.parametrize(
    ("interleave", "rank", "rotary_dim", "cos_batch", "headless"),
    [
        (False, 3, 64, 1, False),
        (False, 3, 32, 1, True),
        (False, 4, 64, 2, False),
        (False, 4, 64, 2, True),
        (True, 3, 64, 1, False),
        (True, 4, 64, 1, True),
    ],
)
def test_ascend_rope_precomputed_execution(
    monkeypatch, interleave, rank, rotary_dim, cos_batch, headless
):
    calls = []

    def rotary(input, r1, r2, mode="half"):
        calls.append((tuple(input.shape), tuple(r1.shape), mode))
        return _rotary_mul(input, r1, r2, mode)

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=rotary)
    )
    query_batch = 1 if rank == 3 else 2
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_precomputed_query(
            interleave=interleave, rotary_dim=rotary_dim, batch=query_batch
        )
    )
    assert selected.kernel_id == "ascend.rope_precomputed"
    tokens = 10
    if rank == 3:
        q = torch.randn(tokens, 4, 64).bfloat16()
        k = torch.randn(tokens, 2, 64).bfloat16()
        shape = (tokens, 64) if headless else (tokens, 1, 64)
    else:
        q = torch.randn(2, tokens, 4, 64).bfloat16()
        k = torch.randn(2, tokens, 2, 64).bfloat16()
        shape = (cos_batch, tokens, 64) if headless else (cos_batch, tokens, 1, 64)
    cos = torch.randn(shape).bfloat16()[..., :rotary_dim]
    sin = torch.randn(shape).bfloat16()[..., :rotary_dim]
    expected_q, expected_k = _precomputed_reference(
        q, k, cos, sin, interleave=interleave, rotary_dim=rotary_dim
    )
    out_q, out_k = selected.execute(q, k, cos, sin, rotary_dim)
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)
    assert calls
    expected_mode = "interleave" if interleave else "half"
    assert all(mode == expected_mode for _, _, mode in calls)


def test_ascend_rope_precomputed_falls_back_for_non_contiguous_q(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_rotary_mul should not be called")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_precomputed_query()
    )
    assert selected.kernel_id == "ascend.rope_precomputed"
    q = torch.randn(2, 10, 4, 128).bfloat16()[..., :64]
    k = torch.randn(2, 10, 2, 64).bfloat16()
    cos = torch.randn(2, 10, 1, 64).bfloat16()
    sin = torch.randn(2, 10, 1, 64).bfloat16()
    expected_q, expected_k = _precomputed_reference(q, k, cos, sin)
    out_q, out_k = selected.execute(q, k, cos, sin, 64)
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)


def test_ascend_rope_precomputed_falls_back_beyond_batch_heads_contract(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_rotary_mul should not be called")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_precomputed_query(interleave=True, batch=100, heads_q=10, heads_k=5)
    )
    assert selected.kernel_id == "ascend.rope_precomputed"
    q = torch.randn(100, 2, 10, 64).bfloat16()
    k = torch.randn(100, 2, 5, 64).bfloat16()
    cos = torch.randn(1, 2, 1, 64).bfloat16()
    sin = torch.randn(1, 2, 1, 64).bfloat16()
    expected_q, expected_k = _precomputed_reference(q, k, cos, sin, interleave=True)
    out_q, out_k = selected.execute(q, k, cos, sin, 64)
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)


@pytest.mark.parametrize(
    "changes",
    [
        dict(batch=0),
        dict(batch=1000),
        dict(tokens=0),
        dict(head_dim=896),
        dict(head_dim=63),
        dict(rotary_dim=128),
        dict(rotary_dim=63),
        dict(heads_q=1000),
        dict(heads_k=1000),
        dict(cos_dtype="fp32"),
        dict(sin_dtype="fp16"),
    ],
)
def test_ascend_rope_precomputed_excludes_unsupported_queries(monkeypatch, changes):
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=object)
    )
    query = _rope_precomputed_query(**changes)
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b").explain(query).selected
    )
    assert selected != "ascend.rope_precomputed"


def test_rope_precomputed_rejects_mixed_devices():
    selected = Selector(build_catalog(), device="cpu").select(_rope_precomputed_query())
    assert selected.kernel_id == "torch.rope_precomputed"
    q = torch.randn(2, 10, 4, 64).bfloat16()
    k = torch.empty(2, 10, 2, 64, dtype=torch.bfloat16, device="meta")
    cos = torch.randn(2, 10, 1, 64).bfloat16()
    sin = torch.randn(2, 10, 1, 64).bfloat16()
    with pytest.raises(ValueError, match="same device"):
        selected.execute(q, k, cos, sin, 64)


def test_ascend_rope_precomputed_requires_npu_rotary_mul(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(_rope_precomputed_query())
        .selected
    )
    assert selected == "torch.rope_precomputed"


def test_apply_rope_precomputed_selects_catalog_row_on_cpu():
    class RecordingSelector(Selector):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rope_selection = None

        def select(self, query, **kwargs):
            selection = super().select(query, **kwargs)
            if query.op == "rope_precomputed":
                self.rope_selection = selection.kernel_id
            return selection

    q = torch.randn(2, 10, 4, 64).bfloat16()
    k = torch.randn(2, 10, 2, 64).bfloat16()
    cos = torch.randn(2, 10, 1, 64).bfloat16()
    sin = torch.randn(2, 10, 1, 64).bfloat16()
    expected_q, expected_k = _precomputed_reference(q, k, cos, sin)
    selector = RecordingSelector(build_catalog(), device="cpu")
    with kernel_selector_scope(selector):
        out_q, out_k = apply_rope_precomputed(q, k, cos, sin)
    assert selector.rope_selection == "torch.rope_precomputed"
    torch.testing.assert_close(out_q, expected_q)
    torch.testing.assert_close(out_k, expected_k)


def _rope_precomputed_k_query(
    *,
    interleave=False,
    head_dim=64,
    rotary_dim=64,
    dtype="bf16",
    cos_dtype=None,
    sin_dtype=None,
    batch=2,
    tokens=10,
    heads_k=2,
):
    return KernelQuery.build(
        "rope_precomputed_k",
        dtype={
            "input": dtype,
            "cos": dtype if cos_dtype is None else cos_dtype,
            "sin": dtype if sin_dtype is None else sin_dtype,
        },
        shape={
            "batch": batch,
            "tokens": tokens,
            "head_dim": head_dim,
            "rotary_dim": rotary_dim,
            "heads_k": heads_k,
        },
        attrs={"interleave": interleave},
    )


def _precomputed_k_reference(k, cos, sin, *, interleave=False, rotary_dim=None):
    if cos.ndim == k.ndim and cos.shape[-2] == 1:
        cos = cos.squeeze(-2)
        sin = sin.squeeze(-2)
    return apply_rope(k, k, cos, sin, interleave=interleave, rotary_dim=rotary_dim)[1]


@pytest.mark.parametrize(
    ("interleave", "rank", "rotary_dim", "cos_batch", "headless"),
    [
        (False, 3, 64, 1, False),
        (False, 3, 32, 1, True),
        (False, 4, 64, 2, False),
        (False, 4, 64, 2, True),
        (True, 3, 64, 1, False),
        (True, 4, 64, 1, True),
    ],
)
def test_ascend_rope_precomputed_k_execution(
    monkeypatch, interleave, rank, rotary_dim, cos_batch, headless
):
    calls = []

    def rotary(input, r1, r2, mode="half"):
        calls.append((tuple(input.shape), tuple(r1.shape), mode))
        return _rotary_mul(input, r1, r2, mode)

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=rotary)
    )
    query_batch = 1 if rank == 3 else 2
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_precomputed_k_query(
            interleave=interleave, rotary_dim=rotary_dim, batch=query_batch
        )
    )
    assert selected.kernel_id == "ascend.rope_precomputed_k"
    tokens = 10
    if rank == 3:
        k = torch.randn(tokens, 2, 64).bfloat16()
        shape = (tokens, 64) if headless else (tokens, 1, 64)
    else:
        k = torch.randn(2, tokens, 2, 64).bfloat16()
        shape = (cos_batch, tokens, 64) if headless else (cos_batch, tokens, 1, 64)
    cos = torch.randn(shape).bfloat16()[..., :rotary_dim]
    sin = torch.randn(shape).bfloat16()[..., :rotary_dim]
    expected = _precomputed_k_reference(
        k, cos, sin, interleave=interleave, rotary_dim=rotary_dim
    )
    out = selected.execute(k, cos, sin, rotary_dim)
    torch.testing.assert_close(out, expected)
    assert len(calls) == 1
    expected_mode = "interleave" if interleave else "half"
    assert calls[0][2] == expected_mode


def test_ascend_rope_precomputed_k_falls_back_for_non_contiguous_k(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("npu_rotary_mul should not be called")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _rope_precomputed_k_query()
    )
    assert selected.kernel_id == "ascend.rope_precomputed_k"
    k = torch.randn(2, 10, 2, 128).bfloat16()[..., :64]
    cos = torch.randn(2, 10, 1, 64).bfloat16()
    sin = torch.randn(2, 10, 1, 64).bfloat16()
    expected = _precomputed_k_reference(k, cos, sin)
    out = selected.execute(k, cos, sin, 64)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    "changes",
    [
        dict(batch=0),
        dict(batch=1000),
        dict(tokens=0),
        dict(head_dim=896),
        dict(head_dim=63),
        dict(rotary_dim=128),
        dict(rotary_dim=63),
        dict(heads_k=1000),
        dict(cos_dtype="fp32"),
        dict(sin_dtype="fp16"),
    ],
)
def test_ascend_rope_precomputed_k_excludes_unsupported_queries(monkeypatch, changes):
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=object)
    )
    query = _rope_precomputed_k_query(**changes)
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b").explain(query).selected
    )
    assert selected != "ascend.rope_precomputed_k"


def test_ascend_rope_precomputed_k_requires_npu_rotary_mul(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    selected = (
        Selector(build_catalog(), device="ascend:ascend910b")
        .explain(_rope_precomputed_k_query())
        .selected
    )
    assert selected == "torch.rope_precomputed_k"


def test_apply_rope_precomputed_k_selects_catalog_row_on_cpu():
    class RecordingSelector(Selector):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rope_selection = None

        def select(self, query, **kwargs):
            selection = super().select(query, **kwargs)
            if query.op == "rope_precomputed_k":
                self.rope_selection = selection.kernel_id
            return selection

    k = torch.randn(2, 10, 2, 64).bfloat16()
    cos = torch.randn(2, 10, 1, 64).bfloat16()
    sin = torch.randn(2, 10, 1, 64).bfloat16()
    expected = _precomputed_k_reference(k, cos, sin)
    selector = RecordingSelector(build_catalog(), device="cpu")
    with kernel_selector_scope(selector):
        out = apply_rope_precomputed_k(k, cos, sin)
    assert selector.rope_selection == "torch.rope_precomputed_k"
    torch.testing.assert_close(out, expected)


# Cast-affine RMSNorm and the VPP2 gated-residual / modulation fusions reuse the
# native Ascend reductions while keeping the rounding boundaries eager.
def _cast_affine_query(*, dtype="bf16", weight_dtype=None, tokens=8, hidden=32, rank=2):
    return KernelQuery.build(
        "rmsnorm_cast_affine",
        dtype={
            "input": dtype,
            "weight": dtype if weight_dtype is None else weight_dtype,
        },
        shape={"tokens": tokens, "hidden": hidden},
        attrs={"rank": rank},
    )


def _cast_affine_reference(x, weight, eps=1e-5):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    return normalized.to(x.dtype) * weight


@pytest.mark.parametrize(
    (
        "device",
        "npu",
        "dtype",
        "weight_dtype",
        "tokens",
        "hidden",
        "rank",
        "eligible",
    ),
    [
        ("ascend:ascend910b", True, "bf16", None, 8, 32, 2, True),
        ("ascend:ascend910b", True, "fp16", None, 8, 32, 2, True),
        ("ascend:ascend910b", True, "fp32", None, 8, 32, 2, True),
        ("ascend:ascend910b", False, "bf16", None, 8, 32, 2, False),
        ("ascend:ascend910b", True, "bf16", "fp32", 8, 32, 2, False),
        ("ascend:ascend910b", True, "bf16", None, 0, 32, 2, False),
        ("ascend:ascend910b", True, "bf16", None, 8, 0, 2, False),
        ("ascend:ascend910b", True, "bf16", None, 8, 32, 4, False),
        ("nvidia:sm90", True, "bf16", None, 8, 32, 2, False),
    ],
)
def test_ascend_rmsnorm_cast_affine_selection(
    monkeypatch,
    device,
    npu,
    dtype,
    weight_dtype,
    tokens,
    hidden,
    rank,
    eligible,
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if npu else None),
    )
    query = _cast_affine_query(
        dtype=dtype,
        weight_dtype=weight_dtype,
        tokens=tokens,
        hidden=hidden,
        rank=rank,
    )
    selected = Selector(build_catalog(), device=device).explain(query).selected
    assert (selected == "ascend.rmsnorm_cast_affine") == eligible


def test_ascend_rmsnorm_cast_affine_execution(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=_fake_npu_rms_norm(calls)),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _cast_affine_query()
    )
    assert selected.kernel_id == "ascend.rmsnorm_cast_affine"
    x = torch.randn(2, 4, 32).bfloat16()
    weight = torch.randn(32).bfloat16()
    out = selected.execute(x, weight, 1e-5)
    expected = _cast_affine_reference(x, weight)
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, expected)
    assert calls == [((8, 32), (32,), torch.float32, torch.float32)]


def test_ascend_rmsnorm_cast_affine_training_uses_reference(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native cast-affine RMSNorm should not run in training")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _cast_affine_query(dtype="fp32", weight_dtype="fp32")
    )
    assert selected.kernel_id == "ascend.rmsnorm_cast_affine"
    x = torch.randn(2, 4, 32, requires_grad=True)
    weight = torch.randn(32, requires_grad=True)
    out = selected.execute(x, weight, 1e-5)
    expected = _cast_affine_reference(x, weight)
    torch.testing.assert_close(out, expected)
    grad = torch.randn_like(out)
    (out * grad).sum().backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_out = _cast_affine_reference(reference_x, reference_weight)
    (reference_out * grad).sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)


def _gated_layernorm_query(
    *,
    dtype="bf16",
    weight_dtype="fp32",
    bias=False,
    bias_dtype=None,
    tokens=8,
    hidden=32,
):
    dtypes = {
        "input": dtype,
        "branch": dtype,
        "gate": dtype,
        "weight": weight_dtype,
    }
    if bias:
        dtypes["bias"] = weight_dtype if bias_dtype is None else bias_dtype
    return KernelQuery.build(
        "layernorm_gated_residual",
        dtype=dtypes,
        shape={"tokens": tokens, "hidden": hidden},
        attrs={"bias": bias},
    )


def _gated_layernorm_reference(x, branch, gate, weight, bias, eps=1e-5):
    updated = (x + branch * gate.unsqueeze(1)).contiguous()
    normalized = torch.nn.functional.layer_norm(
        updated.float(),
        (x.shape[-1],),
        weight.float(),
        None if bias is None else bias.float(),
        eps,
    ).to(x.dtype)
    return normalized.contiguous(), updated


@pytest.mark.parametrize(
    (
        "device",
        "npu",
        "dtype",
        "weight_dtype",
        "bias",
        "bias_dtype",
        "tokens",
        "hidden",
        "eligible",
    ),
    [
        ("ascend:ascend910b", True, "bf16", "fp32", False, None, 8, 32, True),
        ("ascend:ascend910b", True, "fp16", "fp16", False, None, 8, 32, True),
        ("ascend:ascend910b", True, "fp32", "bf16", True, "fp32", 8, 32, True),
        ("ascend:ascend910b", True, "bf16", "fp32", True, "fp16", 8, 32, True),
        ("ascend:ascend910b", False, "bf16", "fp32", False, None, 8, 32, False),
        ("ascend:ascend910b", True, "bf16", "fp32", True, "fp64", 8, 32, False),
        ("ascend:ascend910b", True, "bf16", "fp32", False, None, 0, 32, False),
        ("ascend:ascend910b", True, "bf16", "fp32", False, None, 8, 0, False),
        ("nvidia:sm90", True, "bf16", "fp32", False, None, 8, 32, False),
    ],
)
def test_ascend_layernorm_gated_residual_selection(
    monkeypatch,
    device,
    npu,
    dtype,
    weight_dtype,
    bias,
    bias_dtype,
    tokens,
    hidden,
    eligible,
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if npu else None),
    )
    query = _gated_layernorm_query(
        dtype=dtype,
        weight_dtype=weight_dtype,
        bias=bias,
        bias_dtype=bias_dtype,
        tokens=tokens,
        hidden=hidden,
    )
    selected = Selector(build_catalog(), device=device).explain(query).selected
    assert (selected == "ascend.layernorm_gated_residual") == eligible


@pytest.mark.parametrize("bias", [False, True])
def test_ascend_layernorm_gated_residual_execution(monkeypatch, bias):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=object))
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _gated_layernorm_query(bias=bias)
    )
    assert selected.kernel_id == "ascend.layernorm_gated_residual"
    x = torch.randn(2, 4, 32).bfloat16()
    branch = torch.randn_like(x)
    gate = torch.randn(2, 32).bfloat16()
    weight = torch.randn(32, dtype=torch.float32)
    bias_tensor = torch.randn(32, dtype=torch.float32) if bias else None
    normalized, updated = selected.execute(x, branch, gate, weight, bias_tensor, 1e-5)
    expected_normalized, expected_updated = _gated_layernorm_reference(
        x, branch, gate, weight, bias_tensor
    )
    torch.testing.assert_close(normalized, expected_normalized)
    torch.testing.assert_close(updated, expected_updated)


def test_ascend_layernorm_gated_residual_training_uses_reference(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native gated LayerNorm should not run in training")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=unexpected),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _gated_layernorm_query(
            dtype="fp32", weight_dtype="fp32", bias=True, bias_dtype="fp32"
        )
    )
    assert selected.kernel_id == "ascend.layernorm_gated_residual"
    x = torch.randn(2, 4, 32, requires_grad=True)
    branch = torch.randn(2, 4, 32, requires_grad=True)
    gate = torch.randn(2, 32, requires_grad=True)
    weight = torch.randn(32, requires_grad=True)
    bias = torch.randn(32, requires_grad=True)
    normalized, updated = selected.execute(x, branch, gate, weight, bias, 1e-5)
    expected_normalized, expected_updated = _gated_layernorm_reference(
        x, branch, gate, weight, bias
    )
    torch.testing.assert_close(normalized, expected_normalized)
    torch.testing.assert_close(updated, expected_updated)
    grad_normalized = torch.randn_like(normalized)
    grad_updated = torch.randn_like(updated)
    ((normalized * grad_normalized + updated * grad_updated).sum()).backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_branch = branch.detach().clone().requires_grad_()
    reference_gate = gate.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_bias = bias.detach().clone().requires_grad_()
    reference_normalized, reference_updated = _gated_layernorm_reference(
        reference_x, reference_branch, reference_gate, reference_weight, reference_bias
    )
    (
        reference_normalized * grad_normalized + reference_updated * grad_updated
    ).sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(branch.grad, reference_branch.grad)
    torch.testing.assert_close(gate.grad, reference_gate.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)
    torch.testing.assert_close(bias.grad, reference_bias.grad)


def _layernorm_modulate_query(
    *,
    dtype="bf16",
    shift_dtype=None,
    scale_dtype=None,
    batch=2,
    tokens=8,
    hidden=32,
    residual=False,
):
    return KernelQuery.build(
        "layernorm_modulate",
        dtype={
            "input": dtype,
            "shift": dtype if shift_dtype is None else shift_dtype,
            "scale": dtype if scale_dtype is None else scale_dtype,
        },
        shape={"batch": batch, "tokens": tokens, "hidden": hidden},
        attrs={"residual": residual},
    )


def _layernorm_modulate_reference(x, shift, scale, eps=1e-6, residual=None):
    updated = x if residual is None else x + residual
    normalized = torch.nn.functional.layer_norm(
        updated.float(), (updated.shape[-1],), eps=eps
    ).to(x.dtype)
    return normalized * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), updated


@pytest.mark.parametrize(
    (
        "device",
        "npu",
        "dtype",
        "shift_dtype",
        "scale_dtype",
        "batch",
        "tokens",
        "hidden",
        "residual",
        "eligible",
    ),
    [
        ("ascend:ascend910b", True, "bf16", None, None, 2, 8, 32, False, True),
        ("ascend:ascend910b", True, "fp16", None, None, 2, 8, 32, True, True),
        ("ascend:ascend910b", True, "fp32", None, None, 2, 8, 32, False, True),
        ("ascend:ascend910b", False, "bf16", None, None, 2, 8, 32, False, False),
        ("ascend:ascend910b", True, "bf16", "fp32", None, 2, 8, 32, False, False),
        ("ascend:ascend910b", True, "bf16", None, "fp32", 2, 8, 32, False, False),
        ("ascend:ascend910b", True, "bf16", None, None, 0, 8, 32, False, False),
        ("ascend:ascend910b", True, "bf16", None, None, 2, 0, 32, False, False),
        ("nvidia:sm90", True, "bf16", None, None, 2, 8, 32, False, False),
    ],
)
def test_ascend_layernorm_modulate_selection(
    monkeypatch,
    device,
    npu,
    dtype,
    shift_dtype,
    scale_dtype,
    batch,
    tokens,
    hidden,
    residual,
    eligible,
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if npu else None),
    )
    query = _layernorm_modulate_query(
        dtype=dtype,
        shift_dtype=shift_dtype,
        scale_dtype=scale_dtype,
        batch=batch,
        tokens=tokens,
        hidden=hidden,
        residual=residual,
    )
    selected = Selector(build_catalog(), device=device).explain(query).selected
    assert (selected == "ascend.layernorm_modulate") == eligible


@pytest.mark.parametrize("residual", [False, True])
def test_ascend_layernorm_modulate_execution(monkeypatch, residual):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=object))
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _layernorm_modulate_query(residual=residual)
    )
    assert selected.kernel_id == "ascend.layernorm_modulate"
    x = torch.randn(2, 4, 32).bfloat16()
    shift = torch.randn(2, 32).bfloat16()
    scale = torch.randn(2, 32).bfloat16()
    residual_tensor = torch.randn_like(x) if residual else None
    out, updated = selected.execute(x, shift, scale, 1e-6, residual_tensor)
    expected_out, expected_updated = _layernorm_modulate_reference(
        x, shift, scale, 1e-6, residual_tensor
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(updated, expected_updated)


def test_ascend_layernorm_modulate_training_uses_reference(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native LayerNorm modulation should not run in training")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=unexpected),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _layernorm_modulate_query(dtype="fp32", residual=True)
    )
    assert selected.kernel_id == "ascend.layernorm_modulate"
    x = torch.randn(2, 4, 32, requires_grad=True)
    shift = torch.randn(2, 32, requires_grad=True)
    scale = torch.randn(2, 32, requires_grad=True)
    residual = torch.randn(2, 4, 32, requires_grad=True)
    out, updated = selected.execute(x, shift, scale, 1e-6, residual)
    expected_out, expected_updated = _layernorm_modulate_reference(
        x, shift, scale, 1e-6, residual
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(updated, expected_updated)
    grad_out = torch.randn_like(out)
    grad_updated = torch.randn_like(updated)
    ((out * grad_out + updated * grad_updated).sum()).backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_shift = shift.detach().clone().requires_grad_()
    reference_scale = scale.detach().clone().requires_grad_()
    reference_residual = residual.detach().clone().requires_grad_()
    reference_out, reference_updated = _layernorm_modulate_reference(
        reference_x, reference_shift, reference_scale, 1e-6, reference_residual
    )
    (reference_out * grad_out + reference_updated * grad_updated).sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(shift.grad, reference_shift.grad)
    torch.testing.assert_close(scale.grad, reference_scale.grad)
    torch.testing.assert_close(residual.grad, reference_residual.grad)


# Paired Q/K normalization plus rotary: native full-width RMSNorm with eager
# rounded affine and FP32 rotation.
def _qk_norm_rope_query(
    *,
    dtype="bf16",
    weight_dtype=None,
    cos_dtype=None,
    sin_dtype=None,
    tokens=8,
    hidden=256,
    head_dim=32,
    local_heads=8,
    interleave=False,
    head_start=0,
):
    return KernelQuery.build(
        "qk_rmsnorm_rope",
        dtype={
            "input": dtype,
            "weight": dtype if weight_dtype is None else weight_dtype,
            "cos": dtype if cos_dtype is None else cos_dtype,
            "sin": dtype if sin_dtype is None else sin_dtype,
        },
        shape={
            "tokens": tokens,
            "hidden": hidden,
            "head_dim": head_dim,
            "local_heads": local_heads,
        },
        attrs={"interleave": interleave, "head_start": head_start},
    )


def _qk_norm_rope_reference(
    q,
    k,
    q_weight,
    k_weight,
    cos,
    sin,
    eps=1e-6,
    head_dim=32,
    interleave=False,
    head_start=0,
    local_heads=None,
):
    heads = q.shape[-1] // head_dim
    if local_heads is None:
        local_heads = heads - head_start

    def normalize(x, weight):
        value = x.float()
        normalized = value * torch.rsqrt(
            value.square().mean(dim=-1, keepdim=True) + eps
        )
        affine = (normalized.to(x.dtype) * weight).to(x.dtype)
        return affine.unflatten(-1, (heads, head_dim)).narrow(
            -2, head_start, local_heads
        )

    q_rotated, k_rotated = apply_rope(
        normalize(q, q_weight).float(),
        normalize(k, k_weight).float(),
        cos.float(),
        sin.float(),
        interleave=interleave,
    )
    return q_rotated.to(q.dtype).contiguous(), k_rotated.to(k.dtype).contiguous()


@pytest.mark.parametrize(
    (
        "device",
        "npu",
        "dtype",
        "weight_dtype",
        "cos_dtype",
        "sin_dtype",
        "tokens",
        "hidden",
        "head_dim",
        "local_heads",
        "eligible",
    ),
    [
        ("ascend:ascend910b", True, "bf16", None, None, None, 8, 256, 32, 8, True),
        ("ascend:ascend910b", True, "fp16", None, None, None, 8, 256, 32, 8, True),
        ("ascend:ascend910b", True, "fp32", None, None, None, 8, 256, 32, 8, True),
        (
            "ascend:ascend910b",
            True,
            "bf16",
            None,
            "fp32",
            "fp16",
            8,
            256,
            32,
            8,
            True,
        ),
        ("ascend:ascend910b", False, "bf16", None, None, None, 8, 256, 32, 8, False),
        ("ascend:ascend910b", True, "bf16", "fp32", None, None, 8, 256, 32, 8, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 0, 256, 32, 8, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 8, 0, 32, 8, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 8, 256, 0, 8, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 8, 256, 32, 0, False),
        ("nvidia:sm90", True, "bf16", None, None, None, 8, 256, 32, 8, False),
    ],
)
def test_ascend_qk_rmsnorm_rope_selection(
    monkeypatch,
    device,
    npu,
    dtype,
    weight_dtype,
    cos_dtype,
    sin_dtype,
    tokens,
    hidden,
    head_dim,
    local_heads,
    eligible,
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if npu else None),
    )
    query = _qk_norm_rope_query(
        dtype=dtype,
        weight_dtype=weight_dtype,
        cos_dtype=cos_dtype,
        sin_dtype=sin_dtype,
        tokens=tokens,
        hidden=hidden,
        head_dim=head_dim,
        local_heads=local_heads,
    )
    selected = Selector(build_catalog(), device=device).explain(query).selected
    assert (selected == "ascend.qk_rmsnorm_rope") == eligible


@pytest.mark.parametrize(
    ("shape", "head_dim", "interleave", "head_start", "local_heads"),
    [
        ((8, 256), 32, False, 0, 8),
        ((2, 4, 256), 32, True, 1, 3),
        ((2, 4, 128), 32, False, 2, 2),
    ],
)
def test_ascend_qk_rmsnorm_rope_execution(
    monkeypatch, shape, head_dim, interleave, head_start, local_heads
):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=_fake_npu_rms_norm(calls)),
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _qk_norm_rope_query(
            hidden=shape[-1],
            head_dim=head_dim,
            local_heads=local_heads,
            interleave=interleave,
            head_start=head_start,
        )
    )
    assert selected.kernel_id == "ascend.qk_rmsnorm_rope"
    q = torch.randn(*shape).bfloat16()
    k = torch.randn_like(q)
    q_weight = torch.randn(shape[-1]).bfloat16()
    k_weight = torch.randn(shape[-1]).bfloat16()
    if len(shape) == 2:
        cos = torch.randn(shape[0], head_dim).bfloat16()
        sin = torch.randn(shape[0], head_dim).bfloat16()
    else:
        cos = torch.randn(shape[0], shape[1], head_dim).bfloat16()
        sin = torch.randn(shape[0], shape[1], head_dim).bfloat16()
    q_out, k_out = selected.execute(
        q,
        k,
        q_weight,
        k_weight,
        cos,
        sin,
        1e-6,
        head_dim,
        interleave,
        head_start,
        local_heads,
    )
    expected_q, expected_k = _qk_norm_rope_reference(
        q,
        k,
        q_weight,
        k_weight,
        cos,
        sin,
        head_dim=head_dim,
        interleave=interleave,
        head_start=head_start,
        local_heads=local_heads,
    )
    assert q_out.dtype == q.dtype and k_out.dtype == k.dtype
    assert q_out.shape == expected_q.shape and k_out.shape == expected_k.shape
    torch.testing.assert_close(q_out, expected_q)
    torch.testing.assert_close(k_out, expected_k)
    rows = q.numel() // shape[-1]
    assert (
        calls == [((rows, shape[-1]), (shape[-1],), torch.float32, torch.float32)] * 2
    )


def test_ascend_qk_rmsnorm_rope_training_uses_reference(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native QK norm-RoPE should not run in training")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _qk_norm_rope_query(
            dtype="fp32",
            hidden=128,
            head_dim=32,
            local_heads=4,
            tokens=6,
            interleave=True,
        )
    )
    assert selected.kernel_id == "ascend.qk_rmsnorm_rope"
    q = torch.randn(2, 3, 128, requires_grad=True)
    k = torch.randn(2, 3, 128, requires_grad=True)
    q_weight = torch.randn(128, requires_grad=True)
    k_weight = torch.randn(128, requires_grad=True)
    cos = torch.randn(2, 3, 32, requires_grad=True)
    sin = torch.randn(2, 3, 32, requires_grad=True)
    q_out, k_out = selected.execute(
        q,
        k,
        q_weight,
        k_weight,
        cos,
        sin,
        1e-6,
        32,
        True,
        0,
        4,
    )
    expected_q, expected_k = _qk_norm_rope_reference(
        q,
        k,
        q_weight,
        k_weight,
        cos,
        sin,
        head_dim=32,
        interleave=True,
        head_start=0,
        local_heads=4,
    )
    assert q_out.dtype == q.dtype and k_out.dtype == k.dtype
    torch.testing.assert_close(q_out, expected_q)
    torch.testing.assert_close(k_out, expected_k)
    grad_q = torch.randn_like(q_out)
    grad_k = torch.randn_like(k_out)
    ((q_out * grad_q + k_out * grad_k).sum()).backward()

    reference_q = q.detach().clone().requires_grad_()
    reference_k = k.detach().clone().requires_grad_()
    reference_q_weight = q_weight.detach().clone().requires_grad_()
    reference_k_weight = k_weight.detach().clone().requires_grad_()
    reference_cos = cos.detach().clone().requires_grad_()
    reference_sin = sin.detach().clone().requires_grad_()
    reference_q_out, reference_k_out = _qk_norm_rope_reference(
        reference_q,
        reference_k,
        reference_q_weight,
        reference_k_weight,
        reference_cos,
        reference_sin,
        head_dim=32,
        interleave=True,
        head_start=0,
        local_heads=4,
    )
    (reference_q_out * grad_q + reference_k_out * grad_k).sum().backward()
    torch.testing.assert_close(q.grad, reference_q.grad)
    torch.testing.assert_close(k.grad, reference_k.grad)
    torch.testing.assert_close(q_weight.grad, reference_q_weight.grad)
    torch.testing.assert_close(k_weight.grad, reference_k_weight.grad)
    torch.testing.assert_close(cos.grad, reference_cos.grad)
    torch.testing.assert_close(sin.grad, reference_sin.grad)


def test_ascend_qk_rmsnorm_rope_falls_back_for_unsupported_inputs(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native QK norm-RoPE should not run for this input")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _qk_norm_rope_query()
    )
    assert selected.kernel_id == "ascend.qk_rmsnorm_rope"
    q = torch.randn(2, 4, 256).bfloat16()
    k = torch.randn_like(q)
    q_weight = torch.randn(256, dtype=torch.float64)
    k_weight = torch.randn(256, dtype=torch.float64)
    cos = torch.randn(2, 4, 32).bfloat16()
    sin = torch.randn(2, 4, 32).bfloat16()
    q_out, k_out = selected.execute(
        q, k, q_weight, k_weight, cos, sin, 1e-6, 32, False, 0, 8
    )
    expected_q, expected_k = _qk_norm_rope_reference(
        q, k, q_weight, k_weight, cos, sin, head_dim=32, local_heads=8
    )
    torch.testing.assert_close(q_out, expected_q)
    torch.testing.assert_close(k_out, expected_k)


# Weighted AdaRMSNorm: native RMSNorm with learned fp32 weight, eager FiLM.
def _weighted_adarmsnorm_query(
    *,
    dtype="bf16",
    weight_dtype=None,
    gamma_dtype=None,
    beta_dtype=None,
    batch=2,
    tokens=8,
    hidden=256,
):
    return KernelQuery.build(
        "weighted_adarmsnorm",
        dtype={
            "input": dtype,
            "weight": dtype if weight_dtype is None else weight_dtype,
            "gamma": dtype if gamma_dtype is None else gamma_dtype,
            "beta": dtype if beta_dtype is None else beta_dtype,
        },
        shape={"batch": batch, "tokens": tokens, "hidden": hidden},
    )


def _weighted_adarmsnorm_reference(x, weight, gamma, beta, eps=1e-6):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    weighted = normalized * weight.float()
    gamma_value = gamma.float()
    beta_value = beta.float()
    if x.dim() == 3:
        gamma_value = gamma_value.unsqueeze(1)
        beta_value = beta_value.unsqueeze(1)
    return ((1.0 + gamma_value) * weighted + beta_value).to(x.dtype)


@pytest.mark.parametrize(
    (
        "device",
        "npu",
        "dtype",
        "weight_dtype",
        "gamma_dtype",
        "beta_dtype",
        "batch",
        "tokens",
        "hidden",
        "eligible",
    ),
    [
        ("ascend:ascend910b", True, "bf16", None, None, None, 2, 8, 256, True),
        ("ascend:ascend910b", True, "fp16", None, None, None, 2, 8, 256, True),
        ("ascend:ascend910b", True, "fp32", None, None, None, 2, 8, 256, True),
        (
            "ascend:ascend910b",
            True,
            "bf16",
            "fp32",
            "fp16",
            "bf16",
            2,
            8,
            256,
            True,
        ),
        ("ascend:ascend910b", False, "bf16", None, None, None, 2, 8, 256, False),
        ("ascend:ascend910b", True, "fp64", None, None, None, 2, 8, 256, False),
        ("ascend:ascend910b", True, "bf16", "fp64", None, None, 2, 8, 256, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 0, 8, 256, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 2, 0, 256, False),
        ("ascend:ascend910b", True, "bf16", None, None, None, 2, 8, 0, False),
        ("cpu", True, "bf16", None, None, None, 2, 8, 256, False),
    ],
)
def test_ascend_weighted_adarmsnorm_selection(
    monkeypatch,
    device,
    npu,
    dtype,
    weight_dtype,
    gamma_dtype,
    beta_dtype,
    batch,
    tokens,
    hidden,
    eligible,
):
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=object if npu else None),
    )
    query = _weighted_adarmsnorm_query(
        dtype=dtype,
        weight_dtype=weight_dtype,
        gamma_dtype=gamma_dtype,
        beta_dtype=beta_dtype,
        batch=batch,
        tokens=tokens,
        hidden=hidden,
    )
    selected = Selector(build_catalog(), device=device).explain(query).selected
    assert (selected == "ascend.weighted_adarmsnorm") == eligible


@pytest.mark.parametrize(
    ("shape", "mod_batch", "dtypes"),
    [
        ((4, 256), 4, ("bf16", "bf16", "bf16", "bf16")),
        ((2, 3, 256), 2, ("bf16", "bf16", "bf16", "bf16")),
        ((2, 3, 256), 1, ("bf16", "bf16", "bf16", "bf16")),
        ((2, 3, 256), 2, ("bf16", "fp32", "fp16", "bf16")),
    ],
)
def test_ascend_weighted_adarmsnorm_execution(monkeypatch, shape, mod_batch, dtypes):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=_fake_npu_rms_norm(calls)),
    )
    torch_dtypes = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    x_dtype, weight_dtype, gamma_dtype, beta_dtype = (
        torch_dtypes[name] for name in dtypes
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _weighted_adarmsnorm_query(
            dtype=dtypes[0],
            weight_dtype=dtypes[1],
            gamma_dtype=dtypes[2],
            beta_dtype=dtypes[3],
            batch=shape[0],
            tokens=shape[0] * shape[1] if len(shape) == 3 else shape[0],
            hidden=shape[-1],
        )
    )
    assert selected.kernel_id == "ascend.weighted_adarmsnorm"
    x = torch.randn(*shape).to(x_dtype)
    weight = torch.randn(shape[-1]).to(weight_dtype)
    gamma = torch.randn(mod_batch, shape[-1]).to(gamma_dtype)
    beta = torch.randn(mod_batch, shape[-1]).to(beta_dtype)
    out = selected.execute(x, weight, gamma, beta, 1e-6)
    expected = _weighted_adarmsnorm_reference(x, weight, gamma, beta)
    assert out.dtype == x.dtype
    assert out.shape == x.shape
    torch.testing.assert_close(out, expected)
    rows = x.numel() // shape[-1]
    assert calls == [((rows, shape[-1]), (shape[-1],), torch.float32, torch.float32)]


def test_ascend_weighted_adarmsnorm_training_uses_reference(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native weighted AdaRMSNorm should not run in training")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _weighted_adarmsnorm_query(dtype="fp32", batch=2, tokens=6, hidden=128)
    )
    assert selected.kernel_id == "ascend.weighted_adarmsnorm"
    x = torch.randn(2, 3, 128, requires_grad=True)
    weight = torch.randn(128, requires_grad=True)
    gamma = torch.randn(2, 128, requires_grad=True)
    beta = torch.randn(2, 128, requires_grad=True)
    out = selected.execute(x, weight, gamma, beta, 1e-6)
    expected = _weighted_adarmsnorm_reference(x, weight, gamma, beta)
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, expected)
    grad = torch.randn_like(out)
    (out * grad).sum().backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_gamma = gamma.detach().clone().requires_grad_()
    reference_beta = beta.detach().clone().requires_grad_()
    reference_out = _weighted_adarmsnorm_reference(
        reference_x, reference_weight, reference_gamma, reference_beta
    )
    (reference_out * grad).sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)
    torch.testing.assert_close(gamma.grad, reference_gamma.grad)
    torch.testing.assert_close(beta.grad, reference_beta.grad)


def test_ascend_weighted_adarmsnorm_falls_back_for_unsupported_inputs(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Native weighted AdaRMSNorm should not run for this input")

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=unexpected)
    )
    selected = Selector(build_catalog(), device="ascend:ascend910b").select(
        _weighted_adarmsnorm_query()
    )
    assert selected.kernel_id == "ascend.weighted_adarmsnorm"
    x = torch.randn(2, 3, 256).bfloat16()
    weight = torch.randn(256, dtype=torch.float64)
    gamma = torch.randn(2, 256).bfloat16()
    beta = torch.randn(2, 256).bfloat16()
    out = selected.execute(x, weight, gamma, beta, 1e-6)
    expected = _weighted_adarmsnorm_reference(x, weight, gamma, beta)
    torch.testing.assert_close(out, expected)
