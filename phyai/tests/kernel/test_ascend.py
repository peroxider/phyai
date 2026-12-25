"""Ascend selector and adapter contracts, runnable without CANN."""

import sys
from types import SimpleNamespace

import pytest
import torch

from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.nocache.base import AttnCtx, AttnMetadata
from phyai.layers.rotary_embedding import apply_rope, gather_cos_sin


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
        dict(shape={"tokens": 3000, "kv_tokens": 3000}, attrs={"causal": True}),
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
        sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=object)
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
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=object)
    )
    assert (
        Selector(build_catalog(), device="cpu").explain(_attention_query()).selected
        == "sdpa.attention"
    )


@pytest.mark.parametrize("causal", [True, False])
def test_ascend_attention_gqa_contract(monkeypatch, causal):
    length = 32 if causal else 49

    def fused(q, k, v, heads, layout, *, atten_mask, scale, keep_prob, sparse_mode):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert (heads, layout, scale, keep_prob, sparse_mode) == (
            8,
            "BSND",
            0.09,
            1.0,
            0,
        )
        assert (atten_mask is not None) == causal
        mask = None if atten_mask is None else ~atten_mask
        result = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=scale,
            attn_mask=mask,
            enable_gqa=True,
        )
        return result.transpose(1, 2), None

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=fused)
    )
    selector = Selector(build_catalog(), device="ascend:ascend910b")
    selected = selector.select(
        _attention_query(shape={"kv_tokens": length}, attrs={"causal": causal})
    )
    assert selected.kernel_id == "ascend.attention"
    backend = selected.execute()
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
    values = {"npu_swiglu": object, "npu_gelu_mul": object, "npu_silu": object}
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
        ("silu", False, 512, "fp32", "npu_silu", "torch.activation.silu"),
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
    capabilities = {"npu_swiglu": object, "npu_gelu_mul": object, "npu_silu": object}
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
    def layernorm_eval(input, normalized_shape, weight, bias_tensor, eps):
        return torch.nn.functional.layer_norm(
            input, tuple(normalized_shape), weight, bias_tensor, eps
        )

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_layer_norm_eval=layernorm_eval)
    )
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
