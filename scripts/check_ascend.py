"""Check selected inference kernels and native graph replay on a bound NPU."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from phyai.device import bind_device, reject_npu_cpu_fallback
from phyai.kernel.bootstrap import initialize_kernel_system
from phyai.kernel.types import KernelQuery
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.nocache.base import AttnCtx, AttnMetadata
from phyai.layers.rotary_embedding import apply_rope, gather_cos_sin
from phyai.runtime import DeviceGraph, runtime_versions as software_versions


class RequireDevice(TorchDispatchMode):
    """Reject visible tensor transfers during execution, including intermediate ones."""

    def __init__(self, target):
        super().__init__()
        self.target = target

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        for tensor in tree_leaves((args, kwargs)):
            if isinstance(tensor, torch.Tensor) and tensor.device != self.target:
                raise RuntimeError(
                    f"{func} consumed {tensor.device}, expected {self.target}"
                )
        if (
            self.target.type != "cpu"
            and func == torch.ops.aten._local_scalar_dense.default
        ):
            raise RuntimeError("Unexpected device scalar transfer to host")
        result = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(result):
            if isinstance(tensor, torch.Tensor) and tensor.device != self.target:
                raise RuntimeError(
                    f"{func} returned {tensor.device}, expected {self.target}"
                )
        return result


def adarms_reference(x, modulation, eps=1e-6):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    scale, shift, gate = modulation.chunk(3, dim=-1)
    out = (normalized * (1 + scale.float()) + shift.float()).to(x.dtype)
    return out, gate.to(x.dtype)


def rmsnorm_silu_mul_reference(x, gate, weight, eps=1e-5):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    normed = (normalized * weight.float()).to(x.dtype)
    return normed * torch.nn.functional.silu(gate.float()).to(x.dtype)


def rmsnorm_cast_affine_reference(x, weight, eps=1e-5):
    promoted = x.float()
    normalized = promoted * torch.rsqrt(
        promoted.square().mean(dim=-1, keepdim=True) + eps
    )
    return normalized.to(x.dtype) * weight


def layernorm_gated_residual_reference(x, branch, gate, weight, bias, eps=1e-5):
    updated = (x + branch * gate.unsqueeze(1)).contiguous()
    normalized = torch.nn.functional.layer_norm(
        updated.float(),
        (x.shape[-1],),
        weight.float(),
        None if bias is None else bias.float(),
        eps,
    ).to(x.dtype)
    return normalized.contiguous(), updated


def layernorm_modulate_reference(x, shift, scale, eps=1e-6, residual=None):
    updated = x if residual is None else x + residual
    normalized = torch.nn.functional.layer_norm(
        updated.float(), (updated.shape[-1],), eps=eps
    ).to(x.dtype)
    return normalized * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), updated


def weighted_adarmsnorm_reference(x, weight, gamma, beta, eps=1e-6):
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


def qk_rmsnorm_rope_reference(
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


def check_gqa(
    selector,
    device,
    *,
    causal: bool,
    batch: int = 2,
    length: int = 31,
    heads: int = 8,
    kv_heads: int = 2,
    dim: int = 128,
) -> dict:
    kv_length = length if causal else length + 13
    selection = selector.select(
        KernelQuery.build(
            "attention",
            dtype=dict(input="bf16", key="bf16", value="bf16"),
            shape=dict(
                tokens=batch * length,
                kv_tokens=batch * kv_length,
                heads=heads,
                kv_heads=kv_heads,
                head_dim=dim,
            ),
            attrs=dict(
                layout="padded",
                causal=causal,
                mask_kind=None,
                has_attn_bias=False,
                sliding_window=None,
                logits_soft_cap=None,
            ),
        )
    )
    if device.type == "npu" and selection.kernel_id != "ascend.attention":
        raise RuntimeError(f"Native GQA unavailable: {selection.kernel_id}")
    backend = selection.execute()
    if device.type == "npu" and not backend.supports_capture():
        raise RuntimeError("Native Ascend attention is not graph-capture capable")
    mode, layout = AttnMode.PREFILL, AttnLayout.PADDED_4D
    meta = AttnMetadata(
        mode=mode, layout=layout, batch_size=batch, num_query_tokens=batch * length
    )
    ctx = AttnCtx(backend, backend.init_forward_metadata(meta), mode, layout)
    layer = SimpleNamespace(
        causal=causal,
        sliding_window=None,
        scale=dim**-0.5,
        logits_soft_cap=None,
        num_heads=heads,
        num_kv_heads=kv_heads,
    )
    rng = torch.Generator().manual_seed(2027)
    q = torch.randn(batch, length, heads, dim, generator=rng).bfloat16()
    k, v = torch.randn(2, batch, kv_length, kv_heads, dim, generator=rng).bfloat16()

    def run(q, k, v):
        with RequireDevice(device):
            return backend.forward(layer, q, k, v, ctx)

    def verify(output, query):
        if output.device != device or output.dtype != q.dtype:
            raise RuntimeError("Unexpected GQA output placement or dtype")
        expected = torch.nn.functional.scaled_dot_product_attention(
            query.float().transpose(1, 2),
            k.float().transpose(1, 2),
            v.float().transpose(1, 2),
            is_causal=causal,
            enable_gqa=True,
            scale=layer.scale,
        ).transpose(1, 2)
        torch.testing.assert_close(
            output.cpu().float(), expected, atol=0.025, rtol=0.025
        )

    inputs = dict(q=q.to(device), k=k.to(device), v=v.to(device))
    output = run(**inputs)
    verify(output, q)
    if device.type == "npu":
        graph = DeviceGraph()
        try:
            graph.capture(run, inputs)
            for query in (q, -q):
                verify(graph.replay({**inputs, "q": query.to(device)}), query)
        finally:
            graph.reset()
    return dict(kernel=selection.kernel_id, causal=causal, query=length, kv=kv_length)


@torch.inference_mode()
def check(device: torch.device) -> dict:
    selector = initialize_kernel_system(device=device)
    dtype = {"input": "bf16", "weight": "bf16"}
    dims = {"tokens": 32, "hidden": 256}
    queries = [
        KernelQuery.build(
            "rmsnorm", dtype=dtype, shape=dims, attrs={"variant": "standard", "rank": 2}
        ),
        KernelQuery.build("layernorm", dtype=dtype, shape=dims, attrs={"bias": False}),
        KernelQuery.build(
            "gemm",
            dtype={**dtype, "output": "bf16"},
            shape={"M": 32, "N": 256, "K": 256},
            quant={"format": "bf16"},
            attrs={"bias": False},
        ),
        KernelQuery.build(
            "attention",
            dtype={"input": "bf16", "key": "bf16", "value": "bf16"},
            shape={
                "tokens": 32,
                "kv_tokens": 32,
                "heads": 4,
                "kv_heads": 4,
                "head_dim": 64,
            },
            attrs={"causal": False, "layout": "padded"},
        ),
        KernelQuery.build(
            "activation",
            dtype={"input": "bf16"},
            shape={"tokens": 32, "hidden": 512},
            attrs={"activation": "silu", "gated": True},
        ),
        KernelQuery.build(
            "activation",
            dtype={"input": "bf16"},
            shape={"tokens": 32, "hidden": 256},
            attrs={"activation": "gelu", "gated": True},
        ),
        KernelQuery.build(
            "activation",
            dtype={"input": "bf16"},
            shape={"tokens": 32, "hidden": 256},
            attrs={"activation": "gelu_tanh", "gated": True},
        ),
        KernelQuery.build(
            "activation",
            dtype={"input": "fp32"},
            shape={"tokens": 32, "hidden": 256},
            attrs={"activation": "silu", "gated": False},
        ),
        KernelQuery.build(
            "rope",
            dtype={"input": "bf16"},
            shape={
                "tokens": 32,
                "head_dim": 64,
                "rotary_dim": 64,
                "heads_q": 4,
                "heads_k": 4,
            },
            attrs={"rope_type": "default", "interleave": False, "rank": 3},
        ),
        KernelQuery.build(
            "rope_precomputed",
            dtype={"input": "bf16", "cos": "bf16", "sin": "bf16"},
            shape={
                "batch": 1,
                "tokens": 32,
                "head_dim": 64,
                "rotary_dim": 64,
                "heads_q": 4,
                "heads_k": 4,
            },
            attrs={"interleave": False},
        ),
        KernelQuery.build(
            "rope_precomputed_k",
            dtype={"input": "bf16", "cos": "bf16", "sin": "bf16"},
            shape={
                "batch": 1,
                "tokens": 32,
                "head_dim": 64,
                "rotary_dim": 64,
                "heads_k": 4,
            },
            attrs={"interleave": False},
        ),
        KernelQuery.build(
            "rmsnorm_add",
            dtype={"input": "bf16", "weight": "bf16", "residual": "bf16"},
            shape=dims,
            attrs={"variant": "rms"},
        ),
        KernelQuery.build(
            "adarmsnorm",
            dtype={"input": "bf16", "modulation": "bf16"},
            shape={"tokens": 32, "hidden": 256, "cond_dim": 256},
        ),
        KernelQuery.build(
            "rmsnorm_silu_mul",
            dtype={"input": "bf16", "weight": "fp32"},
            shape={"tokens": 32, "hidden": 256},
        ),
        KernelQuery.build(
            "rmsnorm_cast_affine",
            dtype=dtype,
            shape=dims,
            attrs={"rank": 2},
        ),
        KernelQuery.build(
            "layernorm_gated_residual",
            dtype={
                "input": "bf16",
                "branch": "bf16",
                "gate": "bf16",
                "weight": "fp32",
            },
            shape=dims,
            attrs={"bias": False},
        ),
        KernelQuery.build(
            "layernorm_modulate",
            dtype={"input": "bf16", "shift": "bf16", "scale": "bf16"},
            shape={"batch": 1, "tokens": 32, "hidden": 256},
            attrs={"residual": False},
        ),
        KernelQuery.build(
            "qk_rmsnorm_rope",
            dtype={
                "input": "bf16",
                "weight": "bf16",
                "cos": "bf16",
                "sin": "bf16",
            },
            shape={
                "batch": 1,
                "tokens": 32,
                "hidden": 256,
                "head_dim": 32,
                "local_heads": 3,
            },
            attrs={"interleave": False, "head_start": 2},
        ),
        KernelQuery.build(
            "weighted_adarmsnorm",
            dtype={
                "input": "bf16",
                "weight": "bf16",
                "gamma": "bf16",
                "beta": "bf16",
            },
            shape={"batch": 2, "tokens": 32, "hidden": 256},
        ),
    ]
    (
        rms,
        norm,
        gemm,
        attention,
        activation,
        gelu_activation,
        gelu_tanh_activation,
        silu_activation,
        rope,
        rope_precomputed,
        rope_precomputed_k,
        rmsnorm_add,
        adarmsnorm,
        rmsnorm_silu_mul,
        rmsnorm_cast_affine,
        layernorm_gated_residual,
        layernorm_modulate,
        qk_rmsnorm_rope,
        weighted_adarmsnorm,
    ) = selections = [selector.select(q) for q in queries]
    expected_native = (
        {
            "rmsnorm": "ascend.rmsnorm",
            "layernorm": "ascend.layernorm",
            "activation": "ascend.activation.silu_and_mul",
            "gelu_activation": "ascend.activation.gelu_and_mul",
            "gelu_tanh_activation": "ascend.activation.gelu_tanh_and_mul",
            "silu_activation": "ascend.activation.silu",
            "rope": "ascend.rope",
            "rope_precomputed": "ascend.rope_precomputed",
            "rope_precomputed_k": "ascend.rope_precomputed_k",
            "rmsnorm_add": "ascend.rmsnorm_add",
            "adarmsnorm": "ascend.adarmsnorm",
            "rmsnorm_silu_mul": "ascend.rmsnorm_silu_mul",
            "rmsnorm_cast_affine": "ascend.rmsnorm_cast_affine",
            "layernorm_gated_residual": "ascend.layernorm_gated_residual",
            "layernorm_modulate": "ascend.layernorm_modulate",
            "qk_rmsnorm_rope": "ascend.qk_rmsnorm_rope",
            "weighted_adarmsnorm": "ascend.weighted_adarmsnorm",
        }
        if device.type == "npu"
        else {}
    )
    for name, selection in (
        ("rmsnorm", rms),
        ("layernorm", norm),
        ("activation", activation),
        ("gelu_activation", gelu_activation),
        ("gelu_tanh_activation", gelu_tanh_activation),
        ("silu_activation", silu_activation),
        ("rope", rope),
        ("rope_precomputed", rope_precomputed),
        ("rope_precomputed_k", rope_precomputed_k),
        ("rmsnorm_add", rmsnorm_add),
        ("adarmsnorm", adarmsnorm),
        ("rmsnorm_silu_mul", rmsnorm_silu_mul),
        ("rmsnorm_cast_affine", rmsnorm_cast_affine),
        ("layernorm_gated_residual", layernorm_gated_residual),
        ("layernorm_modulate", layernorm_modulate),
        ("qk_rmsnorm_rope", qk_rmsnorm_rope),
        ("weighted_adarmsnorm", weighted_adarmsnorm),
    ):
        expected = expected_native.get(name)
        if expected is not None and selection.kernel_id != expected:
            raise RuntimeError(f"Native {name} unavailable: {selection.kernel_id}")
    expected_rope_precomputed = (
        "ascend.rope_precomputed" if device.type == "npu" else "torch.rope_precomputed"
    )
    if rope_precomputed.kernel_id != expected_rope_precomputed:
        raise RuntimeError(
            f"Expected {expected_rope_precomputed}, selected {rope_precomputed.kernel_id}"
        )
    expected_rope_precomputed_k = (
        "ascend.rope_precomputed_k"
        if device.type == "npu"
        else "torch.rope_precomputed_k"
    )
    if rope_precomputed_k.kernel_id != expected_rope_precomputed_k:
        raise RuntimeError(
            f"Expected {expected_rope_precomputed_k}, "
            f"selected {rope_precomputed_k.kernel_id}"
        )
    expected_rmsnorm_add = (
        "ascend.rmsnorm_add" if device.type == "npu" else "torch.rmsnorm_add"
    )
    if rmsnorm_add.kernel_id != expected_rmsnorm_add:
        raise RuntimeError(
            f"Expected {expected_rmsnorm_add}, selected {rmsnorm_add.kernel_id}"
        )
    expected_adarmsnorm = (
        "ascend.adarmsnorm" if device.type == "npu" else "torch.adarmsnorm"
    )
    if adarmsnorm.kernel_id != expected_adarmsnorm:
        raise RuntimeError(
            f"Expected {expected_adarmsnorm}, selected {adarmsnorm.kernel_id}"
        )
    expected_rmsnorm_silu_mul = (
        "ascend.rmsnorm_silu_mul" if device.type == "npu" else "torch.rmsnorm_silu_mul"
    )
    if rmsnorm_silu_mul.kernel_id != expected_rmsnorm_silu_mul:
        raise RuntimeError(
            f"Expected {expected_rmsnorm_silu_mul}, "
            f"selected {rmsnorm_silu_mul.kernel_id}"
        )
    expected_rmsnorm_cast_affine = (
        "ascend.rmsnorm_cast_affine"
        if device.type == "npu"
        else "torch.rmsnorm_cast_affine"
    )
    if rmsnorm_cast_affine.kernel_id != expected_rmsnorm_cast_affine:
        raise RuntimeError(
            f"Expected {expected_rmsnorm_cast_affine}, "
            f"selected {rmsnorm_cast_affine.kernel_id}"
        )
    expected_layernorm_gated_residual = (
        "ascend.layernorm_gated_residual"
        if device.type == "npu"
        else "torch.layernorm_gated_residual"
    )
    if layernorm_gated_residual.kernel_id != expected_layernorm_gated_residual:
        raise RuntimeError(
            f"Expected {expected_layernorm_gated_residual}, "
            f"selected {layernorm_gated_residual.kernel_id}"
        )
    expected_layernorm_modulate = (
        "ascend.layernorm_modulate"
        if device.type == "npu"
        else "torch.layernorm_modulate"
    )
    if layernorm_modulate.kernel_id != expected_layernorm_modulate:
        raise RuntimeError(
            f"Expected {expected_layernorm_modulate}, "
            f"selected {layernorm_modulate.kernel_id}"
        )
    expected_qk_rmsnorm_rope = (
        "ascend.qk_rmsnorm_rope" if device.type == "npu" else "torch.qk_rmsnorm_rope"
    )
    if qk_rmsnorm_rope.kernel_id != expected_qk_rmsnorm_rope:
        raise RuntimeError(
            f"Expected {expected_qk_rmsnorm_rope}, selected {qk_rmsnorm_rope.kernel_id}"
        )
    expected_weighted_adarmsnorm = (
        "ascend.weighted_adarmsnorm"
        if device.type == "npu"
        else "torch.weighted_adarmsnorm"
    )
    if weighted_adarmsnorm.kernel_id != expected_weighted_adarmsnorm:
        raise RuntimeError(
            f"Expected {expected_weighted_adarmsnorm}, "
            f"selected {weighted_adarmsnorm.kernel_id}"
        )
    expected_attention = (
        "ascend.attention" if device.type == "npu" else "sdpa.attention"
    )
    if attention.kernel_id != expected_attention:
        raise RuntimeError(
            f"Expected {expected_attention}, selected {attention.kernel_id}"
        )
    backend = attention.execute()
    if device.type == "npu" and not backend.supports_capture():
        raise RuntimeError("Native Ascend attention is not graph-capture capable")
    mode, layout = AttnMode.PREFILL, AttnLayout.PADDED_4D
    meta = AttnMetadata(mode=mode, layout=layout, batch_size=1, num_query_tokens=32)
    ctx = AttnCtx(backend, backend.init_forward_metadata(meta), mode, layout)
    layer = SimpleNamespace(
        causal=False,
        sliding_window=None,
        scale=0.125,
        logits_soft_cap=None,
        num_heads=4,
        num_kv_heads=4,
    )
    rng = torch.Generator().manual_seed(2027)
    x = torch.randn(32, 256, generator=rng).bfloat16()
    scale = torch.randn(256, generator=rng).bfloat16()
    w = (torch.randn(256, 256, generator=rng) / 16).bfloat16()
    weight = scale.to(device)
    gated_weight_cpu = scale.float()
    gated_weight = gated_weight_cpu.to(device)
    linear = SimpleNamespace(weight=w.to(device))
    positions = torch.arange(32, dtype=torch.int32)
    positions_device = positions.to(device)
    angles = torch.randn((32, 32), generator=rng)
    cache_cpu = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    cache = cache_cpu.to(device)
    cos_cpu, sin_cpu = gather_cos_sin(cache_cpu, positions)
    cos_pre_cpu = cos_cpu.to(torch.bfloat16)
    sin_pre_cpu = sin_cpu.to(torch.bfloat16)
    cos_pre = cos_pre_cpu.to(device).view(1, 32, 1, 64)
    sin_pre = sin_pre_cpu.to(device).view(1, 32, 1, 64)
    qk_cos_cpu = torch.randn((1, 32, 32), generator=rng).bfloat16()
    qk_sin_cpu = torch.randn((1, 32, 32), generator=rng).bfloat16()
    qk_cos = qk_cos_cpu.to(device)
    qk_sin = qk_sin_cpu.to(device)

    def run(x):
        with RequireDevice(device):
            q = x.view(1, 32, 4, 64)
            gate_up = x.repeat(1, 2)
            xf = x.float()
            q_rope = x.view(32, 4, 64)
            k_rope = q_rope
            q_out, k_out = rope.execute(positions_device, q_rope, k_rope, cache)
            pre_q, pre_k = rope_precomputed.execute(q, q, cos_pre, sin_pre, 64)
            k_only = rope_precomputed_k.execute(q, cos_pre, sin_pre, 64)
            add_norm, add_residual = rmsnorm_add.execute(
                x.clone(), x.clone(), weight, 1e-5
            )
            modulation = x.repeat(1, 3)
            ada_out, ada_gate = adarmsnorm.execute(x, modulation, 1e-6)
            gated = rmsnorm_silu_mul.execute(x, x, gated_weight, 1e-5)
            x3 = x.view(2, 16, 256)
            gate3 = x3[:, 0, :].contiguous()
            shift = x3[:, 1, :].contiguous()
            mod_scale = x3[:, 2, :].contiguous()
            cast_affine = rmsnorm_cast_affine.execute(x, weight, 1e-5)
            gated_norm, gated_updated = layernorm_gated_residual.execute(
                x3, x3, gate3, gated_weight, None, 1e-5
            )
            mod_out, mod_updated = layernorm_modulate.execute(
                x3, shift, mod_scale, 1e-6, None
            )
            qk_input = x.view(1, 32, 256)
            qk_k_input = qk_input.flip(-1)
            ada_weighted_out = weighted_adarmsnorm.execute(
                x3, weight, x[:1], x[1:2], 1e-6
            )
            qk_q_out, qk_k_out = qk_rmsnorm_rope.execute(
                qk_input,
                qk_k_input,
                weight,
                weight,
                qk_cos,
                qk_sin,
                1e-6,
                32,
                False,
                2,
                3,
            )
            return (
                rms.execute(x, weight, 1e-5),
                norm.execute(x, weight, None, 1e-5),
                gemm.execute(linear, x, None),
                backend.forward(layer, q, q, q, ctx).reshape_as(x),
                activation.execute(gate_up),
                gelu_activation.execute(gate_up),
                gelu_tanh_activation.execute(gate_up),
                silu_activation.execute(xf),
                q_out,
                k_out,
                pre_q,
                pre_k,
                k_only,
                add_norm,
                add_residual,
                ada_out,
                ada_gate,
                gated,
                cast_affine,
                gated_norm,
                gated_updated,
                mod_out,
                mod_updated,
                ada_weighted_out,
                qk_q_out,
                qk_k_out,
            )

    def verify(inputs, outputs):
        xf = inputs.float()
        q = xf.view(1, 32, 4, 64).transpose(1, 2)
        gate_up = inputs.repeat(1, 2)
        gate, up = gate_up.chunk(2, dim=-1)
        q_rope = inputs.view(32, 4, 64)
        cos, sin = gather_cos_sin(cache_cpu, positions)
        rope_q, rope_k = apply_rope(
            q_rope, q_rope, cos, sin, interleave=False, rotary_dim=64
        )
        pre_q = inputs.view(1, 32, 4, 64)
        pre_q, pre_k = apply_rope(
            pre_q,
            pre_q,
            cos_pre_cpu.view(1, 32, 64),
            sin_pre_cpu.view(1, 32, 64),
            interleave=False,
            rotary_dim=64,
        )
        add_residual = inputs.clone()
        add_residual.add_(inputs)
        add_norm = (
            torch.nn.functional.rms_norm(
                add_residual.float(), (256,), scale.float(), 1e-5
            )
            .to(add_residual.dtype)
            .float()
        )
        ada_out, ada_gate = adarms_reference(inputs, inputs.repeat(1, 3))
        gated_ref = rmsnorm_silu_mul_reference(inputs, inputs, gated_weight_cpu, 1e-5)
        input3 = inputs.view(2, 16, 256)
        gate3 = input3[:, 0, :].contiguous()
        shift = input3[:, 1, :].contiguous()
        mod_scale = input3[:, 2, :].contiguous()
        cast_affine_ref = rmsnorm_cast_affine_reference(inputs, scale, 1e-5)
        gated_norm_ref, gated_updated_ref = layernorm_gated_residual_reference(
            input3, input3, gate3, gated_weight_cpu, None
        )
        mod_out_ref, mod_updated_ref = layernorm_modulate_reference(
            input3, shift, mod_scale, 1e-6, None
        )
        ada_weighted_ref = weighted_adarmsnorm_reference(
            input3, scale, inputs[:1], inputs[1:2], 1e-6
        )
        qk_input = inputs.view(1, 32, 256)
        qk_k_input = qk_input.flip(-1)
        qk_q_ref, qk_k_ref = qk_rmsnorm_rope_reference(
            qk_input,
            qk_k_input,
            scale,
            scale,
            qk_cos_cpu,
            qk_sin_cpu,
            head_dim=32,
            interleave=False,
            head_start=2,
            local_heads=3,
        )
        expected = (
            torch.nn.functional.rms_norm(xf, (256,), scale.float(), 1e-5),
            torch.nn.functional.layer_norm(xf, (256,), scale.float(), None, 1e-5),
            xf @ w.float().T,
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
            .transpose(1, 2)
            .reshape_as(xf),
            torch.nn.functional.silu(gate.float()) * up.float(),
            torch.nn.functional.gelu(gate.float(), approximate="none") * up.float(),
            torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float(),
            torch.nn.functional.silu(xf),
            rope_q.float(),
            rope_k.float(),
            pre_q.float(),
            pre_k.float(),
            pre_k.float(),
            add_norm,
            add_residual.float(),
            ada_out.float(),
            ada_gate.float(),
            gated_ref.float(),
            cast_affine_ref.float(),
            gated_norm_ref.float(),
            gated_updated_ref.float(),
            mod_out_ref.float(),
            mod_updated_ref.float(),
            ada_weighted_ref.float(),
            qk_q_ref.float(),
            qk_k_ref.float(),
        )
        expected_dtypes = [torch.bfloat16] * len(expected)
        # Plain SiLU takes an fp32 input and keeps that output dtype.
        expected_dtypes[7] = torch.float32
        for result, reference, expected_dtype in zip(
            outputs, expected, expected_dtypes, strict=True
        ):
            if result.device != device or result.dtype != expected_dtype:
                raise RuntimeError("Unexpected kernel output placement or dtype")
            torch.testing.assert_close(
                result.cpu().float(), reference, atol=0.025, rtol=0.025
            )

    sample = x.to(device)
    outputs = run(sample)
    verify(x, outputs)
    if device.type == "npu":
        graph = DeviceGraph()
        try:
            graph.capture(run, {"x": sample})
            for inputs in (x, -x):
                verify(inputs, graph.replay({"x": inputs.to(device)}))
        finally:
            graph.reset()
    profile = selector.device
    result = {
        "device": str(device),
        "profile": {"vendor": profile.vendor, "arch": profile.arch},
        "torch": torch.__version__,
        "kernels": [s.kernel_id for s in selections],
        "gqa": [check_gqa(selector, device, causal=c) for c in (True, False)],
        "graph_replays": 8 if device.type == "npu" else 0,
    }
    if device.type == "npu":
        result["gqa_long_causal"] = check_gqa(
            selector,
            device,
            causal=True,
            batch=1,
            length=2049,
            heads=1,
            kv_heads=1,
            dim=64,
        )
    return result


def runtime_versions(device):
    versions = software_versions(device)
    repo = Path(__file__).resolve().parents[1]
    try:
        versions["phyai_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
        versions["dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=repo, stderr=subprocess.DEVNULL
            )
        )
    except (OSError, subprocess.CalledProcessError):
        versions.setdefault("phyai_sha", None)
        versions["dirty"] = None
    return versions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    with reject_npu_cpu_fallback(args.device):
        device = bind_device(args.device)
        result = dict(
            run_id=args.run_id, versions=runtime_versions(device), **check(device)
        )
    data = json.dumps(result, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)
