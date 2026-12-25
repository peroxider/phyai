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
from phyai.runtime import DeviceGraph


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


def check_gqa(selector, device, *, causal: bool) -> dict:
    batch, length, heads, kv_heads, dim = 2, 31, 8, 2, 128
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
    ]
    rms, norm, gemm, attention, activation, rope = selections = [
        selector.select(q) for q in queries
    ]
    expected_native = (
        {
            "rmsnorm": "ascend.rmsnorm",
            "layernorm": "ascend.layernorm",
            "activation": "ascend.activation.silu_and_mul",
            "rope": "ascend.rope",
        }
        if device.type == "npu"
        else {}
    )
    for name, selection in (
        ("rmsnorm", rms),
        ("layernorm", norm),
        ("activation", activation),
        ("rope", rope),
    ):
        expected = expected_native.get(name)
        if expected is not None and selection.kernel_id != expected:
            raise RuntimeError(f"Native {name} unavailable: {selection.kernel_id}")
    expected_attention = (
        "ascend.attention" if device.type == "npu" else "sdpa.attention"
    )
    if attention.kernel_id != expected_attention:
        raise RuntimeError(
            f"Expected {expected_attention}, selected {attention.kernel_id}"
        )
    backend = attention.execute()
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
    linear = SimpleNamespace(weight=w.to(device))
    positions = torch.arange(32, dtype=torch.int32)
    angles = torch.randn((32, 32), generator=rng)
    cache_cpu = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    cache = cache_cpu.to(device)

    def run(x):
        with RequireDevice(device):
            q = x.view(1, 32, 4, 64)
            gate_up = x.repeat(1, 2)
            q_rope = x.view(32, 4, 64)
            k_rope = q_rope
            q_out, k_out = rope.execute(positions.to(device), q_rope, k_rope, cache)
            return (
                rms.execute(x, weight, 1e-5),
                norm.execute(x, weight, None, 1e-5),
                gemm.execute(linear, x, None),
                backend.forward(layer, q, q, q, ctx).reshape_as(x),
                activation.execute(gate_up),
                q_out,
                k_out,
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
        expected = (
            torch.nn.functional.rms_norm(xf, (256,), scale.float(), 1e-5),
            torch.nn.functional.layer_norm(xf, (256,), scale.float(), None, 1e-5),
            xf @ w.float().T,
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
            .transpose(1, 2)
            .reshape_as(xf),
            torch.nn.functional.silu(gate.float()) * up.float(),
            rope_q.float(),
            rope_k.float(),
        )
        for result, reference in zip(outputs, expected, strict=True):
            if result.device != device or result.dtype != torch.bfloat16:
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
    return {
        "device": str(device),
        "torch": torch.__version__,
        "kernels": [s.kernel_id for s in selections],
        "gqa": [check_gqa(selector, device, causal=c) for c in (True, False)],
        "graph_replays": 6 if device.type == "npu" else 0,
    }


def runtime_versions(device):
    versions = {"torch": str(torch.__version__)}
    if device.type == "npu":
        import torch_npu
        from torch_npu.npu.utils import get_cann_version

        versions["torch_npu"] = str(torch_npu.__version__)
        for component in ("CANN", "HCCL", "DRIVER", "OPP"):
            try:
                versions[component] = get_cann_version(component) or None
            except (RuntimeError, ValueError):
                versions[component] = None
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
