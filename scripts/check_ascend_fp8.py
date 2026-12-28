"""Check Ascend 950 dense W8A8 E4M3 quantization and graph replay.

CPU mode validates dispatch, spec loading, and kernel selection contracts.
NPU mode additionally runs the real ``npu_dynamic_quant``/``_scaled_mm`` path,
TP scale layouts, edge shapes, and graph capture after an in-place weight
update.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from phyai.device import bind_device, reject_npu_cpu_fallback
from phyai.engine_config import DenseParallelConfig, ParallelConfig
from phyai.kernel.bootstrap import initialize_kernel_system
from phyai.kernel.config import KernelConfig
from phyai.kernel.policy import Policy
from phyai.kernel.quantization import quantization_profile
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery, PhysicalSignature
from phyai.layers.linear.backends.ascend import gemm_fp8_per_channel
from phyai.layers.linear.layers import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from phyai.layers.quant import (
    Fp8OnlineSpec,
    Granularity,
    QDType,
    QuantScheme,
    TensorQuant,
)
from phyai.layers.quant.materialize import materialize
from phyai.parallel.layout import build_rank_layout
from phyai.parallel.mesh import Mesh
from phyai.parallel.state import _meshes, register_mesh
from phyai.runtime import DeviceGraph
from phyai.weights.loader import WeightLoadSession

if __package__:
    from .check_ascend import runtime_versions as check_versions
else:
    from check_ascend import runtime_versions as check_versions

_FP8_SIGNATURE = PhysicalSignature(
    format="fp8_e4m3",
    granularity="per_channel",
    scale_dtype="fp32",
    storage_dtype="fp8_e4m3",
)
_FP8_POLICY = {
    "schema": "phyai.kernel/v1",
    "profile": "static",
    "quantization": {
        "method": "rtn",
        "stage": "load",
        "default": {
            "weight": {"dtype": "fp8_e4m3", "granularity": "per_channel"},
            "input": {
                "dtype": "fp8_e4m3",
                "granularity": "per_channel",
                "dynamic": True,
            },
        },
    },
}


def _scheme() -> QuantScheme:
    return QuantScheme(
        weight=TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL),
        input=TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=True),
        online=True,
    )


def _reference_scale(weight: torch.Tensor) -> torch.Tensor:
    scale = weight.float().abs().amax(dim=1) / 448.0
    return torch.where(scale == 0, torch.ones_like(scale), scale)


def _reference_quant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (
        (weight.float() / scale.unsqueeze(1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )


def _load(layer: torch.nn.Module, weights: dict[str, torch.Tensor]) -> None:
    session = WeightLoadSession(layer)
    session.load(weights)
    session.finish()


def _make_layer(
    kind: str,
    *,
    device: torch.device,
    in_features: int,
    out_features: int,
    bias: bool,
    prefix: str = "proj",
    seed: int = 0,
):
    torch.manual_seed(seed)
    if kind == "replicated":
        return ReplicatedLinear(
            in_features,
            out_features,
            bias=bias,
            params_dtype=torch.bfloat16,
            spec=Fp8OnlineSpec(),
            device=device,
            prefix=prefix,
        )
    if kind == "column":
        return ColumnParallelLinear(
            in_features,
            out_features,
            bias=bias,
            params_dtype=torch.bfloat16,
            spec=Fp8OnlineSpec(),
            device=device,
            prefix=prefix,
        )
    if kind == "row":
        return RowParallelLinear(
            in_features,
            out_features,
            bias=bias,
            params_dtype=torch.bfloat16,
            spec=Fp8OnlineSpec(),
            device=device,
            prefix=prefix,
        )
    raise ValueError(kind)


@contextmanager
def _fake_mesh(tp_size: int, rank: int):
    saved = dict(_meshes)
    layout = build_rank_layout(
        ParallelConfig(dense=DenseParallelConfig(tp_size=tp_size))
    )
    register_mesh(Mesh(layout, rank=rank, name="model"))
    try:
        yield
    finally:
        _meshes.clear()
        _meshes.update(saved)


def _reference_from_fp8(layer, x, bias, torch_npu):
    x2 = x.reshape(-1, x.shape[-1])
    x_q, x_scale = torch_npu.npu_dynamic_quant(x2, dst_type=torch.float8_e4m3fn)
    weight = layer.weight.float() * layer.weight_scale.float().unsqueeze(1)
    out = (x_q.float() * x_scale.reshape(-1, 1)) @ weight.t()
    if bias is not None:
        out = out + bias.float()
    return out.to(x.dtype).reshape(*x.shape[:-1], layer.weight.shape[0])


def _max_abs(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).abs().max().item())


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    difference = actual.float() - expected.float()
    expected_norm = torch.linalg.vector_norm(expected.float())
    if float(expected_norm.item()) == 0.0:
        return float(torch.linalg.vector_norm(difference).item())
    return float(torch.linalg.vector_norm(difference) / expected_norm)


def _check_ops(device: torch.device, torch_npu) -> dict:
    dynamic_quant = getattr(torch_npu, "npu_dynamic_quant", None)
    if not callable(dynamic_quant):
        raise RuntimeError(
            "torch_npu.npu_dynamic_quant is missing; Ascend 950 FP8 requires "
            "torch_npu 2.11.0.post4 or a build providing the FP8 dynamic quant op"
        )
    if not callable(getattr(torch, "_scaled_mm", None)):
        raise RuntimeError(
            "torch._scaled_mm is missing; Ascend 950 FP8 requires the torch_npu "
            "scaled_mm registration"
        )
    x = torch.randn(16, 256, dtype=torch.bfloat16, device=device)
    q, scale = dynamic_quant(x, dst_type=torch.float8_e4m3fn)
    if q.dtype is not torch.float8_e4m3fn or tuple(q.shape) != tuple(x.shape):
        raise RuntimeError(
            f"npu_dynamic_quant returned {q.dtype} {tuple(q.shape)} for BF16 "
            f"input {tuple(x.shape)}"
        )
    if scale.numel() != x.shape[0]:
        raise RuntimeError(
            f"npu_dynamic_quant returned {tuple(scale.shape)} scales for "
            f"{x.shape[0]} rows"
        )
    return {
        "npu_dynamic_quant": True,
        "scaled_mm": True,
        "dynamic_quant_output_dtype": str(q.dtype),
        "dynamic_quant_scale_shape": list(scale.shape),
    }


def _check_shapes(device: torch.device, torch_npu) -> list[dict]:
    cases = [
        ("m1", 1, 256, 256),
        ("m2", 2, 256, 256),
        ("m16", 16, 256, 256),
        ("m128", 128, 256, 256),
        ("m512", 512, 256, 256),
        ("m4096", 4096, 256, 256),
        ("unaligned_small", 7, 13, 17),
        ("unaligned_medium", 129, 130, 258),
    ]
    results = []
    for index, (name, m, n, k) in enumerate(cases):
        layer = _make_layer(
            "replicated",
            device=device,
            in_features=k,
            out_features=n,
            bias=True,
            seed=100 + index,
        )
        torch.manual_seed(200 + index)
        weight = torch.randn(n, k, dtype=torch.bfloat16)
        bias = torch.randn(n, dtype=torch.bfloat16)
        _load(layer, {"proj.weight": weight, "proj.bias": bias})
        torch.manual_seed(300 + index)
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        out = gemm_fp8_per_channel(layer, x, layer.bias)
        expected = _reference_from_fp8(layer, x, layer.bias, torch_npu)
        torch.testing.assert_close(out, expected, atol=0.25, rtol=0.05)
        baseline = F.linear(x, weight.to(device), layer.bias)
        relative_l2 = _relative_l2(out, baseline)
        if relative_l2 > 0.1:
            raise AssertionError(
                f"{name}: FP8 output differs from the BF16 baseline by "
                f"relative L2 {relative_l2:.4f}; expected at most 0.1"
            )
        results.append(
            {
                "name": name,
                "M": m,
                "N": n,
                "K": k,
                "max_abs_vs_fp8_reference": _max_abs(out, expected),
                "max_abs_vs_bf16_baseline": _max_abs(out, baseline),
                "relative_l2_vs_bf16_baseline": relative_l2,
            }
        )
    return results


def _check_edges(device: torch.device, torch_npu) -> dict:
    layer = _make_layer(
        "replicated",
        device=device,
        in_features=64,
        out_features=32,
        bias=True,
        seed=401,
    )
    torch.manual_seed(402)
    weight = torch.randn(32, 64, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.bfloat16)
    _load(layer, {"proj.weight": weight, "proj.bias": bias})

    # 3-D non-contiguous input.
    torch.manual_seed(403)
    x = torch.randn(2, 64, 3, dtype=torch.bfloat16, device=device).transpose(1, 2)
    assert not x.is_contiguous()
    out = gemm_fp8_per_channel(layer, x, layer.bias)
    expected = _reference_from_fp8(layer, x, layer.bias, torch_npu)
    torch.testing.assert_close(out, expected, atol=0.25, rtol=0.05)
    noncontiguous_max_abs = _max_abs(out, expected)

    # Empty batch must not launch the operators.
    for shape in ((0, 64), (2, 0, 64)):
        empty = torch.empty(*shape, dtype=torch.bfloat16, device=device)
        out = gemm_fp8_per_channel(layer, empty, layer.bias)
        if tuple(out.shape) != (*shape[:-1], 32) or out.dtype is not torch.bfloat16:
            raise RuntimeError(f"Empty batch returned {out.dtype} {tuple(out.shape)}")

    # A zero activation row must produce exactly the bias (or zero without bias).
    torch.manual_seed(404)
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=device)
    x[0].zero_()
    out = gemm_fp8_per_channel(layer, x, layer.bias)
    torch.testing.assert_close(out[0], layer.bias, atol=0.01, rtol=0.0)

    # Identity weights/activations expose scale or transpose mistakes.
    identity = _make_layer(
        "replicated",
        device=device,
        in_features=16,
        out_features=16,
        bias=True,
        seed=405,
    )
    eye = torch.eye(16, dtype=torch.bfloat16)
    eye_bias = torch.full((16,), 0.5, dtype=torch.bfloat16)
    _load(identity, {"proj.weight": eye, "proj.bias": eye_bias})
    identity_out = gemm_fp8_per_channel(identity, eye.to(device), identity.bias)
    identity_expected = torch.eye(16, dtype=torch.bfloat16, device=device) + 0.5
    torch.testing.assert_close(identity_out, identity_expected, atol=0.01, rtol=0.01)
    return {
        "noncontiguous_3d_max_abs": noncontiguous_max_abs,
        "zero_row_matches_bias": True,
        "identity_max_abs": _max_abs(identity_out, identity_expected),
    }


def _check_tp(device: torch.device, torch_npu) -> list[dict]:
    results = []
    for tp_size in (2, 8):
        for rank in range(tp_size):
            with _fake_mesh(tp_size, rank):
                # Column-parallel: output channels and scale are sharded.
                torch.manual_seed(500 + rank)
                column_weight = torch.randn(32, 64, dtype=torch.bfloat16)
                column_bias = torch.randn(32, dtype=torch.bfloat16)
                column = ColumnParallelLinear(
                    64,
                    32,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    spec=Fp8OnlineSpec(),
                    device=device,
                    prefix="proj",
                )
                _load(
                    column,
                    {"proj.weight": column_weight, "proj.bias": column_bias},
                )
                local_n = 32 // tp_size
                expected_scale = _reference_scale(column_weight)[
                    rank * local_n : (rank + 1) * local_n
                ]
                torch.testing.assert_close(
                    column.weight_scale.cpu(), expected_scale, rtol=0, atol=0
                )
                torch.manual_seed(600 + rank)
                x = torch.randn(5, 64, dtype=torch.bfloat16, device=device)
                out = gemm_fp8_per_channel(column, x, column.bias)
                expected = _reference_from_fp8(column, x, column.bias, torch_npu)
                torch.testing.assert_close(out, expected, atol=0.25, rtol=0.05)

                # Row-parallel: scale is computed from the complete K on every rank.
                torch.manual_seed(700 + rank)
                row_weight = torch.randn(32, 64, dtype=torch.bfloat16)
                row_bias = torch.randn(32, dtype=torch.bfloat16)
                row = RowParallelLinear(
                    64,
                    32,
                    bias=True,
                    params_dtype=torch.bfloat16,
                    spec=Fp8OnlineSpec(),
                    device=device,
                    prefix="proj",
                )
                _load(row, {"proj.weight": row_weight, "proj.bias": row_bias})
                torch.testing.assert_close(
                    row.weight_scale.cpu(),
                    _reference_scale(row_weight),
                    rtol=0,
                    atol=0,
                )
                local_k = 64 // tp_size
                torch.manual_seed(800 + rank)
                x = torch.randn(5, local_k, dtype=torch.bfloat16, device=device)
                out = gemm_fp8_per_channel(row, x, row.bias)
                expected = _reference_from_fp8(row, x, row.bias, torch_npu)
                torch.testing.assert_close(out, expected, atol=0.25, rtol=0.05)
                results.append(
                    {
                        "tp_size": tp_size,
                        "rank": rank,
                        "column_scale_matches": True,
                        "row_full_k_scale_matches": True,
                    }
                )

        # Fused gate/up and GQA QKV, one representative rank per TP size.
        rank = tp_size - 1
        with _fake_mesh(tp_size, rank):
            torch.manual_seed(900 + tp_size)
            gate = torch.randn(32, 64, dtype=torch.bfloat16)
            up = torch.randn(32, 64, dtype=torch.bfloat16)
            merged = MergedColumnParallelLinear(
                64,
                [32, 32],
                bias=False,
                params_dtype=torch.bfloat16,
                spec=Fp8OnlineSpec(),
                device=device,
                prefix="mlp.gate_up_proj",
            )
            _load(
                merged,
                {"mlp.gate_proj.weight": gate, "mlp.up_proj.weight": up},
            )
            local_leg = 32 // tp_size
            expected_scale = torch.cat(
                [
                    _reference_scale(gate)[rank * local_leg : (rank + 1) * local_leg],
                    _reference_scale(up)[rank * local_leg : (rank + 1) * local_leg],
                ]
            )
            torch.testing.assert_close(
                merged.weight_scale.cpu(), expected_scale, rtol=0, atol=0
            )
            torch.manual_seed(1000 + tp_size)
            x = torch.randn(5, 64, dtype=torch.bfloat16, device=device)
            out = gemm_fp8_per_channel(merged, x, None)
            expected = _reference_from_fp8(merged, x, None, torch_npu)
            torch.testing.assert_close(out, expected, atol=0.25, rtol=0.05)

            torch.manual_seed(1100 + tp_size)
            q = torch.randn(64, 64, dtype=torch.bfloat16)
            k = torch.randn(16, 64, dtype=torch.bfloat16)
            v = torch.randn(16, 64, dtype=torch.bfloat16)
            qkv = QKVParallelLinear(
                64,
                head_dim=8,
                num_heads=8,
                num_kv_heads=2,
                bias=False,
                params_dtype=torch.bfloat16,
                spec=Fp8OnlineSpec(),
                device=device,
                prefix="attn.qkv_proj",
            )
            _load(
                qkv,
                {
                    "attn.q_proj.weight": q,
                    "attn.k_proj.weight": k,
                    "attn.v_proj.weight": v,
                },
            )
            q_local = qkv.output_partition_sizes[0]
            kv_local = qkv.output_partition_sizes[1]
            source_rank = rank // qkv.num_kv_replicas
            expected_scale = torch.cat(
                [
                    _reference_scale(q)[rank * q_local : (rank + 1) * q_local],
                    _reference_scale(k)[
                        source_rank * kv_local : (source_rank + 1) * kv_local
                    ],
                    _reference_scale(v)[
                        source_rank * kv_local : (source_rank + 1) * kv_local
                    ],
                ]
            )
            torch.testing.assert_close(
                qkv.weight_scale.cpu(), expected_scale, rtol=0, atol=0
            )
            out = gemm_fp8_per_channel(qkv, x, None)
            expected = _reference_from_fp8(qkv, x, None, torch_npu)
            torch.testing.assert_close(out, expected, atol=0.25, rtol=0.05)
            results.append(
                {
                    "tp_size": tp_size,
                    "rank": rank,
                    "fused_scale_matches": True,
                    "qkv_gqa_scale_matches": True,
                }
            )
    return results


def _capture(layer, x, bias):
    graph = DeviceGraph(num_warmup_iters=3)
    try:
        graph.capture(lambda x: gemm_fp8_per_channel(layer, x, bias), {"x": x})
    except Exception as exc:
        graph.reset()
        raise RuntimeError(
            "Ascend 950 FP8 graph capture failed; disable graph capture "
            "(for example use_cuda_graph: false) instead of falling back to BF16"
        ) from exc
    return graph


def _check_graph(device: torch.device, torch_npu) -> dict:
    layer = _make_layer(
        "replicated",
        device=device,
        in_features=256,
        out_features=256,
        bias=True,
        seed=1200,
    )
    torch.manual_seed(1201)
    weight = torch.randn(256, 256, dtype=torch.bfloat16)
    bias = torch.randn(256, dtype=torch.bfloat16)
    _load(layer, {"proj.weight": weight, "proj.bias": bias})
    weight_param = layer.weight
    scale_param = layer.weight_scale

    graph = None
    new_graph = None
    try:
        x = torch.randn(16, 256, dtype=torch.bfloat16, device=device)
        eager = gemm_fp8_per_channel(layer, x, layer.bias)
        graph = _capture(layer, x, layer.bias)
        captured = graph.replay({"x": x}).clone()
        torch.testing.assert_close(captured, eager, atol=0.05, rtol=0.05)

        x2 = torch.randn(16, 256, dtype=torch.bfloat16, device=device)
        replay = graph.replay({"x": x2}).clone()
        eager2 = gemm_fp8_per_channel(layer, x2, layer.bias)
        torch.testing.assert_close(replay, eager2, atol=0.05, rtol=0.05)

        new_weight = weight + 1.0
        _load(layer, {"proj.weight": new_weight, "proj.bias": bias})
        if layer.weight is not weight_param or layer.weight_scale is not scale_param:
            raise RuntimeError("Weight update replaced FP8 parameter storage")
        new_eager = gemm_fp8_per_channel(layer, x, layer.bias)
        new_graph = _capture(layer, x, layer.bias)
        new_captured = new_graph.replay({"x": x}).clone()
        torch.testing.assert_close(new_captured, new_eager, atol=0.05, rtol=0.05)
        if torch.allclose(new_captured, captured, atol=0.0, rtol=0.0):
            raise RuntimeError("Graph output did not change after the weight update")
        return {
            "captured": True,
            "first_capture_matches_eager": True,
            "replay_matches_eager": True,
            "parameter_storage_stable": True,
            "recaptured_after_update": True,
            "updated_output_changed": True,
            "max_abs_update_delta": _max_abs(new_captured, captured),
        }
    finally:
        if graph is not None:
            graph.reset()
        if new_graph is not None:
            new_graph.reset()


def check_npu(device: torch.device) -> dict:
    import torch_npu

    selector = initialize_kernel_system(
        KernelConfig(policy_config=_FP8_POLICY), device=device
    )
    profile = quantization_profile(selector)
    if profile["selected_gemm"] != "ascend.gemm.fp8_per_channel":
        raise RuntimeError(
            "Ascend FP8 policy did not select ascend.gemm.fp8_per_channel: "
            + json.dumps(profile, sort_keys=True, default=str)
        )
    ops = _check_ops(device, torch_npu)
    shapes = _check_shapes(device, torch_npu)
    edges = _check_edges(device, torch_npu)
    tp = _check_tp(device, torch_npu)
    graph = _check_graph(device, torch_npu)
    return {
        "scope": "real Ascend 950 dense W8A8 E4M3",
        "ops": ops,
        "profile": profile,
        "shapes": shapes,
        "edges": edges,
        "tp": tp,
        "graph": graph,
    }


def check_cpu() -> dict:
    spec = materialize(_scheme(), device="ascend:ascend950")
    if not isinstance(spec, Fp8OnlineSpec):
        raise RuntimeError(f"Ascend 950 online FP8 materialized {type(spec).__name__}")
    try:
        materialize(_scheme(), device="ascend:ascend910b")
    except ValueError:
        pass
    else:
        raise RuntimeError("Ascend 910 accepted online FP8")

    layer = _make_layer(
        "replicated",
        device=torch.device("cpu"),
        in_features=32,
        out_features=16,
        bias=False,
        seed=1300,
    )
    torch.manual_seed(1301)
    weight = torch.randn(16, 32, dtype=torch.bfloat16)
    _load(layer, {"proj.weight": weight})
    expected_scale = _reference_scale(weight)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    expected_weight = _reference_quant(weight, expected_scale)
    if not torch.equal(
        layer.weight.view(torch.uint8), expected_weight.view(torch.uint8)
    ):
        raise RuntimeError("CPU reference FP8 weight mismatch")

    saved = sys.modules.get("torch_npu")
    sys.modules["torch_npu"] = SimpleNamespace(
        npu_rms_norm=lambda: None, npu_dynamic_quant=lambda *a, **k: None
    )
    try:
        selector = Selector(build_catalog(), Policy(), device="ascend:ascend950")
        query = KernelQuery.build(
            "gemm",
            device="ascend:ascend950",
            dtype={"input": "bf16", "output": "bf16", "weight": "fp8_e4m3"},
            quant=_FP8_SIGNATURE,
            shape={"M": 7, "N": 13, "K": 17},
        )
        selection = selector.select(query)
        if selection.kernel_id != "ascend.gemm.fp8_per_channel":
            raise RuntimeError(f"Unexpected kernel selection {selection.kernel_id}")
    finally:
        if saved is None:
            sys.modules.pop("torch_npu", None)
        else:
            sys.modules["torch_npu"] = saved
    return {
        "scope": "cpu contract only",
        "materialize": type(spec).__name__,
        "spec_scale_matches_reference": True,
        "kernel_selected": "ascend.gemm.fp8_per_channel",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "npu"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.strip():
        parser.error("Provide a run ID")
    with reject_npu_cpu_fallback(args.device):
        device = bind_device(args.device)
        torch.set_num_threads(1)
        torch.manual_seed(0)
        result = dict(
            run_id=args.run_id,
            device=str(device),
            versions=check_versions(device),
            **(check_npu(device) if device.type == "npu" else check_cpu()),
        )
    args.output.write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
