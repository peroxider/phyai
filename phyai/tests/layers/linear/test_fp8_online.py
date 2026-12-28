"""Ascend 950 online FP8 spec, dispatch, kernel row, and backend tests."""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import phyai.layers.linear as L
from phyai.engine import Engine, EngineCore
from phyai.engine_config import DenseParallelConfig, ParallelConfig
from phyai.kernel.bootstrap import (
    get_installed_kernel_selector,
    initialize_kernel_system,
    kernel_selector_scope,
)
from phyai.kernel.config import KernelConfig
from phyai.kernel.policy import Policy, policy_from_mapping
from phyai.kernel.quantization import (
    installed_quantization_profile,
    quantization_profile,
    quantization_profile_digest,
    validate_policy_quantization,
)
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import NoKernelError, Selector
from phyai.kernel.types import KernelQuery, PhysicalSignature
from phyai.layers.linear.backends.ascend import gemm_fp8_per_channel
from phyai.layers.quant import (
    AllocationRequest,
    Fp8OnlineSpec,
    Fp8Spec,
    Granularity,
    QDType,
    QuantScheme,
    TensorQuant,
)
from phyai.layers.quant.humming import HummingSpec
from phyai.layers.quant.materialize import materialize
from phyai.layers.quant.policy import quant_plan_payload
from phyai.models.cosmos3.weights_cosmos3 import verify_loaded_shard
from phyai.parallel.layout import build_rank_layout
from phyai.parallel.mesh import Mesh
from phyai.parallel.state import _meshes, register_mesh
from phyai.weights.loader import WeightLoadSession

_FP8_SIGNATURE = PhysicalSignature(
    format="fp8_e4m3",
    granularity="per_channel",
    scale_dtype="fp32",
    storage_dtype="fp8_e4m3",
)


@pytest.fixture
def fake_mesh():
    saved = dict(_meshes)

    def make(*, tp_size: int = 1, rank: int = 0) -> Mesh:
        layout = build_rank_layout(
            ParallelConfig(dense=DenseParallelConfig(tp_size=tp_size))
        )
        mesh = Mesh(layout, rank=rank, name="model")
        register_mesh(mesh)
        return mesh

    try:
        yield make
    finally:
        _meshes.clear()
        _meshes.update(saved)


def _scheme(
    *,
    online: bool = True,
    weight: TensorQuant | None = None,
    activation: TensorQuant | None = None,
) -> QuantScheme:
    return QuantScheme(
        weight=weight or TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL),
        input=activation
        if activation is not None
        else TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=True),
        online=online,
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


def _assert_fp8_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.equal(actual.cpu().view(torch.uint8), expected.view(torch.uint8))


def _load(layer: nn.Module, weights: dict[str, torch.Tensor]) -> WeightLoadSession:
    session = WeightLoadSession(layer)
    session.load(weights)
    session.finish()
    return session


def _loaded_layer(
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
    prefix: str = "proj",
    seed: int = 0,
) -> tuple[L.ReplicatedLinear, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    layer = L.ReplicatedLinear(
        in_features,
        out_features,
        bias=bias,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix=prefix,
    )
    weights = {
        f"{prefix}.weight": torch.randn(out_features, in_features, dtype=torch.bfloat16)
    }
    if bias:
        weights[f"{prefix}.bias"] = torch.randn(out_features, dtype=torch.bfloat16)
    _load(layer, weights)
    return layer, weights


def _fake_npu(monkeypatch, *, dynamic_quant: bool = True):
    attributes = {"npu_rms_norm": lambda: None}
    if dynamic_quant:
        attributes["npu_dynamic_quant"] = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(**attributes))


def _fp8_query(
    device: str,
    *,
    quant: PhysicalSignature = _FP8_SIGNATURE,
    dtype: dict[str, str] | None = None,
    shape: dict[str, int] | None = None,
) -> KernelQuery:
    return KernelQuery.build(
        "gemm",
        device=device,
        dtype=dtype or {"input": "bf16", "output": "bf16", "weight": "fp8_e4m3"},
        quant=quant,
        shape=shape or {"M": 7, "N": 13, "K": 17},
    )


def _policy_mapping(*, rules: list[dict] | None = None, weight: dict | None = None):
    return {
        "schema": "phyai.kernel/v1",
        "profile": "static",
        "quantization": {
            "method": "rtn",
            "stage": "load",
            "rules": [
                {
                    "match": {"glob": "*proj"},
                    "weight": weight
                    or {"dtype": "fp8_e4m3", "granularity": "per_channel"},
                    "input": {
                        "dtype": "fp8_e4m3",
                        "granularity": "per_channel",
                        "dynamic": True,
                    },
                }
            ],
        },
        "rules": rules or [],
    }


def _policy(*, rules: list[dict] | None = None, weight: dict | None = None) -> Policy:
    catalog = build_catalog()
    return policy_from_mapping(_policy_mapping(rules=rules, weight=weight), catalog)


def test_allocate_layout_and_validation():
    spec = Fp8OnlineSpec()
    assert spec.online is True
    assert spec.loads_scales_from_checkpoint is False
    assert spec.spec_id == "fp8_per_channel"
    assert spec.physical_signature == _FP8_SIGNATURE
    assert spec.needs_act_quant is True
    with pytest.raises(ValueError, match="per_channel"):
        Fp8OnlineSpec(granularity=Granularity.BLOCK)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        Fp8OnlineSpec(weight_dtype=torch.float16)

    layer = L.ReplicatedLinear(
        32,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=spec,
        device="cpu",
        prefix="proj",
    )
    assert layer.weight.dtype is torch.float8_e4m3fn
    assert tuple(layer.weight.shape) == (16, 32)
    assert layer.weight_scale.dtype is torch.float32
    assert tuple(layer.weight_scale.shape) == (16,)
    assert not hasattr(layer, "input_scale")
    assert layer.weight.loader_preserves_dtype is True
    assert layer.logical_widths == [16]
    assert layer._fp8_online_prepared is False

    module = nn.Module()
    with pytest.raises(ValueError, match="BF16"):
        spec.allocate(
            module,
            AllocationRequest((4, 8), [4], params_dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="logical_widths"):
        spec.allocate(
            module,
            AllocationRequest((4, 8), [3], params_dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="2-D"):
        spec.allocate(
            module,
            AllocationRequest((4, 8, 2), [4], params_dtype=torch.bfloat16),
        )


def test_replicated_load_matches_reference_and_releases_staging():
    layer, weights = _loaded_layer(32, 16)
    weight = weights["proj.weight"]
    expected_scale = _reference_scale(weight)
    expected_weight = _reference_quant(weight, expected_scale)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(layer.weight, expected_weight)
    assert layer._fp8_online_prepared is True
    assert layer._fp8_online_pending is None
    assert layer._fp8_online_scales is None
    assert not layer._fp8_online_loaded_shards

    weight_param = layer.weight
    scale_param = layer.weight_scale
    old_weight = weight_param.detach().clone()
    spec = layer.spec
    spec.process_after_loading(layer)
    spec.process_after_loading(layer)
    assert layer.weight is weight_param
    assert layer.weight_scale is scale_param

    torch.manual_seed(1)
    new_weight = torch.randn(16, 32, dtype=torch.bfloat16)
    _load(layer, {"proj.weight": new_weight})
    expected_scale = _reference_scale(new_weight)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(layer.weight, _reference_quant(new_weight, expected_scale))
    assert layer.weight is weight_param
    assert layer.weight_scale is scale_param
    assert not torch.equal(layer.weight.view(torch.uint8), old_weight.view(torch.uint8))


def test_replicated_load_handles_zero_rows_and_saturation():
    weight = torch.full((4, 8), 0.25, dtype=torch.bfloat16)
    weight[0].zero_()
    weight[1, 0] = 1000.0
    layer = L.ReplicatedLinear(
        8,
        4,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="proj",
    )
    _load(layer, {"proj.weight": weight})
    expected_scale = _reference_scale(weight)
    assert expected_scale[0].item() == 1.0
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    assert layer.weight[0].float().abs().max().item() == 0.0
    assert layer.weight[1].float().abs().max().item() == 448.0


@pytest.mark.parametrize("source_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_accepts_dense_source_dtypes(source_dtype):
    layer = L.ReplicatedLinear(
        8,
        4,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="proj",
    )
    weight = torch.randn(4, 8, dtype=source_dtype)
    _load(layer, {"proj.weight": weight})
    expected_scale = _reference_scale(weight)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(layer.weight, _reference_quant(weight, expected_scale))


def test_rejects_invalid_sources_without_committing():
    def make():
        return L.ReplicatedLinear(
            32,
            16,
            bias=False,
            params_dtype=torch.bfloat16,
            spec=Fp8OnlineSpec(),
            device="cpu",
            prefix="proj",
        )

    layer = make()
    with pytest.raises(ValueError, match="BF16, FP16, or FP32"):
        _load(layer, {"proj.weight": torch.randn(16, 32).to(torch.float8_e4m3fn)})
    assert layer._fp8_online_pending is None
    assert layer._fp8_online_prepared is False

    layer = make()
    with pytest.raises(ValueError, match="complete K=32"):
        _load(layer, {"proj.weight": torch.randn(16, 16, dtype=torch.bfloat16)})
    assert layer._fp8_online_pending is None

    layer = make()
    bad = torch.randn(16, 32, dtype=torch.bfloat16)
    bad[3, 4] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        _load(layer, {"proj.weight": bad})
    assert layer._fp8_online_pending is None
    assert layer._fp8_online_prepared is False

    # A failed load leaves no staging behind, so a clean retry succeeds.
    weight = torch.randn(16, 32, dtype=torch.bfloat16)
    _load(layer, {"proj.weight": weight})
    assert layer._fp8_online_prepared is True


def test_column_parallel_scale_is_sharded_by_output_channel(fake_mesh):
    fake_mesh(tp_size=4, rank=2)
    torch.manual_seed(2)
    weight = torch.randn(32, 16, dtype=torch.bfloat16)
    layer = L.ColumnParallelLinear(
        16,
        32,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="proj",
    )
    _load(layer, {"proj.weight": weight})
    global_scale = _reference_scale(weight)
    expected_scale = global_scale[16:24]
    expected_weight = _reference_quant(weight[16:24], expected_scale)
    assert tuple(layer.weight.shape) == (8, 16)
    assert tuple(layer.weight_scale.shape) == (8,)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(layer.weight, expected_weight)


def test_packed_column_parallel_scale_matches_packed_output_sizes(fake_mesh):
    fake_mesh(tp_size=2, rank=1)
    torch.manual_seed(3)
    weight = torch.randn(16, 8, dtype=torch.bfloat16)
    layer = L.ColumnParallelLinear(
        8,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="proj",
        output_sizes=[8, 8],
    )
    _load(layer, {"proj.weight": weight})
    global_scale = _reference_scale(weight)
    # Rank 1 of each 8-wide partition is rows [4:8] and [12:16].
    expected_scale = torch.cat([global_scale[4:8], global_scale[12:16]])
    assert tuple(layer.weight.shape) == (8, 8)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(
        layer.weight,
        _reference_quant(torch.cat([weight[4:8], weight[12:16]]), expected_scale),
    )


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_row_parallel_scale_uses_complete_k(fake_mesh, rank):
    fake_mesh(tp_size=4, rank=rank)
    weight = torch.full((16, 64), 0.1, dtype=torch.bfloat16)
    weight[:, 16:32] = 100.0
    layer = L.RowParallelLinear(
        64,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="proj",
    )
    _load(layer, {"proj.weight": weight})
    global_scale = _reference_scale(weight)
    local = weight[:, rank * 16 : (rank + 1) * 16]
    local_scale = _reference_scale(local)
    assert tuple(layer.weight.shape) == (16, 16)
    assert tuple(layer.weight_scale.shape) == (16,)
    torch.testing.assert_close(layer.weight_scale, global_scale, rtol=0, atol=0)
    if rank != 1:
        assert not torch.equal(layer.weight_scale, local_scale)
    _assert_fp8_equal(layer.weight, _reference_quant(local, global_scale))


def test_row_parallel_rejects_incomplete_k_and_recovers(fake_mesh):
    fake_mesh(tp_size=4, rank=2)
    weight = torch.randn(16, 64, dtype=torch.bfloat16)
    layer = L.RowParallelLinear(
        64,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="proj",
    )
    with pytest.raises(ValueError, match="complete K=64"):
        _load(layer, {"proj.weight": weight[:, :16]})
    assert layer._fp8_online_pending is None
    assert layer._fp8_online_prepared is False
    _load(layer, {"proj.weight": weight})
    torch.testing.assert_close(
        layer.weight_scale, _reference_scale(weight), rtol=0, atol=0
    )


def test_merged_column_parallel_fused_order_and_partial_rejection(fake_mesh):
    fake_mesh(tp_size=2, rank=1)
    torch.manual_seed(4)
    gate = torch.randn(8, 8, dtype=torch.bfloat16)
    up = torch.randn(8, 8, dtype=torch.bfloat16)
    layer = L.MergedColumnParallelLinear(
        8,
        [8, 8],
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="mlp.gate_up_proj",
    )
    # Out-of-order arrival must still place gate before up in the fused weight.
    session = WeightLoadSession(layer)
    session.load({"mlp.up_proj.weight": up})
    assert layer._fp8_online_prepared is False
    session.load({"mlp.gate_proj.weight": gate})
    session.finish()
    expected_scale = torch.cat([_reference_scale(gate)[4:8], _reference_scale(up)[4:8]])
    expected_weight = _reference_quant(torch.cat([gate[4:8], up[4:8]]), expected_scale)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(layer.weight, expected_weight)

    committed_weight = layer.weight.detach().clone()
    committed_scale = layer.weight_scale.detach().clone()
    partial = WeightLoadSession(layer)
    partial.load({"mlp.gate_proj.weight": gate + 1})
    with pytest.raises(RuntimeError, match="incomplete"):
        partial.finish(strict=False, require_all=False)
    assert torch.equal(
        layer.weight.view(torch.uint8), committed_weight.view(torch.uint8)
    )
    assert torch.equal(layer.weight_scale, committed_scale)
    assert layer._fp8_online_pending is None
    assert not layer._fp8_online_loaded_shards

    # A complete retry after the rejected partial update commits the new values.
    new_gate = gate + 2
    new_up = up + 2
    _load(
        layer,
        {"mlp.gate_proj.weight": new_gate, "mlp.up_proj.weight": new_up},
    )
    expected_scale = torch.cat(
        [_reference_scale(new_gate)[4:8], _reference_scale(new_up)[4:8]]
    )
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)


def test_qkv_gqa_replicates_kv_scales(fake_mesh):
    fake_mesh(tp_size=4, rank=0)
    torch.manual_seed(5)
    q = torch.randn(16, 16, dtype=torch.bfloat16)
    k = torch.randn(4, 16, dtype=torch.bfloat16)
    v = torch.randn(4, 16, dtype=torch.bfloat16)
    layer = L.QKVParallelLinear(
        16,
        head_dim=4,
        num_heads=4,
        num_kv_heads=1,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="attn.qkv_proj",
    )
    _load(
        layer,
        {
            "attn.q_proj.weight": q,
            "attn.k_proj.weight": k,
            "attn.v_proj.weight": v,
        },
    )
    expected_scale = torch.cat(
        [_reference_scale(q)[0:4], _reference_scale(k), _reference_scale(v)]
    )
    expected_weight = torch.cat([q[0:4], k, v])
    assert tuple(layer.weight.shape) == (12, 16)
    assert tuple(layer.weight_scale.shape) == (12,)
    torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)
    _assert_fp8_equal(layer.weight, _reference_quant(expected_weight, expected_scale))


def test_frozen_layer_is_untouched_by_partial_update(fake_mesh):
    fake_mesh()
    torch.manual_seed(6)
    layer_a = L.ReplicatedLinear(
        8,
        4,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="a",
    )
    layer_b = L.ReplicatedLinear(
        8,
        4,
        bias=False,
        params_dtype=torch.bfloat16,
        spec=Fp8OnlineSpec(),
        device="cpu",
        prefix="b",
    )
    model = nn.Module()
    model.add_module("a", layer_a)
    model.add_module("b", layer_b)
    weight_a = torch.randn(4, 8, dtype=torch.bfloat16)
    weight_b = torch.randn(4, 8, dtype=torch.bfloat16)
    first = WeightLoadSession(model)
    first.load({"a.weight": weight_a, "b.weight": weight_b})
    first.finish()
    committed_b_weight = layer_b.weight.detach().clone()
    committed_b_scale = layer_b.weight_scale.detach().clone()

    new_a = weight_a + 1
    second = WeightLoadSession(model)
    second.load({"a.weight": new_a})
    second.finish(strict=False, require_all=False)
    torch.testing.assert_close(
        layer_a.weight_scale, _reference_scale(new_a), rtol=0, atol=0
    )
    assert torch.equal(
        layer_b.weight.view(torch.uint8), committed_b_weight.view(torch.uint8)
    )
    assert torch.equal(layer_b.weight_scale, committed_b_scale)


def test_duplicate_shard_is_rejected_by_session():
    layer, _ = _loaded_layer(8, 4)
    session = WeightLoadSession(layer)
    weight = torch.randn(4, 8, dtype=torch.bfloat16)
    session.load({"proj.weight": weight})
    with pytest.raises(RuntimeError, match="more than once"):
        session.load({"proj.weight": weight})


def test_materialize_dispatch():
    scheme = _scheme()
    for arch in ("ascend950", "ascend950dt", "ascend950pr"):
        assert isinstance(materialize(scheme, device=f"ascend:{arch}"), Fp8OnlineSpec)
    for arch in ("ascend910b", "ascend910c", "ascend310p", "ascend310"):
        with pytest.raises(ValueError, match="Ascend 950"):
            materialize(scheme, device=f"ascend:{arch}")
    assert isinstance(materialize(scheme, device="nvidia:sm90"), HummingSpec)
    assert isinstance(
        materialize(_scheme(online=False), device="ascend:ascend950"), Fp8Spec
    )


@pytest.mark.parametrize(
    "weight,activation,message",
    [
        (
            TensorQuant(QDType.FP8_E5M2, Granularity.PER_CHANNEL),
            TensorQuant(QDType.FP8_E5M2, Granularity.PER_CHANNEL, dynamic=True),
            "weight dtype",
        ),
        (
            TensorQuant(
                QDType.FP8_E4M3,
                Granularity.BLOCK,
                block_shape=(128, 128),
            ),
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=True),
            "weight granularity",
        ),
        (
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL),
            None,
            "weight-only",
        ),
        (
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL),
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=False),
            "static input",
        ),
        (
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL),
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_TENSOR, dynamic=True),
            "input granularity",
        ),
        (
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=True),
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=True),
            "dynamic weight",
        ),
        (
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, micro_scaled=True),
            TensorQuant(QDType.FP8_E4M3, Granularity.PER_CHANNEL, dynamic=True),
            "micro-scaled",
        ),
    ],
)
def test_materialize_rejects_non_mvp_online_fp8(weight, activation, message):
    scheme = QuantScheme(weight=weight, input=activation, online=True)
    with pytest.raises(ValueError, match=message):
        materialize(scheme, device="ascend:ascend950")


def test_kernel_row_selects_ascend950_for_fp8(monkeypatch):
    _fake_npu(monkeypatch)
    for arch in ("ascend950", "ascend950dt", "ascend950pr"):
        selector = Selector(build_catalog(), Policy(), device=f"ascend:{arch}")
        selection = selector.select(_fp8_query(f"ascend:{arch}"))
        assert selection.kernel_id == "ascend.gemm.fp8_per_channel"
        assert selection.impl.metadata["package"] == "torch_npu"


def test_kernel_row_requires_dynamic_quant_probe(monkeypatch):
    _fake_npu(monkeypatch, dynamic_quant=False)
    selector = Selector(build_catalog(), Policy(), device="ascend:ascend950")
    with pytest.raises(NoKernelError) as error:
        selector.select(_fp8_query("ascend:ascend950"))
    assert "npu_dynamic_quant" in str(error.value) or "torch_npu_dynamic_quant" in str(
        error.value
    )


@pytest.mark.parametrize("arch", ["ascend910b", "ascend910c", "ascend310p"])
def test_kernel_row_rejects_pre_950_arch(monkeypatch, arch):
    _fake_npu(monkeypatch)
    selector = Selector(build_catalog(), Policy(), device=f"ascend:{arch}")
    with pytest.raises(NoKernelError):
        selector.select(_fp8_query(f"ascend:{arch}"))


@pytest.mark.parametrize(
    "dtype,quant",
    [
        (
            {"input": "fp16", "output": "bf16", "weight": "fp8_e4m3"},
            _FP8_SIGNATURE,
        ),
        (
            {"input": "bf16", "output": "fp16", "weight": "fp8_e4m3"},
            _FP8_SIGNATURE,
        ),
        (
            {"input": "bf16", "output": "bf16", "weight": "bf16"},
            _FP8_SIGNATURE,
        ),
        (
            {"input": "bf16", "output": "bf16", "weight": "fp8_e4m3"},
            replace(_FP8_SIGNATURE, granularity="per_tensor"),
        ),
        (
            {"input": "bf16", "output": "bf16", "weight": "fp8_e4m3"},
            replace(_FP8_SIGNATURE, layout="humming"),
        ),
    ],
)
def test_kernel_row_rejects_non_mvp_facts(monkeypatch, dtype, quant):
    _fake_npu(monkeypatch)
    selector = Selector(build_catalog(), Policy(), device="ascend:ascend950")
    with pytest.raises(NoKernelError):
        selector.select(_fp8_query("ascend:ascend950", dtype=dtype, quant=quant))


def test_validate_policy_quantization_and_engine_scope(monkeypatch):
    _fake_npu(monkeypatch)
    policy = _policy()
    selector = Selector(build_catalog(), policy, device="ascend:ascend950")
    validate_policy_quantization(selector)

    with kernel_selector_scope():
        installed = initialize_kernel_system(
            KernelConfig(policy_config=_policy_mapping()),
            device="ascend:ascend950",
        )
        assert get_installed_kernel_selector() is installed
        assert installed.policy.quant_plan is not None

    with kernel_selector_scope():
        with pytest.raises(ValueError, match="Ascend 950"):
            initialize_kernel_system(
                KernelConfig(policy_config=_policy_mapping()),
                device="ascend:ascend910b",
            )
        assert get_installed_kernel_selector() is None

    blocked = _policy(
        rules=[
            {
                "id": "block-ascend",
                "match": {"op": "gemm"},
                "restrict_to": "torch.gemm.*",
            }
        ]
    )
    blocked_selector = Selector(build_catalog(), blocked, device="ascend:ascend950")
    with pytest.raises(RuntimeError, match="no eligible Ascend GEMM"):
        validate_policy_quantization(blocked_selector)

    bad_weight = _policy(weight={"dtype": "fp8_e4m3", "granularity": "per_tensor"})
    bad_selector = Selector(build_catalog(), bad_weight, device="ascend:ascend950")
    with pytest.raises(ValueError, match="unsupported online FP8 scheme"):
        validate_policy_quantization(bad_selector)

    e5m2_weight = _policy(weight={"dtype": "fp8_e5m2", "granularity": "per_channel"})
    e5m2_selector = Selector(build_catalog(), e5m2_weight, device="ascend:ascend950")
    with pytest.raises(ValueError, match="weight dtype"):
        validate_policy_quantization(e5m2_selector)


def test_quantization_profile_is_stable_and_binds_execution(monkeypatch):
    _fake_npu(monkeypatch)
    policy = _policy()
    selector = Selector(build_catalog(), policy, device="ascend:ascend950")
    profile = quantization_profile(selector)
    assert profile["device"] == {"vendor": "ascend", "arch": "ascend950"}
    assert profile["quantization"] == quant_plan_payload(policy.quant_plan)
    assert profile["gemm_rows"] == ["ascend.gemm.fp8_per_channel"]
    assert profile["selected_gemm"] == "ascend.gemm.fp8_per_channel"
    assert re.fullmatch(r"[0-9a-f]{64}", profile["digest"])
    assert quantization_profile_digest(selector) == profile["digest"]
    assert quantization_profile(selector)["digest"] == profile["digest"]

    other_device = Selector(build_catalog(), policy, device="ascend:ascend950dt")
    other_profile = quantization_profile(other_device)
    assert other_profile["device"]["arch"] == "ascend950dt"
    assert other_profile["digest"] != profile["digest"]

    bf16_profile = quantization_profile(
        Selector(build_catalog(), Policy(), device="ascend:ascend950")
    )
    assert bf16_profile["quantization"] is None
    assert bf16_profile["gemm_rows"] == []
    assert bf16_profile["digest"] != profile["digest"]

    with kernel_selector_scope(selector):
        assert installed_quantization_profile()["digest"] == profile["digest"]
    with kernel_selector_scope():
        assert installed_quantization_profile() is None

    core = object.__new__(EngineCore)
    core.kernel_selector = selector
    assert core.quantization_profile == profile
    assert core.quantization_profile_digest == profile["digest"]
    engine = object.__new__(Engine)
    engine._core = core
    assert engine.quantization_profile == profile
    assert engine.quantization_profile_digest == profile["digest"]


def test_cosmos3_receipt_binds_profile_and_derived_scales(monkeypatch):
    _fake_npu(monkeypatch)
    selector = Selector(build_catalog(), _policy(), device="ascend:ascend950")
    profile = quantization_profile(selector)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = L.ReplicatedLinear(
                32,
                16,
                bias=False,
                params_dtype=torch.bfloat16,
                spec=Fp8OnlineSpec(),
                device="cpu",
                prefix="proj",
            )

    model = Model()
    torch.manual_seed(7)
    session = WeightLoadSession(model)
    session.load({"proj.weight": torch.randn(16, 32, dtype=torch.bfloat16)})
    report = session.finish()
    with kernel_selector_scope(selector):
        receipt = verify_loaded_shard(
            session, report, version=1, hash_content=True, expected_shard=None
        )
        assert receipt.quantization_profile == profile["digest"]
        assert receipt.manifest is not None
        model.proj.weight_scale.data.add_(1.0)
        changed = verify_loaded_shard(
            session, report, version=1, hash_content=True, expected_shard=None
        )
        assert changed.layout_sha256 == receipt.layout_sha256
        assert changed.manifest.content_sha256 != receipt.manifest.content_sha256
        with pytest.raises(ValueError, match="shard mismatch"):
            verify_loaded_shard(
                session,
                report,
                version=1,
                hash_content=True,
                expected_shard=receipt.manifest,
            )
        model.proj.weight_scale.data[0] = float("nan")
        with pytest.raises(ValueError, match="Nonfinite"):
            verify_loaded_shard(
                session, report, version=1, hash_content=False, expected_shard=None
            )


def _backend_fixture(monkeypatch):
    calls = {"quant": [], "mm": []}

    def dynamic_quant(x, *, dst_type=None):
        calls["quant"].append((tuple(x.shape), dst_type))
        assert dst_type is torch.float8_e4m3fn
        xf = x.float()
        scale = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
        q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, scale.squeeze(-1)

    def scaled_mm(a, b, scale_a, scale_b, *, bias=None, out_dtype=None):
        calls["mm"].append(
            (
                tuple(a.shape),
                tuple(b.shape),
                tuple(scale_a.shape),
                tuple(scale_b.shape),
                out_dtype,
            )
        )
        out = (a.float() * scale_a.float()) @ (b.float() * scale_b.float())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_rms_norm=lambda: None, npu_dynamic_quant=dynamic_quant),
    )
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    return calls


def _backend_reference(layer, x, bias):
    x2 = x.reshape(-1, x.shape[-1]).float()
    x_scale = x2.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
    x_q = (x2 / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    weight = layer.weight.float() * layer.weight_scale.float().unsqueeze(1)
    out = (x_q.float() * x_scale) @ weight.t()
    if bias is not None:
        out = out + bias.float()
    return out.to(x.dtype).reshape(*x.shape[:-1], layer.weight.shape[0])


@pytest.mark.parametrize("shape", [(6, 16), (2, 3, 16), (1, 2, 3, 16)])
def test_backend_matches_reference_for_2d_and_nd(monkeypatch, shape):
    calls = _backend_fixture(monkeypatch)
    layer, _ = _loaded_layer(16, 8, bias=True, seed=8)
    torch.manual_seed(9)
    x = torch.randn(*shape, dtype=torch.bfloat16)
    out = gemm_fp8_per_channel(layer, x, layer.bias)
    expected = _backend_reference(layer, x, layer.bias)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    rows = x.numel() // x.shape[-1]
    assert calls["quant"] == [((rows, 16), torch.float8_e4m3fn)]
    assert calls["mm"] == [
        (
            (rows, 16),
            (16, 8),
            (rows, 1),
            (1, 8),
            torch.bfloat16,
        )
    ]


def test_backend_accepts_noncontiguous_and_bias_free(monkeypatch):
    calls = _backend_fixture(monkeypatch)
    layer, _ = _loaded_layer(16, 8, bias=False, seed=10)
    torch.manual_seed(11)
    x = torch.randn(2, 16, 3, dtype=torch.bfloat16).transpose(1, 2)
    assert not x.is_contiguous()
    out = gemm_fp8_per_channel(layer, x, None)
    expected = _backend_reference(layer, x, None)
    assert out.shape == (2, 3, 8)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert calls["quant"][0][0] == (6, 16)
    assert calls["mm"][0][2] == (6, 1)


def test_backend_empty_batch_skips_ops(monkeypatch):
    calls = _backend_fixture(monkeypatch)
    layer, _ = _loaded_layer(16, 8, bias=False, seed=12)
    x = torch.empty(2, 0, 16, dtype=torch.bfloat16)
    out = gemm_fp8_per_channel(layer, x, None)
    assert out.shape == (2, 0, 8)
    assert out.dtype is torch.bfloat16
    assert calls["quant"] == []
    assert calls["mm"] == []


def test_backend_rejects_prequantized_spec():
    layer = SimpleNamespace(
        spec=SimpleNamespace(online=False),
        weight=torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(4),
    )
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="load-time quantized"):
        gemm_fp8_per_channel(layer, x, None)


def test_backend_reports_missing_dynamic_quant(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=lambda: None)
    )
    layer, _ = _loaded_layer(16, 8, bias=False, seed=13)
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="npu_dynamic_quant"):
        gemm_fp8_per_channel(layer, x, None)


def test_backend_validates_dtype_and_shapes(monkeypatch):
    _backend_fixture(monkeypatch)
    layer, _ = _loaded_layer(16, 8, bias=True, seed=14)
    with pytest.raises(RuntimeError, match="BF16"):
        gemm_fp8_per_channel(layer, torch.randn(2, 16, dtype=torch.float16), layer.bias)
    with pytest.raises(RuntimeError, match="expected K=16"):
        gemm_fp8_per_channel(layer, torch.randn(2, 8, dtype=torch.bfloat16), None)
    with pytest.raises(RuntimeError, match="bias dtype"):
        gemm_fp8_per_channel(
            layer,
            torch.randn(2, 16, dtype=torch.bfloat16),
            torch.zeros(8, dtype=torch.float32),
        )
    original_scale = layer.weight_scale.data
    layer.weight_scale.data = torch.ones(7)
    try:
        with pytest.raises(RuntimeError, match="one weight scale"):
            gemm_fp8_per_channel(layer, torch.randn(2, 16, dtype=torch.bfloat16), None)
    finally:
        layer.weight_scale.data = original_scale
