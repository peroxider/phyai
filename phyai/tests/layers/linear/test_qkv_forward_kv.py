"""CPU contracts for projecting only the K/V suffix of a fused QKV layer."""

import pytest
import torch
import torch.nn.functional as F

from phyai.engine_config import DenseParallelConfig, ParallelConfig
from phyai.layers.linear import QKVParallelLinear
from phyai.parallel.layout import build_rank_layout
from phyai.parallel.mesh import Mesh
from phyai.parallel.state import clear_meshes, register_mesh, registered_meshes


@pytest.fixture
def fake_mesh():
    saved = registered_meshes()
    clear_meshes()

    def _register(*, tp_size=1, rank=0):
        layout = build_rank_layout(
            ParallelConfig(dense=DenseParallelConfig(tp_size=tp_size))
        )
        register_mesh(Mesh(layout, rank=rank, name="model"))

    try:
        yield _register
    finally:
        clear_meshes()
        for mesh in saved:
            register_mesh(mesh)


def make_layer(
    fake_mesh, *, tp_size=1, rank=0, bias=False, dtype=torch.bfloat16, **kwargs
):
    fake_mesh(tp_size=tp_size, rank=rank)
    layer = QKVParallelLinear(
        32,
        8,
        4,
        num_kv_heads=2,
        bias=bias,
        params_dtype=dtype,
        device="cpu",
        prefix="attn.qkv_proj",
        **kwargs,
    )
    torch.manual_seed(7)
    layer.weight.data.normal_()
    if bias:
        layer.bias.data.normal_()
    return layer


@pytest.mark.parametrize(("tp_size", "rank"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(5, 32), (2, 3, 32)])
def test_forward_kv_matches_kv_suffix(fake_mesh, tp_size, rank, dtype, bias, shape):
    layer = make_layer(fake_mesh, tp_size=tp_size, rank=rank, bias=bias, dtype=dtype)
    x = torch.randn(*shape, dtype=dtype)
    full, _ = layer(x)
    q_size, _, _ = layer.output_partition_sizes
    actual = layer.forward_kv(x)
    assert actual.shape == full[..., q_size:].shape
    torch.testing.assert_close(actual, full[..., q_size:], atol=0, rtol=0)
    expected = F.linear(
        x,
        layer.weight[q_size:],
        None if layer.bias is None else layer.bias[q_size:],
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_forward_kv_skips_full_projection(fake_mesh):
    layer = make_layer(fake_mesh)
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16)

    def fail(*args, **kwargs):
        raise AssertionError("full projection invoked")

    layer.forward = fail
    kv = layer.forward_kv(x)
    assert kv.shape == (*x.shape[:-1], sum(layer.output_partition_sizes[1:]))


@pytest.mark.parametrize("kwargs", [{"skip_bias_add": True}, {"gather_output": True}])
def test_forward_kv_fallback_keeps_full_projection_contract(fake_mesh, kwargs):
    layer = make_layer(fake_mesh, bias=True, **kwargs)
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16)
    full, _ = layer(x)
    q_size = layer.output_partition_sizes[0]
    torch.testing.assert_close(layer.forward_kv(x), full[..., q_size:], atol=0, rtol=0)
