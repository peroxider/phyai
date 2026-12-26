"""CPU contracts for the stateless weighted AdaRMSNorm layer."""

import pytest
import torch

from phyai.layers.layer_norm import WeightedAdaRMSNorm


def reference(x, weight, gamma, beta, eps=1e-6):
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
    ("shape", "modulation_batch", "dtypes"),
    [
        ((4, 128), 4, ("bf16", "bf16", "bf16", "bf16")),
        ((2, 3, 128), 2, ("bf16", "bf16", "bf16", "bf16")),
        ((2, 3, 128), 1, ("bf16", "bf16", "bf16", "bf16")),
        ((2, 3, 128), 2, ("bf16", "fp32", "fp16", "bf16")),
    ],
)
def test_weighted_adarmsnorm_cpu_forward(shape, modulation_batch, dtypes):
    torch_dtypes = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    x_dtype, weight_dtype, gamma_dtype, beta_dtype = (
        torch_dtypes[name] for name in dtypes
    )
    norm = WeightedAdaRMSNorm(eps=1e-6)
    x = torch.randn(*shape).to(x_dtype)
    weight = torch.randn(shape[-1]).to(weight_dtype)
    gamma = torch.randn(modulation_batch, shape[-1]).to(gamma_dtype)
    beta = torch.randn(modulation_batch, shape[-1]).to(beta_dtype)
    out = norm(x, weight, gamma, beta)
    assert out.dtype == x.dtype
    assert out.shape == x.shape
    torch.testing.assert_close(out, reference(x, weight, gamma, beta))


def test_weighted_adarmsnorm_cpu_gradients():
    norm = WeightedAdaRMSNorm(eps=1e-6)
    x = torch.randn(2, 3, 64, requires_grad=True)
    weight = torch.randn(64, requires_grad=True)
    gamma = torch.randn(2, 64, requires_grad=True)
    beta = torch.randn(2, 64, requires_grad=True)
    out = norm(x, weight, gamma, beta)
    grad = torch.randn_like(out)
    (out * grad).sum().backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_gamma = gamma.detach().clone().requires_grad_()
    reference_beta = beta.detach().clone().requires_grad_()
    reference_out = reference(
        reference_x, reference_weight, reference_gamma, reference_beta
    )
    (reference_out * grad).sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)
    torch.testing.assert_close(gamma.grad, reference_gamma.grad)
    torch.testing.assert_close(beta.grad, reference_beta.grad)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda args: args[:2] + (args[2][:0], args[3]),
        lambda args: args[:2] + (args[2][:1].double(), args[3]),
        lambda args: (args[0][0], args[1], args[2], args[3]),
        lambda args: (args[0], args[1][:-1], args[2], args[3]),
    ],
)
def test_weighted_adarmsnorm_validates_inputs(mutation):
    norm = WeightedAdaRMSNorm(eps=1e-6)
    x = torch.randn(2, 3, 64).bfloat16()
    weight = torch.randn(64).bfloat16()
    gamma = torch.randn(2, 64).bfloat16()
    beta = torch.randn(2, 64).bfloat16()
    with pytest.raises(ValueError):
        norm(*mutation((x, weight, gamma, beta)))
