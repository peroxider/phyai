"""Define RMSNorm, LayerNorm, AdaRMSNorm, and fused normalization operations."""

from __future__ import annotations

from phyai.kernel.facts import lib, attrs, dtype, shape, device
from phyai.kernel.opspec import (
    Impl,
    OpSpec,
    Priority,
    fixed,
    any_float,
    matches_activation,
)
from phyai.kernel.registry import Catalog
from phyai.kernel.predicate import all_of, any_of, implies

NVIDIA = device.vendor == "nvidia"
NVIDIA_FLASHINFER = lib.has("flashinfer") & NVIDIA
AMD_AITER = all_of(
    device.vendor == "amd",
    lib.has("phyai_kernel"),
    lib.has("aiter"),
)
ILUVATAR = all_of(device.vendor == "iluvatar", lib.has("phyai_kernel"))
AMD_TRITON = lib.has("phyai_kernel") & (device.vendor == "amd")
# CoreX ships Triton and exposes the GPU as a CUDA device. The same kernels
# are eligible there; FlashInfer and the SM110 CUDA kernels stay NVIDIA-only.
TRITON_DEVICE = device.vendor.in_({"nvidia", "iluvatar"})

#: The dtypes the Triton norm entry points accept.
TRITON_FLOATS = frozenset({"bf16", "fp16", "fp32"})


def _bench_tensor(facts, device, role: str, *shape_dims: int):
    """Synthesize one benchmark tensor from a call's dtype facts."""

    import torch

    from phyai.kernel.call import torch_dtype
    from phyai.kernel.facts import MISSING

    name = facts.lookup(f"dtype.{role}")
    if name in (MISSING, None):
        raise NotImplementedError(f"benchmark needs dtype.{role}")
    return torch.randn(*shape_dims, device=device, dtype=torch_dtype(str(name)))


def _bench_dims(facts) -> tuple[int, int]:
    from phyai.kernel.facts import MISSING

    tokens, hidden = facts.lookup("shape.tokens"), facts.lookup("shape.hidden")
    if MISSING in (tokens, hidden):
        raise NotImplementedError("benchmark needs the tokens and hidden dimensions")
    return int(tokens), int(hidden)


def _bench_rmsnorm(facts, device):
    if facts.lookup("attrs.rank") == 3:
        # A dense 2-D sample cannot represent the 3-D row gaps. Keep the
        # policy order until this benchmark can synthesize the actual layout.
        raise NotImplementedError("3-D RMSNorm layout is not synthesized")
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    return (x, weight, 1e-6)


def _bench_rmsnorm_add(facts, device):
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    residual = _bench_tensor(facts, device, "residual", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    # The fused kernels mutate x and residual in place; values drifting
    # between timing iterations does not change the measured work.
    return (x, residual, weight, 1e-6)


def _bench_layernorm(facts, device):
    from phyai.kernel.facts import MISSING

    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    bias = None
    if facts.lookup("attrs.bias") not in (MISSING, None, False):
        bias = _bench_tensor(facts, device, "bias", hidden)
    return (x, weight, bias, 1e-6)


def _bench_adarmsnorm(facts, device):
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    modulation = _bench_tensor(facts, device, "modulation", tokens, 3 * hidden)
    return (x, modulation, 1e-6)


def _bench_weighted_adarmsnorm(facts, device):
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    gamma = _bench_tensor(facts, device, "gamma", 1, hidden)
    beta = _bench_tensor(facts, device, "beta", 1, hidden)
    return (x, weight, gamma, beta, 1e-6)


def _bench_rmsnorm_silu_mul(facts, device):
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    gate = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    return (x, gate, weight, 1e-6)


RMSNORM = OpSpec(
    name="rmsnorm",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    attributes=("variant",),
    optional_attributes=("rank",),
    params=("weight",),
    signature="(x, weight, eps) -> Tensor",
    bench_args=_bench_rmsnorm,
)

RMSNORM_ADD = OpSpec(
    name="rmsnorm_add",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight", "residual"),
    attributes=("variant",),
    params=("weight",),
    signature="(x, residual, weight, eps) -> (Tensor, Tensor)",
    bench_args=_bench_rmsnorm_add,
    doc="Fused residual add followed by RMSNorm, in place.",
)

RMSNORM_CAST_AFFINE = OpSpec(
    name="rmsnorm_cast_affine",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    attributes=("rank",),
    params=("weight",),
    signature="(x, weight, eps) -> Tensor",
    bench_args=_bench_rmsnorm,
    doc="RMSNorm with an activation-dtype cast before affine multiplication.",
)

LAYERNORM = OpSpec(
    name="layernorm",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    optional_dtypes=("bias",),
    attributes=("bias",),
    params=("weight", "bias"),
    signature="(x, weight, bias, eps) -> Tensor",
    bench_args=_bench_layernorm,
)

LAYERNORM_GATED_RESIDUAL = OpSpec(
    name="layernorm_gated_residual",
    dims=("tokens", "hidden"),
    dtypes=("input", "branch", "gate", "weight"),
    optional_dtypes=("bias",),
    attributes=("bias",),
    params=("weight", "bias"),
    signature="(x, branch, gate, weight, bias, eps) -> (Tensor, Tensor)",
    doc="Gated residual update with separately rounded operations, then affine LayerNorm.",
)

CHANNEL_L2_NORM = OpSpec(
    name="channel_l2_norm",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight", "compute"),
    optional_dtypes=("bias",),
    attributes=("channel_first", "bias", "fused_compatible", "restore_input_dtype"),
    params=("weight", "bias"),
    signature="(x, weight, bias, eps, *, channel_first, compute_dtype) -> Tensor",
    doc="Channel L2 normalization with separately rounded scale and affine operations.",
)

ADARMSNORM = OpSpec(
    name="adarmsnorm",
    dims=("tokens", "hidden", "cond_dim"),
    dtypes=("input", "modulation"),
    attributes=(),
    signature="(x, modulation, eps) -> (Tensor, Tensor)",
    doc="RMSNorm modulated by an external (scale, shift, gate) triple.",
    bench_args=_bench_adarmsnorm,
)


WEIGHTED_ADARMSNORM = OpSpec(
    name="weighted_adarmsnorm",
    dims=("batch", "tokens", "hidden"),
    dtypes=("input", "weight", "gamma", "beta"),
    attributes=(),
    signature="(x, weight, gamma, beta, eps) -> Tensor",
    doc="Weighted RMSNorm followed by condition-dependent FiLM modulation.",
    bench_args=_bench_weighted_adarmsnorm,
)

RMSNORM_SILU_MUL = OpSpec(
    name="rmsnorm_silu_mul",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    attributes=(),
    signature="(x, gate, weight, eps) -> Tensor",
    bench_args=_bench_rmsnorm_silu_mul,
)


# FlashInfer RMSNorm requires bf16 input and weight tensors.
FLASHINFER_RMSNORM = all_of(
    NVIDIA_FLASHINFER, dtype.input == "bf16", dtype.weight == "bf16"
)
MCFLASHINFER_RMSNORM = all_of(
    device.vendor == "metax",
    lib.has("mcflashinfer_norm"),
    shape.hidden > 0,
    shape.hidden % 8 == 0,
    dtype.input.in_({"bf16", "fp16"}),
    dtype.weight == dtype.input,
)

# The fused form also requires a bf16 residual tensor.
FLASHINFER_RMSNORM_ADD = all_of(FLASHINFER_RMSNORM, dtype.residual == "bf16")

# FlashInfer LayerNorm requires fp32 affine parameters when present.
FLASHINFER_LAYERNORM = all_of(
    NVIDIA_FLASHINFER,
    dtype.input == "bf16",
    dtype.weight == "fp32",
    implies(attrs.bias, dtype.bias == "fp32"),
)

# aiter's HIP RMSNorm takes a half-precision weight in the input dtype; an
# fp32 weight produces inf.
AITER_RMSNORM = all_of(
    AMD_AITER, dtype.input.in_({"bf16", "fp16"}), dtype.weight == dtype.input
)

# npu_add_rms_norm_v2 writes RMSNorm(x1 + x2) to x1 and x1 + x2 to x2.
# The operator is documented for Ascend 950PR/950DT; older architectures
# keep the reference path instead of selecting an unsupported kernel.
ASCEND_RMSNORM_ADD = all_of(
    device.vendor == "ascend",
    device.arch.in_({"ascend950dt", "ascend950pr", "ascend950"}),
    lib.has("torch_npu_add_rms_norm_v2"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.weight == dtype.input,
    dtype.residual == dtype.input,
    attrs.variant != "gemma",
    shape.tokens > 0,
    shape.hidden > 0,
)

# AdaRMSNorm has no fused Ascend operator. The fp32 RMS part can use the
# native RMSNorm kernel with a unit weight; the small modulation stays eager.
ASCEND_ADARMSNORM = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.modulation.in_({"bf16", "fp16", "fp32"}),
    shape.tokens > 0,
    shape.hidden > 0,
)

# Weighted AdaRMSNorm has no fused Ascend operator either. The fp32 RMS
# reduction can use native npu_rms_norm with the learned weight promoted to
# fp32; the FiLM broadcast stays eager in fp32.
ASCEND_WEIGHTED_ADARMSNORM = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.weight.in_({"bf16", "fp16", "fp32"}),
    dtype.gamma.in_({"bf16", "fp16", "fp32"}),
    dtype.beta.in_({"bf16", "fp16", "fp32"}),
    shape.batch > 0,
    shape.tokens > 0,
    shape.hidden > 0,
)

# Gated RMSNorm has no fused Ascend operator. The RMS reduction can use the
# native RMSNorm kernel with the learned weight promoted to fp32; the gate
# keeps the native SiLU activation and an eager multiply.
ASCEND_RMSNORM_SILU_MUL = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.weight.in_({"bf16", "fp16", "fp32"}),
    shape.tokens > 0,
    shape.hidden > 0,
)

TRITON_NORM_INPUT = lib.has("phyai_kernel") & dtype.input.in_(TRITON_FLOATS)
TRITON_NORM = TRITON_NORM_INPUT & TRITON_DEVICE
PORTABLE_TRITON_NORM = TRITON_NORM_INPUT & device.vendor.in_(
    {"nvidia", "metax", "iluvatar"}
)
RMSNORM_LAYOUT = any_of(attrs.rank.is_none(), attrs.rank.in_({2, 3}))

# Cast-before-affine RMSNorm has no fused Ascend operator. The fp32 RMS
# reduction can use the native RMSNorm kernel with a unit weight; the activation
# cast and learned affine multiply stay eager, matching the reference rounding.
ASCEND_RMSNORM_CAST_AFFINE = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.weight == dtype.input,
    shape.tokens > 0,
    shape.hidden > 0,
    RMSNORM_LAYOUT,
)

# Gated residual LayerNorm has no fused Ascend operator. The residual update
# stays eager in the activation dtype; the fp32 LayerNorm reduction and affine
# use PyTorch's vendor-dispatched operator before one cast back.
ASCEND_LAYERNORM_GATED_RESIDUAL = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu"),
    dtype.input.in_(TRITON_FLOATS),
    dtype.branch == dtype.input,
    dtype.gate == dtype.input,
    dtype.weight.in_(TRITON_FLOATS),
    implies(attrs.bias, dtype.bias.in_(TRITON_FLOATS)),
    shape.tokens > 0,
    shape.hidden > 0,
)


def _gemma(facts) -> bool:
    return facts is not None and facts.lookup("attrs.variant") == "gemma"


def _rmsnorm_flattened(function):
    def wrapped(x, weight, eps):
        original_shape = x.shape
        flattened = x.contiguous().view(-1, original_shape[-1])
        return function(flattened, weight, eps).view(original_shape)

    return wrapped


def _flashinfer_rmsnorm(facts, params):
    from flashinfer.norm import rmsnorm, gemma_rmsnorm

    gemma = _gemma(facts)
    function = gemma_rmsnorm if gemma else rmsnorm
    # McFlashInfer AOT and the Gemma CUDA JIT fallback take 2-D activations.
    if facts.lookup("device.vendor") == "metax" or (
        gemma and facts.lookup("attrs.rank") == 3
    ):
        return _rmsnorm_flattened(function)
    return function


def _flashinfer_rmsnorm_add(facts, params):
    from flashinfer.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    fused = gemma_fused_add_rmsnorm if _gemma(facts) else fused_add_rmsnorm

    def wrapped(x, residual, weight, eps):
        # Normalize the in-place CUDA operation to the declared tuple result.
        result = fused(x, residual, weight, eps)
        return (x, residual) if result is None else result

    return wrapped


def _mcflashinfer_rmsnorm_add(facts, params):
    fused = _flashinfer_rmsnorm_add(facts, params)
    fallback = _torch_rmsnorm_add(facts, params)

    def wrapped(x, residual, weight, eps):
        if (
            x.shape != residual.shape
            or not x.is_contiguous()
            or not residual.is_contiguous()
            or not weight.is_contiguous()
            or x.untyped_storage().data_ptr() == residual.untyped_storage().data_ptr()
        ):
            return fallback(x, residual, weight, eps)
        width = x.shape[-1]
        fused(x.view(-1, width), residual.view(-1, width), weight, eps)
        return x, residual

    return wrapped


def _ascend_rmsnorm_add(facts, params):
    import torch
    import torch_npu

    fallback = _torch_rmsnorm_add(facts, params)
    training_reference = _torch_rmsnorm_add_training(facts, params)
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    class _AddRmsNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x1, x2, gamma, epsilon):
            # The functional form returns (rstd, normalized, sum); the public
            # in-place form writes the latter two to x1 and x2.
            rstd, normalized, summed = torch_npu.npu_add_rms_norm_v2_functional(
                x1, x2, gamma, epsilon=epsilon
            )
            ctx.save_for_backward(summed, rstd, gamma)
            return normalized, summed

        @staticmethod
        def backward(ctx, grad_normalized, grad_summed):
            summed, rstd, gamma = ctx.saved_tensors
            if grad_normalized is None:
                dx = torch.zeros_like(summed)
                dgamma = torch.zeros_like(gamma)
            else:
                dx, dgamma = torch_npu.npu_rms_norm_backward(
                    grad_normalized.contiguous(), summed, gamma, rstd
                )
                dgamma = dgamma.to(gamma.dtype)
            if grad_summed is not None:
                dx.add_(grad_summed)
            return dx, dx, dgamma, None

    def fused(x, residual, weight, eps):
        width = x.shape[-1]
        training = torch.is_grad_enabled() and (
            x.requires_grad or residual.requires_grad or weight.requires_grad
        )
        if (
            x.dim() < 2
            or x.shape != residual.shape
            or x.dtype != residual.dtype
            or x.dtype != weight.dtype
            or x.dtype not in supported_dtypes
            or weight.ndim != 1
            or weight.numel() != width
            or x.numel() == 0
            or not x.is_contiguous()
            or not residual.is_contiguous()
            or not weight.is_contiguous()
            or x.device != residual.device
            or x.device != weight.device
            or x.untyped_storage().data_ptr() == residual.untyped_storage().data_ptr()
        ):
            if training:
                return training_reference(x, residual, weight, eps)
            return fallback(x, residual, weight, eps)
        if training:
            # The v2 operator is in-place, so training uses the functional form
            # plus the native RMSNorm backward.
            if not hasattr(torch_npu, "npu_add_rms_norm_v2_functional") or not hasattr(
                torch_npu, "npu_rms_norm_backward"
            ):
                return training_reference(x, residual, weight, eps)
            original_shape = x.shape
            normalized, summed = _AddRmsNorm.apply(
                x.view(-1, width),
                residual.view(-1, width),
                weight,
                eps,
            )
            return normalized.view(original_shape), summed.view(original_shape)
        # npu_add_rms_norm_v2 writes RMSNorm(x1 + x2) to x1 and x1 + x2 to x2,
        # returning rstd for backward passes.
        torch_npu.npu_add_rms_norm_v2(
            x.view(-1, width),
            residual.view(-1, width),
            weight,
            epsilon=eps,
        )
        return x, residual

    return fused


def _ascend_rmsnorm(facts, params):
    import torch_npu

    function = torch_npu.npu_gemma_rms_norm if _gemma(facts) else torch_npu.npu_rms_norm

    def rmsnorm(x, weight, eps):
        output, _ = function(x, weight.contiguous(), epsilon=eps)
        return output

    return _rmsnorm_flattened(rmsnorm)


def _ascend_layernorm(facts, params):
    import torch.nn.functional as F

    def layernorm(x, weight, bias, eps):
        # npu_layer_norm_eval is deprecated and does not dispatch through
        # aclnn on newer stacks. PyTorch dispatches to the vendor operator.
        return F.layer_norm(
            x.contiguous(),
            (x.shape[-1],),
            weight.contiguous(),
            None if bias is None else bias.contiguous(),
            eps,
        )

    return layernorm


def _ascend_adarmsnorm(facts, params):
    import torch
    import torch_npu

    fallback = _torch_adarmsnorm(facts, params)
    unit_weights = {}
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def adarmsnorm(x, modulation, eps):
        supported = (
            x.dim() >= 2
            and x.numel() > 0
            and modulation.ndim > 0
            and x.dtype in supported_dtypes
            and modulation.dtype in supported_dtypes
            and x.device == modulation.device
            and modulation.shape[-1] == 3 * x.shape[-1]
        )
        training = torch.is_grad_enabled() and (
            x.requires_grad or modulation.requires_grad
        )
        if not supported or training:
            return fallback(x, modulation, eps)
        promoted = x.float()
        width = promoted.shape[-1]
        key = (promoted.device, promoted.dtype, width)
        unit = unit_weights.get(key)
        if unit is None:
            unit = torch.ones(width, dtype=promoted.dtype, device=promoted.device)
            unit_weights[key] = unit
        flattened = promoted.contiguous().view(-1, width)
        normalized, _ = torch_npu.npu_rms_norm(flattened, unit, epsilon=eps)
        normalized = normalized.view(promoted.shape)
        scale, shift, gate = modulation.chunk(3, dim=-1)
        out = (normalized * (1 + scale.float()) + shift.float()).to(x.dtype)
        return out, gate.to(x.dtype)

    return adarmsnorm


def _ascend_weighted_adarmsnorm(facts, params):
    import torch
    import torch_npu

    fallback = _torch_weighted_adarmsnorm(facts, params)
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def weighted_adarmsnorm(x, weight, gamma, beta, eps):
        supported = (
            x.dim() in (2, 3)
            and x.shape[-1] > 0
            and x.numel() > 0
            and x.dtype in supported_dtypes
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and weight.dtype in supported_dtypes
            and gamma.ndim == 2
            and beta.ndim == 2
            and gamma.shape[0] in (1, x.shape[0])
            and beta.shape[0] in (1, x.shape[0])
            and gamma.shape[1] == x.shape[-1]
            and beta.shape[1] == x.shape[-1]
            and all(parameter.device == x.device for parameter in (weight, gamma, beta))
        )
        training = torch.is_grad_enabled() and any(
            tensor.requires_grad for tensor in (x, weight, gamma, beta)
        )
        if not supported or training:
            return fallback(x, weight, gamma, beta, eps)
        width = x.shape[-1]
        promoted = x.float().contiguous().view(-1, width)
        normalized_weighted, _ = torch_npu.npu_rms_norm(
            promoted, weight.float().contiguous(), epsilon=eps
        )
        normalized_weighted = normalized_weighted.view(x.shape)
        gamma_value = gamma.float()
        beta_value = beta.float()
        if x.dim() == 3:
            gamma_value = gamma_value.unsqueeze(1)
            beta_value = beta_value.unsqueeze(1)
        return ((1.0 + gamma_value) * normalized_weighted + beta_value).to(x.dtype)

    return weighted_adarmsnorm


def _ascend_rmsnorm_cast_affine(facts, params):
    import torch
    import torch_npu

    fallback = _torch_rmsnorm_cast_affine(facts, params)
    unit_weights = {}
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def rmsnorm_cast_affine(x, weight, eps):
        supported = (
            x.dim() >= 2
            and x.numel() > 0
            and x.dtype in supported_dtypes
            and weight.dtype in supported_dtypes
            and x.dtype == weight.dtype
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and x.device == weight.device
        )
        training = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
        if not supported or training:
            return fallback(x, weight, eps)
        promoted = x.float()
        width = promoted.shape[-1]
        key = (promoted.device, promoted.dtype, width)
        unit = unit_weights.get(key)
        if unit is None:
            unit = torch.ones(width, dtype=promoted.dtype, device=promoted.device)
            unit_weights[key] = unit
        normalized, _ = torch_npu.npu_rms_norm(
            promoted.contiguous().view(-1, width), unit, epsilon=eps
        )
        normalized = normalized.view(promoted.shape).to(x.dtype)
        return normalized * weight

    return rmsnorm_cast_affine


def _ascend_layernorm_gated_residual(facts, params):
    import torch

    fallback = _torch_layernorm_gated_residual(facts, params)
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def layernorm_gated_residual(x, branch, gate, weight, bias, eps):
        supported = (
            x.dim() == 3
            and x.numel() > 0
            and x.dtype in supported_dtypes
            and branch.shape == x.shape
            and branch.dtype == x.dtype
            and branch.device == x.device
            and gate.ndim == 2
            and gate.dtype == x.dtype
            and gate.device == x.device
            and gate.shape[0] in (1, x.shape[0])
            and gate.shape[1] in (1, x.shape[-1])
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and weight.dtype in supported_dtypes
            and weight.device == x.device
            and (
                bias is None
                or (
                    bias.ndim == 1
                    and bias.shape[0] == x.shape[-1]
                    and bias.dtype in supported_dtypes
                    and bias.device == x.device
                )
            )
        )
        training = torch.is_grad_enabled() and (
            x.requires_grad
            or branch.requires_grad
            or gate.requires_grad
            or weight.requires_grad
            or (bias is not None and bias.requires_grad)
        )
        if not supported or training:
            return fallback(x, branch, gate, weight, bias, eps)
        updated = (x + branch * gate.unsqueeze(1)).contiguous()
        normalized = torch.nn.functional.layer_norm(
            updated.float().contiguous(),
            (updated.shape[-1],),
            weight.float().contiguous(),
            None if bias is None else bias.float().contiguous(),
            eps,
        ).to(x.dtype)
        return normalized.contiguous(), updated

    return layernorm_gated_residual


def _ascend_rmsnorm_silu_mul(facts, params):
    import torch
    import torch_npu

    fallback = _torch_rmsnorm_silu_mul(facts, params)
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def rmsnorm_silu_mul(x, gate, weight, eps):
        supported = (
            x.dim() >= 2
            and x.numel() > 0
            and x.dtype in supported_dtypes
            and gate.dtype in supported_dtypes
            and weight.dtype in supported_dtypes
            and gate.shape == x.shape
            and weight.shape == (x.shape[-1],)
            and x.device == gate.device
            and x.device == weight.device
        )
        training = torch.is_grad_enabled() and (
            x.requires_grad or gate.requires_grad or weight.requires_grad
        )
        if not supported or training:
            return fallback(x, gate, weight, eps)
        width = x.shape[-1]
        promoted = x.float()
        normalized, _ = torch_npu.npu_rms_norm(
            promoted.contiguous().view(-1, width),
            weight.float().contiguous(),
            epsilon=eps,
        )
        normalized = normalized.view(promoted.shape).to(x.dtype)
        activated = torch.nn.functional.silu(
            gate.float().contiguous().view(-1, width)
        ).view(gate.shape)
        return normalized * activated.to(x.dtype)

    return rmsnorm_silu_mul


def _aiter_rmsnorm(facts, params):
    from phyai_kernel.aiter.norm import gemma_rmsnorm, rmsnorm

    return _rmsnorm_flattened(gemma_rmsnorm if _gemma(facts) else rmsnorm)


def _iluvatar_rmsnorm(facts, params):
    from phyai_kernel.iluvatar.norm import gemma_rmsnorm, rmsnorm

    return _rmsnorm_flattened(gemma_rmsnorm if _gemma(facts) else rmsnorm)


def _iluvatar_layernorm(facts, params):
    from phyai_kernel.iluvatar.norm import layernorm

    return layernorm


def _iluvatar_adarmsnorm(facts, params):
    from phyai_kernel.iluvatar.norm import adarmsnorm

    return adarmsnorm


def _iluvatar_rmsnorm_cast_affine(facts, params):
    from phyai_kernel.iluvatar.norm import rmsnorm_cast_affine

    return rmsnorm_cast_affine


def _iluvatar_rmsnorm_add(facts, params):
    from phyai_kernel.iluvatar.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    return gemma_fused_add_rmsnorm if _gemma(facts) else fused_add_rmsnorm


def _iluvatar_rmsnorm_silu_mul(facts, params):
    from phyai_kernel.iluvatar.norm import rmsnorm_silu_mul

    return rmsnorm_silu_mul


def _triton_rmsnorm(facts, params):
    from phyai_kernel import rmsnorm, gemma_rmsnorm

    function = gemma_rmsnorm if _gemma(facts) else rmsnorm
    if facts.lookup("attrs.rank") == 3:
        # Pass contiguous output geometry to the 2-D Triton implementation;
        # arbitrary outer strides can otherwise make its output reshape copy.
        return _rmsnorm_flattened(function)
    return function


def _triton_rmsnorm_add(facts, params):
    from phyai_kernel import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    return gemma_fused_add_rmsnorm if _gemma(facts) else fused_add_rmsnorm


def _triton_rmsnorm_cast_affine(facts, params):
    from phyai_kernel import rmsnorm_cast_affine

    return rmsnorm_cast_affine


def _torch_rmsnorm_cast_affine(facts, params):
    import torch

    def rmsnorm_cast_affine(x, weight, eps):
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        return normalized.to(x.dtype) * weight

    return rmsnorm_cast_affine


def _torch_rmsnorm_fn(gemma: bool):
    import torch

    def rmsnorm(x, weight, eps):
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        multiplier = 1.0 + weight.float() if gemma else weight.float()
        return (normalized * multiplier).to(x.dtype)

    return rmsnorm


def _torch_rmsnorm(facts, params):
    return _torch_rmsnorm_fn(_gemma(facts))


def _torch_rmsnorm_add(facts, params):
    inner = _torch_rmsnorm_fn(_gemma(facts))

    def fused(x, residual, weight, eps):
        residual.add_(x)
        return inner(residual, weight, eps), residual

    return fused


def _torch_rmsnorm_add_training(facts, params):
    inner = _torch_rmsnorm_fn(_gemma(facts))

    def fused(x, residual, weight, eps):
        summed = x + residual
        return inner(summed, weight, eps), summed

    return fused


def _flashinfer_layernorm(facts, params):
    from flashinfer.norm import layernorm

    return layernorm


def _triton_layernorm(facts, params):
    from phyai_kernel import layernorm

    return layernorm


def _torch_layernorm(facts, params):
    import torch

    def layernorm(x, weight, bias, eps):
        # Cast affine tensors to the input dtype for the reference operator.
        if weight.dtype != x.dtype:
            weight = weight.to(dtype=x.dtype)
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(dtype=x.dtype)
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)

    return layernorm


def _triton_layernorm_gated_residual(facts, params):
    from phyai_kernel.triton.layer_norm_residual import layernorm_gated_residual

    return layernorm_gated_residual


def _torch_layernorm_gated_residual(facts, params):
    import torch.nn.functional as F

    def layernorm_gated_residual(x, branch, gate, weight, bias, eps):
        updated = (x + branch * gate.unsqueeze(1)).contiguous()
        normalized = F.layer_norm(
            updated.float(),
            (x.shape[-1],),
            weight.float(),
            None if bias is None else bias.float(),
            eps,
        ).to(x.dtype)
        return normalized.contiguous(), updated

    return layernorm_gated_residual


def _triton_channel_l2_norm(facts, params):
    from phyai_kernel import channel_l2_norm

    return channel_l2_norm


def _torch_channel_l2_norm(facts, params):
    import torch.nn.functional as F

    restore_input_dtype = facts.lookup("attrs.restore_input_dtype") is not False

    def channel_l2_norm(x, weight, bias, eps, *, channel_first, compute_dtype):
        value = x if compute_dtype is None else x.to(compute_dtype)
        dim = 1 if channel_first else -1
        normalized = F.normalize(value, dim=dim, eps=eps)
        if restore_input_dtype:
            normalized = normalized.to(x.dtype)
        output = normalized * weight.numel() ** 0.5 * weight
        return output if bias is None else output + bias

    return channel_l2_norm


def _triton_adarmsnorm(facts, params):
    from phyai_kernel import adarmsnorm

    return adarmsnorm


def _triton_weighted_adarmsnorm(facts, params):
    import torch

    from phyai_kernel.triton.lingbot_norm import lingbot_adarmsnorm

    fallback = _torch_weighted_adarmsnorm(facts, params)
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def weighted_adarmsnorm(x, weight, gamma, beta, eps):
        supported = (
            x.is_cuda
            and x.dim() in (2, 3)
            and x.shape[-1] > 0
            and x.dtype in supported_dtypes
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and weight.dtype in supported_dtypes
            and gamma.ndim == 2
            and beta.ndim == 2
            and gamma.shape[0] in (1, x.shape[0])
            and beta.shape[0] in (1, x.shape[0])
            and gamma.shape[1] == x.shape[-1]
            and beta.shape[1] == x.shape[-1]
            and all(parameter.device == x.device for parameter in (weight, gamma, beta))
        )
        if not supported:
            return fallback(x, weight, gamma, beta, eps)
        return lingbot_adarmsnorm(x, weight, gamma, beta, eps=eps)

    return weighted_adarmsnorm


def _torch_weighted_adarmsnorm(facts, params):
    import torch

    def weighted_adarmsnorm(x, weight, gamma, beta, eps):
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

    return weighted_adarmsnorm


def _torch_adarmsnorm(facts, params):
    import torch

    def adarmsnorm(x, modulation, eps):
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        scale, shift, gate = modulation.chunk(3, dim=-1)
        out = (normalized * (1 + scale.float()) + shift.float()).to(x.dtype)
        return out, gate.to(x.dtype)

    return adarmsnorm


def _triton_rmsnorm_silu_mul(facts, params):
    from phyai_kernel import rmsnorm_silu_mul

    return rmsnorm_silu_mul


def _torch_rmsnorm_silu_mul(facts, params):
    import torch

    inner = _torch_rmsnorm_fn(False)

    def rmsnorm_silu_mul(x, gate, weight, eps):
        return inner(x, weight, eps) * torch.nn.functional.silu(gate.float()).to(
            x.dtype
        )

    return rmsnorm_silu_mul


def register(catalog: Catalog) -> None:
    for spec in (
        RMSNORM,
        RMSNORM_ADD,
        RMSNORM_CAST_AFFINE,
        LAYERNORM,
        LAYERNORM_GATED_RESIDUAL,
        CHANNEL_L2_NORM,
        ADARMSNORM,
        WEIGHTED_ADARMSNORM,
        RMSNORM_SILU_MUL,
    ):
        catalog.register_op(spec)

    catalog.register_many(
        (
            Impl(
                kernel_id="phyai_kernel.layernorm_gated_residual",
                op="layernorm_gated_residual",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    TRITON_NORM,
                    shape.hidden <= 8192,
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                    dtype.weight.in_(TRITON_FLOATS),
                    implies(attrs.bias, dtype.bias.in_(TRITON_FLOATS)),
                ),
                prepare=_triton_layernorm_gated_residual,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="ascend.layernorm_gated_residual",
                op="layernorm_gated_residual",
                priority=Priority.OPTIMIZED,
                when=ASCEND_LAYERNORM_GATED_RESIDUAL,
                prepare=_ascend_layernorm_gated_residual,
                params={"weight": any_float(), "bias": any_float()},
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.layernorm_gated_residual",
                op="layernorm_gated_residual",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                    dtype.weight.in_(TRITON_FLOATS),
                    implies(attrs.bias, dtype.bias.in_(TRITON_FLOATS)),
                ),
                prepare=_torch_layernorm_gated_residual,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="ascend.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.OPTIMIZED,
                when=ASCEND_RMSNORM_CAST_AFFINE,
                prepare=_ascend_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="iluvatar.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    RMSNORM_LAYOUT,
                    dtype.input == dtype.weight,
                ),
                prepare=_iluvatar_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    PORTABLE_TRITON_NORM, RMSNORM_LAYOUT, dtype.input == dtype.weight
                ),
                prepare=_triton_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="torch.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.in_(TRITON_FLOATS),
                    RMSNORM_LAYOUT,
                    dtype.input == dtype.weight,
                ),
                prepare=_torch_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
            ),
            # RMSNorm.
            Impl(
                kernel_id="flashinfer.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(FLASHINFER_RMSNORM, RMSNORM_LAYOUT),
                prepare=_flashinfer_rmsnorm,
                # Allocate gamma in the activation dtype.
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="mcflashinfer.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(MCFLASHINFER_RMSNORM, RMSNORM_LAYOUT),
                prepare=_flashinfer_rmsnorm,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="ascend.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    device.vendor == "ascend",
                    any_of(
                        all_of(lib.has("torch_npu"), attrs.variant != "gemma"),
                        all_of(
                            lib.has("torch_npu_gemma_rms_norm"),
                            attrs.variant == "gemma",
                        ),
                    ),
                    dtype.input.in_({"bf16", "fp16"}),
                    dtype.weight == dtype.input,
                    RMSNORM_LAYOUT,
                ),
                prepare=_ascend_rmsnorm,
                params={"weight": matches_activation()},
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="aiter.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(AITER_RMSNORM, RMSNORM_LAYOUT),
                prepare=_aiter_rmsnorm,
                params={"weight": matches_activation()},
                metadata={"package": "aiter"},
            ),
            Impl(
                kernel_id="iluvatar.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.weight == dtype.input,
                    RMSNORM_LAYOUT,
                ),
                prepare=_iluvatar_rmsnorm,
                params={"weight": matches_activation()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED,
                when=all_of(TRITON_NORM, RMSNORM_LAYOUT),
                prepare=_triton_rmsnorm,
                params={"weight": any_float()},
            ),
            Impl(
                kernel_id="torch.rmsnorm",
                op="rmsnorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(dtype.input.is_set(), RMSNORM_LAYOUT),
                prepare=_torch_rmsnorm,
                params={"weight": any_float()},
            ),
            # Fused RMSNorm and residual add.
            Impl(
                kernel_id="flashinfer.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=FLASHINFER_RMSNORM_ADD,
                prepare=_flashinfer_rmsnorm_add,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="mcflashinfer.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    MCFLASHINFER_RMSNORM,
                    dtype.residual == dtype.input,
                    shape.tokens > 0,
                ),
                prepare=_mcflashinfer_rmsnorm_add,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="iluvatar.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.weight == dtype.input,
                    dtype.residual == dtype.input,
                ),
                prepare=_iluvatar_rmsnorm_add,
                params={"weight": matches_activation()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="ascend.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=ASCEND_RMSNORM_ADD,
                prepare=_ascend_rmsnorm_add,
                params={"weight": matches_activation()},
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED,
                when=all_of(PORTABLE_TRITON_NORM, dtype.residual.in_(TRITON_FLOATS)),
                prepare=_triton_rmsnorm_add,
                params={"weight": any_float()},
            ),
            Impl(
                kernel_id="torch.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_rmsnorm_add,
                params={"weight": any_float()},
            ),
            # LayerNorm.
            Impl(
                kernel_id="ascend.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    device.vendor == "ascend",
                    lib.has("torch_npu"),
                    dtype.input.in_({"bf16", "fp16", "fp32"}),
                    dtype.weight == dtype.input,
                    implies(attrs.bias, dtype.bias == dtype.input),
                ),
                prepare=_ascend_layernorm,
                params={"weight": matches_activation(), "bias": matches_activation()},
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="iluvatar.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_({"bf16", "fp16", "fp32"}),
                    dtype.weight == dtype.input,
                    implies(attrs.bias, dtype.bias == dtype.input),
                ),
                prepare=_iluvatar_layernorm,
                params={"weight": matches_activation(), "bias": matches_activation()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="flashinfer.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED + 2,
                when=FLASHINFER_LAYERNORM,
                prepare=_flashinfer_layernorm,
                params={"weight": fixed("fp32"), "bias": fixed("fp32")},
            ),
            Impl(
                kernel_id="phyai_kernel.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED,
                when=TRITON_NORM,
                prepare=_triton_layernorm,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="torch.layernorm",
                op="layernorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_layernorm,
                # The reference path accepts any floating affine dtype.
                params={"weight": any_float(), "bias": any_float()},
            ),
            # Channel L2 normalization.
            Impl(
                kernel_id="phyai_kernel.channel_l2_norm",
                op="channel_l2_norm",
                priority=Priority.OPTIMIZED,
                when=all_of(PORTABLE_TRITON_NORM, attrs.fused_compatible),
                prepare=_triton_channel_l2_norm,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="torch.channel_l2_norm",
                op="channel_l2_norm",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_channel_l2_norm,
                params={"weight": any_float(), "bias": any_float()},
            ),
            # AdaRMSNorm.
            Impl(
                kernel_id="iluvatar.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.modulation.in_(TRITON_FLOATS),
                ),
                prepare=_iluvatar_adarmsnorm,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.OPTIMIZED,
                when=any_of(
                    TRITON_NORM,
                    all_of(AMD_TRITON, dtype.input.in_(TRITON_FLOATS)),
                    all_of(
                        device.vendor == "metax",
                        lib.has("phyai_kernel"),
                        shape.hidden > 0,
                        shape.hidden <= 8192,
                        dtype.input.in_(TRITON_FLOATS),
                        dtype.modulation.in_(TRITON_FLOATS),
                    ),
                ),
                prepare=_triton_adarmsnorm,
            ),
            Impl(
                kernel_id="ascend.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.OPTIMIZED,
                when=ASCEND_ADARMSNORM,
                prepare=_ascend_adarmsnorm,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_adarmsnorm,
            ),
            # Weighted AdaRMSNorm (LingBot-style FiLM norm).
            Impl(
                kernel_id="phyai_kernel.weighted_adarmsnorm",
                op="weighted_adarmsnorm",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    device.vendor == "nvidia",
                    lib.has("phyai_kernel"),
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.weight.in_(TRITON_FLOATS),
                    dtype.gamma.in_(TRITON_FLOATS),
                    dtype.beta.in_(TRITON_FLOATS),
                    shape.batch > 0,
                    shape.tokens > 0,
                    shape.hidden > 0,
                ),
                prepare=_triton_weighted_adarmsnorm,
            ),
            Impl(
                kernel_id="ascend.weighted_adarmsnorm",
                op="weighted_adarmsnorm",
                priority=Priority.OPTIMIZED,
                when=ASCEND_WEIGHTED_ADARMSNORM,
                prepare=_ascend_weighted_adarmsnorm,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.weighted_adarmsnorm",
                op="weighted_adarmsnorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.weight.in_(TRITON_FLOATS),
                    dtype.gamma.in_(TRITON_FLOATS),
                    dtype.beta.in_(TRITON_FLOATS),
                ),
                prepare=_torch_weighted_adarmsnorm,
            ),
            # RMSNorm with SiLU gating.
            Impl(
                kernel_id="iluvatar.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.weight == dtype.input,
                ),
                prepare=_iluvatar_rmsnorm_silu_mul,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.OPTIMIZED,
                when=all_of(TRITON_NORM, shape.hidden <= 8192),
                prepare=_triton_rmsnorm_silu_mul,
            ),
            Impl(
                kernel_id="ascend.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.OPTIMIZED,
                when=ASCEND_RMSNORM_SILU_MUL,
                prepare=_ascend_rmsnorm_silu_mul,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_rmsnorm_silu_mul,
            ),
        )
    )


__all__ = [
    "ADARMSNORM",
    "LAYERNORM",
    "CHANNEL_L2_NORM",
    "RMSNORM",
    "RMSNORM_ADD",
    "RMSNORM_SILU_MUL",
    "register",
]
