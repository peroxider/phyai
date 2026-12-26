"""Conditional affine modulation with explicit intermediate rounding."""

from __future__ import annotations

from phyai.kernel.facts import device, dtype, lib, shape
from phyai.kernel.opspec import Impl, OpSpec, Priority
from phyai.kernel.predicate import all_of
from phyai.kernel.registry import Catalog


MODULATE = OpSpec(
    name="modulate",
    dims=("batch", "tokens", "hidden"),
    dtypes=("input", "shift", "scale"),
    signature="(x, shift, scale) -> Tensor",
    doc="Compute x * (1 + scale[:, None]) + shift[:, None], rounding each operation.",
)


LAYERNORM_MODULATE = OpSpec(
    name="layernorm_modulate",
    dims=("batch", "tokens", "hidden"),
    dtypes=("input", "shift", "scale"),
    attributes=("residual",),
    signature="(x, shift, scale, eps, residual=None) -> (Tensor, Tensor)",
    doc="Non-affine LayerNorm and modulation with optional rounded residual add.",
)


# LayerNorm modulation has no fused Ascend operator. The optional residual add
# and modulation arithmetic stay eager; the fp32 non-affine LayerNorm can use
# PyTorch's vendor-dispatched operator before one cast back.
ASCEND_LAYERNORM_MODULATE = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.shift == dtype.input,
    dtype.scale == dtype.input,
    shape.batch > 0,
    shape.tokens > 0,
    shape.hidden > 0,
)


def _triton_modulate(facts, params):
    from phyai_kernel import modulate

    return modulate


def _torch_modulate(facts, params):
    def modulate(x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    return modulate


def _triton_layernorm_modulate(facts, params):
    from phyai_kernel import layernorm_modulate

    return layernorm_modulate


def _torch_layernorm_modulate(facts, params):
    import torch.nn.functional as F

    def layernorm_modulate(x, shift, scale, eps, residual=None):
        updated = x if residual is None else x + residual
        normalized = F.layer_norm(updated.float(), (updated.shape[-1],), eps=eps).to(
            x.dtype
        )
        return normalized * (1 + scale[:, None]) + shift[:, None], updated

    return layernorm_modulate


def _ascend_layernorm_modulate(facts, params):
    import torch

    fallback = _torch_layernorm_modulate(facts, params)
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    def layernorm_modulate(x, shift, scale, eps, residual=None):
        supported = (
            x.dim() == 3
            and x.numel() > 0
            and x.dtype in supported_dtypes
            and shift.ndim == 2
            and scale.ndim == 2
            and shift.dtype == x.dtype
            and scale.dtype == x.dtype
            and shift.device == x.device
            and scale.device == x.device
            and shift.shape[0] in (1, x.shape[0])
            and scale.shape[0] in (1, x.shape[0])
            and shift.shape[1] in (1, x.shape[2])
            and scale.shape[1] in (1, x.shape[2])
            and (
                residual is None
                or (
                    residual.shape == x.shape
                    and residual.dtype == x.dtype
                    and residual.device == x.device
                )
            )
        )
        training = torch.is_grad_enabled() and (
            x.requires_grad
            or shift.requires_grad
            or scale.requires_grad
            or (residual is not None and residual.requires_grad)
        )
        if not supported or training:
            return fallback(x, shift, scale, eps, residual)
        updated = x if residual is None else x + residual
        normalized = torch.nn.functional.layer_norm(
            updated.float().contiguous(),
            (updated.shape[-1],),
            eps=eps,
        ).to(x.dtype)
        return normalized * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), updated

    return layernorm_modulate


def register(catalog: Catalog) -> None:
    catalog.register_op(MODULATE)
    catalog.register_op(LAYERNORM_MODULATE)
    catalog.register_many(
        (
            Impl(
                kernel_id="phyai_kernel.modulate",
                op="modulate",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    lib.has("phyai_kernel"),
                    lib.has("triton"),
                    device.vendor.in_({"nvidia", "iluvatar"}),
                    dtype.input.in_({"fp16", "bf16", "fp32"}),
                    dtype.shift == dtype.input,
                    dtype.scale == dtype.input,
                ),
                prepare=_triton_modulate,
            ),
            Impl(
                kernel_id="torch.modulate",
                op="modulate",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_modulate,
            ),
            Impl(
                kernel_id="phyai_kernel.layernorm_modulate",
                op="layernorm_modulate",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    lib.has("phyai_kernel"),
                    lib.has("triton"),
                    device.vendor.in_({"nvidia", "iluvatar"}),
                    dtype.input.in_({"fp16", "bf16", "fp32"}),
                    dtype.shift == dtype.input,
                    dtype.scale == dtype.input,
                    shape.hidden <= 8192,
                ),
                prepare=_triton_layernorm_modulate,
            ),
            Impl(
                kernel_id="ascend.layernorm_modulate",
                op="layernorm_modulate",
                priority=Priority.OPTIMIZED,
                when=ASCEND_LAYERNORM_MODULATE,
                prepare=_ascend_layernorm_modulate,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.layernorm_modulate",
                op="layernorm_modulate",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_layernorm_modulate,
            ),
        )
    )


__all__ = ["MODULATE", "LAYERNORM_MODULATE", "register"]
