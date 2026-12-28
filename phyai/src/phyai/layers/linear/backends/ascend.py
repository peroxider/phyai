"""Ascend 950 dense W8A8 E4M3 linear execution.

The runtime path is intentionally narrow: ``torch_npu.npu_dynamic_quant``
produces per-token FP8 activations and FP32 scales, then ``torch._scaled_mm``
(dispatched to the Ascend operator by ``torch_npu``) applies the per-channel
weight scale and optional BF16 bias.  No reference dequantization fallback is
kept here; a missing operator or unsupported dtype is an error so the caller
cannot silently execute BF16.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _import_torch_npu():
    try:
        import torch_npu
    except Exception as exc:  # pragma: no cover - depends on the NPU runtime
        raise RuntimeError(
            "Ascend FP8 linear requires torch_npu with npu_dynamic_quant and "
            "torch._scaled_mm support"
        ) from exc
    return torch_npu


def _dynamic_quant_fp8(x: torch.Tensor, torch_npu) -> tuple[torch.Tensor, torch.Tensor]:
    op = getattr(torch_npu, "npu_dynamic_quant", None)
    if not callable(op):
        raise RuntimeError(
            "torch_npu.npu_dynamic_quant is required for Ascend FP8 linear; "
            "install a torch_npu build that provides the FP8 dynamic quant op"
        )
    x_q, x_scale = op(x.contiguous(), dst_type=torch.float8_e4m3fn)
    if x_q.dtype is not torch.float8_e4m3fn:
        raise RuntimeError(
            "npu_dynamic_quant did not return float8_e4m3fn activations; "
            f"got {x_q.dtype}"
        )
    rows = x.shape[0]
    if x_scale.numel() != rows:
        raise RuntimeError(
            "npu_dynamic_quant returned one scale per row is required; "
            f"got {tuple(x_scale.shape)} for {rows} rows"
        )
    return x_q, x_scale.reshape(rows, 1).contiguous()


def gemm_fp8_per_channel(
    layer: nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Run ``x @ weight.T + bias`` with online FP8 weights and activations."""
    if not getattr(layer.spec, "online", False):
        raise RuntimeError(
            "Ascend FP8 GEMM supports only load-time quantized layers; "
            "Fp8Spec checkpoint scales are not executable on this path"
        )
    if x.dtype is not torch.bfloat16:
        raise RuntimeError(f"Ascend FP8 GEMM requires BF16 activations, got {x.dtype}")
    if layer.weight.dtype is not torch.float8_e4m3fn:
        raise RuntimeError(
            f"Ascend FP8 GEMM requires float8_e4m3fn weights, got {layer.weight.dtype}"
        )
    if layer.weight.ndim != 2:
        raise RuntimeError(
            f"Ascend FP8 GEMM requires a 2-D weight, got {tuple(layer.weight.shape)}"
        )
    in_features = layer.weight.shape[1]
    out_features = layer.weight.shape[0]
    if x.shape[-1] != in_features:
        raise RuntimeError(
            f"Ascend FP8 GEMM expected K={in_features}, got input shape {tuple(x.shape)}"
        )
    weight_scale = getattr(layer, "weight_scale", None)
    if not isinstance(weight_scale, torch.Tensor):
        raise RuntimeError("Ascend FP8 GEMM requires layer.weight_scale")
    if weight_scale.numel() != out_features:
        raise RuntimeError(
            "Ascend FP8 GEMM requires one weight scale per output channel; "
            f"got {tuple(weight_scale.shape)} for N={out_features}"
        )
    if bias is not None:
        if bias.dtype is not x.dtype:
            raise RuntimeError(
                "Ascend FP8 GEMM requires the bias dtype to match the output; "
                f"got bias {bias.dtype} and output {x.dtype}"
            )
        if bias.numel() != out_features:
            raise RuntimeError(
                f"Ascend FP8 GEMM bias has {bias.numel()} elements for N={out_features}"
            )

    leading_shape = x.shape[:-1]
    x_2d = x.reshape(-1, in_features).contiguous()
    if x_2d.shape[0] == 0:
        return x.new_empty((*leading_shape, out_features))

    torch_npu = _import_torch_npu()
    x_q, x_scale = _dynamic_quant_fp8(x_2d, torch_npu)
    weight_scale_2d = weight_scale.reshape(1, -1).contiguous()
    out = torch._scaled_mm(
        x_q,
        layer.weight.t(),
        x_scale,
        weight_scale_2d,
        bias=bias,
        out_dtype=x.dtype,
    )
    if out.dtype is not x.dtype:
        raise RuntimeError(f"Ascend FP8 GEMM returned {out.dtype}, expected {x.dtype}")
    return out.reshape(*leading_shape, out_features)


__all__ = ["gemm_fp8_per_channel"]
