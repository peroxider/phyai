"""Fp8Spec — ``torch.float8_e4m3fn`` weight with configurable scale granularity.

Linear-only today: ``allocate`` reads ``weight_shape`` as ``(out_per_rank,
in_per_rank)`` and the per-tensor / per-channel / block scale shapes are
all derived under that 2-D assumption. Implements both
:class:`WeightSpec` (storage) and
:class:`phyai.layers.quant.linear.LinearActivationQuant` (activation
quant hook).

``granularity`` selects between:

* ``PER_TENSOR``  — one scalar per logical matrix (fanned out to
  per-channel by :meth:`process_after_loading`) + one static
  activation scale.
* ``PER_CHANNEL`` — per-output-row weight scale, per-token (rowwise)
  activation scale computed at runtime.
* ``BLOCK``       — ``(out_per_rank // block_n, in_per_rank // block_k)``
  weight scale, per-token activation scale at block-K granularity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from phyai.layers.quant.base import AllocationRequest
from phyai.layers.quant.granularity import Granularity
from phyai.layers.quant.linear import ActivationView
from phyai.layers.quant.scheme import QDType, QuantScheme
from phyai.kernel.types import PhysicalSignature


_FP8_E4M3_AMAX = 448.0


def _convert_to_channelwise(
    scale_per_logical: torch.Tensor,
    logical_widths: list[int],
) -> torch.Tensor:
    """Fan a ``[L]`` per-logical-matrix scale out to ``[sum(widths)]`` per-channel."""
    return torch.cat(
        [scale_per_logical[i].expand(w) for i, w in enumerate(logical_widths)]
    )


@dataclass
class Fp8Spec:
    granularity: Granularity = Granularity.PER_CHANNEL
    block_shape: tuple[int, int] | None = None
    weight_dtype: torch.dtype = torch.float8_e4m3fn
    needs_act_quant: bool = True

    def __post_init__(self) -> None:
        if self.granularity == Granularity.BLOCK and self.block_shape is None:
            raise ValueError("Fp8Spec(granularity=BLOCK) requires block_shape")

    @property
    def physical_signature(self) -> PhysicalSignature:
        return PhysicalSignature(
            format="fp8_e4m3",
            granularity=self.granularity.value,
            block_shape=self.block_shape,
            scale_dtype="fp32",
            storage_dtype="fp8_e4m3",
        )

    @property
    def spec_id(self) -> str:
        if self.granularity == Granularity.BLOCK:
            assert self.block_shape is not None
            bn, bk = self.block_shape
            return f"fp8_block_{bn}_{bk}"
        return f"fp8_{self.granularity.value}"

    def allocate(self, layer: nn.Module, request: AllocationRequest) -> None:
        if len(request.weight_shape) != 2:
            raise ValueError(
                f"Fp8Spec.allocate expects a 2-D weight_shape (N, K), "
                f"got {request.weight_shape!r}"
            )
        out_per_rank, in_per_rank = request.weight_shape
        device = request.device

        layer.weight = nn.Parameter(
            torch.empty(
                out_per_rank, in_per_rank, dtype=self.weight_dtype, device=device
            ),
            requires_grad=False,
        )
        # TODO(quant-scales-from-disk): weight_scale / input_scale are
        # initialised to ones below and never loaded from disk. A future
        # fp8-quantised checkpoint will need extra placements (declared
        # by either this spec or the layer) to land their scales.

        if self.granularity == Granularity.PER_TENSOR:
            layer.weight_scale = nn.Parameter(
                torch.ones(
                    len(request.logical_widths),
                    dtype=torch.float32,
                    device=device,
                ),
                requires_grad=False,
            )
            layer.input_scale = nn.Parameter(
                torch.ones(1, dtype=torch.float32, device=device),
                requires_grad=False,
            )
        elif self.granularity == Granularity.PER_CHANNEL:
            layer.weight_scale = nn.Parameter(
                torch.ones(out_per_rank, dtype=torch.float32, device=device),
                requires_grad=False,
            )
        elif self.granularity == Granularity.BLOCK:
            assert self.block_shape is not None
            bn, bk = self.block_shape
            if out_per_rank % bn != 0:
                raise ValueError(
                    f"Fp8Spec(BLOCK): out_per_rank={out_per_rank} "
                    f"not divisible by block_n={bn}"
                )
            if in_per_rank % bk != 0:
                raise ValueError(
                    f"Fp8Spec(BLOCK): in_per_rank={in_per_rank} "
                    f"not divisible by block_k={bk}"
                )
            layer.weight_scale = nn.Parameter(
                torch.ones(
                    out_per_rank // bn,
                    in_per_rank // bk,
                    dtype=torch.float32,
                    device=device,
                ),
                requires_grad=False,
            )

        layer.logical_widths = list(request.logical_widths)

    def process_after_loading(self, layer: nn.Module) -> None:
        if self.granularity == Granularity.PER_TENSOR:
            # Fan one scalar per logical matrix out to a per-channel vector
            # so kernels can consume a uniform scale layout.
            layer.weight_scale = nn.Parameter(
                _convert_to_channelwise(layer.weight_scale, layer.logical_widths),
                requires_grad=False,
            )

    def quantize_activation(
        self,
        x: torch.Tensor,
        layer: nn.Module,
    ) -> ActivationView:
        if self.granularity == Granularity.PER_TENSOR:
            x_q = (
                (x.float() / layer.input_scale)
                .clamp(-_FP8_E4M3_AMAX, _FP8_E4M3_AMAX)
                .to(torch.float8_e4m3fn)
            )
            return ActivationView(x_q, layer.input_scale, Granularity.PER_TENSOR)

        if self.granularity in (Granularity.PER_CHANNEL, Granularity.BLOCK):
            # Per-token (rowwise) activation quant.
            x_amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            x_scale = (x_amax / _FP8_E4M3_AMAX).to(torch.float32)
            x_q = (x / x_scale).to(torch.float8_e4m3fn)
            return ActivationView(x_q, x_scale, self.granularity)

        raise RuntimeError(f"unhandled Fp8Spec granularity {self.granularity!r}")


_FP8_SOURCE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class _ParameterView:
    """Minimal parameter facade for weight loaders that read ``data``/``shape``."""

    __slots__ = ("data",)

    def __init__(self, data: torch.Tensor) -> None:
        self.data = data

    @property
    def shape(self) -> torch.Size:
        return self.data.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.data.dtype

    def numel(self) -> int:
        return self.data.numel()


def validate_online_fp8_scheme(scheme: QuantScheme) -> None:
    """Reject every online FP8 combination outside the Ascend 950 MVP.

    The policy parser accepts the full semantic quantization IR because NVIDIA
    backends use other granularities and dtypes. The device-aware subset is
    checked here, immediately before materializing an implementation.
    """

    weight = scheme.weight
    activation = scheme.input
    problems: list[str] = []
    if not scheme.online:
        problems.append("scheme.online must be true for load-time PTQ")
    if weight.dtype is not QDType.FP8_E4M3:
        problems.append(
            f"weight dtype {weight.dtype.value!r} is unsupported; use fp8_e4m3"
        )
    if weight.granularity is not Granularity.PER_CHANNEL:
        problems.append(
            f"weight granularity {weight.granularity.value!r} is unsupported; "
            "use per_channel"
        )
    if weight.block_shape is not None:
        problems.append("block_shape is not supported")
    if not weight.symmetric:
        problems.append("asymmetric weight quantization is not supported")
    if weight.micro_scaled:
        problems.append("micro-scaled weights are not supported")
    if weight.dynamic:
        problems.append("dynamic weight quantization is not supported")
    if activation is None:
        problems.append(
            "weight-only FP8 is not supported; use a dynamic fp8_e4m3 input"
        )
    else:
        if activation.dtype is not QDType.FP8_E4M3:
            problems.append(
                f"input dtype {activation.dtype.value!r} is unsupported; use fp8_e4m3"
            )
        if activation.granularity is not Granularity.PER_CHANNEL:
            problems.append(
                f"input granularity {activation.granularity.value!r} is unsupported; "
                "use per_channel (per-token) dynamic quantization"
            )
        if activation.block_shape is not None:
            problems.append("block input scales are not supported")
        if not activation.symmetric:
            problems.append("asymmetric input quantization is not supported")
        if not activation.dynamic:
            problems.append("static input scales are not supported; use dynamic=true")
        if activation.micro_scaled:
            problems.append("micro-scaled inputs are not supported")
    if problems:
        raise ValueError(
            "unsupported online FP8 scheme for Ascend 950: " + "; ".join(problems)
        )


@dataclass(frozen=True)
class Fp8OnlineSpec:
    """Load-time W8A8 E4M3 quantization for dense linear layers.

    Unlike :class:`Fp8Spec`, which describes an already-quantized checkpoint,
    this spec consumes dense BF16/FP16/FP32 weights, derives the per-output
    channel FP32 scale over the complete logical ``K`` dimension, and writes
    the FP8 weight and scale in place.  Each logical layer is committed as soon
    as all of its checkpoint shards have arrived, so the dense staging tensor
    never covers more than the layers currently being assembled.

    ``weight_scale`` follows the local output-channel layout: for
    :class:`~phyai.layers.linear.ColumnParallelLinear` and fused projections it
    is a slice of the global per-channel scale, while
    :class:`~phyai.layers.linear.RowParallelLinear` replicates the scale
    computed from the complete ``K`` on every rank.
    """

    granularity: Granularity = Granularity.PER_CHANNEL
    weight_dtype: torch.dtype = torch.float8_e4m3fn
    needs_act_quant: bool = True

    def __post_init__(self) -> None:
        if self.granularity is not Granularity.PER_CHANNEL:
            raise ValueError("Fp8OnlineSpec supports only per_channel weights")
        if self.weight_dtype is not torch.float8_e4m3fn:
            raise ValueError("Fp8OnlineSpec supports only float8_e4m3fn weights")

    @property
    def online(self) -> bool:
        return True

    @property
    def loads_scales_from_checkpoint(self) -> bool:
        return False

    @property
    def physical_signature(self) -> PhysicalSignature:
        return PhysicalSignature(
            format="fp8_e4m3",
            granularity=self.granularity.value,
            scale_dtype="fp32",
            storage_dtype="fp8_e4m3",
        )

    @property
    def spec_id(self) -> str:
        return f"fp8_{self.granularity.value}"

    def allocate(self, layer: nn.Module, request: AllocationRequest) -> None:
        if len(request.weight_shape) != 2 or request.fused_dim != 0:
            raise ValueError(
                "Fp8OnlineSpec requires a 2-D linear weight fused along dimension 0, "
                f"got shape {request.weight_shape!r}, fused_dim={request.fused_dim}"
            )
        if request.params_dtype is not torch.bfloat16:
            raise ValueError(
                "Fp8OnlineSpec requires BF16 layer precision in the MVP, "
                f"got {request.params_dtype}"
            )
        out_per_rank, in_per_rank = request.weight_shape
        if out_per_rank <= 0 or in_per_rank <= 0:
            raise ValueError("Fp8OnlineSpec requires positive local N and K")
        if not request.logical_widths or any(
            width <= 0 for width in request.logical_widths
        ):
            raise ValueError(
                "Fp8OnlineSpec logical_widths must contain positive widths"
            )
        if sum(request.logical_widths) != out_per_rank:
            raise ValueError(
                "Fp8OnlineSpec logical_widths must sum to the local output size"
            )

        layer.weight = nn.Parameter(
            torch.zeros(
                out_per_rank,
                in_per_rank,
                dtype=self.weight_dtype,
                device=request.device,
            ),
            requires_grad=False,
        )
        # The dense source is staged and quantized before it reaches ``weight``.
        layer.weight.loader_preserves_dtype = True
        layer.weight_scale = nn.Parameter(
            torch.ones(out_per_rank, dtype=torch.float32, device=request.device),
            requires_grad=False,
        )
        layer.logical_widths = list(request.logical_widths)
        layer._fp8_online_local_shape = (out_per_rank, in_per_rank)
        layer._fp8_online_pending = None
        layer._fp8_online_scales = None
        layer._fp8_online_loaded_shards = set()
        layer._fp8_online_prepared = False

    @staticmethod
    def _layer_name(layer: nn.Module) -> str:
        prefix = getattr(layer, "prefix", "")
        return prefix or type(layer).__name__

    @staticmethod
    def _expected_shards(layer: nn.Module) -> set[Any] | None:
        keys = getattr(layer.weight, "hf_keys", None)
        if not keys:
            return None
        shards: set[Any] = set()
        for item in keys:
            if isinstance(item, tuple) and len(item) >= 2:
                shards.add(item[1])
            else:
                shards.add(None)
        return shards

    @staticmethod
    def _default_loader_call(
        default_loader: Callable[[torch.nn.Parameter, torch.Tensor, Any], None],
        tensor: torch.Tensor,
        loaded: torch.Tensor,
        shard_id: Any,
    ) -> None:
        holder = _ParameterView(tensor)
        default_loader(holder, loaded, shard_id)

    def load_weight(
        self,
        layer: nn.Module,
        loaded: torch.Tensor,
        shard_id: int | str | None,
        default_loader: Callable[[torch.nn.Parameter, torch.Tensor, Any], None],
    ) -> None:
        if not isinstance(loaded, torch.Tensor) or loaded.ndim != 2:
            raise ValueError(
                "Fp8OnlineSpec.load_weight requires a 2-D source tensor, got "
                f"{type(loaded).__name__} shape {getattr(loaded, 'shape', None)}"
            )
        if loaded.dtype not in _FP8_SOURCE_DTYPES:
            raise ValueError(
                "Fp8OnlineSpec requires BF16, FP16, or FP32 checkpoint weights, "
                f"got {loaded.dtype}"
            )
        expected = self._expected_shards(layer)
        if expected is None:
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} has no hf_keys; "
                "cannot dispatch source shards"
            )
        if shard_id not in expected:
            raise ValueError(
                f"Fp8OnlineSpec got unexpected shard {shard_id!r} for layer "
                f"{self._layer_name(layer)!r}; expected {sorted(expected, key=str)}"
            )
        loaded_shards = layer._fp8_online_loaded_shards
        if shard_id in loaded_shards:
            raise RuntimeError(
                f"Fp8OnlineSpec received shard {shard_id!r} twice for layer "
                f"{self._layer_name(layer)!r}"
            )

        local_n, local_k = layer._fp8_online_local_shape
        global_k = getattr(layer, "input_size_global", local_k)
        if loaded.shape[1] != global_k:
            raise ValueError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} requires the "
                f"complete K={global_k} to compute global per-channel scales, "
                f"got source shape {tuple(loaded.shape)} for local weight "
                f"{tuple(layer._fp8_online_local_shape)}"
            )
        row_parallel = global_k > local_k
        if row_parallel and loaded.shape[0] != local_n:
            raise ValueError(
                f"Fp8OnlineSpec row-parallel layer {self._layer_name(layer)!r} "
                f"must receive the full output dimension N={local_n}, got "
                f"{loaded.shape[0]}"
            )
        if row_parallel and len(expected) != 1:
            raise ValueError(
                "Fp8OnlineSpec row-parallel scale layout requires a single source shard"
            )

        source = loaded.detach()
        if source.device.type != "cpu":
            source = source.to("cpu")
        if not torch.isfinite(source).all():
            raise ValueError(
                f"Fp8OnlineSpec source weights for layer {self._layer_name(layer)!r} "
                "contain NaN or Inf"
            )
        scale = source.float().abs().amax(dim=1) / _FP8_E4M3_AMAX
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(
                f"Fp8OnlineSpec computed an invalid weight scale for layer "
                f"{self._layer_name(layer)!r}"
            )

        pending = layer._fp8_online_pending
        if pending is None:
            pending = torch.empty(
                tuple(layer._fp8_online_local_shape),
                dtype=source.dtype,
                device="cpu",
            )
            layer._fp8_online_pending = pending
        elif pending.dtype != source.dtype:
            promoted = torch.promote_types(pending.dtype, source.dtype)
            pending = pending.to(promoted)
            source = source.to(promoted)
            layer._fp8_online_pending = pending

        # Stage the local weight slice first; then write the matching scale
        # slice through the same sharding/fusing loader.  A failure leaves the
        # shard unclaimed so the caller can abort the transaction.
        self._default_loader_call(default_loader, pending, source, shard_id)

        scales = layer._fp8_online_scales
        if row_parallel:
            if scales is None:
                scales = scale.clone()
            else:
                _copy_scale(scales, scale)
            layer._fp8_online_scales = scales
        else:
            if scales is None:
                scales = torch.zeros(local_n, dtype=torch.float32, device="cpu")
                layer._fp8_online_scales = scales
            self._default_loader_call(
                default_loader, scales.unsqueeze(1), scale.unsqueeze(1), shard_id
            )

        loaded_shards.add(shard_id)
        if loaded_shards == expected:
            self._commit(layer)

    def _commit(self, layer: nn.Module) -> None:
        pending = layer._fp8_online_pending
        scales = layer._fp8_online_scales
        if pending is None or scales is None:
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} is missing "
                "staged weight or scale data"
            )
        local_shape = tuple(layer._fp8_online_local_shape)
        if tuple(pending.shape) != local_shape:
            raise RuntimeError(
                f"Fp8OnlineSpec staged weight shape {tuple(pending.shape)} does not "
                f"match local shape {local_shape}"
            )
        if tuple(scales.shape) != (local_shape[0],):
            raise RuntimeError(
                f"Fp8OnlineSpec scale shape {tuple(scales.shape)} does not match "
                f"local N={local_shape[0]}"
            )
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError(
                f"Fp8OnlineSpec weight scales for layer {self._layer_name(layer)!r} "
                "contain NaN, Inf, or non-positive values"
            )

        source = pending.float()
        if not torch.isfinite(source).all():
            raise ValueError(
                f"Fp8OnlineSpec staged weights for layer {self._layer_name(layer)!r} "
                "contain NaN or Inf"
            )
        quantized = (
            (source / scales.unsqueeze(1))
            .clamp(-_FP8_E4M3_AMAX, _FP8_E4M3_AMAX)
            .to(torch.float8_e4m3fn)
        )
        if not torch.isfinite(quantized.to(torch.float32)).all():
            raise ValueError(
                f"Fp8OnlineSpec produced non-finite FP8 weights for layer "
                f"{self._layer_name(layer)!r}"
            )

        device = layer.weight.device
        layer.weight.data.copy_(quantized.to(device))
        layer.weight_scale.data.copy_(scales.to(device))
        layer._fp8_online_pending = None
        layer._fp8_online_scales = None
        layer._fp8_online_loaded_shards.clear()
        layer._fp8_online_prepared = True

    def process_after_loading(self, layer: nn.Module) -> None:
        if layer._fp8_online_loaded_shards or layer._fp8_online_pending is not None:
            missing = self._expected_shards(layer)
            loaded = set(layer._fp8_online_loaded_shards)
            # Drop the uncommitted staging so a failed transaction cannot
            # contaminate a later retry; the previously committed weight and
            # scale remain intact.
            layer._fp8_online_loaded_shards.clear()
            layer._fp8_online_pending = None
            layer._fp8_online_scales = None
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} received an "
                f"incomplete update: loaded shards {loaded}, "
                f"expected {sorted(missing or (), key=str)}"
            )
        if not layer._fp8_online_prepared:
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} has not received "
                "a complete weight"
            )
        if layer.weight.dtype is not self.weight_dtype:
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} weight dtype is "
                f"{layer.weight.dtype}, expected {self.weight_dtype}"
            )
        local_shape = tuple(layer._fp8_online_local_shape)
        if tuple(layer.weight.shape) != local_shape:
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} weight shape "
                f"{tuple(layer.weight.shape)} does not match {local_shape}"
            )
        if tuple(layer.weight_scale.shape) != (local_shape[0],):
            raise RuntimeError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} scale shape "
                f"{tuple(layer.weight_scale.shape)} does not match ({local_shape[0]},)"
            )
        if not torch.isfinite(layer.weight_scale).all():
            raise ValueError(
                f"Fp8OnlineSpec layer {self._layer_name(layer)!r} has non-finite "
                "weight scales"
            )

    def derived_parameters(self, layer: nn.Module) -> tuple[nn.Parameter, ...]:
        scale = getattr(layer, "weight_scale", None)
        if isinstance(scale, nn.Parameter):
            return (scale,)
        return ()

    def quantize_activation(
        self,
        x: torch.Tensor,
        layer: nn.Module,
    ) -> ActivationView:
        """Portable per-token reference; production execution uses NPU ops."""
        x_amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        x_scale = (x_amax / _FP8_E4M3_AMAX).to(torch.float32)
        x_q = (
            (x.float() / x_scale)
            .clamp(-_FP8_E4M3_AMAX, _FP8_E4M3_AMAX)
            .to(torch.float8_e4m3fn)
        )
        return ActivationView(x_q, x_scale, self.granularity)


def _copy_scale(destination: torch.Tensor, source: torch.Tensor) -> None:
    if destination.shape != source.shape:
        raise ValueError(
            f"Fp8OnlineSpec scale shape {tuple(source.shape)} does not match "
            f"destination {tuple(destination.shape)}"
        )
    destination.copy_(source)


__all__ = ["Fp8OnlineSpec", "Fp8Spec", "validate_online_fp8_scheme"]
