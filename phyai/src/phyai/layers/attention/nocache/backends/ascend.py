"""Ascend inference attention for padded self-attention and dense cross-attention."""

from __future__ import annotations

import torch

from phyai.layers.attention.nocache.base import (
    AttentionBackend,
    AttentionLayerProto,
    AttnCtx,
    AttnMetadata,
    AttnPlanHandle,
)

# The right-down causal sparse mode takes a compressed lower-triangular mask
# of this fixed side length. Share one read-only mask per device.
_OPTIMIZED_CAUSAL_MASK_SIZE = 2048
_OPTIMIZED_CAUSAL_MASKS: dict[torch.device, torch.Tensor] = {}


def _optimized_causal_mask(device: torch.device) -> torch.Tensor:
    mask = _OPTIMIZED_CAUSAL_MASKS.get(device)
    if mask is None:
        # True denotes excluded positions; the allowed region is the lower
        # triangle including the diagonal.
        mask = torch.ones(
            (1, 1, _OPTIMIZED_CAUSAL_MASK_SIZE, _OPTIMIZED_CAUSAL_MASK_SIZE),
            device=device,
            dtype=torch.bool,
        ).triu_(1)
        _OPTIMIZED_CAUSAL_MASKS[device] = mask
    return mask


class AscendAttentionBackend(AttentionBackend):
    name = "ascend"

    def __init__(self, runner=None):
        from torch_npu import npu_fused_infer_attention_score

        self._attention = npu_fused_infer_attention_score
        self._training = None

    def _training_attention(self):
        # The fused inference operator has no backward. Training stays on
        # SDPA, which is differentiable and dispatches to the NPU kernel.
        if self._training is None:
            from phyai.layers.attention.nocache.backends.sdpa import (
                SdpaAttentionBackend,
            )

            self._training = SdpaAttentionBackend()
        return self._training

    def supports_capture(self) -> bool:
        return True

    def init_forward_metadata(self, meta: AttnMetadata) -> AttnPlanHandle:
        return AttnPlanHandle()

    def forward(
        self,
        layer: AttentionLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: AttnCtx,
    ) -> torch.Tensor:
        if ctx.mode.is_idle():
            return torch.zeros_like(q)
        if torch.is_grad_enabled() and (
            q.requires_grad or k.requires_grad or v.requires_grad
        ):
            return self._training_attention().forward(layer, q, k, v, ctx)
        if (
            not ctx.layout.is_padded()
            or ctx.mask is not None
            or ctx.attn_bias is not None
            or layer.sliding_window is not None
            or layer.logits_soft_cap is not None
        ):
            raise ValueError("Ascend attention requires dense padded inputs")
        mask = None
        sparse_mode = 0
        if layer.causal:
            length = q.shape[1]
            if length != k.shape[1]:
                raise ValueError(
                    "Ascend causal attention requires equal query and key lengths"
                )
            if length > _OPTIMIZED_CAUSAL_MASK_SIZE:
                # True denotes excluded positions in the compressed mask.
                mask = _optimized_causal_mask(q.device)
                sparse_mode = 3
            else:
                # The CANN mask needs a 3D or 4D shape even when it is shared
                # by every batch and head. True denotes excluded positions.
                mask = torch.ones(
                    (1, 1, length, length), device=q.device, dtype=torch.bool
                ).triu_(1)
        if layer.num_kv_heads <= 0 or layer.num_heads % layer.num_kv_heads != 0:
            raise ValueError(
                "Ascend inference attention requires num_heads to be a "
                "multiple of num_kv_heads"
            )
        if layer.num_heads // layer.num_kv_heads > 64:
            raise ValueError(
                "Ascend inference attention limits the query/key head ratio to 64"
            )
        return self._attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            atten_mask=mask,
            num_heads=layer.num_heads,
            scale=layer.scale,
            input_layout="BSND",
            num_key_value_heads=layer.num_kv_heads,
            sparse_mode=sparse_mode,
        )[0]
