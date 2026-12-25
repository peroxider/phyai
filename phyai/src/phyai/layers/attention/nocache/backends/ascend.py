"""Ascend fused attention for padded self-attention and dense cross-attention."""

from __future__ import annotations

import torch

from phyai.layers.attention.nocache.base import (
    AttentionBackend,
    AttentionLayerProto,
    AttnCtx,
    AttnMetadata,
    AttnPlanHandle,
)


class AscendAttentionBackend(AttentionBackend):
    name = "ascend"

    def __init__(self, runner=None):
        from torch_npu import npu_fusion_attention

        self._attention = npu_fusion_attention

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
        if (
            not ctx.layout.is_padded()
            or ctx.mask is not None
            or ctx.attn_bias is not None
            or layer.sliding_window is not None
            or layer.logits_soft_cap is not None
        ):
            raise ValueError("Ascend fused attention requires dense padded inputs")
        mask = None
        if layer.causal:
            length = q.shape[1]
            if length != k.shape[1] or length > 2048:
                raise ValueError(
                    "Ascend causal attention requires equal lengths up to 2048"
                )
            # True denotes excluded positions in the CANN attention mask.
            mask = torch.ones(
                (length, length), device=q.device, dtype=torch.bool
            ).triu_(1)
        return self._attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            layer.num_heads,
            "BSND",
            atten_mask=mask,
            scale=layer.scale,
            keep_prob=1.0,
            sparse_mode=0,
        )[0]
