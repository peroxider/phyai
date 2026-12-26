"""Normalization layers for LingBot V2."""

import torch
from torch import nn

from phyai.kernel.call import CallSite
from phyai.layers.layer_norm import RMSNorm
from phyai.weights.shards import replicated


class LingBotV2RMSNorm(RMSNorm):
    """Round normalized activations before multiplying the RMSNorm weight."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        dtype: torch.dtype,
        device: torch.device | str,
        prefix: str = "",
    ) -> None:
        super().__init__(
            hidden_size,
            eps=eps,
            dtype=dtype,
            device=device,
            prefix=prefix,
            kernel_role="norm",
            cast_before_affine=True,
            fuse_cast_before_affine=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.dtype != x.dtype:
            promoted = x.float()
            normalized = promoted * torch.rsqrt(
                promoted.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
            )
            return (normalized.to(x.dtype) * self.weight.float()).to(x.dtype)
        return super().forward(x)


class LingBotV2LayerNorm(nn.Module):
    """Use two-pass statistics and separate FP32 affine operations."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        dtype: torch.dtype,
        device: torch.device | str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.bias = nn.Parameter(
            torch.zeros(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self._call = CallSite(
            "layernorm",
            role="layernorm",
            dims={"hidden": hidden_size},
            attrs={"bias": True},
        )
        if prefix:
            self.weight.hf_keys = [(f"{prefix}.weight", None)]
            self.weight.weight_loader = replicated()
            self.bias.hf_keys = [(f"{prefix}.bias", None)]
            self.bias.weight_loader = replicated()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.dtype != x.dtype or self.bias.dtype != x.dtype:
            return torch.nn.functional.layer_norm(
                x.float(),
                (x.shape[-1],),
                self.weight.float(),
                self.bias.float(),
                self.variance_epsilon,
            ).to(x.dtype)
        original_shape = x.shape
        flattened = x.contiguous().reshape(-1, x.shape[-1])
        handle = self._call.select(
            device=x.device,
            dtype={
                "input": x.dtype,
                "weight": self.weight.dtype,
                "bias": self.bias.dtype,
                "output": x.dtype,
            },
            dims={"tokens": flattened.shape[0], "hidden": x.shape[-1]},
        )
        return handle.execute(
            flattened,
            self.weight.data,
            self.bias.data,
            self.variance_epsilon,
        ).reshape(original_shape)
