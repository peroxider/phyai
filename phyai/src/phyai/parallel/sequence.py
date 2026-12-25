"""Contiguous sequence partitions with a replicated suffix."""

from dataclasses import dataclass

import torch

from phyai.parallel.ops import all_gather


@dataclass(frozen=True)
class SequenceShard:
    """Split the first `tokens` positions of [B, S, ...] across a mesh group.

    A short final shard is padded locally. Only valid positions participate
    in the assembled sequence. Each rank owns a copy of any suffix.
    """

    tokens: int
    rank: int
    size: int
    group: str

    def __post_init__(self) -> None:
        if self.tokens < 1 or not 0 <= self.rank < self.size:
            raise ValueError("Expected positive sequence length and a valid group rank")

    @property
    def width(self) -> int:
        return (self.tokens + self.size - 1) // self.size

    def split(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] < self.tokens:
            raise ValueError("Input is shorter than the partitioned sequence")
        start = self.rank * self.width
        local = x[:, start : min(start + self.width, self.tokens)]
        parts = [local]
        if local.shape[1] < self.width:
            parts.append(
                x.new_zeros(x.shape[0], self.width - local.shape[1], *x.shape[2:])
            )
        if x.shape[1] > self.tokens:
            parts.append(x[:, self.tokens :])
        return torch.cat(parts, dim=1) if len(parts) > 1 else local.contiguous()

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] < self.width:
            raise ValueError("Input is shorter than the local shard")
        local = x[:, : self.width].transpose(0, 1).contiguous()
        full = all_gather(local, group=self.group, dim=0)[: self.tokens].transpose(0, 1)
        if x.shape[1] > self.width:
            return torch.cat((full, x[:, self.width :]), dim=1)
        return full.contiguous()

    def gather_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exchange only sharded K/V and assemble each attention input once."""
        width = self.width
        if (
            k.ndim < 2
            or k.shape != v.shape
            or k.shape[1] < width
            or prefix_k.shape != prefix_v.shape
            or prefix_k.shape[:1] != k.shape[:1]
            or prefix_k.ndim != k.ndim
            or prefix_k.shape[2:] != k.shape[2:]
        ):
            raise ValueError("Expected matching K/V pairs and a complete local shard")
        # Pack directly in token-major order. The suffix is local to every rank.
        packed = torch.stack(
            (k[:, :width].transpose(0, 1), v[:, :width].transpose(0, 1)), dim=2
        )
        gathered = all_gather(packed, group=self.group, dim=0)
        del packed
        video = gathered[: self.tokens].transpose(0, 1)
        return (
            torch.cat((prefix_k, video[:, :, 0], k[:, width:]), dim=1),
            torch.cat((prefix_v, video[:, :, 1], v[:, width:]), dim=1),
        )
