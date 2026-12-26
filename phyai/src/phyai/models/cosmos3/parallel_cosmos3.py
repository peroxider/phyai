"""Parallel-domain contract for one Cosmos3 model replica."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from phyai.engine_config import ParallelConfig
from phyai.parallel import all_gather, default_mesh
from phyai.parallel.sequence import SequenceShard


class Cosmos3Context:
    """Shard GEN video queries. Replicate UND and auxiliary tokens exactly once."""

    def __init__(
        self,
        shard: SequenceShard,
        batch: int,
        suffix: int,
        prompt: int,
        device: torch.device,
    ):
        self.shard = shard
        if device.type == "cuda":
            try:
                from magi_attention.api import flex_flash_attn_func
            except ImportError as exc:
                raise RuntimeError("Cosmos3 CUDA CP requires MagiAttention") from exc
            self._magi = flex_flash_attn_func
            starts = torch.arange(batch + 1, device=device, dtype=torch.int32)
            spans = torch.stack((starts[:-1], starts[1:]), dim=1)
            self.q_ranges = spans * (shard.width + suffix)
            self.k_ranges = spans * (prompt + shard.tokens + suffix)
        elif device.type not in ("cpu", "npu"):
            raise RuntimeError(f"No Cosmos3 CP attention backend for {device.type}")

    def gather_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble the full attention key/value view for this CP rank."""
        return self.shard.gather_kv(k, v, prefix_k, prefix_v)

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        prefix_k: torch.Tensor,
        prefix_v: torch.Tensor,
    ) -> torch.Tensor:
        k, v = self.gather_kv(k, v, prefix_k, prefix_v)
        if q.device.type in ("cpu", "npu"):
            # CPU is the Gloo numerical reference. Ascend has no MagiAttention;
            # the model normally routes NPU CP through its configured
            # Attention layer, so this SDPA path is a direct-call fallback.
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                enable_gqa=q.size(2) != k.size(2),
            ).transpose(1, 2)
        out, _ = self._magi(
            q.flatten(0, 1).contiguous(),
            k.flatten(0, 1),
            v.flatten(0, 1),
            q_ranges=self.q_ranges,
            k_ranges=self.k_ranges,
        )
        return out.view_as(q)


def uses_cp_attention_layer(device: torch.device) -> bool:
    """Return whether CP should reuse the model's configured Attention layer.

    Ascend has no MagiAttention. The model gathers the full K/V view and calls
    its Attention layer, which selects the native inference operator and falls
    back to SDPA for gradients. CUDA keeps MagiAttention; CPU keeps its SDPA
    reference path.
    """
    return device.type == "npu"


def group_rank_size(group: str) -> tuple[int, int]:
    """Return the local rank and size for a Cosmos3 communication group.

    EngineCore initializes the default mesh before constructing a scheduler.
    Let lookup errors propagate so a malformed multi-rank deployment cannot
    silently execute a different (single-rank) algorithm.
    """
    mesh = default_mesh()
    return mesh.group_rank(group), mesh.group_size(group)


@contextmanager
def replica_agreement(
    device: torch.device | str, subject: str
) -> Iterator[dict[str, object]]:
    """All participating ranks must validate and agree before leaving this scope.

    Only wrap local work. A rank that fails validation still joins the same
    fixed-size collective as its peers, before any rank publishes a result.
    """
    metadata: dict[str, object] = {}
    if group_rank_size("world")[1] == 1:
        yield metadata
        return
    error = None
    try:
        yield metadata
        payload = json.dumps((subject, metadata), sort_keys=True, allow_nan=False)
        signature = list(hashlib.sha256(payload.encode()).digest())
    except BaseException as exc:
        # Cooperative cancellation must cast a rejection too. Propagate the
        # original exception once peers have received the vote.
        error = exc
        signature = [-1] * 32
    local = torch.tensor([signature], dtype=torch.int32, device=device)
    signatures = all_gather(local, group="world", dim=0)
    if error is not None:
        raise error
    if not torch.equal(signatures, local.expand_as(signatures)):
        raise RuntimeError(f"Replica ranks rejected or disagreed on the {subject}")


def validate_cosmos3_parallel(
    parallel: ParallelConfig, replica_world_size: int | None = None
) -> None:
    """Reject parallel sizes Cosmos3 does not implement.

    Each CP rank holds a dense replica for its local video tokens. TP groups
    must coincide for attention and dense projections within each replica.
    """
    if parallel.outer.cfg_size not in (1, 2):
        raise ValueError(
            "Cosmos3 CFG parallelism supports cfg_size=1 or 2, got "
            f"{parallel.outer.cfg_size}."
        )
    resolved = parallel.resolve(
        parallel.infer_replica_world_size()
        if replica_world_size is None
        else replica_world_size
    )
    if (
        resolved.dense.dp_size != resolved.attention.cp_size
        or (resolved.dense.sequence_parallel and resolved.dense.tp_size == 1)
        or resolved.attention.dp_size != 1
        or resolved.attention.decode_cp_size != 1
        or resolved.attention.tp_size != resolved.dense.tp_size
    ):
        raise ValueError(
            "Cosmos3 requires matching dense/attention TP groups, dense DP=attention CP, "
            "attention DP=1, decode CP=1, and TP>1 for sequence parallelism."
        )


__all__ = [
    "group_rank_size",
    "replica_agreement",
    "uses_cp_attention_layer",
    "validate_cosmos3_parallel",
]
