"""Rank-local validation for streamed Diffusers transformer weights."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.distributed as dist

from phyai.models.cosmos3.modeling_cosmos3 import cosmos3_weight_remap
from phyai.weights import LoadReport, WeightLoadSession


@dataclass(frozen=True)
class Cosmos3ShardManifest:
    """Expected local transformer state after loading and packing."""

    version: int
    rank: int
    world_size: int
    layout_sha256: str
    content_sha256: str

    def validate(self) -> None:
        if (
            any(type(v) is not int for v in (self.version, self.rank, self.world_size))
            or self.version < 0
            or not 0 <= self.rank < self.world_size
        ):
            raise ValueError("Invalid Cosmos3 shard version or placement")


def local_shard(shards: tuple[Cosmos3ShardManifest, ...]) -> Cosmos3ShardManifest:
    """Require a complete rank-ordered snapshot from a single publication."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if (
        not isinstance(shards, tuple)
        or len(shards) != world_size
        or any(
            not isinstance(shard, Cosmos3ShardManifest)
            or shard.rank != index
            or shard.world_size != world_size
            or shard.version != shards[0].version
            for index, shard in enumerate(shards)
        )
    ):
        raise ValueError(
            "Expected one ordered Cosmos3 manifest per rank at the same version"
        )
    for shard in shards:
        shard.validate()
    return shards[rank]


@dataclass(frozen=True)
class Cosmos3WeightReceipt:
    """Local readiness only. Content hashing is opt-in."""

    version: int
    rank: int
    world_size: int
    layout_sha256: str
    report: LoadReport
    manifest: Cosmos3ShardManifest | None = None

    @property
    def loaded(self) -> list[str]:
        return self.report.loaded


@lru_cache(maxsize=4096)
def update_key(name: str) -> str | None:
    """Cache only the static Diffusers name mapping, never a parameter or shard."""
    key = cosmos3_weight_remap(name)
    if key is None and not name.startswith("lm_head."):
        raise ValueError(f"Unknown Cosmos3 transformer weight {name!r}")
    return key


def _blocks(tensor: torch.Tensor, limit: int):
    """Yield bounded slices in logical C order, including for strided weights."""
    if tensor.numel() <= limit:
        yield tensor.contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        return
    rows = limit // (tensor.numel() // tensor.size(0))
    if not rows:
        for index in range(tensor.size(0)):
            yield from _blocks(tensor[index], limit)
    else:
        for start in range(0, tensor.size(0), rows):
            yield from _blocks(tensor[start : start + rows], limit)


def content_sha256(parameters: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(parameters.items()):
        digest.update(
            json.dumps(
                [name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
            ).encode()
            + b"\n"
        )
        for block in _blocks(tensor, (8 << 20) // tensor.element_size()):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def validate_update(
    session: WeightLoadSession,
    version: int,
    *,
    hash_content: bool = False,
    expected_shard: Cosmos3ShardManifest | None = None,
) -> Cosmos3WeightReceipt:
    if not session.seen:
        raise RuntimeError("Cosmos3 update did not load any transformer weights")
    if expected_shard is not None and not isinstance(
        expected_shard, Cosmos3ShardManifest
    ):
        raise TypeError("expected_shard must be a Cosmos3ShardManifest")
    if expected_shard is not None:
        expected_shard.validate()
    report = session.finish(strict=True, require_all=True)
    return verify_loaded_shard(
        session,
        report,
        version,
        hash_content=hash_content,
        expected_shard=expected_shard,
    )


@torch.no_grad()
def verify_loaded_shard(
    session: WeightLoadSession,
    report: LoadReport,
    version: int,
    *,
    hash_content: bool,
    expected_shard: Cosmos3ShardManifest | None,
) -> Cosmos3WeightReceipt:
    """Check packed destinations after either loader has run its post-load hooks."""
    if not report.loaded or report.missing or report.unexpected:
        raise RuntimeError("Cannot verify an incomplete Cosmos3 transformer")
    parameters = {id(p): name for name, p in session.model.named_parameters()}
    layout = []
    checks: dict[torch.device, list[torch.Tensor]] = {}
    destinations = {}
    for key in sorted(report.loaded):
        param, shard, _ = session.index[key]
        if id(param) not in parameters or param.is_meta:
            raise RuntimeError(f"Invalid destination for Cosmos3 weight {key!r}")
        layout.append(
            (key, parameters[id(param)], shard, tuple(param.shape), str(param.dtype))
        )
        name = parameters[id(param)]
        if name not in destinations and param.is_floating_point():
            checks.setdefault(param.device, []).append(torch.isfinite(param).all())
        destinations[name] = param
    for device, results in checks.items():
        if not torch.stack(results).all().item():
            raise ValueError(f"Nonfinite Cosmos3 weights on {device}")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    layout_sha256 = hashlib.sha256(
        json.dumps(layout, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = None
    if hash_content or expected_shard is not None:
        manifest = Cosmos3ShardManifest(
            version, rank, world_size, layout_sha256, content_sha256(destinations)
        )
        if expected_shard is not None and manifest != expected_shard:
            raise ValueError(
                f"Cosmos3 shard mismatch for rank {rank}, version {version}"
            )
    return Cosmos3WeightReceipt(
        version, rank, world_size, layout_sha256, report, manifest
    )
