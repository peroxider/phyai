"""Rank-local validation for streamed Diffusers transformer weights."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import re
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.distributed as dist

from phyai.kernel.quantization import installed_quantization_profile_digest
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
        if any(
            not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in (self.layout_sha256, self.content_sha256)
        ):
            raise ValueError("Invalid Cosmos3 shard digest")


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
    quantization_profile: str | None = None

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


def _tensor_sha256(name: str, tensor: torch.Tensor) -> tuple[str, bytes]:
    if tensor.device.type == "npu":
        torch.npu.set_device(tensor.device)
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
        ).encode()
        + b"\n"
    )
    # Larger slices amortize device-to-host copies for multi-gigabyte shards.
    for block in _blocks(tensor, (64 << 20) // tensor.element_size()):
        digest.update(block)
    return name, digest.digest()


def content_sha256(parameters: dict[str, torch.Tensor]) -> str:
    """Return a deterministic SHA-256 tree digest of all parameter content.

    Leaves are computed in parallel; the root binds each sorted parameter name
    to its leaf digest. This keeps validation cryptographic while avoiding a
    single serial SHA-256 stream over multi-gigabyte shards.
    """
    names = sorted(parameters)
    if not names:
        return hashlib.sha256().hexdigest()
    workers = min(8, len(names))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        leaves = dict(pool.map(_tensor_sha256, names, (parameters[n] for n in names)))
    root = hashlib.sha256()
    for name in names:
        root.update(
            json.dumps([name, leaves[name].hex()], separators=(",", ":")).encode()
            + b"\n"
        )
    return root.hexdigest()


@torch.no_grad()
def validate_update(
    session: WeightLoadSession,
    version: int,
    *,
    hash_content: bool = False,
    expected_shard: Cosmos3ShardManifest | None = None,
    batch_finite_checks: bool = False,
    allow_missing: bool = False,
) -> Cosmos3WeightReceipt:
    """Apply the update and optionally keep omitted weights in place.

    ``allow_missing`` is for frozen prefixes: omitted weights retain their
    current values, while layout and content checks still span the complete
    transformer when requested.
    """
    if type(allow_missing) is not bool:
        raise TypeError("allow_missing must be a bool")
    if not session.seen:
        raise RuntimeError("Cosmos3 update did not load any transformer weights")
    if expected_shard is not None and not isinstance(
        expected_shard, Cosmos3ShardManifest
    ):
        raise TypeError("expected_shard must be a Cosmos3ShardManifest")
    if expected_shard is not None:
        expected_shard.validate()
    report = session.finish(strict=not allow_missing, require_all=True)
    return verify_loaded_shard(
        session,
        report,
        version,
        hash_content=hash_content,
        expected_shard=expected_shard,
        batch_finite_checks=batch_finite_checks,
        allow_missing=allow_missing,
    )


_FP8_DTYPES = tuple(
    dtype
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dtype := getattr(torch, name, None)) is not None
)


def _fp8_finite(tensor: torch.Tensor) -> torch.Tensor:
    """Check FP8 finiteness without allocating an FP32 copy."""
    if tensor.dtype is torch.float8_e4m3fn:
        bits = tensor.contiguous().view(torch.uint8)
        # E4M3FN has no infinity; exponent and mantissa all ones is NaN.
        return ((bits & 0x7F) != 0x7F).all()
    if tensor.dtype is torch.float8_e5m2:
        bits = tensor.contiguous().view(torch.uint8)
        # E5M2 has infinity at mantissa zero and NaN otherwise.
        return ((bits & 0x7C) != 0x7C).all()
    return torch.isfinite(tensor.to(torch.float32)).all()


def _finite_checks(tensors: list[torch.Tensor], *, batch: bool) -> list[torch.Tensor]:
    """Batch small contiguous destinations without copying large projections."""
    results = [_fp8_finite(t) for t in tensors if t.dtype in _FP8_DTYPES]
    tensors = [t for t in tensors if t.dtype not in _FP8_DTYPES]
    if not tensors:
        return results
    if not batch:
        results.extend(torch.isfinite(t).all() for t in tensors)
        return results

    def check(group: list[torch.Tensor]) -> torch.Tensor:
        return torch.isfinite(group[0] if len(group) == 1 else torch.cat(group)).all()

    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    sizes: dict[torch.dtype, int] = {}
    limit = 1 << 20
    for tensor in tensors:
        if tensor.nbytes >= limit or not tensor.is_contiguous():
            results.append(torch.isfinite(tensor).all())
            continue
        dtype = tensor.dtype
        group = groups.setdefault(dtype, [])
        size = sizes.get(dtype, 0)
        if size + tensor.nbytes > limit or len(group) == 128:
            results.append(check(group))
            group.clear()
            size = 0
        group.append(tensor.view(-1))
        sizes[dtype] = size + tensor.nbytes
    results.extend(check(group) for group in groups.values())
    return results


@torch.no_grad()
def verify_loaded_shard(
    session: WeightLoadSession,
    report: LoadReport,
    version: int,
    *,
    hash_content: bool,
    expected_shard: Cosmos3ShardManifest | None,
    batch_finite_checks: bool = False,
    allow_missing: bool = False,
) -> Cosmos3WeightReceipt:
    """Check packed destinations after either loader has run its post-load hooks.

    With ``allow_missing`` the untouched weights stay in place, so a frozen
    low-layer prefix can be excluded from the update while the complete
    destination layout and content digest still cover the whole transformer.
    """
    if not report.loaded or report.unexpected or (report.missing and not allow_missing):
        raise RuntimeError("Cannot verify an incomplete Cosmos3 transformer")
    keys = set(report.loaded)
    if allow_missing:
        keys.update(report.missing)
    loaded = set(report.loaded)
    parameters = {id(p): name for name, p in session.model.named_parameters()}
    derived_by_param: dict[int, tuple[torch.nn.Parameter, ...]] = {}
    for module in session.model.modules():
        spec = getattr(module, "spec", None)
        derived = getattr(spec, "derived_parameters", None)
        if not callable(derived):
            continue
        derived_params = tuple(derived(module))
        if not derived_params:
            continue
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.nn.Parameter):
            derived_by_param.setdefault(id(weight), derived_params)
    layout = []
    checks: dict[torch.device, list[torch.Tensor]] = {}
    destinations = {}
    for key in sorted(keys):
        param, shard, _ = session.index[key]
        if id(param) not in parameters or param.is_meta:
            raise RuntimeError(f"Invalid destination for Cosmos3 weight {key!r}")
        layout.append(
            (key, parameters[id(param)], shard, tuple(param.shape), str(param.dtype))
        )
        name = parameters[id(param)]
        if key in loaded and name not in destinations and param.is_floating_point():
            checks.setdefault(param.device, []).append(param)
        destinations[name] = param
        # Online quantization derives extra parameters (for example FP8
        # weight scales) that are not checkpoint keys. Include them in the
        # layout, finite checks, and content digest so a manifest cannot mix
        # execution profiles or leave stale scales unchecked.
        for derived_param in derived_by_param.get(id(param), ()):
            derived_name = parameters.get(id(derived_param))
            if derived_name is None:
                raise RuntimeError(
                    f"Derived parameter for Cosmos3 weight {key!r} is not registered"
                )
            if derived_name in destinations:
                continue
            layout.append(
                (
                    f"{key}#derived",
                    derived_name,
                    None,
                    tuple(derived_param.shape),
                    str(derived_param.dtype),
                )
            )
            if key in loaded and derived_param.is_floating_point():
                checks.setdefault(derived_param.device, []).append(derived_param)
            destinations[derived_name] = derived_param
    for device, tensors in checks.items():
        results = _finite_checks(tensors, batch=batch_finite_checks)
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
        version,
        rank,
        world_size,
        layout_sha256,
        report,
        manifest,
        installed_quantization_profile_digest(),
    )
