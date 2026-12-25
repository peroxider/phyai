"""One-way Nano condition handoff for explicitly enabled single-rank replicas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import torch
from safetensors.torch import load, save

from phyai.models.cosmos3.modeling_cosmos3 import Cosmos3Condition
from phyai.models.cosmos3.requests_cosmos3_policy import Cosmos3ActionRequest
from phyai.models.cosmos3.weights_cosmos3 import content_sha256
from phyai.runtime.noise import NoisePlan


@dataclass(frozen=True)
class Cosmos3PreparePrefix:
    observation_id: str
    request: Cosmos3ActionRequest


@dataclass(frozen=True)
class Cosmos3Prefix:
    """Immutable wire image. The checksum detects corruption on a trusted link."""

    header: bytes = field(repr=False)
    payload: bytes = field(repr=False)
    sha256: str

    @property
    def nbytes(self) -> int:
        return len(self.header) + len(self.payload) + len(self.sha256)


@dataclass(frozen=True)
class Cosmos3UsePrefix:
    prefix: Cosmos3Prefix
    observation_id: str
    expected_weight_version: int
    noise_plan: NoisePlan
    initial_video_noise: torch.Tensor | None = None
    initial_action_noise: torch.Tensor | None = None


def model_digest(transformer, vae=None) -> str:
    """Bind the handoff to actual loaded parameters, including local packing."""
    digest = hashlib.sha256(
        json.dumps(asdict(transformer.config), sort_keys=True).encode()
    )
    digest.update(content_sha256(dict(transformer.named_parameters())).encode())
    if vae is not None:
        digest.update(json.dumps(asdict(vae.config), sort_keys=True).encode())
        digest.update(content_sha256(dict(vae.named_parameters())).encode())
    return digest.hexdigest()


def _checksum(header, payload):
    digest = hashlib.sha256(header)
    digest.update(payload)
    return digest.hexdigest()


def _versions(plan):
    return [plan.weights_version, plan.transform_version, plan.runtime_version]


@torch.no_grad()
def prepare_prefix(
    scheduler, job: Cosmos3PreparePrefix, version: int, model_sha256: str
):
    request = job.request
    if not isinstance(job.observation_id, str) or not job.observation_id.strip():
        raise ValueError("An observation ID is required")
    if (
        type(request.expected_weight_version) is not int
        or request.expected_weight_version != version
    ):
        raise RuntimeError("Prefix requires the current explicit weight version")
    if (
        request.mode != "policy"
        or request.guidance_scale != 1
        or request.command is not None
        or request.noise_plan is None
        or not request.record_receipt
        or request.cond_action is not None
        or request.initial_video_noise is not None
        or request.initial_action_noise is not None
        or request.text_ids.ndim != 2
        or request.text_ids.shape[0] != 1
    ):
        raise ValueError(
            "Expected one unpaired policy observation without guidance or injected samples"
        )
    video = request.cond_video_latents
    if request.cond_video_pixels is not None:
        if video is not None or scheduler.vae_runner is None:
            raise ValueError(
                "Pixel observations require an encoder and no supplied latents"
            )
        video = scheduler.vae_runner.encode(request.cond_video_pixels)
    if video is None or tuple(video.shape) != (
        1,
        scheduler.latent_channel,
        *request.video_shape,
    ):
        raise ValueError("Prefix requires full singleton observation latents")
    clean = (
        (0,)
        if request.cond_frame_indexes is None
        else tuple(request.cond_frame_indexes)
    )
    if (
        not clean
        or len(set(clean)) != len(clean)
        or any(type(i) is not int or not 0 <= i < request.video_shape[0] for i in clean)
    ):
        raise ValueError("Expected distinct valid clean frame indices")
    scheduler.runner.reset()
    condition = scheduler.runner.condition(
        "cond",
        request.text_ids,
        request.text_mask,
        request.video_shape,
        request.fps,
        action_len=request.action_chunk,
    )
    tensors = {
        "ids": request.text_ids,
        "mask": request.text_mask,
        "video": video[:, :, list(clean)],
        "cos": condition.freqs_gen[0],
        "sin": condition.freqs_gen[1],
    }
    for i, (k, v) in enumerate(condition.cached_kv):
        tensors[f"k{i}"] = k
        tensors[f"v{i}"] = v
    # Detach views from the live runner and from each other before serialization.
    packed = {
        k: v.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        for k, v in tensors.items()
    }
    if any(
        not torch.isfinite(t).all().item()
        for t in packed.values()
        if t.is_floating_point()
    ):
        raise ValueError("Prefix contains nonfinite values")
    payload = save(packed)
    header = json.dumps(
        dict(
            schema=1,
            observation_id=job.observation_id,
            version=version,
            model=model_sha256,
            versions=_versions(request.noise_plan),
            video_shape=request.video_shape,
            clean=clean,
            domain_id=request.domain_id,
            action_chunk=request.action_chunk,
            raw_action_dim=request.raw_action_dim,
            action_dim=request.action_dim,
            fps=request.fps,
            steps=request.num_inference_steps,
            flow_noise_level=request.flow_noise_level,
            train_steps=request.num_train_timesteps,
            seed=request.seed,
            flow_shift=scheduler._flow_shift,
            karras=scheduler._use_karras_sigmas,
        ),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return Cosmos3Prefix(header, payload, _checksum(header, payload))


@torch.no_grad()
def restore_prefix(scheduler, job: Cosmos3UsePrefix, version: int, model_sha256: str):
    wire = job.prefix
    if (
        not isinstance(wire, Cosmos3Prefix)
        or type(wire.header) is not bytes
        or type(wire.payload) is not bytes
    ):
        raise TypeError("Expected immutable Cosmos3 prefix bytes")
    if _checksum(wire.header, wire.payload) != wire.sha256:
        raise ValueError("Corrupt Cosmos3 prefix")
    meta = json.loads(wire.header)
    if (
        meta["schema"] != 1
        or meta["observation_id"] != job.observation_id
        or meta["version"] != version
        or type(job.expected_weight_version) is not int
        or job.expected_weight_version != version
        or meta["model"] != model_sha256
        or meta["versions"] != _versions(job.noise_plan)
        or meta["flow_shift"] != scheduler._flow_shift
        or meta["karras"] != scheduler._use_karras_sigmas
    ):
        raise RuntimeError("Prefix observation, model, version or sampler mismatch")
    data = load(wire.payload)
    shape = tuple(meta["video_shape"])
    clean = tuple(meta["clean"])
    config = scheduler.transformer.config
    count = config.num_hidden_layers
    hp, wp, _, _ = scheduler.transformer._pad_to_patch_size(*shape[1:])
    tokens = shape[0] * hp * wp + meta["action_chunk"]
    kv_shape = (1, int(data["mask"].sum()), config.num_key_value_heads, config.head_dim)
    for key in ("cos", "sin", *(f"{p}{i}" for i in range(count) for p in ("k", "v"))):
        expected = (
            (1, tokens, 1, config.head_dim) if key in ("cos", "sin") else kv_shape
        )
        if data[key].shape != expected or data[key].dtype != scheduler.dtype:
            raise ValueError(f"Invalid prefix tensor {key}")
        data[key] = data[key].to(scheduler.device)
    video = data["video"]
    if video.shape != (1, scheduler.latent_channel, len(clean), *shape[1:]):
        raise ValueError("Invalid prefix observation shape")
    full = video.new_zeros((1, scheduler.latent_channel, *shape))
    full[:, :, list(clean)] = video
    request = Cosmos3ActionRequest(
        text_ids=data["ids"],
        text_mask=data["mask"],
        neg_text_ids=data["ids"],
        neg_text_mask=data["mask"],
        video_shape=shape,
        mode="policy",
        domain_id=meta["domain_id"],
        action_chunk=meta["action_chunk"],
        raw_action_dim=meta["raw_action_dim"],
        action_dim=meta["action_dim"],
        fps=meta["fps"],
        cond_video_latents=full,
        cond_frame_indexes=clean,
        seed=meta["seed"],
        num_inference_steps=meta["steps"],
        flow_noise_level=meta["flow_noise_level"],
        num_train_timesteps=meta["train_steps"],
        guidance_scale=1.0,
        expected_weight_version=version,
        noise_plan=job.noise_plan,
        candidate_count=len(job.noise_plan.case_ids),
        initial_video_noise=job.initial_video_noise,
        initial_action_noise=job.initial_action_noise,
    )
    condition = Cosmos3Condition(
        cached_kv=[(data[f"k{i}"], data[f"v{i}"]) for i in range(count)],
        freqs_gen=(data["cos"], data["sin"]),
        video_shape=shape,
        action_len=request.action_chunk,
    )
    return request, condition
