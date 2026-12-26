"""Cosmos3 action and policy plugin entry."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import ClassVar

import torch

from phyai.engine import Engine, EngineCore, Entry, EntryArgs
from phyai.engine_config import ParallelConfig, get_engine_config
from phyai.runtime.policy_pair import PolicyPair, PolicyPairGate
from phyai.layers.quant.active import resolve_quant_plan, use_quant_plan
from phyai.models.cosmos3.batching_cosmos3 import Cosmos3BatchAdapter
from phyai.models.cosmos3.configuration_cosmos3 import (
    Cosmos3Config,
    Cosmos3WanVAEConfig,
)
from phyai.models.cosmos3.modeling_cosmos3 import (
    Cosmos3Transformer,
    cosmos3_weight_remap,
)
from phyai.models.cosmos3.parallel_cosmos3 import (
    group_rank_size,
    replica_agreement,
    validate_cosmos3_parallel,
)
from phyai.models.cosmos3.prefix_cosmos3 import (
    Cosmos3Prefix,
    Cosmos3PreparePrefix,
    Cosmos3UsePrefix,
    model_digest,
    prepare_prefix,
    restore_prefix,
)
from phyai.models.cosmos3.requests_cosmos3_policy import (
    Cosmos3ActionRequest,
    Cosmos3RolloutResult,
)
from phyai.models.cosmos3.weights_cosmos3 import (
    Cosmos3ShardManifest,
    Cosmos3WeightReceipt,
    content_sha256,
    local_shard,
    update_key,
    validate_update,
    verify_loaded_shard,
)
from phyai.models.cosmos3.sampler_unipc import resolve_use_karras_sigmas
from phyai.models.cosmos3.scheduler_cosmos3_policy import Cosmos3PolicyScheduler
from phyai.models.cosmos3.vae_wan import Cosmos3WanVAE, cosmos3_vae_weight_remap
from phyai.utils import get_logger, load_config
from phyai.weights import WeightLoadSession, load_pretrained


logger = get_logger(__name__)


@dataclass
class Cosmos3PolicyArgs(EntryArgs):
    """Args bundle for the cosmos3 action/policy plugin."""

    checkpoint_dir: str | Path | None = None
    config: Cosmos3Config | None = None
    # Default flow_shift for the action-policy sampler.
    flow_shift: float = 10.0
    # UniPC sigma schedule: True=Karras (the checkpoint scheduler_config.json
    # default), False=linear-flow + flow_shift. ``None`` reads ``use_karras_sigmas``
    # from the checkpoint's ``scheduler/scheduler_config.json`` (falling back to True).
    use_karras_sigmas: bool | None = None
    decode_video: bool = False
    weight_strict: bool = False
    # Load the VAE for pixel observations without decoding the rollout video.
    encode_video: bool = False
    precompute_unipc: bool = False
    require_committed_pair: bool = False
    cache_conditions: bool = True
    enable_prefix_handoff: bool = False
    encode_first_frame_only: bool = False
    restore_shards: tuple[Cosmos3ShardManifest, ...] | None = None
    skip_unused_video: bool = False


@Engine.register
class Cosmos3PolicyEntry(Entry):
    """Cosmos3 action inference plugin (policy / forward_dynamics / inverse_dynamics)."""

    name: ClassVar[str] = "cosmos3_policy"
    batch_adapter = Cosmos3BatchAdapter()
    args_cls: ClassVar[type[EntryArgs]] = Cosmos3PolicyArgs

    unused_parallel_domains = frozenset({"moe"})
    parallel_domains: ClassVar[frozenset[str]] = frozenset(
        {"cfg", "dense", "attention"}
    )

    @classmethod
    def validate_parallel(
        cls, parallel: ParallelConfig, replica_world_size: int | None = None
    ) -> None:
        super().validate_parallel(parallel, replica_world_size)
        validate_cosmos3_parallel(parallel, replica_world_size)

    def __init__(self) -> None:
        self.transformer: Cosmos3Transformer | None = None
        self.vae: Cosmos3WanVAE | None = None
        self.scheduler: Cosmos3PolicyScheduler | None = None
        self.decode_video = False
        self.skip_unused_video = False
        self.weight_version = 0
        self.pair_gate: PolicyPairGate | None = None
        self.weight_update: WeightLoadSession | None = None
        self._weights_dirty = False
        self._prefix_digest: str | None = None

    def setup(self, args: Cosmos3PolicyArgs) -> None:  # type: ignore[override]
        """Build the transformer (+ optional VAE) and warm the policy scheduler."""
        with replica_agreement(
            get_engine_config().device.target, "policy startup"
        ) as metadata:
            version, use_karras = self._load_policy(args)
            assert self.transformer is not None and self.scheduler is not None
            metadata.update(
                transformer=asdict(self.transformer.config),
                dtype=str(self.scheduler.dtype),
                precompute_unipc=args.precompute_unipc,
                encode_first_frame_only=args.encode_first_frame_only,
                shards=None
                if args.restore_shards is None
                else [asdict(shard) for shard in args.restore_shards],
                paired=args.require_committed_pair,
                decode_video=args.decode_video,
                encode_video=args.encode_video,
                skip_unused_video=args.skip_unused_video,
                flow_shift=args.flow_shift,
                use_karras_sigmas=use_karras,
            )
        self.initial_weight_version = self.weight_version = version
        logger.info_rank0(
            "Cosmos3 policy plugin ready (decode_video=%s, flow_shift=%s, "
            "use_karras_sigmas=%s).",
            self.decode_video,
            args.flow_shift,
            use_karras,
        )

    def _load_policy(self, args: Cosmos3PolicyArgs) -> tuple[int, bool]:
        if args.checkpoint_dir is None:
            raise ValueError(
                "Cosmos3PolicyArgs.checkpoint_dir is required (no random-weight debug "
                "path for a diffusion checkpoint this size)."
            )
        ckpt = Path(args.checkpoint_dir)
        shard = (
            local_shard(args.restore_shards)
            if args.restore_shards is not None
            else None
        )
        eng = get_engine_config()
        device = eng.device.target
        dtype = eng.device.params_dtype
        self.decode_video = bool(args.decode_video)
        self.skip_unused_video = args.skip_unused_video
        self.pair_gate = PolicyPairGate() if args.require_committed_pair else None

        config = (
            args.config
            if args.config is not None
            else load_config(ckpt / "transformer", Cosmos3Config)
        )
        with use_quant_plan(resolve_quant_plan(ckpt / "transformer")):
            self.transformer = Cosmos3Transformer(
                config, params_dtype=dtype, device=device
            ).eval()
        report = load_pretrained(
            self.transformer,
            ckpt / "transformer",
            remap=cosmos3_weight_remap,
            strict=args.weight_strict or shard is not None,
        )
        if shard is not None:
            verify_loaded_shard(
                WeightLoadSession(self.transformer),
                report,
                shard.version,
                hash_content=True,
                expected_shard=shard,
            )

        if self.decode_video or args.encode_video:
            vae_config = load_config(ckpt / "vae", Cosmos3WanVAEConfig)
            self.vae = Cosmos3WanVAE(vae_config)
            load_pretrained(
                self.vae,
                ckpt / "vae",
                remap=cosmos3_vae_weight_remap,
                strict=args.weight_strict,
            )
            self.vae = self.vae.to(device=device, dtype=dtype).eval()

        use_karras = resolve_use_karras_sigmas(args.use_karras_sigmas, ckpt)
        self.scheduler = Cosmos3PolicyScheduler(
            self.transformer,
            vae=self.vae,
            device=device,
            flow_shift=args.flow_shift,
            use_karras_sigmas=use_karras,
            precompute_unipc=args.precompute_unipc,
            cache_conditions=args.cache_conditions,
            encode_first_frame_only=args.encode_first_frame_only,
            use_cuda_graph=eng.runtime.use_cuda_graph,
        )
        self.scheduler.setup()
        if args.enable_prefix_handoff:
            if (
                self.pair_gate is not None
                or self.scheduler.cfg_size != 1
                or self.transformer.tp_size != 1
                or self.transformer.cp_size != 1
            ):
                raise ValueError(
                    "Prefix handoff requires an unpaired single-rank policy"
                )
            self._prefix_digest = model_digest(self.transformer, self.vae)
        return (shard.version if shard is not None else 0), use_karras

    def _require_stable_weights(self) -> None:
        if self._weights_dirty:
            raise RuntimeError(
                "Rebuild the policy after a partially applied weight update"
            )
        if self.weight_update is not None:
            raise RuntimeError("A Cosmos3 weight update is already active")

    def accept_policy_pair(self, pair: PolicyPair) -> None:
        self._require_stable_weights()
        if self.pair_gate is None or self.scheduler is None:
            raise RuntimeError("Policy pair gate is not ready or enabled")
        self.pair_gate.accept(pair, self.weight_version)

    def _prefix_ready(self):
        self._require_stable_weights()
        if self.scheduler is None or self._prefix_digest is None:
            raise RuntimeError(
                "Prefix handoff is disabled or weights are being updated"
            )
        return self.scheduler, self.weight_version, self._prefix_digest

    def step(
        self, request: Cosmos3ActionRequest | Cosmos3PreparePrefix | Cosmos3UsePrefix
    ) -> torch.Tensor | dict[str, object] | Cosmos3Prefix:  # type: ignore[override]
        """Run one action request.

        Returns the action ``[1, chunk, raw_action_dim]`` by default, or the full
        ``{"action", "video", "pixels"}`` dict when the plugin was built with
        ``decode_video=True``. A noise plan adds a receipt unless recording is disabled.
        Flow SDE returns the action and joint NFT replay inputs.
        """
        if self.scheduler is None:
            raise RuntimeError(
                "Cosmos3PolicyEntry.step called before setup; the scheduler is None."
            )
        if isinstance(request, Cosmos3PreparePrefix) and self.pair_gate is None:
            scheduler, version, digest = self._prefix_ready()
            return prepare_prefix(scheduler, request, version, digest)
        out = self._sample(request, decode_video=self.decode_video)
        if self.decode_video or "forward_inputs" in out:
            return out
        if "receipt" in out:
            return {"action": out["action"], "receipt": out["receipt"]}
        return out["action"]

    def _validate_request(self, request: Cosmos3ActionRequest, rollout: bool) -> None:
        if self.pair_gate is not None and not isinstance(request, Cosmos3ActionRequest):
            raise TypeError("Expected a Cosmos3 action request")
        assert self.transformer is not None
        if rollout and request.flow_noise_level is None:
            raise ValueError("Cosmos3 NFT rollout requires flow_noise_level")
        expected = request.expected_weight_version
        if expected is not None and (type(expected) is not int or expected < 0):
            raise ValueError("Expected a nonnegative integer weight version")
        if expected is not None and expected != self.weight_version:
            raise RuntimeError(
                f"Requested Cosmos3 weight version {expected}, loaded {self.weight_version}"
            )
        config = self.transformer.config
        if not config.action_gen or request.action_dim != config.action_dim:
            raise ValueError(
                "Action width must match an action-enabled Cosmos3 checkpoint"
            )
        if not 0 <= request.domain_id < config.num_embodiment_domains:
            raise ValueError(f"Unknown Cosmos3 embodiment domain {request.domain_id}")
        if (
            not 0 < request.raw_action_dim <= request.action_dim
            or request.action_chunk < 1
        ):
            raise ValueError("Invalid Cosmos3 action dimensions")
        if (
            request.cond_video_pixels is not None
            and request.cond_video_latents is not None
        ):
            raise ValueError("Specify either pixel observations or encoded latents")
        if request.mode == "forward_dynamics" and request.cond_action is None:
            raise ValueError("Forward dynamics requires conditioning actions")
        command = request.command
        if self.pair_gate is not None:
            if (
                command is None
                or request.noise_plan is None
                or not request.record_receipt
                or request.mode != "policy"
            ):
                raise ValueError(
                    "Paired policy execution requires a command and noise plan"
                )
            if request.text_ids.shape[0] != 1 or request.candidate_count != 1:
                raise ValueError("A policy command must identify a single trajectory")
            if len(request.noise_plan.case_ids) != 1:
                raise ValueError("A policy command must identify one noise case")
            request.validate_initial_noise()
            self.pair_gate.validate(command, self.weight_version)
        elif command is not None:
            raise ValueError("Enable require_committed_pair before using commands")

    def _check_replica_command(
        self, request: Cosmos3ActionRequest, rollout: bool, decode_video: bool
    ) -> str:
        """Agree on the command before any rank consumes it or enters the model."""
        assert self.scheduler is not None
        with replica_agreement(self.scheduler.device, "policy command") as metadata:
            self._validate_request(request, rollout)
            # Equal mask shapes can still select different token counts across ranks.
            tensors = {}
            for field in fields(request):
                value = getattr(request, field.name)
                if isinstance(value, torch.Tensor):
                    tensors[field.name] = value
                    continue
                if field.name in ("command", "noise_plan"):
                    value = asdict(value)
                metadata[field.name] = value
            tensor_digest = content_sha256(tensors)
            metadata["input_tensors_sha256"] = tensor_digest
            metadata["execution"] = (
                rollout,
                decode_video,
                self.skip_unused_video,
                self.scheduler.encode_first_frame_only,
                self.scheduler.unipc_factory.precompute,
                str(self.scheduler.dtype),
            )
        return tensor_digest

    def _sample(
        self,
        request: Cosmos3ActionRequest | Cosmos3UsePrefix,
        *,
        decode_video: bool,
        rollout: bool = False,
    ) -> dict:
        self._require_stable_weights()
        if self.scheduler is None or self.transformer is None:
            raise RuntimeError("Cosmos3 policy is not ready for inference")
        job = request if isinstance(request, Cosmos3UsePrefix) else None
        prepared = None
        if job is not None and self.pair_gate is None:
            scheduler, version, digest = self._prefix_ready()
            request, prepared = restore_prefix(scheduler, job, version, digest)
        tensor_digest = None
        if self.pair_gate is not None and group_rank_size("world")[1] > 1:
            tensor_digest = self._check_replica_command(request, rollout, decode_video)
        else:
            self._validate_request(request, rollout)
        command = request.command
        if self.pair_gate is not None:
            assert command is not None
            self.pair_gate.claim(command, self.weight_version)
        result = self.scheduler.step(
            request,
            decode_video=decode_video,
            prepared=prepared,
            return_video=decode_video or not self.skip_unused_video,
        )
        if job is not None:
            result["receipt"]["prefix"] = {
                "observation_id": job.observation_id,
                "sha256": job.prefix.sha256,
                "bytes": job.prefix.nbytes,
                "model_sha256": self._prefix_digest,
            }
        if command is not None:
            result["receipt"]["command"] = asdict(command)
            if tensor_digest is not None:
                result["receipt"]["input_tensors_sha256"] = tensor_digest
        if "receipt" in result or request.flow_noise_level is not None:
            result.setdefault("receipt", {}).update(
                weight_version=self.weight_version,
                **self.scheduler.runner.execution_receipt(self.scheduler.cfg_size),
            )
        return result

    def rollout_step(
        self, request: Cosmos3ActionRequest | Cosmos3UsePrefix
    ) -> Cosmos3RolloutResult:
        result = self._sample(request, decode_video=False, rollout=True)
        return Cosmos3RolloutResult(
            actions=result["action"],
            forward_inputs=result["forward_inputs"],
            weight_version=self.weight_version,
            receipt=result["receipt"],
        )

    def begin_weight_update(self) -> None:
        if self.transformer is None or self.scheduler is None:
            raise RuntimeError("Cosmos3 weight update requires a loaded policy")
        self._require_stable_weights()
        self.weight_update = WeightLoadSession(
            self.transformer, remap=update_key, source_label="Cosmos3 hot update"
        )

    def update_weights(
        self, weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]]
    ) -> None:
        if self.weight_update is None:
            raise RuntimeError("begin_weight_update() must be called first")
        self._weights_dirty = True
        try:
            self.weight_update.load(weights)
        except BaseException:
            self.abort_weight_update()
            raise

    def finish_weight_update(self) -> Cosmos3WeightReceipt:
        return self.finish_versioned_weight_update(self.weight_version + 1)

    def finish_versioned_weight_update(
        self,
        version: int,
        **validation,
    ) -> Cosmos3WeightReceipt:
        with self.prepare_versioned_weight_update(version, **validation) as receipt:
            return receipt

    @contextmanager
    def prepare_versioned_weight_update(
        self,
        version: int,
        *,
        hash_content: bool = False,
        expected_shard: Cosmos3ShardManifest | None = None,
        expected_shards: tuple[Cosmos3ShardManifest, ...] | None = None,
        batch_finite_checks: bool = False,
        allow_missing: bool = False,
        **unknown,
    ) -> Iterator[Cosmos3WeightReceipt]:
        if self.weight_update is None or self.scheduler is None:
            raise RuntimeError("No Cosmos3 weight update is active")
        try:
            # Keep the existing rank-local protocol for independently driven workers.
            agreement = (
                replica_agreement(self.scheduler.device, "weight update")
                if expected_shards is not None
                else nullcontext({})
            )
            with agreement as metadata:
                if unknown:
                    raise TypeError(
                        f"Unknown weight validation options: {sorted(unknown)}"
                    )
                if type(version) is not int:
                    raise TypeError("Versioned updates require an integer version")
                if type(batch_finite_checks) is not bool:
                    raise TypeError("batch_finite_checks must be a bool")
                if type(allow_missing) is not bool:
                    raise TypeError("allow_missing must be a bool")
                metadata["batch_finite_checks"] = batch_finite_checks
                metadata["allow_missing"] = allow_missing
                if expected_shards is not None:
                    if expected_shard is not None:
                        raise ValueError(
                            "Pass either expected_shard or expected_shards"
                        )
                    expected_shard = local_shard(expected_shards)
                    metadata["shards"] = [asdict(shard) for shard in expected_shards]
                if version <= self.weight_version:
                    raise ValueError(
                        f"Cosmos3 version must advance beyond {self.weight_version}"
                    )
                receipt = validate_update(
                    self.weight_update,
                    version,
                    hash_content=hash_content,
                    expected_shard=expected_shard,
                    batch_finite_checks=batch_finite_checks,
                    allow_missing=allow_missing,
                )
                self.scheduler.runner.invalidate_cache()
                if self._prefix_digest is not None:
                    self._prefix_digest = model_digest(self.transformer, self.vae)
                yield receipt
            self.weight_version = version
            self._weights_dirty = False
        finally:
            self.weight_update = None

    def abort_weight_update(self) -> None:
        self.weight_update = None

    def close(self) -> None:
        self.abort_weight_update()
        self._prefix_digest = None
        if self.scheduler is not None:
            self.scheduler.close()
        self.scheduler = None
        self.transformer = None
        self.vae = None

    def dump_targets(self) -> dict[str, torch.nn.Module]:  # type: ignore[override]
        """Expose the denoiser for engine-driven tensor dumping (empty pre-setup)."""
        if self.transformer is None:
            return {}
        return {"transformer": self.transformer}


def restore_cosmos3_weights(
    engine: Engine | EngineCore,
    buckets: Iterable[Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]]],
    *,
    expected_shards: tuple[Cosmos3ShardManifest, ...] | None = None,
    version: int | None = None,
    batch_finite_checks: bool = False,
    allow_missing: bool = False,
    **unknown: object,
) -> Cosmos3WeightReceipt:
    """Restore local buckets with one replica vote covering loading and validation.

    Call concurrently on every healthy rank of an idle policy replica. Bucket
    iterators must be local and independent of other ranks' progress. Recover
    the replica on failure before publishing or serving another request.
    """
    entry = engine.entry
    if not isinstance(entry, Cosmos3PolicyEntry) or entry.scheduler is None:
        raise RuntimeError("Restore requires an active local Cosmos3 policy")
    device = entry.scheduler.device
    started = False
    try:
        # Reject mismatched options inside the collective error path.
        if unknown:
            raise TypeError(f"Unknown restore options: {sorted(unknown)}")
        if type(allow_missing) is not bool:
            raise TypeError("allow_missing must be a bool")
        if expected_shards is None:
            raise ValueError("Coordinated restore requires expected_shards")
        engine.begin_weight_update()
        started = True
        for bucket in buckets:
            engine.update_weights(bucket)
    except BaseException:
        try:
            # Peers vote inside finish_weight_update. A failed load has no
            # valid session to finish, so cast its rejection here.
            with replica_agreement(device, "weight update"):
                raise
        finally:
            if started:
                engine.abort_weight_update()
    return engine.finish_weight_update(
        version=version,
        expected_shards=expected_shards,
        batch_finite_checks=batch_finite_checks,
        allow_missing=allow_missing,
    )


__all__ = ["Cosmos3PolicyArgs", "Cosmos3PolicyEntry", "restore_cosmos3_weights"]
