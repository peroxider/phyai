"""Cosmos3 policy scheduler for single-rank and model-parallel replicas."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from phyai.runtime.noise import NoiseBatch
import phyai.parallel as P
from phyai.utils import get_logger
from phyai.utils.profile import event_scope
from phyai.runtime.schedule import Scheduler
from phyai.models.cosmos3.vae_wan import Cosmos3WanVAE
from phyai.models.cosmos3.guidance import combine_cfg
from phyai.models.cosmos3.model_runner_rollout_cosmos3 import UniPCFactory
from phyai.models.cosmos3.sampler_flow_cosmos3 import flow_schedule, sample_flow_sde
from phyai.models.cosmos3.modeling_cosmos3 import Cosmos3Condition, Cosmos3Transformer
from phyai.models.cosmos3.parallel_cosmos3 import group_rank_size
from phyai.models.cosmos3.requests_cosmos3 import clean_frame_index
from phyai.models.cosmos3.requests_cosmos3_policy import (
    ACTION_MODES,
    Cosmos3ActionRequest,
)
from phyai.models.cosmos3.model_runner_vae_cosmos3 import Cosmos3VAERunner
from phyai.models.cosmos3.model_runner_policy_cosmos3 import Cosmos3ActionRunner

logger = get_logger(__name__)


class Cosmos3PolicyScheduler(Scheduler):
    """Action and video denoising over the replica's declared rank groups."""

    def __init__(
        self,
        transformer: Cosmos3Transformer,
        *,
        vae: Cosmos3WanVAE | None = None,
        device: torch.device | str | None = None,
        flow_shift: float = 10.0,
        use_karras_sigmas: bool = True,
        use_cuda_graph: bool = False,
        precompute_unipc: bool = False,
        cache_conditions: bool = True,
        encode_first_frame_only: bool = False,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.encode_first_frame_only = encode_first_frame_only
        if device is None:
            device = next(transformer.parameters()).device
        self.device = torch.device(device)
        self.dtype = next(transformer.parameters()).dtype
        self.latent_channel = transformer.latent_channel_size
        self.unipc_factory = UniPCFactory(
            flow_shift=flow_shift,
            use_karras_sigmas=use_karras_sigmas,
            precompute=precompute_unipc,
        )
        self._flow_shift = flow_shift
        self._use_karras_sigmas = bool(use_karras_sigmas)
        self.tp_rank, self.tp_size = group_rank_size("dense_tp")
        self.cfg_rank, self.cfg_size = group_rank_size("cfg")
        if self.cfg_size not in (1, 2):
            raise ValueError(
                "Cosmos3 CFG parallelism supports cfg_size=1 or 2, got "
                f"{self.cfg_size}."
            )
        self.runner = Cosmos3ActionRunner(
            transformer,
            device=self.device,
            use_cuda_graph=use_cuda_graph,
            cache_conditions=cache_conditions,
        )
        self.vae_runner = (
            Cosmos3VAERunner(vae, device=self.device, dtype=self.dtype)
            if vae is not None
            else None
        )
        self._ready = False

    def setup(self) -> None:
        """Warm the runner."""
        self.runner.setup()
        if self.vae_runner is not None:
            self.vae_runner.setup()
        self._ready = True
        logger.info_rank0(
            "Cosmos3 policy scheduler ready (UniPC, tp=%d, cfg=%d).",
            self.tp_size,
            self.cfg_size,
        )

    def close(self) -> None:
        self.unipc_factory.schedules.clear()
        self.runner.close()
        if self.vae_runner is not None:
            self.vae_runner.close()
        self._ready = False

    def can_encode_first_frame(self, request: Cosmos3ActionRequest) -> bool:
        """Only the first causal chunk contributes to these policy requests."""
        pixels = request.cond_video_pixels
        frames = request.video_shape[0]
        return (
            self.vae is not None
            and request.cond_video_latents is None
            and request.mode == "policy"
            and request.cond_frame_indexes in (None, (0,))
            and frames > 1
            and pixels is not None
            and pixels.ndim == 5
            and pixels.shape[2] == 1 + (frames - 1) * self.vae.scale_factor_temporal
        )

    @torch.no_grad()
    def encode_observation(
        self, request: Cosmos3ActionRequest
    ) -> tuple[torch.Tensor, int]:
        """Encode policy pixels and return the number of frames sent to the VAE."""
        if request.cond_video_pixels is None:
            raise ValueError("Expected policy observation pixels")
        if self.vae_runner is None:
            raise RuntimeError(
                "Cosmos3PolicyScheduler requires a VAE to encode "
                "cond_video_pixels, but no VAE was provided at construction."
            )
        with event_scope("cosmos3.policy_observation_encode"):
            pixels = request.cond_video_pixels
            first_only = self.encode_first_frame_only and self.can_encode_first_frame(
                request
            )
            if first_only:
                pixels = pixels[:, :, :1]
            encoded_frames = pixels.shape[2]
            encoded = self.vae_runner.encode(pixels)
            if first_only:
                # Wan encodes the first frame independently. Both solvers
                # read only the clean positions from this conditioning view.
                encoded = encoded.expand(-1, -1, request.video_shape[0], -1, -1)
        return encoded, encoded_frames

    @torch.no_grad()
    def step(
        self,
        request: Cosmos3ActionRequest,
        *,
        decode_video: bool = False,
        prepared: Cosmos3Condition | None = None,
        return_video: bool = True,
    ) -> dict[str, object]:
        """Joint video+action denoising for the three action modes.

        By default each rank uses the reference NumPy RandomState sequence.
        A noise plan selects independent per-case streams. Recording is on
        by default and mandatory for Flow SDE and paired policy commands.
        Set return_video=False for action-only UniPC consumption. Decoding
        and forward dynamics always retain the complete video.
        """
        if not self._ready:
            raise RuntimeError("call setup() before step().")
        request.validate_initial_noise()
        if not request.record_receipt and (
            request.flow_noise_level is not None or request.command is not None
        ):
            raise ValueError("Flow SDE and paired commands require receipts")
        if request.mode not in ACTION_MODES:
            raise ValueError(
                f"mode must be one of {ACTION_MODES}, got {request.mode!r}."
            )

        encoded_frames = 0
        if request.cond_video_latents is None and request.cond_video_pixels is not None:
            encoded, encoded_frames = self.encode_observation(request)
            request = replace(request, cond_video_latents=encoded)

        dev, dt = self.device, self.dtype
        t_lat, h_lat, w_lat = request.video_shape
        chunk, ad, raw = (
            request.action_chunk,
            request.action_dim,
            request.raw_action_dim,
        )
        batch = request.text_ids.shape[0] * request.candidate_count
        domain = int(request.domain_id)
        # Keep the domain dynamic across graph replays, with one upload per request.
        if (
            batch == 1
            and torch.device(dev).type != "cpu"
            and self.runner.use_cuda_graph
        ):
            domain = torch.full((batch,), domain, device=dev, dtype=torch.long)

        if request.cond_frame_indexes is not None:
            video_clean = list(request.cond_frame_indexes)
        elif request.mode == "inverse_dynamics":
            video_clean = list(range(t_lat))
        else:
            video_clean = [0]
        action_clean = request.mode == "forward_dynamics"

        seed = int(request.seed)
        noise = None
        if request.noise_plan is not None:
            noise = NoiseBatch(
                request.noise_plan, seed, batch, record=request.record_receipt
            )
        self.runner.reset()
        if prepared is not None:
            self.runner.condition(
                "cond",
                request.text_ids,
                request.text_mask,
                request.video_shape,
                request.fps,
                action_len=chunk,
                batch_size=batch,
                prepared=prepared,
            )
        if request.flow_noise_level is not None:
            result = self.sample_flow(request, domain, video_clean, noise, decode_video)
            settings = result.setdefault("receipt", {}).setdefault("settings", {})
            settings["vae_encoded_frames"] = encoded_frames
            return result
        if noise is not None:
            video_samples = request.initial_video_noise
            action_samples = request.initial_action_noise
            video = torch.from_numpy(
                noise.normal(
                    "video:0",
                    (self.latent_channel, t_lat, h_lat, w_lat),
                    samples=None
                    if video_samples is None
                    else video_samples.detach().numpy(),
                )
            ).to(dev, dt)
            action = torch.from_numpy(
                noise.normal(
                    "action",
                    (chunk, ad),
                    samples=None
                    if action_samples is None
                    else action_samples.detach().numpy(),
                )
            ).to(dev, dt)
        else:
            video = torch.from_numpy(
                np.random.RandomState(seed)
                .standard_normal((batch, self.latent_channel, t_lat, h_lat, w_lat))
                .astype("float32")
            ).to(dev, dt)
            action = torch.from_numpy(
                np.random.RandomState(seed)
                .standard_normal((batch, chunk, ad))
                .astype("float32")
            ).to(dev, dt)
        action[:, :, raw:] = 0.0

        cond_video = (
            request.cond_video_latents.to(dev, dt)
            if request.cond_video_latents is not None
            else None
        )
        clean_index = clean_frame_index(video_clean, video, cond_video)
        fixed_video = (
            cond_video is not None
            and isinstance(clean_index, slice)
            and clean_index == slice(0, t_lat)
        )
        clean_values = None
        if cond_video is not None and video_clean:
            clean_values = cond_video[:, :, clean_index]
            video[:, :, clean_index] = clean_values
        cond_action = (
            request.cond_action.to(dev, dt) if request.cond_action is not None else None
        )
        if action_clean and cond_action is not None:
            action = cond_action.clone()
            action[:, :, raw:] = 0.0

        video_mask = torch.ones(batch, t_lat, dtype=torch.bool, device=dev)
        video_mask[:, clean_index] = False
        action_mask = (
            torch.zeros(batch, chunk, dtype=torch.bool, device=dev)
            if action_clean
            else None
        )

        text_ids, text_mask = request.text_ids, request.text_mask
        neg_ids, neg_mask = request.neg_text_ids, request.neg_text_mask
        do_cfg = request.guidance_scale > 1.0

        uni_v = self.unipc_factory.create(request.num_inference_steps, dev, dt)
        uni_a = (
            None
            if action_clean and cond_action is not None
            else self.unipc_factory.create(request.num_inference_steps, dev, dt)
        )

        time_embeddings = (
            self.runner.prepare_times(uni_v.timesteps, batch, dt)
            if self.unipc_factory.precompute
            else None
        )
        time_values = uni_v.timesteps.to(device=dev, dtype=dt)

        if self.cfg_size > 1 and not do_cfg:
            logger.warning_rank0(
                "cfg_size=%d but guidance_scale=%.3f<=1 (CFG off): the uncond "
                "branch is redundant — run with cfg_size=1 to save the GPUs.",
                self.cfg_size,
                request.guidance_scale,
            )

        keep_video = return_video or decode_video or action_clean
        last_step = len(uni_v.timesteps) - 1

        def predict(branch, ids, mask, tval, embedding):
            velocity = self.runner.forward(
                branch,
                video,
                tval,
                time_embedding=embedding,
                text_ids=ids,
                text_mask=mask,
                video_shape=request.video_shape,
                fps=request.fps,
                noisy_frame_mask=video_mask,
                action_latents=action,
                action_domain_id=domain,
                action_noisy_mask=action_mask,
                action_only=action_only,
            )
            return (None, velocity) if action_only else velocity

        def gather_velocity(local):
            pair = P.all_gather(local.unsqueeze(0), group="cfg", dim=0)
            return combine_cfg(pair[0], pair[1], request.guidance_scale)

        with event_scope("cosmos3.policy_denoise_loop"):
            for step_index, timestep in enumerate(uni_v.timesteps):
                # Both streams participate in attention. Only the next step
                # or an explicit video consumer needs the updated video.
                action_only = not keep_video and (
                    fixed_video or step_index == last_step
                )
                update_video = not fixed_video and not action_only
                tval = time_values[step_index].expand(batch)
                embedding = (
                    None if time_embeddings is None else time_embeddings[step_index]
                )
                if self.cfg_size > 1 and self.cfg_rank == 1:
                    v_vel, a_vel = predict("uncond", neg_ids, neg_mask, tval, embedding)
                else:
                    v_vel, a_vel = predict("cond", text_ids, text_mask, tval, embedding)

                # Fixed streams still condition the model but need no exchange or solver history.
                if self.cfg_size > 1:
                    if update_video:
                        v_vel = gather_velocity(v_vel)
                    if uni_a is not None:
                        a_vel = gather_velocity(a_vel)
                elif do_cfg:
                    vu, au = predict("uncond", neg_ids, neg_mask, tval, embedding)
                    if update_video:
                        v_vel = combine_cfg(v_vel, vu, request.guidance_scale)
                    if uni_a is not None:
                        a_vel = combine_cfg(a_vel, au, request.guidance_scale)

                if update_video:
                    video = uni_v.step(v_vel, timestep, video)
                    if clean_values is not None:
                        video[:, :, clean_index] = clean_values
                if uni_a is not None:
                    a_vel[:, :, raw:] = 0.0
                    action = uni_a.step(a_vel, timestep, action)

        out: dict[str, object] = {"action": action[:, :, :raw]}
        if keep_video:
            out["video"] = video
        if decode_video:
            if self.vae_runner is None:
                raise RuntimeError(
                    "decode_video=True but the scheduler was built without a VAE."
                )
            pixels = self.vae_runner.decode(video)
            out["pixels"] = ((pixels.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        if noise is not None and request.record_receipt:
            out["receipt"] = noise.receipt(
                solver={
                    "name": "UniPC",
                    "precomputed": self.unipc_factory.precompute,
                    "steps": request.num_inference_steps,
                    "flow_shift": self._flow_shift,
                    "use_karras_sigmas": self._use_karras_sigmas,
                },
                dtype=str(dt),
                guidance_scale=request.guidance_scale,
                device=str(dev),
                mode=request.mode,
                domain_id=request.domain_id,
                raw_action_dim=raw,
                clean_frames=video_clean,
                candidate_count=request.candidate_count,
                vae_encoded_frames=encoded_frames,
            )
            if not keep_video:
                out["receipt"]["settings"]["action_only_steps"] = (
                    len(uni_v.timesteps) if fixed_video else 1
                )
        return out

    def sample_flow(
        self,
        request: Cosmos3ActionRequest,
        domain: torch.Tensor | int,
        video_clean: list[int],
        noise: NoiseBatch | None,
        decode_video: bool,
    ) -> dict[str, object]:
        if request.mode != "policy" or request.guidance_scale != 1:
            raise ValueError("NFT Flow SDE requires policy mode without guidance")
        if video_clean and request.cond_video_latents is None:
            raise ValueError("Flow SDE clean frames require observation latents")
        if request.cond_action is not None:
            raise ValueError("Flow SDE samples actions and cannot condition on them")
        level = request.flow_noise_level
        assert level is not None
        batch = request.text_ids.shape[0] * request.candidate_count
        dev, dt = self.device, self.dtype
        shape = (batch, self.latent_channel, *request.video_shape)
        condition_shape = (request.text_ids.shape[0], *shape[1:])
        if (
            request.cond_video_latents is not None
            and request.cond_video_latents.shape != condition_shape
        ):
            raise ValueError(
                f"Expected full conditioning latent shape {condition_shape}"
            )
        video_mask = torch.ones(batch, shape[2], dtype=torch.bool, device=dev)
        video_mask[:, video_clean] = False
        text_ids, text_mask = request.text_ids, request.text_mask
        times = flow_schedule(request.num_inference_steps, self._flow_shift, dev)

        def velocity(video, action, timestep):
            return self.runner.forward(
                "cond",
                video.to(dt),
                timestep,
                text_ids=text_ids,
                text_mask=text_mask,
                video_shape=request.video_shape,
                fps=request.fps,
                noisy_frame_mask=video_mask,
                action_latents=action.to(dt),
                action_domain_id=domain,
            )

        with event_scope("cosmos3.policy_flow_sde"):
            replay = sample_flow_sde(
                velocity,
                video_shape=shape,
                action_shape=(batch, request.action_chunk, request.action_dim),
                raw_dim=request.raw_action_dim,
                condition=request.cond_video_latents,
                noisy_frames=video_mask,
                times=times,
                train_timesteps=request.num_train_timesteps,
                noise_level=level,
                seed=int(request.seed),
                plan=noise,
            )
        out: dict[str, object] = {"action": replay["nft_x0"], "forward_inputs": replay}
        if decode_video:
            if self.vae_runner is None:
                raise RuntimeError("Flow SDE video decoding requires a VAE")
            video = replay["nft_joint_x0"][:, : math.prod(shape[1:])].reshape(shape)
            out["video"] = video
            pixels = self.vae_runner.decode(video.to(dt))
            out["pixels"] = ((pixels.float() + 1) / 2).clamp(0, 1)
        if noise is not None:
            out["receipt"] = noise.receipt(
                solver={
                    "name": "flow_sde",
                    "steps": request.num_inference_steps,
                    "flow_shift": self._flow_shift,
                    "noise_level": level,
                    "num_train_timesteps": request.num_train_timesteps,
                    "sigmas": times.tolist(),
                },
                dtype=str(dt),
                device=str(dev),
                mode=request.mode,
                domain_id=request.domain_id,
                raw_action_dim=request.raw_action_dim,
                clean_frames=video_clean,
                candidate_count=request.candidate_count,
            )
        return out


__all__ = ["Cosmos3PolicyScheduler"]
