"""Cosmos3 video scheduler for single-rank and model-parallel replicas."""

from __future__ import annotations

import numpy as np
import torch

from phyai.runtime.noise import NoiseBatch
import phyai.parallel as P
from phyai.utils import get_logger
from phyai.utils.profile import event_scope
from phyai.runtime.schedule import Scheduler
from phyai.models.cosmos3.vae_wan import Cosmos3WanVAE
from phyai.models.cosmos3.guidance import combine_cfg
from phyai.models.cosmos3.avae_sound import Cosmos3AVAESoundDecoder
from phyai.models.cosmos3.model_runner_rollout_cosmos3 import UniPCFactory
from phyai.models.cosmos3.modeling_cosmos3 import Cosmos3Transformer
from phyai.models.cosmos3.parallel_cosmos3 import group_rank_size
from phyai.models.cosmos3.requests_cosmos3 import Cosmos3T2VRequest, clean_frame_index
from phyai.models.cosmos3.model_runner_cosmos3 import Cosmos3T2VRunner
from phyai.models.cosmos3.model_runner_vae_cosmos3 import (
    Cosmos3VAERunner,
    Cosmos3SoundVAERunner,
)

logger = get_logger(__name__)


class Cosmos3T2VScheduler(Scheduler):
    """Video and sound denoising over the replica's declared rank groups."""

    def __init__(
        self,
        transformer: Cosmos3Transformer,
        *,
        vae: Cosmos3WanVAE | None = None,
        avae: Cosmos3AVAESoundDecoder | None = None,
        device: torch.device | str | None = None,
        flow_shift: float = 10.0,
        use_karras_sigmas: bool = False,
        use_cuda_graph: bool = False,
        precompute_unipc: bool = False,
        stream_vae_decode: bool = False,
        batch_vae_decode: bool = False,
        torch_compile: bool = False,
        compile_kwargs: dict | None = None,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.avae = avae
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
        self.runner = Cosmos3T2VRunner(
            transformer,
            device=self.device,
            use_cuda_graph=use_cuda_graph,
            torch_compile=torch_compile,
            compile_kwargs=compile_kwargs,
        )
        # The VAE runners auto-route to the TP spatial-tile decode when tp_size > 1.
        self.vae_runner = (
            Cosmos3VAERunner(
                vae,
                device=self.device,
                dtype=self.dtype,
                stream_decode=stream_vae_decode,
                batch_decode=batch_vae_decode,
            )
            if vae is not None
            else None
        )
        self.sound_runner = (
            Cosmos3SoundVAERunner(avae, device=self.device, dtype=self.dtype)
            if avae is not None
            else None
        )
        self._ready = False

    def setup(self) -> None:
        """Prepare the model runners and UniPC sampler."""
        self.runner.setup()
        if self.vae_runner is not None:
            self.vae_runner.setup()
        if self.sound_runner is not None:
            self.sound_runner.setup()
        self._ready = True
        logger.info_rank0(
            "Cosmos3 video scheduler ready (UniPC, tp=%d, cfg=%d).",
            self.tp_size,
            self.cfg_size,
        )

    def close(self) -> None:
        self.unipc_factory.schedules.clear()
        self.runner.close()
        if self.vae_runner is not None:
            self.vae_runner.close()
        if self.sound_runner is not None:
            self.sound_runner.close()
        self._ready = False

    @torch.no_grad()
    def step(self, request: Cosmos3T2VRequest) -> torch.Tensor | dict[str, object]:
        """Run the full denoise loop (T2V/I2V, or T2AV/I2AV when audio is requested).

        By default each rank uses the reference NumPy RandomState sequence.
        A noise plan selects independent per-case streams and adds a receipt
        to the output dictionary.
        """
        if not self._ready:
            raise RuntimeError("call setup() before step().")
        dev, dt = self.device, self.dtype
        t_lat, h_lat, w_lat = request.video_shape
        with_sound = request.sound_frames is not None
        batch = request.text_ids.shape[0]

        request.validate_initial_noise()
        seed = int(request.seed)
        noise = None
        if request.noise_plan is not None:
            if request.noise is not None:
                raise ValueError("noise and noise_plan are mutually exclusive")
            noise = NoiseBatch(request.noise_plan, seed, batch)
            samples = request.initial_video_noise
            video = torch.from_numpy(
                noise.normal(
                    "video:0",
                    (self.latent_channel, t_lat, h_lat, w_lat),
                    samples=None if samples is None else samples.detach().numpy(),
                )
            ).to(dev, dt)
        elif request.noise is not None:
            video = request.noise.to(dev, dt, copy=True)
        else:
            video = torch.from_numpy(
                np.random.RandomState(seed)
                .standard_normal((batch, self.latent_channel, t_lat, h_lat, w_lat))
                .astype("float32")
            ).to(dev, dt)
        sound = None
        if noise is not None and with_sound:
            samples = request.initial_sound_noise
            sound = (
                torch.from_numpy(
                    noise.normal(
                        "sound",
                        (request.sound_dim, request.sound_frames),
                        samples=None if samples is None else samples.detach().numpy(),
                    )
                )
                .to(dev, dt)
                .transpose(1, 2)
                .contiguous()
            )
        elif with_sound:
            sound = (
                torch.from_numpy(
                    np.random.RandomState(seed)
                    .standard_normal((batch, request.sound_dim, request.sound_frames))
                    .astype("float32")
                )
                .to(dev, dt)
                .transpose(1, 2)
                .contiguous()
            )

        def finish(
            video: torch.Tensor, sound: torch.Tensor | None
        ) -> torch.Tensor | dict[str, object]:
            if noise is None and sound is None:
                return video
            result: dict[str, object] = {"video": video}
            if sound is not None:
                result["sound"] = sound.transpose(1, 2).contiguous()
            if noise is not None:
                result["receipt"] = noise.receipt(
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
                    mode="generation",
                    fps=request.fps,
                )
            return result

        clean_values = None
        noisy_frame_mask = None
        if request.cond_latents is not None and request.cond_frame_indexes:
            cond_latents = request.cond_latents.to(dev, dt)
            cond_idx = clean_frame_index(
                list(request.cond_frame_indexes), video, cond_latents
            )
            clean_values = cond_latents[:, :, cond_idx]
            video[:, :, cond_idx] = clean_values
            noisy_frame_mask = torch.ones(batch, t_lat, dtype=torch.bool, device=dev)
            noisy_frame_mask[:, cond_idx] = False

        text_ids = request.text_ids
        text_mask = request.text_mask
        neg_ids = request.neg_text_ids
        neg_mask = request.neg_text_mask
        do_cfg = request.guidance_scale > 1.0
        sound_fps = request.sound_latent_fps if with_sound else None

        uni_v = self.unipc_factory.create(request.num_inference_steps, dev, dt)
        uni_s = (
            self.unipc_factory.create(request.num_inference_steps, dev, dt)
            if with_sound
            else None
        )

        self.runner.reset()
        time_embeddings = (
            self.runner.prepare_times(uni_v.timesteps, batch, dt)
            if self.unipc_factory.precompute
            else None
        )
        time_values = uni_v.timesteps.to(device=dev, dtype=dt)
        scope = "cosmos3.t2av_denoise_loop" if with_sound else "cosmos3.denoise_loop"

        # CFG-parallel: the cond / uncond branches run concurrently on the two
        # halves of the ``cfg`` group (each a full ``tp`` group). This rank computes
        # only its branch, then a single all-gather over ``cfg`` brings both
        # velocities to every rank, which all compute the identical combine + step.
        if self.cfg_size > 1:
            if not do_cfg:
                logger.warning_rank0(
                    "cfg_size=%d but guidance_scale=%.3f<=1 (CFG off): the uncond "
                    "branch is redundant — run with cfg_size=1 to save the GPUs.",
                    self.cfg_size,
                    request.guidance_scale,
                )
            # This rank's branch: cfg_rank 0 -> cond (real text), 1 -> uncond (neg).
            if self.cfg_rank == 0:
                br_ids, br_mask, branch = text_ids, text_mask, "cond"
            else:
                br_ids, br_mask, branch = neg_ids, neg_mask, "uncond"
            with event_scope(scope):
                for step_index, timestep in enumerate(uni_v.timesteps):
                    tval = time_values[step_index].expand(batch)
                    out = self.runner.forward(
                        branch,
                        video,
                        tval,
                        time_embedding=None
                        if time_embeddings is None
                        else time_embeddings[step_index],
                        text_ids=br_ids,
                        text_mask=br_mask,
                        video_shape=request.video_shape,
                        fps=request.fps,
                        noisy_frame_mask=noisy_frame_mask,
                        sound_latents=sound,
                        sound_fps=sound_fps,
                    )
                    v_local, s_local = out if with_sound else (out, None)
                    # all_gather over cfg is rank-ordered -> [cond, uncond] at dim 0.
                    v_pair = P.all_gather(v_local.unsqueeze(0), group="cfg", dim=0)
                    v_vel = combine_cfg(v_pair[0], v_pair[1], request.guidance_scale)
                    if with_sound:
                        s_pair = P.all_gather(s_local.unsqueeze(0), group="cfg", dim=0)
                        s_vel = combine_cfg(
                            s_pair[0], s_pair[1], request.guidance_scale
                        )
                    video = uni_v.step(v_vel, timestep, video)
                    if with_sound:
                        sound = uni_s.step(s_vel, timestep, sound)
                    if clean_values is not None:
                        video[:, :, cond_idx] = clean_values
            return finish(video, sound)

        # No cfg parallel below:
        with event_scope(scope):
            for step_index, timestep in enumerate(uni_v.timesteps):
                tval = time_values[step_index].expand(batch)
                out_c = self.runner.forward(
                    "cond",
                    video,
                    tval,
                    time_embedding=None
                    if time_embeddings is None
                    else time_embeddings[step_index],
                    text_ids=text_ids,
                    text_mask=text_mask,
                    video_shape=request.video_shape,
                    fps=request.fps,
                    noisy_frame_mask=noisy_frame_mask,
                    sound_latents=sound,
                    sound_fps=sound_fps,
                )
                v_cond, s_cond = out_c if with_sound else (out_c, None)
                if do_cfg:
                    out_u = self.runner.forward(
                        "uncond",
                        video,
                        tval,
                        time_embedding=None
                        if time_embeddings is None
                        else time_embeddings[step_index],
                        text_ids=neg_ids,
                        text_mask=neg_mask,
                        video_shape=request.video_shape,
                        fps=request.fps,
                        noisy_frame_mask=noisy_frame_mask,
                        sound_latents=sound,
                        sound_fps=sound_fps,
                    )
                    v_unc, s_unc = out_u if with_sound else (out_u, None)
                    v_vel = v_unc + request.guidance_scale * (v_cond - v_unc)
                    if with_sound:
                        s_vel = s_unc + request.guidance_scale * (s_cond - s_unc)
                else:
                    v_vel = v_cond
                    s_vel = s_cond
                video = uni_v.step(v_vel, timestep, video)
                if with_sound:
                    sound = uni_s.step(s_vel, timestep, sound)
                if clean_values is not None:
                    video[:, :, cond_idx] = clean_values

        return finish(video, sound)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents -> pixels ``[B, 3, T, H, W]`` in ``[0, 1]`` (TP-split decode)."""
        if self.vae_runner is None:
            raise RuntimeError("Cosmos3T2VScheduler was constructed without a VAE.")
        pixels = self.vae_runner.decode(latents)
        return ((pixels.float() + 1.0) / 2.0).clamp(0.0, 1.0)

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pixels ``[B, 3, T, H, W]`` in ``[-1, 1]`` -> normalized latent (needs a VAE)."""
        if self.vae_runner is None:
            raise RuntimeError("Cosmos3T2VScheduler was constructed without a VAE.")
        return self.vae_runner.encode(pixels)

    @torch.no_grad()
    def decode_sound(self, sound_latent: torch.Tensor) -> torch.Tensor:
        """Sound latent ``[B, latent_ch, T]`` -> waveform in ``[-1, 1]`` (needs an AVAE)."""
        if self.sound_runner is None:
            raise RuntimeError("Cosmos3T2VScheduler was constructed without an AVAE.")
        return self.sound_runner.decode(sound_latent)

    @property
    def sound_sample_rate(self) -> int:
        """Output waveform sample rate (Hz) of the wrapped AVAE (needs an AVAE)."""
        if self.sound_runner is None:
            raise RuntimeError("Cosmos3T2VScheduler was constructed without an AVAE.")
        return self.sound_runner.sample_rate


__all__ = ["Cosmos3T2VScheduler"]
