"""Action request schema for the Cosmos3 policy plugin."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from phyai.runtime.noise import NoisePlan
from phyai.runtime.policy_pair import PolicyCommand


ACTION_MODES = ("policy", "forward_dynamics", "inverse_dynamics")


@dataclass
class Cosmos3ActionRequest:
    """One policy, forward-dynamics, or inverse-dynamics request."""

    text_ids: torch.Tensor
    text_mask: torch.Tensor
    neg_text_ids: torch.Tensor
    neg_text_mask: torch.Tensor
    video_shape: tuple[int, int, int]
    mode: str
    domain_id: int
    action_chunk: int
    raw_action_dim: int
    action_dim: int = 64
    cond_video_latents: torch.Tensor | None = None
    cond_video_pixels: torch.Tensor | None = None
    cond_action: torch.Tensor | None = None
    cond_frame_indexes: tuple[int, ...] | None = None
    fps: float = 24.0
    num_inference_steps: int = 30
    guidance_scale: float = 1.0
    seed: int = 42
    noise_plan: NoisePlan | None = None
    # A positive level selects stochastic NFT sampling instead of deployment UniPC.
    flow_noise_level: float | None = None
    num_train_timesteps: int = 1000
    expected_weight_version: int | None = None
    # One observation and prompt, one distinct noise-plan case per candidate.
    candidate_count: int = 1
    command: PolicyCommand | None = None
    # UniPC recording ablation only. Keep the same per-case random streams.
    record_receipt: bool = True
    # Reference UniPC inputs before applying clean frames or action padding.
    initial_video_noise: torch.Tensor | None = None
    initial_action_noise: torch.Tensor | None = None

    def validate_initial_noise(self) -> None:
        tensors = (self.initial_video_noise, self.initial_action_noise)
        if all(t is None for t in tensors):
            return
        if self.noise_plan is None or self.flow_noise_level is not None:
            raise ValueError("Injected noise requires a UniPC noise plan")
        if any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.dtype != torch.float32
            or t.layout != torch.strided
            for t in tensors
        ):
            raise ValueError(
                "Both video and action noise must be dense CPU FP32 tensors"
            )

    def __post_init__(self) -> None:
        self.validate_initial_noise()
        if type(self.record_receipt) is not bool:
            raise TypeError("record_receipt must be a boolean")
        if not self.record_receipt and (
            self.noise_plan is None
            or self.flow_noise_level is not None
            or self.command is not None
        ):
            raise ValueError("Disabling receipts requires an unpaired UniPC noise plan")
        if type(self.candidate_count) is not int or self.candidate_count < 1:
            raise ValueError("candidate_count must be a positive integer")
        if self.candidate_count == 1:
            return
        if self.mode != "policy" or self.cond_action is not None:
            raise ValueError("Shared candidates require an unconditioned action policy")
        if (
            self.noise_plan is None
            or len(self.noise_plan.case_ids) != self.candidate_count
            or len(set(self.noise_plan.case_ids)) != self.candidate_count
        ):
            raise ValueError("Each candidate requires a distinct noise-plan case ID")
        for value in (
            self.text_ids,
            self.text_mask,
            self.neg_text_ids,
            self.neg_text_mask,
            self.cond_video_pixels,
            self.cond_video_latents,
        ):
            if value is not None and (value.ndim == 0 or value.shape[0] != 1):
                raise ValueError("Shared candidates require one observation and prompt")


@dataclass(frozen=True)
class Cosmos3RolloutResult:
    """Model-space actions and the joint state needed for NFT replay."""

    actions: torch.Tensor
    forward_inputs: dict[str, torch.Tensor]
    weight_version: int
    receipt: dict[str, object]


__all__ = ["ACTION_MODES", "Cosmos3ActionRequest", "Cosmos3RolloutResult"]
