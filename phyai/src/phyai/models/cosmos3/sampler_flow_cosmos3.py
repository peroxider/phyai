"""Joint video/action Flow SDE sampling for Cosmos3 NFT rollouts."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from phyai.runtime.noise import NoiseBatch


def flow_schedule(steps: int, shift: float, device: torch.device) -> torch.Tensor:
    if steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Flow SDE requires positive steps and finite positive shift")
    base = torch.linspace(1, 0, steps + 1, device=device, dtype=torch.float32)
    times = shift * base / (1 + (shift - 1) * base)
    if not bool((times[:-1] > times[1:]).all()):
        raise ValueError("Flow SDE timesteps must strictly decrease")
    return times


def sample_flow_sde(
    velocity: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ],
    *,
    video_shape: tuple[int, ...],
    action_shape: tuple[int, int, int],
    raw_dim: int,
    condition: torch.Tensor | None,
    noisy_frames: torch.Tensor,
    times: torch.Tensor,
    train_timesteps: int,
    noise_level: float,
    seed: int,
    plan: NoiseBatch | None,
) -> dict[str, torch.Tensor]:
    """Keep the joint state in FP32. Only the model callback casts activations."""
    if not math.isfinite(noise_level) or noise_level <= 0 or train_timesteps < 1:
        raise ValueError("Flow SDE requires positive finite noise and training steps")
    batch, horizon, width = action_shape
    if not 0 < raw_dim <= width or horizon <= 0:
        raise ValueError("Invalid action horizon or raw dimension")
    generator = None
    if plan is None:
        generator = torch.Generator(device=times.device).manual_seed(seed)

    def draw(stream: str, shape: tuple[int, ...]) -> torch.Tensor:
        if plan is not None:
            return torch.from_numpy(plan.normal(stream, shape[1:])).to(times.device)
        return torch.randn(
            shape, generator=generator, device=times.device, dtype=torch.float32
        )

    video = draw("video:0", video_shape)
    action = draw("action", action_shape)
    clean = (
        torch.zeros_like(video)
        if condition is None
        else condition.to(times.device, torch.float32)
    )
    mask = noisy_frames[:, None, :, None, None]
    video = torch.where(mask, video, clean)
    action[..., raw_dim:] = 0
    action_size = horizon * width
    state = torch.cat((video.flatten(1), action.flatten(1)), dim=1)
    delta = times[:-1] - times[1:]
    # At the first transition use the next time in the denominator to keep variance finite.
    safe = torch.where(times[:-1] >= 1, times[1:], times[:-1]).clamp(max=1 - 1e-4)
    sigma = noise_level * torch.sqrt(times[:-1] / (1 - safe))
    std = delta.sqrt() * sigma
    x1_weights = times[1:] - sigma.square() * delta / (2 * times[:-1])
    model_times = times[:-1] * train_timesteps
    complements = 1 - times
    for i in range(len(delta)):
        t = times[i]
        v, a = velocity(video, action, model_times[i].expand(batch))
        if v.shape != video.shape or a.shape != action.shape:
            raise ValueError("Joint velocity must match video and action shapes")
        direction = torch.cat((v.flatten(1), a.flatten(1)), dim=1).float()
        x0 = state - t * direction
        x1 = state + complements[i] * direction
        mean = complements[i + 1] * x0 + x1_weights[i] * x1
        state = mean + std[i] * draw(f"transition:{i}", tuple(state.shape))
        video = state[:, :-action_size].view(video_shape)
        video.copy_(torch.where(mask, video, clean))
        action = state[:, -action_size:].view(action_shape)
        action[..., raw_dim:] = 0
    if not bool(torch.isfinite(state).all()):
        raise ValueError("Nonfinite Flow SDE endpoint")
    return {
        "nft_x0": action[..., :raw_dim].contiguous(),
        "nft_joint_x0": state,
        "nft_joint_noise": draw("replay", tuple(state.shape)),
        "nft_noise_level": state.new_zeros(batch),
    }
