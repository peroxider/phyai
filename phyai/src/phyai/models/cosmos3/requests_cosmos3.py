"""Request schemas shared by all Cosmos3 replica executors."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from phyai.runtime.noise import NoisePlan


@dataclass
class Cosmos3T2VRequest:
    """One tokenized Cosmos3 video or video-with-sound request."""

    text_ids: torch.Tensor
    text_mask: torch.Tensor
    neg_text_ids: torch.Tensor
    neg_text_mask: torch.Tensor
    video_shape: tuple[int, int, int]
    fps: float = 24.0
    num_inference_steps: int = 35
    guidance_scale: float = 6.0
    noise: torch.Tensor | None = None
    seed: int = 42
    cond_latents: torch.Tensor | None = None
    cond_frame_indexes: tuple[int, ...] = ()
    sound_frames: int | None = None
    sound_dim: int = 64
    sound_latent_fps: float = 25.0
    noise_plan: NoisePlan | None = None
    # Reference samples before clean-frame masking and device casts.
    initial_video_noise: torch.Tensor | None = None
    initial_sound_noise: torch.Tensor | None = None

    def validate_initial_noise(self) -> None:
        video, sound = self.initial_video_noise, self.initial_sound_noise
        if video is None and sound is None:
            return
        if self.noise_plan is None or self.noise is not None:
            raise ValueError(
                "Reference noise requires a noise plan without legacy noise"
            )
        if video is None or (sound is None) != (self.sound_frames is None):
            raise ValueError("Provide reference noise for every enabled stream only")
        for tensor in (video, sound):
            if tensor is not None and (
                not isinstance(tensor, torch.Tensor)
                or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32
                or tensor.layout != torch.strided
            ):
                raise ValueError("Reference noise must be dense CPU FP32 tensors")

    def __post_init__(self) -> None:
        self.validate_initial_noise()


def prompt_length(mask: torch.Tensor) -> int:
    """Return the common active length of a host-side prompt mask."""
    if mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError("Text prefill requires a nonempty batch and prompt")
    if torch.all(mask == 1):
        return mask.size(1)
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("The text mask must contain only zero and one")
    lengths = mask.bool().sum(dim=1)
    length = int(lengths[0])
    if length < 1 or not torch.all(lengths == length):
        raise ValueError("Cosmos3 requires identical nonzero real text lengths")
    return length


def compact_text_ids(
    ids: torch.Tensor, mask: torch.Tensor, *, right_padding_only: bool = False
) -> torch.Tensor:
    """Pack valid tokens in prompt order before causal attention and mRoPE."""
    if ids.ndim != 2 or mask.shape != ids.shape:
        raise ValueError("Text IDs and mask must have matching [B,S] shapes")
    mask = mask.detach().cpu()
    length = prompt_length(mask)
    if length == ids.size(1):
        return ids
    if mask[:, :length].bool().all():
        return ids[:, :length].contiguous()
    if right_padding_only:
        raise ValueError("Cosmos3 text masks must use right padding")
    columns = mask.nonzero(as_tuple=True)[1].reshape(ids.size(0), length)
    return ids.gather(1, columns.contiguous().to(ids.device))


def clean_frame_index(
    frames: list[int], video: torch.Tensor, condition: torch.Tensor | None
) -> slice | torch.Tensor:
    """Use a view for contiguous clean frames or upload the index once per request."""
    if not frames:
        return slice(0, 0)
    start = frames[0]
    stop = start + len(frames)
    if (
        0 <= start < stop <= video.shape[2]
        and (condition is None or stop <= condition.shape[2])
        and frames == list(range(start, stop))
    ):
        return slice(start, stop)
    return torch.tensor(frames, dtype=torch.long, device=video.device)


def pixel_to_latent_shape(
    num_frames: int,
    height: int,
    width: int,
    *,
    temporal: int = 4,
    spatial: int = 16,
) -> tuple[int, int, int]:
    """Convert a pixel grid to the VAE latent grid."""
    return (num_frames - 1) // temporal + 1, height // spatial, width // spatial


__all__ = ["Cosmos3T2VRequest", "pixel_to_latent_shape"]
