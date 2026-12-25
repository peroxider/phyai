"""Cosmos3 VAE model runners — wrap the WAN video VAE and the AVAE sound decoder."""

from __future__ import annotations

import torch

from phyai.models.cosmos3.avae_sound import Cosmos3AVAESoundDecoder
from phyai.models.cosmos3.vae_wan import Cosmos3WanVAE
from phyai.runtime.model_runner import ModelRunner


class Cosmos3VAERunner(ModelRunner):
    """Wraps :class:`Cosmos3WanVAE`; owns its device/dtype and routes decode/encode."""

    def __init__(
        self,
        vae: Cosmos3WanVAE,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        stream_decode: bool = False,
        batch_decode: bool = False,
    ) -> None:
        self.vae = vae
        self.device = torch.device(device)
        self.dtype = dtype
        self.stream_decode = stream_decode
        self.batch_decode = batch_decode

    def setup(self) -> None:
        """No-op: the WAN VAE has no warmup / graph capture."""
        return None

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents ``[B, z, t, h, w]`` -> pixels ``[B, 3, T, H, W]`` in ``[-1, 1]``.

        By default ranks decode overlapping spatial tiles. Batch decoding
        keeps each clip intact and gathers clips in their original order.
        """
        x = latents.to(self.device, self.dtype)
        if self.stream_decode:
            return self.vae.decode_streamed(x, batch_parallel=self.batch_decode)
        if self._decode_parallel_size() > 1:
            if self.batch_decode:
                return self.vae.decode_batch_parallel(x)
            return self.vae.decode_parallel(x)
        return self.vae.decode(x)

    @staticmethod
    def _decode_parallel_size() -> int:
        """Size of the replica's VAE spatial tiling group."""
        import phyai.parallel as P

        try:
            return P.default_mesh().group_size("world")
        except (KeyError, RuntimeError):
            return 1

    @torch.no_grad()
    def encode(
        self,
        pixels: torch.Tensor,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Pixels ``[B, 3, T, H, W]`` in ``[-1, 1]`` -> normalized latent ``[B, z, t, h, w]``."""
        return self.vae.encode(
            pixels.to(self.device, self.dtype), sample=sample, generator=generator
        )

    @torch.no_grad()
    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode is the canonical hot path; ``forward`` aliases :meth:`decode`."""
        return self.decode(latents)


class Cosmos3SoundVAERunner(ModelRunner):
    """Wraps :class:`Cosmos3AVAESoundDecoder`; owns its device/dtype and routes decode."""

    def __init__(
        self,
        avae: Cosmos3AVAESoundDecoder,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.avae = avae
        self.device = torch.device(device)
        self.dtype = dtype

    def setup(self) -> None:
        """No-op: the AVAE sound decoder has no warmup / graph capture."""
        return None

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Sound latent ``[B, latent_ch, T]`` -> waveform ``[B, ch, T*hop]`` in ``[-1, 1]``.

        The cast is load-bearing: unlike the WAN VAE, ``Cosmos3AVAESoundDecoder.decode``
        does not cast its input internally.
        """
        return self.avae.decode(latent.to(self.device, self.dtype))

    @torch.no_grad()
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode is the canonical hot path; ``forward`` aliases :meth:`decode`."""
        return self.decode(latent)

    @property
    def sample_rate(self) -> int:
        """Output waveform sample rate (Hz) of the wrapped AVAE."""
        return self.avae.sample_rate


__all__ = ["Cosmos3VAERunner", "Cosmos3SoundVAERunner"]
