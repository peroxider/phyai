"""Opt-in, case-addressed initial noise for reproducible evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoisePlan:
    """Case IDs follow the request rows. Versions are supplied by the caller."""

    case_ids: tuple[str, ...]
    weights_version: str
    transform_version: str
    runtime_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.case_ids, tuple) or not self.case_ids:
            raise ValueError("case_ids must be a nonempty tuple")
        for value in (
            *self.case_ids,
            self.weights_version,
            self.transform_version,
            self.runtime_version,
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("case IDs and versions must be nonempty strings")


class NoiseBatch:
    """Collect fingerprints of the FP32 samples before masking and device casts."""

    def __init__(self, plan: NoisePlan, seed: int, batch: int, *, record: bool = True):
        if len(plan.case_ids) != batch:
            raise ValueError("noise plan requires one case ID per batch row")
        self.plan = plan
        self.record = record
        self.seed = int(seed)
        self.streams: dict[str, dict[str, object]] = {}
        self._injected = False

    def normal(
        self, stream: str, shape: tuple[int, ...], *, samples: np.ndarray | None = None
    ) -> np.ndarray:
        """Draw samples or take an owned copy of reference samples before masking."""
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("noise stream must be a nonempty string")
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError("noise shape requires positive dimensions")
        if stream in self.streams:
            raise ValueError(f"duplicate noise stream: {stream}")
        if self.streams and self._injected != (samples is not None):
            raise ValueError("Cannot mix injected and generated noise streams")
        size = (len(self.plan.case_ids), *shape)
        if samples is not None:
            if (
                not isinstance(samples, np.ndarray)
                or samples.dtype != "<f4"
                or samples.shape != size
            ):
                raise ValueError(f"Expected FP32 {stream} noise of shape {size}")
            values = samples.copy(order="C")
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite noise in {stream}")
        else:
            values = np.empty(size, dtype="<f4")
            for row, case_id in zip(values, self.plan.case_ids, strict=True):
                key = json.dumps(
                    ["phyai-v1", self.seed, case_id, stream], separators=(",", ":")
                ).encode()
                entropy = int.from_bytes(hashlib.sha256(key).digest(), "little")
                rng = np.random.Generator(np.random.PCG64(entropy))
                rng.standard_normal(shape, dtype=np.float32, out=row)
        self._injected = samples is not None
        self.streams[stream] = (
            {
                "shape": list(shape),
                "sha256": [hashlib.sha256(row).hexdigest() for row in values],
            }
            if self.record
            else {}
        )
        return values

    def receipt(
        self,
        *,
        solver: dict[str, object],
        dtype: str,
        **settings: object,
    ) -> dict[str, object]:
        if not self.record:
            raise RuntimeError("Noise fingerprint recording is disabled")
        return {
            "case_ids": list(self.plan.case_ids),
            "declared_versions": {
                "weights": self.plan.weights_version,
                "transform": self.plan.transform_version,
                "runtime": self.plan.runtime_version,
            },
            "noise": {
                "algorithm": "injected/f32" if self._injected else "phyai-v1/PCG64/f32",
                "numpy": np.__version__,
                "seed": None if self._injected else self.seed,
                "streams": self.streams.copy(),
            },
            "solver": dict(solver),
            "dtype": dtype,
            "settings": settings,
        }
