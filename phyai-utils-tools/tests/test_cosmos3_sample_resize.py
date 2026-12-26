"""Resize/pad order for Cosmos3 Framework action samples."""

from __future__ import annotations

import torch

from phyai_utils_tools.models.cosmos3.processor_cosmos3 import _resize_sample_frames


def test_resize_sample_frames_pads_width_not_height():
    # AgiBot sample: 640x720 frame in the 480 tier snaps to 640x640.
    frames = torch.zeros((3, 1, 720, 640), dtype=torch.uint8)
    resized, crop = _resize_sample_frames(frames, "480")
    assert crop == (640, 569)
    assert tuple(resized.shape) == (3, 1, 640, 640)
