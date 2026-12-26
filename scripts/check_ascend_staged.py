"""Exercise the staged Cosmos3 entry and graph capture without a checkpoint.

The CPU run validates the staged request plumbing. The NPU run additionally
requires the DiT graph capture to succeed and checks that every result stays on
the selected device.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import phyai.parallel as parallel
from phyai.device import bind_device, reject_npu_cpu_fallback
from phyai.engine_config import EngineConfig, init_engine_config
from phyai.kernel.bootstrap import get_kernel_selector, initialize_kernel_system
from phyai.models.cosmos3 import Cosmos3Config, Cosmos3Transformer
from phyai.models.cosmos3.requests_staged_cosmos3 import (
    Cosmos3DenoiseRequest,
    Cosmos3VLMRequest,
)
from phyai.models.cosmos3.scheduler_staged_cosmos3 import Cosmos3StagedScheduler

if __package__:
    from .check_ascend import runtime_versions
else:
    from check_ascend import runtime_versions


def build(device):
    config = Cosmos3Config(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=128,
        mrope_section=(4, 2, 2),
        latent_channel=2,
        patch_latent_dim=8,
        action_gen=False,
    )
    model = Cosmos3Transformer(
        config, params_dtype=torch.bfloat16, device=device
    ).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.03)
    return model


def execute(scheduler, device):
    ids = torch.tensor([[1, 2, 3]], device=device)
    mask = torch.ones_like(ids)
    vlm = scheduler.step(Cosmos3VLMRequest(ids, mask))
    vision = torch.randn(1, 2, 1, 2, 2, device=device)
    video_mask = torch.ones(1, 1, dtype=torch.bool, device=device)
    positions = torch.zeros(3, 1, 1, dtype=torch.long, device=device)
    request = Cosmos3DenoiseRequest(
        vision=(vision,),
        video_noisy_masks=(video_mask,),
        gen_position_ids=positions,
        num_inference_steps=2,
        seed=7,
    )
    result = scheduler.step(request)
    outputs = result["vision"]
    if not isinstance(outputs, tuple) or not outputs:
        raise ValueError("Staged denoise did not return a vision tuple")
    for output in outputs:
        if (
            output.device != device
            or not torch.isfinite(output).all()
            or not torch.count_nonzero(output)
        ):
            raise ValueError("Invalid staged denoise output")
    return vlm, tuple(tuple(value.shape) for value in outputs)


def run(args):
    device = bind_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    cfg = init_engine_config(EngineConfig.auto(target=str(device)))
    parallel.init(cfg.parallel, device=device)
    initialize_kernel_system(device=device)
    scheduler = None
    try:
        model = build(device)
        scheduler = Cosmos3StagedScheduler(
            model,
            vae=None,
            device=device,
            use_cuda_graph=device.type == "npu",
        )
        scheduler.setup()
        vlm, shapes = execute(scheduler, device)
        profile = get_kernel_selector().device
        report = dict(
            run_id=args.run_id,
            device=str(device),
            profile={"vendor": profile.vendor, "arch": profile.arch},
            versions=runtime_versions(device),
            graph_captures=scheduler.dit_capture_count(),
            vlm=vlm,
            vision_shapes=shapes,
            scope="synthetic one-layer staged Cosmos3 entry",
        )
        args.output.write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        if scheduler is not None:
            scheduler.close()
        parallel.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "npu"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.strip():
        parser.error("Provide a run ID")
    with reject_npu_cpu_fallback(args.device):
        run(args)


if __name__ == "__main__":
    main()
