"""Exercise two-layer Cosmos3 inference on the selected device without a checkpoint.

The CPU run exports a deterministic reference. NPU runs require that reference
and check model outputs, kernel selection, device residency and graph replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import phyai.parallel as parallel
from phyai.device import bind_device, reject_npu_cpu_fallback
from phyai.engine_config import EngineConfig, init_engine_config
from phyai.kernel.bootstrap import (
    get_kernel_selector,
    resolve_policy,
    set_kernel_selector,
)
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.models.cosmos3 import (
    Cosmos3Config,
    Cosmos3Transformer,
    Cosmos3WanVAE,
    Cosmos3WanVAEConfig,
)
from phyai.models.cosmos3.modeling_cosmos3 import Cosmos3Condition
from phyai.models.cosmos3.prefix_cosmos3 import model_digest
from phyai.runtime import DeviceGraph

if __package__:
    from .check_ascend import RequireDevice, runtime_versions
else:
    from check_ascend import RequireDevice, runtime_versions


class ModelSelector(Selector):
    def __init__(self, config, device):
        catalog = build_catalog()
        super().__init__(catalog, resolve_policy(config, catalog), device=device)
        self.selected = {}

    def select(self, query, **kwargs):
        selection = super().select(query, **kwargs)
        name = query.op
        if name == "attention":
            name += ".causal" if selection.facts.lookup("attrs.causal") else ".dense"
        self.selected.setdefault(name, set()).add(selection.kernel_id)
        return selection


class ModelGuard(RequireDevice):
    def __init__(self, device):
        super().__init__(device)
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls[str(func)] += 1
        return super().__torch_dispatch__(func, types, args, kwargs)


def init_parameters(module, generator):
    # Both processes generate the same CPU values before transferring to the device.
    for name, p in module.named_parameters():
        if name.endswith("gamma") or (p.ndim == 1 and name.endswith("weight")):
            p.fill_(1)
        elif name.endswith("bias"):
            p.zero_()
        else:
            values = torch.randn(
                p.shape, generator=generator, dtype=torch.float32, device="cpu"
            )
            p.copy_((values * 0.025).to(p.dtype))


def build(device):
    cfg = EngineConfig.auto(target=str(device))
    cfg = init_engine_config(
        cfg.replace(device=replace(cfg.device, params_dtype=torch.bfloat16))
    )
    parallel.init(cfg.parallel, device=device)
    selector = ModelSelector(cfg.kernel, device)
    set_kernel_selector(selector)
    config = Cosmos3Config(
        hidden_size=512,
        # The non-final UND layer keeps causal attention in the NPU check while
        # the final layer skips its unused attention output and MLP.
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=1024,
        vocab_size=256,
        action_gen=True,
        num_embodiment_domains=2,
    )
    transformer = Cosmos3Transformer(
        config, params_dtype=torch.bfloat16, device=device
    ).eval()
    vae = Cosmos3WanVAE(
        Cosmos3WanVAEConfig(
            z_dim=config.latent_channel,
            base_dim=16,
            decoder_base_dim=16,
            dim_mult=(1, 2, 4, 4),
            num_res_blocks=1,
        )
    ).eval()
    generator = torch.Generator(device="cpu").manual_seed(2019)
    for module in (transformer, vae):
        init_parameters(module, generator)
    return (
        transformer.to(device),
        vae.to(device=device, dtype=torch.bfloat16),
        selector.selected,
    )


def execute(model, vae, device):
    gen = torch.Generator(device="cpu").manual_seed(42)

    def sample(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(
            device, torch.bfloat16
        )

    pixels = sample(1, 3, 5, 64, 64)
    text_ids = torch.arange(17, device=device).view(1, -1)
    timestep = torch.tensor([750.0], device=device, dtype=torch.bfloat16)
    domain = torch.tensor([1], device=device, dtype=torch.long)
    mask = torch.tensor([[False, True]], device=device)
    action = sample(1, 8, model.config.action_dim)
    outputs = {}
    guards = {}

    def stage(name):
        guard = ModelGuard(device)
        guards[name] = guard.calls
        return guard

    with stage("encode"):
        latent = vae.encode(pixels)
    if latent.shape != (1, model.config.latent_channel, 2, 4, 4):
        raise ValueError("Unexpected VAE latent shape")
    outputs["latent"] = latent
    with stage("decode"):
        outputs["video"] = vae.decode(latent)
        streamed = vae.decode_streamed(latent)
    torch.testing.assert_close(streamed, outputs["video"], rtol=0.01, atol=0.01)
    graph_replays = 0
    for joint in (False, True):
        name = "joint" if joint else "generation"
        length = action.shape[1] if joint else 0
        shape = tuple(latent.shape[2:])
        h, w, _, _ = model._pad_to_patch_size(*shape[1:])
        # Position metadata is constructed on the host, outside the tensor kernels.
        text_freqs, freqs = model._compute_rope_freqs(
            tuple(text_ids.shape),
            text_ids.size(1),
            shape[0],
            h,
            w,
            24.0,
            device,
            latent.dtype,
            action_len=length,
        )
        with stage(name + "_prompt"):
            kv = model.language_model(text_ids, text_freqs)
        condition = Cosmos3Condition(
            cached_kv=kv, freqs_gen=freqs, video_shape=shape, action_len=length
        )
        with stage(name):
            if not joint:
                outputs["generation"] = model(latent, timestep, condition)
                continue

            def forward(video, actions):
                return model(
                    video,
                    timestep,
                    condition,
                    noisy_frame_mask=mask,
                    action_latents=actions,
                    action_domain_id=domain,
                )

            first = forward(latent, action)
            second = forward(-latent, -action)
            outputs["joint_video"], outputs["joint_action"] = first
            outputs["changed_video"], outputs["changed_action"] = second
        if device.type == "npu":
            graph = DeviceGraph()
            try:
                with stage("capture"):
                    graph.capture(forward, dict(video=latent, actions=action))
                for sign, expected in ((1, first), (-1, second)):
                    with stage(f"replay_{sign}"):
                        actual = graph.replay(
                            dict(video=sign * latent, actions=sign * action)
                        )
                    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
                    graph_replays += 1
            finally:
                graph.reset()
    for name, t in outputs.items():
        if (
            t.device != device
            or not torch.isfinite(t).all()
            or not torch.count_nonzero(t)
        ):
            raise ValueError(f"Invalid output {name}")
    if torch.equal(first[1], second[1]):
        raise ValueError("Unchanged joint action for changed graph inputs")
    copied = {k: v.detach().cpu().contiguous() for k, v in outputs.items()}
    video = copied["video"]
    if video.shape != pixels.shape:
        raise ValueError(
            f"Decoded video shape {tuple(video.shape)} != input {tuple(pixels.shape)}"
        )
    frames = video[0].permute(1, 0, 2, 3)
    if frames.shape[0] != pixels.shape[2]:
        raise ValueError("Decoded video lost temporal frames")
    for i in range(frames.shape[0]):
        for j in range(i + 1, frames.shape[0]):
            if torch.equal(frames[i], frames[j]):
                raise ValueError(f"Decoded video repeats frames {i} and {j}")
    return copied, guards, graph_replays


def validate_kernels(selected, device):
    attention = "ascend.attention" if device.type == "npu" else "sdpa.attention"
    required = {
        "attention.causal": attention,
        "attention.dense": attention,
        "gemm": "torch.gemm.bf16",
        "embedding": "torch.embedding",
        "activation": (
            "ascend.activation.silu_and_mul"
            if device.type == "npu"
            else "torch.activation.silu_and_mul"
        ),
        "channel_l2_norm": "torch.channel_l2_norm",
        "rmsnorm": "ascend.rmsnorm" if device.type == "npu" else "torch.rmsnorm",
    }
    if device.type == "npu":
        required["rope_precomputed"] = "ascend.rope_precomputed"
        required["rope_precomputed_k"] = "ascend.rope_precomputed_k"
        required["rmsnorm_add"] = "ascend.rmsnorm_add"
    for key, expected in required.items():
        if selected.get(key) != {expected}:
            raise ValueError(f"Expected {expected} for {key}, got {selected.get(key)}")
    return {k: sorted(v) for k, v in selected.items()}


# The latent and action gates follow the design tolerances. Decoded video
# accumulates bf16 rounding through the VAE, so it gets a looser bound.
_RELATIVE_L2_LIMITS = {"video": 0.05}


def compare(outputs, reference):
    if outputs.keys() != reference.keys():
        raise ValueError("Reference output set differs")
    errors = {}
    for name, value in outputs.items():
        ref = reference[name]
        if ref.shape != value.shape or ref.dtype != value.dtype:
            raise ValueError(f"Reference schema differs for {name}")
        norm = ref.float().norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError(f"Invalid reference for {name}")
        diff = value.float() - ref.float()
        relative = float(diff.norm() / norm)
        rmse = float(diff.square().mean().sqrt())
        limit = _RELATIVE_L2_LIMITS.get(name, 0.02)
        if not relative <= limit or (name.endswith("action") and not rmse <= 0.01):
            raise ValueError(
                f"Reference mismatch for {name}: {relative=}, {rmse=}, {limit=}"
            )
        errors[name] = dict(relative_l2=relative, rmse=rmse)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "npu"))
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.strip() or args.output.resolve() == args.reference.resolve():
        parser.error("Provide a run ID and distinct output and reference paths")
    with reject_npu_cpu_fallback(args.device):
        run(args)


@torch.inference_mode()
def run(args):
    device = bind_device(args.device)
    torch.set_num_threads(1)
    try:
        model, vae, selected = build(device)
        identity = model_digest(model, vae)
        outputs, ops, replays = execute(model, vae, device)
        kernels = validate_kernels(selected, device)
        if device.type == "cpu":
            save_file(outputs, args.reference, metadata={"model_sha256": identity})
            outputs, _, _ = execute(model, vae, device)
        with safe_open(args.reference, framework="pt", device="cpu") as source:
            if (source.metadata() or {}).get("model_sha256") != identity:
                raise ValueError("CPU reference and loaded model differ")
            errors = compare(
                outputs, {key: source.get_tensor(key) for key in source.keys()}
            )
        profile = get_kernel_selector().device
        report = dict(
            run_id=args.run_id,
            device=str(device),
            profile={"vendor": profile.vendor, "arch": profile.arch},
            versions=runtime_versions(device),
            graph_replays=replays,
            kernels=kernels,
            operations=ops,
            model_sha256=identity,
            comparison="cpu_repeat" if device.type == "cpu" else "npu_vs_cpu",
            reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            errors=errors,
            scope="synthetic two-layer guarded operators",
        )
        args.output.write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        set_kernel_selector(None)
        parallel.shutdown()


if __name__ == "__main__":
    main()
