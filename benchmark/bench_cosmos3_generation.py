"""Measure complete Cosmos3 video requests against a supplied reference.

Each case directory holds request.json (Cosmos3T2VRequest scalar fields
and a noise_plan), input.safetensors (prompt tensors and optional condition),
ref.safetensors (latents and decoded video), and ref.json (reference receipt).
Use torchrun for a single TP * CFG * CP replica. QC and file I/O run outside
the timed region. Exact duplicate frames are flagged even for static scenes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from phyai.engine import EngineArgs, EngineCore
from phyai.engine_config import (
    AttentionParallelConfig,
    DenseParallelConfig,
    EngineConfig,
    OuterParallelConfig,
    ParallelConfig,
)
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.main_cosmos3 import Cosmos3Args
from phyai.models.cosmos3.requests_cosmos3 import Cosmos3T2VRequest
import phyai.parallel.ops as parallel_ops
from phyai.runtime import NoisePlan, runtime_versions


def read_case(folder: Path, *, max_pixel_error: float | None = None):
    fields = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    plan = fields.pop("noise_plan")
    plan["case_ids"] = tuple(plan["case_ids"])
    fields["video_shape"] = tuple(fields["video_shape"])
    fields["cond_frame_indexes"] = tuple(fields.get("cond_frame_indexes", ()))
    request = Cosmos3T2VRequest(
        **fields,
        **load_file(folder / "input.safetensors"),
        noise_plan=NoisePlan(**plan),
    )
    if request.noise is not None or request.sound_frames is not None:
        raise ValueError("Use video-only planned noise for this benchmark")
    receipt = json.loads((folder / "ref.json").read_text(encoding="utf-8"))
    if not np.isfinite(request.fps) or request.fps <= 0:
        raise ValueError("Expected a positive frame rate")
    if receipt["settings"].get("fps", request.fps) != request.fps:
        raise ValueError("Reference frame rate mismatch")
    # Only the frame grid is required from the reference pixels. Avoid paging
    # entire reference videos into each of the replica's workers.
    with safe_open(folder / "ref.safetensors", framework="pt", device="cpu") as f:
        reference = {
            "latents": f.get_tensor("latents"),
            "video_shape": tuple(f.get_slice("video").get_shape()),
        }
        if max_pixel_error is not None:
            reference["video"] = f.get_tensor("video")
            reference["max_pixel_error"] = max_pixel_error
    return request, receipt, reference


def decoded_shape(request: Cosmos3T2VRequest, vae) -> tuple[int, ...]:
    t, h, w = request.video_shape
    return (
        len(request.noise_plan.case_ids),
        3,
        1 + (t - 1) * vae.scale_factor_temporal,
        h * vae.scale_factor_spatial,
        w * vae.scale_factor_spatial,
    )


def check_receipt(actual: dict, expected: dict):
    # Topology, runtime build, graph use and precomputation can vary by run.
    for key in ("case_ids", "dtype"):
        if actual[key] != expected[key]:
            raise ValueError(f"Reference mismatch in {key}")
    for group, keys in (
        ("declared_versions", ("weights", "transform")),
        ("noise", ("seed", "algorithm", "streams")),
        ("solver", ("name", "steps", "flow_shift", "use_karras_sigmas")),
        ("settings", ("guidance_scale", "mode")),
    ):
        for key in keys:
            if actual[group][key] != expected[group][key]:
                raise ValueError(f"Reference mismatch in {group}.{key}")


def check_execution(actual, request, args):
    """Check the measured execution against this run, independently of the reference."""
    if (
        actual["parallel"] != {k: getattr(args, k) for k in ("tp", "cfg", "cp", "sp")}
        or actual["declared_versions"]["runtime"] != request.noise_plan.runtime_version
        or actual["settings"]["fps"] != request.fps
        or actual["settings"]["device"].split(":")[0] != args.device.split(":")[0]
        or actual["stream_vae_decode"] != args.stream_vae_decode
        or actual["batch_vae_decode"] != args.batch_vae_decode
        or actual["solver"]["precomputed"] != args.precompute_unipc
        or (args.eager and actual["graph_bucket"] is not None)
    ):
        raise ValueError("Actual execution differs from the benchmark configuration")


def quality(
    output: dict, reference: dict, expected_shape: tuple[int, ...]
) -> list[dict]:
    video = output["video"].cpu()
    latents = output["latents"].float().cpu()
    target = reference["latents"].float()
    if (
        tuple(video.shape) != expected_shape
        or reference["video_shape"] != expected_shape
    ):
        raise ValueError(
            f"Decoded or reference frame grid differs from {expected_shape}"
        )
    if (
        latents.ndim != 5
        or latents.shape != target.shape
        or latents.shape[0] != video.shape[0]
    ):
        raise ValueError("Latent tensor shape mismatch")
    rows = []
    for row, (clip, sample, ref) in enumerate(zip(video, latents, target, strict=True)):
        norm = ref.double().norm()
        if not torch.isfinite(norm) or not norm:
            raise ValueError("Reference latent must be finite with a nonzero norm")
        error = float((sample.double() - ref.double()).norm() / norm)
        valid = bool(
            torch.isfinite(clip).all() and clip.amin() >= 0 and clip.amax() <= 1
        )
        seen = {}
        duplicates = []
        pixel_error = 0.0
        tolerance = reference.get("max_pixel_error")
        for index, frame in enumerate(clip.unbind(1)):
            if tolerance is not None:
                expected = reference["video"][row, :, index].float()
                if (
                    not torch.isfinite(expected).all()
                    or expected.amin() < 0
                    or expected.amax() > 1
                ):
                    raise ValueError("Reference pixels must be finite and in [0, 1]")
                if valid:
                    pixel_error = max(
                        pixel_error, float((frame.float() - expected).abs().max())
                    )
            digest = hashlib.sha256(frame.contiguous().numpy()).digest()
            if digest in seen:
                duplicates.append([seen[digest], index])
            else:
                seen[digest] = index
        rows.append(
            {
                "relative_l2": error if np.isfinite(error) else None,
                "duplicate_frames": duplicates,
                "valid_pixels": valid,
                "max_pixel_error": pixel_error
                if valid and tolerance is not None
                else None,
                "passed": bool(
                    valid
                    and not duplicates
                    and error <= 0.02
                    and (tolerance is None or pixel_error <= tolerance)
                ),
            }
        )
    return rows


class CollectiveInventory:
    """Visible collective payloads. Graph-internal and vendor workspaces are opaque.

    PhyAI's eager path calls the backend directly rather than going through a
    ``phyai::`` custom op, so recording only dispatcher-visible custom ops misses
    eager HCCL traffic. Wrap the shared execute point instead; both eager and
    captured custom-op calls pass through it once.
    """

    def __init__(self, group: str | None = None):
        self.group = group
        self.ops = {}
        self._original = None

    def __enter__(self):
        original = parallel_ops._execute
        self._original = original

        def execute(**kwargs):
            result = original(**kwargs)
            if self.group is not None and kwargs["group"] != self.group:
                return result
            name = "phyai::" + kwargs["op"].value
            row = self.ops.setdefault(
                name,
                dict(calls=0, input_bytes=0, output_bytes=0, max_output_bytes=0),
            )
            row["calls"] += 1
            row["input_bytes"] += kwargs["tensor"].nbytes
            row["output_bytes"] += result.nbytes
            row["max_output_bytes"] = max(row["max_output_bytes"], result.nbytes)
            return result

        parallel_ops._execute = execute
        return self

    def __exit__(self, *exc):
        if self._original is not None:
            parallel_ops._execute = self._original
        self._original = None
        return False


def storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def memory_inventory(entry):
    return {
        name: dict(
            weights=storage_bytes(module.parameters()),
            buffers=storage_bytes(module.buffers()),
        )
        for name, module in (("transformer", entry.transformer), ("vae", entry.vae))
    }


def workspace_inventory(entry):
    runner = entry.scheduler.runner
    graph_inputs = [
        t
        for g in runner._graphs.values()
        if g.graph is not None and g.graph.is_captured
        for t in g.graph.input_buffers().values()
    ]
    prefixes = []
    for condition, _ in runner._condition_cache.values():
        prefixes.extend(condition.freqs_gen)
        for k, v in condition.cached_kv:
            prefixes.extend((k, v))
    workspaces = []
    for layer in entry.transformer.modules():
        for backend in getattr(layer, "_resolved_backends", {}).values():
            workspace = getattr(backend, "_fi_workspace", None)
            if isinstance(workspace, torch.Tensor):
                workspaces.append(workspace)
    return dict(
        condition_cache=storage_bytes(prefixes),
        graph_inputs=storage_bytes(graph_inputs),
        flashinfer=storage_bytes(workspaces),
    )


def profile_generation(core, request):
    """Measure live allocation growth within GEN forwards in an untimed replay."""
    device = core.device
    backend = torch.get_device_module(device)
    baseline = None
    peaks = []
    rotary_bytes = []

    def start(module, inputs, kwargs):
        nonlocal baseline
        # Conditions already exist before the GEN allocator baseline. Count
        # backing storage so a narrow view retaining a full grid is visible.
        condition = inputs[2] if len(inputs) >= 3 else kwargs.get("condition")
        if condition is not None:
            storage = [tensor.untyped_storage() for tensor in condition.freqs_gen]
            rotary_bytes.append(
                sum({s.data_ptr(): s.nbytes() for s in storage}.values())
            )
        if device.type != "cpu":
            backend.synchronize()
            baseline = backend.memory_allocated(device)
            backend.reset_peak_memory_stats(device)

    def finish(module, inputs, output):
        if device.type == "cpu":
            peaks.append(None)
        else:
            backend.synchronize()
            peaks.append(backend.max_memory_allocated(device) - baseline)

    transformer = core.entry.transformer
    layers = getattr(transformer, "gen_layers", ())
    projection_calls = max_tokens = max_storage = 0

    def projection(module, inputs, output):
        nonlocal projection_calls, max_tokens, max_storage
        # SP gathers inside the projection. The limit applies to its local input.
        tokens = inputs[0].size(0 if transformer.sequence_parallel else 1)
        projection_calls += 1
        max_tokens = max(max_tokens, tokens)
        max_storage = max(max_storage, output[0].untyped_storage().nbytes())

    with ExitStack() as hooks, CollectiveInventory("attention_cp") as exchanges:
        hooks.enter_context(
            transformer.register_forward_pre_hook(start, with_kwargs=True)
        )
        hooks.enter_context(transformer.register_forward_hook(finish))
        for layer in layers:
            hooks.enter_context(
                layer.mlp.gate_up_proj.register_forward_hook(projection)
            )
        core.step(request)
    if not peaks:
        raise RuntimeError("No eager Cosmos3 GEN forwards observed")
    result = dict(
        forwards=len(peaks),
        peak_increment_bytes=max(peaks) if device.type != "cpu" else None,
    )
    if rotary_bytes:
        result["rotary_storage_bytes"] = max(rotary_bytes)
    if layers:
        if projection_calls < len(layers) * len(peaks):
            raise RuntimeError("Missing GEN gate/up projection calls")
        result.update(
            gate_up_calls=projection_calls,
            max_local_mlp_tokens=max_tokens,
            gate_up_storage_bytes=max_storage,
            cp_gather_output_bytes=exchanges.ops.get("phyai::all_gather", {}).get(
                "max_output_bytes", 0
            ),
        )
    return result


@torch.inference_mode()
def run(core, args, cases):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    device = core.device
    backend = torch.get_device_module(device)
    vae = core.entry.vae
    profile = probe_device(device)
    report = {
        "device": str(device),
        "profile": {"vendor": profile.vendor, "arch": profile.arch},
        "torch": str(torch.__version__),
        "runtime_versions": runtime_versions(device),
        "world_size": world,
        "rank": rank,
        "cases": [
            dict(
                shape=q.video_shape,
                fps=q.fps,
                condition_frames=q.cond_frame_indexes,
                reference_receipt=receipt,
            )
            for q, receipt, _ in cases
        ],
        "memory_bytes": memory_inventory(core.entry),
        "gen_mlp_chunk_size": core.entry.transformer.gen_layers[0].mlp_chunk_size,
        "warmup": args.warmup,
        "max_pixel_error": args.max_pixel_error,
        "rounds": [],
    }
    capture_inventories = []
    for i in range(args.warmup):
        with CollectiveInventory() as inventory:
            core.step(cases[i % len(cases)][0])
        capture_inventories.append(inventory.ops)
    report["capture_collectives"] = capture_inventories
    backend.synchronize()
    for round_index in range(args.rounds):
        samples = []
        passed_frames = 0
        for i in range(args.repeats):
            index = i % len(cases)
            request, receipt, reference = cases[index]
            if world > 1:
                dist.barrier()
            backend.synchronize()
            if device.type != "cpu":
                baseline = backend.memory_allocated(device)
                backend.reset_peak_memory_stats(device)
            start = time.perf_counter_ns()
            output = core.step(request)
            backend.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            memory = {}
            if device.type != "cpu":
                peak = backend.max_memory_allocated(device)
                memory = dict(
                    baseline=baseline,
                    peak=peak,
                    above_baseline=peak - baseline,
                    reserved_peak=backend.max_memory_reserved(device),
                )
            if world > 1:
                slowest = torch.tensor([elapsed], device=device, dtype=torch.float32)
                dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                elapsed = slowest.item()
            check_receipt(output["receipt"], receipt)
            check_execution(output["receipt"], request, args)
            shape = decoded_shape(request, vae)
            frames = shape[2]
            rows = quality(output, reference, shape)
            valid = torch.tensor(
                [r["passed"] for r in rows], device=device, dtype=torch.int32
            )
            if world > 1:
                dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            passed_frames += int(valid.sum()) * frames
            samples.append(
                dict(
                    case=index,
                    ms=elapsed,
                    decoded_frames=frames,
                    quality=rows,
                    passed_all_ranks=valid.tolist(),
                    allocator_bytes=memory,
                    receipt=output["receipt"],
                )
            )
            if args.save_outputs and rank == 0 and round_index == 0 and i < len(cases):
                save_file(
                    {k: output[k].cpu().contiguous() for k in ("latents", "video")},
                    args.output / f"case-{index}.safetensors",
                )
            del output
        times = [s["ms"] for s in samples]
        report["rounds"].append(
            dict(
                samples=samples,
                p50_ms=float(np.median(times)),
                workspace_bytes=workspace_inventory(core.entry),
                p95_ms=float(np.percentile(times, 95)),
                max_ms=max(times),
                qualified_frames_per_device_second=1000
                * passed_frames
                / (world * sum(times)),
            )
        )
    if args.profile_gen:
        report["generation_memory"] = [
            profile_generation(core, request) for request, _, _ in cases
        ]
    # Profile separately so dispatch instrumentation never enters latency samples.
    inventories = []
    for request, _, _ in cases:
        with CollectiveInventory() as inventory:
            core.step(request)
        inventories.append(inventory.ops)
    report["visible_collectives"] = inventories
    report["median_qualified_frames_per_device_second"] = float(
        np.median([r["qualified_frames_per_device_second"] for r in report["rounds"]])
    )
    report["quality_passed"] = all(
        all(s["passed_all_ranks"]) for r in report["rounds"] for s in r["samples"]
    )
    return report


def generation_args(args) -> EngineArgs:
    config = EngineConfig.auto(target=args.device)
    config = config.replace(
        device=replace(config.device, params_dtype=torch.bfloat16),
        runtime=replace(
            config.runtime,
            use_cuda_graph=config.runtime.use_cuda_graph and not args.eager,
        ),
        parallel=ParallelConfig(
            outer=OuterParallelConfig(cfg_size=args.cfg),
            dense=DenseParallelConfig(
                tp_size=args.tp, dp_size=args.cp, sequence_parallel=args.sp
            ),
            attention=AttentionParallelConfig(tp_size=args.tp, cp_size=args.cp),
        ),
    )
    plugin = Cosmos3Args(
        checkpoint_dir=args.checkpoint,
        weight_strict=True,
        return_latents=True,
        load_sound=False,
        precompute_unipc=args.precompute_unipc,
        stream_vae_decode=args.stream_vae_decode,
        batch_vae_decode=args.batch_vae_decode,
        gen_mlp_chunk_size=getattr(args, "gen_mlp_chunk_size", None),
    )
    return EngineArgs("cosmos3", plugin, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--gen-mlp-chunk-size", type=int)
    parser.add_argument(
        "--max-pixel-error",
        type=float,
        help="Also check each normalized pixel against the reference",
    )
    for name, default in (
        ("tp", 1),
        ("cfg", 1),
        ("cp", 1),
        ("warmup", 20),
        ("rounds", 3),
        ("repeats", 30),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    for name in (
        "sp",
        "precompute-unipc",
        "stream-vae-decode",
        "batch-vae-decode",
        "profile-gen",
        "save-outputs",
        "eager",
    ):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.profile_gen and not args.eager:
        parser.error(
            "--profile-gen requires --eager so every forward invokes its hooks"
        )
    world = int(os.getenv("WORLD_SIZE", "1"))
    if min(
        args.tp, args.cfg, args.cp, args.warmup, args.repeats, args.rounds
    ) < 1 or args.repeats < len(args.cases):
        parser.error("Use positive counts and at least one measured request per case")
    if world != args.tp * args.cfg * args.cp or (world > 1 and ":" in args.device):
        parser.error("Use TP * CFG * CP ranks and an unindexed device with torchrun")
    if args.max_pixel_error is not None and not 0 <= args.max_pixel_error <= 1:
        parser.error("Pixel tolerance must be in [0, 1]")
    cases = [
        read_case(folder, max_pixel_error=args.max_pixel_error) for folder in args.cases
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.getenv("RANK", "0"))
    path = args.output / f"rank-{rank}.json"
    core = None
    try:
        core = EngineCore(generation_args(args))
        report = run(core, args, cases)
        path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if not report["quality_passed"]:
            raise SystemExit(1)
    except Exception as exc:
        path.write_text(
            json.dumps(
                dict(
                    error=type(exc).__name__,
                    message=str(exc),
                    world_size=world,
                    tp=args.tp,
                    cp=args.cp,
                    cfg=args.cfg,
                    shapes=[q.video_shape for q, _, _ in cases],
                )
            )
            + "\n",
            encoding="utf-8",
        )
        raise
    finally:
        if core is not None:
            core.close()


if __name__ == "__main__":
    main()
