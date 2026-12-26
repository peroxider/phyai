"""Measure single-replica Cosmos3 policy condition reuse with a fixed observation.

Pass a JSON Cosmos3ActionRequest (including noise_plan with four case_ids)
and a safetensors file containing its four prompt tensors and one observation
(cond_video_pixels or cond_video_latents). Optional injected UniPC noise
has one row per case. All other tensors have one row.
Run with and without --precompute-unipc for a separate solver ablation.
Use torchrun with TP * CP ranks and an unindexed device for one replica.
For CP comparisons use --eager in both runs and hold TP and inputs fixed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from phyai.engine import EngineArgs, EngineCore
from phyai.engine_config import (
    AttentionParallelConfig,
    DenseParallelConfig,
    EngineConfig,
    ParallelConfig,
)
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
from phyai.models.cosmos3.requests_cosmos3_policy import Cosmos3ActionRequest
from phyai.runtime import NoisePlan, runtime_versions


def requests_for_cases(metadata: dict, tensors: dict[str, torch.Tensor]):
    fields = dict(metadata)
    fields.pop("candidate_count", None)
    fields["video_shape"] = tuple(fields["video_shape"])
    if fields.get("cond_frame_indexes") is not None:
        fields["cond_frame_indexes"] = tuple(fields["cond_frame_indexes"])
    plan = NoisePlan(
        **{
            **fields.pop("noise_plan"),
            "case_ids": tuple(metadata["noise_plan"]["case_ids"]),
        }
    )
    if (
        len(plan.case_ids) != 4
        or len({"cond_video_pixels", "cond_video_latents"} & tensors.keys()) != 1
    ):
        raise ValueError("Expected four cases and exactly one observation tensor")
    if fields.get("guidance_scale", 1) != 1:
        raise ValueError("Condition benchmark requires one prompt branch")
    shared = Cosmos3ActionRequest(
        **fields, **tensors, noise_plan=plan, candidate_count=4
    )
    noise = {
        key: tensors[key]
        for key in ("initial_video_noise", "initial_action_noise")
        if key in tensors
    }
    if any(value.ndim == 0 or value.shape[0] != 4 for value in noise.values()):
        raise ValueError("Expected one injected noise row per candidate")
    single = replace(
        shared,
        candidate_count=1,
        noise_plan=replace(plan, case_ids=plan.case_ids[:1]),
        **{key: value[:1] for key, value in noise.items()},
    )
    repeated = replace(
        shared,
        candidate_count=1,
        **{
            name: value.repeat_interleave(4, dim=0)
            for name, value in tensors.items()
            if name not in noise
        },
    )
    return {"single": single, "repeated": repeated, "shared": shared}


def median_interval(values):
    """Percentile bootstrap of paired round effects, not individual requests."""
    if len(values) < 3:
        return None
    rng = np.random.default_rng(0)
    samples = rng.choice(values, size=(10000, len(values)), replace=True)
    return np.percentile(np.median(samples, axis=1), [2.5, 97.5]).tolist()


def scheduling_gains(windows, metric):
    """Compare matched windows without dropping failed baselines."""
    pairs = {}
    for base, target in (
        ("static", "pooled"),
        ("pooled", "batched"),
        ("static", "batched"),
    ):
        key = f"{target}_vs_{base}"
        if not windows or any(w[base][metric] <= 0 for w in windows):
            pairs[key] = dict(error="Zero baseline goodput")
            continue
        gains = [w[target][metric] / w[base][metric] - 1 for w in windows]
        pairs[key] = dict(
            paired_gains=gains,
            median=float(np.median(gains)),
            ci95=median_interval(gains),
        )
    return pairs


def scheduling_decision(
    args,
    windows,
    pairs,
    *,
    metric,
    workload,
    threshold,
    count,
    minimum_cases,
    reasons=(),
):
    """Apply the plan's full-cycle scheduling thresholds to paired rounds."""
    reasons = list(reasons)
    if threshold is None:
        reasons.append("No temporal variation and no single fixed shape")
    if args.device != "npu":
        reasons.append("Ascend measurements required")
    if count < minimum_cases or len(windows) < 3 or args.warmup < 20:
        reasons.append(
            f"Need {minimum_cases} cases per round, 3 rounds and 20 warmup requests"
        )
    decisions = {}
    for mode in ("pooled", "batched"):
        pair = pairs[f"{mode}_vs_static"]
        pending = reasons.copy()
        if any(w[m]["unqualified"] for w in windows for m in ("static", mode)):
            pending.append("Unqualified cases in comparison")
        if mode == "batched" and any(
            not any(
                int(n) > 1 and rows for n, rows in w[mode]["rows_by_batch_size"].items()
            )
            for w in windows
        ):
            pending.append("No merged batch in at least one round")
        interval = pair.get("ci95")
        if not interval:
            pending.append(pair.get("error", "No paired interval"))
        status = "pending"
        if not pending:
            low, high = interval
            if 1 + low >= 1 + threshold:
                status = "pass"
            elif 1 + high < 1 + threshold:
                status = "fail"
            else:
                pending.append("Paired interval crosses threshold")
        decisions[mode] = dict(status=status, reasons=pending)
    return dict(
        workload=workload,
        baseline="static",
        metric=metric,
        minimum_gain=threshold,
        cases_per_round=count,
        rounds=len(windows),
        decisions=decisions,
    )


def measure(fn, device, warmup, repeats, *, align_steps=False):
    backend = torch.get_device_module(device)
    sync = backend.synchronize
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    track_memory = device.type != "cpu"
    samples = []
    for index in range(warmup + repeats):
        if index == warmup:
            if distributed and not align_steps:
                dist.barrier()
            sync()
            if track_memory:
                baseline = backend.memory_allocated(device)
                backend.reset_peak_memory_stats(device)
        if distributed and align_steps:
            dist.barrier()
        sync()
        start = time.perf_counter_ns()
        result = fn()
        sync()
        if index >= warmup:
            samples.append((time.perf_counter_ns() - start) / 1e6)
        del result
    peak = backend.max_memory_allocated(device) if track_memory else None
    delta = peak - baseline if track_memory else None
    if distributed:
        # Aggregate after the timed region so reporting adds no per-step collective.
        times = torch.tensor(samples, device=device, dtype=torch.float32)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        samples = times.tolist()
        if track_memory:
            memory = torch.tensor([peak, delta], device=device, dtype=torch.int64)
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            peak, delta = memory.tolist()
    return {
        "peak_allocated_bytes": peak,
        "peak_above_warm_baseline_bytes": delta,
        "ms": samples,
        "p50_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "max_ms": max(samples),
    }


@torch.inference_mode()
def benchmark(core, requests, warmup, repeats, *, shared_first=False):
    if warmup < 1 or repeats < 1:
        raise ValueError("Warmup and measured iterations must be positive")
    scheduler = core.entry.scheduler
    device = scheduler.device
    results = {"shared_first": shared_first}
    actions = {}
    order = ("shared", "repeated") if shared_first else ("repeated", "shared")
    for name in ("single", *order):
        request = requests[name]
        count = len(request.noise_plan.case_ids)

        def encode():
            # A new prompt misses the text cache but can reuse the position grid.
            scheduler.runner.reset()
            scheduler.runner._condition_cache.clear()
            observation = (
                scheduler.encode_observation(request)[0]
                if request.cond_video_pixels is not None
                else request.cond_video_latents.to(device, scheduler.dtype)
            )
            prefix = scheduler.runner.condition(
                "cond",
                request.text_ids,
                request.text_mask,
                request.video_shape,
                request.fps,
                action_len=request.action_chunk,
                batch_size=count,
            )
            return observation, prefix

        scheduler.runner.invalidate_cache()
        condition = measure(encode, device, warmup, repeats)

        # Model a new prompt of the same shape, keeping graph and solver caches warm.
        def infer():
            scheduler.runner._condition_cache.clear()
            return core.step(request)

        timing = measure(infer, device, warmup, repeats)
        output = infer()
        action = output["action"].float().cpu().clone()
        receipt = output["receipt"]
        if not torch.isfinite(action).all():
            raise ValueError("Nonfinite action")
        if (
            action.shape != (count, request.action_chunk, request.raw_action_dim)
            or receipt["case_ids"] != list(request.noise_plan.case_ids)
            or receipt["settings"]["candidate_count"] != request.candidate_count
        ):
            raise ValueError("Candidate rows do not match the request")
        actions[name] = action
        results[name] = {
            "condition": condition,
            "end_to_end": timing,
            "candidates_per_second": 1000 * count * repeats / sum(timing["ms"]),
            "receipt": receipt,
        }
        del output
    base, shared = results["repeated"], results["shared"]
    expected = base["receipt"]
    if shared["receipt"] != {
        **expected,
        "settings": {**expected["settings"], "candidate_count": 4},
    }:
        raise ValueError("K=4 noise, versions or execution settings differ")
    noise = expected["noise"]
    streams = noise["streams"]
    if not streams or any(len(stream["sha256"]) != 4 for stream in streams.values()):
        raise ValueError("Incomplete candidate noise fingerprints")
    if results["single"]["receipt"]["noise"] != {
        **noise,
        "streams": {
            key: {**stream, "sha256": stream["sha256"][:1]}
            for key, stream in streams.items()
        },
    }:
        raise ValueError("Single candidate did not use the first K=4 noise row")
    delta = actions["shared"] - actions["repeated"]
    results["action_max_abs_error"] = delta.abs().max().item()
    results["action_rmse"] = delta.square().mean().sqrt().item()
    results["condition_reduction"] = (
        1 - shared["condition"]["p50_ms"] / base["condition"]["p50_ms"]
    )
    results["throughput_gain"] = (
        shared["candidates_per_second"] / base["candidates_per_second"] - 1
    )
    return results


@torch.inference_mode()
def benchmark_receipts(core, request, warmup, repeats, *, recorded_first):
    """Hold the noise generator, case, solver and graph configuration fixed."""
    if request.flow_noise_level is not None or request.command is not None:
        raise ValueError("Receipt measurement requires unpaired deployment UniPC")
    scheduler = core.entry.scheduler
    result = {"recorded_first": recorded_first}
    actions = {}
    for record in (recorded_first, not recorded_first):
        case = replace(request, record_receipt=record)
        name = "recorded" if record else "unrecorded"
        result[name] = measure(
            lambda: core.step(case), scheduler.device, warmup, repeats
        )
        # Capture the last timed execution before the untimed parity request
        # resets the active graph bucket. Neither arm pays for this inspection.
        result[name]["execution"] = {
            **scheduler.runner.execution_receipt(scheduler.cfg_size),
            "dtype": str(scheduler.dtype),
            "weight_version": core.entry.weight_version,
        }
        response = core.step(case)
        if record:
            result["receipt"] = response["receipt"]
            if response["receipt"]["case_ids"] != list(request.noise_plan.case_ids):
                raise ValueError("Receipt case mismatch")
            response = response["action"]
        if response.shape != (1, request.action_chunk, request.raw_action_dim):
            raise ValueError("Expected one complete action chunk")
        actions[name] = response.detach().cpu().clone()
    if not torch.isfinite(actions["recorded"]).all() or not torch.equal(
        actions["recorded"], actions["unrecorded"]
    ):
        raise ValueError("Recording changed actions or produced nonfinite outputs")
    recorded, plain = result["recorded"], result["unrecorded"]
    if recorded["execution"] != plain["execution"] or any(
        result["receipt"][key] != value for key, value in recorded["execution"].items()
    ):
        raise ValueError("Receipt arms used different execution settings")
    result["throughput_regression"] = 1 - sum(plain["ms"]) / sum(recorded["ms"])
    result["p99_increase"] = recorded["p99_ms"] / plain["p99_ms"] - 1
    return result


def receipt_decision(report):
    """Evaluate recording cost only, independently of closed-loop quality."""
    rounds = report["rounds"]
    pending = []
    if not (report["run_id"] or "").strip():
        pending.append("Missing run ID")
    receipt = rounds[0]["receipt"]
    settings = receipt["settings"]
    if any(
        device.partition(":")[0] != "npu"
        for device in (report["device"], settings["device"])
    ):
        pending.append("Ascend measurements required")
    if settings["mode"] != "policy":
        pending.append("A deployment policy request is required")
    if report["warmup"] < 20 or report["repeats"] < 1000 or len(rounds) < 3:
        pending.append(
            "Need 20 warmups and 1000 requests per arm for at least 3 rounds"
        )
    if any(r["receipt"] != receipt for r in rounds):
        raise ValueError("Deployment receipt changed across paired rounds")
    decisions = {}
    for metric, limit in (("throughput_regression", 0.02), ("p99_increase", 0.03)):
        interval = report["round_bootstrap_95"][metric]
        reasons = pending.copy()
        status = "pending"
        if interval is None:
            reasons.append("No paired interval")
        elif not reasons:
            low, high = interval
            # Compare ratios to avoid rejecting a boundary such as 1.03 - 1.
            if 1 + high <= 1 + limit:
                status = "pass"
            elif 1 + low > 1 + limit:
                status = "fail"
            else:
                reasons.append("Paired interval crosses threshold")
        decisions[metric] = dict(status=status, maximum=limit, reasons=reasons)
    statuses = {item["status"] for item in decisions.values()}
    status = "pass" if statuses == {"pass"} else "pending"
    if "fail" in statuses:
        status = "fail"
    return dict(baseline="unrecorded", status=status, decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("tensors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--precompute-unipc", action="store_true")
    parser.add_argument("--encode-first-frame-only", action="store_true")
    parser.add_argument("--skip-unused-video", action="store_true")
    parser.add_argument(
        "--receipt-ablation",
        action="store_true",
        help="Compare K=1 with and without receipt recording",
    )
    parser.add_argument("--run-id")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--sp", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.rounds) < 1:
        parser.error("Warmup, repeats and rounds must be positive")
    world = int(os.getenv("WORLD_SIZE", "1"))
    if args.tp * args.cp != world or min(args.tp, args.cp) < 1:
        parser.error("Launch exactly TP * CP ranks with torchrun")
    if world > 1 and ":" in args.device:
        parser.error("Use an unindexed device with torchrun")
    requests = requests_for_cases(
        json.loads(args.request.read_text(encoding="utf-8")), load_file(args.tensors)
    )
    if not args.receipt_ablation and not requests["single"].record_receipt:
        parser.error("Candidate validation requires receipts")
    config = EngineConfig.auto(target=args.device)
    config = config.replace(
        device=replace(config.device, params_dtype=torch.bfloat16),
        runtime=replace(
            config.runtime,
            use_cuda_graph=config.runtime.use_cuda_graph and not args.eager,
        ),
        parallel=ParallelConfig(
            dense=DenseParallelConfig(
                tp_size=args.tp, dp_size=args.cp, sequence_parallel=args.sp
            ),
            attention=AttentionParallelConfig(tp_size=args.tp, cp_size=args.cp),
        ),
    )
    policy = Cosmos3PolicyArgs(
        checkpoint_dir=args.checkpoint,
        weight_strict=True,
        encode_video=requests["single"].cond_video_pixels is not None,
        precompute_unipc=args.precompute_unipc,
        encode_first_frame_only=args.encode_first_frame_only,
        skip_unused_video=args.skip_unused_video,
    )
    core = EngineCore(EngineArgs("cosmos3_policy", policy, config))
    try:
        if args.receipt_ablation:
            rounds = [
                benchmark_receipts(
                    core,
                    requests["single"],
                    args.warmup,
                    args.repeats,
                    recorded_first=i % 2 == 0,
                )
                for i in range(args.rounds)
            ]
            metrics = ("throughput_regression", "p99_increase")
        else:
            rounds = [
                benchmark(
                    core, requests, args.warmup, args.repeats, shared_first=i % 2 == 1
                )
                for i in range(args.rounds)
            ]
            metrics = (
                "condition_reduction",
                "throughput_gain",
                "action_max_abs_error",
                "action_rmse",
            )
        profile = probe_device(config.device.target)
        report = {
            "run_id": args.run_id,
            "receipt_ablation": args.receipt_ablation,
            "profile": {"vendor": profile.vendor, "arch": profile.arch},
            "topology": {
                "world_size": world,
                "tp": args.tp,
                "cp": args.cp,
                "sp": args.sp,
            },
            "torch": str(torch.__version__),
            "runtime_versions": runtime_versions(config.device.target),
            "device": str(config.device.target),
            "warmup": args.warmup,
            "repeats": args.repeats,
            "rounds": rounds,
            "medians": {
                key: float(np.median([r[key] for r in rounds])) for key in metrics
            },
            "round_bootstrap_95": {
                key: median_interval([r[key] for r in rounds]) for key in metrics
            },
        }
        if args.receipt_ablation:
            report["recording_overhead"] = receipt_decision(report)
        if world == 1 or dist.get_rank() == 0:
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    finally:
        core.close()


if __name__ == "__main__":
    main()
