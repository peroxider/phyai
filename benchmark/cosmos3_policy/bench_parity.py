"""Compare B=1 normalized Nano actions and throughput with identical UniPC inputs.

The case directory contains request.json (one shared request, N case IDs) and
input.safetensors (N rows per tensor, including both FP32 initial noises).
Without --native the baseline is PhyAI eager and never qualifies as native.
An external reference directory supplies reference.json and action.safetensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from itertools import cycle
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from safetensors.torch import load_file

from phyai.kernel.device import probe_device

from phyai import EngineArgs, EngineConfig
from phyai.engine import EngineCore
from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
from phyai.models.cosmos3.requests_cosmos3_policy import Cosmos3ActionRequest
from phyai.models.cosmos3.sampler_unipc import resolve_use_karras_sigmas
from phyai.runtime import NoisePlan, runtime_versions
from phyai.utils.profile import NoOpProfiler, get_profiler, set_profiler

if __package__:
    from .bench_candidates import measure, median_interval
else:
    from bench_candidates import measure, median_interval


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class LoopTimer(NoOpProfiler):
    """Measure the actual solver loop separately from throughput samples."""

    loop = "cosmos3.policy_denoise_loop"
    prompt = "cosmos3.prompt_encode"

    def __init__(self, device):
        super().__init__()
        self.backend = torch.get_device_module(device)
        self.cpu = device.type == "cpu"
        self.events = []

    def stamp(self):
        if self.cpu:
            return perf_counter_ns()
        event = self.backend.Event(enable_timing=True)
        event.record()
        return event

    @contextmanager
    def timed(self, name):
        start = self.stamp()
        yield
        self.events.append((name, start, self.stamp()))

    def event_scope(self, name, **kwargs):
        if name in (self.loop, self.prompt):
            return self.timed(name)
        return nullcontext()

    def sample(self):
        self.backend.synchronize()
        if sum(name == self.loop for name, _, _ in self.events) != 1:
            raise RuntimeError("Expected exactly one UniPC loop per request")
        times = {self.loop: 0.0, self.prompt: 0.0}
        for name, start, end in self.events:
            times[name] += (end - start) * 1e-6 if self.cpu else start.elapsed_time(end)
        self.events.clear()
        return times[self.loop], times[self.prompt]


def loop_times(core, cases, warmup, repeats):
    timer = LoopTimer(core.entry.scheduler.device)
    previous = get_profiler()
    stream = cycle(cases)
    samples = []
    try:
        set_profiler(timer)
        for index in range(warmup + repeats):
            core.step(next(stream))
            sample = timer.sample()
            if index >= warmup:
                samples.append(sample)
    finally:
        set_profiler(previous)
    loop, prompt = map(list, zip(*samples, strict=True))
    return dict(
        loop_ms=loop,
        prompt_ms=prompt,
        loop_p50_ms=float(np.median(loop)),
        loop_p95_ms=float(np.percentile(loop, 95)),
        prompt_p50_ms=float(np.median(prompt)),
    )


def read_cases(folder):
    fields = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    raw = fields.pop("noise_plan")
    raw["case_ids"] = tuple(raw["case_ids"])
    plan = NoisePlan(**raw)
    n = len(plan.case_ids)
    if len(set(plan.case_ids)) != n:
        raise ValueError("Parity requires distinct case IDs")
    fields["video_shape"] = tuple(fields["video_shape"])
    if fields.get("cond_frame_indexes") is not None:
        fields["cond_frame_indexes"] = tuple(fields["cond_frame_indexes"])
    inputs = load_file(folder / "input.safetensors")
    required = {
        "text_ids",
        "text_mask",
        "neg_text_ids",
        "neg_text_mask",
        "initial_video_noise",
        "initial_action_noise",
    }
    if set(inputs) - required not in (
        {"cond_video_latents"},
        {"cond_video_pixels"},
    ) or not required.issubset(inputs):
        raise ValueError(
            "Expected prompts, both initial noises and one observation tensor"
        )
    if any(t.ndim == 0 or t.shape[0] != n for t in inputs.values()):
        raise ValueError("Each input tensor needs one row per case")
    cases = []
    for index, case_id in enumerate(plan.case_ids):
        request = Cosmos3ActionRequest(
            **fields,
            **{k: t[index : index + 1] for k, t in inputs.items()},
            noise_plan=replace(plan, case_ids=(case_id,)),
        )
        if (
            request.mode != "policy"
            or request.candidate_count != 1
            or not request.record_receipt
            or request.command is not None
        ):
            raise ValueError("Expected independent, recorded B=1 policy requests")
        cases.append(request)
    return cases


def workload(args, cases):
    checkpoint = args.checkpoint
    parts = ["transformer", "scheduler"]
    if cases[0].cond_video_pixels is not None:
        parts.append("vae")
    files = {
        p.relative_to(checkpoint).as_posix(): digest(p)
        for part in parts
        for p in sorted((checkpoint / part).glob("*"))
        if p.suffix in (".json", ".safetensors", ".bin", ".pt", ".pth")
    }
    if not any(
        name.startswith("transformer/") and not name.endswith(".json") for name in files
    ):
        raise ValueError("No transformer checkpoint weights found")
    return dict(
        case_ids=[case.noise_plan.case_ids[0] for case in cases],
        request_sha256=digest(args.cases / "request.json"),
        inputs_sha256=digest(args.cases / "input.safetensors"),
        checkpoint_files=files,
        dtype="torch.bfloat16",
        device=args.device,
        solver="UniPC",
        flow_shift=args.flow_shift,
        use_karras_sigmas=resolve_use_karras_sigmas(None, checkpoint),
        batch=1,
        replica_size=1,
        output="normalized_action",
        warmup=args.warmup,
        repeats=args.repeats,
        rounds=args.rounds,
        order="cycle from row zero each round, including warmup",
    )


def check_receipt(case, receipt, spec):
    if (
        receipt["case_ids"] != list(case.noise_plan.case_ids)
        or receipt["dtype"] != spec["dtype"]
    ):
        raise ValueError("Case or precision mismatch")
    if receipt["weight_version"] != 0 or receipt["declared_versions"] != {
        "weights": case.noise_plan.weights_version,
        "transform": case.noise_plan.transform_version,
        "runtime": case.noise_plan.runtime_version,
    }:
        raise ValueError("Unexpected checkpoint or transform version")
    settings = receipt["settings"]
    for name in (
        "mode",
        "domain_id",
        "raw_action_dim",
        "guidance_scale",
        "candidate_count",
    ):
        if settings[name] != getattr(case, name):
            raise ValueError(f"Unexpected policy setting {name}")
    frames = [0] if case.cond_frame_indexes is None else list(case.cond_frame_indexes)
    if settings["clean_frames"] != frames:
        raise ValueError("Unexpected conditioning frames")
    solver = receipt["solver"]
    if (
        solver["name"] != spec["solver"]
        or solver["steps"] != case.num_inference_steps
        or any(solver[k] != spec[k] for k in ("flow_shift", "use_karras_sigmas"))
    ):
        raise ValueError("Unexpected UniPC schedule")
    noise = receipt["noise"]
    if noise["algorithm"] != "injected/f32" or noise["seed"] is not None:
        raise ValueError("Benchmark requires injected noise")
    for key, tensor in (
        ("video:0", case.initial_video_noise),
        ("action", case.initial_action_noise),
    ):
        expected = hashlib.sha256(tensor.contiguous().numpy()).hexdigest()
        if noise["streams"][key]["sha256"] != [expected]:
            raise ValueError(f"Injected {key} noise differs from the input")


@torch.inference_mode()
def run_engines(args, cases, spec):
    config = EngineConfig.auto(target=args.device)
    config = config.replace(
        device=replace(config.device, params_dtype=torch.bfloat16),
        runtime=replace(
            config.runtime,
            use_cuda_graph=config.runtime.use_cuda_graph and not args.eager,
        ),
    )
    policy = Cosmos3PolicyArgs(
        checkpoint_dir=args.checkpoint,
        weight_strict=True,
        encode_video=cases[0].cond_video_pixels is not None,
        flow_shift=args.flow_shift,
        precompute_unipc=args.precompute_unipc,
        encode_first_frame_only=args.encode_first_frame_only,
        skip_unused_video=args.skip_unused_video,
        cache_conditions=not args.no_condition_cache,
    )
    core = EngineCore(EngineArgs("cosmos3_policy", policy, config))
    scheduler = core.entry.scheduler
    variants = ("measured",) if args.native else ("baseline", "measured")
    reports = {}
    outputs = {}

    def activate(name):
        runner = scheduler.runner
        runner.invalidate_cache()
        scheduler.unipc_factory.schedules.clear()
        enabled = name == "measured"
        runner.cache_conditions = enabled and policy.cache_conditions
        runner.use_cuda_graph = enabled and config.runtime.use_cuda_graph
        scheduler.unipc_factory.precompute = enabled and policy.precompute_unipc
        scheduler.encode_first_frame_only = enabled and policy.encode_first_frame_only
        core.entry.skip_unused_video = enabled and policy.skip_unused_video

    try:
        if policy.encode_first_frame_only and not all(
            scheduler.can_encode_first_frame(case) for case in cases
        ):
            raise ValueError(
                "First-frame encoding requires full-length pixel inputs with only frame 0 clean"
            )
        for name in variants:
            activate(name)
            actions = []
            receipts = []
            for case in cases:
                response = core.step(case)
                check_receipt(case, response["receipt"], spec)
                receipt = response["receipt"]
                if (
                    bool(receipt["settings"].get("action_only_steps"))
                    != core.entry.skip_unused_video
                ):
                    raise ValueError("Unexpected action-only execution")
                if (
                    receipt["settings"]["device"].split(":")[0]
                    != args.device.split(":")[0]
                    or receipt["parallel"] != dict(tp=1, cfg=1, cp=1, sp=False)
                    or receipt["solver"]["precomputed"]
                    != scheduler.unipc_factory.precompute
                    or (
                        not scheduler.runner.use_cuda_graph
                        and receipt["graph_bucket"] is not None
                    )
                ):
                    raise ValueError(
                        "Execution differs from the B=1 benchmark configuration"
                    )
                pixels = case.cond_video_pixels
                expected_frames = 0 if pixels is None else pixels.shape[2]
                if scheduler.encode_first_frame_only:
                    expected_frames = 1
                if (
                    response["receipt"]["settings"]["vae_encoded_frames"]
                    != expected_frames
                ):
                    raise ValueError("Unexpected number of VAE input frames")
                actions.append(response["action"].detach().float().cpu().clone())
                receipts.append(response["receipt"])
            outputs[name] = torch.cat(actions)
            reports[name] = dict(
                receipts=receipts,
                ms=[],
                denoise=[],
                cache_conditions=scheduler.runner.cache_conditions,
                precompute_unipc=scheduler.unipc_factory.precompute,
                encode_first_frame_only=scheduler.encode_first_frame_only,
                skip_unused_video=core.entry.skip_unused_video,
                graph_requested=scheduler.runner.use_cuda_graph,
                peak_allocated_bytes=[],
            )
        # Share one loaded checkpoint. Reset caches and warm both arms afresh,
        # reversing the order each round to reduce host and device drift.
        for index in range(args.rounds):
            order = variants if index % 2 == 0 else variants[::-1]
            for name in order:
                activate(name)
                stream = cycle(cases)
                timing = measure(
                    lambda: core.step(next(stream)),
                    scheduler.device,
                    args.warmup,
                    args.repeats,
                )
                reports[name]["ms"].append(timing["ms"])
                reports[name]["peak_allocated_bytes"].append(
                    timing["peak_allocated_bytes"]
                )
            if args.measure_denoise:
                for name in order[::-1]:
                    activate(name)
                    reports[name]["denoise"].append(
                        loop_times(core, cases, args.warmup, args.repeats)
                    )
        return {name: (outputs[name], reports[name]) for name in variants}
    finally:
        core.close()


def read_native(folder, spec):
    metadata = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    if metadata["workload"] != spec:
        raise ValueError("Native workload differs from the measured workload")
    if not all(
        isinstance(metadata.get(k), str) and metadata[k].strip()
        for k in ("run_id", "revision")
    ):
        raise ValueError("Missing native run ID or revision")
    path = folder / "action.safetensors"
    if metadata["action_sha256"] != digest(path):
        raise ValueError("Native action file digest mismatch")
    return load_file(path)["action"], metadata


def compare(cases, actual, reference, times, baseline):
    shape = (len(cases), cases[0].action_chunk, cases[0].raw_action_dim)
    if any(
        t.shape != shape or not t.is_floating_point() or not torch.isfinite(t).all()
        for t in (actual, reference)
    ):
        raise ValueError(f"Expected finite normalized actions of shape {shape}")
    error = (actual.double() - reference.double()).square()
    rows = error.mean(dim=(1, 2)).sqrt().tolist()
    rmse = error.mean().sqrt().item()
    times = np.asarray(times)
    baseline = np.asarray(baseline)
    if (
        times.ndim != 2
        or times.shape != baseline.shape
        or not times.size
        or times.dtype.kind not in "iuf"
        or baseline.dtype.kind not in "iuf"
        or any(not np.isfinite(t).all() or np.any(t <= 0) for t in (times, baseline))
    ):
        raise ValueError("Expected matching finite positive latency samples")
    times, baseline = times.astype(float), baseline.astype(float)
    ratios = (baseline.mean(axis=1) / times.mean(axis=1)).tolist()
    p95 = (
        1 - np.percentile(times, 95, axis=1) / np.percentile(baseline, 95, axis=1)
    ).tolist()
    return dict(
        rmse=rmse,
        case_rmse=rows,
        over_tolerance=[
            c.noise_plan.case_ids[0]
            for c, e in zip(cases, rows, strict=True)
            if e > 0.01
        ],
        throughput_ratio=float(np.median(ratios)),
        round_ratios=ratios,
        throughput_ratio_95=median_interval(ratios),
        action_p95_reduction=float(np.median(p95)),
        action_p95_reduction_95=median_interval(p95),
        baseline_chunks_s=(1000 / baseline.mean(axis=1)).tolist(),
        measured_chunks_s=(1000 / times.mean(axis=1)).tolist(),
    )


def loop_samples(report, spec):
    samples = np.asarray([row["loop_ms"] for row in report["denoise"]])
    if (
        samples.shape != (spec["rounds"], spec["repeats"])
        or samples.dtype.kind not in "iuf"
        or not np.isfinite(samples).all()
        or np.any(samples <= 0)
    ):
        raise ValueError("Expected one positive finite loop time per measured request")
    return samples


def assess_denoise(spec, metrics, measured, base, native):
    """Assess the latency alternative of Q2.1, without inferring compute cost."""
    intervals = {
        "throughput_ratio": metrics["throughput_ratio_95"],
        "action_p95_reduction": metrics["action_p95_reduction_95"],
        "loop_p50_reduction": None,
    }
    thresholds = dict(
        throughput_ratio=1.20, action_p95_reduction=0.20, loop_p50_reduction=0.15
    )
    reasons = []
    if not measured["denoise"] or "denoise" not in base:
        reasons.append("Missing paired solver loop samples")
    else:
        actual = loop_samples(measured, spec)
        reference = loop_samples(base, spec)
        decreases = (
            1 - np.median(actual, axis=1) / np.median(reference, axis=1)
        ).tolist()
        interval = median_interval(decreases)
        intervals["loop_p50_reduction"] = interval
        metrics.update(
            loop_p50_reduction=float(np.median(decreases)),
            round_loop_p50_reductions=decreases,
            loop_p50_reduction_95=interval,
        )
    if spec["device"].split(":")[0] != "npu":
        reasons.append("Ascend measurements required")
    if (
        len(spec["case_ids"]) < 100
        or spec["rounds"] < 3
        or spec["warmup"] < 20
        or spec["repeats"] < 1000
    ):
        reasons.append("Need 100 cases, 20 warmups and 3 rounds of 1000 requests")
    status = "pending"
    if metrics["over_tolerance"]:
        status = "fail"
        reasons.append("Per-case action RMSE exceeds 0.01")
    elif not reasons:
        if all(1 + intervals[k][0] >= 1 + limit for k, limit in thresholds.items()):
            status = "pass"
        elif any(1 + intervals[k][1] < 1 + limit for k, limit in thresholds.items()):
            status = "fail"
        else:
            reasons.append("Paired interval crosses a threshold")
    return dict(
        status=status,
        baseline="native" if native else "internal_ablation",
        thresholds=thresholds,
        reasons=reasons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--native", type=Path)
    parser.add_argument(
        "--workload-only",
        action="store_true",
        help="Export the workload specification for the native runner",
    )
    parser.add_argument("--flow-shift", type=float, default=10.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--precompute-unipc", action="store_true")
    parser.add_argument("--encode-first-frame-only", action="store_true")
    parser.add_argument("--skip-unused-video", action="store_true")
    parser.add_argument("--no-condition-cache", action="store_true")
    parser.add_argument(
        "--measure-denoise",
        action="store_true",
        help="Run additional solver-loop timing passes",
    )
    args = parser.parse_args()
    if (
        not args.run_id.strip()
        or min(args.warmup, args.repeats, args.rounds) < 1
        or not np.isfinite(args.flow_shift)
        or args.flow_shift <= 0
    ):
        parser.error(
            "Provide a run ID, positive timing counts and a positive flow shift"
        )
    cases = read_cases(args.cases)
    spec = workload(args, cases)
    if args.workload_only:
        args.output.write_text(
            json.dumps(spec, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return
    if args.native:
        reference, base = read_native(args.native, spec)
        if np.asarray(base["ms"]).shape != (args.rounds, args.repeats):
            raise ValueError("Native latency sample count differs from the workload")
        if base["run_id"] == args.run_id:
            raise ValueError("Use distinct native and PhyAI run IDs")
        if args.measure_denoise and "denoise" in base:
            loop_samples(base, spec)
    results = run_engines(args, cases, spec)
    if not args.native:
        reference, base = results["baseline"]
    actual, measured = results["measured"]
    if workload(args, cases) != spec:
        raise ValueError("Case files or checkpoint changed during the benchmark")
    metrics = compare(cases, actual, reference, measured["ms"], base["ms"])
    denoise = assess_denoise(spec, metrics, measured, base, bool(args.native))
    verdict = "internal_ablation"
    if args.native:
        verdict = "insufficient_evidence"
        if (
            args.device.split(":")[0] == "npu"
            and len(cases) >= 100
            and args.warmup >= 20
            and args.repeats >= 1000
            and args.rounds >= 3
        ):
            lo, hi = metrics["throughput_ratio_95"]
            verdict = (
                "fail"
                if metrics["over_tolerance"] or hi < 0.95
                else "pass"
                if lo >= 0.95
                else "inconclusive"
            )
    profile = probe_device(args.device)
    report = dict(
        run_id=args.run_id,
        profile={"vendor": profile.vendor, "arch": profile.arch},
        torch=str(torch.__version__),
        runtime_versions=runtime_versions(args.device),
        workload=spec,
        baseline="native" if args.native else "phyai_eager",
        verdict=verdict,
        denoise_assessment=denoise,
        metrics=metrics,
        reference=base,
        measured=measured,
    )
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if verdict in ("fail", "inconclusive"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
