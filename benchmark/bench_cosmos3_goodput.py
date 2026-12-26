"""Record or compare complete decoded Cosmos3 video throughput on one host."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from phyai.kernel.device import probe_device
from phyai.runtime import runtime_versions

if __package__:
    from .bench_cosmos3_cp import launch, valid_quality
    from .bench_cosmos3_generation import read_case
    from .bench_cosmos3_offline import checkpoint_digest
    from .cosmos3_policy.bench_candidates import median_interval
else:
    from bench_cosmos3_cp import launch, valid_quality
    from bench_cosmos3_generation import read_case
    from bench_cosmos3_offline import checkpoint_digest
    from cosmos3_policy.bench_candidates import median_interval


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(args):
    cases = []
    seen = set()
    for folder in args.cases:
        request, reference, tensors = read_case(folder)
        ids = list(request.noise_plan.case_ids)
        batch, _, frames, _, _ = tensors["video_shape"]
        if (
            len(ids) != batch
            or not batch
            or frames <= 0
            or ids != reference["case_ids"]
            or len(set(ids)) != batch
            or seen.intersection(ids)
        ):
            raise ValueError("Each video needs a unique ID and matching reference")
        seen.update(ids)
        cases.append(
            dict(
                ids=ids,
                frames=frames,
                fps=request.fps,
                files={
                    name: digest(folder / name)
                    for name in (
                        "request.json",
                        "input.safetensors",
                        "ref.json",
                        "ref.safetensors",
                    )
                },
            )
        )
    if len({case["fps"] for case in cases}) != 1:
        raise ValueError("Use one frame rate per frame throughput comparison")
    profile = probe_device(args.device)
    return dict(
        cases=cases,
        checkpoint_sha256=checkpoint_digest(args.checkpoint),
        environment_id=args.environment_id,
        device=args.device,
        profile={"vendor": profile.vendor, "arch": profile.arch},
        torch=str(torch.__version__),
        runtime_versions=runtime_versions(args.device),
        parallel={k: getattr(args, k) for k in ("tp", "cfg", "cp", "sp")},
        warmup=args.warmup,
        rounds=args.rounds,
        max_pixel_error=args.max_pixel_error,
    )


def load_ranks(folder, record):
    """Count each video once per round and charge the slowest rank's time to all devices."""
    spec = record["manifest"]
    options = record["options"]
    mesh = spec["parallel"]
    world = mesh["tp"] * mesh["cfg"] * mesh["cp"]
    cases = spec["cases"]
    frames = sum(c["frames"] * len(c["ids"]) for c in cases)
    if len(record["rank_sha256"]) != world:
        raise ValueError("Incomplete rank manifest")
    fingerprints = []
    rates = []
    for rank in range(world):
        path = folder / f"rank-{rank}.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["rank_sha256"][rank]:
            raise ValueError(f"Rank {rank} report changed")
        data = json.loads(raw)
        if (
            data["rank"] != rank
            or data["world_size"] != world
            or data["device"].split(":")[0] != spec["device"]
            or data.get("profile") != spec.get("profile")
            or data["torch"] != spec["torch"]
            or data.get("runtime_versions") != spec.get("runtime_versions")
            or data["quality_passed"] is not True
            or data["warmup"] != spec["warmup"]
            or data["max_pixel_error"] != spec["max_pixel_error"]
            or len(data["rounds"]) != spec["rounds"]
        ):
            raise ValueError(f"Incompatible rank {rank} report")
        for idx, window in enumerate(data["rounds"]):
            times = []
            for i, (case, sample) in enumerate(
                zip(cases, window["samples"], strict=True)
            ):
                r = sample["receipt"]
                batch = len(case["ids"])
                ms = sample["ms"]
                if (
                    sample["case"] != i
                    or r["case_ids"] != case["ids"]
                    or sample["decoded_frames"] != case["frames"]
                    or sample["passed_all_ranks"] != [1] * batch
                    or len(sample["quality"]) != batch
                    or not all(
                        valid_quality([q], spec["max_pixel_error"])
                        for q in sample["quality"]
                    )
                    or r["parallel"] != mesh
                    or r["dtype"] != "torch.bfloat16"
                    or r["settings"]["fps"] != case["fps"]
                    or r["settings"]["device"].split(":")[0] != spec["device"]
                    or r["solver"]["precomputed"] != options["precompute_unipc"]
                    or r["batch_vae_decode"] != options["batch_vae_decode"]
                    or r["stream_vae_decode"] != options["stream_vae_decode"]
                    or (options["eager"] and r["graph_bucket"] is not None)
                    or type(ms) not in (float, int)
                    or not math.isfinite(ms)
                    or ms <= 0
                ):
                    raise ValueError(f"Invalid sample {i} on rank {rank}, round {idx}")
                times.append(ms)
                solver = dict(r["solver"])
                solver.pop("precomputed")
                key = [
                    solver,
                    r["noise"],
                    r["declared_versions"],
                    r["settings"]["guidance_scale"],
                ]
                if not rank and not idx:
                    fingerprints.append(key)
                elif key != fingerprints[i]:
                    raise ValueError("Request settings or noise changed")
            # Generation already applies a MAX collective to each request latency.
            rate = 1000 * frames / (world * sum(times))
            if not math.isclose(
                rate, window["qualified_frames_per_device_second"], rel_tol=1e-12
            ):
                raise ValueError("Inconsistent qualified frame rate")
            if rank == 0:
                rates.append(dict(ms=times, qualified_frames_per_device_second=rate))
            elif times != rates[idx]["ms"]:
                raise ValueError("Ranks disagree on request latency")
    return rates, fingerprints


def read_baseline(baseline, spec, run_id):
    prior = json.loads((baseline / "run.json").read_text(encoding="utf-8"))
    if prior["manifest"] != spec or prior["run_id"] == run_id:
        raise ValueError(
            "Expected distinct run IDs and identical measurement conditions"
        )
    return prior, load_ranks(baseline, prior)


def compare(record, measured, baseline):
    spec = record["manifest"]
    prior, (before, base_inputs) = baseline
    after, inputs = measured
    if inputs != base_inputs:
        raise ValueError("Noise or sampling semantics differ from baseline")
    metric = "qualified_frames_per_device_second"
    gains = [b[metric] / a[metric] - 1 for a, b in zip(before, after, strict=True)]
    interval = median_interval(gains)
    count = sum(len(case["ids"]) for case in spec["cases"])
    reasons = []
    if spec["device"] != "npu":
        reasons.append("Ascend measurements required")
    if count < 30 or len(gains) < 3 or spec["warmup"] < 20:
        reasons.append(
            "Need 30 distinct videos per round, 3 rounds and 20 warmup requests"
        )
    status = "pending"
    if not reasons:
        if 1 + interval[0] >= 1.15:
            status = "pass"
        elif 1 + interval[1] < 1.15:
            status = "fail"
        else:
            reasons.append("Paired interval crosses threshold")
    return dict(
        baseline_run_id=prior["run_id"],
        run_id=record["run_id"],
        baseline_revision=prior["revision"],
        revision=record["revision"],
        device=spec["device"],
        profile=spec["profile"],
        torch=spec["torch"],
        runtime_versions=spec.get("runtime_versions"),
        baseline_options=prior["options"],
        options=record["options"],
        metric=metric,
        videos_per_round=count,
        baseline=[r[metric] for r in before],
        measured=[r[metric] for r in after],
        paired_gains=gains,
        median_gain=float(np.median(gains)),
        ci95=interval,
        minimum_gain=0.15,
        status=status,
        reasons=reasons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--device", choices=("cpu", "npu", "cuda"), required=True)
    parser.add_argument("--max-pixel-error", type=float)
    for name in ("run-id", "environment-id", "revision"):
        parser.add_argument("--" + name, required=True)
    for name, default in dict(tp=1, cfg=1, cp=1, warmup=20, rounds=3).items():
        parser.add_argument("--" + name, type=int, default=default)
    options = ("eager", "precompute_unipc", "batch_vae_decode", "stream_vae_decode")
    for name in ("sp", *options):
        parser.add_argument("--" + name.replace("_", "-"), action="store_true")
    args = parser.parse_args()
    if (
        min(args.tp, args.cp, args.rounds, args.warmup) < 1
        or args.cfg not in (1, 2)
        or not all(x.strip() for x in (args.run_id, args.environment_id, args.revision))
        or (args.max_pixel_error is not None and not 0 <= args.max_pixel_error <= 1)
    ):
        parser.error(
            "Provide positive sizes, valid identifiers and an optional pixel tolerance in [0,1]"
        )
    args.repeats = len(args.cases)
    spec = manifest(args)
    baseline = (
        read_baseline(args.baseline, spec, args.run_id) if args.baseline else None
    )
    args.output.mkdir(parents=True, exist_ok=False)
    launch(args, args.output, args.cp, profile_gen=False)
    if manifest(args) != spec:
        raise ValueError("Inputs or checkpoint changed during measurement")
    record = dict(
        run_id=args.run_id,
        revision=args.revision,
        manifest=spec,
        options={name: getattr(args, name) for name in options},
        rank_sha256=[
            digest(args.output / f"rank-{i}.json")
            for i in range(args.tp * args.cfg * args.cp)
        ],
    )
    measured = load_ranks(args.output, record)
    rates, _ = measured
    record["rates"] = [r["qualified_frames_per_device_second"] for r in rates]
    (args.output / "run.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if baseline is not None:
        report = compare(record, measured, baseline)
        (args.output / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
