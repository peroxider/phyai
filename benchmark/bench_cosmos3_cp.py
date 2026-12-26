"""Launch paired CP1/CP2 Cosmos3 generation runs on a single host."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .bench_cosmos3_scale import workload_manifest
    from .cosmos3_policy.bench_candidates import median_interval
else:
    from bench_cosmos3_scale import workload_manifest
    from cosmos3_policy.bench_candidates import median_interval


def manifest(args):
    workload = workload_manifest(args)
    workload["spec"]["gen_mlp_chunk_size"] = getattr(args, "gen_mlp_chunk_size", None)
    cases = workload["cases"]
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate CP case")
    workload["spec"]["max_pixel_error"] = args.max_pixel_error
    if args.max_pixel_error is not None:
        for case, path in zip(cases, args.cases, strict=True):
            with (path / "ref.safetensors").open("rb") as source:
                case["reference_sha256"] = hashlib.file_digest(
                    source, "sha256"
                ).hexdigest()
    return workload


def valid_quality(rows, tolerance):
    if len(rows) != 1:
        return False
    row = rows[0]
    pixel = row["max_pixel_error"]
    error = row["relative_l2"]
    return (
        row["passed"] is True
        and row["valid_pixels"] is True
        and row["duplicate_frames"] == []
        and type(error) in (float, int)
        and 0 <= error <= 0.02
        and (
            pixel is None
            if tolerance is None
            else type(pixel) in (float, int) and 0 <= pixel <= tolerance
        )
    )


def collect(folder, workload, cp, repeats):
    """Reduce over every rank, checking the executed layout and paired samples."""
    spec = workload["spec"]
    layout = dict(tp=spec["tp"], cfg=spec["cfg"], sp=spec["sp"], cp=cp)
    world = layout["tp"] * layout["cfg"] * cp
    cases = workload["cases"]
    times = []
    peaks = []
    request_peaks = []
    rotary_sizes = []
    gate_sizes = []
    gather_sizes = []
    limit = spec.get("gen_mlp_chunk_size")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Invalid GEN MLP chunk size")

    # Older manifests predate both projection profiling and the chunk option.
    def matches_limit(record):
        if "gen_mlp_chunk_size" not in spec:
            return record.get("gen_mlp_chunk_size") is None
        value = record.get("gen_mlp_chunk_size", ...)
        return type(value) is type(limit) and value == limit

    fingerprints = []
    for rank in range(world):
        data = json.loads((folder / f"rank-{rank}.json").read_text(encoding="utf-8"))
        if (
            data["world_size"] != world
            or data["rank"] != rank
            or data["torch"] != spec["torch"]
            or data["device"].split(":")[0] != spec["device"]
            or data.get("profile") != spec["profile"]
            or data.get("runtime_versions") != spec.get("runtime_versions")
            or data["warmup"] != spec["warmup"]
            or not matches_limit(data)
            or data["quality_passed"] is not True
            or data["max_pixel_error"] != spec["max_pixel_error"]
            or len(data["rounds"]) != 1
        ):
            raise ValueError(f"Incompatible or failed report for rank {rank}")
        profiles = data["generation_memory"]
        samples = data["rounds"][0]["samples"]
        if len(profiles) != len(cases) or len(samples) != repeats:
            raise ValueError("Incomplete measurement window")
        for profile in profiles:
            peak = profile["peak_increment_bytes"]
            rotary = profile.get("rotary_storage_bytes")
            if type(rotary) is not int or rotary <= 0:
                raise ValueError("Missing GEN rotary storage measurement")
            rotary_sizes.append(rotary)
            if type(profile["forwards"]) is not int or profile["forwards"] < 1:
                raise ValueError("Missing GEN forwards")
            if "gen_mlp_chunk_size" in spec:
                tokens = profile.get("max_local_mlp_tokens")
                gate = profile.get("gate_up_storage_bytes")
                calls = profile.get("gate_up_calls")
                gather = profile.get("cp_gather_output_bytes")
                if (
                    any(type(v) is not int or v <= 0 for v in (tokens, gate, calls))
                    or calls < profile["forwards"]
                    or (limit is not None and tokens > limit)
                    or type(gather) is not int
                    or (gather != 0 if cp == 1 else gather <= 0)
                ):
                    raise ValueError("Invalid GEN projection or CP gather measurement")
                gate_sizes.append(gate)
                gather_sizes.append(gather)
            if spec["device"] != "cpu":
                if type(peak) is not int or peak <= 0:
                    raise ValueError("Missing GEN memory measurement")
                peaks.append(peak)
            elif peak is not None:
                raise ValueError("Unexpected CPU GEN memory")
        for i, sample in enumerate(samples):
            index = i % len(cases)
            receipt = sample["receipt"]
            if (
                sample["case"] != index
                or sample["passed_all_ranks"] != [1]
                or not valid_quality(sample["quality"], spec["max_pixel_error"])
                or receipt["case_ids"] != [cases[index]["case_id"]]
                or receipt["parallel"] != layout
                or not matches_limit(receipt)
                or receipt["graph_bucket"] is not None
                or not receipt["batch_vae_decode"]
                or receipt["stream_vae_decode"] != spec["stream_vae_decode"]
                or receipt["solver"]["precomputed"] != spec["precompute_unipc"]
                or not math.isfinite(sample["ms"])
                or sample["ms"] <= 0
            ):
                raise ValueError(f"Invalid CP{cp} rank {rank} sample {i}")
            memory = sample["allocator_bytes"]
            if spec["device"] != "cpu":
                if (
                    any(
                        type(memory[k]) is not int
                        for k in ("peak", "baseline", "reserved_peak", "above_baseline")
                    )
                    or not 0
                    <= memory["baseline"]
                    < memory["peak"]
                    <= memory["reserved_peak"]
                    or memory["above_baseline"] != memory["peak"] - memory["baseline"]
                ):
                    raise ValueError("Invalid request memory measurement")
                request_peaks.append(memory["above_baseline"])
            elif memory:
                raise ValueError("Unexpected CPU request memory")
            key = [
                receipt[k]
                for k in (
                    "case_ids",
                    "noise",
                    "solver",
                    "declared_versions",
                    "settings",
                    "dtype",
                )
            ]
            key.append(profiles[index]["forwards"])
            if rank == 0:
                times.append(sample["ms"])
                fingerprints.append(key)
            elif times[i] != sample["ms"] or fingerprints[i] != key:
                raise ValueError("Ranks disagree on max-rank latency or workload")
    return dict(
        mean_ms=float(np.mean(times)),
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        max_ms=max(times),
        max_rank_gen_increment_bytes=max(peaks, default=None),
        max_rank_request_increment_bytes=max(request_peaks, default=None),
        max_rank_rotary_storage_bytes=max(rotary_sizes),
        max_rank_gate_up_storage_bytes=max(gate_sizes, default=None),
        max_rank_cp_gather_output_bytes=max(gather_sizes, default=None),
    ), fingerprints


def launch(args, folder, cp, *, profile_gen=True):
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.tp * args.cfg * cp}",
        str(Path(__file__).with_name("bench_cosmos3_generation.py")),
        str(args.checkpoint),
        str(folder),
        *map(str, args.cases),
        "--device",
        args.device,
        "--tp",
        str(args.tp),
        "--cfg",
        str(args.cfg),
        "--cp",
        str(cp),
        "--warmup",
        str(args.warmup),
        "--rounds",
        "1" if profile_gen else str(args.rounds),
        "--repeats",
        str(args.repeats),
    ]
    if getattr(args, "gen_mlp_chunk_size", None) is not None:
        command.extend(["--gen-mlp-chunk-size", str(args.gen_mlp_chunk_size)])
    if profile_gen:
        command.append("--profile-gen")
    for flag in (
        "sp",
        "precompute_unipc",
        "stream_vae_decode",
        "batch_vae_decode",
        "eager",
    ):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    if args.max_pixel_error is not None:
        command.extend(["--max-pixel-error", str(args.max_pixel_error)])
    subprocess.run(command, check=True)


def summary(pairs):
    latency = [p["cp2"]["mean_ms"] / p["cp1"]["mean_ms"] - 1 for p in pairs]
    result = dict(
        latency_increase=float(np.median(latency)),
        latency_increase_95=median_interval(latency),
    )
    for metric in (
        "gen_increment",
        "request_increment",
        "rotary_storage",
        "gate_up_storage",
    ):
        key = f"max_rank_{metric}_bytes"
        values = [(p["cp1"][key], p["cp2"][key]) for p in pairs]
        missing = [v is None for pair in values for v in pair]
        if any(missing) and not all(missing):
            raise ValueError("Partial memory results")
        changes = [] if all(missing) else [1 - b / a for a, b in values]
        name = f"{metric}_reduction"
        result[name] = float(np.median(changes)) if changes else None
        result[name + "_95"] = median_interval(changes) if changes else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda", "npu"])
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gen-mlp-chunk-size", type=int)
    parser.add_argument("--max-pixel-error", type=float)
    for name, default in (
        ("tp", 1),
        ("cfg", 1),
        ("rounds", 3),
        ("warmup", 20),
        ("repeats", 30),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    for name in ("sp", "stream-vae-decode", "precompute-unipc"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if (
        min(args.tp, args.warmup, args.rounds) < 1
        or args.cfg not in (1, 2)
        or (args.gen_mlp_chunk_size is not None and args.gen_mlp_chunk_size < 1)
        or args.repeats < len(args.cases)
        or not args.environment_id.strip()
        or not args.run_id.strip()
        or (args.max_pixel_error is not None and not 0 <= args.max_pixel_error <= 1)
    ):
        parser.error("Provide valid settings and at least one sample per case")
    args.cp = 1
    args.eager = args.batch_vae_decode = True
    workload = manifest(args)
    args.output.mkdir(parents=True, exist_ok=False)
    pairs = []
    reference = None
    for i in range(args.rounds):
        pair = {}
        for cp in (1, 2) if i % 2 == 0 else (2, 1):
            folder = args.output / f"round-{i}-cp{cp}"
            launch(args, folder, cp)
            pair[f"cp{cp}"], fingerprints = collect(folder, workload, cp, args.repeats)
            if reference is not None and reference != fingerprints:
                raise ValueError("Noise or request settings changed across CP runs")
            reference = fingerprints
        pairs.append(pair)
    if manifest(args) != workload:
        raise ValueError("Input files changed during measurement")
    report = dict(
        run_id=args.run_id,
        baseline=workload,
        device=workload["spec"]["device"],
        profile=workload["spec"]["profile"],
        runtime_versions=workload["spec"].get("runtime_versions"),
        repeats=args.repeats,
        max_pixel_error=args.max_pixel_error,
        scope="whole request latency and GEN allocator growth including temporary workspaces",
        pairs=pairs,
        summary=summary(pairs),
    )
    (args.output / "comparison.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
