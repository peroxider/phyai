"""Compare local Nano update latency at equal payload sizes on one device.

Run with a Diffusers checkpoint containing transformer/*.safetensors.
Inputs are resident on the CPU by default. --device-source requires room
for a second transformer. Timings include local loading, validation and
cache invalidation, excluding actor transport, publication and inference.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

import torch

from phyai.engine import EngineArgs, EngineCore
from phyai.engine_config import EngineConfig
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
from phyai.models.cosmos3.weights_cosmos3 import update_key
from phyai.runtime import runtime_versions
from phyai.weights import iter_checkpoint_tensors

if __package__:
    from .bench_candidates import measure
else:
    from bench_candidates import measure


def bucketize(items, limit: int):
    """Never split a tensor. A single large tensor may exceed the target."""
    if limit < 1:
        raise ValueError("Bucket size must be positive")
    buckets = []
    current = []
    size = 0
    for name, tensor in items:
        if current and size + tensor.nbytes > limit:
            buckets.append(current)
            current, size = [], 0
        current.append((name, tensor))
        size += tensor.nbytes
    if not current:
        raise ValueError("Empty transformer payload")
    return [*buckets, current]


def apply_update(core, buckets, **validation):
    core.begin_weight_update()
    try:
        for bucket in buckets:
            core.update_weights(bucket)
        return core.finish_weight_update(**validation)
    except BaseException:
        core.abort_weight_update()
        raise


def benchmark(core, items, sizes, warmup, repeats, rounds, hash_content=False):
    device = core.entry.scheduler.device
    layouts = {size: bucketize(items, size) for size in sizes}
    # Establish a reference independently of the requested bucket boundaries.
    reference = apply_update(core, [items], hash_content=True).manifest
    results = {}
    for size, buckets in layouts.items():
        results[size] = {
            "buckets": len(buckets),
            "largest_bucket_bytes": max(sum(t.nbytes for _, t in b) for b in buckets),
            "rounds": [],
        }
    for index in range(rounds):
        for size in sizes if index % 2 == 0 else reversed(sizes):
            buckets = layouts[size]

            def update():
                return apply_update(core, buckets, hash_content=hash_content)

            timing = measure(update, device, warmup, repeats)
            apply_update(
                core,
                buckets,
                expected_shard=replace(reference, version=core.version + 1),
            )
            results[size]["rounds"].append(timing)
    for result in results.values():
        result["median_p95_ms"] = statistics.median(
            r["p95_ms"] for r in result["rounds"]
        )
    baseline = results[sizes[0]]["median_p95_ms"]
    for result in results.values():
        result["p95_reduction_vs_first"] = 1 - result["median_p95_ms"] / baseline
    return {
        "payload_bytes": sum(t.nbytes for _, t in items),
        "tensors": len(items),
        "layout_sha256": reference.layout_sha256,
        "content_sha256": reference.content_sha256,
        "baseline_bucket_bytes": sizes[0],
        "by_target_bytes": results,
        "final_version": core.version,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--device-source", action="store_true")
    parser.add_argument("--hash-content", action="store_true")
    parser.add_argument(
        "--bucket-bytes", nargs="+", type=int, default=[16 << 20, 64 << 20]
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.rounds, *args.bucket_bytes) < 1:
        parser.error("Sizes and iteration counts must be positive")
    if len(set(args.bucket_bytes)) != len(args.bucket_bytes):
        parser.error("Duplicate bucket sizes")
    config = EngineConfig.auto(target=args.device)
    config = config.replace(device=replace(config.device, params_dtype=torch.bfloat16))
    policy = Cosmos3PolicyArgs(checkpoint_dir=args.checkpoint, weight_strict=True)
    core = EngineCore(EngineArgs("cosmos3_policy", policy, config))
    try:
        source = (
            core.entry.scheduler.device if args.device_source else torch.device("cpu")
        )
        items = [
            (name, tensor.to(source))
            for path in sorted((args.checkpoint / "transformer").glob("*.safetensors"))
            for name, tensor in iter_checkpoint_tensors(path)
            if update_key(name) is not None
        ]
        report = benchmark(
            core,
            items,
            args.bucket_bytes,
            args.warmup,
            args.repeats,
            args.rounds,
            args.hash_content,
        )
        profile = probe_device(core.entry.scheduler.device)
        report.update(
            run_id=args.run_id,
            scope="local_receiver",
            profile={"vendor": profile.vendor, "arch": profile.arch},
            device=str(core.entry.scheduler.device),
            source=str(source),
            torch=str(torch.__version__),
            runtime_versions=runtime_versions(core.entry.scheduler.device),
            warmup=args.warmup,
            repeats=args.repeats,
            rounds=args.rounds,
            hash_content=args.hash_content,
        )
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    finally:
        core.close()


if __name__ == "__main__":
    main()
