"""Compare Nano receiver latency at equal payload sizes on one replica.

Run with a Diffusers checkpoint containing transformer/*.safetensors.
Inputs are resident on the CPU by default. --device-source requires room
for a second transformer. Timings include local loading, validation and
cache invalidation, excluding actor transport, publication and inference.
Launch TP * CP * CFG ranks with torchrun. Each rank reads the full source.
--coordinated includes a bucket readiness vote and full shard verification
on every update. Otherwise verify a separate update after each timed round.
Add --single-vote to --coordinated for independent local buckets.
Samples use the slowest rank per step, excluding the start barrier.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch

from phyai.engine import EngineArgs, EngineCore
from phyai.engine_config import (
    AttentionParallelConfig,
    DenseParallelConfig,
    EngineConfig,
    OuterParallelConfig,
    ParallelConfig,
)
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.main_cosmos3_policy import (
    Cosmos3PolicyArgs,
    restore_cosmos3_weights,
)
from phyai.models.cosmos3.parallel_cosmos3 import replica_agreement
from phyai.models.cosmos3.weights_cosmos3 import (
    Cosmos3ShardManifest,
    content_sha256,
    update_key,
)
from phyai.parallel import all_gather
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
    ready = (
        replica_agreement(core.entry.scheduler.device, "benchmark bucket loading")
        if "expected_shards" in validation
        else nullcontext()
    )
    try:
        with ready:
            core.begin_weight_update()
            for bucket in buckets:
                core.update_weights(bucket)
        return core.finish_weight_update(**validation)
    except BaseException:
        core.abort_weight_update()
        raise


def gather_reference(reference: Cosmos3ShardManifest, device):
    """Exchange fixed-size packed shard digests on the replica device."""
    if reference.world_size == 1:
        return (reference,)
    raw = bytes.fromhex(reference.layout_sha256 + reference.content_sha256)
    local = torch.tensor([list(raw)], dtype=torch.int32, device=device)
    rows = all_gather(local, group="world", dim=0).tolist()
    return tuple(
        replace(
            reference,
            rank=i,
            layout_sha256=bytes(row[:32]).hex(),
            content_sha256=bytes(row[32:]).hex(),
        )
        for i, row in enumerate(rows)
    )


def benchmark(
    core,
    items,
    sizes,
    warmup,
    repeats,
    rounds,
    hash_content=False,
    *,
    coordinated=False,
    batch_finite_checks=False,
    single_vote=False,
):
    device = core.entry.scheduler.device
    layouts = {size: bucketize(items, size) for size in sizes}
    # Establish a reference independently of the requested bucket boundaries.
    with replica_agreement(device, "benchmark reference") as metadata:
        reference = apply_update(core, [items], hash_content=True).manifest
        metadata.update(
            version=reference.version,
            sizes=sizes,
            warmup=warmup,
            repeats=repeats,
            rounds=rounds,
            coordinated=coordinated,
            hash_content=hash_content,
            batch_finite_checks=batch_finite_checks,
            single_vote=single_vote,
        )
        if single_vote and not coordinated:
            raise ValueError("Single-vote restore requires coordinated updates")
    shards = gather_reference(reference, device)

    def verified_update(buckets):
        expected = tuple(replace(m, version=core.version + 1) for m in shards)
        restore = restore_cosmos3_weights if single_vote else apply_update
        return restore(
            core,
            buckets,
            expected_shards=expected,
            batch_finite_checks=batch_finite_checks,
        )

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
                if coordinated:
                    return verified_update(buckets)
                return apply_update(
                    core,
                    buckets,
                    hash_content=hash_content,
                    batch_finite_checks=batch_finite_checks,
                )

            timing = measure(update, device, warmup, repeats, align_steps=True)
            timing["last_timed_version"] = core.version
            if not coordinated:
                verified_update(buckets)
            timing["verified_version"] = core.version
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
        "reference_shards": [asdict(m) for m in shards],
        "coordinated": coordinated,
        "single_vote": single_vote,
        "batch_finite_checks": batch_finite_checks,
        "sample_reduction": "max_across_ranks",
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
    parser.add_argument("--coordinated", action="store_true")
    parser.add_argument("--single-vote", action="store_true")
    parser.add_argument(
        "--batch-finite-checks",
        action="store_true",
        help="Group small same-dtype tensors for finite checks",
    )
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--cfg", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sp", action="store_true")
    parser.add_argument(
        "--bucket-bytes", nargs="+", type=int, default=[16 << 20, 64 << 20]
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.single_vote and not args.coordinated:
        parser.error("--single-vote requires --coordinated")
    world = int(os.getenv("WORLD_SIZE", "1"))
    if min(args.tp, args.cp) < 1 or args.tp * args.cp * args.cfg != world:
        parser.error("Launch exactly TP * CP * CFG ranks with torchrun")
    if world > 1 and ":" in args.device:
        parser.error("Use an unindexed device with torchrun")
    if args.sp and args.tp == 1:
        parser.error("SP requires TP > 1")
    if not args.run_id.strip():
        parser.error("A nonempty run ID is required")
    if min(args.warmup, args.repeats, args.rounds, *args.bucket_bytes) < 1:
        parser.error("Sizes and iteration counts must be positive")
    if len(set(args.bucket_bytes)) != len(args.bucket_bytes):
        parser.error("Duplicate bucket sizes")
    config = EngineConfig.auto(target=args.device)
    config = config.replace(
        device=replace(config.device, params_dtype=torch.bfloat16),
        parallel=ParallelConfig(
            outer=OuterParallelConfig(cfg_size=args.cfg),
            dense=DenseParallelConfig(
                tp_size=args.tp, dp_size=args.cp, sequence_parallel=args.sp
            ),
            attention=AttentionParallelConfig(tp_size=args.tp, cp_size=args.cp),
        ),
    )
    policy = Cosmos3PolicyArgs(checkpoint_dir=args.checkpoint, weight_strict=True)
    core = EngineCore(EngineArgs("cosmos3_policy", policy, config))
    try:
        source = (
            core.entry.scheduler.device if args.device_source else torch.device("cpu")
        )
        topology = dict(
            world_size=world, tp=args.tp, cp=args.cp, cfg=args.cfg, sp=args.sp
        )
        with replica_agreement(
            core.entry.scheduler.device, "benchmark source"
        ) as metadata:
            items = [
                (name, tensor.to(source))
                for path in sorted(
                    (args.checkpoint / "transformer").glob("*.safetensors")
                )
                for name, tensor in iter_checkpoint_tensors(path)
                if update_key(name) is not None
            ]
            metadata.update(
                run_id=args.run_id,
                topology=topology,
                source=source.type,
                payload_sha256=content_sha256(dict(items)),
                names=[name for name, _ in items],
            )
        report = benchmark(
            core,
            items,
            args.bucket_bytes,
            args.warmup,
            args.repeats,
            args.rounds,
            args.hash_content,
            coordinated=args.coordinated,
            batch_finite_checks=args.batch_finite_checks,
            single_vote=args.single_vote,
        )
        if int(os.getenv("RANK", "0")) != 0:
            return
        profile = probe_device(core.entry.scheduler.device)
        report.update(
            run_id=args.run_id,
            scope="local_receiver" if world == 1 else "replica_receiver",
            topology=topology,
            payload_sha256=metadata["payload_sha256"],
            profile={"vendor": profile.vendor, "arch": profile.arch},
            device=str(core.entry.scheduler.device),
            source=str(source),
            torch=str(torch.__version__),
            runtime_versions=runtime_versions(core.entry.scheduler.device),
            warmup=args.warmup,
            repeats=args.repeats,
            rounds=args.rounds,
            hash_content=args.hash_content or args.coordinated,
        )
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    finally:
        core.close()


if __name__ == "__main__":
    main()
