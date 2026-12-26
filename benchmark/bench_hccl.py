"""Run with torchrun --standalone --nproc-per-node=2 benchmark/bench_hccl.py.

Repeat with eight ranks. Payload is the full tensor before scatter or after
gather. Native calls allocate or clone their result like PhyAI does. For
all_reduce the in-place native timing is also reported for context, but the
verdict compares like-for-like out-of-place calls.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

import phyai.parallel as parallel
from phyai.device import bind_device, get_device_backend, reject_npu_cpu_fallback
from phyai.kernel.device import probe_device
from phyai.parallel.dist import init_dist
from phyai.runtime import runtime_versions


def measure(call, device: torch.device, iterations: int) -> float:
    module = get_device_backend(device).module
    for _ in range(20):
        call()
    module.synchronize()
    dist.barrier()
    module.synchronize()
    start = perf_counter()
    for _ in range(iterations):
        call()
    module.synchronize()
    elapsed = torch.tensor([perf_counter() - start], device=device, dtype=torch.float32)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item() / iterations


def benchmark(
    op: str, mib: int, device: torch.device, iterations: int = 100, rounds: int = 3
) -> dict:
    world = dist.get_world_size()
    rank = dist.get_rank()
    count = mib * 1024 * 1024 // 4
    if count <= 0 or count % world or min(iterations, rounds) < 1:
        raise ValueError(
            "Use positive sizes and counts with an evenly divisible payload"
        )
    x = torch.full(
        (count // world if op == "all_gather" else count,),
        rank + 1,
        dtype=torch.float32,
        device=device,
    )
    if op == "all_reduce":
        inplace_x = x.clone()

        def native():
            out = x.clone()
            dist.all_reduce(out)
            return out

        def native_inplace():
            dist.all_reduce(inplace_x)
            return inplace_x

    elif op == "all_gather":

        def native():
            out = x.new_empty(count)
            dist.all_gather_into_tensor(out, x)
            return out

    elif op == "reduce_scatter":

        def native():
            out = x.new_empty(count // world)
            dist.reduce_scatter_tensor(out, x)
            return out

    else:
        raise ValueError(op)

    collective = getattr(parallel, op)

    def engine():
        return collective(x, group="world")

    # Vary every payload so stale buffers cannot pass. Validate outside timing
    # and agree on all ranks before any process exits the collective sequence.
    checks = []
    for step in range(iterations):
        x.fill_(rank + 1 + step)
        if op == "reduce_scatter":
            for i, part in enumerate(x.chunk(world)):
                part.add_(i)
        actual = engine()
        expected = native()
        if (
            actual.device != device
            or actual.dtype != x.dtype
            or actual.shape != expected.shape
        ):
            valid = x.new_zeros((), dtype=torch.bool)
        else:
            if op == "all_gather":
                valid = torch.stack(
                    [
                        part.eq(i + 1 + step).all()
                        for i, part in enumerate(expected.chunk(world))
                    ]
                ).all()
            else:
                total = world * (world + 1) // 2 + world * step
                valid = expected.eq(
                    total + (rank * world if op == "reduce_scatter" else 0)
                ).all()
            valid = valid & actual.eq(expected).all()
        checks.append(valid)
        del actual, expected
    flags = torch.stack(checks).int()
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if not flags.all().item():
        failed = [i for i, ok in enumerate(flags.tolist()) if not ok]
        raise RuntimeError(
            f"{op} failed correctness at {mib} MiB in iterations {failed}"
        )
    samples = []
    for index in range(rounds):
        if op == "all_reduce":
            inplace_x.fill_(rank + 1)
            inplace_s = measure(native_inplace, device, iterations)
        else:
            inplace_s = None
        if index % 2:
            engine_s = measure(engine, device, iterations)
            native_s = measure(native, device, iterations)
        else:
            native_s = measure(native, device, iterations)
            engine_s = measure(engine, device, iterations)
        sample = dict(
            native_first=index % 2 == 0,
            native_mib_s=mib / native_s,
            phyai_mib_s=mib / engine_s,
            ratio=native_s / engine_s,
        )
        if inplace_s is not None:
            sample["native_inplace_mib_s"] = mib / inplace_s
            sample["ratio_to_inplace_native"] = inplace_s / engine_s
        samples.append(sample)
    ratios = [s["ratio"] for s in samples]
    ratio = median(ratios)
    eligible = (
        device.type == "npu"
        and dist.get_backend() == "hccl"
        and world in (2, 8)
        and mib in (1, 32, 256)
        and iterations >= 100
        and rounds >= 3
    )
    interval = None
    if rounds >= 3:
        rng = np.random.default_rng(0)
        interval = np.percentile(
            np.median(rng.choice(ratios, size=(10000, rounds)), axis=1), [2.5, 97.5]
        ).tolist()
    verdict = "smoke"
    if eligible:
        verdict = (
            "pass"
            if interval[0] >= 0.90
            else "fail"
            if interval[1] < 0.90
            else "inconclusive"
        )
    result = dict(
        op=op,
        ranks=world,
        mib=mib,
        iterations=iterations,
        backend=str(dist.get_backend()),
        warmup=20,
        verified_iterations=len(checks),
        rounds=samples,
        native_mib_s=median(s["native_mib_s"] for s in samples),
        phyai_mib_s=median(s["phyai_mib_s"] for s in samples),
        ratio=ratio,
        ratio_round_bootstrap_95=interval,
        verdict=verdict,
        passed={"pass": True, "fail": False}.get(verdict),
    )
    if op == "all_reduce":
        result["native_inplace_mib_s"] = median(
            s["native_inplace_mib_s"] for s in samples
        )
        result["ratio_to_inplace_native"] = median(
            s["ratio_to_inplace_native"] for s in samples
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Gloo correctness only, no HCCL verdict",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="paired measurement rounds per size (default: 5)",
    )
    parser.add_argument("--run-id", default=os.getenv("TORCHELASTIC_RUN_ID"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if world not in (2, 8):
        raise ValueError("HCCL acceptance requires two or eight ranks")
    target = "cpu" if args.cpu_smoke else "npu"
    with reject_npu_cpu_fallback(target):
        run(args, world, bind_device(target))


def run(args, world, device):
    owned = init_dist(
        world_size=world, device_type=device.type, device=device, require_launcher=True
    )
    try:
        expected = "gloo" if args.cpu_smoke else "hccl"
        if dist.get_backend() != expected:
            raise RuntimeError(f"{expected} process group required")
        parallel.init(parallel.ParallelConfig(), device=device)
        profile = probe_device(device)
        versions = runtime_versions(device)
        rows = []
        for op in ("all_reduce", "all_gather", "reduce_scatter"):
            for mib in (1,) if args.cpu_smoke else (1, 32, 256):
                row = benchmark(
                    op,
                    mib,
                    device,
                    iterations=3 if args.cpu_smoke else 100,
                    rounds=3 if args.cpu_smoke else args.rounds,
                )
                row["run_id"] = args.run_id
                row["device"] = str(device)
                row["profile"] = {"vendor": profile.vendor, "arch": profile.arch}
                row["torch"] = str(torch.__version__)
                row["runtime_versions"] = dict(versions)
                rows.append(row)
                if dist.get_rank() == 0:
                    print(json.dumps(row, allow_nan=False), flush=True)
        if args.output and dist.get_rank() == 0:
            args.output.write_text(
                json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        if not args.cpu_smoke and not all(row["passed"] for row in rows):
            raise SystemExit(1)
    finally:
        try:
            parallel.shutdown()
        finally:
            if owned:
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
