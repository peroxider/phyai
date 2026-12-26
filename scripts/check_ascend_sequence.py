"""Verify sequence padding, K/V exchange and TP group isolation under torchrun."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

import phyai.parallel as parallel
from phyai.device import bind_device, reject_npu_cpu_fallback
from phyai.kernel.device import probe_device
from phyai.parallel.config import (
    AttentionParallelConfig,
    DenseParallelConfig,
    ParallelConfig,
)
from phyai.parallel.dist import init_dist
from phyai.parallel.sequence import SequenceShard
from phyai.runtime import runtime_versions


def check(device: torch.device, world: int, tp: int) -> dict:
    cp = world // tp
    expected_backend = "hccl" if device.type == "npu" else "gloo"
    if dist.get_backend() != expected_backend:
        raise RuntimeError(f"Expected {expected_backend} for sequence exchange")
    mesh = parallel.init(
        ParallelConfig(
            dense=DenseParallelConfig(tp_size=tp, dp_size=cp),
            attention=AttentionParallelConfig(tp_size=tp, cp_size=cp),
        ),
        device=device,
    )
    rank = mesh.group_rank("attention_cp")
    head = mesh.group_rank("attention_tp")
    lengths = (1, cp * 3, cp * 3 + 1)
    checks = []
    for tokens in lengths:
        # Distinct batch, K/V, and head values expose order and group errors.
        shape = (2, tokens + 3, 2, 4, 8)
        full = torch.arange(torch.Size(shape).numel(), device=device, dtype=torch.int32)
        full = ((full % 127) + 128 * head).view(shape).bfloat16()
        shard = SequenceShard(tokens, rank, cp, "attention_cp")
        local = shard.split(full)
        local[:, shard.width :] += rank
        expected = full.clone()
        expected[:, tokens:] += rank
        actual = shard.gather(local)
        prefix = -full[:, :2]
        k, v = shard.gather_kv(*local.unbind(2), *prefix.unbind(2))
        checks.append(
            actual.device == device
            and actual.dtype == expected.dtype
            and torch.equal(actual, expected)
            and k.is_contiguous()
            and v.is_contiguous()
            and torch.equal(
                torch.stack((k, v), dim=2), torch.cat((prefix, expected), dim=1)
            )
        )
    # All workers must finish the same collectives before any rank reports success.
    passed = torch.tensor(checks, device=device, dtype=torch.int32)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    failed = [n for n, ok in zip(lengths, passed.tolist(), strict=True) if not ok]
    if failed:
        raise RuntimeError(f"Sequence mismatch at lengths {failed}")
    return dict(
        backend=expected_backend,
        ranks=world,
        tp=tp,
        cp=cp,
        lengths=lengths,
        packed_kv=True,
        dtype="torch.bfloat16",
        verified_ranks=world,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--run-id", default=os.getenv("TORCHELASTIC_RUN_ID"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if args.tp < 1 or world % args.tp or world // args.tp < 2:
        parser.error("Use a whole number of TP groups with at least two CP ranks")
    with reject_npu_cpu_fallback(args.device):
        run(args, world)


def run(args, world):
    device = bind_device(args.device)
    owned = init_dist(
        world_size=world, device_type=device.type, device=device, require_launcher=True
    )
    try:
        profile = probe_device(device)
        report = dict(
            run_id=args.run_id,
            device=str(device),
            profile={"vendor": profile.vendor, "arch": profile.arch},
            versions=runtime_versions(device),
            **check(device, world, args.tp),
        )
        if dist.get_rank() == 0:
            data = json.dumps(report, allow_nan=False)
            if args.output:
                args.output.write_text(data + "\n", encoding="utf-8")
            print(data)
    finally:
        try:
            parallel.shutdown()
        finally:
            if owned:
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
