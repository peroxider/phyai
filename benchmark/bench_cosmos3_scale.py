"""Measure Cosmos3 scaling across independently launched, complete replicas.

Run one torchrun job per replica. Model collectives stay within each job.
A dedicated trusted TCPStore shares only timing signals, manifests and QC
summaries. Each replica reads a distinct shard on all its ranks in order.
For --fixed-global, split the complete single-replica baseline across jobs.
This reports time and worker hours separately from fixed-per-replica efficiency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import timedelta
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist

from phyai.engine import EngineCore
from phyai.kernel.device import probe_device
from phyai.runtime import runtime_versions

if __package__:
    from .bench_cosmos3_generation import (
        check_execution,
        check_receipt,
        decoded_shape,
        generation_args,
        quality,
    )
    from .bench_cosmos3_offline import checkpoint_digest, inputs, commit
    from .cosmos3_policy.bench_candidates import median_interval
else:
    from bench_cosmos3_generation import (
        check_execution,
        check_receipt,
        decoded_shape,
        generation_args,
        quality,
    )
    from bench_cosmos3_offline import checkpoint_digest, inputs, commit
    from cosmos3_policy.bench_candidates import median_interval


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def workload_manifest(args):
    cases = []
    layouts = []
    for path in args.cases:
        q, _, _, digest = inputs(path)
        plan = q.noise_plan
        cases.append(dict(case_id=plan.case_ids[0], sha256=digest))
        layouts.append(
            dict(
                video_shape=list(q.video_shape),
                fps=q.fps,
                steps=q.num_inference_steps,
                guidance_scale=q.guidance_scale,
                clean_frames=list(q.cond_frame_indexes),
                versions=[
                    plan.weights_version,
                    plan.transform_version,
                    plan.runtime_version,
                ],
                tensors={
                    k: [list(t.shape), str(t.dtype)]
                    for k, t in vars(q).items()
                    if isinstance(t, torch.Tensor)
                },
                prompt_lengths=[int(q.text_mask.sum()), int(q.neg_text_mask.sum())],
            )
        )
    if any(x != layouts[0] for x in layouts):
        raise ValueError(
            "Scaling requires one fixed shape, prompt length, rate and solver"
        )
    profile = probe_device(args.device)
    spec = dict(
        layout=layouts[0],
        count=len(cases),
        checkpoint_sha256=checkpoint_digest(args.checkpoint),
        environment_id=args.environment_id,
        torch=str(torch.__version__),
        runtime_versions=runtime_versions(args.device),
        device=args.device,
        profile={"vendor": profile.vendor, "arch": profile.arch},
        dtype="torch.bfloat16",
        tp=args.tp,
        cp=args.cp,
        cfg=args.cfg,
        sp=args.sp,
        eager=args.eager,
        stream_vae_decode=args.stream_vae_decode,
        batch_vae_decode=args.batch_vae_decode,
        precompute_unipc=args.precompute_unipc,
        warmup=args.warmup,
        rounds=args.rounds,
    )
    return dict(spec=spec, cases=cases)


def manifest(args):
    return dict(
        **workload_manifest(args),
        slots=args.slot_ids,
        fixed_global=getattr(args, "fixed_global", False),
    )


def validate(shards, baseline, run_id):
    spec = shards[0]["spec"]
    fixed = shards[0].get("fixed_global", False)
    if type(fixed) is not bool:
        raise ValueError("Invalid fixed-global mode")
    width = spec["tp"] * spec["cp"] * spec["cfg"]
    slots = set()
    ids = set()
    for shard in shards:
        count = len(shard["cases"])
        expected = dict(spec, count=count) if fixed else spec
        if (
            not count
            or shard.get("fixed_global", False) is not fixed
            or shard["spec"] != expected
            or count != expected["count"]
        ):
            raise ValueError("Replica model, runtime or workload differs")
        if len(shard["slots"]) != width:
            raise ValueError("Provide one placement ID per rank")
        for slot in shard["slots"]:
            if not isinstance(slot, str) or not slot.strip() or slot in slots:
                raise ValueError("Empty or overlapping placement ID")
            slots.add(slot)
        for case in shard["cases"]:
            if case["case_id"] in ids:
                raise ValueError("Duplicate case across the scaling workload")
            ids.add(case["case_id"])
    if len(shards) == 1:
        if fixed:
            raise ValueError("Use --fixed-global only for a multi-replica comparison")
        if baseline is not None:
            raise ValueError("A single replica generates the baseline")
        return
    baseline_count = len(ids) if fixed else spec["count"]
    if (
        not baseline
        or baseline["run_id"] == run_id
        or len(baseline["shards"]) != 1
        or baseline["shards"][0]["spec"] != dict(spec, count=baseline_count)
        or baseline["replica_size"] != width
        or baseline["total_workers"] != width
        or baseline["quality_passed"] is not True
        or baseline.get("global_cases", baseline_count) != baseline_count
        or baseline.get("workload_mode", "per_replica") != "per_replica"
        or any(
            baseline.get(k) != spec.get(k)
            for k in ("device", "profile", "torch", "runtime_versions")
        )
        or len(baseline["windows"]) != spec["rounds"]
    ):
        raise ValueError("Expected a matching single-replica baseline")
    validate(baseline["shards"], None, baseline["run_id"])
    reference = baseline["shards"][0]["cases"]
    if fixed:
        # Placement and order can change, but every original input must run once.
        cases = [case for shard in shards for case in shard["cases"]]
        if sorted(map(encode, cases)) != sorted(map(encode, reference)):
            raise ValueError("Fixed global workload differs from the baseline")
    elif reference != shards[0]["cases"]:
        raise ValueError("First shard differs from the single-replica baseline")
    for window in baseline["windows"]:
        if (
            window["failed"]
            or window["qualified"] != baseline_count
            or not math.isfinite(window["wall_s"])
            or window["wall_s"] <= 0
            or window["qualified_per_s"] != baseline_count / window["wall_s"]
            or window["worker_seconds"] != width * window["wall_s"]
        ):
            raise ValueError("Incomplete or invalid baseline window")


def fixed_work_comparison(windows, baseline):
    """Summarize paired windows only when both runs completed all cases."""
    pairs = []
    for current, reference in zip(windows, baseline["windows"], strict=True):
        pairs.append(
            dict(
                baseline_wall_s=reference["wall_s"],
                wall_s=current["wall_s"],
                baseline_worker_hours=reference["worker_seconds"] / 3600,
                worker_hours=current["worker_seconds"] / 3600,
                speedup=reference["wall_s"] / current["wall_s"],
                worker_hours_ratio=current["worker_seconds"]
                / reference["worker_seconds"],
            )
        )
    summary = {"pairs": pairs}
    for key in ("speedup", "worker_hours_ratio"):
        values = [pair[key] for pair in pairs]
        summary[f"median_{key}"] = float(np.median(values))
        summary[f"{key}_ci95"] = median_interval(values)
    return summary


def summarize(run_id, shards, windows, baseline):
    validate(shards, baseline, run_id)
    spec = shards[0]["spec"]
    width = spec["tp"] * spec["cp"] * spec["cfg"]
    total = width * len(shards)
    if len(windows) != spec["rounds"]:
        raise ValueError("Missing scaling window")
    ids = {case["case_id"] for shard in shards for case in shard["cases"]}
    for window in windows:
        if (
            not math.isfinite(window["wall_s"])
            or window["wall_s"] <= 0
            or len(set(window["failed"])) != len(window["failed"])
            or not set(window["failed"]).issubset(ids)
            or window["qualified"] + len(window["failed"]) != len(ids)
        ):
            raise ValueError("Incomplete scaling window")
        window["qualified_per_s"] = window["qualified"] / window["wall_s"]
        window["worker_seconds"] = total * window["wall_s"]
    result = dict(
        run_id=run_id,
        device=spec.get("device"),
        profile=spec.get("profile"),
        torch=spec.get("torch"),
        runtime_versions=spec.get("runtime_versions"),
        replica_size=width,
        total_workers=total,
        global_cases=len(ids),
        workload_mode="fixed_global"
        if shards[0].get("fixed_global")
        else "per_replica",
        shards=shards,
        windows=windows,
        quality_passed=all(not w["failed"] for w in windows),
    )
    if baseline:
        result.update(
            baseline_run_id=baseline["run_id"],
            baseline_sha256=hashlib.sha256(encode(baseline)).hexdigest(),
        )
        if result["workload_mode"] == "fixed_global":
            result["fixed_global_comparison"] = (
                fixed_work_comparison(windows, baseline)
                if result["quality_passed"]
                else None
            )
            return result
        ratios = [
            w["qualified_per_s"] * b["wall_s"] / (len(shards) * b["qualified"])
            for w, b in zip(windows, baseline["windows"], strict=True)
        ]
        result.update(
            paired_efficiencies=ratios,
            median_efficiency=float(np.median(ratios)),
            efficiency_ci95=median_interval(ratios),
        )
        target = {64: 0.80, 128: 0.75}.get(total) if spec["device"] == "npu" else None
        result["target_efficiency"] = target
        result["efficiency_check"] = "diagnostic"
        if (
            target is not None
            and spec["warmup"] >= 20
            and spec["count"] >= 30
            and spec["rounds"] >= 3
        ):
            low, high = result["efficiency_ci95"]
            if not result["quality_passed"] or high < target:
                result["efficiency_check"] = "failed"
            else:
                result["efficiency_check"] = "met" if low >= target else "inconclusive"
    return result


class Control:
    """Coordinate independent replica jobs without touching the model process group."""

    def __init__(self, args, rank):
        self.width = args.tp * args.cp * args.cfg
        self.size = args.replicas * self.width
        self.index = args.replica_id * self.width + rank
        self.primary = self.index == 0
        if self.size == 1:
            self.store = dist.HashStore()
        else:
            self.store = dist.TCPStore(
                args.control_host,
                args.control_port,
                None,
                self.primary,
                timeout=timedelta(seconds=args.timeout_s),
                wait_for_workers=False,
            )
        self.store.set_timeout(timedelta(seconds=args.timeout_s))
        if self.store.add(f"member/{self.index}", 1) != 1:
            raise ValueError("Duplicate replica rank")
        self.store.set(
            f"job/{self.index}", encode([args.run_id, self.width, self.size])
        )
        if self.primary:
            expected = encode([args.run_id, self.width, self.size])
            if any(self.store.get(f"job/{i}") != expected for i in range(self.size)):
                raise ValueError("Inconsistent run ID or replica topology")

    def register(self, shard, baseline, run_id):
        blob = encode(shard)
        self.store.set(f"digest/{self.index}", hashlib.sha256(blob).digest())
        if self.index % self.width == 0:
            self.store.set(f"shard/{self.index}", blob)
        shards = []
        if self.primary:
            for root in range(0, self.size, self.width):
                raw = self.store.get(f"shard/{root}")
                for i in range(root, root + self.width):
                    if self.store.get(f"digest/{i}") != hashlib.sha256(raw).digest():
                        raise ValueError(
                            "Inconsistent replica inputs across model ranks"
                        )
                shards.append(json.loads(raw))
            validate(shards, baseline, run_id)
            self.store.set("validated", "1")
        self.store.wait(["validated"])
        return shards

    def measure(self, i, fn):
        self.store.set(f"ready/{i}/{self.index}", "1")
        if self.primary:
            self.store.wait([f"ready/{i}/{r}" for r in range(self.size)])
            start = monotonic()
            self.store.set(f"go/{i}", "1")
        self.store.wait([f"go/{i}"])
        failed = fn()
        self.store.set(f"done/{i}/{self.index}", encode(failed))
        if self.primary:
            self.store.wait([f"done/{i}/{r}" for r in range(self.size)])
            elapsed = monotonic() - start
            failures = []
            for root in range(0, self.size, self.width):
                failures.extend(json.loads(self.store.get(f"done/{i}/{root}")))
            return elapsed, failures

    def finish(self):
        if self.primary:
            self.store.set("finished", "1")
        self.store.wait(["finished"])
        self.store.set(f"ack/{self.index}", "1")
        if self.primary:
            self.store.wait([f"ack/{r}" for r in range(self.size)])


def replay(core, args, rank, shard, folder):
    if rank == 0:
        folder.mkdir()
    failed = []
    for i, (path, case) in enumerate(zip(args.cases, shard["cases"], strict=True)):
        q, receipt, reference, digest = inputs(path)
        if case["sha256"] != digest:
            raise ValueError("Case changed after registration")
        result = core.step(q)
        actual = result["receipt"]
        check_receipt(actual, receipt)
        check_execution(actual, q, args)
        if rank == 0:
            shape = decoded_shape(q, core.entry.vae)
            # Share the host copies between quality checks and persistence.
            result["video"] = result["video"].cpu()
            result["latents"] = result["latents"].cpu()
            (qc,) = quality(result, reference, shape)
            if qc["passed"]:
                commit(folder / f"{i}.safetensors", result)
            else:
                failed.append(case["case_id"])
            with (folder / "samples.jsonl").open("ab") as f:
                f.write(
                    encode(
                        dict(
                            case_id=case["case_id"],
                            receipt=result["receipt"],
                            quality=qc,
                        )
                    )
                    + b"\n"
                )
        del result
    torch.get_device_module(core.device).synchronize()
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("cases", type=Path, nargs="+")
    p.add_argument("--run-id", required=True)
    p.add_argument("--environment-id", required=True)
    p.add_argument("--slot-ids", required=True, nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda", "npu"], required=True)
    p.add_argument("--control-host", default="127.0.0.1")
    p.add_argument("--control-port", type=int, default=29650)
    p.add_argument("--baseline", type=Path)
    p.add_argument(
        "--fixed-global",
        action="store_true",
        help="Partition the full baseline case set across replicas",
    )
    for k, v in dict(
        tp=1, cp=1, cfg=1, replicas=1, replica_id=0, warmup=20, rounds=3, timeout_s=1800
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    for k in (
        "sp",
        "eager",
        "stream-vae-decode",
        "batch-vae-decode",
        "precompute-unipc",
    ):
        p.add_argument("--" + k, action="store_true")
    args = p.parse_args()
    if args.fixed_global and args.replicas < 2:
        p.error("--fixed-global requires at least two replicas")
    rank = int(os.getenv("RANK", "0"))
    width = args.tp * args.cp * args.cfg
    if (
        min(
            args.tp,
            args.cp,
            args.cfg,
            args.replicas,
            args.rounds,
            args.warmup,
            args.timeout_s,
        )
        < 1
        or not 0 <= args.replica_id < args.replicas
    ):
        p.error("Invalid topology, timeout or replay count")
    if (
        not args.run_id.strip()
        or not args.environment_id.strip()
        or not 1 <= args.control_port <= 65535
    ):
        p.error("Expected nonempty IDs and a valid dedicated control port")
    if (
        int(os.getenv("WORLD_SIZE", "1")) != width
        or not 0 <= rank < width
        or len(args.slot_ids) != width
    ):
        p.error("Launch one job with TP * CP * CFG ranks and placement IDs per replica")
    control = Control(args, rank)
    baseline = None
    if control.primary and args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    shard = manifest(args)
    shards = control.register(shard, baseline, args.run_id)
    global_cases = sum(len(s["cases"]) for s in shards)
    folder = args.output / f"replica-{args.replica_id}"
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=False)
    core = EngineCore(generation_args(args))
    try:
        for i in range(args.warmup):
            core.step(inputs(args.cases[i % len(args.cases)])[0])
        torch.get_device_module(core.device).synchronize()
        windows = []
        for i in range(args.rounds):
            measured = control.measure(
                i, lambda: replay(core, args, rank, shard, folder / f"window-{i}")
            )
            if control.primary:
                elapsed, failed = measured
                windows.append(
                    dict(
                        wall_s=elapsed,
                        failed=failed,
                        qualified=global_cases - len(failed),
                    )
                )
        control.finish()
        if control.primary:
            report = summarize(args.run_id, shards, windows, baseline)
            with (args.output / "report.json").open("xb") as f:
                f.write(encode(report) + b"\n")
            if not report["quality_passed"]:
                raise SystemExit(1)
    finally:
        core.close()


if __name__ == "__main__":
    main()
