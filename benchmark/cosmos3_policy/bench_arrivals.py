"""Compare static, pooled and batched Nano requests under a fixed arrival trace.

Use one bench_parity.py input directory and one JSON array of {case_id, at_ms}
events. Each case appears once per replay. A supplied native action reference
must match the parity workload. Otherwise a serial B=1 run checks consistency.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from time import monotonic, sleep

import numpy as np
import torch

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import EngineConfig
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
from phyai.runtime import runtime_versions
from phyai.server.deployment import DeploymentConfig
from phyai.server.scheduling import SchedulingConfig
from phyai.server.worker_supervisor import WorkerSupervisorConfig

if __package__:
    from .bench_candidates import scheduling_decision, scheduling_gains
    from .bench_parity import check_receipt, digest, read_cases, read_native, workload
else:
    from bench_candidates import scheduling_decision, scheduling_gains
    from bench_parity import check_receipt, digest, read_cases, read_native, workload


def read_trace(path, ids):
    raw = json.loads(path.read_text(encoding="utf-8"))
    order = {cid: i for i, cid in enumerate(ids)}
    if not isinstance(raw, list) or not raw or len(raw) != len(ids):
        raise ValueError("Expected one event per case")
    events = []
    seen = set()
    last = 0.0
    for event in raw:
        cid, ms = event["case_id"], event["at_ms"]
        if cid not in order or cid in seen:
            raise ValueError("Repeated or unknown arrival case")
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < last:
            raise ValueError("Arrival times must be finite, nonnegative and sorted")
        last = ms
        seen.add(cid)
        events.append((order[cid], ms / 1000))
    return events


def serial_reference(engine, cases, spec):
    actions = []
    for case in cases:
        result = engine.submit(case, replica_id=0).result()
        check_receipt(case, result["receipt"], spec)
        actions.append(result["action"].detach().float().cpu().clone())
    return torch.cat(actions)


def validate_reference(reference, cases):
    expected = (len(cases), cases[0].action_chunk, cases[0].raw_action_dim)
    if (
        reference.shape != expected
        or not reference.is_floating_point()
        or not torch.isfinite(reference).all()
    ):
        raise ValueError(f"Expected finite normalized actions of shape {expected}")


def replay(engine, mode, args, spec, events, reference, path):
    # Keep offered arrival times independent of the speed of validation and storage.
    ready = SimpleQueue()

    def complete(index, target, due, submitted, future):
        ready.put((index, target, due, submitted, monotonic(), future))

    def produce(cases, epoch):
        try:
            for n, (i, offset) in enumerate(events):
                due = epoch + offset
                delay = due - monotonic()
                if delay > 0:
                    sleep(delay)
                target = n % args.replicas if mode == "static" else None
                submitted = monotonic()
                engine.submit(cases[i], replica_id=target).add_done_callback(
                    partial(complete, i, target, due, submitted)
                )
        finally:
            ready.put(None)

    start = monotonic()
    cases = read_cases(args.cases)
    if (
        digest(args.cases / "request.json") != spec["request_sha256"]
        or digest(args.cases / "input.safetensors") != spec["inputs_sha256"]
    ):
        raise ValueError("Arrival workload changed")
    statuses = Counter()
    sizes = Counter()
    service = []
    seen = set()
    with (
        path.open("x", encoding="utf-8") as writer,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        epoch = monotonic()
        producer = pool.submit(produce, cases, epoch)
        while len(seen) < len(events):
            message = ready.get()
            if message is None:
                producer.result()
                continue
            i, target_replica, due, submitted, finished, future = message
            if i in seen:
                raise RuntimeError("Duplicate completion")
            seen.add(i)
            case = cases[i]
            row = dict(
                case_id=case.noise_plan.case_ids[0],
                arrival_ms=(due - epoch) * 1000,
                submit_lag_ms=(submitted - due) * 1000,
                elapsed_ms=(finished - due) * 1000,
            )
            dispatch = getattr(future, "dispatch", None)
            if dispatch is not None:
                row.update(asdict(dispatch))
            try:
                result = future.result()
            except Exception as exc:
                row["status"] = type(exc).__name__
            else:
                if dispatch is None or not 1 <= dispatch.batch_size <= (
                    args.batch if mode == "batched" else 1
                ):
                    raise ValueError("Unexpected scheduler assignment")
                if target_replica is not None and dispatch.replica_id != target_replica:
                    raise ValueError("Static assignment changed during replay")
                receipt = result["receipt"]
                check_receipt(case, receipt, spec)
                if (
                    receipt["settings"]["device"].split(":")[0] != args.device
                    or receipt["solver"]["precomputed"] != args.precompute_unipc
                    or receipt["parallel"] != dict(tp=1, cp=1, sp=False, cfg=1)
                ):
                    raise ValueError(
                        "Actual execution differs from the arrival configuration"
                    )
                action = result["action"].detach().cpu().double()
                target = reference[i : i + 1].double()
                if action.shape != target.shape:
                    raise ValueError("Unexpected action shape")
                error = (action - target).square().mean().sqrt().item()
                row.update(
                    receipt=result["receipt"],
                    rmse=error if math.isfinite(error) else None,
                    status="ok" if error <= 0.01 else "invalid_action",
                )
                if row["status"] == "ok":
                    row["action"] = action[0].tolist()
                sizes[row["batch_size"]] += 1
                service.append(row["elapsed_ms"])
            statuses[row["status"]] += 1
            writer.write(json.dumps(row, allow_nan=False) + "\n")
        producer.result()
    elapsed = monotonic() - start
    return dict(
        elapsed_s=elapsed,
        qualified_per_worker_s=statuses["ok"] / (args.replicas * elapsed),
        statuses=dict(statuses),
        unqualified=statuses["invalid_action"],
        rows_by_batch_size=dict(sizes),
        p50_ms=float(np.median(service)) if service else None,
        p95_ms=float(np.percentile(service, 95)) if service else None,
        max_ms=max(service, default=None),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "cases", "trace", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda", "npu"], required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--native", type=Path)
    p.add_argument("--flow-shift", type=float, default=10.0)
    p.add_argument("--wait-ms", type=float, default=2.0)
    p.add_argument("--prefer-full-batches", action="store_true")
    p.add_argument("--precompute-unipc", action="store_true")
    for key, default in dict(
        replicas=2, batch=4, warmup=20, rounds=3, max_pending=128, inline_cpu_bytes=0
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    args = p.parse_args()
    if (
        min(args.replicas, args.batch) < 2
        or min(args.warmup, args.rounds) < 1
        or args.max_pending < args.batch
    ):
        p.error(
            "Use at least two replicas, batch >= 2, enough queue slots and positive run lengths"
        )
    if not math.isfinite(args.flow_shift) or args.flow_shift <= 0:
        p.error("Expected a finite positive flow shift")
    if not args.run_id.strip() or not math.isfinite(args.wait_ms) or args.wait_ms < 0:
        p.error("Use a run ID and nonnegative finite wait")
    cases = read_cases(args.cases)
    args.repeats = len(cases)
    spec = workload(args, cases)
    trace_sha256 = digest(args.trace)
    events = read_trace(args.trace, spec["case_ids"])
    reference = None
    source = dict(kind="internal_serial")
    if args.native:
        reference, meta = read_native(args.native, spec)
        source = dict(
            kind="native",
            run_id=meta["run_id"],
            revision=meta["revision"],
            sha256=meta["action_sha256"],
        )
        validate_reference(reference, cases)
    config = EngineConfig.auto(target=args.device)
    config = config.replace(device=replace(config.device, params_dtype=torch.bfloat16))
    plugin = Cosmos3PolicyArgs(
        checkpoint_dir=args.checkpoint,
        weight_strict=True,
        flow_shift=args.flow_shift,
        encode_video=cases[0].cond_video_pixels is not None,
        precompute_unipc=args.precompute_unipc,
    )
    model = EngineArgs("cosmos3_policy", plugin, config)
    deploy = DeploymentConfig.local(
        replica_count=args.replicas,
        isolate_replicas=True,
        process_config=WorkerSupervisorConfig(inline_cpu_bytes=args.inline_cpu_bytes),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    if reference is None:
        with Engine(model, deployment=deploy, scheduling=SchedulingConfig()) as engine:
            reference = serial_reference(engine, cases, spec)
        validate_reference(reference, cases)
    modes = ["static", "pooled", "batched"]
    windows = []
    for i in range(args.rounds):
        window = {}
        j = i % len(modes)
        for mode in modes[j:] + modes[:j]:
            batching = mode == "batched"
            scheduling = SchedulingConfig(
                max_batch_size=args.batch if batching else 1,
                batch_wait_s=args.wait_ms / 1000 if batching else 0,
                prefer_full_batches=batching and args.prefer_full_batches,
                max_pending=args.max_pending,
            )
            cycle = monotonic()
            with Engine(model, deployment=deploy, scheduling=scheduling) as engine:
                ready = monotonic()
                for k in range(0, args.warmup, args.max_pending):
                    warm = [
                        engine.submit(
                            cases[n % len(cases)],
                            replica_id=n % args.replicas if mode == "static" else None,
                        )
                        for n in range(k, min(k + args.max_pending, args.warmup))
                    ]
                    for f in warm:
                        f.result()
                window[mode] = replay(
                    engine,
                    mode,
                    args,
                    spec,
                    events,
                    reference,
                    args.output / f"{i}-{mode}.jsonl",
                )
            elapsed = monotonic() - cycle
            window[mode].update(
                load_s=ready - cycle,
                cycle_s=elapsed,
                cycle_qualified_per_worker_s=window[mode]["statuses"].get("ok", 0)
                / (elapsed * args.replicas),
            )
        windows.append(window)
    if workload(args, cases) != spec or digest(args.trace) != trace_sha256:
        raise ValueError("Arrival inputs, trace or checkpoint changed during replay")
    metric = "cycle_qualified_per_worker_s"
    pairs = scheduling_gains(windows, metric)
    reasons = []
    if source["kind"] != "native":
        reasons.append("Internal serial reference only")
    if len({offset for _, offset in events}) < 2:
        reasons.append("All requests arrived at the same time")
    profile = probe_device(args.device)
    report = dict(
        run_id=args.run_id,
        profile={"vendor": profile.vendor, "arch": profile.arch},
        torch=str(torch.__version__),
        runtime_versions=runtime_versions(args.device),
        reference=source,
        reference_workload=spec,
        trace_sha256=trace_sha256,
        config={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        windows=windows,
        comparison=scheduling_gains(windows, "qualified_per_worker_s"),
        cycle_comparison=pairs,
        scheduling=scheduling_decision(
            args,
            windows,
            pairs,
            metric=metric,
            workload="arrival_trace",
            threshold=0.20,
            count=len(events),
            minimum_cases=1000,
            reasons=reasons,
        ),
    )
    (args.output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
