"""Measure Nano service deadlines on two local replicas with fixed-rate arrivals.

Use the same input files as bench_candidates.py. Supply the real period and
absolute budget in milliseconds. The clock starts at each scheduled arrival,
including client dispatch lag. This does not measure physical action latency.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from time import monotonic, sleep

import numpy as np
import torch
from safetensors.torch import load_file

from phyai import DeploymentConfig, Engine, EngineArgs, EngineConfig, SchedulingConfig
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
from phyai.runtime import runtime_versions
from phyai.server.scheduling import InsufficientBudgetError
from phyai.server.worker_supervisor import WorkerSupervisorConfig

if __package__:
    from .bench_candidates import median_interval, requests_for_cases
else:
    from bench_candidates import median_interval, requests_for_cases


def summarize(rows, *, deadline):
    counts = Counter(row["status"] for row in rows)
    responses = [row for row in rows if row["status"] in ("ok", "late")]

    def percentiles(key):
        values = [row.get(key) for row in responses]
        complete = bool(values) and None not in values
        return {
            f"p{p}": float(np.percentile(values, p)) if complete else None
            for p in (50, 95, 99)
        }

    return {
        "requests": len(rows),
        "status": dict(counts),
        "miss_rate": (len(rows) - counts["ok"]) / len(rows) if deadline else None,
        # Discarded work has no observed successful response latency.
        "response_ms": percentiles("ms"),
        "phases_ms": {
            key: percentiles(key)
            for key in (
                "dispatch_lag_ms",
                "admission_ms",
                "queue_ms",
                "assignment_to_start_ms",
                "start_to_response_ms",
            )
        },
        "samples": sorted(rows, key=lambda row: row["index"]),
    }


def arrival(request, kind, round_index, index):
    # Pair the same online noise across baseline and mixed service, without
    # accepting a response from a different arrival or offline workload.
    plan = request.noise_plan
    ids = tuple(f"{kind}/{round_index}/{index}/{case}" for case in plan.case_ids)
    return replace(request, noise_plan=replace(plan, case_ids=ids))


def run_load(
    engine,
    online,
    offline,
    count,
    period,
    budget,
    *,
    round_index=0,
    shared=False,
    min_execution_s=0.0,
):
    events = SimpleQueue()

    def complete(kind, index, due, submitted, request, future):
        finished = monotonic()
        status = "ok"
        dispatch = getattr(future, "dispatch", None)
        assigned = getattr(dispatch, "assigned_at", None)
        started = getattr(future, "started_at", None)
        expected = request.noise_plan
        fingerprints = None
        try:
            result = future.result()
            receipt = result["receipt"]
            if (
                dispatch is None
                or dispatch.batch_size != 1
                or (
                    not shared and dispatch.replica_id != (0 if kind == "online" else 1)
                )
            ):
                status = "wrong_dispatch"
            elif result["action"].shape != (
                len(expected.case_ids),
                request.action_chunk,
                request.raw_action_dim,
            ):
                status = "wrong_shape"
            elif not torch.isfinite(result["action"]).all().item():
                status = "nonfinite"
            elif receipt["case_ids"] != list(expected.case_ids):
                status = "wrong_case"
            elif (
                receipt["declared_versions"]
                != {
                    "weights": expected.weights_version,
                    "runtime": expected.runtime_version,
                    "transform": expected.transform_version,
                }
                or receipt["weight_version"] != 0
            ):
                status = "wrong_version"
            elif kind == "online" and finished >= due + budget:
                status = "late"
            if status in ("ok", "late"):
                fingerprints = receipt["noise"]["streams"]
                if set(fingerprints) != {"video:0", "action"} or any(
                    len(stream["sha256"]) != len(expected.case_ids)
                    for stream in fingerprints.values()
                ):
                    status = "wrong_noise"
        except InsufficientBudgetError:
            status = "insufficient_budget"
        except TimeoutError:
            status = "timeout"
        except Exception as error:
            status = type(error).__name__
        events.put(
            (
                kind,
                dict(
                    index=index,
                    ms=(finished - due) * 1000,
                    dispatch_lag_ms=(submitted - due) * 1000,
                    case_ids=expected.case_ids,
                    replica_id=dispatch.replica_id if dispatch else None,
                    queue_ms=dispatch.queue_s * 1000 if dispatch else None,
                    admission_ms=(assigned - submitted - dispatch.queue_s) * 1000
                    if assigned is not None
                    else None,
                    assignment_to_start_ms=(started - assigned) * 1000
                    if started is not None and assigned is not None
                    else None,
                    start_to_response_ms=(finished - started) * 1000
                    if started is not None and status in ("ok", "late")
                    else None,
                    noise=fingerprints,
                    status=status,
                ),
            )
        )

    rows = {"online": [], "offline": []}
    start = monotonic()
    for i in range(count):
        due = start + i * period
        delay = due - monotonic()
        if delay > 0:
            sleep(delay)
        request = arrival(online, "online", round_index, i)
        submitted = monotonic()
        engine.submit(
            request, priority=1, deadline=due + budget, min_execution_s=min_execution_s
        ).add_done_callback(partial(complete, "online", i, due, submitted, request))
        if offline is not None:
            request = arrival(offline, "offline", round_index, i)
            submitted = monotonic()
            engine.submit(request).add_done_callback(
                partial(complete, "offline", i, due, submitted, request)
            )
    for _ in range(count * (2 if offline is not None else 1)):
        kind, row = events.get()
        rows[kind].append(row)
    return {
        kind: summarize(samples, deadline=kind == "online")
        for kind, samples in rows.items()
        if samples
    }


def compare(baseline, mixed):
    a, b = baseline["online"], mixed["online"]
    p99 = a["response_ms"]["p99"]
    other = b["response_ms"]["p99"]
    paired = len(a["samples"]) == len(b["samples"]) and all(
        x["case_ids"] == y["case_ids"] and x["noise"] and x["noise"] == y["noise"]
        for x, y in zip(a["samples"], b["samples"], strict=True)
    )
    return {
        "paired_noise": paired,
        "response_p99_increase": other / p99 - 1
        if paired and p99 and other is not None
        else None,
        "offline_completed": mixed["offline"]["status"].get("ok", 0),
        "complete_responses": paired
        and all(
            sum(report["status"].get(key, 0) for key in ("ok", "late"))
            == report["requests"]
            for report in (a, b, mixed["offline"])
        ),
    }


def aggregate(rounds):
    summary = {}
    for name in ("baseline", "mixed"):
        runs = [r[name]["online"] for r in rounds]
        total = sum(r["requests"] for r in runs)
        misses = total - sum(r["status"].get("ok", 0) for r in runs)
        summary[name] = {
            "requests": total,
            "misses": misses,
            "insufficient_budget": sum(
                r["status"].get("insufficient_budget", 0) for r in runs
            ),
            "miss_rate": misses / total,
        }
    # A dropped or rejected request must not improve the reported comparison.
    valid = all(r["comparison"]["complete_responses"] for r in rounds)
    effects = [r["comparison"]["response_p99_increase"] for r in rounds]
    valid = valid and None not in effects
    summary["median_response_p99_increase"] = (
        float(np.median(effects)) if valid else None
    )
    summary["response_p99_round_bootstrap_95"] = (
        median_interval(effects) if valid else None
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("tensors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--period-ms", type=float, required=True)
    parser.add_argument("--budget-ms", type=float, required=True)
    parser.add_argument("--min-execution-ms", type=float, default=0.0)
    parser.add_argument("--offline-steps", type=int, required=True)
    parser.add_argument("--inline-cpu-bytes", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--shared", action="store_true", help="Disable replica partitioning"
    )
    args = parser.parse_args()
    if not 0 <= args.min_execution_ms < args.budget_ms:
        parser.error(
            "Minimum execution time must be nonnegative and below the request budget"
        )
    if (
        any(not math.isfinite(v) or v <= 0 for v in (args.period_ms, args.budget_ms))
        or min(args.offline_steps, args.warmup, args.requests, args.rounds) < 1
    ):
        parser.error("All timings and counts must be positive and finite")
    cases = requests_for_cases(
        json.loads(args.request.read_text(encoding="utf-8")), load_file(args.tensors)
    )
    online = cases["single"]
    if online.flow_noise_level is not None or not online.record_receipt:
        parser.error("Use a deployment UniPC request with receipt recording")
    offline = replace(cases["shared"], num_inference_steps=args.offline_steps)
    config = EngineConfig.auto(target=args.device)
    config = config.replace(device=replace(config.device, params_dtype=torch.bfloat16))
    policy = Cosmos3PolicyArgs(
        checkpoint_dir=args.checkpoint,
        weight_strict=True,
        encode_video=online.cond_video_pixels is not None,
    )
    scheduling = SchedulingConfig(
        deadline_replicas=() if args.shared else (0,), reserved_deadline_slots=16
    )
    profile = probe_device(args.device)
    report = {
        "run_id": args.run_id,
        "scope": "service",
        "profile": {"vendor": profile.vendor, "arch": profile.arch},
        "torch": str(torch.__version__),
        "runtime_versions": runtime_versions(args.device),
        "device": args.device,
        "period_ms": args.period_ms,
        "budget_ms": args.budget_ms,
        "min_execution_ms": args.min_execution_ms,
        "warmup": args.warmup,
        "online_steps": online.num_inference_steps,
        "offline_steps": args.offline_steps,
        "shared": args.shared,
        "rounds": [],
    }
    report["inline_cpu_bytes"] = args.inline_cpu_bytes
    process = WorkerSupervisorConfig(inline_cpu_bytes=args.inline_cpu_bytes)
    with Engine(
        EngineArgs("cosmos3_policy", policy, config),
        deployment=DeploymentConfig.local(
            replica_count=2, isolate_replicas=True, process_config=process
        ),
        scheduling=scheduling,
    ) as engine:
        for index in range(args.rounds):
            results = {}
            for mixed in (False, True) if index % 2 == 0 else (True, False):
                for i in range(args.warmup):
                    engine.submit(
                        online,
                        deadline=monotonic() + 120,
                        replica_id=i % 2 if args.shared else 0,
                    ).result()
                    if mixed:
                        engine.submit(
                            offline, replica_id=i % 2 if args.shared else 1
                        ).result()
                results["mixed" if mixed else "baseline"] = run_load(
                    engine,
                    online,
                    offline if mixed else None,
                    args.requests,
                    args.period_ms / 1000,
                    args.budget_ms / 1000,
                    round_index=index,
                    shared=args.shared,
                    min_execution_s=args.min_execution_ms / 1000,
                )
            results["comparison"] = compare(**results)
            report["rounds"].append(results)
    report["summary"] = aggregate(report["rounds"])
    args.output.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
