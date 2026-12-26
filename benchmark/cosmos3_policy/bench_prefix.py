"""Replay a fixed Nano observation or an ordered trace on isolated local replicas.

M0 repeats the observation in a batch. M1 shares it, M2 adds existing SP,
M3 hands a prefix across a fixed replica partition. Optional M4 drains
between externally selected partitions on resident replicas. All ranks load full
model components. This diagnostic does not execute a scorer or approve BA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import (
    AttentionParallelConfig,
    DenseParallelConfig,
    EngineConfig,
    ParallelConfig,
)
from phyai.models.cosmos3 import Cosmos3PreparePrefix, Cosmos3UsePrefix
from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
from phyai.server.deployment import DeploymentConfig
from phyai.server.scheduling import SchedulingConfig

if __package__:
    from .bench_arrivals import read_trace
    from .bench_candidates import requests_for_cases, median_interval
else:
    from bench_arrivals import read_trace
    from bench_candidates import requests_for_cases, median_interval


def partitions(args, mode):
    if mode == "M4":
        return args.layout_encoders
    if mode == "M3":
        return [args.encoders]
    if mode.startswith("M3-"):
        return [int(mode.split("-")[1])]
    return [0]


def build_engine(args, request, mode):
    tp = args.sp if mode == "M2" else 1
    cfg = EngineConfig.auto(target=args.device)
    cfg = cfg.replace(
        device=replace(cfg.device, params_dtype=torch.bfloat16),
        parallel=ParallelConfig(
            dense=DenseParallelConfig(tp_size=tp, sequence_parallel=tp > 1),
            attention=AttentionParallelConfig(tp_size=tp),
        ),
    )
    policy = Cosmos3PolicyArgs(
        checkpoint_dir=args.checkpoint,
        weight_strict=True,
        encode_video=request.cond_video_pixels is not None,
        enable_prefix_handoff=any(partitions(args, mode)),
        cache_conditions=False,
    )
    replicas = args.workers // tp
    engine = Engine(
        EngineArgs("cosmos3_policy", policy, cfg),
        deployment=DeploymentConfig.local(
            replica_count=replicas, isolate_replicas=True
        ),
        scheduling=SchedulingConfig(max_pending=max(64, args.inflight)),
    )
    return engine, replicas


def trace_inputs(ids, tensors, count):
    if (
        not isinstance(ids, list)
        or len(ids) != count
        or any(not isinstance(x, str) or not x.strip() for x in ids)
        or len(set(ids)) != count
    ):
        raise ValueError("Expected one unique observation ID per request")
    for name, tensor in tensors.items():
        if not tensor.ndim or tensor.shape[0] != count:
            raise ValueError(f"Expected {count} observation rows for {name}")
    return {name: tensor[:1] for name, tensor in tensors.items()}


def trace_row(tensors, index, copies):
    # Own the row so process transport never shares the entire trace storage.
    return {
        name: tensor[index : index + 1].repeat_interleave(copies, dim=0)
        for name, tensor in tensors.items()
    }


def replay(args, requests, mode, window, trace=None, events=None):
    base = (
        requests["single"]
        if args.candidates == 1
        else requests["repeated" if mode == "M0" else "shared"]
    )
    start = perf_counter()
    engine, replicas = build_engine(args, base, mode)
    with engine, ThreadPoolExecutor(max_workers=args.inflight) as pool:
        ready = perf_counter()

        def run(i, encoders):
            # Keep a single arrival clock across drains and role changes.
            timed = events is not None and i >= 0
            if timed:
                index, offset = events[i]
                due = measured + offset
                delay = due - perf_counter()
                if delay > 0:
                    sleep(delay)
            begin = perf_counter()
            obs = f"{args.run_id}/{window}/{i}"
            fields = {}
            if trace is not None:
                sources, tensors = trace
                if not timed:
                    index = i % len(sources)
                fields = trace_row(tensors, index, base.text_ids.shape[0])
                # Address measured noise by source, even when the trace is reordered.
                obs = json.dumps(
                    [args.run_id, window, sources[index], i if i < 0 else None],
                    separators=(",", ":"),
                )
            ids = tuple(f"{obs}/{case}" for case in base.noise_plan.case_ids)
            plan = replace(base.noise_plan, case_ids=ids)
            request = replace(base, noise_plan=plan, **fields)
            prepared = perf_counter()
            if trace is None:
                # Preserve the fixed-input benchmark's RPC-only latency.
                begin = prepared
            target = i % replicas
            if encoders:
                prefix = engine.submit(
                    Cosmos3PreparePrefix(obs, request), replica_id=i % encoders
                ).result()
                request = Cosmos3UsePrefix(prefix, obs, 0, plan)
                target = encoders + i % (replicas - encoders)
            handoff = perf_counter() if encoders else prepared
            result = engine.submit(request, replica_id=target).result()
            action = result["action"].detach().to("cpu", copy=True)
            end = perf_counter()
            receipt = result["receipt"]
            if receipt["case_ids"] != list(ids) or receipt["weight_version"] != 0:
                raise ValueError("Incorrect case order or weight version")
            if receipt["settings"]["device"].split(":")[0] != args.device:
                raise ValueError("Unexpected execution device")
            mesh = receipt["parallel"]
            if mesh["tp"] != args.workers // replicas or mesh["sp"] != (mode == "M2"):
                raise ValueError("Unexpected replica layout")
            sample = dict(
                id=obs,
                case_ids=list(ids),
                input_ms=(prepared - begin) * 1000,
                total_ms=(end - (due if timed else begin)) * 1000,
                joint_rpc_ms=(end - handoff) * 1000,
                joint_replica=target,
                graph_bucket=receipt["graph_bucket"],
            )
            if trace is not None:
                sample["observation_id"] = sources[index]
            if timed:
                sample.update(
                    arrival_ms=offset * 1000,
                    queue_ms=(begin - due) * 1000,
                    source_row=index,
                    phase_wait_ms=max(0.0, start_phase - due) * 1000,
                )
            if encoders:
                ack = receipt["prefix"]
                if ack["observation_id"] != obs or ack["sha256"] != prefix.sha256:
                    raise ValueError("Incorrect prefix receipt")
                sample.update(
                    prepare_replica=i % encoders,
                    prepare_rpc_ms=(handoff - prepared) * 1000,
                    prefix_bytes=prefix.nbytes,
                    sha256=prefix.sha256,
                    model_sha256=ack["model_sha256"],
                )
            return sample, action, receipt, begin

        layout = partitions(args, mode)
        for _ in pool.map(lambda i: run(i, layout[0]), range(-args.warmup, 0)):
            pass
        rows, phases = [], []
        measured = perf_counter()
        drained = measured
        first = 0
        for phase, encoders in enumerate(layout, 1):
            start_phase = drained
            stop = (
                args.phase_stops[phase - 1]
                if mode == "M4" and getattr(args, "phase_stops", None)
                else args.requests * phase // len(layout)
            )
            # Consume every result before any replica can change roles.
            rows.extend(pool.map(run, range(first, stop), [encoders] * (stop - first)))
            drained = perf_counter()
            phases.append(
                dict(
                    first=first,
                    stop=stop,
                    encoders=encoders,
                    elapsed_s=drained - start_phase,
                    drain_s=drained - max(row[3] for row in rows[first:]),
                )
            )
            first = stop
    closed = perf_counter()
    samples, actions, receipts, _ = zip(*rows, strict=True)
    actions = torch.stack(actions).float()
    if (
        actions.shape
        != (args.requests, args.candidates, base.action_chunk, base.raw_action_dim)
        or not torch.isfinite(actions).all()
    ):
        raise ValueError("Invalid action batch")
    elapsed = drained - measured
    latency = [s["total_ms"] for s in samples]
    report = dict(
        profile=receipts[0].get("profile"),
        runtime_versions=receipts[0].get("runtime_versions"),
        parallel=receipts[0]["parallel"],
        load_s=ready - start,
        warmup_s=measured - ready,
        replay_s=elapsed,
        phases=phases,
        close_s=closed - drained,
        observations_s=args.requests / elapsed,
        cycle_observations_s=args.requests / (closed - start),
        p99_ms=float(np.percentile(latency, 99)),
        samples=samples,
    )
    if args.budget_ms is not None:
        report["late"] = sum(t > args.budget_ms for t in latency)
    return report, actions, receipts


def compare(reference, output):
    _, actions, receipts = output
    _, expected, baseline = reference
    for row, ref in zip(receipts, baseline, strict=True):
        for key in (
            "case_ids",
            "noise",
            "solver",
            "dtype",
            "declared_versions",
            "weight_version",
            "profile",
            "runtime_versions",
        ):
            if row[key] != ref[key]:
                raise ValueError(f"Unpaired replay: {key}")
        for key in (
            "mode",
            "domain_id",
            "raw_action_dim",
            "clean_frames",
            "guidance_scale",
        ):
            if row["settings"].get(key) != ref["settings"].get(key):
                raise ValueError(f"Unpaired settings: {key}")
    return (actions - expected).square().mean(dim=(-1, -2)).sqrt().max().item()


def summarize(windows, target="M3"):
    result = {}
    for metric in ("observations_s", "cycle_observations_s"):
        best = max(
            (
                m
                for m in windows[0]
                if m != "M4" and (target == "M4" or not m.startswith("M3"))
            ),
            key=lambda m: np.median([w[m][metric] for w in windows]),
        )
        gains = [w[target][metric] / w[best][metric] - 1 for w in windows]
        tail = [w[target]["p99_ms"] / w[best]["p99_ms"] - 1 for w in windows]
        result[metric] = dict(
            baseline=best,
            paired_gains=gains,
            median_gain=float(np.median(gains)),
            median_gain_ci95=median_interval(gains),
            p99_changes=tail,
            median_p99_change=float(np.median(tail)),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "request", "tensors", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", required=True, choices=["cpu", "cuda", "npu"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--budget-ms", type=float)
    p.add_argument(
        "--observation-ids",
        type=Path,
        help="JSON array of source IDs in tensor row order",
    )
    p.add_argument(
        "--arrivals",
        type=Path,
        help="Ordered {case_id, at_ms} events keyed by --observation-ids",
    )
    p.add_argument(
        "--phase-stops",
        type=int,
        nargs="+",
        help="Exclusive M4 phase ends in arrival order, ending at --requests",
    )
    p.add_argument(
        "--actions-output",
        type=Path,
        help="Save actions by window and layout for external scoring",
    )
    p.add_argument(
        "--layout-encoders",
        nargs="+",
        type=int,
        help="Replay M4 with these encoder counts, 0 for colocated",
    )
    p.add_argument("--candidates", type=int, choices=[1, 4], default=4)
    for key, default in dict(
        workers=8, encoders=2, inflight=16, warmup=20, requests=1000, rounds=5
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--sp", type=int, help="Existing legal M2 sequence parallel size"
    )
    group.add_argument("--skip-m2", help="Why M2 is unavailable")
    args = p.parse_args()
    inputs = {
        path.resolve()
        for path in (args.request, args.tensors, args.observation_ids, args.arrivals)
        if path
    }
    if args.output.resolve() in inputs or (
        args.actions_output
        and args.actions_output.resolve() in inputs | {args.output.resolve()}
    ):
        p.error("Report and actions need separate paths distinct from the inputs")
    if (
        not 0 < args.encoders < args.workers
        or min(args.warmup, args.inflight, args.requests, args.rounds) < 1
    ):
        p.error("Provide positive counts and leave at least one joint worker")
    if args.sp is not None and (args.sp < 2 or args.workers % args.sp):
        p.error("SP must divide the worker count and be at least two")
    if args.arrivals and not args.observation_ids:
        p.error("--arrivals requires --observation-ids")
    layout = args.layout_encoders
    stops = args.phase_stops
    if stops and (
        not layout
        or len(stops) != len(layout)
        or stops[-1] != args.requests
        or any(b <= a for a, b in pairwise([0, *stops]))
    ):
        p.error("Expected one increasing stop per M4 phase ending at --requests")
    if layout and (
        len(layout) < 2
        or len(layout) > args.requests
        or any(n < 0 or n >= args.workers for n in layout)
        or any(a == b for a, b in pairwise(layout))
    ):
        p.error(
            "Each M4 phase must change layout, have observations and leave a joint worker"
        )
    if args.budget_ms is not None and (
        not np.isfinite(args.budget_ms) or args.budget_ms <= 0
    ):
        p.error("Expected a positive finite latency budget")
    if not args.run_id.strip() or (args.sp is None and not args.skip_m2.strip()):
        p.error("Provide a run ID and a reason for any skipped baseline")
    metadata = json.loads(args.request.read_text(encoding="utf-8"))
    metadata.setdefault("expected_weight_version", 0)
    with args.tensors.open("rb") as source:
        tensor_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    tensors = load_file(args.tensors)
    trace = events = None
    if args.observation_ids:
        sources = json.loads(args.observation_ids.read_text(encoding="utf-8"))
        trace = sources, tensors
        tensors = trace_inputs(sources, tensors, args.requests)
        if args.arrivals:
            events = read_trace(args.arrivals, sources)
    requests = requests_for_cases(metadata, tensors)
    q = requests["shared"]
    if (
        q.expected_weight_version != 0
        or not q.record_receipt
        or q.initial_video_noise is not None
        or q.command is not None
    ):
        p.error("Expected version zero, recorded per-case noise and no commands")
    modes = ["M0", "M1", *(["M2"] if args.sp else []), "M3"]
    if layout:
        modes.extend(f"M3-{n}" for n in sorted(set(layout) - {0, args.encoders}))
        modes.append("M4")
    windows = []
    actions = {}
    for i in range(args.rounds):
        offset = i % len(modes)
        runs = {
            m: replay(args, requests, m, i, trace, events)
            for m in modes[offset:] + modes[:offset]
        }
        window = {}
        for name, output in runs.items():
            window[name] = dict(output[0], max_case_rmse=compare(runs["M0"], output))
            if args.actions_output:
                key = f"window_{i}.{name}"
                actions[key] = output[1]
                window[name]["actions_key"] = key
        windows.append(window)
        del runs, output
    report = dict(
        scope=("ordered trace" if trace else "fixed observation")
        + ", no scorer or training",
        approved=False,
        config={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        request=metadata,
        tensor_sha256=tensor_sha256,
        windows=windows,
        comparison=summarize(windows),
        torch=str(torch.__version__),
    )
    if events:
        report["latency_origin"] = "scheduled arrival"
    if layout:
        report["dynamic_comparison"] = summarize(windows, "M4")
    if args.actions_output:
        save_file(
            actions,
            args.actions_output,
            metadata={"run_id": args.run_id, "tensor_sha256": tensor_sha256},
        )
        with args.actions_output.open("rb") as source:
            report["actions_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    args.output.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
