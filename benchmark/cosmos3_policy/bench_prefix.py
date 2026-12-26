"""Replay one fixed Nano observation on isolated local replicas.

M0 repeats the observation in a batch. M1 shares it, M2 adds existing SP,
M3 hands a prefix across a fixed replica partition. All ranks load full
model components. This diagnostic does not execute a scorer or approve BA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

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
    from .bench_candidates import requests_for_cases, median_interval
else:
    from bench_candidates import requests_for_cases, median_interval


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
        enable_prefix_handoff=mode == "M3",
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


def replay(args, requests, mode, window):
    base = (
        requests["single"]
        if args.candidates == 1
        else requests["repeated" if mode == "M0" else "shared"]
    )
    start = perf_counter()
    engine, replicas = build_engine(args, base, mode)
    with engine, ThreadPoolExecutor(max_workers=args.inflight) as pool:
        ready = perf_counter()

        def run(i):
            obs = f"{args.run_id}/{window}/{i}"
            ids = tuple(f"{obs}/{case}" for case in base.noise_plan.case_ids)
            plan = replace(base.noise_plan, case_ids=ids)
            request = replace(base, noise_plan=plan)
            begin = perf_counter()
            target = i % replicas
            if mode == "M3":
                prefix = engine.submit(
                    Cosmos3PreparePrefix(obs, request), replica_id=i % args.encoders
                ).result()
                request = Cosmos3UsePrefix(prefix, obs, 0, plan)
                target = args.encoders + i % (replicas - args.encoders)
            handoff = perf_counter()
            result = engine.submit(request, replica_id=target).result()
            action = result["action"].detach().to("cpu", copy=True)
            end = perf_counter()
            receipt = result["receipt"]
            if receipt["case_ids"] != list(ids) or receipt["weight_version"] != 0:
                raise ValueError("Incorrect case order or weight version")
            mesh = receipt["parallel"]
            if mesh["tp"] != args.workers // replicas or mesh["sp"] != (mode == "M2"):
                raise ValueError("Unexpected replica layout")
            sample = dict(
                id=obs,
                total_ms=(end - begin) * 1000,
                joint_rpc_ms=(end - handoff) * 1000,
                joint_replica=target,
                graph_bucket=receipt["graph_bucket"],
            )
            if mode == "M3":
                ack = receipt["prefix"]
                if ack["observation_id"] != obs or ack["sha256"] != prefix.sha256:
                    raise ValueError("Incorrect prefix receipt")
                sample.update(
                    prepare_replica=i % args.encoders,
                    prepare_rpc_ms=(handoff - begin) * 1000,
                    prefix_bytes=prefix.nbytes,
                    sha256=prefix.sha256,
                    model_sha256=ack["model_sha256"],
                )
            return sample, action, receipt

        for _ in pool.map(run, range(-args.warmup, 0)):
            pass
        measured = perf_counter()
        rows = list(pool.map(run, range(args.requests)))
        drained = perf_counter()
    closed = perf_counter()
    samples, actions, receipts = zip(*rows, strict=True)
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


def summarize(windows):
    result = {}
    for metric in ("observations_s", "cycle_observations_s"):
        best = max(
            (m for m in windows[0] if m != "M3"),
            key=lambda m: np.median([w[m][metric] for w in windows]),
        )
        gains = [w["M3"][metric] / w[best][metric] - 1 for w in windows]
        tail = [w["M3"]["p99_ms"] / w[best]["p99_ms"] - 1 for w in windows]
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
    if (
        not 0 < args.encoders < args.workers
        or min(args.warmup, args.inflight, args.requests, args.rounds) < 1
    ):
        p.error("Provide positive counts and leave at least one joint worker")
    if args.sp is not None and (args.sp < 2 or args.workers % args.sp):
        p.error("SP must divide the worker count and be at least two")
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
    requests = requests_for_cases(metadata, load_file(args.tensors))
    q = requests["shared"]
    if (
        q.expected_weight_version != 0
        or not q.record_receipt
        or q.initial_video_noise is not None
        or q.command is not None
    ):
        p.error("Expected version zero, recorded per-case noise and no commands")
    modes = ["M0", "M1", *(["M2"] if args.sp else []), "M3"]
    windows = []
    for i in range(args.rounds):
        offset = i % len(modes)
        runs = {
            m: replay(args, requests, m, i) for m in modes[offset:] + modes[:offset]
        }
        window = {}
        for name, output in runs.items():
            window[name] = dict(output[0], max_case_rmse=compare(runs["M0"], output))
        windows.append(window)
        del runs, output
    report = dict(
        scope="fixed observation, no scorer or training",
        approved=False,
        config={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        request=metadata,
        tensor_sha256=tensor_sha256,
        windows=windows,
        comparison=summarize(windows),
        torch=str(torch.__version__),
    )
    args.output.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
