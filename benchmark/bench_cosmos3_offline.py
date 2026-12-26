"""Replay the same offline Cosmos3 workload with static, pooled and batched scheduling.

Each input directory follows bench_cosmos3_generation.py and holds one unique
case. Each measured window includes input reads, queueing, retries, decoding,
quality checks and local writes. Successful outputs contain their own receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from phyai.engine import Engine
from phyai.kernel.device import probe_device
from phyai.models.cosmos3.configuration_cosmos3 import Cosmos3WanVAEConfig
from phyai.runtime import runtime_versions
from phyai.server.deployment import DeploymentConfig
from phyai.server.lifecycle import EngineUnavailableError
from phyai.server.scheduling import SchedulingConfig
from phyai.server.worker_supervisor import WorkerSupervisorConfig
from phyai.utils import load_config

if __package__:
    from .bench_cosmos3_generation import (
        check_execution,
        check_receipt,
        generation_args,
        decoded_shape,
        quality,
        read_case,
    )
    from .cosmos3_policy.bench_candidates import scheduling_decision, scheduling_gains
else:
    from bench_cosmos3_generation import (
        check_execution,
        check_receipt,
        generation_args,
        decoded_shape,
        quality,
        read_case,
    )
    from cosmos3_policy.bench_candidates import scheduling_decision, scheduling_gains


MODES = ("static", "pooled", "batched")


def checkpoint_digest(root):
    signature = hashlib.sha256()
    for name in ("transformer", "vae", "scheduler"):
        for path in sorted((root / name).rglob("*")):
            if path.suffix not in {".json", ".safetensors", ".pt", ".pth", ".bin"}:
                continue
            signature.update(json.dumps(path.relative_to(root).as_posix()).encode())
            with path.open("rb") as source:
                signature.update(hashlib.file_digest(source, "sha256").digest())
    return signature.hexdigest()


def check_checkpoint(args):
    if checkpoint_digest(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint changed during offline replay")


def inputs(folder, *, max_pixel_error=None):
    request, receipt, reference = read_case(folder, max_pixel_error=max_pixel_error)
    ids = request.noise_plan.case_ids
    if len(ids) != 1 or receipt["case_ids"] != list(ids):
        raise ValueError("Expected one case with a matching reference ID")
    if any(
        t.ndim == 0 or t.shape[0] != 1
        for t in vars(request).values()
        if isinstance(t, torch.Tensor)
    ):
        raise ValueError("Offline inputs must have a singleton batch")
    digest = hashlib.sha256()
    for name in ("request.json", "input.safetensors", "ref.json"):
        with (folder / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    digest.update(reference["latents"].contiguous().view(torch.uint8).numpy())
    digest.update(str(reference["video_shape"]).encode())
    if max_pixel_error is not None:
        with (folder / "ref.safetensors").open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return request, receipt, reference, digest.hexdigest()


def validate_workload(folders, *, max_pixel_error=None):
    specs = []
    for folder in folders:
        q, _, _, digest = inputs(folder, max_pixel_error=max_pixel_error)
        plan = q.noise_plan
        specs.append(
            dict(
                case_id=plan.case_ids[0],
                sha256=digest,
                video_shape=q.video_shape,
                fps=q.fps,
                versions=(
                    plan.weights_version,
                    plan.transform_version,
                    plan.runtime_version,
                ),
            )
        )
    if len({s["case_id"] for s in specs}) != len(specs):
        raise ValueError("Repeated case ID in offline workload")
    if len({s["versions"] for s in specs}) != 1:
        raise ValueError("Expected one weight, transform and runtime version per run")
    return specs


def commit(path, output):
    # Publish pixels, latents and provenance together. Never use a case ID as a path.
    temp = path.with_suffix(".partial")
    tensors = {
        name: output[name].detach().cpu().contiguous() for name in ("video", "latents")
    }
    save_file(
        tensors,
        temp,
        metadata={"receipt": json.dumps(output["receipt"], allow_nan=False)},
    )
    temp.replace(path)


def replay(engine, args, mode, vae, specs, folder):
    folder.mkdir()
    start = perf_counter()
    queue = deque(range(len(specs)))
    rows = [
        dict(case_id=s["case_id"], attempts=[], qualified_seconds=0.0) for s in specs
    ]
    active = {}
    rebuild_limit = getattr(args, "rebuild_limit", 0)
    failed_replicas = set()
    rebuilds = []
    while queue or active:
        # A failed batch can produce several exceptions for one process group.
        # Drain this window of outstanding jobs before replacing each group once.
        if failed_replicas and not active:
            for replica in sorted(failed_replicas):
                if len(rebuilds) >= rebuild_limit:
                    break
                began = perf_counter()
                event = dict(replica_id=replica, start_s=began - start)
                check_checkpoint(args)
                try:
                    event["generation"] = engine.rebuild_replica(replica)
                except Exception as exc:
                    event["error"] = type(exc).__name__
                check_checkpoint(args)
                event["elapsed_s"] = perf_counter() - began
                rebuilds.append(event)
            failed_replicas.clear()
        while queue and not failed_replicas and len(active) < args.inflight:
            index = queue.popleft()
            row = rows[index]
            now = perf_counter()
            row.setdefault("arrival_s", now - start)
            q, receipt, reference, digest = inputs(
                args.cases[index],
                max_pixel_error=getattr(args, "max_pixel_error", None),
            )
            if digest != specs[index]["sha256"]:
                raise ValueError(f"Input changed during replay at index {index}")
            target = index % args.replicas if mode == "static" else None
            future = engine.submit(q, replica_id=target)
            active[future] = (index, now, q, receipt, reference)
        done, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in done:
            index, now, q, expected, reference = active.pop(future)
            row = rows[index]
            dispatch = getattr(future, "dispatch", None)
            attempt = asdict(dispatch) if dispatch is not None else {}
            row["attempts"].append(attempt)
            try:
                output = future.result()
            except Exception as exc:
                attempt["error"] = type(exc).__name__
                if (
                    isinstance(exc, EngineUnavailableError)
                    and dispatch is not None
                    and len(rebuilds) < rebuild_limit
                ):
                    failed_replicas.add(dispatch.replica_id)
                if len(row["attempts"]) <= args.retries:
                    queue.append(index)
            else:
                actual = output["receipt"]
                check_receipt(actual, expected)
                if dispatch is None:
                    raise ValueError("Missing scheduler assignment")
                batch_size = dispatch.batch_size
                if not 1 <= batch_size <= (args.batch if mode == "batched" else 1):
                    raise ValueError("Unexpected execution batch size")
                check_execution(actual, q, args)
                if mode == "static" and dispatch.replica_id != index % args.replicas:
                    raise ValueError("Static assignment changed during replay")
                shape = decoded_shape(q, vae)
                # Copy each output once for both QC and publication.
                output = {
                    **output,
                    "latents": output["latents"].cpu(),
                    "video": output["video"].cpu(),
                }
                (qc,) = quality(output, reference, shape)
                attempt.update(
                    qc=qc,
                    parallel=actual["parallel"],
                    graph_bucket=actual["graph_bucket"],
                )
                if qc["passed"]:
                    path = folder / f"{index}.safetensors"
                    commit(path, output)
                    row.update(file=path.name, qualified_seconds=shape[2] / q.fps)
                del output
            finish = perf_counter()
            attempt["elapsed_ms"] = (finish - now) * 1000
            row["elapsed_ms"] = (finish - start - row["arrival_s"]) * 1000
        done.clear()
        del future
    elapsed = perf_counter() - start
    passed = sum(row["qualified_seconds"] for row in rows)
    latency = [row["elapsed_ms"] for row in rows]
    return dict(
        elapsed_s=elapsed,
        qualified_seconds=passed,
        rows_by_batch_size=dict(
            Counter(
                a["batch_size"] for row in rows for a in row["attempts"] if "qc" in a
            )
        ),
        unqualified=sum(not row["qualified_seconds"] for row in rows),
        failed=[row["case_id"] for row in rows if not row["qualified_seconds"]],
        retries=sum(len(row["attempts"]) - 1 for row in rows),
        rebuilds=rebuilds,
        p50_ms=float(np.median(latency)),
        p95_ms=float(np.percentile(latency, 95)),
        max_ms=max(latency),
        rows=rows,
    )


def run_window(args, model, vae, specs, mode, folder):
    batch = mode == "batched"
    config = SchedulingConfig(
        max_pending=args.inflight,
        max_batch_size=args.batch if batch else 1,
        batch_wait_s=args.wait_ms / 1000 if batch else 0,
    )
    deployment = DeploymentConfig.local(
        replica_count=args.replicas,
        isolate_replicas=True,
        process_config=WorkerSupervisorConfig(
            execution_timeout_s=args.execution_timeout_s
        ),
    )
    start = perf_counter()
    with Engine(model, deployment=deployment, scheduling=config) as engine:
        ready = perf_counter()
        for offset in range(0, args.warmup, args.inflight):
            warm = []
            for i in range(offset, min(offset + args.inflight, args.warmup)):
                request = read_case(args.cases[i % len(specs)])[0]
                warm.append(
                    engine.submit(
                        request,
                        replica_id=i % args.replicas if mode == "static" else None,
                    )
                )
            for future in warm:
                future.result()
            del warm, future
        warmed = perf_counter()
        result = replay(engine, args, mode, vae, specs, folder)
    total = perf_counter() - start
    result.update(
        load_s=ready - start,
        warmup_s=warmed - ready,
        cycle_s=total,
        seconds_per_worker_hour=3600
        * result["qualified_seconds"]
        / (args.workers * result["elapsed_s"]),
        cycle_seconds_per_worker_hour=3600
        * result["qualified_seconds"]
        / (args.workers * total),
    )
    return result


def compare(windows):
    return {
        metric: scheduling_gains(windows, metric)
        for metric in ("seconds_per_worker_hour", "cycle_seconds_per_worker_hour")
    }


def assess_scheduling(args, specs, windows, comparison):
    """Evaluate the two scheduling changes against static placement separately."""
    shapes = {tuple(s["video_shape"]) for s in specs}
    if len(shapes) == 1:
        workload, threshold = "fixed_shape", -0.03
    elif len({shape[0] for shape in shapes}) > 1:
        workload, threshold = "mixed_length", 0.10
    else:
        workload, threshold = "mixed_resolution_only", None

    metric = "cycle_seconds_per_worker_hour"
    return scheduling_decision(
        args,
        windows,
        comparison[metric],
        metric=metric,
        workload=workload,
        threshold=threshold,
        count=len(specs),
        minimum_cases=30,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cases", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--device", choices=["cpu", "npu", "cuda"], required=True)
    for key, default in dict(
        tp=1,
        cp=1,
        cfg=1,
        replicas=2,
        batch=2,
        inflight=8,
        warmup=20,
        rounds=3,
        retries=1,
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--wait-ms", type=float, default=2.0)
    p.add_argument(
        "--execution-timeout-s", type=float, help="Per-replica execution watchdog"
    )
    p.add_argument(
        "--rebuild-limit",
        type=int,
        default=0,
        help="Maximum replica rebuild attempts per measured window",
    )
    p.add_argument(
        "--max-pixel-error",
        type=float,
        help="Compare decoded frames with reference pixels",
    )
    p.add_argument("--eager", action="store_true")
    p.add_argument("--sp", action="store_true")
    p.add_argument("--precompute-unipc", action="store_true")
    p.add_argument("--stream-vae-decode", action="store_true")
    p.add_argument("--batch-vae-decode", action="store_true")
    args = p.parse_args()
    if (
        min(args.tp, args.cp, args.cfg, args.warmup, args.rounds) < 1
        or args.replicas < 2
        or not 2 <= args.batch <= args.inflight
    ):
        p.error("Use positive sizes, at least two replicas and 2 <= batch <= inflight")
    if (
        args.retries < 0
        or not math.isfinite(args.wait_ms)
        or args.wait_ms < 0
        or not args.run_id.strip()
    ):
        p.error("Use a run ID, nonnegative retries and finite nonnegative wait")
    if args.rebuild_limit < 0 or (
        args.execution_timeout_s is not None
        and (
            not math.isfinite(args.execution_timeout_s) or args.execution_timeout_s <= 0
        )
    ):
        p.error(
            "Use a nonnegative rebuild limit and a positive finite execution timeout"
        )
    if args.max_pixel_error is not None and not 0 <= args.max_pixel_error <= 1:
        p.error("Pixel tolerance must be in [0, 1]")
    specs = validate_workload(args.cases, max_pixel_error=args.max_pixel_error)
    args.checkpoint_sha256 = checkpoint_digest(args.checkpoint)
    vae = load_config(args.checkpoint / "vae", Cosmos3WanVAEConfig)
    model = generation_args(args)
    args.workers = model.config.parallel.infer_replica_world_size() * args.replicas
    args.output.mkdir(parents=True, exist_ok=False)
    windows = []
    for i in range(args.rounds):
        j = i % len(MODES)
        window = {}
        for mode in MODES[j:] + MODES[:j]:
            folder = args.output / f"{i}-{mode}"
            result = run_window(args, model, vae, specs, mode, folder)
            (folder / "results.json").write_text(
                json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
            )
            window[mode] = {k: v for k, v in result.items() if k != "rows"}
        windows.append(window)
    check_checkpoint(args)
    comparison = compare(windows)
    profile = probe_device(args.device)
    report = dict(
        run_id=args.run_id,
        profile={"vendor": profile.vendor, "arch": profile.arch},
        torch=torch.__version__,
        runtime_versions=runtime_versions(args.device),
        config={
            k: v
            for k, v in vars(args).items()
            if k not in ("cases", "checkpoint", "output", "run_id")
        },
        cases=specs,
        windows=windows,
        comparison=comparison,
        scheduling=assess_scheduling(args, specs, windows, comparison),
    )
    (args.output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
