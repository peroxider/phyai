"""Check that the worker interpreter uses this checkout and its Cosmos3 rollout API."""

import argparse
import json
from importlib import import_module, metadata
from inspect import signature
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname


ROOT = Path(__file__).resolve().parents[1]


def check_package(name: str, source: str) -> str:
    project = ROOT / name
    module = name.replace("-", "_")
    expected = project / source / module / "__init__.py"
    loaded = import_module(module)
    if not loaded.__file__ or not expected.samefile(loaded.__file__):
        raise RuntimeError(
            f"{name} is shadowed by {loaded.__file__}, expected {expected}"
        )

    dist = metadata.distribution(name)
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlsplit(origin.get("url", ""))
    if not (
        origin.get("dir_info", {}).get("editable")
        and url.scheme == "file"
        and Path(url2pathname(url.path)).resolve() == project
    ):
        raise RuntimeError(
            f"Install {name} editable from {project} in this interpreter"
        )
    return dist.version


def check_rollout_api() -> None:
    from phyai.engine import Engine
    from phyai.models.cosmos3.main_cosmos3_policy import Cosmos3PolicyArgs
    from phyai.models.cosmos3.requests_cosmos3_policy import (
        Cosmos3ActionRequest,
        Cosmos3RolloutResult,
    )
    from phyai.runtime.noise import NoisePlan
    from phyai.runtime.policy_pair import PolicyCommand, PolicyPair

    # Bind worker calls without allocating model weights or opening a device.
    pair = PolicyPair(revision=1, high_version=2, low_version=3)
    command = PolicyCommand(pair, 0, 0, "trajectory", "subgoal")
    plan = NoisePlan(("case",), "3", "transform", "runtime")
    signature(Cosmos3PolicyArgs).bind(
        checkpoint_dir=".",
        flow_shift=10,
        encode_video=True,
        require_committed_pair=True,
    )
    signature(Cosmos3ActionRequest).bind_partial(
        expected_weight_version=3,
        noise_plan=plan,
        candidate_count=1,
        flow_noise_level=0.5,
        command=command,
    )
    signature(Cosmos3RolloutResult).bind(
        actions=None, forward_inputs={}, weight_version=3, receipt={}
    )
    signature(Engine.accept_policy_pair).bind(None, pair)
    signature(Engine.rollout_step).bind(None, None)
    signature(Engine.begin_weight_update).bind(None)
    signature(Engine.update_weights).bind(None, {})
    signature(Engine.finish_weight_update).bind(None, version=3)
    signature(Engine.abort_weight_update).bind(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    packages = {
        name: check_package(name, source)
        for name, source in (
            ("phyai", "src"),
            ("phyai-kernel", "."),
            ("phyai-utils-tools", "src"),
        )
    }
    check_rollout_api()
    report = json.dumps(dict(run_id=args.run_id, editable=packages, rollout_api=True))
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
