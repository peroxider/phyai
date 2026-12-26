"""Check that the worker interpreter uses this checkout and its Cosmos3 rollout API."""

import sys
import json
import hashlib
import argparse
import platform
import subprocess
from inspect import signature
from pathlib import Path
from importlib import metadata, import_module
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


def source_info(root: Path, *, rlinf: bool = False) -> dict:
    root = root.resolve(strict=True)
    files = ["pyproject.toml", "uv.lock"]
    if rlinf:
        files.extend(["requirements/install.sh", "rlinf/__init__.py"])
        packages = ["rlinf"]
    else:
        files.extend(
            f"{name}/pyproject.toml"
            for name in ("phyai", "phyai-kernel", "phyai-utils-tools")
        )
        packages = [
            "phyai/src/phyai",
            "phyai-kernel/phyai_kernel",
            "phyai-utils-tools/src/phyai_utils_tools",
        ]

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
        ).strip()

    revision = dirty = None
    try:
        if not (root / ".git").exists():
            raise FileNotFoundError("No Git metadata")
        if not Path(git("rev-parse", "--show-toplevel")).samefile(root):
            raise RuntimeError("Expected a repository root")
        revision = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        if rlinf:
            raise RuntimeError("Cannot identify RLinf checkout") from exc
    # Match the source fingerprint used by the RLinf Ascend installer.
    digest = hashlib.sha256()
    for package in packages:
        for path in sorted((root / package).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "python_source_sha256": digest.hexdigest(),
        "revision": revision,
        "dirty": dirty,
        "sha256": {
            name: None
            if name == "uv.lock" and not (root / name).exists()
            else hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in files
        },
    }


def rollout_gaps(wheel: Path | None = None) -> dict[str, str]:
    # Use the same call shapes for both distributions. No weights or device required.
    gaps = {}

    def load(module, name):
        path = "phyai." + module
        try:
            loaded = import_module(path)
        except ModuleNotFoundError as exc:
            if not exc.name or not (
                path == exc.name or path.startswith(exc.name + ".")
            ):
                raise
            gaps[name] = "missing module " + path
            return None
        if wheel and wheel not in Path(loaded.__file__).resolve().parents:
            raise RuntimeError(f"{path} loaded outside the baseline wheel")
        if not hasattr(loaded, name):
            gaps[name] = "missing class"
            return None
        return getattr(loaded, name)

    def check(target, *args, **kwargs):
        if target is None:
            return
        sig = signature(target)
        try:
            sig.bind(*args, **kwargs)
        except TypeError as exc:
            missing = sorted(kwargs.keys() - sig.parameters.keys())
            gaps[target.__qualname__] = (
                "unsupported arguments: " + ", ".join(missing) if missing else str(exc)
            )

    engine = load("engine", "Engine")
    if engine is not None:
        if not hasattr(engine, "version"):
            gaps["Engine.version"] = "missing attribute"

        def method(name, *args, **kwargs):
            target = getattr(engine, name, None)
            if not callable(target):
                gaps["Engine." + name] = "missing method"
            else:
                check(target, None, *args, **kwargs)

        method("step", None)
        method("submit", None, priority=1, deadline=1.0, replica_id=0)
        method("accept_policy_pair", None)
        method("rollout_step", None)
        method("begin_weight_update")
        method("update_weights", {})
        method("finish_weight_update", version=3, expected_shards=())
        method("abort_weight_update")

    requests = "models.cosmos3.requests_cosmos3_policy"
    check(
        load("models.cosmos3.main_cosmos3_policy", "Cosmos3PolicyArgs"),
        checkpoint_dir=".",
        flow_shift=10,
        encode_video=True,
        require_committed_pair=True,
    )
    check(
        load(requests, "Cosmos3ActionRequest"),
        text_ids=None,
        text_mask=None,
        neg_text_ids=None,
        neg_text_mask=None,
        video_shape=(1, 1, 1),
        mode="policy",
        domain_id=0,
        action_chunk=1,
        raw_action_dim=1,
        expected_weight_version=3,
        noise_plan=None,
        candidate_count=1,
        flow_noise_level=0.5,
        command=None,
    )
    check(
        load(requests, "Cosmos3RolloutResult"),
        actions=None,
        forward_inputs={},
        weight_version=3,
        receipt={},
    )
    check(load("runtime.noise", "NoisePlan"), ("case",), "3", "transform", "runtime")
    check(
        load("runtime.policy_pair", "PolicyPair"),
        revision=1,
        high_version=2,
        low_version=3,
    )
    check(
        load("runtime.policy_pair", "PolicyCommand"),
        None,
        0,
        0,
        "trajectory",
        "subgoal",
    )
    return gaps


def compare_wheel(path: Path) -> dict:
    wheel = path.resolve(strict=True)
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise ValueError("Expected a local PhyAI wheel")
    distributions = list(metadata.distributions(path=[str(wheel)]))
    if len(distributions) != 1 or distributions[0].name.lower() != "phyai":
        raise ValueError("Expected a PhyAI distribution")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    # A fresh interpreter avoids reusing the worker's cached phyai modules.
    probe = """
import json, runpy, sys
from pathlib import Path
check = runpy.run_path(sys.argv[1])["rollout_gaps"]
sys.path.insert(0, sys.argv[2])
print(json.dumps(check(Path(sys.argv[2]))))
"""
    result = subprocess.check_output(
        [sys.executable, "-I", "-c", probe, str(Path(__file__).resolve()), str(wheel)],
        text=True,
    )
    return {
        "version": distributions[0].version,
        "sha256": digest,
        "gaps": json.loads(result.splitlines()[-1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rlinf-root", type=Path, help="Record the RLinf Git checkout")
    parser.add_argument(
        "--baseline-wheel",
        type=Path,
        help="Import a trusted local PhyAI wheel in a separate interpreter",
    )
    args = parser.parse_args()
    packages = {
        name: check_package(name, source)
        for name, source in (
            ("phyai", "src"),
            ("phyai-kernel", "."),
            ("phyai-utils-tools", "src"),
        )
    }
    if gaps := rollout_gaps():
        raise RuntimeError(f"Incompatible worker API: {gaps}")
    # Exercise the worker's lightweight value constructors as well as signatures.
    from phyai.runtime.noise import NoisePlan
    from phyai.runtime.policy_pair import PolicyPair, PolicyCommand

    PolicyCommand(
        PolicyPair(revision=1, high_version=2, low_version=3),
        0,
        0,
        "trajectory",
        "subgoal",
    )
    NoisePlan(("case",), "3", "transform", "runtime")
    sources = {"phyai": source_info(ROOT)}
    if args.rlinf_root:
        sources["rlinf"] = source_info(args.rlinf_root, rlinf=True)
    data = {
        "run_id": args.run_id,
        "editable": packages,
        "rollout_api": True,
        "python": platform.python_version(),
        "sources": sources,
    }
    if args.baseline_wheel:
        data["baseline"] = compare_wheel(args.baseline_wheel)
    report = json.dumps(data)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
