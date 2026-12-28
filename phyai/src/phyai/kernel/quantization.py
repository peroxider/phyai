"""Execution-profile and startup validation for quantization policies."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib import metadata
from typing import Any, Iterable

from phyai.kernel.types import KernelMode, KernelQuery, PhysicalSignature
from phyai.layers.quant.granularity import Granularity
from phyai.layers.quant.policy import quant_plan_payload
from phyai.layers.quant.scheme import QDType, QuantScheme

_ASCEND_950_ARCHES = frozenset({"ascend950", "ascend950dt", "ascend950pr"})
_FP8_QUERY_SHAPE = {"M": 1, "N": 128, "K": 128}
_FP8_SIGNATURE = PhysicalSignature(
    format="fp8_e4m3",
    granularity=Granularity.PER_CHANNEL.value,
    scale_dtype="fp32",
    storage_dtype="fp8_e4m3",
)


def _schemes(plan) -> Iterable[QuantScheme]:
    for rule in plan.rules:
        if rule.scheme is not None:
            yield rule.scheme
    if plan.default is not None:
        yield plan.default


def _online_fp8_schemes(
    plan, dtypes: tuple[QDType, ...] = (QDType.FP8_E4M3,)
) -> list[QuantScheme]:
    return [
        scheme
        for scheme in _schemes(plan)
        if scheme.online and scheme.weight.dtype in dtypes
    ]


def validate_policy_quantization(selector) -> None:
    """Fail fast when an Ascend policy requests an unavailable FP8 path.

    Device-aware validation is intentionally limited to Ascend: NVIDIA keeps
    its existing online paths, including Humming. For Ascend, an online FP8
    scheme must satisfy the dense E4M3 MVP contract and have at least one
    eligible GEMM row on the probed architecture. The selection trace is
    included so a missing operator or policy override is actionable.
    """

    plan = selector.policy.quant_plan
    if plan is None or selector.device is None:
        return
    if selector.device.vendor != "ascend":
        return
    schemes = _online_fp8_schemes(plan, (QDType.FP8_E4M3, QDType.FP8_E5M2))
    if not schemes:
        return

    from phyai.layers.quant.fp8 import validate_online_fp8_scheme

    arch = selector.device.arch
    if arch not in _ASCEND_950_ARCHES:
        raise ValueError(
            f"online FP8 quantization is unsupported on Ascend device "
            f"{selector.device.vendor}:{arch}; Ascend 950 "
            "(ascend950/ascend950dt/ascend950pr) is required"
        )
    for scheme in schemes:
        validate_online_fp8_scheme(scheme)

    query = KernelQuery.build(
        "gemm",
        device=selector.device,
        dtype={"input": "bf16", "output": "bf16", "weight": "fp8_e4m3"},
        quant=_FP8_SIGNATURE,
        shape=_FP8_QUERY_SHAPE,
        mode=KernelMode.EAGER,
    )
    trace = selector.explain(query)
    if trace.selected is None:
        raise RuntimeError(
            "online FP8 quantization has no eligible Ascend GEMM kernel on "
            f"{selector.device.vendor}:{arch} (dense W8A8 E4M3, BF16 I/O); "
            "ensure torch_npu with npu_dynamic_quant is available and the "
            "kernel policy does not exclude the Ascend row.\n" + trace.explain()
        )


def _distribution_version(*names: str) -> str | None:
    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _cann_version() -> str | None:
    if sys.modules.get("torch_npu") is None:
        return None
    try:
        from torch_npu.npu.utils import get_cann_version

        value = get_cann_version("CANN")
    except Exception:
        try:
            from torch_npu.utils.collect_env import get_cann_version

            value = get_cann_version()
        except Exception:
            return None
    return None if value in (None, "", "not known") else str(value)


def runtime_versions() -> dict[str, str | None]:
    """Return the runtime versions that can change FP8 execution semantics."""

    return {
        "torch": _distribution_version("torch"),
        "torch_npu": _distribution_version("torch_npu", "torch-npu"),
        "cann": _cann_version(),
    }


def _fp8_query(selector) -> KernelQuery:
    return KernelQuery.build(
        "gemm",
        device=selector.device,
        dtype={"input": "bf16", "output": "bf16", "weight": "fp8_e4m3"},
        quant=_FP8_SIGNATURE,
        shape=_FP8_QUERY_SHAPE,
        mode=KernelMode.EAGER,
    )


def quantization_profile(selector) -> dict[str, Any]:
    """Return the stable execution profile and its content digest.

    The digest binds the semantic quantization plan, probed device, key
    runtime versions, and the GEMM row selected for a dense FP8 query. RLinf
    pairs and Cosmos3 receipts can compare this digest to reject snapshots
    produced under a different execution configuration.
    """

    policy = selector.policy
    plan = policy.quant_plan
    device = selector.device
    payload: dict[str, Any] = {
        "version": 1,
        "kernel_policy": policy.version,
        "quantization": quant_plan_payload(plan) if plan is not None else None,
        "device": {
            "vendor": None if device is None else device.vendor,
            "arch": None if device is None else device.arch,
        },
        "runtime": runtime_versions(),
        "gemm_rows": [],
        "selected_gemm": None,
    }
    if plan is not None and device is not None and _online_fp8_schemes(plan):
        spec = selector.catalog.op("gemm")
        query = _fp8_query(selector)
        facts = selector.facts_for(query, spec)
        eligible, _ = selector.assess(spec, facts, KernelMode.EAGER)
        payload["gemm_rows"] = sorted(impl.kernel_id for impl in eligible)
        payload["selected_gemm"] = selector.explain(query).selected
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    payload["digest"] = hashlib.sha256(encoded).hexdigest()
    return payload


def quantization_profile_digest(selector) -> str:
    return str(quantization_profile(selector)["digest"])


def installed_quantization_profile() -> dict[str, Any] | None:
    """Return the profile of the installed selector, without creating one."""

    from phyai.kernel.bootstrap import get_installed_kernel_selector

    selector = get_installed_kernel_selector()
    if selector is None:
        return None
    return quantization_profile(selector)


def installed_quantization_profile_digest() -> str | None:
    profile = installed_quantization_profile()
    return None if profile is None else str(profile["digest"])


__all__ = [
    "installed_quantization_profile",
    "installed_quantization_profile_digest",
    "quantization_profile",
    "quantization_profile_digest",
    "runtime_versions",
    "validate_policy_quantization",
]
