"""Probe importable libraries for ``lib.*`` facts."""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import PackageNotFoundError, version

from phyai.utils.logging import get_logger

logger = get_logger(__name__)

MCFLASHINFER_PREFILLS = {
    (half, head_dim): (
        "mcflashinfer"
        if (half, head_dim) == ("bf16", 256)
        else f"mcflashinfer_prefill_{half}_{head_dim}"
    )
    for half in ("bf16", "fp16")
    for head_dim in (64, 128, 256)
}
_MCFLASHINFER_AOT_PREFILLS = {
    name: signature for signature, name in MCFLASHINFER_PREFILLS.items()
}
_MCFLASHINFER_AOT_LIBS = {*_MCFLASHINFER_AOT_PREFILLS, "mcflashinfer_norm"}

#: Library fact name -> distribution name, where they differ.
_DISTRIBUTIONS = {
    "flashinfer": "flashinfer-python",
    **dict.fromkeys(_MCFLASHINFER_AOT_LIBS, "flashinfer"),
    "phyai_kernel": "phyai-kernel",
    "fla": "flash-linear-attention",
    "flash_qla": "flash-qla",
    "humming": "humming-kernels",
    "torch_npu_fused_infer_attention_score": "torch-npu",
}

#: Import name -> module whose ``available()`` probes it, for libraries that
#: phyai reaches only through phyai_kernel and must not import itself.
_DELEGATED_PROBES = {
    "aiter": "phyai_kernel.aiter.availability",
    # Iluvatar paged attention loads libcuinfer from the CoreX toolkit.
    "iluvatar": "phyai_kernel.iluvatar.availability",
}

#: Ascend capability names -> torch_npu operator that provides them. Probes
#: read only an already-imported module so a selector never initializes a
#: second vendor runtime.
_TORCH_NPU_PROBES = {
    "torch_npu": "npu_rms_norm",
    "torch_npu_fused_infer_attention_score": "npu_fused_infer_attention_score",
    "torch_npu_swiglu": "npu_swiglu",
    "torch_npu_gelu_mul": "npu_gelu_mul",
    "torch_npu_rotary_mul": "npu_rotary_mul",
    "torch_npu_gemma_rms_norm": "npu_gemma_rms_norm",
    "torch_npu_add_rms_norm_v2": "npu_add_rms_norm_v2",
    "torch_npu_dynamic_quant": "npu_dynamic_quant",
}

_probes: dict[str, bool] = {}


def _mcflashinfer_aot_available(name: str) -> bool:
    # Both distributions use the flashinfer import namespace.
    if not _distribution_version("mcflashinfer") or _distribution_version("flashinfer"):
        return False

    from flashinfer.jit import env

    uri = "norm"
    if name in _MCFLASHINFER_AOT_PREFILLS:
        import torch
        from flashinfer.jit import get_batch_prefill_uri
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        if not callable(BatchPrefillWithPagedKVCacheWrapper):
            return False
        half, head_dim = _MCFLASHINFER_AOT_PREFILLS[name]
        dt = torch.bfloat16 if half == "bf16" else torch.float16
        uri = get_batch_prefill_uri(
            "fa2", dt, dt, dt, torch.int32, head_dim, head_dim, 0, False, False, False
        )
    return (env.FLASHINFER_AOT_DIR / uri / f"{uri}.so").is_file()


def library_available(name: str) -> bool:
    """Return whether a library is usable, memoized for the process lifetime."""

    if name in _TORCH_NPU_PROBES:
        # Device initialization owns PrivateUse1 registration. Probing a CUDA
        # selector must not import a second vendor's runtime.
        op = _TORCH_NPU_PROBES[name]
        return callable(getattr(sys.modules.get("torch_npu"), op, None))
    cached = _probes.get(name)
    if cached is not None:
        return cached

    try:
        probe = _DELEGATED_PROBES.get(name)
        if name in _MCFLASHINFER_AOT_LIBS:
            if not _mcflashinfer_aot_available(name):
                raise ImportError(f"{name} AOT kernel unavailable")
        elif name == "phyai_kernel":
            # Preserve the capability check after making Triton exports lazy.
            importlib.import_module("phyai_kernel.triton")
        elif probe is None:
            importlib.import_module(name)
        elif not importlib.import_module(probe).available():
            raise ImportError(f"{probe}.available() returned False")
    except BaseException as exc:
        # Any import-time failure makes the library unavailable.
        logger.debug_rank0(
            "kernel: library %r is unavailable (%s: %s)", name, type(exc).__name__, exc
        )
        available = False
    else:
        logger.debug_rank0(
            "kernel: library %r is available (%s)",
            name,
            _distribution_version(name) or "unknown version",
        )
        available = True

    _probes[name] = available
    return available


def _distribution_version(import_name: str) -> str | None:
    try:
        return version(_DISTRIBUTIONS.get(import_name, import_name))
    except PackageNotFoundError:
        return None


def library_facts(
    names: frozenset[str] | set[str] | tuple[str, ...],
) -> dict[str, bool]:
    """Build ``lib.<name>`` facts for the requested import names."""

    return {f"lib.{name}": library_available(name) for name in names}


def reset_library_probes() -> None:
    """Clear cached library probes."""

    _probes.clear()


__all__ = [
    "library_available",
    "library_facts",
    "reset_library_probes",
]
