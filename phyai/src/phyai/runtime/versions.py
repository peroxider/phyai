"""Collect the runtime software stack for reproducible reports."""

from __future__ import annotations

import torch

_ASCEND_COMPONENTS = ("CANN", "HCCL", "DRIVER", "OPP")


def runtime_versions(device: torch.device | str | None = None) -> dict[str, str | None]:
    """Return torch and, for NPU targets, torch_npu/CANN component versions.

    Missing NPU packages or failed version queries remain explicit ``None``
    entries instead of being omitted. Non-NPU targets report only torch.
    """

    versions: dict[str, str | None] = {"torch": str(torch.__version__)}
    if device is None:
        return versions
    target = str(device).strip().lower().split(":", 1)[0]
    if target != "npu":
        return versions

    versions["torch_npu"] = None
    for component in _ASCEND_COMPONENTS:
        versions[component] = None
    try:
        import torch_npu
        from torch_npu.npu.utils import get_cann_version
    except ImportError:
        return versions
    package_version = getattr(torch_npu, "__version__", None)
    versions["torch_npu"] = None if package_version is None else str(package_version)
    for component in _ASCEND_COMPONENTS:
        try:
            versions[component] = get_cann_version(component) or None
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            pass
    return versions


__all__ = ["runtime_versions"]
