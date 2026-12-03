"""Layer 3/4 — Compute backends (NumPy, Numba JIT, JAX XLA/GPU, and batched RIXS)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "build_fock_solver": ("mattercu.backends.fock", "build_fock_solver"),
    "from_fock_tensors": ("mattercu.backends.fock", "from_fock_tensors"),
    "estimate_fock_resources": ("mattercu.backends.fock", "estimate"),
    "prepare_fock_operator": ("mattercu.backends.fock", "prepare"),
    "ResourceInventory": ("mattercu.backends.fock", "ResourceInventory"),
    "ResidentOperator": ("mattercu.backends.fock", "ResidentOperator"),
    "KrylovWorkspace": ("mattercu.backends.fock", "KrylovWorkspace"),
    "ScanBatchResult": ("mattercu.backends.fock", "ScanBatchResult"),
    "HAS_JAX": ("mattercu.backends.base", "HAS_JAX"),
    "HAS_NUMBA": ("mattercu.backends.base", "HAS_NUMBA"),
    "resolve_backend": ("mattercu.backends.base", "resolve_backend"),
    "JAXLLGSimulator": ("mattercu.backends.jax_backend", "JAXLLGSimulator"),
    "BatchCheckpointStore": ("mattercu.backends.batch_rixs", "BatchCheckpointStore"),
    "BatchRIXSExecutor": ("mattercu.backends.batch_rixs", "BatchRIXSExecutor"),
    "BatchRIXSResult": ("mattercu.backends.batch_rixs", "BatchRIXSResult"),
    "DLPackBuffer": ("mattercu.backends.batch_rixs", "DLPackBuffer"),
    "MemoryBudgetEstimate": ("mattercu.backends.batch_rixs", "MemoryBudgetEstimate"),
    "MixedPrecisionParityGate": ("mattercu.backends.batch_rixs", "MixedPrecisionParityGate"),
    "MixedPrecisionParityReport": ("mattercu.backends.batch_rixs", "MixedPrecisionParityReport"),
    "NumericalMode": ("mattercu.backends.batch_rixs", "NumericalMode"),
    "NumericalModeConfig": ("mattercu.backends.batch_rixs", "NumericalModeConfig"),
    "benchmark_ad_and_gpu_parity": ("mattercu.backends.batch_rixs", "benchmark_ad_and_gpu_parity"),
    "estimate_rixs_memory_budget": ("mattercu.backends.batch_rixs", "estimate_rixs_memory_budget"),
    "from_dlpack_capsule": ("mattercu.backends.batch_rixs", "from_dlpack_capsule"),
    "to_dlpack_capsule": ("mattercu.backends.batch_rixs", "to_dlpack_capsule"),
}

_SUBMODULES = frozenset({"base", "numba_backend", "jax_backend", "batch_rixs", "fock"})

__all__ = list(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_path, attr = _LAZY_MAP[name]
        val = getattr(importlib.import_module(mod_path), attr)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
