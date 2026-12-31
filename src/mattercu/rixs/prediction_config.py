"""Backward-compatibility re-export shim for `mattercu.contracts.prediction_config` (Issue #7)."""

from __future__ import annotations

from mattercu.contracts.rixs_channels import (
    ChannelSource as ChannelSource,
    MissingMicroscopicParameterError as MissingMicroscopicParameterError,
    PhononCouplingData as PhononCouplingData,
    ScanCondition as ScanCondition,
    SpectralBlock as SpectralBlock,
)

from mattercu.contracts.quantum_solver import (
    FockExecutionConfig as FockExecutionConfig,
    ProfiledQuantumSolver as ProfiledQuantumSolver,
    ResidentKrylovWorkspace as ResidentKrylovWorkspace,
    SolverProfileReport as SolverProfileReport,
    SolverResourcePlan as SolverResourcePlan,
)

import importlib
from typing import Any

_TARGET_MODULE = "mattercu.contracts.prediction_config"


def __getattr__(name: str) -> Any:
    mod = importlib.import_module(_TARGET_MODULE)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(importlib.import_module(_TARGET_MODULE))))
