"""Layer 4 — Multi-fidelity emulators (ResMLP + Matérn-5/2 ARD-GP) and OOD native fallback."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "ValidatedNativeSolver": ("mattercu.emulator.multi_fidelity", "ValidatedNativeSolver"),
    "conformal_quantile": ("mattercu.emulator.multi_fidelity", "conformal_quantile"),
    "EmulatorPrediction": ("mattercu.emulator.multi_fidelity", "EmulatorPrediction"),
    "ExcitationChannel": ("mattercu.emulator.multi_fidelity", "ExcitationChannel"),
    "FidelitySpec": ("mattercu.emulator.multi_fidelity", "FidelitySpec"),
    "FidelityTier": ("mattercu.emulator.multi_fidelity", "FidelityTier"),
    "IncompatibleFidelityError": ("mattercu.emulator.multi_fidelity", "IncompatibleFidelityError"),
    "LocalARDGPResidual": ("mattercu.emulator.multi_fidelity", "LocalARDGPResidual"),
    "MultiFidelityRIXSEmulator": ("mattercu.emulator.multi_fidelity", "MultiFidelityRIXSEmulator"),
    "OODGate": ("mattercu.emulator.multi_fidelity", "OODGate"),
    "OutOfDistributionError": ("mattercu.emulator.multi_fidelity", "OutOfDistributionError"),
    "ParameterBounds": ("mattercu.emulator.multi_fidelity", "ParameterBounds"),
    "PhysicsConstrainedSpectralRepresentation": ("mattercu.emulator.multi_fidelity", "PhysicsConstrainedSpectralRepresentation"),
    "ResMLPBackbone": ("mattercu.emulator.multi_fidelity", "ResMLPBackbone"),
    "SplitIsolationContract": ("mattercu.emulator.multi_fidelity", "SplitIsolationContract"),
    "SplitLeakageError": ("mattercu.emulator.multi_fidelity", "SplitLeakageError"),
    "generate_qmc_design": ("mattercu.emulator.multi_fidelity", "generate_qmc_design"),
    "run_closed_loop_verification": ("mattercu.emulator.multi_fidelity", "run_closed_loop_verification"),
    "select_active_learning_batch": ("mattercu.emulator.multi_fidelity", "select_active_learning_batch"),
    "validate_fidelity_compatibility": ("mattercu.emulator.multi_fidelity", "validate_fidelity_compatibility"),
    # General GP surrogates & BO
    "BayesianOptimizationResult": ("mattercu.uncertainty", "BayesianOptimizationResult"),
    "BayesianOptimizer": ("mattercu.uncertainty", "BayesianOptimizer"),
    "GaussianProcessSurrogate": ("mattercu.uncertainty", "GaussianProcessSurrogate"),
    "SurrogateUQ": ("mattercu.uncertainty", "SurrogateUQ"),
}

_SUBMODULES = frozenset({"multi_fidelity"})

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
