"""Layer 5 Adaptive Ab-initio Convergence (AAC, Issue #23) package."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "AdaptivePhysicsConvergence": ("mattercu.aac.engine", "AdaptivePhysicsConvergence"),
    "build_aac_plan": ("mattercu.aac.pilot", "build_aac_plan"),
    "default_aac_dimensions": ("mattercu.aac.pilot", "default_aac_dimensions"),
    "plot_aac_convergence_summary": ("mattercu.aac.pilot", "plot_aac_convergence_summary"),
    "run_secno_aac_pilot": ("mattercu.aac.pilot", "run_secno_aac_pilot"),
    "verify_frozen_issue21_22_baseline": ("mattercu.aac.pilot", "verify_frozen_issue21_22_baseline"),
    "build_wannier_hamiltonian_from_shell_entry": (
        "mattercu.aac.levels",
        "build_wannier_hamiltonian_from_shell_entry",
    ),
    "evaluate_l0_dft_controls": ("mattercu.aac.levels", "evaluate_l0_dft_controls"),
    "evaluate_l1_wannier_and_screening": ("mattercu.aac.levels", "evaluate_l1_wannier_and_screening"),
    "evaluate_l2_active_space_ablation": ("mattercu.aac.levels", "evaluate_l2_active_space_ablation"),
    "evaluate_l3_dmft_and_solver_parity": ("mattercu.aac.levels", "evaluate_l3_dmft_and_solver_parity"),
    "evaluate_l4_dynamical_response": ("mattercu.aac.levels", "evaluate_l4_dynamical_response"),
    "evaluate_l5_l6_blind_and_holdout_evaluation": (
        "mattercu.aac.levels",
        "evaluate_l5_l6_blind_and_holdout_evaluation",
    ),
    "load_wannier_shells_archive": ("mattercu.aac.levels", "load_wannier_shells_archive"),
}

_SUBMODULES = frozenset({"engine", "levels", "pilot"})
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
