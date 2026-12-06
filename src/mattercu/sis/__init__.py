"""MatterCU-SIS (Symmetry & Invariant Solver) — Issue #25."""

from mattercu.sis.coherence import PhaseCoherenceSolver, integrate_kt_rg
from mattercu.sis.discovery import InvariantDiscovery
from mattercu.sis.pairing import PairingKernelSolver, TightBindingBand, fermi_dirac, pairing_weight
from mattercu.sis.pilot import build_sis_plan, run_issue25_sis_pilot
from mattercu.sis.symbolic import (
    ANG_TO_M,
    ANG_TO_NM,
    EV_TO_J,
    FLUX_QUANTUM_T_ANG2,
    FLUX_QUANTUM_WB,
    KB_EV_PER_K,
    SymbolicInvariantEngine,
)
from mattercu.sis.symmetry import (
    SymmetryProjector,
    k_mesh_fractional,
    real_orbital_rotation,
    spin_half_rotation,
)

__all__ = [
    "ANG_TO_M",
    "ANG_TO_NM",
    "EV_TO_J",
    "FLUX_QUANTUM_T_ANG2",
    "FLUX_QUANTUM_WB",
    "KB_EV_PER_K",
    "InvariantDiscovery",
    "PairingKernelSolver",
    "PhaseCoherenceSolver",
    "SymbolicInvariantEngine",
    "SymmetryProjector",
    "TightBindingBand",
    "build_sis_plan",
    "fermi_dirac",
    "integrate_kt_rg",
    "k_mesh_fractional",
    "pairing_weight",
    "real_orbital_rotation",
    "run_issue25_sis_pilot",
    "spin_half_rotation",
]
