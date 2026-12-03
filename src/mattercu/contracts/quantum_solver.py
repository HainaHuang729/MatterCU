"""Layer 0 unified contracts for scalable quantum RIXS/XAS solvers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

VALID_QUANTUM_BACKENDS: tuple[str, ...] = (
    "dense",
    "schur",
    "lanczos",
    "matrix_free_fock",
    "edrixs_ni2o11",
)


def outgoing_weight(aggregation: str, count: int) -> float:
    """Statistical weight for each orthogonal outgoing analyser."""
    if count < 1 or aggregation not in ("mean", "sum"):
        raise ValueError("outgoing_aggregation must be 'mean' or 'sum' with at least one analyser")
    return 1.0 / count if aggregation == "mean" else 1.0


class MemoryBudgetExceededError(MemoryError):
    """Raised when a solver's estimated working memory exceeds the configured cap."""


@dataclass(frozen=True)
class SolverMemoryBudget:
    """Explicit pre-flight and actual memory accounting for a quantum RIXS solver."""

    max_memory_mb: float
    estimated_memory_mb: float
    hilbert_dim_init: int
    hilbert_dim_inter: int
    dense_matrix_mb_if_materialized: float
    exceeds_budget: bool
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SolverDiagnostics:
    """Measured convergence, residual, and memory provenance reported by a quantum solver."""

    backend: str
    hilbert_dim_init: int
    hilbert_dim_inter: int
    krylov_steps_used: int
    max_eigen_residual: float
    max_resolvent_residual: float
    materialized_dense_hamiltonian: bool
    memory_budget: SolverMemoryBudget
    truncation_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["truncation_notes"] = list(self.truncation_notes)
        return out


@runtime_checkable
class QuantumSolverProtocol(Protocol):
    """Unified forward RIXS/XAS solver interface shared across dense, Schur, and Krylov backends."""

    def compute_xas(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray: ...

    def compute_rixs_2d(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eloss_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        eps_out: Sequence[complex] | np.ndarray | Sequence[Sequence[complex]],
        intrinsic_fwhm_ev: float = 0.03,
        temperature_k: float = 300.0,
        exclude_gs_manifold_dim: int = 0,
        energy_cutoff_ev: float | None = None,
        *, outgoing_aggregation: str = "mean", bin_integrals: bool = False, exclude_pp_only: bool = False,
    ) -> np.ndarray: ...

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget: ...

    def solver_diagnostics(self) -> SolverDiagnostics: ...
