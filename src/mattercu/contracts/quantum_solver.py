"""Layer 0 unified contracts for scalable quantum RIXS/XAS solvers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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

    def __init__(self, *args, **details):
        super().__init__(*args)
        self.details = details


SEED_SCHEME = "seedsequence_philox_v1"


def sample_rng(root_seed: int, sample_id: int, purpose: int, stream_ids: Sequence[int] = ()) -> np.random.Generator:
    """An independently replayable stream for one model, sample and purpose."""
    sequence = np.random.SeedSequence(root_seed, spawn_key=(*stream_ids, sample_id, purpose))
    return np.random.Generator(np.random.Philox(sequence))


@dataclass(frozen=True)
class FockExecutionConfig:
    """Placement and accuracy policy for the matrix_free_fock algorithm."""

    backend: str = "numpy"
    device: str = "cpu"
    precision: str = "fp64"
    fallback: str = "error"
    max_peak_shift_ev: float = 0.005
    max_area_relative_error: float = 0.01
    max_polarization_relative_error: float = 0.01
    max_spectral_relative_error: float = 0.02
    dark_channel_atol: float = 1e-12
    eigen_tolerance: float = 1e-10
    resolvent_tolerance: float = 1e-8
    reuse_workspace: bool = True
    seed_scheme: str = SEED_SCHEME
    rhs_batch: int = 4
    allow_batch_reduction: bool = True
    memory_headroom: float = 0.15
    allow_unverified_fast: bool = False

    def __post_init__(self) -> None:
        if self.backend not in ("numpy", "cupy", "torch", "numba", "jax") or not self.device:
            raise ValueError("Expected a named Fock execution backend and device")
        if self.precision not in ("fp64", "mixed") or self.fallback not in ("error", "cpu_fp64"):
            raise ValueError("Expected fp64/mixed precision and error/cpu_fp64 fallback")
        if self.seed_scheme != SEED_SCHEME:
            raise ValueError(f"Unsupported seed scheme {self.seed_scheme}")
        if self.allow_unverified_fast:
            raise ValueError("allow_unverified_fast is incompatible with per-model Fock parity")
        if isinstance(self.rhs_batch, bool) or not isinstance(self.rhs_batch, int) or self.rhs_batch < 1 or not 0 <= self.memory_headroom < 1:
            raise ValueError("Expected positive integer rhs_batch and 0 <= memory_headroom < 1")
        for name in ("max_peak_shift_ev", "max_area_relative_error", "max_polarization_relative_error",
                     "max_spectral_relative_error", "dark_channel_atol", "eigen_tolerance", "resolvent_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SolverResourcePlan:
    """Byte counts for the simultaneously live allocations of a solver placement."""

    backend: str
    device: str
    precision: str
    hilbert_dim_init: int
    hilbert_dim_inter: int
    allocations_bytes: dict[str, int]
    memory_limit_bytes: int | None
    ranks: int = 1
    rhs_batch: int = 1
    krylov_steps: int = 96
    retained_states: int = 16
    host_allocations_bytes: dict[str, int] = field(default_factory=dict)
    host_limit_bytes: int | None = None
    checkpoint_bytes: int = 0
    checkpoint_limit_bytes: int | None = None
    memory_headroom: float = 0.

    @property
    def estimated_bytes(self) -> int:
        return sum(self.allocations_bytes.values())

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "estimated_bytes": self.estimated_bytes}


@dataclass
class SolverProfileReport:
    """Inclusive stage timings in seconds. None denotes an unavailable counter."""

    requested: FockExecutionConfig = field(default_factory=FockExecutionConfig)
    effective_backend: str = "numpy"
    effective_device: str = "cpu"
    effective_precision: str = "fp64"
    cold_context_s: float | None = None
    jit_s: float | None = None
    warmup_s: float | None = None
    file_io_s: float | None = None
    file_io_bytes: int | None = None
    shared_fs_io_s: float | None = None
    shared_fs_io_bytes: int | None = None
    basis_prep_s: float | None = None
    operator_prep_s: float | None = None
    h2d_s: float | None = None
    h2d_bytes: int | None = None
    d2h_s: float | None = None
    d2h_bytes: int | None = None
    eigensolve_s: float = 0.0
    matvec_count: int = 0
    matvec_s: float = 0.0
    dipole_count: int = 0
    dipole_s: float = 0.0
    krylov_steps: int = 0
    krylov_s: float = 0.0
    reorthogonalization_s: float = 0.0
    shifted_solves: int = 0
    shifted_solve_s: float = 0.0
    projected_eigensolves: int = 0
    projected_eigensolve_s: float = 0.0
    halo_s: float | None = None
    halo_bytes: int | None = None
    reduction_count: int | None = None
    reduction_s: float | None = None
    reduction_bytes: int | None = None
    parity_s: float | None = None
    parity_passed: bool | None = None
    fallback_s: float | None = None
    fallback_reason: str | None = None
    wall_time_s: float = 0.0
    rank_peak_rss_bytes: dict[int, int] = field(default_factory=dict)
    node_peak_rss_bytes: int | None = None
    device_used_bytes: dict[str, int] | None = None
    device_reserved_bytes: dict[str, int] | None = None
    peak_vram_bytes: dict[str, int] | None = None
    matvecs_per_s: float | None = None
    spectra_per_s: float | None = None
    overlap_s: float | None = None
    transport: str | None = None
    transport_mode: str | None = None
    ranks: int = 1
    local_compute_s: float | None = None
    exposed_comm_s: float | None = None
    comm_compute_ratio: float | None = None
    packed_projection_count: int = 0
    packed_projection_bytes: int = 0
    packed_projection_s: float | None = None
    decision_broadcast_s: float | None = None
    device_total_used_high_water_bytes: dict[str, int] | None = None
    strong_speedup: float | None = None
    strong_efficiency: float | None = None
    weak_efficiency: float | None = None
    problem_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class ProfiledQuantumSolver(Protocol):
    def resource_plan(self) -> SolverResourcePlan: ...
    def profile_report(self) -> SolverProfileReport: ...


@runtime_checkable
class ResidentKrylovWorkspace(Protocol):
    """Backend-owned workspace with caller-supplied output buffers."""

    def matmat_into(self, x: Any, out: Any, *, sector: str = "initial") -> None: ...
    def dipole_into(self, x: Any, out: Any, pol: Any, *, adjoint: bool = False) -> None: ...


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
    """Dense input records supplied sector matrices. Materialization includes a dense cluster
    built upstream by a solver adapter. Projected diagonalization refers to Ritz/Krylov space.
    """

    backend: str
    hilbert_dim_init: int
    hilbert_dim_inter: int
    krylov_steps_used: int
    max_eigen_residual: float
    max_resolvent_residual: float
    materialized_dense_hamiltonian: bool
    memory_budget: SolverMemoryBudget
    truncation_notes: tuple[str, ...] = ()
    dense_input: bool = False
    projected_diagonalization: bool = False
    omitted_thermal_states: int = 0
    omitted_thermal_population_upper_bound: float | None = None
    converged: bool = True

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
