"""Layer 0 lightweight Gravity-inspired Quantum Monte Carlo (GQMC) contracts for Issue #30."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

QMCStatus = Literal[
    "baseline",
    "validated_optimization",
    "research_hypothesis",
    "unsupported",
]

SignRegime = Literal[
    "sign_free_attractive_balanced",
    "sign_free_bipartite_half_filling",
    "sign_problem_doped_repulsive",
    "free_fermion_control",
]

UpdateStrategy = Literal[
    "full_recompute",
    "sherman_morrison_rank1",
    "woodbury_delayed_gemm",
]

_VALID_STATUSES = frozenset({"baseline", "validated_optimization", "research_hypothesis", "unsupported"})
_VALID_SIGN_REGIMES = frozenset(
    {
        "sign_free_attractive_balanced",
        "sign_free_bipartite_half_filling",
        "sign_problem_doped_repulsive",
        "free_fermion_control",
    }
)
_VALID_UPDATES = frozenset({"full_recompute", "sherman_morrison_rank1", "woodbury_delayed_gemm"})

_NON_SCIENTIFIC_KEYS = frozenset(
    {
        "runtime_telemetry",
        "scientific_payload_sha256",
        "code_commit",
        "wall_time_s",
        "sweep_rate_per_s",
        "ess_per_second",
        "ess_pair_sf_per_second",
        "direct_wall_s",
        "fft_wall_s",
        "fft_faster_than_direct",
        "peak_rss_mb",
        "cache_hits",
        "all_stages_cached",
        "out_h5_path",
        "out_json_path",
        "cache_dir",
    }
)


def _freeze_wire(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _freeze_wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_freeze_wire(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in GQMC wire payload: {value!r}")
    return value


def _strip_telemetry(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _strip_telemetry(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _strip_telemetry(v) for k, v in value.items() if str(k) not in _NON_SCIENTIFIC_KEYS}
    if isinstance(value, (tuple, list)):
        return [_strip_telemetry(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in GQMC scientific payload: {value!r}")
    return value


def compute_gqmc_scientific_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash stripping runtime/timing/throughput/RSS telemetry."""
    return canonical_hash(_strip_telemetry(payload))


def _req_str(name: str, val: str) -> str:
    s = str(val).strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


def _req_finite(name: str, val: float) -> float:
    f = float(val)
    if not isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


@dataclass(frozen=True)
class QMCBackendSpec:
    """Unified reproducible QMC configuration specification (GQ0)."""

    run_id: str
    hamiltonian_family: str
    lattice_shape: tuple[int, int]
    boundary_condition: Literal["pbc", "obc"]
    double_bond_convention: Literal["pbc_unique_edges", "pbc_standard_kspace", "obc"]
    t: float
    U: float
    mu: float
    beta: float
    dtau: float
    n_slices: int
    n_wrap: int
    update_strategy: UpdateStrategy
    delay_k: int
    n_warmup_sweeps: int
    n_meas_sweeps: int
    n_chains: int
    seeds: tuple[int, ...]
    sign_regime: SignRegime
    precision: str = "fp64"
    data_category: str = "synthetic"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        _req_str("run_id", self.run_id)
        _req_str("hamiltonian_family", self.hamiltonian_family)
        _req_str("precision", self.precision)
        if self.boundary_condition not in ("pbc", "obc"):
            raise ValueError(f"Invalid boundary_condition {self.boundary_condition!r}")
        if self.double_bond_convention not in ("pbc_unique_edges", "pbc_standard_kspace", "obc"):
            raise ValueError(f"Invalid double_bond_convention {self.double_bond_convention!r}")
        if self.update_strategy not in _VALID_UPDATES:
            raise ValueError(f"Invalid update_strategy {self.update_strategy!r}")
        if self.sign_regime not in _VALID_SIGN_REGIMES:
            raise ValueError(f"Invalid sign_regime {self.sign_regime!r}")
        lx, ly = int(self.lattice_shape[0]), int(self.lattice_shape[1])
        if lx < 1 or ly < 1:
            raise ValueError("lattice_shape entries must be >= 1")
        object.__setattr__(self, "lattice_shape", (lx, ly))
        for k in ("t", "U", "mu", "beta", "dtau"):
            object.__setattr__(self, k, _req_finite(k, getattr(self, k)))
        if self.beta <= 0.0 or self.dtau <= 0.0:
            raise ValueError("beta and dtau must be > 0")
        object.__setattr__(self, "n_slices", int(self.n_slices))
        object.__setattr__(self, "n_wrap", int(self.n_wrap))
        object.__setattr__(self, "delay_k", int(self.delay_k))
        object.__setattr__(self, "n_warmup_sweeps", int(self.n_warmup_sweeps))
        object.__setattr__(self, "n_meas_sweeps", int(self.n_meas_sweeps))
        object.__setattr__(self, "n_chains", int(self.n_chains))
        if self.n_slices < 1 or self.n_wrap < 1 or self.delay_k < 1 or self.n_meas_sweeps < 1:
            raise ValueError("n_slices, n_wrap, delay_k, n_meas_sweeps must be >= 1")
        if self.n_chains < 1:
            raise ValueError("n_chains must be >= 1")
        seeds = tuple(int(s) for s in self.seeds)
        if len(seeds) < self.n_chains:
            raise ValueError("seeds length must be >= n_chains")
        object.__setattr__(self, "seeds", seeds)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))

    def spec_sha256(self) -> str:
        return canonical_hash(self.to_dict())


@dataclass(frozen=True)
class QMCObservableEstimate:
    """Preregistered QMC observable estimate with MCSE, tau_int, ESS, and optional ED budget check."""

    name: str
    mean: float
    mcse: float
    tau_int: float
    ess: float
    n_chains: int
    n_samples_per_chain: int
    ed_reference: float | None = None
    trotter_budget: float | None = None
    within_budget: bool | None = None
    units: str = "model_units_t"

    def __post_init__(self) -> None:
        _req_str("name", self.name)
        _req_str("units", self.units)
        for k in ("mean", "mcse", "tau_int", "ess"):
            object.__setattr__(self, k, _req_finite(k, getattr(self, k)))
        if self.mcse < 0.0 or self.tau_int < 0.5 or self.ess < 0.0:
            raise ValueError("mcse >= 0, tau_int >= 0.5, ess >= 0 required")
        object.__setattr__(self, "n_chains", int(self.n_chains))
        object.__setattr__(self, "n_samples_per_chain", int(self.n_samples_per_chain))
        if self.ed_reference is not None:
            object.__setattr__(self, "ed_reference", _req_finite("ed_reference", self.ed_reference))
        if self.trotter_budget is not None:
            tb = _req_finite("trotter_budget", self.trotter_budget)
            if tb < 0.0:
                raise ValueError("trotter_budget must be >= 0")
            object.__setattr__(self, "trotter_budget", tb)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class QMCChainResult:
    """Single independent Markov chain statistics, Green-function drift audit, and timing."""

    seed: int
    mean_sign: float
    sign_mcse: float
    acceptance_rate: float
    max_green_drift: float
    observables: dict[str, float]
    wall_time_s: float
    sweep_rate_per_s: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", int(self.seed))
        for k in (
            "mean_sign",
            "sign_mcse",
            "acceptance_rate",
            "max_green_drift",
            "wall_time_s",
            "sweep_rate_per_s",
        ):
            object.__setattr__(self, k, _req_finite(k, getattr(self, k)))
        object.__setattr__(self, "observables", _freeze_wire(self.observables))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class GQMCStageCheck:
    """Verification gate for GQ0-GQ6 labeling baseline vs validated optimization vs research hypothesis."""

    check_id: str
    stage_id: str
    category: QMCStatus
    description: str
    passed: bool
    tolerance: float
    residual: float
    notes: str = ""

    def __post_init__(self) -> None:
        for k in ("check_id", "stage_id", "description"):
            _req_str(k, getattr(self, k))
        if self.category not in _VALID_STATUSES:
            raise ValueError(f"Invalid category {self.category!r}")
        tol = _req_finite("tolerance", self.tolerance)
        res = _req_finite("residual", self.residual)
        if tol < 0.0 or res < 0.0:
            raise ValueError("tolerance and residual must be >= 0")
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "residual", res)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class GQMCPilotReport:
    """Sealed, replayable Issue #30 MatterCU-GQMC report covering GQ0-GQ6."""

    experiment_id: str
    code_commit: str
    input_spec_sha256: str
    spec: QMCBackendSpec
    audit_gq0: dict[str, Any]
    ed_vs_dqmc_gq0: dict[str, Any]
    incremental_updates_gq1: dict[str, Any]
    hmc_gq2: dict[str, Any]
    long_range_fft_gq3: dict[str, Any]
    low_rank_audit_gq4: dict[str, Any]
    scaling_and_sign_gq5_gq6: dict[str, Any]
    checks: tuple[GQMCStageCheck, ...]
    stage_labels: dict[str, QMCStatus]
    schema_version: str = "gqmc_v1"
    claims_fmm_or_gpu_eliminates_sign_problem: bool = False
    claims_imaginary_or_hmc_time_is_real_dynamics: bool = False
    claims_toy_model_solves_real_material_tc: bool = False
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        for k in ("schema_version", "experiment_id", "code_commit", "input_spec_sha256"):
            _req_str(k, getattr(self, k))
        if self.claims_fmm_or_gpu_eliminates_sign_problem:
            raise ProvenanceViolationError(
                "FMM or GPU acceleration never eliminates the fermionic sign problem."
            )
        if self.claims_imaginary_or_hmc_time_is_real_dynamics:
            raise ProvenanceViolationError(
                "Imaginary-time QMC or fictitious HMC time must never be presented as real electron dynamics."
            )
        if self.claims_toy_model_solves_real_material_tc:
            raise ProvenanceViolationError(
                "Sign-free toy Hubbard QMC must never be claimed to solve real-material room-temperature Tc."
            )
        if self.input_spec_sha256 != self.spec.spec_sha256():
            raise ValueError("input_spec_sha256 mismatch against spec")
        for st in self.stage_labels.values():
            if st not in _VALID_STATUSES:
                raise ValueError(f"Invalid stage status {st!r}")
        for k in (
            "audit_gq0",
            "ed_vs_dqmc_gq0",
            "incremental_updates_gq1",
            "hmc_gq2",
            "long_range_fft_gq3",
            "low_rank_audit_gq4",
            "scaling_and_sign_gq5_gq6",
            "runtime_telemetry",
        ):
            object.__setattr__(self, k, _freeze_wire(getattr(self, k)))
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "stage_labels", {str(k): v for k, v in self.stage_labels.items()})
        scientific_payload = {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "input_spec_sha256": self.input_spec_sha256,
            "spec": self.spec.to_dict(),
            "audit_gq0": self.audit_gq0,
            "ed_vs_dqmc_gq0": self.ed_vs_dqmc_gq0,
            "incremental_updates_gq1": self.incremental_updates_gq1,
            "hmc_gq2": self.hmc_gq2,
            "long_range_fft_gq3": self.long_range_fft_gq3,
            "low_rank_audit_gq4": self.low_rank_audit_gq4,
            "scaling_and_sign_gq5_gq6": self.scaling_and_sign_gq5_gq6,
            "checks": [c.to_dict() for c in self.checks],
            "stage_labels": self.stage_labels,
            "claims_fmm_or_gpu_eliminates_sign_problem": self.claims_fmm_or_gpu_eliminates_sign_problem,
            "claims_imaginary_or_hmc_time_is_real_dynamics": self.claims_imaginary_or_hmc_time_is_real_dynamics,
            "claims_toy_model_solves_real_material_tc": self.claims_toy_model_solves_real_material_tc,
        }
        digest = compute_gqmc_scientific_hash(scientific_payload)
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "GQMCPilotReport",
    "GQMCStageCheck",
    "QMCBackendSpec",
    "QMCChainResult",
    "QMCObservableEstimate",
    "QMCStatus",
    "SignRegime",
    "UpdateStrategy",
    "compute_gqmc_scientific_hash",
]
