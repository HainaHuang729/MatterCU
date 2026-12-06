"""Layer 0 data and provenance contracts for Symmetry & Invariant Solver (SIS, Issue #25)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from math import isfinite
from typing import Any, Literal

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

AnisotropyMode = Literal["isotropic", "anisotropic_2d", "anisotropic_3d"]
ScalingEvalStatus = Literal[
    "admissible_independent",
    "conditional_with_caveats",
    "circular_leakage_rejected",
    "unidentifiable",
    "falsified",
]
PairingChannelStatus = Literal[
    "crossing_found",
    "no_crossing",
    "nonmonotonic_multi_crossing",
    "competing_channels",
    "magnetic_instability_exceeded",
    "uncertain",
]
PhaseCoherenceStatus = Literal[
    "bounded_estimate",
    "unsupported_insufficient_physics",
    "no_pairing_instability",
]
HypothesisStatus = Literal["proposed_unproven", "refuted_in_regime", "conditionally_supported"]


def _freeze_wire(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _freeze_wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_freeze_wire(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in wire payload: {value!r}")
    return value


def _check_finite(name: str, value: float) -> float:
    val = float(value)
    if not isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _check_positive(name: str, value: float, *, allow_zero: bool = False) -> float:
    val = float(value)
    if not isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        op = ">=" if allow_zero else ">"
        raise ValueError(f"{name} must be finite and {op} 0, got {value!r}")
    return val


def _check_non_empty(name: str, value: str) -> str:
    txt = str(value).strip()
    if not txt:
        raise ValueError(f"{name} must be non-empty")
    return str(value)


@dataclass(frozen=True)
class DimensionVector:
    """Exact SI-base dimensional exponents [M, L, T, I, Theta] as rational strings or Fractions."""

    M: int | float | Fraction | str = 0
    L: int | float | Fraction | str = 0
    T: int | float | Fraction | str = 0
    I: int | float | Fraction | str = 0  # noqa: E741
    Theta: int | float | Fraction | str = 0

    def __post_init__(self) -> None:
        for axis in ("M", "L", "T", "I", "Theta"):
            frac = Fraction(getattr(self, axis)).limit_denominator(120)
            object.__setattr__(self, axis, str(frac))

    def as_fractions(self) -> tuple[Fraction, Fraction, Fraction, Fraction, Fraction]:
        return tuple(Fraction(getattr(self, a)) for a in ("M", "L", "T", "I", "Theta"))  # type: ignore[return-value]

    def is_dimensionless(self) -> bool:
        return all(f == 0 for f in self.as_fractions())

    def __mul__(self, other: DimensionVector) -> DimensionVector:
        a = self.as_fractions()
        b = other.as_fractions()
        return DimensionVector(*(x + y for x, y in zip(a, b)))

    def __truediv__(self, other: DimensionVector) -> DimensionVector:
        a = self.as_fractions()
        b = other.as_fractions()
        return DimensionVector(*(x - y for x, y in zip(a, b)))

    def __pow__(self, power: int | Fraction | str) -> DimensionVector:
        p = Fraction(power).limit_denominator(120)
        return DimensionVector(*(x * p for x in self.as_fractions()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingHypothesisSpec:
    """Versioned specification of a candidate scaling relation and its scope limits."""

    hypothesis_id: str
    citation: str
    proposed_alpha: float
    hypothesis_status: HypothesisStatus
    dimension_d: int
    geometry_factor: float
    active_site_convention: str
    u_convention: str
    tc_definition: str
    applicability_limits: tuple[str, ...]
    spec_sha256: str = ""

    def __post_init__(self) -> None:
        _check_non_empty("hypothesis_id", self.hypothesis_id)
        _check_non_empty("citation", self.citation)
        _check_positive("proposed_alpha", self.proposed_alpha)
        if self.hypothesis_status not in (
            "proposed_unproven",
            "refuted_in_regime",
            "conditionally_supported",
        ):
            raise ValueError(f"Unsupported hypothesis_status {self.hypothesis_status!r}")
        if self.dimension_d not in (1, 2, 3):
            raise ValueError(f"dimension_d must be 1, 2, or 3, got {self.dimension_d}")
        _check_positive("geometry_factor", self.geometry_factor)
        _check_non_empty("active_site_convention", self.active_site_convention)
        _check_non_empty("u_convention", self.u_convention)
        _check_non_empty("tc_definition", self.tc_definition)
        limits = tuple(str(x).strip() for x in self.applicability_limits if str(x).strip())
        if not limits:
            raise ValueError("applicability_limits must be non-empty")
        object.__setattr__(self, "applicability_limits", limits)
        payload = {
            "hypothesis_id": self.hypothesis_id,
            "citation": self.citation,
            "proposed_alpha": float(self.proposed_alpha),
            "hypothesis_status": self.hypothesis_status,
            "dimension_d": int(self.dimension_d),
            "geometry_factor": float(self.geometry_factor),
            "active_site_convention": self.active_site_convention,
            "u_convention": self.u_convention,
            "tc_definition": self.tc_definition,
            "applicability_limits": limits,
        }
        digest = canonical_hash(payload)
        if self.spec_sha256 and self.spec_sha256 != digest:
            raise ValueError("spec_sha256 does not match canonical payload")
        object.__setattr__(self, "spec_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ScalingEvaluationRecord:
    """Result of evaluating a candidate scaling invariant with uncertainty & leakage checks."""

    material_label: str
    hypothesis_id: str
    n_cp: float
    alpha_computed: float
    invariant_i: float
    alpha_uncertainty: float
    anisotropy_mode: AnisotropyMode
    active_sites_per_cell: float
    omega_cell_ang_pow_d: float
    omega_sc_ang_pow_d: float
    input_provenance: dict[str, str]
    applicability_caveats: tuple[str, ...]
    status: ScalingEvalStatus
    data_category: str = "analytical_benchmark"

    def __post_init__(self) -> None:
        _check_non_empty("material_label", self.material_label)
        _check_non_empty("hypothesis_id", self.hypothesis_id)
        _check_positive("n_cp", self.n_cp)
        _check_positive("alpha_computed", self.alpha_computed)
        _check_positive("invariant_i", self.invariant_i)
        _check_positive("alpha_uncertainty", self.alpha_uncertainty, allow_zero=True)
        _check_positive("active_sites_per_cell", self.active_sites_per_cell)
        _check_positive("omega_cell_ang_pow_d", self.omega_cell_ang_pow_d)
        _check_positive("omega_sc_ang_pow_d", self.omega_sc_ang_pow_d)
        validate_data_category(self.data_category)
        if self.anisotropy_mode not in ("isotropic", "anisotropic_2d", "anisotropic_3d"):
            raise ValueError(f"Invalid anisotropy_mode {self.anisotropy_mode!r}")
        if self.status not in (
            "admissible_independent",
            "conditional_with_caveats",
            "circular_leakage_rejected",
            "unidentifiable",
            "falsified",
        ):
            raise ValueError(f"Invalid status {self.status!r}")
        object.__setattr__(
            self, "input_provenance", {str(k): str(v) for k, v in self.input_provenance.items()}
        )
        object.__setattr__(self, "applicability_caveats", tuple(str(x) for x in self.applicability_caveats))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class EquivalenceClassReport:
    """Symbolic null-space, Fisher SVD, and profile-likelihood identifiability report."""

    parameter_names: tuple[str, ...]
    jacobian_rank: int
    null_space_basis: tuple[tuple[float, ...], ...]
    fisher_singular_values: tuple[float, ...]
    identified_directions: tuple[dict[str, float], ...]
    unidentifiable_directions: tuple[dict[str, float], ...]
    profile_bounds: dict[str, dict[str, Any]]
    admissible_family_note: str

    def __post_init__(self) -> None:
        names = tuple(str(x) for x in self.parameter_names)
        if not names:
            raise ValueError("parameter_names must be non-empty")
        object.__setattr__(self, "parameter_names", names)
        if self.jacobian_rank < 0 or self.jacobian_rank > len(names):
            raise ValueError("jacobian_rank out of bounds")
        object.__setattr__(
            self,
            "null_space_basis",
            tuple(tuple(_check_finite("null_entry", v) for v in row) for row in self.null_space_basis),
        )
        object.__setattr__(
            self,
            "fisher_singular_values",
            tuple(_check_positive("sv", v, allow_zero=True) for v in self.fisher_singular_values),
        )
        object.__setattr__(self, "identified_directions", tuple(dict(d) for d in self.identified_directions))
        object.__setattr__(
            self, "unidentifiable_directions", tuple(dict(d) for d in self.unidentifiable_directions)
        )
        object.__setattr__(self, "profile_bounds", _freeze_wire(self.profile_bounds))
        _check_non_empty("admissible_family_note", self.admissible_family_note)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class CrystalSymmetryReport:
    """Detected spatial, magnetic, and Hamiltonian point-group symmetry."""

    material_label: str
    point_group: str
    num_operations: int
    operation_names: tuple[str, ...]
    has_inversion: bool
    has_time_reversal: bool
    double_group_soc: bool
    symmetry_breaking_sources: tuple[str, ...]
    max_crystal_error: float
    max_hamiltonian_error: float | None = None

    def __post_init__(self) -> None:
        _check_non_empty("material_label", self.material_label)
        _check_non_empty("point_group", self.point_group)
        if self.num_operations < 1:
            raise ValueError("num_operations must be >= 1")
        object.__setattr__(self, "operation_names", tuple(str(x) for x in self.operation_names))
        object.__setattr__(
            self, "symmetry_breaking_sources", tuple(str(x) for x in self.symmetry_breaking_sources)
        )
        _check_positive("max_crystal_error", self.max_crystal_error, allow_zero=True)
        if self.max_hamiltonian_error is not None:
            _check_positive("max_hamiltonian_error", self.max_hamiltonian_error, allow_zero=True)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ProjectorAuditRecord:
    """Numerical & algebraic audit of irrep projectors against full pairing/single-particle kernels."""

    point_group: str
    irreps: tuple[str, ...]
    irrep_dimensions: dict[str, int]
    hermiticity_error: float
    idempotence_error: float
    orthogonality_error: float
    completeness_error: float
    commutation_error: float
    full_vs_block_eigen_error: float
    near_degeneracies: tuple[dict[str, Any], ...]
    symmetry_mixing_map: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_non_empty("point_group", self.point_group)
        object.__setattr__(self, "irreps", tuple(str(x) for x in self.irreps))
        object.__setattr__(
            self, "irrep_dimensions", {str(k): int(v) for k, v in self.irrep_dimensions.items()}
        )
        for name in (
            "hermiticity_error",
            "idempotence_error",
            "orthogonality_error",
            "completeness_error",
            "commutation_error",
            "full_vs_block_eigen_error",
        ):
            _check_positive(name, getattr(self, name), allow_zero=True)
        object.__setattr__(self, "near_degeneracies", tuple(_freeze_wire(d) for d in self.near_degeneracies))
        object.__setattr__(
            self,
            "symmetry_mixing_map",
            {str(k): tuple(str(v) for v in vs) for k, vs in self.symmetry_mixing_map.items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class PairingHamiltonianContract:
    """Provenance contract declaring Hamiltonian, interaction convention, and vertex approximations."""

    model_id: str
    hamiltonian_source: str
    orbital_labels: tuple[str, ...]
    u_ev: float
    jh_ev: float
    filling: float
    approximation_regime: str
    interaction_convention: str
    double_counting: str
    dmft_vertex_disclaimer: str
    data_category: str = "synthetic"

    def __post_init__(self) -> None:
        _check_non_empty("model_id", self.model_id)
        _check_non_empty("hamiltonian_source", self.hamiltonian_source)
        labels = tuple(str(x) for x in self.orbital_labels)
        if not labels:
            raise ValueError("orbital_labels must be non-empty")
        object.__setattr__(self, "orbital_labels", labels)
        _check_positive("u_ev", self.u_ev, allow_zero=True)
        _check_positive("jh_ev", self.jh_ev, allow_zero=True)
        _check_positive("filling", self.filling, allow_zero=True)
        _check_non_empty("approximation_regime", self.approximation_regime)
        _check_non_empty("interaction_convention", self.interaction_convention)
        _check_non_empty("double_counting", self.double_counting)
        _check_non_empty("dmft_vertex_disclaimer", self.dmft_vertex_disclaimer)
        validate_data_category(self.data_category)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class CoherenceLengthReport:
    """Separated microscopic pair size, GL coherence tensor, and phase-correlation lengths."""

    xi_pair_ang: dict[str, float]
    xi_gl_ang: dict[str, float]
    xi_phase_ang: dict[str, float] | None
    anisotropy_ratio_ab: float
    anisotropy_ratio_ac: float | None
    uncertainty_note: str
    distinct_scales_note: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "xi_pair_ang",
            {str(k): _check_positive(f"xi_pair_{k}", v) for k, v in self.xi_pair_ang.items()},
        )
        object.__setattr__(
            self, "xi_gl_ang", {str(k): _check_positive(f"xi_gl_{k}", v) for k, v in self.xi_gl_ang.items()}
        )
        if self.xi_phase_ang is not None:
            object.__setattr__(
                self,
                "xi_phase_ang",
                {str(k): _check_positive(f"xi_phase_{k}", v) for k, v in self.xi_phase_ang.items()},
            )
        _check_positive("anisotropy_ratio_ab", self.anisotropy_ratio_ab)
        if self.anisotropy_ratio_ac is not None:
            _check_positive("anisotropy_ratio_ac", self.anisotropy_ratio_ac)
        _check_non_empty("uncertainty_note", self.uncertainty_note)
        _check_non_empty("distinct_scales_note", self.distinct_scales_note)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class PairingChannelResult:
    """Symmetry-resolved linearized gap temperature scan and crossing result."""

    irrep: str
    parity: Literal["even_singlet", "odd_triplet", "mixed"]
    temperatures_k: tuple[float, ...]
    lambdas: tuple[float, ...]
    max_residual: float
    status: PairingChannelStatus
    t_pair_k: float | None = None
    crossings_k: tuple[float, ...] = ()
    eigenvector_subspace_overlap_min: float = 1.0
    coherence_lengths: CoherenceLengthReport | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        _check_non_empty("irrep", self.irrep)
        if self.parity not in ("even_singlet", "odd_triplet", "mixed"):
            raise ValueError(f"Invalid parity {self.parity!r}")
        ts = tuple(_check_positive("T", v) for v in self.temperatures_k)
        ls = tuple(_check_finite("lambda", v) for v in self.lambdas)
        if len(ts) != len(ls) or not ts:
            raise ValueError("temperatures_k and lambdas must have equal non-zero length")
        object.__setattr__(self, "temperatures_k", ts)
        object.__setattr__(self, "lambdas", ls)
        _check_positive("max_residual", self.max_residual, allow_zero=True)
        if self.status not in (
            "crossing_found",
            "no_crossing",
            "nonmonotonic_multi_crossing",
            "competing_channels",
            "magnetic_instability_exceeded",
            "uncertain",
        ):
            raise ValueError(f"Invalid status {self.status!r}")
        if self.t_pair_k is not None:
            _check_positive("t_pair_k", self.t_pair_k, allow_zero=True)
        object.__setattr__(
            self, "crossings_k", tuple(_check_positive("crossing", v) for v in self.crossings_k)
        )
        _check_positive(
            "eigenvector_subspace_overlap_min", self.eigenvector_subspace_overlap_min, allow_zero=True
        )

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class PhaseCoherenceReport:
    """Separated T_pair, bare/KT-RG superfluid stiffness, 3D crossover, and bounded Tc estimate."""

    temperatures_k: tuple[float, ...]
    diamagnetic_weight: tuple[float, ...]
    paramagnetic_response: tuple[float, ...]
    rho_s_bare_ev: tuple[float, ...]
    rho_s_rg_ev: tuple[float, ...]
    normal_state_ward_error: float
    twist_vs_response_error: float
    t_pair_k: float | None
    t_bkt_bare_k: float | None
    t_bkt_rg_k: float | None
    t_phase_3d_k: float | None
    t_c_est_k: float | None
    t_c_bounds_k: tuple[float, float] | None
    tc_definition: str
    vortex_core_sensitivity_k: tuple[float, float] | None
    status: PhaseCoherenceStatus
    notes: str = ""

    def __post_init__(self) -> None:
        ts = tuple(_check_positive("T", v) for v in self.temperatures_k)
        for attr in ("diamagnetic_weight", "paramagnetic_response", "rho_s_bare_ev", "rho_s_rg_ev"):
            vals = tuple(_check_finite(attr, v) for v in getattr(self, attr))
            if len(vals) != len(ts):
                raise ValueError(f"{attr} length mismatch vs temperatures_k")
            object.__setattr__(self, attr, vals)
        object.__setattr__(self, "temperatures_k", ts)
        _check_positive("normal_state_ward_error", self.normal_state_ward_error, allow_zero=True)
        _check_positive("twist_vs_response_error", self.twist_vs_response_error, allow_zero=True)
        if self.t_c_bounds_k is not None:
            lo, hi = float(self.t_c_bounds_k[0]), float(self.t_c_bounds_k[1])
            if not (isfinite(lo) and isfinite(hi) and 0.0 <= lo <= hi):
                raise ValueError("t_c_bounds_k must satisfy 0 <= lo <= hi")
            object.__setattr__(self, "t_c_bounds_k", (lo, hi))
        if self.vortex_core_sensitivity_k is not None:
            lo, hi = float(self.vortex_core_sensitivity_k[0]), float(self.vortex_core_sensitivity_k[1])
            if not (isfinite(lo) and isfinite(hi) and 0.0 <= lo <= hi):
                raise ValueError("vortex_core_sensitivity_k must satisfy 0 <= lo <= hi")
            object.__setattr__(self, "vortex_core_sensitivity_k", (lo, hi))
        _check_non_empty("tc_definition", self.tc_definition)
        if self.status not in (
            "bounded_estimate",
            "unsupported_insufficient_physics",
            "no_pairing_instability",
        ):
            raise ValueError(f"Invalid status {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class InvariantDiscoveryReport:
    """Dimensionless Buckingham Pi, controlled sweep, frozen holdout & falsification summary."""

    buckingham_pi_names: tuple[str, ...]
    buckingham_pi_matrix: tuple[tuple[int, ...], ...]
    sweep_summary: dict[str, Any]
    model_comparisons: tuple[dict[str, Any], ...]
    holdout_evaluations: tuple[dict[str, Any], ...]
    leakage_audit: dict[str, Any]
    negative_results: tuple[dict[str, Any], ...]
    verdict: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "buckingham_pi_names", tuple(str(x) for x in self.buckingham_pi_names))
        object.__setattr__(
            self,
            "buckingham_pi_matrix",
            tuple(tuple(int(v) for v in row) for row in self.buckingham_pi_matrix),
        )
        object.__setattr__(self, "sweep_summary", _freeze_wire(self.sweep_summary))
        object.__setattr__(self, "model_comparisons", tuple(_freeze_wire(m) for m in self.model_comparisons))
        object.__setattr__(
            self, "holdout_evaluations", tuple(_freeze_wire(h) for h in self.holdout_evaluations)
        )
        object.__setattr__(self, "leakage_audit", _freeze_wire(self.leakage_audit))
        object.__setattr__(self, "negative_results", tuple(_freeze_wire(n) for n in self.negative_results))
        _check_non_empty("verdict", self.verdict)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class SISPlanSpec:
    """Execution plan and resource/anti-leakage contract for MatterCU-SIS."""

    plan_id: str
    material_family: str
    blind_mode: bool
    tolerances: dict[str, float]
    stages: tuple[str, ...]
    hpc_budget: dict[str, Any]
    slurm_preview: dict[str, Any]
    anti_leakage_rules: tuple[str, ...]
    plan_sha256: str = ""

    def __post_init__(self) -> None:
        _check_non_empty("plan_id", self.plan_id)
        _check_non_empty("material_family", self.material_family)
        object.__setattr__(
            self, "tolerances", {str(k): _check_positive(k, v) for k, v in self.tolerances.items()}
        )
        object.__setattr__(self, "stages", tuple(str(s) for s in self.stages))
        object.__setattr__(self, "hpc_budget", _freeze_wire(self.hpc_budget))
        object.__setattr__(self, "slurm_preview", _freeze_wire(self.slurm_preview))
        object.__setattr__(self, "anti_leakage_rules", tuple(str(r) for r in self.anti_leakage_rules))
        payload = {
            "plan_id": self.plan_id,
            "material_family": self.material_family,
            "blind_mode": bool(self.blind_mode),
            "tolerances": self.tolerances,
            "stages": self.stages,
            "hpc_budget": self.hpc_budget,
            "slurm_preview": self.slurm_preview,
            "anti_leakage_rules": self.anti_leakage_rules,
        }
        digest = canonical_hash(payload)
        if self.plan_sha256 and self.plan_sha256 != digest:
            raise ValueError("plan_sha256 mismatch")
        object.__setattr__(self, "plan_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class SISRunReport:
    """Full sealed Issue #25 SIS pilot report separating deterministic physics from runtime telemetry."""

    schema: str
    issue: str
    data_category: str
    blind_mode: bool
    plan: SISPlanSpec
    p0_symbolic: dict[str, Any]
    p0_symmetry: dict[str, Any]
    p1_pairing: dict[str, Any]
    p1_phase_coherence: dict[str, Any]
    p1_p2_discovery: InvariantDiscoveryReport
    sc0_validation_only_audit: dict[str, Any]
    conclusions: tuple[str, ...]
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        _check_non_empty("schema", self.schema)
        _check_non_empty("issue", self.issue)
        validate_data_category(self.data_category)
        if not self.blind_mode:
            raise ProvenanceViolationError(
                "SISRunReport in Issue #25 benchmark mode requires blind_mode=True"
            )
        object.__setattr__(self, "p0_symbolic", _freeze_wire(self.p0_symbolic))
        object.__setattr__(self, "p0_symmetry", _freeze_wire(self.p0_symmetry))
        object.__setattr__(self, "p1_pairing", _freeze_wire(self.p1_pairing))
        object.__setattr__(self, "p1_phase_coherence", _freeze_wire(self.p1_phase_coherence))
        object.__setattr__(self, "sc0_validation_only_audit", _freeze_wire(self.sc0_validation_only_audit))
        object.__setattr__(self, "conclusions", tuple(str(c) for c in self.conclusions))
        object.__setattr__(self, "runtime_telemetry", _freeze_wire(self.runtime_telemetry))
        scientific_payload = {
            "schema": self.schema,
            "issue": self.issue,
            "data_category": self.data_category,
            "blind_mode": self.blind_mode,
            "plan": self.plan.to_dict(),
            "p0_symbolic": self.p0_symbolic,
            "p0_symmetry": self.p0_symmetry,
            "p1_pairing": self.p1_pairing,
            "p1_phase_coherence": self.p1_phase_coherence,
            "p1_p2_discovery": self.p1_p2_discovery.to_dict(),
            "sc0_validation_only_audit": self.sc0_validation_only_audit,
            "conclusions": self.conclusions,
        }
        digest = canonical_hash(scientific_payload)
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "AnisotropyMode",
    "CoherenceLengthReport",
    "CrystalSymmetryReport",
    "DimensionVector",
    "EquivalenceClassReport",
    "HypothesisStatus",
    "InvariantDiscoveryReport",
    "PairingChannelResult",
    "PairingChannelStatus",
    "PairingHamiltonianContract",
    "PhaseCoherenceReport",
    "PhaseCoherenceStatus",
    "ProjectorAuditRecord",
    "SISPlanSpec",
    "SISRunReport",
    "ScalingEvalStatus",
    "ScalingEvaluationRecord",
    "ScalingHypothesisSpec",
]
