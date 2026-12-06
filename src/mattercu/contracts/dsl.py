"""Layer 0 lightweight Digital Superconductor Lab (DSL) contracts for Issue #29."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

EvidenceTier = Literal[
    "A_phenomenology",
    "B_microscopic_emergence",
    "C_material_prediction",
]

ObservableClaimLevel = Literal[
    "finite_cluster_pairing",
    "mean_field_instability",
    "thermodynamic_phase_transition",
    "macroscopic_electromagnetic_phenomenology",
    "experimental_zero_resistance_meissner",
]

StageVerificationStatus = Literal[
    "validated_in_domain",
    "finite_size_diagnostic_only",
    "phenomenological_reference_only",
    "pending_external_solver",
    "unsupported_in_regime",
]

EnsembleMode = Literal[
    "canonical_fixed_n",
    "grand_canonical_fixed_mu",
    "continuum_bcs",
    "continuum_gl_london",
]

EquilibriumRegime = Literal["equilibrium", "real_time_relaxational_tdgl"]

_VALID_TIERS = frozenset({"A_phenomenology", "B_microscopic_emergence", "C_material_prediction"})
_VALID_CLAIM_LEVELS = frozenset(
    {
        "finite_cluster_pairing",
        "mean_field_instability",
        "thermodynamic_phase_transition",
        "macroscopic_electromagnetic_phenomenology",
        "experimental_zero_resistance_meissner",
    }
)
_VALID_STATUSES = frozenset(
    {
        "validated_in_domain",
        "finite_size_diagnostic_only",
        "phenomenological_reference_only",
        "pending_external_solver",
        "unsupported_in_regime",
    }
)
_VALID_ENSEMBLES = frozenset(
    {"canonical_fixed_n", "grand_canonical_fixed_mu", "continuum_bcs", "continuum_gl_london"}
)
_VALID_EQUILIBRIUM = frozenset({"equilibrium", "real_time_relaxational_tdgl"})

_NON_SCIENTIFIC_KEYS = frozenset(
    {
        "runtime_telemetry",
        "scientific_payload_sha256",
        "code_commit",
        "wall_time_s",
        "peak_traced_memory_mb",
        "measured_peak_traced_mb",
        "peak_rss_mb",
        "cache_hits",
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
        raise ValueError(f"Non-finite float in DSL wire payload: {value!r}")
    return value


def _strip_telemetry(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _strip_telemetry(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _strip_telemetry(v) for k, v in value.items() if str(k) not in _NON_SCIENTIFIC_KEYS}
    if isinstance(value, (tuple, list)):
        return [_strip_telemetry(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in scientific payload: {value!r}")
    return value


def compute_dsl_scientific_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash after stripping runtime telemetry, commit, and local paths."""
    return canonical_hash(_strip_telemetry(payload))


def _req_str(name: str, val: str) -> str:
    s = str(val).strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


@dataclass(frozen=True)
class DSLExperimentSpec:
    """Reproducible virtual experiment specification covering model, ensemble, units, and budgets."""

    experiment_id: str
    evidence_tier: EvidenceTier
    hamiltonian_family: str
    lattice_geometry: str
    boundary_condition: str
    ensemble_mode: EnsembleMode
    particle_or_filling_spec: dict[str, Any]
    temperatures: tuple[float, ...]
    interaction_params: dict[str, Any]
    external_field: dict[str, Any]
    equilibrium_regime: EquilibriumRegime
    units: dict[str, str]
    random_seed: int
    solver_method: str
    domain_of_validity: str
    error_budget_target: dict[str, Any]
    resource_budget: dict[str, Any]
    data_category: str = "synthetic"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.evidence_tier not in _VALID_TIERS:
            raise ValueError(f"Invalid evidence_tier '{self.evidence_tier}'")
        if self.ensemble_mode not in _VALID_ENSEMBLES:
            raise ValueError(f"Invalid ensemble_mode '{self.ensemble_mode}'")
        if self.equilibrium_regime not in _VALID_EQUILIBRIUM:
            raise ValueError(f"Invalid equilibrium_regime '{self.equilibrium_regime}'")
        for k in (
            "experiment_id",
            "hamiltonian_family",
            "lattice_geometry",
            "boundary_condition",
            "solver_method",
            "domain_of_validity",
        ):
            _req_str(k, getattr(self, k))
        temps = tuple(float(t) for t in self.temperatures)
        if not temps or any((not isfinite(t)) or t < 0.0 for t in temps):
            raise ValueError("temperatures must be a non-empty sequence of finite non-negative numbers")
        object.__setattr__(self, "temperatures", temps)
        object.__setattr__(self, "random_seed", int(self.random_seed))
        for k in (
            "particle_or_filling_spec",
            "interaction_params",
            "external_field",
            "error_budget_target",
            "resource_budget",
        ):
            object.__setattr__(self, k, _freeze_wire(getattr(self, k)))
        object.__setattr__(
            self, "units", {str(k): _req_str(f"units.{k}", str(v)) for k, v in self.units.items()}
        )
        if "energy" not in self.units or "temperature" not in self.units:
            raise ValueError("units must explicitly declare 'energy' and 'temperature' conventions")

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))

    def spec_sha256(self) -> str:
        return canonical_hash(self.to_dict())


@dataclass(frozen=True)
class DSLValidationCheck:
    """Single quantitative analytical, independent-reference, or negative-control verification check."""

    check_id: str
    stage_id: str
    description: str
    passed: bool
    tolerance: float
    residual: float
    independent_reference: str
    notes: str = ""

    def __post_init__(self) -> None:
        for k in ("check_id", "stage_id", "description", "independent_reference"):
            _req_str(k, getattr(self, k))
        tol = float(self.tolerance)
        res = float(self.residual)
        if not (isfinite(tol) and tol >= 0.0 and isfinite(res) and res >= 0.0):
            raise ValueError("tolerance and residual must be finite and non-negative")
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "residual", res)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class DSLStageSummary:
    """Stage-level epistemic guardrail tagging evidence tier, claim ceiling, and open blockers."""

    stage_id: str
    title: str
    evidence_tier: EvidenceTier
    observable_claim_level: ObservableClaimLevel
    verification_status: StageVerificationStatus
    physical_claim_guardrail: str
    checks_passed: int
    checks_total: int
    blockers: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for k in ("stage_id", "title", "physical_claim_guardrail"):
            _req_str(k, getattr(self, k))
        if self.evidence_tier not in _VALID_TIERS:
            raise ValueError(f"Invalid evidence_tier '{self.evidence_tier}'")
        if self.observable_claim_level not in _VALID_CLAIM_LEVELS:
            raise ValueError(f"Invalid observable_claim_level '{self.observable_claim_level}'")
        if self.verification_status not in _VALID_STATUSES:
            raise ValueError(f"Invalid verification_status '{self.verification_status}'")
        cp = int(self.checks_passed)
        ct = int(self.checks_total)
        if cp < 0 or ct < 0 or cp > ct:
            raise ValueError(f"Invalid checks count {cp}/{ct}")
        object.__setattr__(self, "checks_passed", cp)
        object.__setattr__(self, "checks_total", ct)
        object.__setattr__(self, "blockers", tuple(str(x) for x in self.blockers))
        object.__setattr__(self, "limitations", tuple(str(x) for x in self.limitations))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class DSLPilotReport:
    """Sealed, replayable MatterCU Digital Superconductor Lab report (Issue #29)."""

    experiment_id: str
    code_commit: str
    input_spec_sha256: str
    spec: DSLExperimentSpec
    audit_dsl0: dict[str, Any]
    bcs_benchmark: dict[str, Any]
    hubbard_pairing_dsl1: dict[str, Any]
    coherence_stiffness_dsl2: dict[str, Any]
    electromagnetic_dsl3: dict[str, Any]
    transport_dynamics_dsl4: dict[str, Any]
    autonomous_dsl5: dict[str, Any]
    validation_checks: tuple[DSLValidationCheck, ...]
    stage_summaries: tuple[DSLStageSummary, ...]
    schema_version: str = "dsl_v1"
    macroscopic_tc_claimed_from_finite_ed: bool = False
    room_temp_ambient_material_claimed: bool = False
    phenomenology_used_as_microscopic_proof: bool = False
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        for k in ("schema_version", "experiment_id", "code_commit", "input_spec_sha256"):
            _req_str(k, getattr(self, k))
        if self.macroscopic_tc_claimed_from_finite_ed:
            raise ProvenanceViolationError(
                "Finite-cluster ED diagnostics must never be reported as macroscopic thermodynamic Tc."
            )
        if self.room_temp_ambient_material_claimed:
            raise ProvenanceViolationError(
                "Virtual Hamiltonian energy scales must never be promoted as ambient room-temperature materials."
            )
        if self.phenomenology_used_as_microscopic_proof:
            raise ProvenanceViolationError(
                "Tier A GL/London/TDGL phenomenology must never be claimed as proof of Tier B microscopic pairing."
            )
        expected_spec_sha = self.spec.spec_sha256()
        if self.input_spec_sha256 != expected_spec_sha:
            raise ValueError("input_spec_sha256 mismatch against spec")
        for k in (
            "audit_dsl0",
            "bcs_benchmark",
            "hubbard_pairing_dsl1",
            "coherence_stiffness_dsl2",
            "electromagnetic_dsl3",
            "transport_dynamics_dsl4",
            "autonomous_dsl5",
            "runtime_telemetry",
        ):
            object.__setattr__(self, k, _freeze_wire(getattr(self, k)))
        object.__setattr__(self, "validation_checks", tuple(self.validation_checks))
        object.__setattr__(self, "stage_summaries", tuple(self.stage_summaries))
        scientific_payload = {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "input_spec_sha256": self.input_spec_sha256,
            "spec": self.spec.to_dict(),
            "audit_dsl0": self.audit_dsl0,
            "bcs_benchmark": self.bcs_benchmark,
            "hubbard_pairing_dsl1": self.hubbard_pairing_dsl1,
            "coherence_stiffness_dsl2": self.coherence_stiffness_dsl2,
            "electromagnetic_dsl3": self.electromagnetic_dsl3,
            "transport_dynamics_dsl4": self.transport_dynamics_dsl4,
            "autonomous_dsl5": self.autonomous_dsl5,
            "validation_checks": [c.to_dict() for c in self.validation_checks],
            "stage_summaries": [s.to_dict() for s in self.stage_summaries],
            "macroscopic_tc_claimed_from_finite_ed": self.macroscopic_tc_claimed_from_finite_ed,
            "room_temp_ambient_material_claimed": self.room_temp_ambient_material_claimed,
            "phenomenology_used_as_microscopic_proof": self.phenomenology_used_as_microscopic_proof,
        }
        digest = compute_dsl_scientific_hash(scientific_payload)
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "DSLExperimentSpec",
    "DSLPilotReport",
    "DSLStageSummary",
    "DSLValidationCheck",
    "EnsembleMode",
    "EquilibriumRegime",
    "EvidenceTier",
    "ObservableClaimLevel",
    "StageVerificationStatus",
    "compute_dsl_scientific_hash",
]
