"""Layer 0 lightweight predictive superconductivity validation loop (SC3) contracts for Issue #31."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal

from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

ValidationLevel = Literal[
    "numerical_verified",
    "model_validated",
    "material_blind_validated",
    "pending",
]

TcDefinition = Literal[
    "onset",
    "zero_resistance",
    "magnetization",
    "specific_heat",
    "no_sc_observed",
]

SplitRole = Literal["calibration", "sealed_holdout"]

PromotionStatus = Literal[
    "computational_candidate",
    "deferred",
    "excluded",
    "experimental_verification_required",
]

_VALID_LEVELS = frozenset({"numerical_verified", "model_validated", "material_blind_validated", "pending"})
_VALID_TC_DEFS = frozenset({"onset", "zero_resistance", "magnetization", "specific_heat", "no_sc_observed"})
_VALID_SPLITS = frozenset({"calibration", "sealed_holdout"})
_VALID_PROMOTIONS = frozenset(
    {
        "computational_candidate",
        "deferred",
        "excluded",
        "experimental_verification_required",
    }
)

_NON_SCIENTIFIC_KEYS = frozenset(
    {
        "runtime_telemetry",
        "scientific_payload_sha256",
        "code_commit",
        "wall_time_s",
        "elapsed_s",
        "peak_rss_mb",
        "cache_hits",
        "all_stages_cached",
        "out_h5_path",
        "out_json_path",
        "cache_dir",
    }
)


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


def _freeze_wire(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _freeze_wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_freeze_wire(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in SC3 wire payload: {value!r}")
    return value


def _strip_telemetry(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _strip_telemetry(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _strip_telemetry(v) for k, v in value.items() if str(k) not in _NON_SCIENTIFIC_KEYS}
    if isinstance(value, (tuple, list)):
        return [_strip_telemetry(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in SC3 scientific payload: {value!r}")
    return value


def compute_sc3_scientific_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash stripping runtime/timing/RSS/cache telemetry."""
    return canonical_hash(_strip_telemetry(payload))


@dataclass(frozen=True)
class SC3MaterialBenchmarkSpec:
    """Frozen experimental benchmark & accuracy budget specification for SC3 P0-A."""

    material_id: str
    formula: str
    crystal_structure: str
    pressure_gpa: float
    isotope: str
    sample_condition: str
    tc_definition: TcDefinition
    split: SplitRole
    tc_exp_k: float | None
    tc_exp_unc_k: float
    censoring_floor_k: float | None
    accuracy_target_rel: float
    compute_budget_core_hours: float
    literature_reference: str

    def __post_init__(self) -> None:
        for k in (
            "material_id",
            "formula",
            "crystal_structure",
            "isotope",
            "sample_condition",
            "literature_reference",
        ):
            _req_str(k, getattr(self, k))
        if self.tc_definition not in _VALID_TC_DEFS:
            raise ValueError(f"Invalid tc_definition {self.tc_definition!r}")
        if self.split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split {self.split!r}")
        object.__setattr__(self, "pressure_gpa", _req_finite("pressure_gpa", self.pressure_gpa))
        object.__setattr__(self, "tc_exp_unc_k", _req_finite("tc_exp_unc_k", self.tc_exp_unc_k))
        object.__setattr__(
            self, "accuracy_target_rel", _req_finite("accuracy_target_rel", self.accuracy_target_rel)
        )
        object.__setattr__(
            self,
            "compute_budget_core_hours",
            _req_finite("compute_budget_core_hours", self.compute_budget_core_hours),
        )
        if self.tc_exp_k is not None:
            object.__setattr__(self, "tc_exp_k", _req_finite("tc_exp_k", self.tc_exp_k))
        if self.censoring_floor_k is not None:
            object.__setattr__(
                self, "censoring_floor_k", _req_finite("censoring_floor_k", self.censoring_floor_k)
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SC3EPCBenchmarkRecord:
    """First-principles QE/DFPT/EPW electron-phonon benchmark outcome for one material."""

    spec: SC3MaterialBenchmarkSpec
    code_version: str
    upf_sha256s: dict[str, str]
    input_sha256: str
    has_real_dfpt_epw_data: bool
    lambda_ep: float | None
    omega_log_k: float | None
    tc_allen_dynes_k: float | None
    tc_iso_eliashberg_k: float | None
    tc_aniso_eliashberg_k: float | None
    tc_primary_k: float | None
    tc_mu_star_low_k: float | None
    tc_mu_star_high_k: float | None
    abs_err_k: float | None
    rel_err: float | None
    covered_by_interval: bool | None
    validation_level: ValidationLevel
    blocker_reason: str | None
    is_dynamically_stable: bool = True
    uses_empirical_projection: bool = False
    provenance_tier: str = "real_dfpt_isotropic"
    epi_error_attribution: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _req_str("code_version", self.code_version)
        _req_str("input_sha256", self.input_sha256)
        _req_str("provenance_tier", self.provenance_tier)
        if self.validation_level not in _VALID_LEVELS:
            raise ValueError(f"Invalid validation_level {self.validation_level!r}")
        for k in (
            "lambda_ep",
            "omega_log_k",
            "tc_allen_dynes_k",
            "tc_iso_eliashberg_k",
            "tc_aniso_eliashberg_k",
            "tc_primary_k",
            "tc_mu_star_low_k",
            "tc_mu_star_high_k",
            "abs_err_k",
            "rel_err",
        ):
            val = getattr(self, k)
            if val is not None:
                object.__setattr__(self, k, _req_finite(k, val))
        object.__setattr__(self, "upf_sha256s", _freeze_wire(dict(self.upf_sha256s)))
        object.__setattr__(self, "epi_error_attribution", _freeze_wire(dict(self.epi_error_attribution)))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class SC3MaterialGateRecord:
    """Unified multi-criterion promotion gate record combining #19 atlas & SC3 evidence."""

    condition_id: str
    material_id: str
    family: str
    split: str
    fingerprint_sources: dict[str, Any]
    missing_or_pending_fields: tuple[str, ...]
    structural_stability_status: str
    pairing_scale_evidence: dict[str, Any]
    coherence_scale_evidence: dict[str, Any]
    competing_phase_status: str
    synthesizability_status: str
    pareto_rank: int
    promotion_status: PromotionStatus
    validation_level: ValidationLevel
    notes: str
    pressure_gpa: float = 0.0

    def __post_init__(self) -> None:
        for k in (
            "condition_id",
            "material_id",
            "family",
            "split",
            "structural_stability_status",
            "competing_phase_status",
            "synthesizability_status",
            "notes",
        ):
            _req_str(k, getattr(self, k))
        if self.promotion_status not in _VALID_PROMOTIONS:
            raise ValueError(f"Invalid promotion_status {self.promotion_status!r}")
        if self.validation_level not in _VALID_LEVELS:
            raise ValueError(f"Invalid validation_level {self.validation_level!r}")
        object.__setattr__(self, "pressure_gpa", _req_finite("pressure_gpa", self.pressure_gpa))
        object.__setattr__(self, "pareto_rank", int(self.pareto_rank))
        object.__setattr__(
            self, "missing_or_pending_fields", tuple(str(x) for x in self.missing_or_pending_fields)
        )
        object.__setattr__(self, "fingerprint_sources", _freeze_wire(dict(self.fingerprint_sources)))
        object.__setattr__(self, "pairing_scale_evidence", _freeze_wire(dict(self.pairing_scale_evidence)))
        object.__setattr__(
            self, "coherence_scale_evidence", _freeze_wire(dict(self.coherence_scale_evidence))
        )

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class SC3StageCheck:
    """Quantitative verification check with explicit SC3 validation tier."""

    check_id: str
    stage_id: str
    validation_level: ValidationLevel
    description: str
    passed: bool
    tolerance: float
    residual: float

    def __post_init__(self) -> None:
        _req_str("check_id", self.check_id)
        _req_str("stage_id", self.stage_id)
        _req_str("description", self.description)
        if self.validation_level not in _VALID_LEVELS:
            raise ValueError(f"Invalid validation_level {self.validation_level!r}")
        object.__setattr__(self, "tolerance", _req_finite("tolerance", self.tolerance))
        object.__setattr__(self, "residual", _req_finite("residual", self.residual))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SC3ValidationReport:
    """Full reproducible Issue #31 SC3 predictive superconductivity validation report."""

    experiment_id: str
    code_commit: str
    input_spec_sha256: str
    audit_sc3: dict[str, Any]
    p0a_conventional_epc: dict[str, Any]
    p0b_manybody_validation: dict[str, Any]
    p1_promotion_gates: dict[str, Any]
    checks: tuple[SC3StageCheck, ...]
    validation_matrix: dict[str, ValidationLevel]
    claims_synthetic_or_fitted_tc_as_blind_validation: bool = False
    claims_rpa_or_proxy_as_experimental_tc: bool = False
    claims_classical_spin_mc_as_fermionic_qmc: bool = False
    claims_unverified_ambient_rt_discovery: bool = False
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""
    schema_version: str = "sc3_v1"

    def __post_init__(self) -> None:
        for k in ("schema_version", "experiment_id", "code_commit", "input_spec_sha256"):
            _req_str(k, getattr(self, k))
        if self.claims_synthetic_or_fitted_tc_as_blind_validation:
            raise ProvenanceViolationError(
                "Synthetic or per-material fitted Tc curves must never be claimed as blind DFPT/EPW validation."
            )
        if self.claims_rpa_or_proxy_as_experimental_tc:
            raise ProvenanceViolationError(
                "RPA eigenvalues, small-cluster binding energies, or 966.7 K proxy must never be equated to experimental Tc."
            )
        if self.claims_classical_spin_mc_as_fermionic_qmc:
            raise ProvenanceViolationError(
                "Classical spin Monte Carlo must never be presented as fermionic QMC."
            )
        if self.claims_unverified_ambient_rt_discovery:
            raise ProvenanceViolationError(
                "No unverified ambient room-temperature superconductor discovery may be claimed."
            )
        for lvl in self.validation_matrix.values():
            if lvl not in _VALID_LEVELS:
                raise ValueError(f"Invalid validation_matrix level {lvl!r}")
        for k in (
            "audit_sc3",
            "p0a_conventional_epc",
            "p0b_manybody_validation",
            "p1_promotion_gates",
            "runtime_telemetry",
        ):
            object.__setattr__(self, k, _freeze_wire(getattr(self, k)))
        object.__setattr__(self, "checks", tuple(self.checks))
        if not self.scientific_payload_sha256:
            object.__setattr__(self, "scientific_payload_sha256", compute_sc3_scientific_hash(self.to_dict()))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))
