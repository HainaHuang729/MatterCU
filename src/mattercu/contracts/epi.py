"""Layer 0 contracts for MatterCU-EPI (Epistemic Physics Inference, Issue #27)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

ErrorClass = Literal[
    "numerical_discretization",
    "implementation_defect",
    "physical_model_discrepancy",
    "parameter_sample_mismatch",
    "experimental_uncertainty",
    "inference_selection_bias",
    "surrogate_ood_error",
]
UncertaintyKind = Literal[
    "estimated_bias",
    "stochastic_variance",
    "correlated_uncertainty",
    "interval_bound",
    "model_conditional",
    "unknown_unquantified",
]
MeasurementOrigin = Literal[
    "raw_counts",
    "processed_spectrum",
    "derived_model_fit",
    "target_calibrated_fit",
    "theoretical_intrinsic",
]
EpistemicStatus = Literal[
    "numerically_verified",
    "conditionally_verified_without_external_validation",
    "model_conditional",
    "externally_supported",
    "conflicting_evidence",
    "algorithm_defect_suspected",
    "experiment_bias_suspected",
    "non_identifiable",
    "insufficient_data",
    "none_of_tested_models",
    "OOD",
    "unsupported_model",
    "budget_exhausted",
]
DiscrepancyDisposition = Literal["constrained", "ruled_out", "compatible", "confounded", "unknown"]
EvaluationRole = Literal["target_aware_development", "independently_constrained", "frozen_blind_validation"]


def _freeze_wire(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _freeze_wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_freeze_wire(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in EPI wire payload: {value!r}")
    return value


def _req_str(name: str, val: str) -> str:
    s = str(val).strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


@dataclass(frozen=True)
class EstimandSpec:
    """Versioned scientific estimand contract guarding against mismatched conventions or domains."""

    estimand_id: str
    schema_version: str
    quantity: str
    material: str
    phase_or_composition: str
    condition: str
    temperature_k: float | None
    pressure_gpa: float | None
    strain_pct: float | None
    operator_definition: str
    units: str
    normalization: str
    hamiltonian_convention: str
    spin_convention: str
    measurement_origin: MeasurementOrigin
    averaging_domain: str
    applicability_regime: str

    def __post_init__(self) -> None:
        for k in (
            "estimand_id",
            "schema_version",
            "quantity",
            "material",
            "phase_or_composition",
            "condition",
            "operator_definition",
            "units",
            "normalization",
            "hamiltonian_convention",
            "spin_convention",
            "averaging_domain",
            "applicability_regime",
        ):
            _req_str(k, getattr(self, k))
        for k in ("temperature_k", "pressure_gpa", "strain_pct"):
            v = getattr(self, k)
            if v is not None and not isfinite(float(v)):
                raise ValueError(f"{k} must be finite when provided")

    def check_comparable(self, other: EstimandSpec) -> tuple[bool, tuple[str, ...]]:
        """Return whether two estimands are commensurable without unmodeled convention transforms."""
        reasons: list[str] = []
        if self.quantity != other.quantity:
            reasons.append(f"quantity_mismatch:{self.quantity}!={other.quantity}")
        if self.units != other.units:
            reasons.append(f"unit_mismatch:{self.units}!={other.units}")
        if self.hamiltonian_convention != other.hamiltonian_convention:
            reasons.append(
                f"hamiltonian_convention_mismatch:{self.hamiltonian_convention}!={other.hamiltonian_convention}"
            )
        if self.spin_convention != other.spin_convention:
            reasons.append(f"spin_convention_mismatch:{self.spin_convention}!={other.spin_convention}")
        if self.normalization != other.normalization:
            reasons.append(f"normalization_mismatch:{self.normalization}!={other.normalization}")
        if (
            self.measurement_origin == "theoretical_intrinsic"
            and other.measurement_origin == "derived_model_fit"
        ) or (
            other.measurement_origin == "theoretical_intrinsic"
            and self.measurement_origin == "derived_model_fit"
        ):
            reasons.append("intrinsic_vs_derived_model_fit_requires_conditional_inversion_model")
        return len(reasons) == 0, tuple(reasons)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ErrorComponent:
    """Single declared entry in a multi-source scientific error budget."""

    error_class: ErrorClass
    uncertainty_kind: UncertaintyKind
    label: str
    magnitude: float | None
    units: str
    lower_bound: float | None = None
    upper_bound: float | None = None
    correlation_group: str = ""
    declared_convention: str = "separate_algorithm_vs_physical_truncation"
    notes: str = ""

    def __post_init__(self) -> None:
        _req_str("label", self.label)
        _req_str("units", self.units)
        _req_str("declared_convention", self.declared_convention)
        if self.uncertainty_kind == "unknown_unquantified" and self.magnitude is not None:
            raise ValueError(
                f"Cannot assign Gaussian magnitude {self.magnitude} to unknown_unquantified component {self.label!r}"
            )
        if self.magnitude is not None:
            m = float(self.magnitude)
            if not isfinite(m) or m < 0.0:
                raise ValueError(f"magnitude must be finite and >= 0, got {self.magnitude}")
            object.__setattr__(self, "magnitude", m)
        if self.lower_bound is not None and self.upper_bound is not None:
            if float(self.lower_bound) > float(self.upper_bound):
                raise ValueError("lower_bound cannot exceed upper_bound")

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ErrorBudgetRecord:
    """Structured 6+-class error decomposition forbidding unsupported Gaussian or quadrature aggregation."""

    estimand_id: str
    model_id: str
    components: tuple[ErrorComponent, ...]
    required_classes_present: tuple[ErrorClass, ...] = ()
    can_quadrature_combine: bool = False
    quadrature_block_reason: str = ""
    combined_stochastic_only: float | None = None

    def __post_init__(self) -> None:
        _req_str("estimand_id", self.estimand_id)
        _req_str("model_id", self.model_id)
        if not self.components:
            raise ValueError("ErrorBudgetRecord requires at least one ErrorComponent")
        present = tuple(sorted({c.error_class for c in self.components}))
        object.__setattr__(self, "required_classes_present", present)
        has_unknown = any(c.uncertainty_kind == "unknown_unquantified" for c in self.components)
        has_corr_or_bias = any(
            c.uncertainty_kind
            in ("estimated_bias", "correlated_uncertainty", "model_conditional", "interval_bound")
            for c in self.components
        )
        can_quad = not (has_unknown or has_corr_or_bias)
        reason = (
            "Quadrature sum forbidden: unknown_unquantified, bias, correlated, or interval components present."
            if not can_quad
            else ""
        )
        object.__setattr__(self, "can_quadrature_combine", can_quad)
        object.__setattr__(self, "quadrature_block_reason", reason)
        stoch = [
            float(c.magnitude) ** 2
            for c in self.components
            if c.uncertainty_kind == "stochastic_variance"
            and c.magnitude is not None
            and not c.correlation_group
        ]
        if stoch:
            from math import sqrt

            object.__setattr__(self, "combined_stochastic_only", float(sqrt(sum(stoch))))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class SourceLineageRecord:
    """Provenance & dependency lineage node for both computational and experimental evidence."""

    source_id: str
    source_kind: Literal["computational", "experimental"]
    data_category: str
    evaluation_role: EvaluationRole
    measurement_origin: MeasurementOrigin
    parent_ids: tuple[str, ...]
    implementation_id: str
    numerical_method: str
    physical_assumptions_id: str
    sample_id: str
    modality_id: str
    upstream_inputs: tuple[str, ...] = ()
    input_hashes: dict[str, str] = field(default_factory=dict)
    citation_or_doi: str = ""
    code_commit: str = ""
    data_reuse_group: str = ""
    calibration_or_fitting_model: str = ""

    def __post_init__(self) -> None:
        for k in (
            "source_id",
            "implementation_id",
            "numerical_method",
            "physical_assumptions_id",
            "sample_id",
            "modality_id",
        ):
            _req_str(k, getattr(self, k))
        validate_data_category(self.data_category)
        object.__setattr__(self, "parent_ids", tuple(str(p) for p in self.parent_ids))
        object.__setattr__(self, "upstream_inputs", tuple(str(u) for u in self.upstream_inputs))
        object.__setattr__(self, "input_hashes", {str(k): str(v) for k, v in self.input_hashes.items()})

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ExperimentalEvidenceRecord:
    """Metadata-preserving record treating published experimental values as uncertain, model-conditioned inputs."""

    record_id: str
    source_id: str
    technique: str
    sample_provenance: str
    phase_purity_notes: str
    doping_definition: str
    temperature_k: float | None
    pressure_gpa: float | None
    strain_pct: float | None
    instrument_resolution_mev: float | None
    normalization: str
    measurement_origin: MeasurementOrigin
    reported_value: float | None
    reported_uncertainty: float | None
    uncertainty_kind: UncertaintyKind
    tc_definition: str = "not_applicable"
    censored_or_missing: bool = False
    raw_data_available: bool = False
    only_digitized_figure_or_summary: bool = False
    published_assumptions: tuple[str, ...] = ()
    exclusion_justification: str | None = None

    def __post_init__(self) -> None:
        for k in ("record_id", "source_id", "technique", "sample_provenance", "normalization"):
            _req_str(k, getattr(self, k))
        if self.uncertainty_kind == "unknown_unquantified" and self.reported_uncertainty is not None:
            raise ValueError("Cannot assign Gaussian uncertainty to unknown_unquantified experimental record")
        object.__setattr__(self, "published_assumptions", tuple(str(x) for x in self.published_assumptions))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ConsistencyCheckResult:
    """Algorithm & physics consistency check paired with a bug-injection / out-of-regime counterexample."""

    check_id: str
    law_name: str
    solver_reused: str
    regime_valid: bool
    passed: bool
    residual_value: float
    tolerance: float
    bug_injection_detected: bool
    counterexample_residual: float
    conditional_interpretation: str
    establishes_physical_truth: bool = False

    def __post_init__(self) -> None:
        for k in ("check_id", "law_name", "solver_reused", "conditional_interpretation"):
            _req_str(k, getattr(self, k))
        if self.establishes_physical_truth:
            raise ValueError(
                "Consistency checks establish model-conditional verification only, never physical truth"
            )
        if not isfinite(float(self.residual_value)) or not isfinite(float(self.counterexample_residual)):
            raise ValueError("Residuals must be finite")

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class DiscrepancyHypothesis:
    """Explicit hypothesis linking observed discrepancies to testable mechanisms and falsification criteria."""

    hypothesis_id: str
    category: str
    description: str
    disposition: DiscrepancyDisposition
    supporting_evidence: tuple[str, ...]
    contradicting_evidence: tuple[str, ...]
    dependencies: tuple[str, ...]
    assumptions: tuple[str, ...]
    discriminating_prediction: str
    falsification_criterion: str

    def __post_init__(self) -> None:
        for k in (
            "hypothesis_id",
            "category",
            "description",
            "discriminating_prediction",
            "falsification_criterion",
        ):
            _req_str(k, getattr(self, k))
        for k in ("supporting_evidence", "contradicting_evidence", "dependencies", "assumptions"):
            object.__setattr__(self, k, tuple(str(x) for x in getattr(self, k)))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class DiagnosticActionProposal:
    """Hypothesis-discriminating next calculation prioritized by information gain per unit cost."""

    action_id: str
    action_kind: str
    target_hypotheses: tuple[str, ...]
    expected_discrimination_bits: float
    estimated_cost_units: float
    info_per_cost: float
    prefers_inexpensive_check: bool
    rationale: str

    def __post_init__(self) -> None:
        for k in ("action_id", "action_kind", "rationale"):
            _req_str(k, getattr(self, k))
        if float(self.estimated_cost_units) <= 0.0:
            raise ValueError("estimated_cost_units must be positive")
        object.__setattr__(self, "target_hypotheses", tuple(str(x) for x in self.target_hypotheses))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class EPIAssessmentReport:
    """Versioned, SHA-256 sealed top-level output for MatterCU-EPI (Issue #27)."""

    schema: str
    issue: str
    data_category: str
    blind_mode: bool
    estimands: tuple[EstimandSpec, ...]
    comparability_matrix: dict[str, Any]
    evidence_dag_summary: dict[str, Any]
    consistency_checks: tuple[ConsistencyCheckResult, ...]
    matched_method_registry: tuple[dict[str, Any], ...]
    synthetic_validation_controls: dict[str, Any]
    pilot_a_secno: dict[str, Any]
    pilot_b_pairing: dict[str, Any]
    cross_issue_integration: dict[str, Any]
    overall_guardrails: tuple[str, ...]
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        _req_str("schema", self.schema)
        _req_str("issue", self.issue)
        validate_data_category(self.data_category)
        if not self.blind_mode:
            raise ProvenanceViolationError("EPIAssessmentReport requires blind_mode=True.")
        for k in (
            "comparability_matrix",
            "evidence_dag_summary",
            "synthetic_validation_controls",
            "pilot_a_secno",
            "pilot_b_pairing",
            "cross_issue_integration",
            "runtime_telemetry",
        ):
            object.__setattr__(self, k, _freeze_wire(getattr(self, k)))
        object.__setattr__(
            self, "matched_method_registry", tuple(_freeze_wire(m) for m in self.matched_method_registry)
        )
        object.__setattr__(self, "overall_guardrails", tuple(str(x) for x in self.overall_guardrails))
        scientific_payload = {
            "schema": self.schema,
            "issue": self.issue,
            "data_category": self.data_category,
            "blind_mode": self.blind_mode,
            "estimands": [e.to_dict() for e in self.estimands],
            "comparability_matrix": self.comparability_matrix,
            "evidence_dag_summary": self.evidence_dag_summary,
            "consistency_checks": [c.to_dict() for c in self.consistency_checks],
            "matched_method_registry": self.matched_method_registry,
            "synthetic_validation_controls": self.synthetic_validation_controls,
            "pilot_a_secno": self.pilot_a_secno,
            "pilot_b_pairing": self.pilot_b_pairing,
            "cross_issue_integration": self.cross_issue_integration,
            "overall_guardrails": self.overall_guardrails,
        }
        digest = canonical_hash(scientific_payload)
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "ConsistencyCheckResult",
    "DiagnosticActionProposal",
    "DiscrepancyDisposition",
    "DiscrepancyHypothesis",
    "EPIAssessmentReport",
    "EpistemicStatus",
    "ErrorBudgetRecord",
    "ErrorClass",
    "ErrorComponent",
    "EstimandSpec",
    "EvaluationRole",
    "ExperimentalEvidenceRecord",
    "MeasurementOrigin",
    "SourceLineageRecord",
    "UncertaintyKind",
]
