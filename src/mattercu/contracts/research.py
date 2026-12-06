"""Layer 0 lightweight persistent research contracts for SC Research Roadmap (Issue #28)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

HypothesisStatus = Literal[
    "proposed",
    "tested",
    "supported_in_domain",
    "refuted",
    "ambiguous",
    "superseded",
]
EffectClass = Literal["beneficial", "detrimental", "nonmonotonic", "confounded", "unknown"]
StabilityClass = Literal[
    "equilibrium_bulk",
    "metastable_bulk",
    "substrate_stabilized_film",
    "pressure_quenched",
    "ideal_hamiltonian_hypothesis",
]
ParetoStatus = Literal[
    "provisional_frontier",
    "baseline_reference",
    "rejected_or_excluded",
    "deferred_solver_pending",
]
DecisionKind = Literal[
    "promote",
    "exclude",
    "narrow_domain",
    "request_diagnostic_calc",
    "mark_blocked",
]


def _freeze_wire(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _freeze_wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_freeze_wire(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"Non-finite float in research wire payload: {value!r}")
    return value


def _req(name: str, val: str) -> str:
    s = str(val).strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


@dataclass(frozen=True)
class ResearchHypothesis:
    """Versioned scientific hypothesis tracked monotonically across SC research cycles."""

    hypothesis_id: str
    stage: str
    track: Literal["conventional_epc", "unconventional_correlated", "cross_track"]
    statement: str
    status: HypothesisStatus
    domain: str
    supporting_evidence: tuple[str, ...]
    opposing_evidence: tuple[str, ...]
    uncertainty_note: str
    falsification_test: str
    next_test: str

    def __post_init__(self) -> None:
        for k in (
            "hypothesis_id",
            "stage",
            "statement",
            "domain",
            "uncertainty_note",
            "falsification_test",
            "next_test",
        ):
            _req(k, getattr(self, k))
        object.__setattr__(self, "supporting_evidence", tuple(str(x) for x in self.supporting_evidence))
        object.__setattr__(self, "opposing_evidence", tuple(str(x) for x in self.opposing_evidence))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class EvidenceRecord:
    """Distinguishes live cycle calculations, archived DFT/experiments, synthetic refs & blockers."""

    evidence_id: str
    data_category: str
    source_or_solver: str
    physical_definition: str
    condition: str
    value: float | None
    units: str
    uncertainty_summary: str
    computed_live_in_cycle: bool
    limitations: str

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        for k in (
            "evidence_id",
            "source_or_solver",
            "physical_definition",
            "condition",
            "units",
            "uncertainty_summary",
            "limitations",
        ):
            _req(k, getattr(self, k))
        if self.value is not None and not isfinite(float(self.value)):
            raise ValueError(f"Evidence value must be finite, got {self.value!r}")

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ConstraintRecord:
    """Quantitative mechanism trade-off or constraint learned from bounded experiments/scans."""

    constraint_id: str
    stage: str
    variable_or_ratio: str
    effect_classification: EffectClass
    quantitative_summary: str
    domain: str
    counterexample_or_caveat: str

    def __post_init__(self) -> None:
        for k in (
            "constraint_id",
            "stage",
            "variable_or_ratio",
            "quantitative_summary",
            "domain",
            "counterexample_or_caveat",
        ):
            _req(k, getattr(self, k))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class CandidateRecord:
    """Multi-metric SC candidate dossier forbidding single-score collapse or false discovery claims."""

    candidate_id: str
    material_formula: str
    crystal_motif: str
    operating_pressure_gpa: float | None
    stability_class: StabilityClass
    stability_evidence_status: str
    pairing_scale_k: float | None
    phase_stiffness_ev: float | None
    coherence_bound_k: float | None
    pareto_status: ParetoStatus
    uncertainty_summary: str
    falsifiable_signatures: tuple[str, ...]
    reason: str
    experimental_discovery_claimed: bool = False

    def __post_init__(self) -> None:
        if self.experimental_discovery_claimed:
            raise ProvenanceViolationError(
                "Computational CandidateRecord must never set experimental_discovery_claimed=True."
            )
        for k in (
            "candidate_id",
            "material_formula",
            "crystal_motif",
            "stability_evidence_status",
            "uncertainty_summary",
            "reason",
        ):
            _req(k, getattr(self, k))
        for k in ("operating_pressure_gpa", "pairing_scale_k", "phase_stiffness_ev", "coherence_bound_k"):
            v = getattr(self, k)
            if v is not None and not isfinite(float(v)):
                raise ValueError(f"{k} must be finite when provided")
        object.__setattr__(self, "falsifiable_signatures", tuple(str(x) for x in self.falsifiable_signatures))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ResearchDecision:
    """Auditable research gate decision with cost and next discriminating computation."""

    decision_id: str
    stage: str
    decision_kind: DecisionKind
    rationale: str
    evidence_ids: tuple[str, ...]
    next_action: str
    requires_live_hpc: bool
    estimated_cost_units: float

    def __post_init__(self) -> None:
        for k in ("decision_id", "stage", "rationale", "next_action"):
            _req(k, getattr(self, k))
        if float(self.estimated_cost_units) < 0.0 or not isfinite(float(self.estimated_cost_units)):
            raise ValueError("estimated_cost_units must be finite and >= 0")
        object.__setattr__(self, "evidence_ids", tuple(str(x) for x in self.evidence_ids))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class SCResearchCycleReport:
    """Sealed, replayable MatterCU-SC Research Roadmap cycle archive (Issue #28)."""

    schema: str
    issue: str
    cycle_id: str
    data_category: str
    blind_mode: bool
    r0_evidence_map: dict[str, Any]
    r1_regime_discrimination: dict[str, Any]
    r2_mechanism_tradeoffs: dict[str, Any]
    r3_ideal_hamiltonian_map: dict[str, Any]
    r4_r5_candidate_frontier: dict[str, Any]
    hypotheses: tuple[ResearchHypothesis, ...]
    evidence_records: tuple[EvidenceRecord, ...]
    constraints: tuple[ConstraintRecord, ...]
    candidates: tuple[CandidateRecord, ...]
    decisions: tuple[ResearchDecision, ...]
    research_note_markdown: str
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        _req("schema", self.schema)
        _req("issue", self.issue)
        _req("cycle_id", self.cycle_id)
        _req("research_note_markdown", self.research_note_markdown)
        validate_data_category(self.data_category)
        if not self.blind_mode:
            raise ProvenanceViolationError("SCResearchCycleReport requires blind_mode=True.")
        for k in (
            "r0_evidence_map",
            "r1_regime_discrimination",
            "r2_mechanism_tradeoffs",
            "r3_ideal_hamiltonian_map",
            "r4_r5_candidate_frontier",
            "runtime_telemetry",
        ):
            object.__setattr__(self, k, _freeze_wire(getattr(self, k)))
        scientific_payload = {
            "schema": self.schema,
            "issue": self.issue,
            "cycle_id": self.cycle_id,
            "data_category": self.data_category,
            "blind_mode": self.blind_mode,
            "r0_evidence_map": self.r0_evidence_map,
            "r1_regime_discrimination": self.r1_regime_discrimination,
            "r2_mechanism_tradeoffs": self.r2_mechanism_tradeoffs,
            "r3_ideal_hamiltonian_map": self.r3_ideal_hamiltonian_map,
            "r4_r5_candidate_frontier": self.r4_r5_candidate_frontier,
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "evidence_records": [e.to_dict() for e in self.evidence_records],
            "constraints": [c.to_dict() for c in self.constraints],
            "candidates": [c.to_dict() for c in self.candidates],
            "decisions": [d.to_dict() for d in self.decisions],
            "research_note_markdown": self.research_note_markdown,
        }
        digest = canonical_hash(scientific_payload)
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "CandidateRecord",
    "ConstraintRecord",
    "DecisionKind",
    "EffectClass",
    "EvidenceRecord",
    "HypothesisStatus",
    "ParetoStatus",
    "ResearchDecision",
    "ResearchHypothesis",
    "SCResearchCycleReport",
    "StabilityClass",
]
