"""Layer 0 contracts for UniverseCU-inspired autonomous superconductivity research (Issue #26)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Literal

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

ReuseMode = Literal["mit_pattern_and_contract", "clean_room_math_idea_only"]
PairingADStatus = Literal[
    "isolated_simple_crossing",
    "near_degenerate_subspace",
    "flat_slope_guarded",
    "no_crossing",
]
FreeKnotVerdict = Literal[
    "constrained_modification",
    "null_consistent",
    "unidentifiable_under_probes",
]
ResearchStopReason = Literal[
    "budget_exhausted",
    "nonconverged",
    "insufficient_inputs",
    "no_meaningful_discrimination",
    "independently_validated",
]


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
    if not str(value).strip():
        raise ValueError(f"{name} must be non-empty")
    return str(value)


@dataclass(frozen=True)
class SourceTransferAuditEntry:
    """Pinned upstream commit, SPDX license, and clean-room boundary record."""

    repo_name: str
    commit_sha: str
    spdx_license: str
    reuse_mode: ReuseMode
    verified_source_paths: tuple[str, ...]
    mattercu_target_module: str
    incremental_benefit: str
    excluded_cosmology_physics: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_non_empty("repo_name", self.repo_name)
        _check_non_empty("commit_sha", self.commit_sha)
        _check_non_empty("spdx_license", self.spdx_license)
        if self.reuse_mode not in ("mit_pattern_and_contract", "clean_room_math_idea_only"):
            raise ValueError(f"Invalid reuse_mode {self.reuse_mode!r}")
        if self.spdx_license == "NONE" and self.reuse_mode != "clean_room_math_idea_only":
            raise ProvenanceViolationError(
                f"Repository {self.repo_name} lacks a verified SPDX license; only clean_room_math_idea_only is permitted."
            )
        object.__setattr__(self, "verified_source_paths", tuple(str(p) for p in self.verified_source_paths))
        _check_non_empty("mattercu_target_module", self.mattercu_target_module)
        _check_non_empty("incremental_benefit", self.incremental_benefit)
        object.__setattr__(
            self, "excluded_cosmology_physics", tuple(str(x) for x in self.excluded_cosmology_physics)
        )

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class FidelityErrorBudget:
    """Method validity domain and compute/accuracy budget without assuming monotonic hierarchy."""

    fidelity_id: str
    method_name: str
    validity_domain: str
    target_observable: str
    matched_accuracy_tol: float
    max_memory_mb: float
    max_wall_s: float
    not_monotonic_hierarchy_note: str

    def __post_init__(self) -> None:
        for k in (
            "fidelity_id",
            "method_name",
            "validity_domain",
            "target_observable",
            "not_monotonic_hierarchy_note",
        ):
            _check_non_empty(k, getattr(self, k))
        for k in ("matched_accuracy_tol", "max_memory_mb", "max_wall_s"):
            object.__setattr__(self, k, _check_positive(k, getattr(self, k)))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class PairingADReport:
    """Symmetry-resolved automatic-differentiation sensitivity and degeneracy guard report."""

    model_id: str
    channel_irrep: str
    temperature_k: float
    lambda_pair: float
    gradients: dict[str, float]
    dt_pair_dtheta: dict[str, float]
    t_pair_k: float | None
    degeneracy_gap: float
    subspace_trace_gradient: dict[str, float]
    ad_vs_fd_max_rel_err: float
    nonhermitian_lr_err: float
    fp32_vs_fp64_check: dict[str, Any]
    physical_pressure_path_grad: float
    status: PairingADStatus
    notes: str = ""

    def __post_init__(self) -> None:
        _check_non_empty("model_id", self.model_id)
        _check_non_empty("channel_irrep", self.channel_irrep)
        object.__setattr__(self, "temperature_k", _check_positive("temperature_k", self.temperature_k))
        object.__setattr__(self, "lambda_pair", _check_finite("lambda_pair", self.lambda_pair))
        object.__setattr__(
            self, "gradients", {str(k): _check_finite(f"grad_{k}", v) for k, v in self.gradients.items()}
        )
        object.__setattr__(
            self,
            "dt_pair_dtheta",
            {str(k): _check_finite(f"dtp_{k}", v) for k, v in self.dt_pair_dtheta.items()},
        )
        if self.t_pair_k is not None:
            object.__setattr__(self, "t_pair_k", _check_positive("t_pair_k", self.t_pair_k))
        object.__setattr__(
            self, "degeneracy_gap", _check_positive("degeneracy_gap", self.degeneracy_gap, allow_zero=True)
        )
        object.__setattr__(
            self,
            "subspace_trace_gradient",
            {str(k): _check_finite(f"sub_{k}", v) for k, v in self.subspace_trace_gradient.items()},
        )
        object.__setattr__(
            self,
            "ad_vs_fd_max_rel_err",
            _check_positive("ad_vs_fd_max_rel_err", self.ad_vs_fd_max_rel_err, allow_zero=True),
        )
        object.__setattr__(
            self,
            "nonhermitian_lr_err",
            _check_positive("nonhermitian_lr_err", self.nonhermitian_lr_err, allow_zero=True),
        )
        object.__setattr__(self, "fp32_vs_fp64_check", _freeze_wire(self.fp32_vs_fp64_check))
        object.__setattr__(
            self,
            "physical_pressure_path_grad",
            _check_finite("pressure_grad", self.physical_pressure_path_grad),
        )
        if self.status not in (
            "isolated_simple_crossing",
            "near_degenerate_subspace",
            "flat_slope_guarded",
            "no_crossing",
        ):
            raise ValueError(f"Invalid PairingAD status {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class FreeKnotVertexReport:
    """GP-regularized free-knot Bayesian reconstruction, evidence, and look-elsewhere calibration."""

    case_id: str
    reference_vertex_id: str
    num_knots: int
    channels_modeled: tuple[str, ...]
    effective_rank: float
    averaging_kernel_diag: tuple[float, ...]
    null_directions_count: int
    leave_one_probe_out: dict[str, Any]
    log_evidence_fixed: float
    log_evidence_flexible: float
    delta_log_z: float
    look_elsewhere_global_p: float
    injection_recovery_rmse: float
    posterior_lambda_mean: float
    posterior_lambda_std: float
    verdict: FreeKnotVerdict
    probe_caveat: str

    def __post_init__(self) -> None:
        _check_non_empty("case_id", self.case_id)
        _check_non_empty("reference_vertex_id", self.reference_vertex_id)
        if int(self.num_knots) < 1:
            raise ValueError("num_knots must be >= 1")
        object.__setattr__(self, "num_knots", int(self.num_knots))
        object.__setattr__(self, "channels_modeled", tuple(str(c) for c in self.channels_modeled))
        object.__setattr__(
            self, "effective_rank", _check_positive("effective_rank", self.effective_rank, allow_zero=True)
        )
        object.__setattr__(
            self,
            "averaging_kernel_diag",
            tuple(_check_finite("r_diag", x) for x in self.averaging_kernel_diag),
        )
        if int(self.null_directions_count) < 0:
            raise ValueError("null_directions_count must be >= 0")
        object.__setattr__(self, "null_directions_count", int(self.null_directions_count))
        object.__setattr__(self, "leave_one_probe_out", _freeze_wire(self.leave_one_probe_out))
        for k in ("log_evidence_fixed", "log_evidence_flexible", "delta_log_z", "posterior_lambda_mean"):
            object.__setattr__(self, k, _check_finite(k, getattr(self, k)))
        for k in ("look_elsewhere_global_p", "injection_recovery_rmse", "posterior_lambda_std"):
            object.__setattr__(self, k, _check_positive(k, getattr(self, k), allow_zero=True))
        if self.verdict not in ("constrained_modification", "null_consistent", "unidentifiable_under_probes"):
            raise ValueError(f"Invalid verdict {self.verdict!r}")
        _check_non_empty("probe_caveat", self.probe_caveat)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class QuantumZoomReport:
    """Retarded Feshbach-Schur embedding, workspace planning, and finite-cluster vs continuum diagnostics."""

    model_id: str
    partition_label: str
    p_dim: int
    q_dim: int
    schur_vs_full_max_rel_err: float
    naive_static_drop_err: float
    complement_feedback_norm: float
    workspace_plan_bytes: int
    measured_peak_traced_mb: float
    finite_size_stiffness: dict[str, Any]
    finite_cluster_ed_diagnostic: dict[str, Any]
    external_solver_status: str
    cluster_to_tc_warning: str

    def __post_init__(self) -> None:
        _check_non_empty("model_id", self.model_id)
        _check_non_empty("partition_label", self.partition_label)
        object.__setattr__(self, "p_dim", int(self.p_dim))
        object.__setattr__(self, "q_dim", int(self.q_dim))
        for k in (
            "schur_vs_full_max_rel_err",
            "naive_static_drop_err",
            "complement_feedback_norm",
            "measured_peak_traced_mb",
        ):
            object.__setattr__(self, k, _check_positive(k, getattr(self, k), allow_zero=True))
        object.__setattr__(self, "workspace_plan_bytes", int(self.workspace_plan_bytes))
        object.__setattr__(self, "finite_size_stiffness", _freeze_wire(self.finite_size_stiffness))
        object.__setattr__(
            self, "finite_cluster_ed_diagnostic", _freeze_wire(self.finite_cluster_ed_diagnostic)
        )
        _check_non_empty("external_solver_status", self.external_solver_status)
        _check_non_empty("cluster_to_tc_warning", self.cluster_to_tc_warning)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class AcquisitionDecisionRecord:
    """Machine-readable autonomous acquisition decision with EIG, uncertainty, OOD flag, and rationale."""

    iteration: int
    candidate_id: str
    parameters: dict[str, float]
    acquisition_score_eig_per_cost: float
    predicted_mean: float
    predicted_std: float
    native_value: float
    ood_flagged: bool
    rationale: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "iteration", int(self.iteration))
        _check_non_empty("candidate_id", self.candidate_id)
        object.__setattr__(
            self, "parameters", {str(k): _check_finite(f"param_{k}", v) for k, v in self.parameters.items()}
        )
        for k in ("acquisition_score_eig_per_cost", "predicted_mean", "predicted_std", "native_value"):
            object.__setattr__(self, k, _check_finite(k, getattr(self, k)))
        _check_non_empty("rationale", self.rationale)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ResearchCycleReport:
    """Bounded, replayable hypothesis-driven discovery loop with CRN ablation & ESS validation."""

    cycle_id: str
    hypothesis: str
    blind_mode: bool
    fidelity_budgets: tuple[FidelityErrorBudget, ...]
    decisions: tuple[AcquisitionDecisionRecord, ...]
    sobol_vs_active_ablation: dict[str, Any]
    importance_reweighting_ess: dict[str, Any]
    stop_reason: ResearchStopReason
    negative_findings: tuple[str, ...]
    next_calculation_rationale: str
    slurm_authorization_preview: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.blind_mode:
            raise ProvenanceViolationError("ResearchCycleReport requires blind_mode=True.")
        _check_non_empty("cycle_id", self.cycle_id)
        _check_non_empty("hypothesis", self.hypothesis)
        object.__setattr__(self, "fidelity_budgets", tuple(self.fidelity_budgets))
        object.__setattr__(self, "decisions", tuple(self.decisions))
        object.__setattr__(self, "sobol_vs_active_ablation", _freeze_wire(self.sobol_vs_active_ablation))
        object.__setattr__(self, "importance_reweighting_ess", _freeze_wire(self.importance_reweighting_ess))
        if self.stop_reason not in (
            "budget_exhausted",
            "nonconverged",
            "insufficient_inputs",
            "no_meaningful_discrimination",
            "independently_validated",
        ):
            raise ValueError(f"Invalid stop_reason {self.stop_reason!r}")
        object.__setattr__(self, "negative_findings", tuple(str(x) for x in self.negative_findings))
        _check_non_empty("next_calculation_rationale", self.next_calculation_rationale)
        object.__setattr__(
            self, "slurm_authorization_preview", _freeze_wire(self.slurm_authorization_preview)
        )

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class CUTransferPilotReport:
    """Sealed Issue #26 pilot report separating deterministic scientific payload from runtime telemetry."""

    schema: str
    issue: str
    data_category: str
    blind_mode: bool
    m0_transfer_audit: dict[str, Any]
    m1_pairing_ad: dict[str, Any]
    m2_freeknot_pairing: dict[str, Any]
    m3_quantum_zoom: QuantumZoomReport
    m4_active_discovery: ResearchCycleReport
    m5_pilot_a_la3ni2o7: dict[str, Any]
    m5_pilot_b_conventional_epc: dict[str, Any]
    conclusions: tuple[str, ...]
    runtime_telemetry: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        _check_non_empty("schema", self.schema)
        _check_non_empty("issue", self.issue)
        validate_data_category(self.data_category)
        if not self.blind_mode:
            raise ProvenanceViolationError("CUTransferPilotReport requires blind_mode=True.")
        object.__setattr__(self, "m0_transfer_audit", _freeze_wire(self.m0_transfer_audit))
        object.__setattr__(self, "m1_pairing_ad", _freeze_wire(self.m1_pairing_ad))
        object.__setattr__(self, "m2_freeknot_pairing", _freeze_wire(self.m2_freeknot_pairing))
        object.__setattr__(self, "m5_pilot_a_la3ni2o7", _freeze_wire(self.m5_pilot_a_la3ni2o7))
        object.__setattr__(
            self, "m5_pilot_b_conventional_epc", _freeze_wire(self.m5_pilot_b_conventional_epc)
        )
        object.__setattr__(self, "conclusions", tuple(str(c) for c in self.conclusions))
        object.__setattr__(self, "runtime_telemetry", _freeze_wire(self.runtime_telemetry))
        m3_scientific = self.m3_quantum_zoom.to_dict()
        m3_scientific.pop("measured_peak_traced_mb", None)
        scientific_payload = {
            "schema": self.schema,
            "issue": self.issue,
            "data_category": self.data_category,
            "blind_mode": self.blind_mode,
            "m0_transfer_audit": self.m0_transfer_audit,
            "m1_pairing_ad": self.m1_pairing_ad,
            "m2_freeknot_pairing": self.m2_freeknot_pairing,
            "m3_quantum_zoom": m3_scientific,
            "m4_active_discovery": self.m4_active_discovery.to_dict(),
            "m5_pilot_a_la3ni2o7": self.m5_pilot_a_la3ni2o7,
            "m5_pilot_b_conventional_epc": self.m5_pilot_b_conventional_epc,
            "conclusions": self.conclusions,
        }
        digest = canonical_hash(scientific_payload)
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "AcquisitionDecisionRecord",
    "CUTransferPilotReport",
    "FidelityErrorBudget",
    "FreeKnotVerdict",
    "FreeKnotVertexReport",
    "PairingADReport",
    "PairingADStatus",
    "QuantumZoomReport",
    "ResearchCycleReport",
    "ResearchStopReason",
    "ReuseMode",
    "SourceTransferAuditEntry",
]
