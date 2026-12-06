"""Layer 0 contracts for Adaptive Ab-initio Convergence (AAC, Issue #23)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
import re
from typing import Any, Literal

from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import AB_INITIO_ALLOWED_ORIGINS, ProvenanceViolationError

AACExitStatus = Literal[
    "converged",
    "model_incomplete",
    "unstable_reference",
    "solver_failed",
    "budget_exhausted",
    "insufficient_inputs",
]
AACMode = Literal["ab_initio", "literature_constrained", "sample_constrained"]
FidelityLevel = Literal["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
AxisKind = Literal["numerical", "solver", "active_space"]

VALID_AAC_EXIT_STATUSES: tuple[str, ...] = (
    "converged",
    "model_incomplete",
    "unstable_reference",
    "solver_failed",
    "budget_exhausted",
    "insufficient_inputs",
)
VALID_AAC_MODES: tuple[str, ...] = (
    "ab_initio",
    "literature_constrained",
    "sample_constrained",
)
VALID_FIDELITY_LEVELS: tuple[str, ...] = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
COMPUTED_OPTIMIZATION_CATEGORIES: tuple[str, ...] = (
    "bath_hybridization_fit",
    "dmft_self_consistency",
    "dft_pole_self_energy_match",
    "variational_ground_state",
)
_FORBIDDEN_BLIND_WORDS: tuple[str, ...] = (
    "target_spectrum",
    "rixs_fit",
    "fitted_j",
    "empirical_0.71",
    "gaussian_95mev",
)


def _freeze_wire(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _freeze_wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_freeze_wire(v) for v in value]
    return value


def _check_finite_positive(name: str, value: float, *, allow_zero: bool = False) -> float:
    val = float(value)
    if not isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        op = ">=" if allow_zero else ">"
        raise ValueError(f"{name} must be finite and {op} 0, got {value!r}")
    return val


@dataclass(frozen=True)
class ConvergenceDimensionSpec:
    """One controllable refinement or active-space axis for systematic AAC escalation."""

    axis_name: str
    ladder_values: tuple[Any, ...]
    axis_kind: AxisKind = "numerical"
    unit: str = ""
    estimated_cost_weights: tuple[float, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.axis_name.strip():
            raise ValueError("axis_name must be non-empty")
        vals = tuple(self.ladder_values)
        if not vals:
            raise ValueError("ladder_values must be non-empty")
        object.__setattr__(self, "ladder_values", vals)
        if self.axis_kind not in ("numerical", "solver", "active_space"):
            raise ValueError(f"Unsupported axis_kind {self.axis_kind!r}")
        if self.estimated_cost_weights:
            weights = tuple(float(w) for w in self.estimated_cost_weights)
            if len(weights) != len(vals) or any(not isfinite(w) or w < 0.0 for w in weights):
                raise ValueError("estimated_cost_weights must match ladder_values and be >= 0")
            object.__setattr__(self, "estimated_cost_weights", weights)
        else:
            weights = tuple(float(i + 1) for i in range(len(vals)))
            object.__setattr__(self, "estimated_cost_weights", weights)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ConvergenceToleranceSpec:
    """Explicit pre-registered numerical and solver convergence tolerances."""

    exchange_mev: float = 1.0
    dd_peak_mev: float = 5.0
    spectral_distance_rel: float = 0.01
    sum_rule_tol: float = 1e-3
    solver_residual_tol: float = 1e-8
    min_stable_steps: int = 2
    near_zero_floor: float = 1e-6

    def __post_init__(self) -> None:
        for key in (
            "exchange_mev",
            "dd_peak_mev",
            "spectral_distance_rel",
            "sum_rule_tol",
            "solver_residual_tol",
            "near_zero_floor",
        ):
            object.__setattr__(self, key, _check_finite_positive(key, getattr(self, key)))
        if isinstance(self.min_stable_steps, bool) or int(self.min_stable_steps) < 1:
            raise ValueError("min_stable_steps must be an integer >= 1")
        object.__setattr__(self, "min_stable_steps", int(self.min_stable_steps))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class CostBudgetSpec:
    """Explicit compute budget governing AAC termination before resource exhaustion."""

    max_wall_time_s: float = 600.0
    max_memory_mb: float = 4096.0
    max_evaluations: int = 64
    max_gpu_hours: float = 0.0
    allow_live_hpc: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_wall_time_s", _check_finite_positive("max_wall_time_s", self.max_wall_time_s)
        )
        object.__setattr__(self, "max_memory_mb", _check_finite_positive("max_memory_mb", self.max_memory_mb))
        if isinstance(self.max_evaluations, bool) or int(self.max_evaluations) < 1:
            raise ValueError("max_evaluations must be >= 1")
        object.__setattr__(self, "max_evaluations", int(self.max_evaluations))
        object.__setattr__(
            self,
            "max_gpu_hours",
            _check_finite_positive("max_gpu_hours", self.max_gpu_hours, allow_zero=True),
        )
        object.__setattr__(self, "allow_live_hpc", bool(self.allow_live_hpc))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ComputedOptimizationRecord:
    """Audit record for optimization against computed quantities only (zero target-spectrum fits)."""

    stage: str
    objective_category: str
    objective_description: str
    residual: float
    converged: bool
    provenance_source: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.objective_category not in COMPUTED_OPTIMIZATION_CATEGORIES:
            raise ProvenanceViolationError(
                f"Optimization category {self.objective_category!r} is not an allowed computed-quantity objective "
                f"{COMPUTED_OPTIMIZATION_CATEGORIES}"
            )
        desc = f"{self.objective_description} {self.provenance_source} {self.notes}".lower()
        for bad in _FORBIDDEN_BLIND_WORDS:
            if bad in desc:
                raise ProvenanceViolationError(
                    f"ComputedOptimizationRecord may not reference target/empirical objective token {bad!r}"
                )
        res = float(self.residual)
        if not isfinite(res) or res < 0.0:
            raise ValueError(f"Optimization residual must be finite and >= 0, got {self.residual!r}")
        object.__setattr__(self, "residual", res)
        object.__setattr__(self, "converged", bool(self.converged))

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ConvergenceStepRecord:
    """Single step on a numerical, solver, or active-space ladder."""

    step_index: int
    fidelity_level: FidelityLevel
    axis_name: str
    axis_value: Any
    observables: dict[str, Any]
    deltas: dict[str, float]
    solver_diagnostics: dict[str, Any]
    numerical_stable: bool
    solver_ok: bool
    wall_time_s: float
    peak_memory_mb: float
    cache_hit: bool
    artifact_sha256: str
    status: AACExitStatus
    notes: str = ""

    def __post_init__(self) -> None:
        if self.fidelity_level not in VALID_FIDELITY_LEVELS:
            raise ValueError(f"Invalid fidelity_level {self.fidelity_level!r}")
        if self.status not in VALID_AAC_EXIT_STATUSES:
            raise ValueError(f"Invalid step status {self.status!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.artifact_sha256):
            raise ValueError("artifact_sha256 must be a valid 64-char hex digest")
        object.__setattr__(
            self, "wall_time_s", _check_finite_positive("wall_time_s", self.wall_time_s, allow_zero=True)
        )
        object.__setattr__(
            self,
            "peak_memory_mb",
            _check_finite_positive("peak_memory_mb", self.peak_memory_mb, allow_zero=True),
        )

    def scientific_dict(self) -> dict[str, Any]:
        """Deterministic scientific view excluding host wall-time/memory telemetry."""
        return {
            "step_index": int(self.step_index),
            "fidelity_level": self.fidelity_level,
            "axis_name": self.axis_name,
            "axis_value": _freeze_wire(self.axis_value),
            "observables": _freeze_wire(self.observables),
            "deltas": _freeze_wire(self.deltas),
            "solver_diagnostics": _freeze_wire(self.solver_diagnostics),
            "numerical_stable": bool(self.numerical_stable),
            "solver_ok": bool(self.solver_ok),
            "artifact_sha256": self.artifact_sha256,
            "status": self.status,
            "notes": self.notes,
        }

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class ConvergenceStatusBreakdown:
    """Explicit separation between numerical/solver convergence, model completeness, and physical accuracy."""

    numerical_converged: bool
    solver_converged: bool
    model_complete: bool
    reference_stable: bool
    budget_ok: bool
    inputs_sufficient: bool
    exit_status: AACExitStatus
    model_gaps: tuple[str, ...] = ()
    experimental_discrepancy: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.exit_status not in VALID_AAC_EXIT_STATUSES:
            raise ValueError(f"Invalid exit_status {self.exit_status!r}")
        object.__setattr__(self, "model_gaps", tuple(str(g) for g in self.model_gaps))
        if self.exit_status == "converged":
            if not (
                self.numerical_converged
                and self.solver_converged
                and self.model_complete
                and self.reference_stable
                and self.budget_ok
                and self.inputs_sufficient
            ):
                raise ValueError(
                    "exit_status='converged' requires numerical, solver, model_complete, "
                    "reference_stable, budget_ok, and inputs_sufficient all True"
                )
            if self.model_gaps:
                raise ValueError("exit_status='converged' cannot have non-empty model_gaps")
        if self.exit_status == "model_incomplete" and self.model_complete:
            raise ValueError("exit_status='model_incomplete' contradicts model_complete=True")
        if (
            self.numerical_converged
            and self.solver_converged
            and self.reference_stable
            and self.budget_ok
            and self.inputs_sufficient
            and not self.model_complete
            and self.exit_status not in ("model_incomplete",)
        ):
            raise ValueError(
                "A numerically converged but physically incomplete model must report 'model_incomplete'"
            )

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class FrozenAACModelSnapshot:
    """Frozen pre-evaluation AAC model, convergence rules, evaluation mask, and provenance hashes."""

    material: str
    mode: AACMode
    fidelity_level: FidelityLevel
    parameter_values: dict[str, Any]
    parameter_origins: dict[str, str]
    computed_optimizations: tuple[ComputedOptimizationRecord, ...]
    convergence_rules: dict[str, Any]
    evaluation_mask: dict[str, Any]
    exit_status: AACExitStatus
    status_breakdown: ConvergenceStatusBreakdown
    used_target_observables: tuple[str, ...] = ()
    parameter_hash: str = ""
    convergence_rules_hash: str = ""
    evaluation_mask_hash: str = ""
    snapshot_sha256: str = ""

    def __post_init__(self) -> None:
        if self.mode not in VALID_AAC_MODES:
            raise ProvenanceViolationError(f"Invalid AAC mode {self.mode!r}")
        if self.fidelity_level not in VALID_FIDELITY_LEVELS:
            raise ValueError(f"Invalid fidelity_level {self.fidelity_level!r}")
        if self.exit_status != self.status_breakdown.exit_status:
            raise ValueError("Snapshot exit_status mismatches status_breakdown.exit_status")

        used_targets = tuple(str(x) for x in self.used_target_observables)
        object.__setattr__(self, "used_target_observables", used_targets)
        opts = tuple(self.computed_optimizations)
        object.__setattr__(self, "computed_optimizations", opts)

        if set(self.parameter_values.keys()) != set(self.parameter_origins.keys()):
            raise ProvenanceViolationError("parameter_values and parameter_origins must have identical keys")

        if self.mode in ("ab_initio", "literature_constrained") and used_targets:
            raise ProvenanceViolationError(
                f"AAC mode={self.mode!r} forbids reading target observables prior to blind evaluation: {used_targets}"
            )
        for pname, origin in self.parameter_origins.items():
            if self.mode == "ab_initio" and origin not in AB_INITIO_ALLOWED_ORIGINS:
                raise ProvenanceViolationError(
                    f"Mode A forbids non-ab-initio origin {origin!r} for parameter {pname!r}"
                )
            if self.mode == "literature_constrained" and origin == "target_spectrum_fit":
                raise ProvenanceViolationError(
                    f"Mode B forbids target_spectrum_fit origin on parameter {pname!r}"
                )
            if self.mode == "ab_initio" and ("empirical" in pname.lower() or "target_fit" in pname.lower()):
                raise ProvenanceViolationError(f"Mode A forbids empirical/fitted parameter {pname!r}")

        p_hash = canonical_hash(
            {
                "material": self.material,
                "mode": self.mode,
                "fidelity_level": self.fidelity_level,
                "parameter_values": _freeze_wire(self.parameter_values),
                "parameter_origins": _freeze_wire(self.parameter_origins),
                "computed_optimizations": [_freeze_wire(o) for o in opts],
            }
        )
        c_hash = canonical_hash(_freeze_wire(self.convergence_rules))
        m_hash = canonical_hash(_freeze_wire(self.evaluation_mask))
        for field_name, computed in (
            ("parameter_hash", p_hash),
            ("convergence_rules_hash", c_hash),
            ("evaluation_mask_hash", m_hash),
        ):
            supplied = getattr(self, field_name)
            if supplied and supplied != computed:
                raise ValueError(f"{field_name} mismatch against sealed snapshot content")
            object.__setattr__(self, field_name, computed)

        s_hash = canonical_hash(
            {
                "parameter_hash": p_hash,
                "convergence_rules_hash": c_hash,
                "evaluation_mask_hash": m_hash,
                "exit_status": self.exit_status,
                "status_breakdown": self.status_breakdown.to_dict(),
                "used_target_observables": list(used_targets),
            }
        )
        if self.snapshot_sha256 and self.snapshot_sha256 != s_hash:
            raise ValueError("snapshot_sha256 mismatch against sealed frozen snapshot")
        object.__setattr__(self, "snapshot_sha256", s_hash)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class AACPlanSpec:
    """Dry-run execution & resource plan before running expensive steps."""

    material: str
    mode: AACMode
    fidelity_levels: tuple[FidelityLevel, ...]
    dimensions: tuple[ConvergenceDimensionSpec, ...]
    tolerances: ConvergenceToleranceSpec
    budget: CostBudgetSpec
    estimated_steps: int
    estimated_wall_time_s: float
    estimated_peak_memory_mb: float
    slurm_script_preview: str = ""
    plan_sha256: str = ""

    def __post_init__(self) -> None:
        if self.mode not in VALID_AAC_MODES:
            raise ProvenanceViolationError(f"Invalid AAC mode {self.mode!r}")
        levels = tuple(self.fidelity_levels)
        dims = tuple(self.dimensions)
        if not levels or any(lvl not in VALID_FIDELITY_LEVELS for lvl in levels):
            raise ValueError(f"Invalid fidelity_levels {levels!r}")
        object.__setattr__(self, "fidelity_levels", levels)
        object.__setattr__(self, "dimensions", dims)
        digest = canonical_hash(
            {
                "material": self.material,
                "mode": self.mode,
                "fidelity_levels": list(levels),
                "dimensions": [d.to_dict() for d in dims],
                "tolerances": self.tolerances.to_dict(),
                "budget": self.budget.to_dict(),
                "estimated_steps": int(self.estimated_steps),
                "estimated_wall_time_s": float(self.estimated_wall_time_s),
                "estimated_peak_memory_mb": float(self.estimated_peak_memory_mb),
                "slurm_script_preview": self.slurm_script_preview,
            }
        )
        if self.plan_sha256 and self.plan_sha256 != digest:
            raise ValueError("plan_sha256 mismatch")
        object.__setattr__(self, "plan_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


@dataclass(frozen=True)
class AACRunReport:
    """Complete archived AAC pilot report with separated deterministic scientific hash and runtime telemetry."""

    plan: AACPlanSpec
    history: tuple[ConvergenceStepRecord, ...]
    frozen_snapshot: FrozenAACModelSnapshot
    baseline_reproduction: dict[str, Any]
    solver_parity: dict[str, Any]
    blind_evaluation: dict[str, Any]
    holdout_evaluation: dict[str, Any]
    runtime_telemetry: dict[str, Any]
    negative_results: tuple[str, ...]
    disclaimer: str
    stages: dict[str, Any] = field(default_factory=dict)
    scientific_payload_sha256: str = ""

    def __post_init__(self) -> None:
        hist = tuple(self.history)
        neg = tuple(str(x) for x in self.negative_results)
        object.__setattr__(self, "history", hist)
        object.__setattr__(self, "negative_results", neg)
        if not self.disclaimer.strip():
            raise ValueError("AACRunReport requires an explicit physical-scope disclaimer")
        digest = canonical_hash(self.scientific_payload())
        if self.scientific_payload_sha256 and self.scientific_payload_sha256 != digest:
            raise ValueError("scientific_payload_sha256 mismatch")
        object.__setattr__(self, "scientific_payload_sha256", digest)

    def scientific_payload(self) -> dict[str, Any]:
        """Deterministic scientific payload invariant across repeated CPU runs (excludes wall-clock telemetry)."""
        return {
            "plan": self.plan.to_dict(),
            "history": [step.scientific_dict() for step in self.history],
            "frozen_snapshot": self.frozen_snapshot.to_dict(),
            "baseline_reproduction": _freeze_wire(self.baseline_reproduction),
            "solver_parity": _freeze_wire(self.solver_parity),
            "blind_evaluation": _freeze_wire(self.blind_evaluation),
            "holdout_evaluation": _freeze_wire(self.holdout_evaluation),
            "negative_results": list(self.negative_results),
            "disclaimer": self.disclaimer,
            "stages": _freeze_wire(self.stages),
        }

    def to_dict(self) -> dict[str, Any]:
        return _freeze_wire(asdict(self))


__all__ = [
    "AACExitStatus",
    "AACMode",
    "AACPlanSpec",
    "AACRunReport",
    "AxisKind",
    "COMPUTED_OPTIMIZATION_CATEGORIES",
    "ComputedOptimizationRecord",
    "ConvergenceDimensionSpec",
    "ConvergenceStatusBreakdown",
    "ConvergenceStepRecord",
    "ConvergenceToleranceSpec",
    "CostBudgetSpec",
    "FidelityLevel",
    "FrozenAACModelSnapshot",
    "VALID_AAC_EXIT_STATUSES",
    "VALID_AAC_MODES",
    "VALID_FIDELITY_LEVELS",
]
