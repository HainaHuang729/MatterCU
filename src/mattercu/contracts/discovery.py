"""Layer 0 records for structural ensembles and the evidence used in discovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isclose, isfinite
from numbers import Integral, Real
from typing import Literal

from mattercu.contracts._eos import bm3_volume_ratio
from mattercu.contracts.records import ProvenanceRecord, SplitLeakageError


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _integer(value, name, minimum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or (minimum is not None and value < minimum)
    ):
        bound = "" if minimum is None else f" >= {minimum}"
        raise ValueError(f"{name} must be an integer{bound}")
    return int(value)


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _labels(values, name):
    if isinstance(values, str):
        raise TypeError(f"{name} must be a sequence of labels")
    result = tuple(_label(v, name) for v in values)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate labels")
    return result


def _provenance(value):
    if not isinstance(value, ProvenanceRecord):
        raise TypeError("provenance must be a ProvenanceRecord")


class _FrozenDict(dict):
    """Retain dict/JSON/dataclasses.asdict compatibility for immutable scalar records."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("Frozen discovery record")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly

    def __deepcopy__(self, memo):
        return self


def _freeze(value):
    if isinstance(value, Mapping):
        return _FrozenDict((k, _freeze(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class DefectSpec:
    """Charge and twice-spin describe the specified defect complex in one supercell."""

    kind: Literal["vacancy", "substitution", "interstitial", "antisite", "strain", "polymorph"]
    site_species: str
    replacement_species: str | None = None
    charge_state: int = 0
    spin_state_two_s: int = 0
    count: int = 1
    concentration: float | None = None

    def __post_init__(self):
        if self.kind not in ("vacancy", "substitution", "interstitial", "antisite", "strain", "polymorph"):
            raise ValueError(f"Unknown defect kind {self.kind!r}")
        _label(self.site_species, "site_species")
        if self.replacement_species is not None:
            _label(self.replacement_species, "replacement_species")
        if self.kind in ("substitution", "antisite") and self.replacement_species in (
            None,
            self.site_species,
        ):
            raise ValueError("Substitution and antisite defects require a different replacement species")
        if self.kind == "vacancy" and self.replacement_species is not None:
            raise ValueError("A vacancy cannot have a replacement species")
        _integer(self.charge_state, "charge_state")
        _integer(self.spin_state_two_s, "spin_state_two_s", 0)
        _integer(self.count, "count", 1)
        if self.concentration is not None and not 0 <= _finite(self.concentration, "concentration") <= 1:
            raise ValueError("concentration must lie in [0, 1]")


@dataclass(frozen=True)
class ChemicalPotentialBounds:
    """Poor and rich chemical potentials in eV per atom on the bulk energy reference."""

    reservoirs: dict[str, tuple[float, float]]
    reference_notes: str = ""

    def __post_init__(self):
        if not isinstance(self.reservoirs, Mapping) or not isinstance(self.reference_notes, str):
            raise TypeError("Chemical potentials require a reservoir mapping and string reference notes")
        bounds = {}
        for species, pair in self.reservoirs.items():
            _label(species, "reservoir species")
            lo, hi = (_finite(mu, "chemical potential") for mu in pair)
            if lo > hi:
                raise ValueError(f"Reversed chemical potential bounds for {species}")
            bounds[species] = (lo, hi)
        object.__setattr__(self, "reservoirs", _FrozenDict(bounds))


def _supercell_matrix(matrix):
    rows = tuple(tuple(_integer(v, "supercell_matrix") for v in row) for row in matrix)
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError("supercell_matrix must have shape (3, 3)")
    (a, b, c), (d, e, f), (g, h, i) = rows
    if a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) <= 0:
        raise ValueError("supercell_matrix must have positive determinant")
    return rows


@dataclass(frozen=True)
class EnsembleMemberSpec:
    member_id: str
    material_family: str
    formula: str
    structure_type: str
    composition_vector: dict[str, float]
    supercell_matrix: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    min_periodic_image_distance_ang: float
    pressure_gpa: float = 0.0
    strain_tensor_diag: tuple[float, float, float] = (0.0, 0.0, 0.0)
    polymorph_label: str = "ambient"
    defects: tuple[DefectSpec, ...] = ()
    finite_size_error_estimate_ev: float | None = None
    configurational_sampling_error_ev: float | None = None
    provenance: ProvenanceRecord = field(kw_only=True)
    epistemic_status: Literal["theoretical_candidate", "rejected_candidate", "failure_case"] = field(
        default="theoretical_candidate", kw_only=True
    )

    def __post_init__(self):
        if self.epistemic_status not in ("theoretical_candidate", "rejected_candidate", "failure_case"):
            raise ValueError("Invalid ensemble candidate status")
        for name in ("member_id", "material_family", "formula", "structure_type", "polymorph_label"):
            _label(getattr(self, name), name)
        if not isinstance(self.composition_vector, Mapping):
            raise TypeError("composition_vector must map species to amounts")
        counts = {_label(k, "species"): _finite(v, "composition") for k, v in self.composition_vector.items()}
        if not counts or min(counts.values()) < 0 or max(counts.values()) <= 0:
            raise ValueError("composition_vector must contain nonnegative amounts and at least one atom")
        if _finite(self.min_periodic_image_distance_ang, "min_periodic_image_distance_ang") <= 0:
            raise ValueError("Minimum periodic image distance must be positive")
        _finite(self.pressure_gpa, "pressure_gpa")
        strain = tuple(_finite(x, "strain_tensor_diag") for x in self.strain_tensor_diag)
        if len(strain) != 3:
            raise ValueError("strain_tensor_diag must have three components")
        for name in ("finite_size_error_estimate_ev", "configurational_sampling_error_ev"):
            value = getattr(self, name)
            if value is not None and _finite(value, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        defects = tuple(self.defects)
        if not all(isinstance(d, DefectSpec) for d in defects):
            raise ValueError("defects must contain DefectSpec records")
        _provenance(self.provenance)
        object.__setattr__(self, "composition_vector", _FrozenDict(counts))
        object.__setattr__(self, "supercell_matrix", _supercell_matrix(self.supercell_matrix))
        object.__setattr__(self, "strain_tensor_diag", strain)
        object.__setattr__(self, "defects", defects)


@dataclass(frozen=True)
class PressurePhasePolicy:
    """Validity domain of a fixed-B0, third-order Birch–Murnaghan trial from ambient pressure."""

    v0_ang3: float
    b0_gpa: float
    b0_prime: float = 4.0
    max_extrapolated_compression: float = 0.15
    max_anisotropy_ratio: float = 0.12
    known_transition_pressures_gpa: tuple[float, ...] = ()

    def __post_init__(self):
        for name in ("v0_ang3", "b0_gpa"):
            if _finite(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        _finite(self.b0_prime, "b0_prime")
        if _finite(self.max_extrapolated_compression, "max_extrapolated_compression") < 0:
            raise ValueError("max_extrapolated_compression must be nonnegative")
        if _finite(self.max_anisotropy_ratio, "max_anisotropy_ratio") < 0:
            raise ValueError("max_anisotropy_ratio must be nonnegative")
        transitions = tuple(
            sorted({_finite(p, "transition pressure") for p in self.known_transition_pressures_gpa})
        )
        object.__setattr__(self, "known_transition_pressures_gpa", transitions)

    def volume_guess_ang3(self, pressure_gpa: float) -> float:
        """Trial volume on the BM3 branch connected to the ambient state."""
        return self.v0_ang3 * bm3_volume_ratio(
            _finite(pressure_gpa, "pressure_gpa"), self.b0_gpa, self.b0_prime
        )

    def audit_pressure_regime(
        self, pressure_gpa, observed_volume_ang3=None, ca_ratio_initial=None, ca_ratio_final=None
    ) -> tuple[bool, str, list[str]]:
        """Test the path from zero pressure, the volume change and relative change in c/a."""
        p = _finite(pressure_gpa, "pressure_gpa")
        warnings = []
        crossed = [t for t in self.known_transition_pressures_gpa if p and min(0, p) <= t <= max(0, p)]
        if crossed:
            warnings.append(f"Pressure path crosses a known structural/magnetic transition at {crossed} GPa")

        limit = self.max_extrapolated_compression
        volumes = []
        try:
            volumes.append(self.volume_guess_ang3(p))
        except ValueError as exc:
            warnings.append(str(exc))
        if observed_volume_ang3 is not None:
            v = _finite(observed_volume_ang3, "observed_volume_ang3")
            if v <= 0:
                raise ValueError("observed_volume_ang3 must be positive")
            volumes.append(v)
        changes = (abs(v / self.v0_ang3 - 1) for v in volumes)
        exceeds = any(delta > limit and not isclose(delta, limit, abs_tol=1e-12) for delta in changes)
        if exceeds:
            warnings.append(f"Volume compression/expansion exceeds the fixed-B0 limit of {limit:g}")
        if (ca_ratio_initial is None) != (ca_ratio_final is None):
            raise ValueError("Supply both initial and final c/a ratios")
        if ca_ratio_initial is not None:
            start, end = (
                _finite(ca_ratio_initial, "ca_ratio_initial"),
                _finite(ca_ratio_final, "ca_ratio_final"),
            )
            if min(start, end) <= 0:
                raise ValueError("c/a ratios must be positive")
            change = abs(end / start - 1)
            if change > self.max_anisotropy_ratio and not isclose(
                change, self.max_anisotropy_ratio, abs_tol=1e-12
            ):
                warnings.append(
                    f"Relative c/a anisotropy change {change:g} exceeds {self.max_anisotropy_ratio:g}"
                )
        if warnings:
            return False, "Fixed-B0 extrapolation requires vc-relax. " + ". ".join(warnings), warnings
        return True, "Within the fixed-B0 pressure domain", []


@dataclass(frozen=True)
class StabilityAssessment:
    member_id: str
    evidence_level: Literal[
        "dft_verified_stability", "phonon_verified_dynamic_only", "model_proxy_only", "not_evaluated"
    ]
    thermodynamic_stable: bool | None
    dynamical_stable: bool | None
    formation_energy_ev: float | None = None
    hull_distance_ev_per_atom: float | None = None
    enthalpy_delta_mev_per_fu: float | None = None
    min_optical_phonon_cm1: float | None = None
    n_imaginary_optical: int | None = None
    magnetic_ground_state: str = "not_evaluated"
    notes: str = ""

    def __post_init__(self):
        _label(self.member_id, "member_id")
        _label(self.magnetic_ground_state, "magnetic_ground_state")
        if not isinstance(self.notes, str):
            raise TypeError("notes must be a string")
        for flag in (self.thermodynamic_stable, self.dynamical_stable):
            if flag is not None and not isinstance(flag, bool):
                raise ValueError("Stability flags must be booleans or None")
        for name in (
            "formation_energy_ev",
            "hull_distance_ev_per_atom",
            "enthalpy_delta_mev_per_fu",
            "min_optical_phonon_cm1",
        ):
            value = getattr(self, name)
            if value is not None:
                _finite(value, name)
        if self.hull_distance_ev_per_atom is not None and self.hull_distance_ev_per_atom < 0:
            raise ValueError("Distance above the convex hull must be nonnegative")
        if self.n_imaginary_optical is not None:
            _integer(self.n_imaginary_optical, "n_imaginary_optical", 0)
            if self.n_imaginary_optical and self.dynamical_stable:
                raise ValueError("Imaginary optical modes contradict dynamical stability")
        if self.evidence_level == "dft_verified_stability":
            if (
                self.thermodynamic_stable is None
                or self.dynamical_stable is None
                or self.hull_distance_ev_per_atom is None
            ):
                raise ValueError("DFT verification requires convex-hull evidence and both stability flags")
        elif self.evidence_level == "phonon_verified_dynamic_only":
            if (
                self.dynamical_stable is None
                or self.thermodynamic_stable is not None
                or self.hull_distance_ev_per_atom is not None
            ):
                raise ValueError("Phonon-only evidence supports only a dynamical stability flag")
        elif self.evidence_level in ("model_proxy_only", "not_evaluated"):
            if self.dynamical_stable is not None or self.thermodynamic_stable is not None:
                raise ValueError("Proxy or unevaluated evidence cannot certify stability flags")
        else:
            raise ValueError(f"Unknown evidence level {self.evidence_level!r}")


@dataclass(frozen=True)
class GroupedSplitSpec:
    group_by: Literal["material_family", "structure_type", "pressure_regime", "composition"]
    train_groups: tuple[str, ...]
    holdout_groups: tuple[str, ...]

    def __post_init__(self):
        if self.group_by not in ("material_family", "structure_type", "pressure_regime", "composition"):
            raise ValueError(f"Unknown grouping {self.group_by!r}")
        train, holdout = (
            _labels(self.train_groups, "train_groups"),
            _labels(self.holdout_groups, "holdout_groups"),
        )
        if set(train).intersection(holdout):
            raise SplitLeakageError("Train and holdout groups overlap")
        object.__setattr__(self, "train_groups", train)
        object.__setattr__(self, "holdout_groups", holdout)


@dataclass(frozen=True)
class OODFallbackRecord:
    candidate_id: str
    triggered: bool
    metric_name: str
    metric_value: float
    threshold: float
    fallback_solver: str
    surrogate_value: float | None
    high_fidelity_value: float | None
    abs_fallback_error: float | None

    def __post_init__(self):
        _label(self.candidate_id, "candidate_id")
        _label(self.metric_name, "metric_name")
        if not isinstance(self.triggered, bool):
            raise TypeError("triggered must be a boolean")
        if self.triggered:
            _label(self.fallback_solver, "fallback_solver")
        _finite(self.metric_value, "metric_value")
        _finite(self.threshold, "threshold")
        for value in (self.surrogate_value, self.high_fidelity_value, self.abs_fallback_error):
            if value is not None:
                _finite(value, "fallback value")
        if self.abs_fallback_error is not None:
            if (
                self.surrogate_value is None
                or self.high_fidelity_value is None
                or self.abs_fallback_error < 0
            ):
                raise ValueError("An absolute fallback error requires both predictions")
            if not isclose(
                self.abs_fallback_error, abs(self.surrogate_value - self.high_fidelity_value), abs_tol=1e-12
            ):
                raise ValueError("Inconsistent absolute fallback error")


@dataclass(frozen=True)
class IdentifiabilityDiagnostics:
    condition_number: float
    effective_rank: int
    total_parameters: int
    worst_parameter_uncertainty: float
    well_conditioned: bool

    def __post_init__(self):
        rank = _integer(self.effective_rank, "effective_rank", 0)
        total = _integer(self.total_parameters, "total_parameters", 1)
        if rank > total or not isinstance(self.well_conditioned, bool):
            raise ValueError("Invalid effective rank or well_conditioned flag")
        # Infinite condition numbers/uncertainties are meaningful for singular inversions.
        for name, minimum in (("condition_number", 1), ("worst_parameter_uncertainty", 0)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Real) or not v >= minimum:
                raise ValueError(f"Invalid {name}")
            if self.well_conditioned and (rank != total or not isfinite(v)):
                raise ValueError("A well-conditioned inversion must be finite and full rank")


@dataclass(frozen=True)
class ParetoRecommendationBundle:
    """Candidate identifiers on a common Pareto front and the objectives used to rank them."""

    candidate_ids: tuple[str, ...]
    objective_names: tuple[str, ...]
    provenance: ProvenanceRecord
    top_candidates: tuple[dict, ...] = ()
    alternative_candidates: tuple[dict, ...] = ()
    rejected_or_failed_cases: tuple[dict, ...] = ()
    recomputation_plan: tuple[dict, ...] = ()
    acquisition_history: tuple[dict, ...] = ()

    def __post_init__(self):
        _provenance(self.provenance)
        for name in ("candidate_ids", "objective_names"):
            object.__setattr__(self, name, _labels(getattr(self, name), name))
        if not self.objective_names:
            raise ValueError("A Pareto front requires at least one objective")
        for name in (
            "top_candidates",
            "alternative_candidates",
            "rejected_or_failed_cases",
            "recomputation_plan",
            "acquisition_history",
        ):
            object.__setattr__(self, name, _freeze(tuple(getattr(self, name))))
        candidates = (*self.top_candidates, *self.alternative_candidates)
        _labels(
            (row["candidate_id"] for row in (*candidates, *self.rejected_or_failed_cases)), "candidate IDs"
        )
        if (
            self.top_candidates
            and tuple(r["candidate_id"] for r in self.top_candidates) != self.candidate_ids
        ):
            raise ValueError("Top candidate IDs must match the reported Pareto front")
        if any(row["epistemic_status"] != "theoretical_candidate" for row in candidates):
            raise ValueError("Recommendations must be theoretical candidates")
        if any(
            r["epistemic_status"] not in ("rejected_candidate", "failure_case")
            for r in self.rejected_or_failed_cases
        ):
            raise ValueError("Invalid rejection status")


@dataclass(frozen=True)
class DiscoveryJobManifest:
    job_id: str
    members: tuple[EnsembleMemberSpec, ...]
    provenance: ProvenanceRecord
    grouped_split: GroupedSplitSpec | None = None
    recommendations: ParetoRecommendationBundle | None = None
    code_tree_hash: str = ""
    input_hash: str = ""
    input_manifest: dict = field(default_factory=dict)
    task_keys: dict[str, str] = field(default_factory=dict)
    domain_of_applicability: dict = field(default_factory=dict)

    def __post_init__(self):
        _label(self.job_id, "job_id")
        _provenance(self.provenance)
        members = tuple(self.members)
        if not all(isinstance(m, EnsembleMemberSpec) for m in members):
            raise ValueError("members must contain EnsembleMemberSpec records")
        ids = _labels((m.member_id for m in members), "manifest member IDs")
        if self.task_keys and set(self.task_keys) != set(ids):
            raise ValueError("Task keys must cover every manifest member")
        for name in ("input_manifest", "task_keys", "domain_of_applicability"):
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        if self.grouped_split is not None and not isinstance(self.grouped_split, GroupedSplitSpec):
            raise ValueError("Invalid grouped_split")
        if self.recommendations is not None and (
            not isinstance(self.recommendations, ParetoRecommendationBundle)
            or not set(self.recommendations.candidate_ids).issubset(ids)
        ):
            raise ValueError("Recommendations must identify members of this job")
        object.__setattr__(self, "members", members)
