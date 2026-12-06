"""Layer 0 contracts for provenance, probe design and predictive transfer."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
from math import isfinite
from numbers import Integral, Real
import re
from types import UnionType
from typing import Any, Literal, get_args, get_origin, get_type_hints

from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError

TierId = Literal[
    "A_ab_initio_only",
    "B_independent_prior",
    "C_independent_sample_probe",
    "D_target_calibrated_reconstruction",
]
LevelId = Literal["H0", "H1", "H2", "H3"]
DataRole = Literal[
    "known_condition_input",
    "measured_observable",
    "processed_product",
    "derived_fit_parameter",
    "target_spectrum",
    "model_assumption",
    "reused_literature_point",
]
TIERS = get_args(TierId)
ROLES = get_args(DataRole)
BLIND_FORBIDDEN = frozenset(("derived_fit_parameter", "target_spectrum"))


def _readonly(*args, **kwargs):
    raise TypeError("Immutable MPF record")


class _FrozenDict(dict):
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly


class _FrozenList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = clear = extend = insert = _readonly
    pop = remove = reverse = sort = _readonly


def _wire(value):
    if isinstance(value, _Record):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: _wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(v) for v in value]
    return value


@lru_cache(maxsize=None)
def _types(cls):
    return get_type_hints(cls)


def _field(value, hint):
    """Validate wire types and detach every mutable input, including arbitrary diagnostics."""
    origin, args = get_origin(hint), get_args(hint)
    if origin is UnionType:
        for option in args:
            try:
                return _field(value, option)
            except (TypeError, ValueError):
                pass
    elif origin is Literal:
        if value in args:
            return value
    elif isinstance(value, dict) and (origin is dict or hint is Any):
        if all(isinstance(k, str) and k.strip() for k in value):
            return _FrozenDict((k, _field(v, args[1] if args else Any)) for k, v in value.items())
    elif isinstance(value, (tuple, list)) and (origin in (list, tuple) or hint is Any):
        if origin is tuple:
            if args[-1] is Ellipsis:
                return tuple(_field(v, args[0]) for v in value)
            if len(args) == len(value):
                return tuple(_field(v, t) for v, t in zip(value, args))
        else:
            return _FrozenList(_field(v, args[0] if args else Any) for v in value)
    elif isinstance(hint, type) and issubclass(hint, _Record):
        return value if isinstance(value, hint) else hint(**value)
    elif isinstance(value, Real) and not isinstance(value, bool) and (hint is float or hint is Any):
        if isfinite(value):
            return int(value) if hint is Any and isinstance(value, Integral) else float(value)
    elif type(value) is hint or hint is Any and (value is None or type(value) in (bool, str)):
        return value
    raise ValueError(f"Invalid value {value!r} for {hint}")


class _Record:
    def __post_init__(self):
        for name, hint in _types(type(self)).items():
            object.__setattr__(self, name, _field(getattr(self, name), hint))

    def to_dict(self):
        return {f.name: _wire(getattr(self, f.name)) for f in fields(self)}

    def _seal(self, name):
        payload = self.to_dict()
        supplied = payload.pop(name)
        digest = canonical_hash(payload)
        if supplied and supplied != digest:
            raise ValueError(f"{name} mismatches canonical content")
        object.__setattr__(self, name, digest)


@dataclass(frozen=True)
class ObservationLineageRecord(_Record):
    obs_id: str
    paper_doi: str
    lab_sample_id: str
    specimen_id: str
    panel_ref: str
    source_file: str
    source_sha256: str
    correlated_scan_group: str
    data_role: DataRole
    measurement_or_processing: str
    team_credit: str
    unit: str
    uncertainty_note: str
    license_spdx: str
    minimum_input_tier: TierId = TIERS[0]

    def __post_init__(self):
        super().__post_init__()
        if any(not getattr(self, f.name).strip() for f in fields(self) if f.name != "correlated_scan_group"):
            raise ValueError("Missing observation provenance")
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("source_sha256 must identify the actual source bytes")


@dataclass(frozen=True)
class SpecimenConditionSpec(_Record):
    specimen_id: str
    material_family: str
    formula: str
    nominal_doping_p: float
    independent_carrier_density: float | None
    dft_background_charge: float | None
    lattice_a_ang: float
    lattice_c_ang: float
    lattice_reference_doi: str
    thickness_nm: float | None
    substrate: str
    capping_layer: str
    temperature_k: float
    scattering_angle_deg: float
    incident_polarization: str
    instrument_fwhm_mev: float
    instrument_resolution_source: str
    momentum_resolution_inv_ang: float
    transport_tc_onset_k: float | None
    prior_source_applicability_note: str
    carrier_density_source: str | None = None

    def __post_init__(self):
        super().__post_init__()
        source = (self.carrier_density_source or "").strip().lower()
        if self.independent_carrier_density is not None and source in {
            "",
            "unknown",
            "unmeasured",
            "nominal",
            "nominal_doping",
            "nominal_doping_p",
            "tot_charge",
            "dft",
            "dft_background_charge",
            "background_charge",
        }:
            raise ProvenanceViolationError("Carrier density requires an independent measurement source")
        if self.independent_carrier_density is None and source:
            raise ProvenanceViolationError("A carrier-density source requires a measured value")
        if (
            min(
                self.lattice_a_ang,
                self.lattice_c_ang,
                self.instrument_fwhm_mev,
                self.momentum_resolution_inv_ang,
            )
            <= 0
            or not 0 < self.scattering_angle_deg <= 180
            or self.temperature_k < 0
        ):
            raise ValueError("Invalid specimen geometry, temperature or resolution")


@dataclass(frozen=True)
class InputTierSpec(_Record):
    tier_id: TierId
    is_blind_prediction: bool
    allowed_roles: tuple[DataRole, ...]
    forbidden_roles: tuple[DataRole, ...]
    description: str

    def __post_init__(self):
        super().__post_init__()
        if self.tier_id == TIERS[-1] and self.is_blind_prediction:
            raise ValueError("Tier D requires a target-calibrated designation")
        if self.tier_id != TIERS[-1] and not self.is_blind_prediction:
            raise ProvenanceViolationError(f"{self.tier_id} requires a blind prediction")
        if self.is_blind_prediction and BLIND_FORBIDDEN.intersection(self.allowed_roles):
            raise ProvenanceViolationError("Blind inputs cannot include fitted parameters or target spectra")
        if set(self.allowed_roles).intersection(self.forbidden_roles):
            raise ProvenanceViolationError("Allowed and forbidden roles overlap")


@dataclass(frozen=True)
class NestedPhysicsLevelSpec(_Record):
    level_id: LevelId
    name: str
    free_parameter_names: tuple[str, ...]
    derived_parameter_names: tuple[str, ...]
    fixed_assumption_names: tuple[str, ...]
    parameter_bounds: dict[str, tuple[float, float]]
    computational_cost_weight: float
    independent_measurement_cost_weight: float
    symmetry_and_conservation_notes: tuple[str, ...]
    scope_note: str

    def __post_init__(self):
        super().__post_init__()
        names = (*self.free_parameter_names, *self.derived_parameter_names, *self.fixed_assumption_names)
        if len(set(names)) != len(names):
            raise ValueError("Double counting among free, derived and fixed coordinates")
        if set(self.parameter_bounds) != set(self.free_parameter_names) or any(
            lo >= hi for lo, hi in self.parameter_bounds.values()
        ):
            raise ValueError("Each free coordinate needs finite increasing bounds")
        if min(self.computational_cost_weight, self.independent_measurement_cost_weight) < 0:
            raise ValueError("Costs must be nonnegative")


@dataclass(frozen=True)
class IdentifiabilityReport(_Record):
    level_id: LevelId
    probe_configuration: tuple[str, ...]
    parameter_names: tuple[str, ...]
    singular_values: tuple[float, ...]
    condition_number: float | None  # None for an exactly singular or empty design
    effective_rank: int
    rank_threshold: float
    null_space_directions: list[dict[str, Any]]
    sobol_s1: dict[str, float]
    sobol_st: dict[str, float]
    profile_likelihood_95ci: dict[str, tuple[float, float]]
    posterior_correlation_matrix: list[list[float]]
    shared_vs_specimen_vs_nuisance_diagnostics: dict[str, Any]
    identifiable_parameter_count: int


@dataclass(frozen=True)
class CrossExperimentTransferResult(_Record):
    experiment_id: str
    tier_id: TierId
    level_id: LevelId
    target_scope: str
    provenance_class: Literal[
        "published_paper_data", "published_paper_summary", "synthetic_cross_modal_benchmark"
    ]
    is_blind_prediction: bool
    held_out_groups: tuple[str, ...]
    channel_errors: dict[str, float]
    weighted_nll: float
    empirical_95_coverage: float | None
    ood_flags: tuple[str, ...]
    meets_predeclared_thresholds: bool
    failure_reason: str | None
    input_obs_ids: tuple[str, ...] = ()
    held_out_obs_ids: tuple[str, ...] = ()
    scored_obs_ids: tuple[str, ...] = ()
    report_sha256: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.is_blind_prediction != (self.tier_id != TIERS[-1]):
            raise ValueError("Transfer blind status conflicts with tier")
        if self.is_blind_prediction and not self.held_out_groups:
            raise ValueError("A blind result needs held-out evidence")
        if self.empirical_95_coverage is not None and not 0 <= self.empirical_95_coverage <= 1:
            raise ValueError("Invalid coverage")
        self._seal("report_sha256")


@dataclass(frozen=True)
class MPFParetoPoint(_Record):
    model_id: str
    tier_id: TierId
    level_id: LevelId
    named_parameter_count: int
    effective_rank: int
    independent_measurement_cost: float
    computational_cost: float
    out_of_group_error: float
    pareto_rank: int
    is_adequate: bool
    epistemic_status: str


@dataclass(frozen=True)
class MPFStudyReport(_Record):
    specimens: dict[str, SpecimenConditionSpec]
    lineage: dict[str, ObservationLineageRecord]
    tiers: tuple[InputTierSpec, ...]
    levels: tuple[NestedPhysicsLevelSpec, ...]
    transfer_results: tuple[CrossExperimentTransferResult, ...]
    pareto_points: tuple[MPFParetoPoint, ...]
    identifiability_reports: tuple[IdentifiabilityReport, ...]
    probe_ablation: dict[str, Any]
    hierarchical_posterior: dict[str, Any]
    thresholds: dict[str, float]
    tier_a_conclusion: str
    aac_priority_parameters: tuple[str, ...]
    missing_channel_diagnostics: dict[str, Any]
    protocol: dict[str, Any]
    seed: int
    study_sha256: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._seal("study_sha256")

    @property
    def pareto_frontier(self):
        return tuple(p for p in self.pareto_points if p.pareto_rank == 1)
