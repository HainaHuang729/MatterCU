"""Layer 0 contracts for condition-resolved superconductivity data and fingerprints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from functools import lru_cache
import json
import math
from pathlib import PurePosixPath
import re
from types import UnionType
from typing import Any, Literal, get_args, get_origin, get_type_hints

from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.records import SplitLeakageError


def _readonly(*args, **kwargs):
    raise TypeError("Frozen SC record")


class _FrozenDict(dict):
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly


class _FrozenList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _readonly
    append = clear = extend = insert = pop = remove = reverse = sort = _readonly


def _freeze_json(value):
    """Copy JSON data so input aliases cannot invalidate a frozen content hash."""
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return _FrozenDict((k, _freeze_json(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return _FrozenList(_freeze_json(item) for item in value)
    if (
        value is None
        or isinstance(value, (bool, int, str))
        or isinstance(value, float)
        and math.isfinite(value)
    ):
        return value
    raise ValueError("Metadata must contain finite JSON data with string keys")


def _field_value(value, hint, name):
    """Validate the declared wire types and detach mutable containers on construction."""
    origin, args = get_origin(hint), get_args(hint)
    if hint is Any:
        return _freeze_json(value)
    if origin is UnionType:
        for variant in args:
            try:
                return _field_value(value, variant, name)
            except ValueError:
                continue
    elif origin is Literal:
        if value in args:
            return value
    elif origin is dict:
        if isinstance(value, dict) and all(isinstance(key, str) and key.strip() for key in value):
            return _FrozenDict((key, _field_value(v, args[1], name)) for key, v in value.items())
    elif origin in (tuple, list):
        if isinstance(value, (list, tuple)):
            if origin is list:
                return _FrozenList(_field_value(v, args[0], name) for v in value)
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(_field_value(v, args[0], name) for v in value)
            if len(args) == len(value):
                return tuple(_field_value(v, t, name) for v, t in zip(value, args))
    elif hint is float:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    elif type(value) is hint or isinstance(value, _Record) and isinstance(value, hint):
        return value
    raise ValueError(f"Invalid {name}: expected {hint!r}, got {value!r}")


@lru_cache(maxsize=None)
def _field_types(cls):
    return get_type_hints(cls)


class _Record:
    def __post_init__(self):
        for name, hint in _field_types(type(self)).items():
            object.__setattr__(self, name, _field_value(getattr(self, name), hint, name))

    def to_dict(self) -> dict[str, Any]:
        """Return detached JSON objects and arrays, including nested records."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    def _require_text(self, *names):
        for name in names:
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-empty")

    def _content_hash(self, digest_field):
        return canonical_hash({f.name: getattr(self, f.name) for f in fields(self) if f.name != digest_field})

    def _seal_hash(self, name):
        digest = self._content_hash(name)
        supplied = getattr(self, name)
        if supplied and supplied != digest:
            raise ValueError(f"{name} does not match the canonical record")
        object.__setattr__(self, name, digest)


def _sha256(value, name):
    if re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{name} must be a hexadecimal SHA-256 digest")


def _labels(values, name, *, required=True):
    if (required and not values) or any(not v.strip() for v in values) or len(set(values)) != len(values):
        raise ValueError(f"{name} requires distinct non-empty labels")


TcStatus = Literal["measured_sc", "no_sc_observed", "unknown"]
TcDefinition = Literal[
    "onset",
    "midpoint",
    "zero_resistance",
    "diamagnetic_susceptibility",
    "upper_bound_censored",
    "not_measured",
]
AccessMode = Literal["bundled_cif", "bundled_summary", "public_metadata_only", "local_path_only"]
MaterialFamily = Literal[
    "cuprate", "nickelate", "altermagnet_control", "intermetallic_cdw_control", "other_control"
]
SampleForm = Literal["single_crystal", "polycrystal", "thin_film", "powder", "computational_cell"]
DataTier = Literal[
    "raw_computed", "experimental_label", "derived_descriptor", "software_capable_not_generated", "absent"
]
DescriptorCategory = Literal[
    "composition",
    "crystal_structure",
    "electronic_structure",
    "magnetism_spin",
    "correlated_many_body",
    "rixs_spectroscopy",
    "other_spectroscopy",
    "lattice_epc",
    "finite_temp_pairing",
    "dimensionless",
]
CostLevel = Literal["L0", "L1", "L2", "L3"]


@dataclass(frozen=True)
class TcMeasurement(_Record):
    tc_status: TcStatus
    tc_value_k: float | None = None
    tc_definition: TcDefinition = "not_measured"
    tc_uncertainty_k: float | None = None
    measurement_method: str = "unknown"
    measurement_floor_k: float | None = None
    is_optimal_doping_tc_max: bool = False
    pairing_scale_k: float | None = None
    notes: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._require_text("measurement_method")
        if self.tc_uncertainty_k is not None and self.tc_uncertainty_k < 0:
            raise ValueError("tc_uncertainty_k must be nonnegative")
        if self.pairing_scale_k is not None and self.pairing_scale_k < 0:
            raise ValueError("pairing_scale_k must be a nonnegative independent scale")
        if self.measurement_floor_k is not None and self.measurement_floor_k <= 0:
            raise ValueError("measurement_floor_k must be positive")
        censored = ("not_measured", "upper_bound_censored")
        if self.tc_status == "measured_sc":
            if self.tc_value_k is None or self.tc_value_k <= 0 or self.tc_definition in censored:
                raise ValueError(
                    "Measured superconductivity requires a positive Tc and a transition definition"
                )
        elif self.tc_value_k is not None or self.is_optimal_doping_tc_max:
            raise ValueError("Only a measured transition can carry a Tc or optimal-doping maximum")
        elif self.tc_status == "no_sc_observed":
            if self.measurement_floor_k is None or self.tc_definition not in censored:
                raise ValueError(
                    "A censored observation requires a positive measurement floor and censoring definition"
                )
        elif self.tc_definition != "not_measured":
            raise ValueError("Unknown Tc requires not_measured")


@dataclass(frozen=True)
class DatasetSourceManifest(_Record):
    source_id: str
    name: str
    citation: str
    doi: str
    url: str
    version: str
    license_spdx: str
    redistribution_allowed: bool
    access_mode: AccessMode
    local_path: str | None = None
    sha256: str | None = None
    structure_experiment_match_note: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._require_text("source_id", "name", "license_spdx", "citation", "version")
        if self.access_mode in ("bundled_cif", "bundled_summary"):
            if not self.redistribution_allowed:
                raise ValueError("Bundled artifacts require redistribution permission")
            if not self.local_path or not self.local_path.strip():
                raise ValueError("Bundled artifacts require a local_path")
            path = PurePosixPath(self.local_path)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Bundled artifact path must be relative to the dataset root")
        if self.access_mode == "local_path_only" and not (self.local_path and self.local_path.strip()):
            raise ValueError("local_path_only requires a local_path")
        if self.sha256 is not None:
            _sha256(self.sha256, "sha256")


@dataclass(frozen=True)
class MaterialConditionRecord(_Record):
    condition_id: str
    material_family: MaterialFamily
    parent_compound: str
    formula: str
    stoichiometry_note: str
    structure_ref: str
    actual_phase: str
    n_layers: int | None
    doping_level: float | None
    doping_type: str
    oxygen_content: float | None
    pressure_gpa: float
    epitaxial_strain_pct: float
    sample_form: SampleForm
    sample_treatment: str
    magnetic_or_structural_phase: str
    tc: TcMeasurement
    source_ids: tuple[str, ...]
    is_experimental_condition: bool = True
    proxy_structure_note: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._require_text(
            "condition_id",
            "parent_compound",
            "formula",
            "structure_ref",
            "actual_phase",
            "doping_type",
            "sample_treatment",
            "magnetic_or_structural_phase",
        )
        _labels(self.source_ids, "source_ids")
        if self.n_layers is not None and self.n_layers < 1:
            raise ValueError("n_layers must be positive")
        if self.pressure_gpa < -5:
            raise ValueError("pressure_gpa must be at least -5")
        if not self.is_experimental_condition and self.tc.tc_status == "measured_sc":
            raise ValueError("A virtual condition cannot carry an experimental Tc")
        path = PurePosixPath(self.structure_ref)
        if len(path.parts) > 1 and (path.parts[:2] != ("data", "structures") or ".." in path.parts):
            raise ValueError("structure_ref must be a manifest ID or a path under data/structures")


@dataclass(frozen=True)
class FrozenSplitProtocol(_Record):
    protocol_id: str
    version: str
    split_group_keys: tuple[str, ...]
    discovery_condition_ids: tuple[str, ...]
    holdout_condition_ids: tuple[str, ...]
    within_family_folds: dict[str, tuple[tuple[str, ...], ...]]
    cross_family_holdouts: dict[str, tuple[str, ...]]
    excluded_virtual_condition_ids: tuple[str, ...]
    protocol_sha256: str
    preregistered_rules: tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        self._require_text("protocol_id", "version")
        _labels(self.split_group_keys, "split_group_keys")
        _labels(self.preregistered_rules, "preregistered_rules")
        if not self.discovery_condition_ids or not self.holdout_condition_ids:
            raise SplitLeakageError("Discovery and holdout must both contain experimental conditions")
        ids = self.discovery_condition_ids + self.holdout_condition_ids + self.excluded_virtual_condition_ids
        if len(set(ids)) != len(ids) or any(not uid.strip() for uid in ids):
            raise SplitLeakageError("Repeated, overlapping or empty condition IDs in the split")
        if self.protocol_sha256:
            _sha256(self.protocol_sha256, "protocol_sha256")
        else:
            object.__setattr__(self, "protocol_sha256", self.content_hash())

    def content_hash(self) -> str:
        return self._content_hash("protocol_sha256")


@dataclass(frozen=True)
class DatabaseAuditEntry(_Record):
    database_id: str
    name: str
    citation: str
    doi: str
    version: str
    download_url: str
    license_spdx: str
    sample_counts: dict[str, str]
    computation_methods: tuple[str, ...]
    error_definitions: tuple[str, ...]
    data_tiers_present: dict[str, DataTier]
    known_gaps_and_caveats: tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        self._require_text("database_id", "name", "citation", "version", "download_url", "license_spdx")
        if (
            not self.sample_counts
            or not all(v.strip() for v in self.sample_counts.values())
            or not self.data_tiers_present
        ):
            raise ValueError("An audit entry requires documented counts or scope and data tiers")
        for name in ("computation_methods", "error_definitions", "known_gaps_and_caveats"):
            _labels(getattr(self, name), name)


_LEAKAGE_MARKERS = (
    "t/tc",
    "t_over_tc",
    "tc_normalized",
    "target_fitted",
    "fitted_to_tc",
    "superconducting_gap_target",
    "experimental_tc",
    "measured_tc",
    "normalized_by_tc",
    "k_b_tc",
    "tc_value_k",
    "tc_uncertainty_k",
    "tc_status",
    "is_optimal_doping_tc_max",
)


@dataclass(frozen=True)
class DescriptorSpec(_Record):
    feature_id: str
    category: DescriptorCategory
    cost_level: CostLevel
    value_kind: Literal["scalar", "vector", "tensor", "spectrum_2d"]
    unit: str
    definition: str
    normalization: str
    energy_window_ev: tuple[float, float] | None = None
    kq_path: str | None = None
    temperature_k: float | None = None
    required_inputs: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    physical_meaning: str = ""
    applicability_domain: str = ""
    data_origin_kind: Literal["computed", "reused_archived", "planned_external"] = "computed"
    convergence_threshold: str = ""
    status: Literal["implemented", "verified", "planned", "unavailable"] = "implemented"
    leakage_checked: bool = True
    baseline_literature_ref: str | None = None

    def __post_init__(self):
        super().__post_init__()
        self._require_text("feature_id", "unit", "definition", "normalization")
        _labels(self.required_inputs, "required_inputs", required=False)
        _labels(self.dependencies, "dependencies", required=False)
        if not self.leakage_checked:
            raise ProvenanceViolationError(f"Unchecked predictor {self.feature_id}")
        inputs = self.required_inputs + self.dependencies
        for field in (self.feature_id, self.definition, self.normalization, *inputs):
            key = re.sub(r"\s*/\s*", "/", field.casefold()).replace("t_c", "tc")
            key = re.sub(r"[\s-]+", "_", key)
            if any(marker in key for marker in _LEAKAGE_MARKERS):
                raise ProvenanceViolationError(f"Target leakage in {self.feature_id}")
        if any(
            label.strip().casefold()
            in {"tc", "t_c", "tc_k", "tc_max", "tc_definition", "measurement_floor_k"}
            for label in (self.feature_id, *inputs)
        ):
            raise ProvenanceViolationError("Experimental target metadata cannot be a descriptor input")
        if self.energy_window_ev is not None and self.energy_window_ev[0] >= self.energy_window_ev[1]:
            raise ValueError("energy_window_ev requires increasing limits")
        if self.temperature_k is not None and self.temperature_k < 0:
            raise ValueError("temperature_k must be absolute Kelvin")
        if self.category == "finite_temp_pairing" and (self.temperature_k is None or self.temperature_k <= 0):
            raise ValueError("Finite-temperature pairing requires a fixed positive absolute temperature")


_ERROR_AXES = {"numerical_discretization", "parameter", "physical_model", "experimental_sample"}


@dataclass(frozen=True)
class FeatureRecord(_Record):
    condition_id: str
    feature_id: str
    value: float | list[float] | None
    unit: str
    definition: str
    method: str
    model_class: str
    provenance: str
    uncertainty: float | None
    error_budget: dict[str, float | str | None]
    applicability_status: Literal[
        "applicable", "missing_upstream", "unconverged", "not_applicable", "planned"
    ]
    condition_summary: str
    missing_reason: str | None = None
    raw_artifact_sha256: str | None = None
    record_sha256: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._require_text(
            "condition_id",
            "feature_id",
            "unit",
            "definition",
            "method",
            "model_class",
            "provenance",
            "condition_summary",
        )
        if not _ERROR_AXES <= self.error_budget.keys():
            raise ValueError("error_budget must cover discretization, parameter, model and sample errors")
        if self.uncertainty is not None and self.uncertainty < 0:
            raise ValueError("uncertainty must be nonnegative")
        if self.value is None:
            if self.applicability_status == "applicable" or not (
                self.missing_reason and self.missing_reason.strip()
            ):
                raise ValueError("A missing feature requires a diagnostic status and a missing_reason")
        elif self.applicability_status != "applicable" or self.value == []:
            raise ValueError("An observed scalar or non-empty vector must be applicable")
        if self.raw_artifact_sha256 is not None:
            _sha256(self.raw_artifact_sha256, "raw_artifact_sha256")
        self._seal_hash("record_sha256")


@dataclass(frozen=True)
class BenchmarkComparisonRecord(_Record):
    benchmark_id: str
    domain: Literal["structure", "electronic", "magnetic", "many_body_spectroscopy", "epc_pairing"]
    material_or_system: str
    mattercu_method: str
    reference_method: str
    reference_source: str
    mattercu_value: float | dict[str, float] | None
    reference_value: float | dict[str, float] | None
    error_metric: str
    error_value: float | None
    tolerance: float | None
    status: Literal["passed", "failed", "not_implemented_deferred"]
    error_budget_breakdown: dict[str, str]
    caveats: tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        self._require_text(
            "benchmark_id",
            "material_or_system",
            "mattercu_method",
            "reference_method",
            "reference_source",
            "error_metric",
        )
        if self.tolerance is not None and self.tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if self.status != "not_implemented_deferred" and None in (
            self.mattercu_value,
            self.reference_value,
            self.error_value,
            self.tolerance,
        ):
            raise ValueError("Scored comparisons require both values, an error and a tolerance")


@dataclass(frozen=True)
class FingerprintBatchResult(_Record):
    batch_id: str
    catalog_version: str
    condition_ids: tuple[str, ...]
    records: tuple[FeatureRecord, ...]
    coverage_summary: dict[str, Any]
    missing_diagnostics: dict[str, Any]
    resource_accounting: dict[str, Any]
    batch_sha256: str = ""

    def __post_init__(self):
        super().__post_init__()
        self._require_text("batch_id", "catalog_version")
        _labels(self.condition_ids, "condition_ids")
        keys = {(r.condition_id, r.feature_id) for r in self.records}
        if len(keys) != len(self.records) or not {uid for uid, _ in keys} <= set(self.condition_ids):
            raise ValueError("Batch records must uniquely identify features of declared conditions")
        self._seal_hash("batch_sha256")
