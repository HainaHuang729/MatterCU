"""Unified A/B/C RIXS prediction configuration schema and provenance validator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from mattercu.contracts.quantum_solver import FockExecutionConfig

PredictionMode = Literal["ab_initio", "literature_constrained", "sample_constrained"]
VALID_PREDICTION_MODES: tuple[str, ...] = (
    "ab_initio",
    "literature_constrained",
    "sample_constrained",
)

ParameterOrigin = Literal[
    "ab_initio_dft",
    "ab_initio_crpa",
    "ab_initio_lr",
    "atomic_hartree_fock",
    "literature_prior",
    "literature_reference_calibration",
    "sample_xrd",
    "sample_xas",
    "sample_xps",
    "sample_exafs",
    "sample_composition",
    "explicit_assumption",
    "target_spectrum_fit",
]
VALID_PARAMETER_ORIGINS: tuple[str, ...] = (
    "ab_initio_dft",
    "ab_initio_crpa",
    "ab_initio_lr",
    "atomic_hartree_fock",
    "literature_prior",
    "literature_reference_calibration",
    "sample_xrd",
    "sample_xas",
    "sample_xps",
    "sample_exafs",
    "sample_composition",
    "explicit_assumption",
    "target_spectrum_fit",
)

AB_INITIO_ALLOWED_ORIGINS: frozenset[str] = frozenset(
    {
        "ab_initio_dft",
        "ab_initio_crpa",
        "ab_initio_lr",
        "atomic_hartree_fock",
        "explicit_assumption",
    }
)
LITERATURE_ORIGINS: frozenset[str] = frozenset(
    {
        "literature_prior",
        "literature_reference_calibration",
    }
)
SAMPLE_ORIGINS: frozenset[str] = frozenset(
    {
        "sample_xrd",
        "sample_xas",
        "sample_xps",
        "sample_exafs",
        "sample_composition",
    }
)


class ProvenanceViolationError(ValueError):
    """Raised when a RIXS prediction config violates mode-specific provenance constraints."""


@dataclass
class ParameterSpec:
    """Explicit microscopic or instrumental parameter with unit, origin, and uncertainty."""

    value: Any
    unit: str = "eV"
    origin: ParameterOrigin = "explicit_assumption"
    uncertainty: float = 0.0
    prior_bounds: tuple[float, float] | None = None
    reference_doi: str = ""
    version: str = ""
    converged: bool = True
    is_assumption: bool = False
    notes: str = ""
    input_sha256: str = ""
    output_sha256: str = ""
    derivation: str = ""
    empirical_fallback: bool = False

    def __post_init__(self) -> None:
        if self.origin not in VALID_PARAMETER_ORIGINS:
            raise ProvenanceViolationError(
                f"Invalid parameter origin '{self.origin}'. Allowed: {VALID_PARAMETER_ORIGINS}"
            )
        self.uncertainty = float(self.uncertainty)
        if self.uncertainty < 0.0:
            raise ValueError(f"Parameter uncertainty must be non-negative, got {self.uncertainty}")
        if self.origin == "explicit_assumption" or self.empirical_fallback:
            self.is_assumption = True
        if self.prior_bounds is not None:
            lo, hi = float(self.prior_bounds[0]), float(self.prior_bounds[1])
            if lo > hi:
                raise ValueError(f"prior_bounds ({lo}, {hi}) must satisfy lo <= hi")
            self.prior_bounds = (lo, hi)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.prior_bounds is not None:
            out["prior_bounds"] = list(self.prior_bounds)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParameterSpec:
        bounds = data.get("prior_bounds")
        return cls(
            value=data["value"],
            unit=str(data.get("unit", "eV")),
            origin=data.get("origin", "explicit_assumption"),
            uncertainty=float(data.get("uncertainty", 0.0)),
            prior_bounds=(float(bounds[0]), float(bounds[1])) if bounds is not None else None,
            reference_doi=str(data.get("reference_doi", "")),
            version=str(data.get("version", "")),
            converged=bool(data.get("converged", True)),
            is_assumption=bool(data.get("is_assumption", False)),
            notes=str(data.get("notes", "")),
            input_sha256=str(data.get("input_sha256", "")),
            output_sha256=str(data.get("output_sha256", "")),
            derivation=str(data.get("derivation", "")),
            empirical_fallback=bool(data.get("empirical_fallback", False)),
        )


@dataclass
class GeometryConfig:
    """Incident/outgoing X-ray energy grids, scattering geometry, polarizations, and q-path."""

    ominc_ev: Any = field(default_factory=lambda: [852.0, 853.0, 854.0, 855.0])
    eloss_ev: Any = field(default_factory=lambda: [round(-0.1 + 0.02 * i, 4) for i in range(181)])
    pol_in: str = "pi"
    pol_out: str = "unpolarized"
    two_theta_deg: float = 150.0
    theta_deg: float = 20.0
    phi_deg: float = 0.0
    q_rlu_list: list[list[float]] = field(
        default_factory=lambda: [[0.05, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]
    )
    crystal_orientation: list[list[float]] = field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )

    def __post_init__(self) -> None:
        import numpy as np

        for attr in ("ominc_ev", "eloss_ev"):
            val = getattr(self, attr)
            if isinstance(val, dict):
                setattr(
                    self,
                    attr,
                    [float(x) for x in np.linspace(float(val["start"]), float(val["stop"]), int(val["num"]))],
                )
            else:
                setattr(self, attr, [float(x) for x in val])


@dataclass
class InstrumentConfig:
    """Explicit separation of intrinsic, core-hole, and spectrometer instrument responses."""

    intrinsic_broadening_mev: float = 20.0
    core_hole_gamma_ev: float = 0.30
    resolution_fwhm_mev: float = 40.0
    resolution_kernel: str = "gaussian"
    apply_self_absorption: bool = False
    detector_efficiency: list[float] | float | None = None
    normalization: str = "max"
    absolute_cross_section_calibrated: bool = False
    flux_calibration_factor: float | None = None
    # Multiplicative intensity conversion factors for a calibrated cross section.
    absolute_calibration: dict[str, float] = field(default_factory=dict)

    def has_absolute_calibration(self) -> bool:
        import math
        return self.absolute_cross_section_calibrated and all(
            math.isfinite(self.absolute_calibration.get(key, 0)) and self.absolute_calibration.get(key, 0) > 0
            for key in ("dipole", "flux", "solid_angle", "sample", "efficiency"))


@dataclass
class ChannelConfig:
    """Active RIXS physical scattering channels and double-counting prevention."""

    include_local_multiplet: bool = True
    local_model_type: str = "nio6_3d8_ct"
    use_external_edrixs: bool = False
    quantum_backend: str = "dense"
    max_krylov_steps: int = 96
    max_solver_memory_mb: float = 2048.0
    ni2o11_max_ligand_holes: int | None = None
    ni2o11_edrixs_backend: str = "scipy"
    include_collective_magnon: bool = True
    exclude_local_gs_manifold_dim: int | None = None
    include_collective_phonon: bool = False
    phonon_elph_coupling_mev: float | None = None
    phonon_q_rlu_override: list[list[float]] | None = None
    allow_heuristic_channel_scaling: bool | None = None
    magnetic_continuum_solver: str | None = None
    magnetic_vertex: str | None = None
    phonon_solver: str | None = None
    max_phonon_order: int = 1
    required_channels: list[str] = field(default_factory=list)
    intrinsic_final_fwhm_ev: float | None = None
    fock_execution: FockExecutionConfig = field(default_factory=FockExecutionConfig)

    def __post_init__(self) -> None:
        if isinstance(self.fock_execution, dict):
            self.fock_execution = FockExecutionConfig(**self.fock_execution)


@dataclass
class UncertaintyConfig:
    """Uncertainty propagation and separate model-discrepancy settings."""

    propagate_parameter_uq: bool = True
    n_mc_samples: int = 24
    max_mc_samples: int = 256
    mcse_tol_mev: float = 1.0
    quantile_mcse_tol: float = 0.02
    vector_uncertainty_enabled: bool = True
    parameter_covariance: dict[str, Any] | None = None
    propagate_full_2d_uq: bool = False
    include_structural_sensitivity: bool = False
    include_cutoff_sensitivity: bool = False
    model_discrepancy_ev: float = 0.08
    model_discrepancy_rel_intensity: float = 0.12
    seed: int = 42


@dataclass
class LiteratureConstraintConfig:
    """Mode B literature priors and reference-system calibration metadata."""

    reference_ids: list[str] = field(default_factory=list)
    reference_dois: list[str] = field(default_factory=list)
    calibration_target_material: str | None = None
    uses_target_rixs_fit: bool = False
    fitted_benchmark_ids: list[str] = field(default_factory=list)
    edge_shift_ev: float = 0.0
    parameter_priors: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class SampleObservationConfig:
    """Mode C sample-level multi-probe measurements (XRD/XAS/XPS/EXAFS/composition)."""

    observables: list[dict[str, Any]] = field(default_factory=list)
    n_walkers: int = 16
    n_steps: int = 80
    burn_in: int = 30
    fitted_benchmark_ids: list[str] = field(default_factory=list)
    uses_target_rixs_fit: bool = False
    seed: int = 7


@dataclass
class PredictionConfig:
    """Unified A/B/C RIXS prediction configuration spanning structure, channels, and UQ."""

    material: str = "La3Ni2O7"
    mode: PredictionMode = "ab_initio"
    edge: str = "Ni_L3"
    structure_path: str | None = None
    candidate_structures: list[str] = field(default_factory=list)
    pressure_gpa: float = 0.0
    temperature_k: float = 300.0
    dry_run: bool = False
    strict_physics: bool = False
    require_computed_artifact_hashes: bool = False
    abinitio_workdir: str | None = None
    align_edge_to_target_xas: bool = False
    reference: str = ""
    parameters: dict[str, ParameterSpec] = field(default_factory=dict)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    instrument: InstrumentConfig = field(default_factory=InstrumentConfig)
    channels: ChannelConfig = field(default_factory=ChannelConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    literature: LiteratureConstraintConfig = field(default_factory=LiteratureConstraintConfig)
    sample: SampleObservationConfig = field(default_factory=SampleObservationConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_PREDICTION_MODES:
            raise ValueError(f"Invalid prediction mode '{self.mode}'. Expected {VALID_PREDICTION_MODES}.")
        coerced: dict[str, ParameterSpec] = {}
        for k, v in self.parameters.items():
            coerced[k] = v if isinstance(v, ParameterSpec) else ParameterSpec.from_dict(dict(v))
        self.parameters = coerced

    def to_dict(self) -> dict[str, Any]:
        return {
            "material": self.material,
            "mode": self.mode,
            "edge": self.edge,
            "structure_path": self.structure_path,
            "candidate_structures": list(self.candidate_structures),
            "pressure_gpa": float(self.pressure_gpa),
            "temperature_k": float(self.temperature_k),
            "dry_run": bool(self.dry_run),
            "strict_physics": bool(self.strict_physics),
            "require_computed_artifact_hashes": bool(self.require_computed_artifact_hashes),
            "abinitio_workdir": self.abinitio_workdir,
            "align_edge_to_target_xas": bool(self.align_edge_to_target_xas),
            "reference": self.reference,
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
            "geometry": asdict(self.geometry),
            "instrument": asdict(self.instrument),
            "channels": asdict(self.channels),
            "uncertainty": asdict(self.uncertainty),
            "literature": asdict(self.literature),
            "sample": asdict(self.sample),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PredictionConfig:
        params = {
            k: (v if isinstance(v, ParameterSpec) else ParameterSpec.from_dict(dict(v)))
            for k, v in dict(raw.get("parameters", {})).items()
        }
        return cls(
            material=str(raw.get("material", "La3Ni2O7")),
            mode=raw.get("mode", "ab_initio"),
            edge=str(raw.get("edge", "Ni_L3")),
            structure_path=raw.get("structure_path"),
            candidate_structures=list(raw.get("candidate_structures", [])),
            pressure_gpa=float(raw.get("pressure_gpa", 0.0)),
            temperature_k=float(raw.get("temperature_k", 300.0)),
            dry_run=bool(raw.get("dry_run", False)),
            strict_physics=bool(raw.get("strict_physics", False)),
            require_computed_artifact_hashes=bool(raw.get("require_computed_artifact_hashes", False)),
            abinitio_workdir=raw.get("abinitio_workdir"),
            align_edge_to_target_xas=bool(raw.get("align_edge_to_target_xas", False)),
            reference=str(raw.get("reference", "")),
            parameters=params,
            geometry=GeometryConfig(**dict(raw.get("geometry", {}))),
            instrument=InstrumentConfig(**dict(raw.get("instrument", {}))),
            channels=ChannelConfig(**dict(raw.get("channels", {}))),
            uncertainty=UncertaintyConfig(**dict(raw.get("uncertainty", {}))),
            literature=LiteratureConstraintConfig(**dict(raw.get("literature", {}))),
            sample=SampleObservationConfig(**dict(raw.get("sample", {}))),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> PredictionConfig:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"YAML configuration at {path} must deserialize to a mapping.")
        return cls.from_dict(data)

    def to_yaml(self, path: str | Path) -> Path:
        import yaml

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return p


def validate_microscopic_source(metadata: dict[str, Any]) -> None:
    """Reject calibrated comparators and target-derived inputs in a strict microscopic run."""
    phenomenological = {"dho", "phenomenological_continuum_approximation"}
    if any(str(metadata.get(k, "")).lower() in phenomenological for k in ("model", "solver", "magnetic_vertex")):
        raise ProvenanceViolationError("DHO is a phenomenological_continuum_approximation")
    if (metadata.get("origin") == "target_spectrum_fit" or any(metadata.get(k) for k in
            ("target_derived", "target_exchange_fit", "target_derived_shift", "energy_shift_ev", "uses_target_rixs_fit"))):
        raise ProvenanceViolationError("Microscopic channels forbid target-derived shifts and exchange fits")
    if metadata.get("empirical_fallback") or any(k in metadata for k in ("empirical_scale", "per_channel_empirical_scaling")):
        raise ProvenanceViolationError("Microscopic channels forbid empirical fallbacks and channel scaling")


def validate_prediction_config(config: PredictionConfig) -> dict[str, Any]:
    """Validate provenance rules, parameter origins, units, and blind-prediction eligibility."""
    assumptions_used = sorted(k for k, spec in config.parameters.items() if spec.is_assumption)
    empirical_fallbacks_used = sorted(k for k, spec in config.parameters.items() if spec.empirical_fallback)
    crpa_params = [spec for spec in config.parameters.values() if spec.origin == "ab_initio_crpa"]
    crpa_artifact_hash_verified = bool(
        crpa_params and all(bool(s.input_sha256 or s.output_sha256) for s in crpa_params)
    )

    if config.strict_physics:
        validate_microscopic_source(config.metadata)
        for selector in (config.channels.magnetic_continuum_solver, config.channels.magnetic_vertex, config.channels.phonon_solver):
            validate_microscopic_source({"solver": selector})
        if (config.align_edge_to_target_xas or config.literature.uses_target_rixs_fit
                or config.sample.uses_target_rixs_fit or any(p.origin == "target_spectrum_fit"
                                                           for p in config.parameters.values())):
            raise ProvenanceViolationError("Strict microscopic channels forbid target-derived shifts and fits")
        if config.dry_run:
            raise ProvenanceViolationError(
                "strict_physics=True forbids dry_run=True synthetic placeholder fallback parameters."
            )
        if config.channels.allow_heuristic_channel_scaling is True:
            raise ProvenanceViolationError(
                "strict_physics=True forbids allow_heuristic_channel_scaling=True (arbitrary 35%/15% scaling)."
            )
        if abs(float(config.pressure_gpa)) > 1e-9 and config.structure_path is None and "bulk_modulus_gpa" not in config.parameters:
            raise ProvenanceViolationError(
                "strict_physics=True forbids approximate 160 GPa pressure scaling without explicit structure_path or bulk_modulus_gpa."
            )
        for name, spec in config.parameters.items():
            if spec.empirical_fallback:
                raise ProvenanceViolationError(
                    f"Parameter '{name}' uses an empirical fallback (derivation='{spec.derivation or 'unspecified'}'), "
                    "which is forbidden under strict_physics=True."
                )
            if spec.origin == "ab_initio_crpa" and not (spec.notes or spec.version or spec.reference_doi or spec.output_sha256 or spec.input_sha256):
                raise ProvenanceViolationError(
                    f"Parameter '{name}' claims origin='ab_initio_crpa' under strict_physics=True without traceable cRPA metadata (notes/version/doi/sha256)."
                )
            if config.mode == "ab_initio" and (spec.origin == "explicit_assumption" or spec.is_assumption):
                raise ProvenanceViolationError(
                    f"Parameter '{name}' has origin='{spec.origin}' (is_assumption={spec.is_assumption}), "
                    "which is forbidden in Mode A under strict_physics=True; supply computed ab-initio values "
                    "or set strict_physics=False for an explicitly tagged physics-informed run."
                )
            if (
                config.require_computed_artifact_hashes
                and spec.origin in ("ab_initio_dft", "ab_initio_crpa", "ab_initio_lr")
                and not (spec.input_sha256 or spec.output_sha256)
            ):
                raise ProvenanceViolationError(
                    f"Parameter '{name}' (origin='{spec.origin}') lacks input_sha256/output_sha256 while "
                    "require_computed_artifact_hashes=True."
                )
    if not 0 < config.instrument.core_hole_gamma_ev < float("inf"):
        raise ValueError("Core-hole HWHM must be finite and positive")
    if not 0 <= config.instrument.resolution_fwhm_mev < float("inf"):
        raise ValueError("Detector FWHM must be finite and nonnegative")
    if config.instrument.resolution_fwhm_mev and config.instrument.resolution_kernel != "gaussian":
        raise ValueError("The unified detector response requires a Gaussian resolution kernel")
    if config.instrument.normalization == "absolute" and not config.instrument.has_absolute_calibration():
        raise ProvenanceViolationError(
            "Absolute RIXS intensity normalization requires absolute_cross_section_calibrated=True "
            "and dipole, flux, solid_angle, sample and efficiency calibration factors."
        )

    from mattercu.contracts.quantum_solver import VALID_QUANTUM_BACKENDS

    order = config.channels.max_phonon_order
    if not isinstance(order, int) or isinstance(order, bool) or order < 0:
        raise ValueError("max_phonon_order must be a nonnegative integer")
    width = config.channels.intrinsic_final_fwhm_ev
    if width is not None and not (0 <= width < float("inf")):
        raise ValueError("intrinsic_final_fwhm_ev must be finite and nonnegative")
    if config.channels.quantum_backend not in VALID_QUANTUM_BACKENDS:
        raise ValueError(
            f"Unsupported quantum_backend '{config.channels.quantum_backend}'. "
            f"Allowed: {VALID_QUANTUM_BACKENDS}"
        )
    if int(config.channels.max_krylov_steps) < 4:
        raise ValueError(f"max_krylov_steps must be >= 4, got {config.channels.max_krylov_steps}")
    if float(config.channels.max_solver_memory_mb) <= 0.0:
        raise ValueError(f"max_solver_memory_mb must be positive, got {config.channels.max_solver_memory_mb}")
    if config.channels.ni2o11_max_ligand_holes is not None:
        cap = int(config.channels.ni2o11_max_ligand_holes)
        if cap < 0 or cap > 5:
            raise ValueError(f"ni2o11_max_ligand_holes must be in [0, 5] or None, got {cap}")

    fitted_ids = sorted(set(config.literature.fitted_benchmark_ids + config.sample.fitted_benchmark_ids))
    has_target_fit_param = any(spec.origin == "target_spectrum_fit" for spec in config.parameters.values())
    target_shift = bool(config.align_edge_to_target_xas or config.metadata.get("target_derived_shift")
                        or config.metadata.get("energy_shift_ev"))
    target_exchange = bool(config.metadata.get("target_exchange_fit"))

    if config.mode == "ab_initio":
        if target_shift:
            raise ProvenanceViolationError(
                "Mode A (ab_initio) forbids aligning the theoretical edge energy to target XAS; "
                "report theoretical edge offset against experiment instead, or switch to Mode B/C."
            )
        if config.literature.uses_target_rixs_fit or config.sample.uses_target_rixs_fit or has_target_fit_param or target_exchange or fitted_ids:
            raise ProvenanceViolationError(
                "Mode A (ab_initio) forbids fitting to target RIXS or literature/sample empirical fits."
            )
        if config.sample.observables:
            raise ProvenanceViolationError(
                "Mode A (ab_initio) must not consume sample observables (XRD/XAS/XPS/EXAFS); use Mode C."
            )
        for name, spec in config.parameters.items():
            if spec.origin not in AB_INITIO_ALLOWED_ORIGINS:
                raise ProvenanceViolationError(
                    f"Parameter '{name}' has origin '{spec.origin}', which is disallowed in Mode A "
                    f"(allowed: {sorted(AB_INITIO_ALLOWED_ORIGINS)})."
                )
        evaluation_class = "blind_prediction"
        data_category = "synthetic" if config.dry_run else "dft_computed"
        parameter_source = "ab_initio"

    elif config.mode == "literature_constrained":
        for name, spec in config.parameters.items():
            if spec.origin in SAMPLE_ORIGINS:
                raise ProvenanceViolationError(
                    f"Sample-specific origin '{spec.origin}' for '{name}' is not allowed in Mode B; use Mode C."
                )
            if spec.origin in LITERATURE_ORIGINS and not (spec.reference_doi or config.literature.reference_dois):
                raise ProvenanceViolationError(
                    f"Literature parameter '{name}' requires an explicit reference_doi."
                )
        if config.literature.reference_ids and not config.literature.reference_dois:
            raise ProvenanceViolationError(
                "Mode B literature reference_ids require matching DOI metadata in literature.reference_dois."
            )
        is_repro = bool(config.literature.uses_target_rixs_fit or has_target_fit_param or fitted_ids or target_shift or target_exchange)
        evaluation_class = "reproduction_or_calibration" if is_repro else "transfer_prediction"
        data_category = "synthetic" if config.dry_run else "published_experiment"
        parameter_source = "fitted_model" if is_repro else "ab_initio"

    else:  # sample_constrained
        for obs in config.sample.observables:
            if float(obs.get("sigma", 0.0)) <= 0.0:
                raise ProvenanceViolationError(
                    f"Sample observable '{obs.get('name', '?')}' must specify positive measurement uncertainty `sigma`."
                )
        is_repro = bool(
            config.literature.uses_target_rixs_fit or config.sample.uses_target_rixs_fit
            or has_target_fit_param or target_shift or target_exchange or fitted_ids
        )
        evaluation_class = "reproduction_or_calibration" if is_repro else "sample_constrained_prediction"
        data_category = "synthetic" if config.dry_run else "published_experiment"
        parameter_source = "fitted_model"

    if config.dry_run:
        first_principles_grade = "synthetic_dry_run"
    elif config.mode != "ab_initio":
        first_principles_grade = "constrained_or_empirical"
    elif (
        not assumptions_used
        and not empirical_fallbacks_used
        and (not crpa_params or crpa_artifact_hash_verified)
    ):
        first_principles_grade = "strict_first_principles"
    else:
        first_principles_grade = "ab_initio_with_assumptions"

    return {
        "mode": config.mode,
        "evaluation_class": evaluation_class,
        "eligible_for_blind_validation": bool(evaluation_class != "reproduction_or_calibration" and not fitted_ids),
        "data_category": data_category,
        "parameter_source": parameter_source,
        "assumptions_used": assumptions_used,
        "empirical_fallbacks_used": empirical_fallbacks_used,
        "crpa_artifact_hash_verified": crpa_artifact_hash_verified,
        "first_principles_grade": first_principles_grade,
        "normalization": str(config.instrument.normalization),
        "quantum_backend": str(config.channels.quantum_backend),
        "ni2o11_max_ligand_holes": config.channels.ni2o11_max_ligand_holes,
        "fitted_benchmark_ids": fitted_ids,
        "target_derived_shift": target_shift, "target_exchange_fit": target_exchange,
        "uses_target_rixs_fit": bool(config.literature.uses_target_rixs_fit or config.sample.uses_target_rixs_fit or has_target_fit_param),
        "edge_alignment_policy": "reference_shifted_separately" if config.mode == "ab_initio" else "constrained",
    }
