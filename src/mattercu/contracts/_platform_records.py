"""Unified CU-Suite-inspired platform contracts for Issue #4 (Materials, Hamiltonians, Experiments, Observables, Provenance)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from mattercu.contracts.prediction_config import ProvenanceViolationError

EvaluationClass = Literal["blind_prediction", "reproduction_or_calibration", "synthetic_benchmark"]
TechniqueKind = Literal["rixs", "xas", "xps", "ins", "raman", "arpes", "dmft_spectral"]
ModelFamilyKind = Literal[
    "spin_heisenberg",
    "cluster_multiplet",
    "bilayer_embedded",
    "hubbard_ed",
    "harmonic_phonon",
    "dmft_ed",
    "dmft_ipt",
    "dmft_external",
]


@dataclass(frozen=True)
class ProvenanceRecord:
    """Explicit scientific provenance, calibration class, and anti-leakage guard."""

    data_category: str
    parameter_source: str
    evaluation_class: EvaluationClass = "blind_prediction"
    software_version: str = "0.6.0"
    seed: int | None = None
    citations: tuple[str, ...] = ()
    used_target_observables: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if self.data_category not in VALID_DATA_CATEGORIES:
            raise ValueError(
                f"Invalid `data_category` '{self.data_category}'. Expected one of {VALID_DATA_CATEGORIES}."
            )
        if self.evaluation_class not in ("blind_prediction", "reproduction_or_calibration", "synthetic_benchmark"):
            raise ValueError(f"Unsupported evaluation_class '{self.evaluation_class}'.")

    def assert_blind_for(self, target_technique: str) -> None:
        """Raise `ProvenanceViolationError` if `target_technique` leaked into parameter calibration."""
        target = target_technique.strip().lower()
        used = {t.strip().lower() for t in self.used_target_observables}
        if target in used:
            raise ProvenanceViolationError(
                f"Target observable '{target}' was used in parameter fitting/conditioning and cannot "
                "be reported as a blind prediction."
            )
        if self.evaluation_class == "reproduction_or_calibration":
            raise ProvenanceViolationError(
                f"Evaluation class is '{self.evaluation_class}', invalidating blind claim for '{target}'."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_category": self.data_category,
            "parameter_source": self.parameter_source,
            "evaluation_class": self.evaluation_class,
            "software_version": self.software_version,
            "seed": self.seed,
            "citations": list(self.citations),
            "used_target_observables": list(self.used_target_observables),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceRecord:
        return cls(
            data_category=str(data["data_category"]),
            parameter_source=str(data["parameter_source"]),
            evaluation_class=data.get("evaluation_class", "blind_prediction"),
            software_version=str(data.get("software_version", "0.5.0")),
            seed=data.get("seed"),
            citations=tuple(data.get("citations", ())),
            used_target_observables=tuple(data.get("used_target_observables", ())),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class MaterialState:
    """Unified physical state of a crystalline quantum material (units in Angstrom, GPa, K)."""

    formula: str
    space_group: str = "P4/mmm"
    lattice_a_ang: float = 3.85
    lattice_b_ang: float = 3.85
    lattice_c_ang: float = 13.0
    pressure_gpa: float = 0.0
    temperature_k: float = 20.0
    doping: float = 0.0
    oxygen_stoichiometry: float = 7.0
    valence_d_count: float = 8.0
    spin_s: float = 0.5
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.formula:
            raise ValueError("`formula` must be non-empty.")
        if self.lattice_a_ang <= 0.0 or self.lattice_b_ang <= 0.0 or self.lattice_c_ang <= 0.0:
            raise ValueError("Lattice constants must be strictly positive.")
        if self.temperature_k < 0.0:
            raise ValueError("Temperature must be non-negative (K).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaterialState:
        return cls(**data)


@dataclass(frozen=True)
class HamiltonianSpec:
    """Effective microscopic Hamiltonian specification with domain of validity and units."""

    model_family: ModelFamilyKind
    parameters: dict[str, dict[str, Any]]
    valid_energy_range_ev: tuple[float, float] = (0.0, 10.0)
    supported_channels: tuple[str, ...] = ()
    approximations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.valid_energy_range_ev[0] > self.valid_energy_range_ev[1]:
            raise ValueError("`valid_energy_range_ev` min cannot exceed max.")
        for pname, spec in self.parameters.items():
            if "value" not in spec or "unit" not in spec:
                raise ValueError(f"Parameter '{pname}' must explicitly declare 'value' and 'unit'.")

    def value_of(self, name: str) -> Any:
        return self.parameters[name]["value"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "parameters": self.parameters,
            "valid_energy_range_ev": list(self.valid_energy_range_ev),
            "supported_channels": list(self.supported_channels),
            "approximations": list(self.approximations),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HamiltonianSpec:
        return cls(
            model_family=data["model_family"],
            parameters=dict(data["parameters"]),
            valid_energy_range_ev=tuple(data.get("valid_energy_range_ev", (0.0, 10.0))),
            supported_channels=tuple(data.get("supported_channels", ())),
            approximations=tuple(data.get("approximations", ())),
        )


@dataclass(frozen=True)
class ExperimentSpec:
    """Spectroscopic measurement specification (geometry, resolution, temperature, exposure)."""

    technique: TechniqueKind
    energy_grid: np.ndarray
    energy_unit: Literal["eV", "meV"] = "eV"
    resolution_fwhm_mev: float = 40.0
    temperature_k: float = 20.0
    polarization: str = "unpolarized"
    geometry: dict[str, Any] = field(default_factory=dict)
    exposure_counts: float = 2000.0
    already_instrument_broadened: bool = False

    def __post_init__(self) -> None:
        arr = np.asarray(self.energy_grid, dtype=np.float64)
        if arr.ndim != 1 or arr.size < 3:
            raise ValueError("`energy_grid` must be a 1D array with at least 3 points.")
        if self.resolution_fwhm_mev <= 0.0:
            raise ValueError("`resolution_fwhm_mev` must be strictly positive.")
        if self.energy_unit not in ("eV", "meV"):
            raise ValueError(f"Unsupported energy_unit '{self.energy_unit}'.")
        object.__setattr__(self, "energy_grid", arr)

    def energy_grid_ev(self) -> np.ndarray:
        return self.energy_grid if self.energy_unit == "eV" else self.energy_grid / 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique": self.technique,
            "energy_grid": self.energy_grid.tolist(),
            "energy_unit": self.energy_unit,
            "resolution_fwhm_mev": float(self.resolution_fwhm_mev),
            "temperature_k": float(self.temperature_k),
            "polarization": self.polarization,
            "geometry": dict(self.geometry),
            "exposure_counts": float(self.exposure_counts),
            "already_instrument_broadened": bool(self.already_instrument_broadened),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentSpec:
        return cls(
            technique=data["technique"],
            energy_grid=np.asarray(data["energy_grid"], dtype=np.float64),
            energy_unit=data.get("energy_unit", "eV"),
            resolution_fwhm_mev=float(data.get("resolution_fwhm_mev", 40.0)),
            temperature_k=float(data.get("temperature_k", 20.0)),
            polarization=str(data.get("polarization", "unpolarized")),
            geometry=dict(data.get("geometry", {})),
            exposure_counts=float(data.get("exposure_counts", 2000.0)),
            already_instrument_broadened=bool(data.get("already_instrument_broadened", False)),
        )


@dataclass
class ObservableResult:
    """Unified output separating intrinsic physical signal, instrument response, and CCD counts."""

    technique: TechniqueKind
    material_formula: str
    x_axis: np.ndarray
    x_unit: Literal["eV", "meV"]
    intrinsic_signal: np.ndarray
    instrument_signal: np.ndarray
    provenance: ProvenanceRecord
    uncertainty_std: np.ndarray | None = None
    observed_counts: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x_axis = np.asarray(self.x_axis, dtype=np.float64)
        self.intrinsic_signal = np.maximum(np.asarray(self.intrinsic_signal, dtype=np.float64), 0.0)
        self.instrument_signal = np.maximum(np.asarray(self.instrument_signal, dtype=np.float64), 0.0)
        if self.intrinsic_signal.shape != self.instrument_signal.shape:
            raise ValueError("`intrinsic_signal` and `instrument_signal` shapes must match.")
        if self.uncertainty_std is not None:
            self.uncertainty_std = np.asarray(self.uncertainty_std, dtype=np.float64)
        if self.observed_counts is not None:
            self.observed_counts = np.asarray(self.observed_counts, dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique": self.technique,
            "material_formula": self.material_formula,
            "x_axis": self.x_axis.tolist(),
            "x_unit": self.x_unit,
            "intrinsic_signal": self.intrinsic_signal.tolist(),
            "instrument_signal": self.instrument_signal.tolist(),
            "uncertainty_std": self.uncertainty_std.tolist() if self.uncertainty_std is not None else None,
            "observed_counts": self.observed_counts.tolist() if self.observed_counts is not None else None,
            "metadata": dict(self.metadata),
            "provenance": self.provenance.to_dict(),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return out
