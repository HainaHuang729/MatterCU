"""Mode B literature parameter/spectrum library and reference-system calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
)


@dataclass
class LiteratureEntry:
    """Published spectroscopic parameter and reference metadata entry."""

    entry_id: str
    material: str
    doi: str
    phase: str
    temperature_k: float
    pressure_gpa: float
    edge: str
    geometry: dict[str, Any]
    resolution_fwhm_mev: float
    reported_peaks_ev: list[float]
    parameters: dict[str, dict[str, Any]]
    is_reference_calibration_source: bool = True
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


DEFAULT_LITERATURE_ENTRIES: dict[str, LiteratureEntry] = {
    "chen2024_la3ni2o7_l3": LiteratureEntry(
        entry_id="chen2024_la3ni2o7_l3",
        material="La3Ni2O7",
        doi="10.1038/s41467-024-53863-5",
        phase="orthorhombic_Amam_ambient",
        temperature_k=20.0,
        pressure_gpa=0.0,
        edge="Ni_L3",
        geometry={"two_theta_deg": 150.0, "theta_deg": 20.0, "pol_in": "pi"},
        resolution_fwhm_mev=45.0,
        reported_peaks_ev=[0.07, 1.35, 1.65, 2.3],
        parameters={
            "U_dd_ev": {"value": 6.0, "unit": "eV", "uncertainty": 0.6},
            "JH_dd_ev": {"value": 0.85, "unit": "eV", "uncertainty": 0.10},
            "delta_ct_ev": {"value": 2.0, "unit": "eV", "uncertainty": 0.5},
            "t_perp_ev": {"value": 0.65, "unit": "eV", "uncertainty": 0.10},
            "j_exch_mev": {"value": 70.0, "unit": "meV", "uncertainty": 12.0},
            "crystal_field_hole_diag_ev": {"value": [0.35, 1.45, 1.45, 0.0, 1.30], "unit": "eV", "uncertainty": 0.15},
        },
        notes="Chen et al., Nat. Commun. 15, 9597 (2024): Ni L3 RIXS on La3Ni2O7 (~70 meV spin excitations, ~1.3-2.3 eV dd).",
        metadata={
            "erratum_doi": "10.1038/s41467-024-54993-6",
            "zenodo_doi": "10.5281/zenodo.13955595",
            "source_manifest_status": "verified_doi_zenodo_api_403_automated_client_use_local_mirror",
        },
    ),
    "lu2021_ndnio2_l3": LiteratureEntry(
        entry_id="lu2021_ndnio2_l3",
        material="NdNiO2",
        doi="10.1126/science.abd7726",
        phase="tetragonal_P4mmm",
        temperature_k=20.0,
        pressure_gpa=0.0,
        edge="Ni_L3",
        geometry={"two_theta_deg": 150.0, "theta_deg": 20.0, "pol_in": "sigma"},
        resolution_fwhm_mev=37.0,
        reported_peaks_ev=[0.20, 1.40, 2.00],
        parameters={
            "U_dd_ev": {"value": 5.0, "unit": "eV", "uncertainty": 0.5},
            "JH_dd_ev": {"value": 0.70, "unit": "eV", "uncertainty": 0.10},
            "delta_ct_ev": {"value": 4.2, "unit": "eV", "uncertainty": 0.6},
            "j_exch_mev": {"value": 63.6, "unit": "meV", "uncertainty": 8.0},
            "crystal_field_hole_diag_ev": {"value": [1.40, 2.00, 2.00, 0.0, 1.80], "unit": "eV", "uncertainty": 0.12},
        },
        notes="Lu et al., Science 373, 213 (2021): NdNiO2 Ni L3-edge magnetic and dd excitations.",
    ),
    "braicovich2010_la2cuo4_l3": LiteratureEntry(
        entry_id="braicovich2010_la2cuo4_l3",
        material="La2CuO4",
        doi="10.1103/PhysRevLett.104.077002",
        phase="tetragonal_I4mmm",
        temperature_k=15.0,
        pressure_gpa=0.0,
        edge="Cu_L3",
        geometry={"two_theta_deg": 130.0, "theta_deg": 20.0, "pol_in": "pi"},
        resolution_fwhm_mev=130.0,
        reported_peaks_ev=[0.32, 1.70, 2.10],
        parameters={
            "U_dd_ev": {"value": 7.5, "unit": "eV", "uncertainty": 0.6},
            "j_exch_mev": {"value": 143.0, "unit": "meV", "uncertainty": 10.0},
            "crystal_field_hole_diag_ev": {"value": [1.70, 2.10, 2.10, 0.0, 1.80], "unit": "eV", "uncertainty": 0.12},
        },
        notes="Braicovich et al., PRL 104, 077002 (2010): Cu L3 magnetic/dd RIXS reference.",
    ),
    "degroot2008_nio_l3_ref": LiteratureEntry(
        entry_id="degroot2008_nio_l3_ref",
        material="NiO",
        doi="10.1201/9781420008425",
        phase="rocksalt_Fm3m",
        temperature_k=300.0,
        pressure_gpa=0.0,
        edge="Ni_L3",
        geometry={"two_theta_deg": 90.0, "theta_deg": 20.0, "pol_in": "sigma"},
        resolution_fwhm_mev=100.0,
        reported_peaks_ev=[1.05, 1.65, 2.65],
        parameters={
            "U_dd_ev": {"value": 6.5, "unit": "eV", "uncertainty": 0.5},
            "JH_dd_ev": {"value": 0.85, "unit": "eV", "uncertainty": 0.08},
            "delta_ct_ev": {"value": 3.5, "unit": "eV", "uncertainty": 0.5},
            "F2_dd_ev": {"value": 9.8, "unit": "eV", "uncertainty": 0.6},
            "F4_dd_ev": {"value": 6.1, "unit": "eV", "uncertainty": 0.4},
        },
        notes="Reference Ni^{2+} (3d^8) octahedral ligand-field/charge-transfer Slater reduction (~0.80).",
    ),
    "srcuo2_cu_l3_ref": LiteratureEntry(
        entry_id="srcuo2_cu_l3_ref",
        material="SrCuO2",
        doi="10.1103/PhysRevLett.104.077002",
        phase="tetragonal_P4mmm",
        temperature_k=32.0,
        pressure_gpa=0.0,
        edge="Cu_L3",
        geometry={"two_theta_deg": 130.0, "theta_deg": 20.0, "pol_in": "sigma"},
        resolution_fwhm_mev=104.0,
        reported_peaks_ev=[0.30, 1.34, 1.45, 1.70],
        parameters={
            "U_dd_ev": {"value": 7.5, "unit": "eV", "uncertainty": 0.6},
            "j_exch_mev": {"value": 145.0, "unit": "meV", "uncertainty": 12.0},
            "delta_ct_ev": {"value": 2.6, "unit": "eV", "uncertainty": 0.4},
            "crystal_field_hole_diag_ev": {"value": [1.34, 1.65, 1.65, 0.0, 1.45], "unit": "eV", "uncertainty": 0.10},
        },
        notes="Infinite-layer CuO2-plane Cu L3-edge RIXS benchmark prior (SrCuO2 / SLCO 3d9 scale).",
    ),
}


class LiteratureLibrary:
    """Searchable registry of published spectroscopic priors and reference systems."""

    def __init__(self, entries: dict[str, LiteratureEntry] | None = None) -> None:
        self._entries: dict[str, LiteratureEntry] = dict(DEFAULT_LITERATURE_ENTRIES if entries is None else entries)

    def register(self, entry: LiteratureEntry) -> None:
        if not entry.doi:
            raise ValueError(f"LiteratureEntry '{entry.entry_id}' must carry a non-empty DOI.")
        self._entries[entry.entry_id] = entry

    def get(self, entry_id: str) -> LiteratureEntry:
        if entry_id not in self._entries:
            raise KeyError(f"LiteratureEntry '{entry_id}' not found. Available: {sorted(self._entries)}")
        return self._entries[entry_id]

    def query(
        self,
        material: str | None = None,
        edge: str | None = None,
    ) -> list[LiteratureEntry]:
        out = []
        for ent in self._entries.values():
            if material is not None and ent.material.lower() != material.lower():
                continue
            if edge is not None and ent.edge.lower() != edge.lower():
                continue
            out.append(ent)
        return out

    def list_ids(self) -> list[str]:
        return sorted(self._entries.keys())


def calibrate_from_reference_material(
    config: PredictionConfig,
    reference_entry_id: str,
    library: LiteratureLibrary | None = None,
    calibrate_slater_reduction: bool = True,
    target_benchmark_id: str | None = None,
) -> PredictionConfig:
    """Apply Mode B reference-system calibration or literature priors to a PredictionConfig.

    If `reference_entry_id` matches the target material itself AND `target_benchmark_id` is
    fitted/calibrated against it, marks `literature.uses_target_rixs_fit = True` and adds
    `target_benchmark_id` to `literature.fitted_benchmark_ids` so it cannot be misrepresented
    as an independent blind prediction.
    """
    if config.mode == "ab_initio":
        raise ProvenanceViolationError(
            "Cannot apply Mode B literature calibration to a config in Mode A (`ab_initio`)."
        )
    lib = library or LiteratureLibrary()
    ref = lib.get(reference_entry_id)

    cfg_dict = config.to_dict()
    updated = PredictionConfig.from_dict(cfg_dict)
    if reference_entry_id not in updated.literature.reference_ids:
        updated.literature.reference_ids.append(reference_entry_id)
    if ref.doi not in updated.literature.reference_dois:
        updated.literature.reference_dois.append(ref.doi)
    updated.literature.calibration_target_material = ref.material

    same_material = ref.material.lower() == updated.material.lower()
    origin_tag = "target_spectrum_fit" if (same_material and target_benchmark_id is not None) else "literature_reference_calibration"
    if target_benchmark_id is not None:
        if target_benchmark_id not in updated.literature.fitted_benchmark_ids:
            updated.literature.fitted_benchmark_ids.append(target_benchmark_id)
        updated.literature.uses_target_rixs_fit = True

    for pname, pdict in ref.parameters.items():
        if pname in updated.parameters and updated.parameters[pname].origin.startswith("ab_initio"):
            # Reference transfer preserves DFT crystal fields unless absent or Slater-calibrated
            continue
        updated.parameters[pname] = ParameterSpec(
            value=pdict["value"],
            unit=str(pdict.get("unit", "eV")),
            origin=origin_tag if origin_tag == "target_spectrum_fit" else "literature_prior",
            uncertainty=float(pdict.get("uncertainty", 0.1)),
            reference_doi=ref.doi,
            notes=f"Transferred from {ref.entry_id} ({ref.material})",
        )

    if calibrate_slater_reduction and "F2_dd_ev" in ref.parameters and "F4_dd_ev" in ref.parameters:
        for fk in ("F2_dd_ev", "F4_dd_ev"):
            updated.parameters[fk] = ParameterSpec(
                value=float(ref.parameters[fk]["value"]),
                unit="eV",
                origin="literature_reference_calibration",
                uncertainty=float(ref.parameters[fk].get("uncertainty", 0.5)),
                reference_doi=ref.doi,
                notes=f"Slater calibration transferred from {ref.material} ({ref.doi})",
            )

    return updated
