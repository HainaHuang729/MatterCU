"""Candidate material structure generators for high-throughput screening."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from nickelsim.electronic.coupling import BirchMurnaghanEOS, apply_epitaxial_biaxial_strain
from nickelsim.structure.crystal import Material
from nickelsim.structure.presets import la3ni2o7, la4ni3o10, ndnio2, prnio2, smnio2


@dataclass
class CandidateMaterial:
    """Candidate crystal structure carrying explicit provenance and modification history."""

    candidate_id: str
    material: Material
    provenance: str = "unverified_prediction"
    modifications: dict[str, Any] = field(default_factory=dict)
    pressure_gpa: float = 0.0
    strain: float | tuple[float, float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class CandidateGenerator:
    """Combinatorial structure candidate generators (substitution, O-vacancies, pressure/strain, multilayers)."""

    @staticmethod
    def from_rare_earth_substitutions(
        base_material: Material,
        target_species: str,
        replacements: Sequence[str],
        lattice_scales: dict[str, float] | None = None,
    ) -> list[CandidateMaterial]:
        """Generate candidate structures by substituting rare-earth / cation species."""
        candidates: list[CandidateMaterial] = []
        for rep in replacements:
            mat_sub = base_material.substitute_species(target_species, rep, fraction=1.0)
            scale = float(lattice_scales.get(rep, 1.0)) if lattice_scales is not None else 1.0
            if abs(scale - 1.0) > 1e-12:
                eps = scale - 1.0
                mat_sub = mat_sub.apply_strain((eps, eps, eps))
            cid = f"{base_material.name}_{target_species}2{rep}"
            mat_sub.metadata["data_category"] = "unverified_prediction"
            candidates.append(
                CandidateMaterial(
                    candidate_id=cid,
                    material=mat_sub,
                    provenance="unverified_prediction",
                    modifications={
                        "type": "species_substitution",
                        "from": target_species,
                        "to": rep,
                        "lattice_scale": scale,
                    },
                )
            )
        return candidates

    @staticmethod
    def from_oxygen_vacancies(
        base_material: Material,
        vacancy_counts: Sequence[int],
        max_configs_per_count: int = 3,
        seed: int = 42,
    ) -> list[CandidateMaterial]:
        """Generate distinct oxygen-vacancy configurations on a base or supercell structure."""
        o_indices = [i for i, s in enumerate(base_material.sites) if s.species == "O"]
        if not o_indices:
            raise ValueError(f"Base material '{base_material.name}' has no oxygen sites for vacancy generation.")

        rng = np.random.default_rng(seed)
        candidates: list[CandidateMaterial] = []
        for n_vac in vacancy_counts:
            n_v = int(n_vac)
            if n_v < 0 or n_v >= len(o_indices):
                raise ValueError(f"Invalid vacancy count {n_v} for {len(o_indices)} oxygen sites.")
            if n_v == 0:
                candidates.append(
                    CandidateMaterial(
                        candidate_id=f"{base_material.name}_vac0",
                        material=base_material,
                        provenance=str(base_material.metadata.get("data_category", "synthetic")),
                        modifications={"type": "oxygen_vacancy", "n_vacancies": 0},
                    )
                )
                continue

            seen: set[tuple[int, ...]] = set()
            attempts = 0
            while len([1 for s_id in seen]) < int(max_configs_per_count) and attempts < 50 * int(max_configs_per_count):
                attempts += 1
                chosen = tuple(sorted(int(x) for x in rng.choice(o_indices, size=n_v, replace=False)))
                if chosen in seen:
                    continue
                seen.add(chosen)
                mat_vac = base_material.create_vacancy(chosen)
                mat_vac.metadata["data_category"] = "unverified_prediction"
                candidates.append(
                    CandidateMaterial(
                        candidate_id=f"{base_material.name}_vac{n_v}_cfg{len(seen)}",
                        material=mat_vac,
                        provenance="unverified_prediction",
                        modifications={
                            "type": "oxygen_vacancy",
                            "n_vacancies": n_v,
                            "removed_indices": list(chosen),
                        },
                    )
                )
        return candidates

    @staticmethod
    def from_pressure_strain_grid(
        base_material: Material,
        eos: BirchMurnaghanEOS | None = None,
        pressures_gpa: Sequence[float] = (),
        strains: Sequence[float] = (),
        poisson_ratio: float = 0.25,
    ) -> list[CandidateMaterial]:
        """Generate hydrostatic pressure and/or biaxial epitaxial strain candidates."""
        candidates: list[CandidateMaterial] = []
        p_list = list(pressures_gpa) if pressures_gpa else [0.0]
        s_list = list(strains) if strains else [0.0]

        for p in p_list:
            mat_p = base_material
            if abs(float(p)) > 1e-12:
                if eos is None:
                    raise ValueError("Must supply `BirchMurnaghanEOS` when non-zero pressures_gpa are requested.")
                mat_p = eos.deform_material_hydrostatic(base_material, pressure_gpa=float(p))
            for eps in s_list:
                mat_ps = (
                    apply_epitaxial_biaxial_strain(mat_p, inplane_strain=float(eps), poisson_ratio=poisson_ratio)
                    if abs(float(eps)) > 1e-12
                    else mat_p
                )
                mat_ps.metadata["data_category"] = "unverified_prediction"
                candidates.append(
                    CandidateMaterial(
                        candidate_id=f"{base_material.name}_P{float(p):.1f}GPa_eps{float(eps):+.3f}",
                        material=mat_ps,
                        provenance="unverified_prediction",
                        modifications={
                            "type": "pressure_strain",
                            "pressure_gpa": float(p),
                            "inplane_strain": float(eps),
                        },
                        pressure_gpa=float(p),
                        strain=float(eps),
                    )
                )
        return candidates

    @staticmethod
    def from_multilayer_presets(
        include: Sequence[str] = ("ndnio2", "prnio2", "smnio2", "la3ni2o7", "la4ni3o10"),
    ) -> list[CandidateMaterial]:
        """Load curated nickelate multilayer/infinite-layer presets as screening baseline candidates."""
        builders = {
            "ndnio2": ndnio2,
            "prnio2": prnio2,
            "smnio2": smnio2,
            "la3ni2o7": la3ni2o7,
            "la4ni3o10": la4ni3o10,
        }
        out: list[CandidateMaterial] = []
        for key in include:
            k = key.lower()
            if k not in builders:
                raise KeyError(f"Unknown nickelate preset '{key}'. Available: {list(builders.keys())}")
            mat = builders[k]()
            out.append(
                CandidateMaterial(
                    candidate_id=mat.name,
                    material=mat,
                    provenance=str(mat.metadata.get("data_category", "published_experiment")),
                    modifications={"type": "multilayer_preset", "preset": k},
                )
            )
        return out
