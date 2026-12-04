"""Generate exact-site structural ensembles and prepare offline Quantum ESPRESSO jobs."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.discovery import (
    ChemicalPotentialBounds,
    DefectSpec,
    EnsembleMemberSpec,
    PressurePhasePolicy,
    _finite,
    _integer,
    _supercell_matrix,
)
from mattercu.contracts.records import ProvenanceRecord
from mattercu.discovery._supercell import (
    distinct_configurations,
    shortest_image,
    site_distances,
    site_permutations,
)
from mattercu.electronic import qe
from mattercu.electronic.workflow import SlurmConfig
from mattercu.screening.candidates import CandidateGenerator
from mattercu.structure.crystal import Material


@dataclass(frozen=True)
class EnsembleMember:
    """The serializable Layer 0 specification paired with its explicit atomic geometry."""

    spec: EnsembleMemberSpec
    material: Material
    requires_vc_relax: bool = False


def _member(base, material, member_id, provenance, *, image_distance=None, requires_vc_relax=None, **fields):
    counts = Counter(site.species for site in material.sites)
    # Retain the parent formula order, inserting dopants before oxygen.
    order = list(dict.fromkeys(re.findall(r"[A-Z][a-z]?", base.name) + sorted(counts)))
    order = [s for s in order if s in counts and s != "O"] + (["O"] if "O" in counts else [])
    formula = "".join(s + (str(counts[s]) if counts[s] != 1 else "") for s in order)
    species = {s.species for s in base.sites}
    family = base.metadata.get("material_family", base.name)
    if "material_family" not in base.metadata and "O" in species:
        if "Ni" in species:
            family = "nickelate"
        elif "Cu" in species:
            family = "cuprate"
    if requires_vc_relax is None:
        requires_vc_relax = bool(base.metadata.get("requires_vc_relax", False))
    fields.setdefault("pressure_gpa", base.metadata.get("pressure_gpa") or 0.0)
    fields.setdefault("polymorph_label", base.metadata.get("polymorph_label", "ambient"))
    if "strain_tensor_diag" not in fields and "applied_strain" in material.metadata:
        fields["strain_tensor_diag"] = tuple(np.diag(material.metadata["applied_strain"]))
    spec = EnsembleMemberSpec(
        member_id=member_id,
        material_family=family,
        formula=formula,
        structure_type=fields.pop(
            "structure_type",
            base.metadata.get("structure_type", base.metadata.get("space_group", "unspecified")),
        ),
        composition_vector=dict(counts),
        supercell_matrix=material.metadata["supercell_matrix"],
        min_periodic_image_distance_ang=shortest_image(material.lattice)
        if image_distance is None
        else image_distance,
        provenance=provenance,
        **fields,
    )
    material.name = member_id
    material.metadata.update(
        data_category=provenance.data_category,
        material_family=spec.material_family,
        structure_type=spec.structure_type,
        pressure_gpa=spec.pressure_gpa,
        polymorph_label=spec.polymorph_label,
        requires_vc_relax=requires_vc_relax,
    )
    return EnsembleMember(spec, material, requires_vc_relax)


def _substitutions(base, dopants):
    if isinstance(dopants, Mapping):
        mapping = dopants
    else:
        replacements = (dopants,) if isinstance(dopants, str) else tuple(dopants)
        if not replacements:
            return
        hosts = {s.species for s in base.sites if not s.magnetic and s.species != "O"}
        if len(hosts) != 1:
            raise ValueError(
                "Supply dopant_species as {host: replacements} for an ambiguous cation sublattice"
            )
        mapping = {hosts.pop(): replacements}
    for host, replacements in mapping.items():
        for dopant in dict.fromkeys((replacements,) if isinstance(replacements, str) else replacements):
            yield host, dopant


def _defect_material(cell, chosen, defect):
    if defect.kind == "vacancy":
        return cell.create_vacancy(chosen)
    material = Material(cell.lattice.copy(), cell.sites, cell.name, cell.metadata)
    template = next((s for s in cell.sites if s.species == defect.replacement_species), None)
    for idx in chosen:
        site = material.sites[idx]
        site.species = defect.replacement_species
        site.label = f"{site.species}{idx + 1}"
        site.ion_type = template.ion_type if template else None
        site.magnetic = template.magnetic if template else False
        site.spin = template.spin if template else 0.0
        if template:
            site.g_factor = template.g_factor
    return material


def _geometry_energy(distances, chosen):
    # Local coordination (2 Å decay length) and a repulsive defect-pair proxy.
    local = np.exp(-distances[list(chosen)] / 2.0).sum() - len(chosen)
    pairs = distances[np.ix_(chosen, chosen)][np.triu_indices(len(chosen), 1)]
    return 0.01 * local + 0.05 * np.sum(1.0 / pairs)


def _boltzmann(energies, multiplicity, temperature):
    energies, multiplicity = np.asarray(energies), np.asarray(multiplicity)
    kb = KB_MEV_PER_K / 1000
    log_weights = np.log(multiplicity) - (energies - energies.min()) / (kb * temperature)
    weights = np.exp(log_weights - log_weights.max())
    probabilities = weights / weights.sum()
    mean = probabilities @ energies
    std = np.sqrt(probabilities @ ((energies - mean) ** 2))
    occupied = probabilities > 0
    entropy = -kb * (probabilities[occupied] @ np.log(probabilities[occupied] / multiplicity[occupied]))
    return probabilities, float(mean), float(std), float(entropy)


def build_defect_supercell_ensemble(
    base_material: Material,
    supercell_sizes,
    vacancy_counts=(0, 1),
    dopant_species=(),
    charge_states=(0,),
    spin_states=(0, 1),
    max_configs_per_cell=3,
    mu_bounds: ChemicalPotentialBounds | None = None,
    seed=1708,
    *,
    dopant_counts=(1,),
    temperature_k=300.0,
    configuration_energy_ev: Callable[[Material, DefectSpec], float] | None = None,
    dielectric_constant=1.0,
    inverse_cubic_ev_ang3=1.0,
) -> list[EnsembleMember]:
    """Enumerate oxygen vacancies and substitutions on explicit periodic sites.

    Sizes are repeat triples or integer matrices. Dopants can map hosts to replacements,
    or name replacements for a unique nonmagnetic cation. Counts refer to one cell.
    Charge and 2S describe the whole defect complex. Each cell/composition retains at
    most max_configs_per_cell symmetry orbits before charge/spin expansion.

    Configurational error is the Boltzmann standard deviation conditional on these
    orbits, weighted by their exact multiplicities. A callback supplies energies in eV
    on a common reference within each composition/charge/spin. The default geometric
    proxy uses 0.01 eV times an exponential coordination sum and 0.05 eV Å/r per pair.
    Reservoir shifts cancel between configurations of the same composition.

    The finite-size magnitude uses the cubic-reference Makov–Payne monopole scale
    (Madelung 2.837297, q²/epsilon) and a user-set inverse-cubic coefficient at L_min.
    The default vacuum dielectric and 1 eV Å³ coefficient are screening assumptions.
    """
    limit = _integer(max_configs_per_cell, "max_configs_per_cell", 1)
    temperature = _finite(temperature_k, "temperature_k")
    epsilon = _finite(dielectric_constant, "dielectric_constant")
    cubic = _finite(inverse_cubic_ev_ang3, "inverse_cubic_ev_ang3")
    if min(temperature, epsilon) <= 0:
        raise ValueError("Temperature and dielectric constant must be positive")
    if mu_bounds is not None and not isinstance(mu_bounds, ChemicalPotentialBounds):
        raise ValueError("mu_bounds must be ChemicalPotentialBounds")
    vacancies = tuple(dict.fromkeys(_integer(n, "vacancy count", 0) for n in vacancy_counts))
    substitutions = tuple(dict.fromkeys(_integer(n, "dopant count", 1) for n in dopant_counts))
    sectors = list(
        product(
            dict.fromkeys(_integer(q, "charge state") for q in charge_states),
            dict.fromkeys(_integer(s, "spin state", 0) for s in spin_states),
        )
    )
    if not sectors:
        raise ValueError("At least one charge and spin sector is required")
    operations = [DefectSpec("vacancy", "O", count=n) for n in vacancies if n]
    operations += [
        DefectSpec("substitution", host, rep, count=n)
        for host, rep in _substitutions(base_material, dopant_species)
        for n in substitutions
    ]
    rng = np.random.Generator(np.random.PCG64(seed))
    source = (
        "supplied configuration energies"
        if configuration_energy_ev is not None
        else "coordination and pair-distance energy proxy"
    )
    provenance = ProvenanceRecord(
        "unverified_prediction",
        source,
        seed=seed,
        notes="Finite-size errors use cubic-reference Makov-Payne scaling at L_min.",
    )
    members = []
    matrices = []
    for size in supercell_sizes:
        a = np.asarray(size)
        matrices.append(_supercell_matrix(np.diag(a) if a.shape == (3,) else a))
    for matrix in dict.fromkeys(matrices):
        cell = base_material.make_supercell(matrix)
        image_distance = shortest_image(cell.lattice)
        cell_id = base_material.name + "_" + "_".join(".".join(map(str, row)) for row in matrix)
        if mu_bounds is not None:
            cell.metadata.update(
                reservoirs_ev=dict(mu_bounds.reservoirs), reservoir_reference=mu_bounds.reference_notes
            )
        if 0 in vacancies:
            members.append(
                _member(
                    base_material,
                    cell,
                    f"{cell_id}_pristine",
                    provenance,
                    image_distance=image_distance,
                    finite_size_error_estimate_ev=0.0,
                    configurational_sampling_error_ev=0.0,
                )
            )
        if not operations:
            continue
        permutations = site_permutations(cell)
        distances = site_distances(cell) if configuration_energy_ev is None else None
        for operation in operations:
            sites = [i for i, s in enumerate(cell.sites) if s.species == operation.site_species]
            if operation.count > len(sites) or (
                operation.kind == "vacancy" and operation.count == len(cell.sites)
            ):
                raise ValueError(
                    f"Cannot place {operation.count} {operation.site_species} defects in {cell_id}"
                )
            configs = list(distinct_configurations(sites, operation.count, permutations, limit, rng))
            degeneracies = [g for _, g in configs]
            geometries = [_defect_material(cell, chosen, operation) for chosen, _ in configs]
            for q, spin in sectors:
                defect = replace(
                    operation,
                    charge_state=q,
                    spin_state_two_s=spin,
                    concentration=operation.count / len(sites),
                )
                energies = [
                    _finite(configuration_energy_ev(mat, defect), "configuration energy")
                    if configuration_energy_ev is not None
                    else _geometry_energy(distances, chosen)
                    for mat, (chosen, _) in zip(geometries, configs)
                ]
                probabilities, mean, std, entropy = _boltzmann(energies, degeneracies, temperature)
                monopole = 2.837297 * 14.39964548 * q * q / (2 * epsilon)
                size_error = abs(monopole / image_distance + cubic / image_distance**3)
                for idx, ((chosen, g), geometry) in enumerate(zip(configs, geometries)):
                    mat = Material(geometry.lattice.copy(), geometry.sites, geometry.name, geometry.metadata)
                    mat.metadata.update(
                        defect_site_indices=chosen,
                        orbit_multiplicity=g,
                        possible_configurations=comb(len(sites), defect.count),
                        configuration_energy_ev=float(energies[idx]),
                        configuration_energy_source=source,
                        boltzmann_probability=float(probabilities[idx]),
                        temperature_k=temperature,
                        mean_configuration_energy_ev=mean,
                        configurational_entropy_ev_per_k=entropy,
                        dielectric_constant=epsilon,
                        monopole_ev_ang=monopole,
                        inverse_cubic_ev_ang3=cubic,
                    )
                    key = f"{operation.site_species}-{operation.replacement_species or 'vac'}_{'-'.join(map(str, chosen))}"
                    members.append(
                        _member(
                            base_material,
                            mat,
                            f"{cell_id}_{key}_q{q}_2S{spin}",
                            provenance,
                            image_distance=image_distance,
                            defects=(defect,),
                            finite_size_error_estimate_ev=size_error,
                            configurational_sampling_error_ev=std,
                        )
                    )
    return members


def build_pressure_polymorph_ensemble(
    base_materials_by_polymorph: Mapping[str, Material],
    pressures_gpa: Sequence[float],
    *,
    policy: PressurePhasePolicy | Mapping[str, PressurePhasePolicy] | None = None,
    biaxial_strains=(0.0,),
    poisson_ratio=0.25,
    b0_gpa=150.0,
) -> list[EnsembleMember]:
    """Generate BM3 trial volumes for each supplied polymorph and biaxial strain.

    Supply a calibrated policy or a policy per polymorph. The default modulus of
    150 GPa is illustrative. Rejected trials are seeds for variable-cell DFT.
    Strain is applied in the Cartesian xy plane of the input geometry.
    """
    members = []
    pressures = tuple(dict.fromkeys(_finite(p, "pressure_gpa") for p in pressures_gpa))
    strains = tuple(dict.fromkeys(_finite(e, "biaxial strain") for e in biaxial_strains))
    nu = _finite(poisson_ratio, "poisson_ratio")
    if not 0 <= nu < 0.5 or any(min(1 + e, 1 - 2 * nu * e / (1 - nu)) <= 0 for e in strains):
        raise ValueError("Invalid Poisson ratio or biaxial stretch")
    if not strains:
        return members
    for label, base in base_materials_by_polymorph.items():
        phase = policy[label] if isinstance(policy, Mapping) else policy
        if phase is None:
            phase = PressurePhasePolicy(base.volume, b0_gpa)
        lengths = np.linalg.norm(base.lattice, axis=1)
        provenance = ProvenanceRecord(
            "unverified_prediction",
            "Birch-Murnaghan volume and biaxial elastic trial",
            notes=f"B0={phase.b0_gpa:g} GPa, B0'={phase.b0_prime:g}, V0={phase.v0_ang3:g} Å³",
        )
        for p in pressures:
            try:
                volume = phase.volume_guess_ang3(p)
            except ValueError:
                # A tensile spinodal or missing BM root still admits a DFT trial from the reference cell.
                volume = None
            scale = ((volume if volume is not None else base.volume) / base.volume) ** (1 / 3)
            hydro = base.apply_strain((scale - 1,) * 3)
            grid = CandidateGenerator.from_pressure_strain_grid(hydro, strains=strains, poisson_ratio=nu)
            for candidate in grid:
                e = candidate.strain
                mat = candidate.material
                final = np.linalg.norm(mat.lattice, axis=1)
                admissible, reason, warnings = phase.audit_pressure_regime(
                    p, mat.volume, lengths[2] / lengths[0], final[2] / final[0]
                )
                strain = scale * np.array([1 + e, 1 + e, 1 - 2 * nu * e / (1 - nu)]) - 1
                mat.metadata.update(
                    bm_volume_ang3=volume,
                    requires_vc_relax=not admissible,
                    pressure_reason=reason,
                    pressure_warnings=tuple(warnings),
                    pressure_gpa=p,
                    inplane_strain=e,
                    applied_strain=np.diag(strain).tolist(),
                )
                members.append(
                    _member(
                        base,
                        mat,
                        f"{base.name}_{label}_P{p!r}_eps{e!r}",
                        provenance,
                        polymorph_label=label,
                        structure_type=label,
                        pressure_gpa=p,
                        strain_tensor_diag=tuple(strain),
                        requires_vc_relax=not admissible,
                    )
                )
    return members


def build_nonideal_crystal_ensemble(
    base_material: Material,
    rattle_sigma_ang=0.03,
    cell_shear=0.01,
    n_realizations=4,
    seed=1708,
) -> list[EnsembleMember]:
    """Apply symmetric Cartesian shear, then independent Cartesian Gaussian site displacements."""
    n = _integer(n_realizations, "n_realizations", 1)
    sigma, shear = _finite(rattle_sigma_ang, "rattle_sigma_ang"), _finite(cell_shear, "cell_shear")
    if min(shear, sigma) < 0:
        raise ValueError("Shear amplitude and rattle sigma must be nonnegative")
    rng = np.random.Generator(np.random.Philox(seed))
    result = []
    for i in range(n):
        strain = np.zeros((3, 3))
        strain[np.triu_indices(3, 1)] = rng.uniform(-shear, shear, 3)
        strain += strain.T.copy()
        if np.linalg.eigvalsh(np.eye(3) + strain).min() <= 0:
            raise ValueError("Shear produced a nonpositive principal stretch")
        mat = base_material.apply_strain(strain)
        displacements = rng.normal(0, sigma, (len(mat.sites), 3))
        for site, step in zip(mat.sites, displacements @ np.linalg.inv(mat.lattice)):
            site.frac_coords = (site.frac_coords + step) % 1.0
        mat.metadata.update(
            displacements_ang=displacements.tolist(),
            rattle_sigma_ang=sigma,
            cell_shear=shear,
            generator="Philox",
            seed=seed,
            realization=i,
        )
        provenance = ProvenanceRecord(
            "synthetic",
            "Philox shear and Gaussian displacements",
            seed=seed,
            notes=f"Realization {i}, rattle_sigma_ang={sigma!r}, cell_shear={shear!r}. "
            "applied_strain and displacements_ang give the affine and per-site Cartesian changes.",
        )
        result.append(_member(base_material, mat, f"{base_material.name}_rattle{seed}_{i}", provenance))
    return result


# QE XML stores both the cell and Cartesian positions in bohr. Reuse the SCF
# controls/cards verbatim and replace just its geometry after BFGS converges.
_RELAXED_SCF = """python3 - "$xml" <<'PYTHON'
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

structure = ET.parse(sys.argv[1]).find("./{*}output/{*}atomic_structure")
cell = structure.find("{*}cell")
positions = structure.find("{*}atomic_positions").findall("{*}atom")
if len(positions) != int(structure.attrib["nat"]):
    raise ValueError("Incomplete relaxed atomic positions")
geometry = ["CELL_PARAMETERS bohr"]
geometry.extend(cell.find("{*}" + axis).text.strip() for axis in ("a1", "a2", "a3"))
geometry.append("ATOMIC_POSITIONS bohr")
geometry.extend(atom.attrib["name"] + " " + atom.text.strip() for atom in positions)
template = Path("scf.in").read_text()
before, rest = template.split("CELL_PARAMETERS angstrom\\n", 1)
_, after = rest.split("K_POINTS automatic\\n", 1)
Path("relaxed-scf.in").write_text(before + "\\n".join(geometry) + "\\nK_POINTS automatic\\n" + after)
PYTHON
"""


def generate_qe_relax_bundle(
    member: EnsembleMember,
    workdir: str | Path,
    pseudopotentials: dict[str, str],
    *,
    ecutwfc_ry=60.0,
    ecutrho_ry=480.0,
    hubbard_u=None,
    slurm: SlurmConfig | None = None,
    include_phonons=False,
    starting_magnetization=None,
    pseudo_dir="./pseudo",
    atomic_masses=None,
) -> dict[str, Path]:
    """Write scf, fixed-cell and variable-cell inputs and return paths by QE calculation name.

    Submit from the member workdir. UPF names resolve under pseudo_dir. Atomic mass
    overrides in u support specific isotopes and elements without a standard atomic weight.
    Defects use their specified total charge and collinear 2S sector. Pristine cells
    use species starting moments. With DFPT enabled, the Slurm job runs a fresh
    SCF on the converged coordinates before ph.x.
    """
    spec = member.spec
    prefix = re.sub(r"[^A-Za-z0-9_-]", "_", spec.member_id)
    charge = sum(d.charge_state for d in spec.defects)
    magnetization = sum(d.spin_state_two_s for d in spec.defects) if spec.defects else None
    if min(_finite(ecutwfc_ry, "ecutwfc_ry"), _finite(ecutrho_ry, "ecutrho_ry")) <= 0:
        raise ValueError("QE energy cutoffs must be positive")
    common = {
        "material": member.material,
        "prefix": prefix,
        "pseudopotentials": pseudopotentials,
        "ecutwfc_ry": ecutwfc_ry,
        "ecutrho_ry": ecutrho_ry,
        "hubbard_u": hubbard_u,
        "tot_charge": charge,
        "tot_magnetization": magnetization,
        "starting_magnetization": starting_magnetization,
        "pseudo_dir": pseudo_dir,
        "atomic_masses": {} if atomic_masses is None else atomic_masses,
    }
    epitaxial = bool(member.material.metadata.get("inplane_strain", 0))
    decks = {
        "scf": qe.generate_qe_scf_input(**common),
        "relax": qe.generate_qe_vc_relax_input(**common, variable_cell=False),
        "vc-relax": qe.generate_qe_vc_relax_input(
            **common, press_gpa=spec.pressure_gpa, cell_dofree="epitaxial_ab" if epitaxial else "all"
        ),
    }
    if include_phonons:
        decks["ph"] = qe.generate_qe_ph_input(prefix)
    if slurm is not None:
        relax = "vc-relax" if member.requires_vc_relax or spec.pressure_gpa or epitaxial else "relax"
        script = [
            slurm.render_header(),
            "set -euo pipefail",
            'cd "${SLURM_SUBMIT_DIR:-$PWD}"',
            f"srun pw.x -in {relax}.in > {relax}.out",
        ]
        if include_phonons:
            script.extend(
                [
                    f"grep -qi 'bfgs converged' {relax}.out",
                    f"xml=./tmp/{prefix}.save/data-file-schema.xml",
                    _RELAXED_SCF,
                    "srun pw.x -in relaxed-scf.in > scf.out",
                    "srun ph.x -in ph.in > ph.out",
                ]
            )
        decks["slurm"] = "\n".join(script) + "\n"
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    paths = {k: root / ("submit_slurm.sh" if k == "slurm" else k + ".in") for k in decks}
    for key, deck in decks.items():
        paths[key].write_text(deck, encoding="utf-8")
    return paths
