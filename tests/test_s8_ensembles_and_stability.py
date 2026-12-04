"""Offline S8 checks for geometry, energy references and the scope of stability evidence."""

import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import FrozenInstanceError, asdict, replace
from importlib.util import resolve_name
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import mattercu as mc
from mattercu.discovery import (
    assess_archived_s2_phonons,
    assess_phonon_stability,
    build_defect_supercell_ensemble,
    build_nonideal_crystal_ensemble,
    build_pressure_polymorph_ensemble,
    evaluate_defect_formation_energy,
    evaluate_pressure_enthalpy_and_magnetic_order,
    generate_qe_relax_bundle,
)
from mattercu.structure.presets import la3ni2o7_i4mmm_primitive, ndnio2, srcuo2

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "mattercu"
S2 = ROOT / "benchmarks" / "results" / "abinitio_s2_closure_summary.json"
PROV = mc.ProvenanceRecord("synthetic", "offline fixture")
IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _imports(path):
    parent = ".".join(path.relative_to(ROOT / "src").parent.parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), parent)
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def test_layer_boundaries_and_lazy_exports():
    for path in (PACKAGE / "contracts").glob("*.py"):
        for module in _imports(path):
            if module.startswith("mattercu."):
                assert module.split(".")[1] in {"constants", "contracts"}, (path, module)
    layers = (
        "contracts",
        "structure",
        "electronic",
        "hamiltonian",
        "quantum",
        "spectroscopy",
        "correlated",
        "inference",
        "emulator",
        "uncertainty",
        "phase",
        "screening",
        "workflows",
    )
    for layer in (*layers, "backends", "rixs"):
        for path in (PACKAGE / layer).rglob("*.py"):
            for module in _imports(path):
                assert module != "mattercu.discovery" and not module.startswith("mattercu.discovery."), (
                    path,
                    module,
                )
    allowed = {*layers, "constants", "discovery"}
    for path in (PACKAGE / "discovery").rglob("*.py"):
        for module in _imports(path):
            if module.startswith("mattercu."):
                assert module.split(".")[1] in allowed, (path, module)
    code = """
import sys
import mattercu
assert not any(k in sys.modules for k in ('mattercu.discovery', 'mattercu.electronic', 'mattercu.contracts.discovery', 'numpy', 'scipy'))
import mattercu.discovery
import mattercu.contracts
assert not any(k in sys.modules for k in ('mattercu.discovery.ensembles', 'mattercu.discovery.stability', 'mattercu.structure', 'numpy'))
for name in ('DefectSpec','ChemicalPotentialBounds','EnsembleMemberSpec','PressurePhasePolicy','StabilityAssessment',
             'GroupedSplitSpec','OODFallbackRecord','IdentifiabilityDiagnostics','ParetoRecommendationBundle','DiscoveryJobManifest'):
    assert name in dir(mattercu) and name in dir(mattercu.contracts)
    assert getattr(mattercu, name) is getattr(mattercu.contracts, name)
assert 'mattercu.discovery.ensembles' not in sys.modules and 'mattercu.electronic' not in sys.modules
assert mattercu.generate_qe_relax_bundle is mattercu.discovery.generate_qe_relax_bundle
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_validated_frozen_records_and_group_isolation():
    defect = mc.DefectSpec("substitution", "Sr", "La", charge_state=-1, spin_state_two_s=1, concentration=0.5)
    for values in (
        {"kind": "random"},
        {"replacement_species": "Sr"},
        {"count": 0},
        {"charge_state": 1.5},
        {"spin_state_two_s": -1},
        {"concentration": np.nan},
        {"concentration": 1.01},
    ):
        with pytest.raises(ValueError):
            replace(defect, **values)
    bounds = {"O": [-7, -4]}
    mu = mc.ChemicalPotentialBounds(bounds)
    bounds["O"][0] = 10
    assert mu.reservoirs == {"O": (-7, -4)}
    with pytest.raises(TypeError):
        mu.reservoirs["O"] = (-5, -3)
    for pair in ((2, 1), (0, np.inf), (np.nan, 0)):
        with pytest.raises(ValueError):
            mc.ChemicalPotentialBounds({"O": pair})
    spec = mc.EnsembleMemberSpec(
        "v1", "cuprate", "SrCuO2", "P4/mmm", {"Sr": 1, "Cu": 1, "O": 2}, IDENTITY, 3.4, provenance=PROV
    )
    with pytest.raises(FrozenInstanceError):
        spec.pressure_gpa = 3
    for values in (
        {"supercell_matrix": [[1, 0], [0, 1]]},
        {"supercell_matrix": np.zeros((3, 3), int)},
        {"supercell_matrix": np.eye(3)},
        {"min_periodic_image_distance_ang": 0},
        {"strain_tensor_diag": (0, np.nan, 0)},
        {"composition_vector": {"O": -1}},
        {"provenance": None},
        {"finite_size_error_estimate_ev": -0.01},
        {"defects": ("O",)},
    ):
        with pytest.raises((ValueError, TypeError)):
            replace(spec, **values)
    split = mc.GroupedSplitSpec("material_family", ("nickelate",), ("cuprate",))
    with pytest.raises(ValueError, match="overlap"):
        replace(split, train_groups=("cuprate",))
    pareto = mc.ParetoRecommendationBundle(("v1",), ("formation_energy_ev",), PROV)
    manifest = mc.DiscoveryJobManifest("job", (spec,), PROV, split, pareto)
    assert json.loads(json.dumps(asdict(manifest)))["members"][0]["composition_vector"]["O"] == 2
    with pytest.raises(ValueError):
        replace(manifest, members=(spec, spec))
    with pytest.raises(ValueError):
        replace(manifest, recommendations=replace(pareto, candidate_ids=("v2",)))
    fallback = mc.OODFallbackRecord("v1", True, "distance", 2.3, 1, "qe", -2.2, -2.5, 0.3)
    with pytest.raises(ValueError):
        replace(fallback, abs_fallback_error=3)
    singular = mc.IdentifiabilityDiagnostics(np.inf, 1, 2, np.inf, False)
    with pytest.raises(ValueError):
        replace(singular, well_conditioned=True)


def test_pressure_policy_transition_compression_anisotropy_and_evidence_validation():
    policy = mc.PressurePhasePolicy(100, 150, known_transition_pressures_gpa=(-5, 12))
    assert policy.audit_pressure_regime(3) == (True, "Within the fixed-B0 pressure domain", [])
    for pressure in (-6, -5, 12, 24):
        ok, reason, warnings = policy.audit_pressure_regime(pressure, observed_volume_ang3=99)
        assert not ok and warnings and "transition" in reason
    no_transition = replace(policy, known_transition_pressures_gpa=())
    for p, volume, ca in [(90, None, 1), (0, 84.9, 1), (0, 115.1, 1), (0, 99, 1.121)]:
        ok, reason, warnings = no_transition.audit_pressure_regime(p, volume, 1, ca)
        assert not ok and "vc-relax" in reason and warnings
    assert no_transition.audit_pressure_regime(0, 85.0, 2.0, 2.24)[0]
    # Test the BM threshold rather than the linear formula P/B0.
    bm = mc.BirchMurnaghanEOS(100, 150, 4)
    assert no_transition.audit_pressure_regime(bm.pressure_gpa(85.1))[0]
    assert not no_transition.audit_pressure_regime(bm.pressure_gpa(84.9))[0]
    assert not no_transition.audit_pressure_regime(-1000)[0]
    for changes in ({"v0_ang3": np.nan}, {"b0_gpa": 0}, {"max_extrapolated_compression": -1}):
        with pytest.raises(ValueError):
            replace(policy, **changes)
    for args in ((1, None, 1, None), (np.inf,), (1, 0)):
        with pytest.raises(ValueError):
            policy.audit_pressure_regime(*args)
    dft = mc.StabilityAssessment(
        "m", "dft_verified_stability", False, True, hull_distance_ev_per_atom=0.12, n_imaginary_optical=0
    )
    for change in (
        {"thermodynamic_stable": None},
        {"dynamical_stable": np.nan},
        {"hull_distance_ev_per_atom": None},
        {"evidence_level": "model_proxy_only"},
        {"n_imaginary_optical": 1},
        {"formation_energy_ev": np.inf},
    ):
        with pytest.raises(ValueError):
            replace(dft, **change)


@pytest.mark.parametrize(
    ("preset", "host", "dopant"),
    [(srcuo2, "Sr", "La"), (ndnio2, "Nd", "Sr"), (la3ni2o7_i4mmm_primitive, "La", "Sr")],
)
def test_supercell_composition_orbits_and_spin_sectors(preset, host, dopant):
    base = preset()
    parent = Counter(s.species for s in base.sites)
    args = {
        "supercell_sizes": [(2, 1, 1), (2, 2, 1)],
        "vacancy_counts": (1, 2),
        "dopant_species": {host: dopant},
        "charge_states": (-1, 1),
        "spin_states": (0, 1),
        "max_configs_per_cell": 3,
    }
    members = build_defect_supercell_ensemble(base, **args)
    ids = [m.spec.member_id for m in members]
    assert len(ids) == len(set(ids))
    expected_structure = "I4/mmm" if preset is la3ni2o7_i4mmm_primitive else "P4/mmm"
    assert {m.spec.structure_type for m in members} == {expected_structure}
    assert {m.spec.defects[0].kind for m in members} == {"vacancy", "substitution"}
    assert {(m.spec.defects[0].charge_state, m.spec.defects[0].spin_state_two_s) for m in members} == set(
        product((-1, 1), (0, 1))
    )
    assert {m.spec.supercell_matrix[1][1] for m in members} == {1, 2}
    assert any(m.spec.configurational_sampling_error_ev > 0 for m in members)
    for m in members:
        (d,) = m.spec.defects
        z = round(np.linalg.det(m.spec.supercell_matrix))
        exact = Counter({k: z * v for k, v in parent.items()})
        assert d.concentration == pytest.approx(d.count / exact[d.site_species])
        exact[d.site_species] -= d.count
        if d.replacement_species:
            exact[d.replacement_species] += d.count
        assert Counter(s.species for s in m.material.sites) == Counter(m.spec.composition_vector) == exact
        assert {
            atom: int(n or 1) for atom, n in re.findall(r"([A-Z][a-z]?)([0-9]*)", m.spec.formula)
        } == +exact
        assert m.spec.provenance.data_category == "unverified_prediction"
    if preset is ndnio2:
        assert [m.spec for m in build_defect_supercell_ensemble(base, **args)] == [m.spec for m in members]
    # One vacancy in a square 2x2 has one oxygen orbit of multiplicity eight.
    if preset is srcuo2:
        square = [
            m
            for m in members
            if m.spec.supercell_matrix[1][1] == 2
            and m.spec.defects[0]
            == mc.DefectSpec("vacancy", "O", count=1, concentration=1 / 8, charge_state=1, spin_state_two_s=0)
        ]
        assert len(square) == 1 and square[0].material.metadata["orbit_multiplicity"] == 8
    assert Counter(s.species for s in base.sites) == parent


def test_configurational_multiplicities_and_finite_size_scaling():
    base = la3ni2o7_i4mmm_primitive()

    # Distinct inner/outer apical and equatorial environments have unequal multiplicities.
    def energy(mat, defect):
        removed = {s.label for s in base.make_supercell((1, 1, 1)).sites} - {s.label for s in mat.sites}
        (label,) = removed
        return 0.01 if label.startswith("O1_") else 0.04

    members = build_defect_supercell_ensemble(
        base,
        [(1, 1, 1)],
        vacancy_counts=(1,),
        spin_states=(0,),
        max_configs_per_cell=10,
        configuration_energy_ev=energy,
        temperature_k=400,
    )
    e = np.array([m.material.metadata["configuration_energy_ev"] for m in members])
    multiplicity = np.array([m.material.metadata["orbit_multiplicity"] for m in members])
    assert sum(multiplicity) == 7 and set(multiplicity) == {1, 2, 4}
    weights = multiplicity * np.exp(-e / (8.617333262e-5 * 400))
    weights /= weights.sum()
    np.testing.assert_allclose(weights, [m.material.metadata["boltzmann_probability"] for m in members])
    mean = weights @ e
    assert members[0].spec.configurational_sampling_error_ev == pytest.approx(
        np.sqrt(weights @ (e - mean) ** 2)
    )
    assert members[0].material.metadata["configurational_entropy_ev_per_k"] == pytest.approx(
        -8.617333262e-5 * np.sum(weights * np.log(weights / multiplicity))
    )
    base = srcuo2()
    members = build_defect_supercell_ensemble(
        base,
        [(1, 1, 1), (2, 2, 1), (2, 2, 2)],
        vacancy_counts=(1,),
        charge_states=(2,),
        spin_states=(1,),
        max_configs_per_cell=1,
        dielectric_constant=10,
        inverse_cubic_ev_ang3=2,
    )
    lengths = np.array([m.spec.min_periodic_image_distance_ang for m in members])
    np.testing.assert_allclose(lengths, [3.435, 3.435, 6.87])
    errors = np.array([m.spec.finite_size_error_estimate_ev for m in members])
    np.testing.assert_allclose(errors, 2.837297 * 14.39964548 * 4 / (20 * lengths) + 2 / lengths**3)
    assert errors[2] < errors[0]
    skew = mc.Material(np.array([[4.0, 0, 0], [7.9, 1, 0], [0, 0, 8]]), base.sites)
    (m,) = build_defect_supercell_ensemble(skew, [(1, 1, 1)], vacancy_counts=(0,))
    assert m.spec.min_periodic_image_distance_ang == pytest.approx(np.sqrt(1.01))


def test_nonideal_strain_and_replay():
    base = srcuo2()
    a = build_nonideal_crystal_ensemble(base)
    b = build_nonideal_crystal_ensemble(base)
    other_seed = build_nonideal_crystal_ensemble(base, seed=23)
    assert len(a) == 4
    for m, repeat, different in zip(a, b, other_seed):
        meta = m.material.metadata
        eps = np.array(meta["applied_strain"])
        assert np.any(eps) and m.spec.strain_tensor_diag == tuple(np.diag(eps))
        np.testing.assert_array_equal(m.material.lattice, base.lattice @ (np.eye(3) + eps).T)
        displacement = np.array(meta["displacements_ang"])
        expected = (base.frac_coords + displacement @ np.linalg.inv(m.material.lattice)) % 1
        np.testing.assert_allclose(m.material.frac_coords, expected)
        np.testing.assert_array_equal(m.material.frac_coords, repeat.material.frac_coords)
        assert not np.array_equal(m.material.frac_coords, different.material.frac_coords)
        assert m.spec.provenance.seed == 1708 and m.spec.provenance.data_category == "synthetic"


def test_pressure_trials_and_phase_flags():
    base = ndnio2()
    policy = mc.PressurePhasePolicy(base.volume, 140.0, known_transition_pressures_gpa=(15,))
    # Labels identify supplied structures; the second fixture has a distinct orthorhombic metric.
    phases = {"P4/mmm": base, "Fmmm": base.apply_strain((0.01, -0.01, 0))}
    members = build_pressure_polymorph_ensemble(
        phases, [0, 10, 15, 100], policy=policy, biaxial_strains=(0, 0.1)
    )
    assert len(members) == 16 and {m.spec.structure_type for m in members} == set(phases)
    eos = mc.BirchMurnaghanEOS(base.volume, 140)
    for m in members:
        meta = m.material.metadata
        assert eos.pressure_gpa(meta["bm_volume_ang3"]) == pytest.approx(m.spec.pressure_gpa, abs=1e-10)
        assert m.requires_vc_relax == (meta["inplane_strain"] != 0 or m.spec.pressure_gpa >= 15)
        if m.spec.pressure_gpa >= 15:
            assert "transition" in meta["pressure_reason"]
        if m.spec.pressure_gpa == 100:
            assert "compression" in meta["pressure_reason"]
        if meta["inplane_strain"]:
            assert "anisotropy" in meta["pressure_reason"]
        np.testing.assert_allclose(
            phases[m.spec.polymorph_label].lattice @ np.diag(1 + np.array(m.spec.strain_tensor_diag)),
            m.material.lattice,
        )
    assert base.metadata["data_category"] == "published_experiment"
    (no_root,) = build_pressure_polymorph_ensemble({"P4/mmm": base}, [-1000], policy=policy)
    assert no_root.requires_vc_relax and no_root.material.metadata["bm_volume_ang3"] is None


def test_qe_decks_and_relaxed_dfpt_submission(tmp_path):
    base = srcuo2()
    policy = mc.PressurePhasePolicy(base.volume, 140, known_transition_pressures_gpa=(12,))
    (trial,) = build_pressure_polymorph_ensemble({"P4/mmm": base}, [12.5], policy=policy)
    (member,) = build_defect_supercell_ensemble(
        trial.material, [(1, 1, 1)], vacancy_counts=(1,), charge_states=(-1,), spin_states=(1,)
    )
    assert member.requires_vc_relax and member.spec.strain_tensor_diag == trial.spec.strain_tensor_diag
    pseudos = {s.species: f"{s.species}.UPF" for s in base.sites}
    paths = generate_qe_relax_bundle(
        member,
        tmp_path,
        pseudos,
        hubbard_u={"Cu-3d": 7},
        include_phonons=True,
        slurm=mc.SlurmConfig(job_name="s8", modules=()),
    )
    assert set(paths) == {"vc-relax", "scf", "relax", "ph", "slurm"}
    for calc in ("relax", "vc-relax", "scf"):
        text = paths[calc].read_text()
        assert f"calculation = '{calc}'" in text
        assert (
            "tot_charge = -1," in text
            and "tot_magnetization = 1," in text
            and "starting_magnetization" not in text
        )
        assert "HUBBARD (ortho-atomic)\n  U Cu-3d 7.0000" in text
        assert ("&CELL" in text) == (calc == "vc-relax")
        assert ("&IONS" in text) == (calc != "scf")
        assert ("press = 125.0000," in text) == (calc == "vc-relax")
        assert "nat = 3," in text and "ecutrho = 480.00" in text
    assert paths["ph"].read_text().splitlines()[1] == "&INPUTPH"
    assert "#SBATCH --job-name=s8" in paths["slurm"].read_text()
    # Exercise the generated script offline with a known final QE XML geometry.
    prefix = re.search(r"prefix = '([^']+)'", text).group(1)
    xml_dir = tmp_path / "tmp" / f"{prefix}.save"
    xml_dir.mkdir(parents=True)
    atoms = "".join(
        f'<atom name="{s.species}">0 0 {i + 1}</atom>' for i, s in enumerate(member.material.sites)
    )
    (xml_dir / "data-file-schema.xml").write_text(
        '<qes:espresso xmlns:qes="urn:qes"><output><atomic_structure nat="3"><cell>'
        "<a1>7 0 0</a1><a2>0 7 0</a2><a3>0 0 8</a3></cell>"
        f"<atomic_positions>{atoms}</atomic_positions></atomic_structure></output></qes:espresso>"
    )
    runner = tmp_path / "srun"
    runner.write_text('#!/bin/sh\necho "$@" >> ran\necho "bfgs converged in 3 steps"\n')
    runner.chmod(0o755)
    env = dict(
        os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], SLURM_SUBMIT_DIR=str(tmp_path)
    )
    subprocess.run(["bash", paths["slurm"]], check=True, cwd=tmp_path, env=env)
    assert (tmp_path / "ran").read_text().splitlines() == [
        "pw.x -in vc-relax.in",
        "pw.x -in relaxed-scf.in",
        "ph.x -in ph.in",
    ]
    final = (tmp_path / "relaxed-scf.in").read_text()
    assert "CELL_PARAMETERS bohr\n7 0 0\n0 7 0\n0 0 8" in final and "ATOMIC_POSITIONS bohr\nCu 0 0 1" in final
    assert "HUBBARD (ortho-atomic)" in final and "tot_charge = -1," in final
    (pristine,) = build_pressure_polymorph_ensemble({"P4/mmm": base}, [0], biaxial_strains=(0.01,))
    plain = generate_qe_relax_bundle(
        pristine, tmp_path / "pristine", pseudos, starting_magnetization={"Cu": 0.4}
    )
    assert set(plain) == {"scf", "vc-relax", "relax"}
    scf = plain["scf"].read_text()
    assert "starting_magnetization(1) = 0.4000" in scf and "tot_magnetization" not in scf
    assert "cell_dofree = 'epitaxial_ab'" in plain["vc-relax"].read_text()


def test_formation_energy_reservoir_signs_and_extrapolation():
    mu = mc.ChemicalPotentialBounds({"O": (-8, -5), "Sr": (-3, -1)})
    args = (-11.8, -12, {"O": 1, "Sr": -1}, mu)
    dft = evaluate_defect_formation_energy(
        *args,
        q=-2,
        e_vbm_ev=-0.3,
        ef_ev=0.7,
        image_distances_ang=[12, 4, 8],
        finite_size_energies_ev=1.2 + 2.4 / np.array([12, 4, 8]),
    )
    base = 0.2 * 13.605693122994 - 0.8
    assert dft["formation_energy_poor_ev"] == pytest.approx(base - 8 + 3)
    assert dft["formation_energy_rich_ev"] == pytest.approx(base - 5 + 1)
    assert dft["extrapolated_formation_energy_ev"] == pytest.approx(1.2)
    assert dft["slope_ev_ang"] == pytest.approx(2.4)
    assert dft["finite_size_error_ev"] == pytest.approx(0.2)
    assert evaluate_defect_formation_energy(*args)["finite_size_error_ev"] is None
    for lengths, energies in (([2], None), ([2, 2], [0.1, 0.2]), ([2, -3], [0, 1]), ([2, 3], [np.nan, 0])):
        with pytest.raises(ValueError):
            evaluate_defect_formation_energy(
                *args, image_distances_ang=lengths, finite_size_energies_ev=energies
            )
    with pytest.raises(ValueError, match="Missing.*Cu"):
        evaluate_defect_formation_energy(-2, -3, {"Cu": 1}, mu)


def test_qe_dopant_and_isotope_masses(tmp_path):
    (member,) = build_defect_supercell_ensemble(
        srcuo2(), [(1, 1, 1)], vacancy_counts=(), dopant_species={"Sr": "Ca"}, spin_states=(0,)
    )
    upfs = {s.species: f"{s.species}.UPF" for s in member.material.sites}
    natural = generate_qe_relax_bundle(member, tmp_path / "natural", upfs, include_phonons=True)
    isotope = generate_qe_relax_bundle(member, tmp_path / "isotope", upfs, atomic_masses={"Ca": 43.9555})
    for calculation in ("scf", "relax", "vc-relax"):
        assert re.search(r"Ca\s+40\.0780 Ca\.UPF", natural[calculation].read_text())
        assert re.search(r"Ca\s+43\.9555 Ca\.UPF", isotope[calculation].read_text())


def test_qe_antiferromagnetic_supercell_labels(tmp_path):
    (member,) = build_defect_supercell_ensemble(srcuo2(), [(2, 2, 1)], vacancy_counts=(0,))
    upfs = {s.species: f"{s.species}.UPF" for s in member.material.sites}
    cu = [s.label for s in member.material.sites if s.species == "Cu"]
    paths = generate_qe_relax_bundle(
        member,
        tmp_path,
        upfs,
        starting_magnetization={cu[0]: 0.5, cu[1]: -0.5},
        hubbard_u={"Cu-3d": 7, f"{cu[1]}-3d": 8},
    )
    text = paths["scf"].read_text()
    species = [
        line.split() for line in text.split("ATOMIC_SPECIES\n")[1].split("CELL_PARAMETERS")[0].splitlines()
    ]
    tags = [tag for tag, _, upf in species if upf == "Cu.UPF"]
    assert len(set(tags)) == 3 and all(len(tag) <= 3 for tag in tags)
    assert all(f"  U {tag}-3d {u:.4f}" in text for tag, u in zip(tags, (7, 8, 7)))
    assert text.count("  U ") == 3
    positions = text.split("ATOMIC_POSITIONS crystal\n")[1].split("K_POINTS")[0].splitlines()
    assert [row.split()[0] for row in positions if row.split()[0] in tags] == [*tags, tags[-1]]
    negative_type = next(i for i, item in enumerate(species, 1) if item[0] == tags[1])
    assert f"starting_magnetization({negative_type}) = -0.5000" in text


def test_enthalpy_magnetic_and_structural_switches_per_formula_unit():
    rows = [
        {"polymorph": "I4/mmm", "magnetic_order": "AFM", "energy_ev": -10, "volume_ang3": 72},
        {
            "polymorph": "Fmmm",
            "magnetic_order": "FM",
            "energy_ev": -19.8,
            "volume_ang3": 130,
            "n_formula_units": 2,
            "bm_volume_ang3": 134,
            "bm_energy_ev": -19.78,
        },
        {
            "polymorph": "Fmmm",
            "magnetic_order": "NM",
            "total_energy_ry": -19 / 13.605693122994,
            "volume_ang3": 128,
            "n_formula_units": 2,
            "bm_volume_ang3": 130,
        },
    ]
    evaluated = evaluate_pressure_enthalpy_and_magnetic_order({10: rows, 0: rows})
    p0, p10 = evaluated["by_pressure"][0], evaluated["by_pressure"][10]
    assert p0["ground_states"] == (("I4/mmm", "AFM"),)
    assert p10["ground_states"] == (("Fmmm", "FM"),)
    fm, nm = p10["states"][1:]
    assert fm["enthalpy_ev_per_fu"] == pytest.approx((-19.8 + 10 * 130 / 160.2176634) / 2)
    assert p0["states"][1]["delta_enthalpy_mev_per_fu"] == pytest.approx(100)
    assert fm["bm_volume_error_ang3"] == 4
    assert fm["bm_enthalpy_error_mev_per_fu"] == pytest.approx((0.02 + 40 / 160.2176634) * 500)
    assert nm["bm_enthalpy_error_mev_per_fu"] is None and nm["bm_pv_error_mev_per_fu"] > 0
    (transition,) = evaluated["transitions"]
    assert transition["magnetic_switch"] and transition["structural_switch"]
    assert (transition["from_pressure_gpa"], transition["to_pressure_gpa"]) == (0, 10)
    policy = mc.PressurePhasePolicy(72, 140, 4.2)
    (row,) = evaluate_pressure_enthalpy_and_magnetic_order(
        {5: [dict(rows[0], pressure_policy=policy, e0_ev=-10)]}
    )["by_pressure"][5]["states"]
    v = row["bm_volume_ang3"]
    f = ((72 / v) ** (2 / 3) - 1) / 2
    elastic_ev = 4.5 * 72 * 140 * f * f * (1 + 0.2 * f) / 160.2176634
    assert row["bm_enthalpy_error_mev_per_fu"] == pytest.approx(
        1000 * (elastic_ev + 5 * (v - 72) / 160.2176634)
    )
    with pytest.raises(ValueError, match="converged DFT"):
        evaluate_pressure_enthalpy_and_magnetic_order({5: [dict(rows[0], converged=False)]})


def test_archived_projected_modes_and_evidence_separation():
    archive = assess_archived_s2_phonons(S2)
    sr, la = archive["srcuo2"], archive["la3ni2o7"]
    assert sr.min_optical_phonon_cm1 == pytest.approx(145.5)
    assert la.min_optical_phonon_cm1 == pytest.approx(95.7961878821223)
    assert "c-axis" in la.notes
    for assessment in (sr, la):
        assert assessment.dynamical_stable and assessment.n_imaginary_optical == 0
        assert (
            assessment.thermodynamic_stable is None
            and assessment.evidence_level == "phonon_verified_dynamic_only"
        )
    modes = [-35, -0.8, 0.1, 0.5, 105, 222]
    checked = assess_phonon_stability(modes, hull_distance_ev_per_atom=0.015, hull_tolerance_ev_per_atom=0.02)
    assert checked.thermodynamic_stable and not checked.dynamical_stable
    assert checked.min_optical_phonon_cm1 == -35 and checked.n_imaginary_optical == 1
    assert checked.evidence_level == "dft_verified_stability"
    proxy = assess_phonon_stability(modes, hull_distance_ev_per_atom=0, data_category="synthetic")
    assert (
        proxy.evidence_level == "model_proxy_only"
        and proxy.thermodynamic_stable is proxy.dynamical_stable is None
    )
    model_hull = assess_phonon_stability(
        modes, hull_distance_ev_per_atom=0, hull_data_category="unverified_prediction"
    )
    assert (
        model_hull.evidence_level == "phonon_verified_dynamic_only"
        and model_hull.thermodynamic_stable is None
    )
    with pytest.raises(ValueError):
        assess_phonon_stability(
            {"data_category": "synthetic", "modes": [{"freq_cm1": 25}]}, data_category="dft_computed"
        )
    bands = np.array([[0, 0, 0, 20], [5, -9, 4, 21]])
    labels = np.array([[True, True, True, False]] * 2)
    assessed = assess_phonon_stability(bands, acoustic_mask=labels)
    assert (
        not assessed.dynamical_stable
        and assessed.n_imaginary_optical == 0
        and assessed.min_optical_phonon_cm1 == 20
    )

    unlabelled = assess_phonon_stability(bands)
    assert not unlabelled.dynamical_stable and unlabelled.min_optical_phonon_cm1 == 20
    assert "Γ only" in unlabelled.notes
    finite_q = assess_phonon_stability(bands[1:], gamma_index=None, hull_distance_ev_per_atom=0)
    assert finite_q.evidence_level == "dft_verified_stability" and not finite_q.dynamical_stable
    assert finite_q.n_imaginary_optical is None and finite_q.min_optical_phonon_cm1 is None
