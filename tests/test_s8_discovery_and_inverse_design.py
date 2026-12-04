"""Offline S8 grouped oxide transfer, inverse design and reproducible HPC jobs."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import pytest

import mattercu as mc
from mattercu.contracts.hashing import canonical_hash, code_tree_hash, file_hash
from mattercu.discovery import (
    ActiveDiscoveryLoop,
    ConstrainedInverseDesigner,
    build_discovery_job_manifest,
    build_reference_material_batch,
    compute_identifiability_diagnostics,
    evaluate_grouped_holdout,
    evaluate_native_observables,
)
from mattercu.discovery.stability import assess_phonon_stability
from mattercu.emulator.multi_fidelity import SplitLeakageError
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.structure.crystal import Material
from mattercu.workflows import TaskStore


ROOT = Path(__file__).resolve().parents[1]
MAGNON = "magnon_zone_boundary_mev"


@pytest.fixture(scope="module")
def batch():
    return build_reference_material_batch()


def split_for(batch, axis, held):
    groups = {r.group_label(axis) for r in batch}
    return mc.GroupedSplitSpec(axis, tuple(sorted(groups - {held})), (held,))


def test_microscopic_sources_and_exact_cell_evidence(batch):
    s2 = json.loads((ROOT / "benchmarks/results/abinitio_s2_closure_summary.json").read_text())
    la = json.loads((ROOT / "benchmarks/results/abinitio_la3ni2o7_phy_summary.json").read_text())
    assert len({r.member.member_id for r in batch}) == len(batch)
    assert all(r.epistemic_status == "theoretical_candidate" for r in batch)
    assert {r.group_label("composition") for r in batch} == {
        "SrCuO2",
        "Sr3LaCu4O8",
        "SrLa3Cu4O8",
        "NdNiO2",
        "La3Ni2O7",
        "Fe2O3",
    }
    for r in batch:
        assert r.member.composition_vector == {
            s.species: sum(a.species == s.species for a in r.material.sites) for s in r.material.sites
        }
        assert r.stability.member_id == r.member.member_id
        if r.member.pressure_gpa or r.material.metadata["inplane_strain"]:
            assert r.stability.dynamical_stable is None
        if r.group_label("composition") == "NdNiO2":
            assert set(s2["ndnio2_chpc_audit"]["audit_flags"]) <= set(r.audit_flags)
        if r.member.structure_type == "I4/mmm":
            assert r.material.metadata["native_model"]["u_ev"] == la["hp_x"]["u_ev"]
        if r.member.material_family == "altermagnet":
            assert r.member.structure_type == "R-3c" and r.observables["magnon_chiral_splitting_mev"] > 0
            assert "dd_peak_ev" not in r.observables
        assert replace(r, observables={MAGNON: -123456}).feature_vector == r.feature_vector
    sr = batch[0]
    assert sr.observables["J1_eff_mev"] == pytest.approx(s2["srcuo2"]["j1_u10p2581_mev"])
    assert sr.stability.evidence_level == "phonon_verified_dynamic_only"
    assert sr.stability.thermodynamic_stable is None


@pytest.mark.parametrize(
    ("axis", "held"),
    [
        ("material_family", "altermagnet"),
        ("structure_type", "I4/mmm"),
        ("pressure_regime", "high_pressure"),
        ("composition", "SrLa3Cu4O8"),
    ],
)
def test_grouped_holdout_metrics_before_fallback(batch, axis, held):
    split = split_for(batch, axis, held)
    report = evaluate_grouped_holdout(batch, split)
    train, holdout = set(report.train_ids), set(report.holdout_ids)
    assert train.isdisjoint(holdout) and len(train | holdout) == len(batch)
    assert holdout == {r.member.member_id for r in batch if r.group_label(axis) == held}
    for name, metrics in report.metrics.items():
        rows = [r["observables"][name] for r in report.predictions if name in r["observables"]]
        errors = [abs(row["mean"] - row["reference"]) for row in rows]
        covered = [row["interval_95"][0] <= row["reference"] <= row["interval_95"][1] for row in rows]
        assert metrics == pytest.approx(
            dict(n=len(rows), mae=np.mean(errors), empirical_coverage_95=np.mean(covered))
        )
    assert report.metrics["J1_eff_mev"]["n"] == len(holdout)


def test_relabelled_geometry_duplicate_id_and_group_leakage(batch):
    split = split_for(batch, "material_family", "cuprate")
    with pytest.raises(SplitLeakageError, match="overlap"):
        replace(split, train_groups=("cuprate",))
    sr = batch[0]
    with pytest.raises(SplitLeakageError, match="Duplicate"):
        evaluate_grouped_holdout(
            [*batch, replace(sr, member=replace(sr.member, material_family="nickelate"))], split
        )
    # An origin shift, a site permutation and new identifiers still describe the same periodic cell.
    alias = Material(sr.material.lattice, list(reversed(sr.material.sites)), "alias", sr.material.metadata)
    for site in alias.sites:
        site.frac_coords = (site.frac_coords + [0.1, 0.3, 0.6]) % 1
    alias_spec = replace(sr.member, member_id="renamed", material_family="nickelate")
    with pytest.raises(SplitLeakageError, match="Duplicate"):
        evaluate_grouped_holdout([*batch, replace(sr, member=alias_spec, material=alias)], split)
    with pytest.raises(ValueError, match="group"):
        evaluate_grouped_holdout(batch, replace(split, train_groups=("missing-family",)))


@pytest.mark.parametrize(
    "changes",
    [
        dict(evaluation_class="reproduction_or_calibration"),
        dict(used_target_observables=("an unrelated target technique",)),
    ],
)
def test_blind_provenance_on_training_holdout_and_member(batch, changes):
    split = split_for(batch, "material_family", "altermagnet")
    for i in (0, len(batch) - 1):
        r = batch[i]
        fitted = replace(r.provenance, **changes)
        for altered in (
            replace(r, provenance=fitted),
            replace(r, member=replace(r.member, provenance=fitted)),
        ):
            rows = [*batch[:i], altered, *batch[i + 1 :]]
            with pytest.raises(mc.ProvenanceViolationError):
                evaluate_grouped_holdout(rows, split)
    assert not evaluate_grouped_holdout(rows, split, claim_blind_transfer=False).claim_blind_transfer


def test_ood_reexecutes_native_solvers_and_keeps_frozen_labels_out_of_fit(batch, monkeypatch):
    split = split_for(batch, "structure_type", "I4/mmm")
    reference = next(r for r in batch if r.member.structure_type == "I4/mmm")
    actual = evaluate_native_observables(reference)
    calls = dict(ed=0, lswt=0)
    ed, lswt = NiOClusterRIXSModel._build_cluster, LSWTSolver.bogoliubov_modes

    def count_ed(self):
        calls["ed"] += 1
        return ed(self)

    def count_lswt(self, q):
        calls["lswt"] += 1
        return lswt(self, q)

    monkeypatch.setattr(NiOClusterRIXSModel, "_build_cluster", count_ed)
    monkeypatch.setattr(LSWTSolver, "bogoliubov_modes", count_lswt)
    report = evaluate_grouped_holdout(batch, split)
    n = len(report.holdout_ids)
    assert n > 0 and calls == dict(ed=n, lswt=n)
    assert all(f.triggered and f.metric_value > f.threshold for f in report.fallback_records)
    first = report.fallback_records[0]
    assert first.high_fidelity_value == pytest.approx(actual[MAGNON])
    assert first.abs_fallback_error == pytest.approx(abs(first.high_fidelity_value - first.surrogate_value))
    assert report.predictions[0]["observables"]["dd_peak_ev"]["high_fidelity_value"] == pytest.approx(
        actual["dd_peak_ev"]
    )
    assert any(
        f["ood_triggered"] and f["abs_holdout_error_mev"] > f["error_tolerance_mev"]
        for f in report.failure_cases
    )
    relabelled = [
        replace(r, observables=dict(r.observables, **{MAGNON: 99999.0}))
        if r.member.structure_type == "I4/mmm"
        else r
        for r in batch
    ]
    no_fallback = evaluate_grouped_holdout(relabelled, split, ood_threshold=1e8)
    assert not any(f.triggered for f in no_fallback.fallback_records)
    assert calls == dict(ed=n, lswt=n)
    assert [f.surrogate_value for f in report.fallback_records] == [
        f.surrogate_value for f in no_fallback.fallback_records
    ]
    assert no_fallback.metrics[MAGNON]["mae"] > 90000


def test_identifiability_rank_covariance_and_constraints(batch):
    full = compute_identifiability_diagnostics(np.diag([4.0, 2.0]))
    assert full.well_conditioned and full.condition_number == 2 and full.effective_rank == 2
    assert full.worst_parameter_uncertainty == pytest.approx(0.5)
    assert compute_identifiability_diagnostics(np.eye(2), np.diag([4, 9])).worst_parameter_uncertainty == 3
    assert not compute_identifiability_diagnostics(np.diag([1.0, 1e-6])).well_conditioned
    for j in (np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([[1.0, 0.0]]), np.zeros((4, 3))):
        diag = compute_identifiability_diagnostics(j)
        assert (
            not diag.well_conditioned
            and np.isinf(diag.condition_number)
            and diag.effective_rank < diag.total_parameters
        )
        assert diag.worst_parameter_uncertainty > 1e4
    with pytest.raises(ValueError, match="covariance"):
        compute_identifiability_diagnostics(np.eye(2), np.diag([-1, 2]))
    d = ConstrainedInverseDesigner()
    parent = batch[0]
    assert not d.assess_constraints(parent)["reasons"]
    assert ConstrainedInverseDesigner(require_verified_stability=True).assess_constraints(parent)["reasons"]
    collinear = d.design_at(parent, strain=0.005, ligand_scale=0.0)
    assert "Identifiability" in " ".join(d.assess_constraints(collinear)["reasons"])
    transition = d.design_at(
        parent,
        pressure_gpa=6,
        pressure_policy=replace(parent.pressure_policy, known_transition_pressures_gpa=(5,)),
    )
    assert "transition" in " ".join(d.assess_constraints(transition)["reasons"])
    unstable = assess_phonon_stability(
        [0, 0, 0, -35, 110], member_id=parent.member.member_id, hull_distance_ev_per_atom=0.3
    )
    reasons = d.assess_constraints(replace(parent, stability=unstable))["reasons"]
    assert "Thermodynamic" in " ".join(reasons) and "Dynamical" in " ".join(reasons)
    collision = Material(
        parent.material.lattice, parent.material.sites, parent.material.name, parent.material.metadata
    )
    collision.sites[1].frac_coords = collision.sites[0].frac_coords.copy()
    check = d.assess_constraints(replace(parent, material=collision))
    assert check["min_interatomic_distance_ang"] == 0 and "distance" in " ".join(check["reasons"])


def test_active_acquisition_native_recomputation_and_rejections(batch):
    calls = []

    def evaluator(r):
        assert r.observables == {}
        calls.append(r.member.member_id)
        return evaluate_native_observables(r)

    d = ConstrainedInverseDesigner(excitation_windows={"dd_peak_ev": (1.4, 2.3)}, max_surrogate_error_mev=100)
    initial = [
        r
        for r in batch
        if r.group_label("composition") in ("SrCuO2", "Sr3LaCu4O8") and r.member.pressure_gpa in (0, 12)
    ]
    pool = [
        r
        for r in batch
        if r.member.pressure_gpa == 4 and r.group_label("composition") in ("SrCuO2", "Sr3LaCu4O8", "NdNiO2")
    ]
    invalid = d.design_at(initial[0], pressure_gpa=65)
    pool += [
        invalid,
        d.design_at(
            initial[0],
            pressure_gpa=9,
            pressure_policy=replace(initial[0].pressure_policy, known_transition_pressures_gpa=(8,)),
        ),
        d.design_at(initial[0], strain=-0.005, ligand_scale=0.0),
        d.design_at(initial[0], strain=-0.005, ligand_scale=1.05),
    ]
    b = ActiveDiscoveryLoop(d, iterations=2, evaluator_fn=evaluator).run(initial, pool)
    assert isinstance(b, mc.ParetoRecommendationBundle) and b.top_candidates and b.alternative_candidates
    assert b.candidate_ids == tuple(r["candidate_id"] for r in b.top_candidates)
    assert len(b.acquisition_history) == 2
    for i, event in enumerate(b.acquisition_history):
        assert (
            event["training_count_before"] == len(initial) + i
            and event["training_count_after"] == len(initial) + i + 1
        )
    assert set(r["candidate_id"] for r in b.recomputation_plan) == {
        r["candidate_id"] for r in (*b.top_candidates, *b.alternative_candidates)
    }
    assert "dd_peak_ev_window_miss_ev" in b.objective_names
    for row in b.top_candidates:
        uid = row["candidate_id"]
        assert (
            row["epistemic_status"] == "theoretical_candidate"
            and row["verification"] == "Pareto native recomputation"
        )
        assert row["identifiability_diagnostics"]["well_conditioned"] and row["pareto_rank"] == 0
        truth = evaluate_native_observables(next(r for r in pool if r.member.member_id == uid))[MAGNON]
        assert row["high_fidelity_value"] == pytest.approx(truth)
        assert row["abs_surrogate_hf_discrepancy"] == pytest.approx(abs(truth - row["surrogate_prediction"]))
        assert calls.count(uid) >= 1 and len(row["uncertainty_interval_95"]) == 2
    reasons = " ".join(reason for row in b.rejected_or_failed_cases for reason in row["reasons"])
    assert "Identifiability" in reasons and "Fixed-B0" in reasons and "Magnetic stability" in reasons
    assert invalid.member.member_id not in calls
    assert "transition" in reasons
    assert not re.search(
        r"experimentally_discovered|superconduct|\bT_?c\b", json.dumps(asdict(b), allow_nan=False), re.I
    )


def test_manifest_hashes_array_replay_and_qe_decks(batch, tmp_path):
    parent = batch[0]
    flagged = ConstrainedInverseDesigner().design_at(parent, pressure_gpa=65)
    resources = mc.SlurmConfig(array="0-1", array_concurrency=1, cpus_per_task=3, mem_gb=7, modules=())
    pseudos = {s.species: s.species + ".UPF" for s in parent.material.sites}

    def build(root, order, **kwargs):
        return build_discovery_job_manifest(order, root, pseudopotentials=pseudos, slurm=resources, **kwargs)

    m = build(tmp_path, [parent, flagged])
    with pytest.raises(ValueError, match="array indices"):
        build_discovery_job_manifest([parent], tmp_path, slurm=replace(resources, array="0-2"))
    assert isinstance(m, mc.DiscoveryJobManifest)
    assert m.code_tree_hash == code_tree_hash() and m.input_hash == canonical_hash(m.input_manifest)
    assert m.domain_of_applicability["fixed_b0_restricted_members"] == (flagged.member.member_id,)
    assert build(tmp_path / "repeat", [flagged, parent]).input_hash == m.input_hash
    assert build(tmp_path / "other-seed", [parent, flagged], seed=2).task_keys != m.task_keys
    data = json.loads((tmp_path / "discovery_manifest.json").read_text())
    store = TaskStore(tmp_path / "tasks", schema=data["input_manifest"]["schema"], code_hash=m.code_tree_hash)
    native, qe = data["input_manifest"]["tasks"]
    assert data["task_keys"] == {t["member"]["member_id"]: store.key(t) for t in (native, qe)}
    script = tmp_path / "discovery_array.slurm"
    assert all(
        line in script.read_text()
        for line in ("#SBATCH --array=0-1%1", "#SBATCH --cpus-per-task=3", "#SBATCH --mem=7G")
    )
    assert qe["operation"] == "prepare_qe_inputs"
    qe_dir = tmp_path / qe["qe_directory"]
    assert {"vc-relax.in", "ph.in", "scf.in"} <= set(qe["qe_files_sha256"])
    assert all(file_hash(qe_dir / name) == checksum for name, checksum in qe["qe_files_sha256"].items())
    # Exercise the exact Slurm entry point and its idempotent TaskStore checkpoints on CPU.
    env = dict(
        os.environ,
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        SLURM_SUBMIT_DIR=str(tmp_path),
        SLURM_ARRAY_TASK_ID="0",
    )
    for _ in range(2):
        subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True)
    assert store.recover(native)[MAGNON] == pytest.approx(parent.observables[MAGNON])
    assert len(list((store.root / store.key(native)).glob("*.npz"))) == 1
    data["input_manifest"]["tasks"][0]["seed"] += 1
    (tmp_path / "discovery_manifest.json").write_text(json.dumps(data))
    bad = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert bad.returncode and "checksum mismatch" in bad.stderr


def test_fixture_cli_registry_and_laziness(tmp_path):
    start = perf_counter()
    summary = mc.run_discovery_fixture(out_dir=tmp_path)
    assert perf_counter() - start < 5
    assert json.loads((tmp_path / "discovery_summary.json").read_text()) == summary
    assert not (tmp_path / "discovery_manifest.json").exists()
    cli = Path(sys.executable).with_name("mattercu")
    command = [str(cli)] if cli.is_file() else [sys.executable, "-m", "mattercu.cli"]
    proc = subprocess.run(
        [*command, "discovery", "--fixture", "compact_oxide_s8", "--manifest", "--out-dir", str(tmp_path)],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "theoretical_candidate" in proc.stdout
    replay = json.loads((tmp_path / "discovery_summary.json").read_text())
    assert replay == summary
    manifest = json.loads((tmp_path / "discovery_manifest.json").read_text())
    assert manifest["input_hash"] == summary["manifest"]["input_hash"]
    assert manifest["recommendations"] == summary["recommendations"]
    assert len(summary["grouped_holdouts"]) == 4
    assert not re.search(
        r"experimentally_discovered|superconduct|\bT_?c\b", json.dumps(summary) + proc.stdout, re.I
    )
    from mattercu.platform.registry import default_registry, run_platform_doctor

    registry = default_registry()
    for category, name in (
        ("solver", "discovery_ensembles"),
        ("inference", "cross_material_validator"),
        ("inference", "constrained_inverse_design"),
    ):
        entry = registry.get(category, name)
        assert entry.status == "implemented" and entry.requires == ("numpy", "scipy")
    caps = run_platform_doctor()["capability_matrix"]
    assert all(
        caps[key] == "implemented"
        for key in (
            "s8_defect_pressure_ensembles",
            "s8_cross_material_grouped_ood",
            "s8_constrained_inverse_design",
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import mattercu
import mattercu.discovery
assert 'scipy' not in sys.modules and 'mattercu.discovery.cross_material' not in sys.modules
for name in ('ConstrainedInverseDesigner', 'ActiveDiscoveryLoop', 'GroupedHoldoutResult', 'run_discovery_fixture'):
    assert getattr(mattercu, name) is getattr(mattercu.discovery, name)
""",
        ],
        check=True,
    )


def test_native_failure_is_logged_and_next_pareto_front_is_verified(batch):
    def failed(r):
        assert not r.observables
        raise RuntimeError("local diagonalization failed")

    split = split_for(batch, "material_family", "altermagnet")
    validation = evaluate_grouped_holdout(batch, split, evaluator_fn=failed)
    assert all(f.triggered and f.high_fidelity_value is None for f in validation.fallback_records)
    assert all(
        row["epistemic_status"] == "failure_case" and "diagonalization" in row["reason"]
        for row in validation.failure_cases
    )

    parent = batch[0]
    designer = ConstrainedInverseDesigner(ood_threshold=1e6, max_surrogate_error_mev=1000)
    initial = [
        r for r in batch if r.group_label("composition") == "SrCuO2" and r.member.pressure_gpa in (0, 12)
    ]
    pool = [designer.design_at(parent, pressure_gpa=p) for p in (3, 5, 7)]
    ids = {r.member.member_id for r in pool}
    failures = []

    def evaluator(r):
        if r.member.member_id in ids and not failures:
            failures.append(r.member.member_id)
            return failed(r)
        return evaluate_native_observables(r)

    bundle = designer.recommend(initial, pool, evaluator_fn=evaluator)
    assert failures and bundle.candidate_ids and failures[0] not in bundle.candidate_ids
    assert [r["candidate_id"] for r in bundle.rejected_or_failed_cases] == failures
    assert all(r["verification"] == "Pareto native recomputation" for r in bundle.top_candidates)
    with pytest.raises(TypeError):
        bundle.top_candidates[0]["epistemic_status"] = "changed"


S8_ARCHIVE = "benchmarks/results/s8_materials_discovery_summary.json"
S8_SHA256 = "7c2b9ee675970bdf7aa33bab578facb506b38cb2a745321e3a5241094ff781db"


def _check_live_qe_archive(live):
    snapshot = live["qe_summary"]
    assert (
        live["qe_summary_file_sha256"] == "e849264021683f7ed2d04bf7f742183a600b2e12e9fa99ff63fa28a39ac9c67d"
    )
    assert (
        canonical_hash(snapshot)
        == live["qe_summary_content_hash"]
        == ("6f4e964fac7fdd7a258a10e9fc1c5b97fa04f5fabadc9ab0481f131cc4d8479b")
    )
    run = live["run"]
    assert (run["cluster"], run["node"], run["slurm_job_id"], run["qe_version"], run["cpu_mpi_ranks"]) == (
        "phy-gpus",
        "a6",
        493677,
        "7.6",
        32,
    )
    raw = snapshot["pressure_series"]
    defect_runs = snapshot["defect_series"]
    oxygen = defect_runs["o2_triplet_relax"]
    assert (oxygen["total_energy_ry"], oxygen["total_magnetization_bohr"]) == (-83.03801483, 2.0)
    outputs = [
        *raw,
        oxygen,
        *(
            sc[calculation]
            for sc in defect_runs.values()
            if "supercell" in sc
            for calculation in ("bulk_scf", "vo0_relaxed", "vo0_unrelaxed_scf")
        ),
    ]
    hashes = {row["out_sha256"] for row in outputs}
    assert len(outputs) == len(hashes) == 13 and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)

    pressure = live["pressure"]
    afm = {r["pressure_gpa"]: r for r in pressure["afm_cells"]}
    assert afm[10]["c_to_a_compression_ratio"] == pytest.approx(2.11146, abs=1e-5)
    assert afm[10]["bm_minus_qe_volume_ang3"] == pytest.approx(2.2182915)
    last = afm[20]
    assert last["scf_converged"] is True and last["bfgs_converged"] is False
    assert last["final_enthalpy_ry"] is None and last["total_energy_ry"] == -1113.48177432
    fm = [r for r in raw if r["magnetic_seed"] == "fm"]
    assert {r["pressure_gpa"] for r in fm} == {0, 10, 20}
    assert all(r["scf_converged"] is False and r["final_enthalpy_ry"] is None for r in fm)
    assert {r["tag"] for r in pressure["excluded_from_enthalpy"]} == {last["tag"], *(r["tag"] for r in fm)}
    teardown = pressure["teardown"]
    assert set(teardown["affected_tags"]) == {afm[0]["tag"], afm[10]["tag"]}
    assert all(
        r["returncode"] == 139 and r["bfgs_converged"] for r in raw if r["tag"] in teardown["affected_tags"]
    )
    assert "after Begin final coordinates and Final enthalpy" in teardown["note"]
    assert pressure["magnetic_ground_state"] == "undetermined"
    ranks = pressure["enthalpy_comparison"]["by_pressure"]
    assert set(ranks) == {"0.0", "10.0"} and all(len(v["states"]) == 1 for v in ranks.values())

    defects = live["oxygen_vacancies"]
    small, large = (defects["cells"][k] for k in ("2x1x1", "2x2x1"))
    assert small["magnetic_quench"] and not large["magnetic_quench"]
    assert (small["bulk_abs_mag_ub"], small["unrelaxed_abs_mag_ub"], small["relaxed_abs_mag_ub"]) == (
        1.65,
        0,
        0,
    )
    assert (large["bulk_abs_mag_ub"], large["unrelaxed_abs_mag_ub"], large["relaxed_abs_mag_ub"]) == (
        2.92,
        1.40,
        1.28,
    )
    mu_poor, mu_rich = defects["chemical_potentials"]["reservoirs"]["O"]
    assert mu_rich == pytest.approx(oxygen["total_energy_ry"] * defects["ry_to_ev"] / 2)
    for name, row in defects["cells"].items():
        sc = defect_runs["sc_" + name]
        for kind, calc in (("unrelaxed", "vo0_unrelaxed_scf"), ("relaxed", "vo0_relaxed")):
            difference = (sc[calc]["total_energy_ry"] - sc["bulk_scf"]["total_energy_ry"]) * defects[
                "ry_to_ev"
            ]
            assert row[kind + "_rich_ev"] == pytest.approx(difference + mu_rich)
            assert row[kind + "_poor_ev"] == pytest.approx(difference + mu_poor)
        assert row["relaxation_energy_ev"] == pytest.approx(row["relaxed_rich_ev"] - row["unrelaxed_rich_ev"])
    assert defects["relaxed_size_shift_ev"] == pytest.approx(
        large["relaxed_rich_ev"] - small["relaxed_rich_ev"]
    )
    assert defects["relaxed_size_shift_ev"] == pytest.approx(+0.149245746)
    assert small["min_image_ang"] == large["min_image_ang"] == 3.435
    assert defects["in_plane_1_over_L"]["extrapolated_formation_energy_ev"] == pytest.approx(2.06049045)
    assert defects["three_dimensional_dilute_limit_ev"] is None and defects["next_supercells"] == [
        "2x2x2",
        "3x3x2",
    ]


def _check_archived_holdouts(validation):
    controls = validation["anti_leakage_checks"]
    assert all(r["passed"] for r in controls.values())
    assert {r["exception"] for r in controls.values()} == {"SplitLeakageError", "ProvenanceViolationError"}
    expected = {
        "material_family": ("altermagnet", 6, 6, 6, 186.889691),
        "pressure_regime": ("high_pressure", 12, 10, 10, 104.370003),
        "composition": ("SrLa3Cu4O8", 6, 2, 6, 180.260870),
        "structure_type": ("I4/mmm", 6, 6, 6, 100.830396),
    }
    for axis, (held, n, covered, failed, mae) in expected.items():
        r = validation["splits"][axis]
        assert r["split"]["holdout_groups"] == [held] and held not in r["split"]["train_groups"]
        assert r["claim_blind_transfer"] and set(r["train_ids"]).isdisjoint(r["holdout_ids"])
        assert len(r["holdout_ids"]) == r["ood_count"] == n and len(r["train_ids"]) == 36 - n
        assert len(r["failure_cases"]) == failed
        assert all(
            f["ood_triggered"] and f["abs_holdout_error_mev"] > 15 and f["epistemic_status"] == "failure_case"
            for f in r["failure_cases"]
        )
        channels = [p["observables"][MAGNON] for p in r["predictions"]]
        pre = r["metrics"][MAGNON]
        assert pre["mae"] == pytest.approx(np.mean([abs(c["mean"] - c["reference"]) for c in channels]))
        assert pre["mae"] == pytest.approx(mae)
        in_interval = sum(c["interval_95"][0] <= c["reference"] <= c["interval_95"][1] for c in channels)
        assert in_interval == covered and pre["empirical_coverage_95"] == pytest.approx(covered / n)
        assert r["post_fallback_metrics"][MAGNON] == {"n": n, "mae": 0}
        for p, fb in zip(r["predictions"], r["fallback_records"], strict=True):
            assert (
                fb["candidate_id"] == p["candidate_id"]
                and fb["triggered"]
                and fb["metric_value"] > fb["threshold"]
            )
            assert "LSWTSolver" in fb["fallback_solver"]
            assert ("NiOClusterRIXSModel" in fb["fallback_solver"]) == (
                not p["candidate_id"].startswith("alpha-Fe2O3")
            )
            for c in p["observables"].values():
                assert c["post_fallback_abs_error_vs_reference"] == abs(
                    c["high_fidelity_value"] - c["reference"]
                )
                assert c["abs_fallback_error"] == pytest.approx(abs(c["high_fidelity_value"] - c["mean"]))


def _check_archived_recommendations(design, code_hash, tmp_path):
    manifest = design["manifest"]
    document = {f.name: manifest[f.name] for f in fields(mc.DiscoveryJobManifest)}
    encoded = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    assert sha256(encoded.encode()).hexdigest() == manifest["manifest_file_sha256"]
    assert document["recommendations"] == {k: design[k] for k in document["recommendations"]}
    inputs = manifest["input_manifest"]
    assert manifest["input_hash"] == canonical_hash(inputs)
    assert manifest["code_tree_hash"] == inputs["code_tree_hash"] == code_hash
    script = manifest["slurm_array_script"]
    assert "#SBATCH --array=0-6%4" in script and manifest["input_hash"] in script
    assert sha256(script.encode()).hexdigest() == manifest["slurm_array_script_sha256"]
    store = TaskStore(tmp_path, schema=inputs["schema"], code_hash=code_hash)
    assert manifest["task_keys"] == {t["member"]["member_id"]: store.key(t) for t in inputs["tasks"]}
    steps = design["acquisition_history"]
    assert [(s["training_count_before"], s["training_count_after"]) for s in steps] == [(8, 9), (9, 10)]
    workers = manifest["verified_array_tasks"]
    assert len(workers) == 3 and set(workers) == set(design["candidate_ids"])
    for r in design["top_candidates"]:
        uid = r["candidate_id"]
        assert r["epistemic_status"] == "theoretical_candidate" and r["pareto_rank"] == 0
        assert (
            r["verification"] == "Pareto native recomputation"
            and r["identifiability_diagnostics"]["well_conditioned"]
        )
        task = inputs["tasks"][workers[uid]["array_index"]]
        assert task["operation"] == "native_forward" and task["member"]["member_id"] == uid
        assert workers[uid]["task_key"] == store.key(task)
        assert workers[uid]["native_observables"] == pytest.approx(r["native_observables"], rel=0, abs=1e-9)
        assert workers[uid]["native_observables"][MAGNON] == pytest.approx(r["high_fidelity_value"])
        assert r["abs_surrogate_hf_discrepancy"] == pytest.approx(
            abs(r["high_fidelity_value"] - r["surrogate_prediction"])
        )
    alternatives = design["alternative_candidates"]
    assert alternatives and all(
        r["epistemic_status"] == "theoretical_candidate" and r["pareto_rank"] > 0 for r in alternatives
    )
    assert {r["candidate_id"] for r in design["recomputation_plan"]} == set(workers) | {
        r["candidate_id"] for r in alternatives
    }
    rejected = design["rejected_or_failed_cases"]
    assert {r["epistemic_status"] for r in rejected} == {"rejected_candidate", "failure_case"}
    assert set(workers).isdisjoint(r["candidate_id"] for r in rejected)
    reasons = " ".join(reason for r in rejected for reason in r["reasons"])
    assert all(
        s in reasons for s in ("Identifiability", "Magnetic stability", "transition", "Native discrepancy")
    )


def test_s8_archive_integrity_provenance_and_negative_results(tmp_path):
    def finite(token):
        n = float(token)
        assert math.isfinite(n), token
        return n

    raw = (ROOT / S8_ARCHIVE).read_bytes()
    assert sha256(raw).hexdigest() == S8_SHA256
    data = json.loads(raw, parse_float=finite, parse_constant=finite)
    ignored = subprocess.run(["git", "check-ignore", "--no-index", "--quiet", "--", S8_ARCHIVE], cwd=ROOT)
    assert ignored.returncode == 1
    meta = data["metadata"]
    assert (meta["schema_version"], meta["issue"], meta["seed"], meta["blas_threads"]) == (
        "mattercu.s8.materials_discovery.v1",
        17,
        1708,
        1,
    )
    assert meta["scope_guardrails"] == dict(
        experimental_discovery_claim="none (theoretical candidates only)",
        tc_prediction_claim="none",
        full_convex_hull_stability="not_evaluated",
    )
    assert meta["harness_hash"] == file_hash(ROOT / "benchmarks/run_s8_discovery_benchmark.py")
    package = ROOT / "src/mattercu"
    assert meta["code_hash"] == canonical_hash(
        {p.relative_to(package).as_posix(): file_hash(p) for p in package.rglob("*.py")}
    )
    for name, digest in meta["input_sha256"].items():
        assert file_hash(ROOT / name) == digest, name
    _check_live_qe_archive(data["live_qe_srcuo2_pressure_and_defects"])
    ensemble = data["ensembles_and_stability"]
    assert {k: v["members"] for k, v in ensemble["by_material"].items()} == dict(
        SrCuO2=6, SLCO=12, La3Ni2O7=6, NdNiO2=6, **{"alpha-Fe2O3": 6}
    )
    phase = ensemble["la3ni2o7_phase_guard"]
    assert phase["admissible"] is False and phase["requires_vc_relax"] and "transition" in phase["reason"]
    for key, minimum in (("srcuo2", 145.50), ("la3ni2o7", 95.80)):
        p = ensemble["s2_phonons"][key]
        assert (
            p["min_optical_phonon_cm1"] == pytest.approx(minimum, abs=0.005) and p["n_imaginary_optical"] == 0
        )
        assert p["evidence_level"] == "phonon_verified_dynamic_only" and p["thermodynamic_stable"] is None
    _check_archived_holdouts(data["cross_material_grouped_validation"])
    _check_archived_recommendations(
        data["constrained_inverse_design_and_manifest"], meta["code_hash"], tmp_path
    )
    v = data["local_verification"]
    assert v["command"].endswith(".venv/bin/python -m pytest -q")
    assert v["failed"] == 0 and v["elapsed_seconds"] > 0
    assert v["summary_line"].startswith(
        f"{v['passed']} passed, {v['skipped']} skipped, {v['warnings']} warnings in {v['elapsed_seconds']:.2f}s"
    )
