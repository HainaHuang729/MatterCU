"""SC-B pilot physics, five scientific gates and portable condition-level replay."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.spatial.transform import Rotation

import mattercu as mc
from mattercu.contracts.hashing import canonical_hash, file_hash
from mattercu.structure.crystal import Material

ROOT = Path(__file__).resolve().parents[1]
SR = "srcuo2_parent_0gpa"
ND = "ndnio2_parent_0gpa"
SLCO = "slco_x010_0gpa"
LA = "la3ni2o7_amam_0gpa"
HP = "la3ni2o7_fmmm_i4mmm_20gpa"
LCO = "la2cuo4_parent_0gpa"
FE = "alpha_fe2o3_control_0gpa"
EU = "eual4_cdw_control_0gpa"
STRAIN = "srcuo2_virtual_strain_m1pct"
AXES = {"numerical_discretization", "parameter", "physical_model", "experimental_sample"}


@pytest.fixture(scope="module")
def rows():
    return {r.condition_id: r for r in mc.pilot_condition_dataset()}


@pytest.fixture(scope="module")
def pilot(rows, tmp_path_factory):
    directory = tmp_path_factory.mktemp("fp1_raw")
    batch = mc.FingerprintFactory().run_batch(rows.values(), raw_artifact_dir=directory)
    return batch, directory


@pytest.fixture(scope="module")
def features(pilot):
    result = {}
    for record in pilot[0].records:
        result.setdefault(record.condition_id, {})[record.feature_id] = record
    return result


@pytest.mark.parametrize("uid", [SR, ND, LCO, LA, HP, FE, EU])
def test_l0_periodic_frame_invariance(rows, uid):
    factory = mc.FingerprintFactory()
    row = rows[uid]
    geom = [s.feature_id for s in factory.registry.values() if s.category == "crystal_structure"]
    ref = factory.compute_condition(row, geom, "L0")
    m = factory.load_structure(row)
    supercell = m.make_supercell((2, 2, 1))
    rot = Rotation.from_rotvec([0.93, -1.23, 0.37]).as_matrix()
    rng = np.random.default_rng(2026)
    for cell in (m, supercell):
        sites = list(cell.sites)
        rng.shuffle(sites)
        # Exercise a reconstructed cell without supercell identity metadata.
        rep = Material(cell.lattice @ rot, sites)
        results = factory.compute_condition(row, geom, "L0", material=rep)
        for old, new in zip(ref, results, strict=True):
            assert (old.feature_id, old.applicability_status) == (new.feature_id, new.applicability_status)
            if old.value is None:
                assert new.value is None and new.missing_reason
            else:
                assert abs(old.value - new.value) < 1e-12


def test_geometry_values_buckling_and_long_basal_repetition(rows, features):
    def v(k, i):
        return features[k][i].value

    for uid, a, d, n in [(SR, 3.927, 3.435, 4), (ND, 3.92, 3.281, 4), (LCO, 3.803, 13.153 / 2, 6)]:
        assert v(uid, "struct_a_plane_ang") == pytest.approx(a)
        assert v(uid, "struct_d_tm_o_ab_ang") == pytest.approx(a / 2)
        assert v(uid, "struct_d_interlayer_ang") == pytest.approx(d)
        assert v(uid, "struct_c_over_a") == pytest.approx(d / a)
        assert v(uid, "struct_tm_coord_num") == n
        assert v(uid, "struct_tm_o_tm_angle_deg") == pytest.approx(180.0)
    assert v(HP, "struct_a_plane_ang") == pytest.approx(3.833)
    assert v(HP, "struct_b_over_a") == pytest.approx(1.0, abs=1e-12)
    assert v(HP, "struct_c_over_a") == pytest.approx(20.510 / (4 * 3.833))
    assert v(HP, "struct_d_interlayer_ang") == pytest.approx(3.95843)
    assert v(HP, "struct_tm_coord_num") == v(FE, "struct_tm_coord_num") == 6
    assert v(EU, "struct_tm_coord_num") == 16
    assert v(STRAIN, "struct_a_plane_ang") == pytest.approx(0.99 * 3.927)
    assert 170 < v(HP, "struct_tm_o_tm_angle_deg") < 180
    for uid in (LA, "la4ni3o10_ambient_0gpa", "la4ni3o10_hp_69gpa"):
        assert features[uid]["struct_tm_coord_num"].applicability_status == "missing_upstream"
        assert "incomplete oxygen site list" in features[uid]["struct_d_apical_o_ang"].missing_reason

    factory = mc.FingerprintFactory()
    distorted = factory.load_structure(rows[SR])
    distorted.lattice[1] *= 1.04
    distorted.sites[2].frac_coords[2] += 0.04
    geo = {
        r.feature_id: r for r in factory.compute_condition(rows[SR], max_cost_level="L0", material=distorted)
    }
    assert 160 < geo["struct_tm_o_tm_angle_deg"].value < 180
    assert geo["struct_b_over_a"].value == pytest.approx(1.04)


@pytest.mark.parametrize(
    "uid,valence",
    [
        (SR, 2.0),
        (SLCO, 1.9),
        ("lsco_opt_x015_0gpa", 2.15),
        (ND, 1.0),
        ("nd08sr02nio2_film_0gpa", 1.2),
        ("pr08sr02nio2_film_0gpa", 1.2),
        (HP, 2.5),
        ("la4ni3o10_hp_69gpa", 8 / 3),
        (FE, 3.0),
    ],
)
def test_nominal_formula_not_cif_occupancies(features, uid, valence):
    assert features[uid]["comp_tm_formal_valence"].value == pytest.approx(valence)


def test_composition_statistics_and_unknown_formula(rows, features):
    weights = np.array([0.9, 0.1, 1, 2]) / 4
    en = np.array([0.95, 1.10, 1.90, 3.44])
    vals = features[SLCO]
    assert vals["comp_en_mean"].value == pytest.approx(weights @ en)
    assert vals["comp_en_std"].value == pytest.approx(np.sqrt(weights @ (en - weights @ en) ** 2))
    assert vals["comp_tm_o_ratio"].value == 0.5
    assert vals["comp_valence_e_mean"].value == pytest.approx(weights @ [2, 3, 11, 6])
    assert vals["comp_covalent_r_mean"].value == pytest.approx(weights @ [1.95, 2.07, 1.32, 0.66])
    factory = mc.FingerprintFactory()
    assert (
        factory.compute_condition(replace(rows[FE], formula="alpha-Fe2O3"), ["comp_tm_formal_valence"])[
            0
        ].value
        == 3.0
    )
    invalid = factory.compute_condition(replace(rows[SR], formula="Sr?CuO2"), ["comp_en_mean"])[0]
    assert invalid.applicability_status == "missing_upstream" and "stoichiometry" in invalid.missing_reason


def test_tier_isolation_and_feature_selection(rows, monkeypatch):
    from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
    from mattercu.spectroscopy.lswt import LSWTSolver
    from mattercu.sc._inputs import Inputs

    def forbidden(*args, **kwargs):
        pytest.fail("solver or archive accessed outside requested tier")

    monkeypatch.setattr(NiOClusterRIXSModel, "__init__", forbidden)
    monkeypatch.setattr(LSWTSolver, "solve", forbidden)
    factory = mc.FingerprintFactory()
    with monkeypatch.context() as patch:
        patch.setattr(Inputs, "report", forbidden)
        patch.setattr(Inputs, "wannier", property(forbidden))
        patch.setattr(Inputs, "tb2j", property(forbidden))
        b = factory.run_batch(rows.values(), max_cost_level="L0")
    assert all(factory.registry[r.feature_id].cost_level == "L0" for r in b.records if r.value is not None)
    assert len(b.records) == len(rows) * len(factory.registry)
    assert b.resource_accounting["wall_seconds_by_tier"]["L2"] == 0.0
    assert not b.resource_accounting["raw_artifacts"]
    assert all(
        r.value is None and r.missing_reason for r in b.records if r.applicability_status != "applicable"
    )
    for row in (rows[ND], rows[FE]):
        b = factory.run_batch([row], max_cost_level="L1")
        assert not b.resource_accounting["raw_artifacts"]
    sub = factory.compute_condition(rows[ND], ["dim_abs_t2_over_t1"])
    assert {r.feature_id for r in sub} == {"elec_t2_ev", "elec_t1_ev", "dim_abs_t2_over_t1"}
    assert sub[-1].value == pytest.approx(abs(0.095 / 0.37))
    sub = factory.compute_condition(rows[ND], ["dim_u_over_w"], "L0")
    assert all(r.value is None for r in sub)


def test_manifest_cif_reference_and_live_solver_dispatch(rows, monkeypatch):
    from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
    from mattercu.spectroscopy.lswt import LSWTSolver

    calls = Counter()
    solve, initialize = LSWTSolver.solve, NiOClusterRIXSModel.__init__

    def track_spin(self, *args, **kwargs):
        calls["spin"] += 1
        return solve(self, *args, **kwargs)

    def track_cluster(self, *args, **kwargs):
        calls["cluster"] += 1
        return initialize(self, *args, **kwargs)

    monkeypatch.setattr(LSWTSolver, "solve", track_spin)
    monkeypatch.setattr(NiOClusterRIXSModel, "__init__", track_cluster)
    factory = mc.FingerprintFactory()
    row = replace(rows[SR], structure_ref="cif_srcuo2")
    features = ["struct_tm_coord_num", "mag_zb_magnon_mev", "rixs_dd_peak_ev"]
    result = factory.compute_condition(row, features)
    assert calls == {"spin": 1, "cluster": 1}
    assert result == factory.compute_condition(rows[SR], features)
    factory.compute_condition(rows[FE], features)
    factory.compute_condition(rows[EU], features)
    assert calls == {"spin": 3, "cluster": 2}


def test_archived_values_and_proxies(features, rows):
    def record(uid, k):
        return features[uid][k]

    assert record(SR, "elec_u_lr_hp_ev").value == 10.2581
    assert record(SR, "mag_j1_mev").value == pytest.approx(174.2720578458688)
    assert record(SR, "elec_t1_ev").value is None  # S2 carries the parent onsite block only.
    assert record(STRAIN, "mag_j1_mev").value == pytest.approx(record(SR, "mag_j1_mev").value / 0.99**10)
    assert record(ND, "elec_t1_ev").value == -0.37 and record(ND, "elec_t2_ev").value == 0.095
    assert record(ND, "elec_u_lr_hp_ev").value is None
    assert record(ND, "mag_j1_mev").value == 30.0 and record(ND, "mag_j2_mev").value == -4.0
    assert record(ND, "elec_d_bandwidth_ev").value == pytest.approx(4.06)
    assert record(ND, "dim_j1_over_abs_t1").value == pytest.approx(30 / 370)
    assert record(HP, "elec_t_perp_ev").value == 0.00068  # dx2-y2, while J_perp uses dz2.
    assert record(HP, "mag_j_perp_mev").value == pytest.approx(4000 * 0.58724**2 / 9.4721)
    assert record(LCO, "mag_j1_mev").value == 138.3
    assert all(
        "Sr3LaCu4O8" in record(SLCO, k).provenance and "x=0.25" in record(SLCO, k).provenance
        for k in ("elec_t1_ev", "mag_j1_mev", "rixs_dd_peak_ev", "dim_j1_over_abs_t1")
    )
    assert "parent-cell proxy" in record("nd08sr02nio2_film_0gpa", "corr_ligand_hole_nl").provenance
    assert record(SR, "lat_gamma_min_optical_cm1").value == 145.5
    assert record(LA, "lat_gamma_min_optical_cm1").value == pytest.approx(95.80, abs=0.005)
    for uid in rows.keys() - {LA, SR}:
        assert record(uid, "lat_gamma_min_optical_cm1").applicability_status == "missing_upstream"
    for uid in ("prnio2_parent_0gpa", "smnio2_parent_0gpa", "la4ni3o10_hp_69gpa", LCO, EU):
        f = record(uid, "elec_t1_ev")
        assert (
            f.applicability_status == "missing_upstream"
            and "no bundled QE/Wannier90 Hamiltonian" in f.missing_reason
        )
        assert record(uid, "dim_u_over_w").applicability_status == "missing_upstream"
    altered = replace(rows[SR], pressure_gpa=6.0)
    assert mc.FingerprintFactory().compute_condition(altered, ["elec_u_lr_hp_ev"])[0].value is None


def test_missing_applicability_and_planned(features, rows):
    for uid, row in rows.items():
        f = features[uid]
        if row.parent_compound in ("SrCuO2", "NdNiO2", "PrNiO2", "SmNiO2", "alpha-Fe2O3", "EuAl4"):
            assert f["struct_d_apical_o_ang"].missing_reason == "structure has no apical oxygen coordination"
            assert f["struct_d_apical_o_ang"].applicability_status == "not_applicable"
        if row.n_layers != 2:
            for name in ("elec_t_perp_ev", "mag_j_perp_mev"):
                assert f[name].applicability_status == "not_applicable"
        if uid in (FE, EU):
            assert f["struct_d_interlayer_ang"].applicability_status == "not_applicable"
            assert all(
                v.applicability_status == "not_applicable"
                for k, v in f.items()
                if k.startswith(("corr_", "rixs_", "spec_xas_"))
            )
        for k in ("epc_lambda_ep", "epc_omega_log_k", "pair_chi_dwave_300k", "pair_lambda_leading_300k"):
            assert (
                f[k].value is None and f[k].applicability_status == "planned" and "SC3" in f[k].missing_reason
            )
    assert features[EU]["comp_tm_o_ratio"].applicability_status == "not_applicable"
    assert features[EU]["mag_zb_magnon_mev"].value is None
    assert features[FE]["mag_zb_magnon_mev"].value == pytest.approx(37.3409, abs=0.001)


def test_missing_or_corrupt_input_leaves_independent_features_available(tmp_path, rows):
    row = rows[SR]
    path = tmp_path / row.structure_ref
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / row.structure_ref).read_bytes() + b" ")
    result = {r.feature_id: r for r in mc.FingerprintFactory(root=tmp_path).compute_condition(row)}
    assert result["comp_en_mean"].value > 0
    assert "SHA-256 mismatch" in result["struct_a_plane_ang"].missing_reason
    assert result["mag_j1_mev"].applicability_status == "missing_upstream"
    assert result["elec_u_lr_hp_ev"].value is None and result["mag_zb_magnon_mev"].value is None
    assert result["rixs_dd_peak_ev"].value is None


@pytest.mark.parametrize("uid", [SR, SLCO, ND, LCO, LA, HP, STRAIN])
def test_real_spectral_observables_and_npz(uid, features, pilot):
    batch, directory = pilot
    f = features[uid]
    for name in (
        "mag_zb_magnon_mev",
        "mag_bandwidth_mev",
        "mag_lswt_norm_sqw_weight",
        "spec_ins_zb_kinematic_ratio",
    ):
        assert f[name].value > 0 and f[name].model_class == "LSWT_harmonic_1/S"
    path = directory / batch.resource_accounting["raw_artifacts"][uid]
    digest = sha256(path.read_bytes()).hexdigest()
    spectra = [r for k, r in f.items() if k.startswith(("rixs_", "spec_", "mag_zb", "mag_band", "mag_lswt"))]
    assert all(r.raw_artifact_sha256 == digest for r in spectra)
    n = f["corr_ligand_hole_nl"].value
    total = n + f["corr_metal_dhole_nd"].value
    assert total == pytest.approx(2 if uid in (LA, HP) else 1)
    assert f["corr_covalency_ratio"].value == pytest.approx(n / total)
    with np.load(path, allow_pickle=False) as raw:
        e, pi, sigma = (
            raw[k] for k in ("rixs_pole_loss_ev", "rixs_pi_pole_weight", "rixs_sigma_pole_weight")
        )
        dd = (0.15 <= e) & (e < 3)
        ct = (3 <= e) & (e <= 8)
        dd_area, ct_area = sum(pi[dd]), sum(pi[ct])
        frac = f["rixs_dd_weight_frac"].value
        assert frac == pytest.approx(dd_area / (dd_area + ct_area))
        assert 0 < f["rixs_ct_weight_frac"].value + frac <= 1.0
        assert f["rixs_dd_to_ct_weight_ratio"].value == pytest.approx(dd_area / ct_area)
        assert f["rixs_dd_first_moment_ev"].value == pytest.approx(e[dd] @ pi[dd] / dd_area)
        assert f["rixs_ct_onset_ev"].value == e[ct][pi[ct] >= 0.05 * pi[ct].max()][0]
        assert f["rixs_pol_dichroism_ratio"].value == pytest.approx(
            (dd_area - sum(sigma[dd])) / (dd_area + sum(sigma[dd]))
        )
        assert np.all(np.diff(raw["omega_ev"]) > 0)
        assert (
            raw["rixs_pi_intrinsic"].shape
            == raw["rixs_pi_broadened"].shape
            == raw["rixs_sigma_intrinsic"].shape
        )
        assert np.count_nonzero(raw["rixs_pi_broadened"]) > np.count_nonzero(raw["rixs_pi_intrinsic"])
        sigma_bins = raw["instrument_fwhm_ev"] / (np.sqrt(8 * np.log(2)) * np.diff(raw["omega_ev"])[0])
        radius = int(4 * sigma_bins + 0.5)
        kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma_bins) ** 2)
        expected = np.convolve(raw["rixs_pi_intrinsic"], kernel / kernel.sum(), mode="same")
        np.testing.assert_allclose(raw["rixs_pi_broadened"], expected, atol=1e-15)
        q, w = raw["lswt_q_rlu"], raw["lswt_energies_mev"]
        x_pos = np.argmin(np.linalg.norm(q - [0.5, 0, 0], axis=1))
        assert f["mag_zb_magnon_mev"].value == max(w[x_pos])
        assert f["mag_bandwidth_mev"].value == np.ptp(w)
        assert f["spec_ins_zb_kinematic_ratio"].value == pytest.approx(np.sqrt(1 - max(w[x_pos]) / 500))
        x, y = raw["xas_relative_ev"], raw["xas_pi"]
        assert f["spec_xas_l3_centroid_ev"].value == pytest.approx(trapezoid(x * y, x=x) / trapezoid(y, x=x))
        assert 0 < f["spec_xas_satellite_frac"].value < 1
        assert raw["edge_energy_ev"] == (853 if uid in (ND, LA, HP) else 931)


def test_counting_hashes_and_csv_roundtrip(pilot, tmp_path):
    batch, directory = pilot
    summary = batch.coverage_summary
    assert (
        summary["independent_parents"],
        summary["experimental_conditions"],
        summary["excluded_virtual_controls"],
    ) == (9, 15, 1)
    assert summary["total_records"] == 54 * 16
    assert Counter(r.applicability_status for r in batch.records) == Counter(summary["by_status"])
    assert sum(batch.missing_diagnostics["by_reason"].values()) == sum(r.value is None for r in batch.records)
    res = batch.resource_accounting
    assert res["reused_archived"] + res["computed_live"] == summary["by_status"]["applicable"]
    for tier, origins in res["origins_by_cost_level"].items():
        assert sum(origins.values()) == summary["by_cost_level"][tier]["applicable"]
    assert min(res["wall_seconds_by_tier"].values()) >= 0
    assert FE in res["raw_artifacts"] and EU not in res["raw_artifacts"]
    with np.load(directory / res["raw_artifacts"][FE]) as raw:
        assert not raw["rixs_pi_intrinsic"].size and raw["lswt_energies_mev"].size
    for r in batch.records:
        assert set(r.error_budget) == AXES
        assert (r.value is None) == bool(r.missing_reason)
    path = mc.export_feature_table_csv(batch, tmp_path / "tidy" / "features.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        exported = list(csv.DictReader(stream))
    for raw, r in zip(exported, batch.records, strict=True):
        val = raw["value"]
        raw["value"] = float(val) if val else None
        for k in ("raw_artifact_sha256", "missing_reason", "uncertainty"):
            raw[k] = raw[k] or None
        raw["error_budget"] = json.loads(raw["error_budget"])
        assert mc.FeatureRecord(**raw) == r  # includes canonical SHA-256 validation


def test_matched_accuracy_and_cross_archive_discrepancy():
    records = mc.run_matched_accuracy_benchmarks()
    assert len({r.domain for r in records}) == 5
    gates = {r.benchmark_id: r for r in records}
    for r in records:
        assert set(r.error_budget_breakdown) == AXES and r.caveats
        if r.status != "not_implemented_deferred":
            residual = max(abs(r.mattercu_value[k] - r.reference_value[k]) for k in r.reference_value)
            assert r.error_value == residual and r.status == (
                "passed" if residual <= r.tolerance else "failed"
            )
    assert gates["structure_invariance_gate"].error_value < 1e-11
    lswt = gates["magnetic_lswt_analytical_gate"]
    assert lswt.status == "passed" and lswt.error_value < 1e-9
    assert lswt.mattercu_value["square_bandwidth_meV"] == 276.0
    assert lswt.mattercu_value["bilayer_X_meV"] == pytest.approx(24.0)
    assert lswt.mattercu_value["bilayer_bandwidth_meV"] == pytest.approx(32.0)
    assert "ring" in lswt.caveats[0] and "Z_c" in lswt.caveats[0]
    electronic = gates["electronic_wannier_ndnio2_gate"]
    assert electronic.mattercu_value["t1_dx2-y2"] == -0.37
    assert electronic.reference_value["t1_dx2-y2"] == -0.370026
    assert electronic.tolerance == 1e-5 and electronic.error_value == pytest.approx(0.659167)
    assert electronic.status == "failed"  # independent frozen inputs actually disagree
    assert gates["electronic_wannier_same_input_control"].status == "passed"
    sr = gates["many_body_edrixs_srcuo2_gate"]
    assert sr.mattercu_value["dominant_dd_eV"] == pytest.approx(1.43692638)
    assert sr.status == "passed" and sr.reference_value["dominant_dd_eV"] == pytest.approx(1.44)
    assert "Eleven-WF" in sr.error_budget_breakdown["physical_model"]
    assert gates["many_body_ni2o11_archived_xas_check"].status == "passed"
    epc = gates["epc_and_pairing_deferred_gate"]
    assert (
        epc.status == "not_implemented_deferred"
        and epc.mattercu_value is epc.reference_value is epc.error_value is None
    )
    assert all(
        s in epc.reference_source for s in ("10.1038/s41524-022-00933-1", "Materials Cloud EPW", "#18 SC3")
    )
    assert records == mc.run_matched_accuracy_benchmarks()


def _env():
    return dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )


def _process(command, cwd, extra=None):
    return subprocess.run(
        command, cwd=cwd, env=_env() | (extra or {}), capture_output=True, text=True, check=True
    ).stdout


def test_array_replay_fresh_python_and_fenced_cache(rows, features, tmp_path):
    from mattercu.electronic.workflow import SlurmConfig
    from mattercu.workflows import TaskStore

    directory = tmp_path / "array in another directory"
    manifest = mc.build_fingerprint_slurm_manifest(
        [rows[SR], rows[HP]],
        directory,
        slurm_config=SlurmConfig(job_name="fingerprint", array_concurrency=1, modules=(), ntasks_per_node=1),
    )
    path = directory / "sc1_manifest.json"
    script = directory / "submit_sc1.sbatch"
    assert "#SBATCH --array=0-1%1" in script.read_text() and os.access(script, os.X_OK)
    payload = json.loads(path.read_bytes())
    assert payload == manifest and len(payload["code_tree_hash"]) == 64
    assert payload.pop("input_hash") == canonical_hash(payload)
    for index, uid in enumerate((SR, HP)):
        if index == 0:
            result = json.loads(
                _process([str(script)], tmp_path, {"SLURM_ARRAY_TASK_ID": "0", "PYTHON": sys.executable})
            )
        else:
            result = json.loads(
                _process(
                    [sys.executable, "-m", "mattercu.cli", "sc", "worker", str(path), str(index)], tmp_path
                )
            )
        expected = {name: record.record_sha256 for name, record in features[uid].items()}
        assert result["input_hash"] == manifest["tasks"][index]["input_hash"]
        assert result["condition_sha256"] == canonical_hash(result["feature_hashes"])
        assert [mc.FeatureRecord(**r).record_sha256 for r in result["records"]] == list(
            result["feature_hashes"].values()
        )
        single_thread = (
            os.environ.get("OPENBLAS_NUM_THREADS") == "1" and os.environ.get("OMP_NUM_THREADS") == "1"
        )
        if single_thread:
            assert result["feature_hashes"] == expected
        for r in result["records"]:
            rec = mc.FeatureRecord(**r)
            ref = features[uid][rec.feature_id]
            assert (rec.unit, rec.method, rec.model_class, rec.applicability_status, rec.missing_reason) == (
                ref.unit,
                ref.method,
                ref.model_class,
                ref.applicability_status,
                ref.missing_reason,
            )
            if ref.value is None:
                assert rec.value is None
            else:
                assert rec.value == pytest.approx(ref.value, rel=1e-11, abs=1e-11)
        assert (
            sha256((directory / "raw" / result["raw_artifact"]).read_bytes()).hexdigest()
            in result["raw_artifact"]
        )
        store = TaskStore(
            directory / "tasks", schema=manifest["schema"], code_hash=manifest["code_tree_hash"]
        )
        task = manifest["tasks"][index]
        inputs = dict(
            condition=task["condition"],
            max_cost_level="L3",
            catalog_version=task["catalog_version"],
            source_hashes=task["sources"],
            source_artifacts={k: str(ROOT / k) for k in task["sources"]},
        )
        persisted = store.recover(inputs)
        assert json.loads(persisted["features_json"].tobytes()) == result
        raw = directory / "raw" / result["raw_artifact"]
        raw.unlink()
        recovered = json.loads(
            _process([sys.executable, "-m", "mattercu.cli", "sc", "worker", str(path), str(index)], tmp_path)
        )
        assert recovered == result
        assert sha256(raw.read_bytes()).hexdigest() in raw.name
    with pytest.raises(ValueError, match="index"):
        mc.run_fingerprint_array_worker(path, -1)
    manifest["tasks"][0]["condition"]["pressure_gpa"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="input_hash"):
        mc.run_fingerprint_array_worker(path, 0)


def test_cli_audit_catalog_and_pilot(rows, tmp_path):
    cli = [sys.executable, "-m", "mattercu.cli", "sc"]
    audit = json.loads(_process(cli + ["audit", "--json"], tmp_path))
    assert len(audit["databases"]) == 8 and audit["source_verification"]["all_verified"]
    catalog = json.loads(_process(cli + ["catalog", "--json"], tmp_path))
    assert len(catalog["descriptors"]) == 54 and catalog["catalog_version"] == mc.CATALOG_VERSION
    selected = json.loads(_process(cli + ["catalog", "--json", "--cost", "L3"], tmp_path))
    assert {s["cost_level"] for s in selected["descriptors"]} == {"L3"}
    dest = tmp_path / "pilot"
    status = _process(cli + ["run-pilot", "--max-cost", "L1", "--out-dir", str(dest)], tmp_path)
    batch = json.loads((dest / "fingerprint_batch.json").read_bytes())
    assert "L1" in status and batch["coverage_summary"]["total_conditions"] == len(rows)
    assert all(r["value"] is None for r in batch["records"] if r["feature_id"] == "mag_zb_magnon_mev")
    assert (dest / "feature_table.csv").is_file() and (dest / "sc1_manifest.json").is_file()
    assert not list(dest.rglob("*-*.npz"))


def _check_archived_protocol(section, rows, manifests):
    sources = section["source_manifest_verification"]
    assert sources["total_manifests"] == len(manifests) == 30
    assert sources["all_verified"] and not sources["errors"]
    assert len(sources["verified_files"]) == 18 and len(sources["metadata_only"]) == 12
    assert sources == dict(total_manifests=30, **mc.verify_source_manifests(manifests, ROOT))
    assert section["pilot_conditions"] == [r.to_dict() for r in rows.values()]
    counts = section["condition_counts"]
    assert (
        counts["conditions"],
        counts["experimental_conditions"],
        counts["independent_experimental_parents"],
        counts["excluded_virtual_controls"],
    ) == (16, 15, 9, 1)
    assert counts["by_tc_status"] == {"measured_sc": 6, "no_sc_observed": 9, "unknown": 1}
    assert counts["by_material_family"] == Counter(r.material_family for r in rows.values())
    protocol = mc.build_frozen_split_protocol(rows.values())
    assert section["frozen_split_protocol"] == protocol.to_dict()
    assert protocol.content_hash() == "017d5dd9b45149465d4cdd1e6f8d5bf28cb4834575b0219acfdb734aa98a38b0"
    for split, size, ids in (
        ("discovery", 8, protocol.discovery_condition_ids),
        ("holdout", 7, protocol.holdout_condition_ids),
        ("excluded_virtual", 1, protocol.excluded_virtual_condition_ids),
    ):
        summary = section["split_counts"][split]
        assert summary["conditions"] == len(ids) == size
        assert summary["by_tc_status"] == Counter(rows[i].tc.tc_status for i in ids)
        assert summary["by_parent_compound"] == Counter(rows[i].parent_compound for i in ids)
    controls = section["negative_controls"]
    assert {k: v["exception"] for k, v in controls.items()} == dict(
        parent_overlap="SplitLeakageError",
        virtual_scan_in_experimental_holdout="SplitLeakageError",
        censored_tc_as_zero="ValueError",
        virtual_scan_with_measured_tc="ValueError",
        t_over_tc="ProvenanceViolationError",
        tc_normalized="ProvenanceViolationError",
    )
    assert all(v["rejected"] and v["reason"] for v in controls.values())
    assert controls["t_over_tc"]["normalization"] == "T/Tc"
    assert controls["tc_normalized"]["required_inputs"] == ["tc_normalized"]


def _check_archived_baselines(section, conditions):
    audit = section["external_database_audit_matrix"]
    assert len(audit) == 8 and audit == [e.to_dict() for e in mc.external_database_audit_matrix()]
    catalog = section["literature_baseline_catalog"]
    assert len(catalog) == 3 and catalog == list(mc.literature_baseline_catalog())
    assert all(e["classification"] == "non_original_literature_baseline" for e in catalog)
    evaluations = section["evaluated_baselines"]
    assert evaluations.keys() == conditions.keys()
    for uid, record in conditions.items():
        values, observed = record["key_observables"], evaluations[uid]
        t1, t2, u = (values[k] for k in ("elec_t1_ev", "elec_t2_ev", "elec_u_lr_hp_ev"))
        if t1 is not None and t2 is not None:
            assert observed["pavarini_prl_2001"] == dict(
                r=abs(t2) / (abs(t1) + 2 * abs(t2)),
                abs_t2_over_t1=abs(t2 / t1),
                d_apical_ang=values["struct_d_apical_o_ang"],
            )
        else:
            assert observed["pavarini_prl_2001"] is None
        imada = observed["imada_prx_2023"]
        assert imada == ({"u_over_abs_t1": u / abs(t1)} if u is not None and t1 is not None else None)
    assert evaluations[ND]["pavarini_prl_2001"]["r"] == pytest.approx(0.169642857)
    assert evaluations[LA]["imada_prx_2023"]["u_over_abs_t1"] == pytest.approx(21.372067)
    local = evaluations[SR]["kowalski_pnas_2021"]
    assert local["status"] == "local_cluster_proxy" and local["planar_p_sigma_orbitals"] == 4
    assert local["metrics"] == dict(
        delta_ct_ev=conditions[SR]["key_observables"]["rixs_ct_onset_ev"],
        oxygen_hole_np=local["b1g_ligand_holes"] / 4,
    )
    assert local["metrics"]["oxygen_hole_np"] == pytest.approx(0.0290631515)


def _check_archived_atlas(atlas, rows):
    registry = mc.default_fingerprint_registry()
    design, catalog = atlas["design_capacity_blueprint"], atlas["catalog_summary"]
    assert design == mc.DESIGN_CAPACITY_BLUEPRINT
    assert (
        len(design["category_counts"]) == 10
        and sum(design["category_counts"].values()) == design["total"] == 595
    )
    assert design["is_forced_training_dim"] is False
    assert catalog["total_descriptors"] == len(registry) == 54
    for axis in ("category", "cost_level", "status"):
        assert catalog["by_" + axis] == Counter(getattr(s, axis) for s in registry.values())
    planned = {"epc_lambda_ep", "epc_omega_log_k", "pair_chi_dwave_300k", "pair_lambda_leading_300k"}
    assert catalog["planned_descriptors"] == {k: registry[k].to_dict() for k in planned}
    assert all(registry[k].temperature_k == 300 for k in planned if k.startswith("pair_"))

    coverage = atlas["coverage_summary"]
    assert coverage["total_records"] == 864
    assert coverage["by_status"] == dict(
        applicable=439, missing_upstream=277, not_applicable=84, planned=64, unconverged=0
    )
    assert {t: c["missing_upstream"] for t, c in coverage["by_cost_level"].items()} == dict(
        L0=6, L1=155, L2=116, L3=0
    )
    assert coverage["by_cost_level"]["L3"]["planned"] == 64
    for tier, origins in atlas["origins_by_cost_level"].items():
        assert sum(origins.values()) == coverage["by_cost_level"][tier]["applicable"]
    assert all(t > 0 for t in atlas["recorded_pilot_wall_seconds"].values())
    assert atlas["recorded_pilot_wall_seconds"].keys() == coverage["by_cost_level"].keys()

    conditions, missing = atlas["conditions"], atlas["missing_diagnostics"]
    assert conditions.keys() == rows.keys()
    for uid, row in conditions.items():
        assert row["feature_hashes"].keys() == registry.keys()
        assert all(re.fullmatch("[0-9a-f]{64}", h) for h in row["feature_hashes"].values())
        assert row["condition_sha256"] == canonical_hash(row["feature_hashes"])
        assert {k for group in missing["by_condition"][uid]["planned"].values() for k in group} == planned
    oxygen = "incomplete oxygen site list in the bundled CIF, including missing outer apical positions"
    assert missing["by_reason"][oxygen] == 6
    for uid in (LA, "la4ni3o10_ambient_0gpa", "la4ni3o10_hp_69gpa"):
        assert missing["by_condition"][uid]["missing_upstream"][oxygen] == [
            "struct_d_apical_o_ang",
            "struct_tm_coord_num",
        ]
    no_wannier = (
        "no bundled QE/Wannier90 Hamiltonian for this condition in FP1 pilot (deferred to FP2 live HPC)"
    )
    for uid in ("prnio2_parent_0gpa", "smnio2_parent_0gpa", "la4ni3o10_hp_69gpa"):
        assert "elec_t1_ev" in missing["by_condition"][uid]["missing_upstream"][no_wannier]
    for uid, reason, feature in (
        (ND, "structure has no apical oxygen coordination", "struct_d_apical_o_ang"),
        (EU, "EuAl4 has no transition-metal oxide network", "struct_d_tm_o_ab_ang"),
        (FE, "Cu/Ni d9/d8 ligand-hole cluster and L3 edge do not apply to this control", "rixs_dd_peak_ev"),
    ):
        assert feature in missing["by_condition"][uid]["not_applicable"][reason]

    spectra = atlas["raw_artifact_sha256"]
    assert len(spectra) == 10 and FE in spectra and EU not in spectra
    assert sum(rows[i].material_family in ("cuprate", "nickelate") for i in spectra) == 9
    replay = atlas["slurm_array_replay"]
    assert replay["array_directive"] == "#SBATCH --array=0-2%1" and replay["raw_tampering_accepted"] == 0
    assert replay["verified_array_tasks"].keys() == {SR, ND, FE}
    for index, uid in enumerate((SR, ND, FE)):
        task = replay["verified_array_tasks"][uid]
        assert task["array_index"] == index
        assert task["condition_sha256"] == conditions[uid]["condition_sha256"]
        assert task["feature_hashes"] == conditions[uid]["feature_hashes"]
        assert task["recovered_raw_sha256"] == spectra[uid]
        control = task["raw_tamper_control"]
        assert control["rejected"] and control["exception"] == "ValueError"
        assert control["tampered_sha256"] != spectra[uid]


def _check_archived_gates(records):
    gates = {g["benchmark_id"]: mc.BenchmarkComparisonRecord(**g) for g in records}
    assert len(records) == len(gates) == 7 and len({g.domain for g in gates.values()}) == 5
    assert Counter(g.status for g in gates.values()) == dict(passed=5, failed=1, not_implemented_deferred=1)
    for gate in gates.values():
        assert gate.error_budget_breakdown.keys() == AXES and gate.caveats
        if gate.status != "not_implemented_deferred":
            assert gate.error_value == max(
                abs(v - gate.reference_value[k]) for k, v in gate.mattercu_value.items()
            )
            assert (gate.error_value <= gate.tolerance) == (gate.status == "passed")
    cross = gates["electronic_wannier_ndnio2_gate"]
    assert (
        cross.status == "failed" and cross.error_value == pytest.approx(0.659167) and cross.tolerance == 1e-5
    )
    same = gates["electronic_wannier_same_input_control"]
    assert same.status == "passed" and same.error_value == pytest.approx(4.44e-16, rel=0.001, abs=0)
    assert "-0.686673 eV" in gates["many_body_edrixs_srcuo2_gate"].error_budget_breakdown["physical_model"]
    readback = gates["many_body_ni2o11_archived_xas_check"]
    assert readback.error_value == 0 and "658008" in readback.error_budget_breakdown["physical_model"]
    assert "Full 32-rank" in readback.caveats[0]
    epc = gates["epc_and_pairing_deferred_gate"]
    assert epc.status == "not_implemented_deferred"
    assert epc.mattercu_value is epc.reference_value is epc.error_value is epc.tolerance is None


def test_sc0_sc1_archive_integrity_provenance_and_negative_results(rows, tmp_path):
    def finite(token):
        value = float(token)
        assert math.isfinite(value), token
        return value

    archive = Path("benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json")
    driver = ROOT / "benchmarks/run_sc0_sc1_atlas_benchmark.py"
    raw = (ROOT / archive).read_bytes()
    assert sha256(raw).hexdigest() == "9dc23ebde111c01c59a46a126d5947e6b366b0fa0cb11f6d3146bc9262200084"
    assert (
        subprocess.run(["git", "check-ignore", "--no-index", "--quiet", "--", archive], cwd=ROOT).returncode
        == 1
    )
    data = json.loads(raw, parse_float=finite, parse_constant=finite)
    meta = data["metadata"]
    assert (meta["schema_version"], meta["issues"], meta["seed"], meta["blas_threads"]) == (
        "mattercu.sc.atlas_fp0_fp1.v1",
        [18, 19],
        1901,
        1,
    )
    assert meta["scope_guardrails"] == dict(
        universal_tc_formula_claim="none",
        macroscopic_tc_prediction_claim="none",
        experimental_discovery_claim="none",
        epc_and_pairing_status="planned_deferred_to_SC3",
        pilot_scale_honesty="FP0+FP1 pilot only; does not claim superior coverage over mature external databases",
    )
    assert meta["library_versions"].keys() == {"python", "numpy", "scipy"}
    assert meta["harness_hash"] == file_hash(driver)
    sc_files = {
        f"src/mattercu/sc/{name}.py"
        for name in (
            "__init__",
            "_geometry",
            "_inputs",
            "_spectra",
            "audit",
            "benchmarks",
            "catalog",
            "dataset",
            "factory",
        )
    }
    assert meta["sc_source_sha256"].keys() == sc_files | {"src/mattercu/contracts/sc.py"}
    manifests = mc.default_source_manifests(ROOT)
    inputs = {m.local_path for m in manifests if m.access_mode.startswith("bundled_")}
    assert meta["input_sha256"].keys() == inputs | {
        "benchmarks/results/issue6_m1_ni2o11_edrixs_reproduction.json",
        "benchmarks/results/s4_microscopic_rixs_benchmark.json",
    }
    for field in ("sc_source_sha256", "input_sha256"):
        assert meta[field] == {p: file_hash(ROOT / p) for p in meta[field]}

    _check_archived_protocol(data["sc0_dataset_and_protocol"], rows, manifests)
    atlas = data["fp1_catalog_and_pilot_atlas"]
    _check_archived_baselines(data["fp0_external_database_audit_and_baselines"], atlas["conditions"])
    _check_archived_atlas(atlas, rows)
    _check_archived_gates(data["matched_accuracy_benchmarks"])
    verification = data["local_verification"]
    assert verification["command"].endswith(".venv/bin/python -m pytest -q")
    assert verification["failed"] == 0 and verification["elapsed_seconds"] > 0
    assert re.fullmatch("[0-9a-f]{64}", verification["transcript_sha256"])
    assert verification["summary_line"].startswith(
        f"{verification['passed']} passed, {verification['skipped']} skipped, {verification['warnings']} "
        f"warnings in {verification['elapsed_seconds']:.2f}s"
    )

    # Exporting the manifest also exposes the ten NPZs for independent hashing.
    output, output2, directory = tmp_path / "replay1.json", tmp_path / "replay2.json", tmp_path / "export"
    _process(
        [sys.executable, str(driver), "--output", str(output), "--manifest-dir", str(directory)], tmp_path
    )
    _process([sys.executable, str(driver), "--output", str(output2)], tmp_path)
    replayed_bytes = output.read_bytes()
    assert replayed_bytes == output2.read_bytes()
    replayed = json.loads(replayed_bytes, parse_float=finite, parse_constant=finite)
    replayed_atlas = replayed["fp1_catalog_and_pilot_atlas"]
    if (
        replayed["metadata"]["library_versions"] == meta["library_versions"]
        and replayed_atlas["recorded_batch_sha256"] == atlas["recorded_batch_sha256"]
    ):
        assert replayed_bytes == raw
    assert replayed["sc0_dataset_and_protocol"] == data["sc0_dataset_and_protocol"]
    for key in ("sc_source_sha256", "input_sha256", "scope_guardrails"):
        assert replayed["metadata"][key] == meta[key]
    for key in ("coverage_summary", "origins_by_cost_level", "missing_diagnostics"):
        assert replayed_atlas[key] == atlas[key]
    for uid, archived_cond in atlas["conditions"].items():
        replayed_obs = replayed_atlas["conditions"][uid]["key_observables"]
        for name, ref_val in archived_cond["key_observables"].items():
            got = replayed_obs[name]
            if ref_val is None:
                assert got is None
            else:
                assert got == pytest.approx(ref_val, rel=1e-10, abs=1e-10)
    for got_gate, ref_gate in zip(
        replayed["matched_accuracy_benchmarks"], data["matched_accuracy_benchmarks"], strict=True
    ):
        assert (got_gate["benchmark_id"], got_gate["status"]) == (
            ref_gate["benchmark_id"],
            ref_gate["status"],
        )
        if ref_gate["error_value"] is not None:
            assert got_gate["error_value"] == pytest.approx(ref_gate["error_value"], rel=1e-10, abs=1e-10)
    spectra = replayed_atlas["raw_artifact_sha256"]
    assert spectra.keys() == atlas["raw_artifact_sha256"].keys()
    npzs = list((directory / "raw").glob("*.npz"))
    assert {p.name for p in npzs} == {f"{uid}-{h}.npz" for uid, h in spectra.items()}
    assert all(p.stem.endswith(file_hash(p)) for p in npzs)
    replay = replayed_atlas["slurm_array_replay"]
    assert file_hash(directory / "submit_sc1.sbatch") == replay["sbatch_sha256"]
    manifest = json.loads((directory / "sc1_manifest.json").read_bytes())
    assert manifest.pop("input_hash") == canonical_hash(manifest)
    # Reconstruct the original manifest with live scientific inputs and its recorded code-dependent keys.
    manifest["code_tree_hash"] = replay["recorded_code_tree_hash"]
    for task, digest in zip(manifest["tasks"], replay["recorded_task_input_hashes"], strict=True):
        task["input_hash"] = digest
    assert canonical_hash(manifest) == replay["manifest_input_hash"]
