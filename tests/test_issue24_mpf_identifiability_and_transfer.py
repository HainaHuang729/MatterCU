"""Issue 24. Source parity, model/probe identifiability and genuinely grouped transfers."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mattercu.contracts.hashing import canonical_hash, file_hash
from mattercu.contracts.mpf import MPFStudyReport, NestedPhysicsLevelSpec
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.records import SplitLeakageError
from mattercu.mpf import (
    MPFForwardModel,
    PREDECLARED_ACCURACY_THRESHOLDS,
    analyze_identifiability,
    audit_source_data_directory,
    default_input_tiers,
    default_nested_hierarchy,
    enforce_tier_anti_leakage,
    fit_hierarchical_mpf_posterior,
    load_secno_ccby_dispersions,
    load_secno_ccby_rixs_fig1f,
    load_secno_ccby_xas,
    run_mpf_cross_experiment_study,
    secno_lineage_manifest,
    secno_specimen_catalog,
)
from mattercu.mpf.dataset import DOI, FILMS
from mattercu.mpf.evaluation import PROBE_DESIGN

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/benchmarks"


@pytest.fixture(scope="module")
def model():
    return MPFForwardModel(ROOT)


@pytest.fixture(scope="module")
def study():
    return run_mpf_cross_experiment_study(ROOT)


def test_layer_boundaries_and_genuinely_lazy_facades():
    pkg = ROOT / "src/mattercu"
    downward = {
        "mpf",
        "constants",
        "contracts",
        "structure",
        "electronic",
        "hamiltonian",
        "quantum",
        "correlated",
        "spectroscopy",
        "rixs",
        "inference",
        "uncertainty",
        "sc",
        "workflows",
    }
    for path in [pkg / "contracts/mpf.py", *(pkg / "mpf").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    assert path.parent.name == "mpf" and node.level == 1
                    continue
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [name.name for name in node.names]
            else:
                continue
            for module in modules:
                parts = module.split(".")
                if path.parent.name == "contracts":
                    assert parts[0] in sys.stdlib_module_names or module in {
                        "mattercu.constants",
                        "mattercu.contracts.hashing",
                        "mattercu.contracts.records",
                        "mattercu.contracts.prediction_config",
                    }
                elif parts[0] == "mattercu":
                    assert parts[1] in downward
                else:
                    assert parts[0] in sys.stdlib_module_names | {"numpy", "scipy"}
    code = """
import sys
import mattercu
assert 'mattercu.mpf' not in sys.modules
import mattercu.contracts as c
assert 'mattercu.contracts.mpf' not in sys.modules
assert 'mpf' in dir(mattercu) and 'MPFForwardModel' in mattercu.__all__
mpf=mattercu.mpf
assert 'mattercu.mpf.hierarchy' not in sys.modules and 'mattercu.mpf.evaluation' not in sys.modules
assert c.MPFStudyReport is mattercu.MPFStudyReport
assert mpf.secno_lineage_manifest is mattercu.secno_lineage_manifest
assert 'mattercu.quantum.cuprate_bath' not in sys.modules and 'scipy' not in sys.modules
assert mpf.MPFForwardModel is mattercu.MPFForwardModel
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_inventory_and_transcribed_observables(tmp_path):
    report = audit_source_data_directory(tmp_path / "absent")
    assert report["status"] == "external_source_data_not_mounted"
    assert report["bundled_csvs_verified"] and report["workbook_count"] == 25
    assert (
        report["doi"] == DOI
        and report["license"] == "CC BY 4.0"
        and report["full_detector_raw_data_public"] is False
    )
    assert set(report["prior_paper_citations"]) == {
        "Lu Science 2021",
        "Chow Nature 2025",
        "Ren Commun. Phys. 2023",
    }
    assert len(report["author_team_provenance"]) == 3
    books = {Path(r["path"]).stem: r for r in report["workbooks"]}
    assert set(books) == {
        *(f"Figure1{i}" for i in "acdefg"),
        *(f"Figure{f}{i}" for f in (2, 3) for i in "abcde"),
        *(f"Sfig{i}" for i in range(1, 10)),
    }
    for r in books.values():
        assert len(r["sha256"]) == 64 and r["size_bytes"] > 0
        assert r["row_count"] == sum(s["row_count"] for s in r["sheets"])
        assert all(0 < s["row_count"] <= s["worksheet_rows"] for s in r["sheets"])
    for name in (
        "secno_ccby_xas_fig1cd.csv",
        "secno_ccby_rixs_fig1f.csv",
        "secno_ccby_dispersions_fig3e.csv",
    ):
        path = BENCH / name
        assert file_hash(path) == report["bundled_csvs"][name]["sha256"]
        lines = path.read_text().splitlines()
        assert lines[:2] == (BENCH / "secno_op_fig2c.csv").read_text().splitlines()[:2]
        for line in lines[2:]:
            if not line.startswith("#"):
                break
            _, _, book, _, digest = line.split()
            assert books[Path(book).stem]["sha256"] == digest
    xas, rixs, poles = load_secno_ccby_xas(), load_secno_ccby_rixs_fig1f(), load_secno_ccby_dispersions()
    assert Counter(r["panel"] for r in xas) == {"Figure1c": 300, "Figure1d": 23}
    assert len(rixs) == 773 and rixs[0]["loss_ev"] == -0.199375 and rixs[-1]["loss_ev"] == 3.998375
    assert {(r["incident_energy_ev"], r["scattering_angle_deg"]) for r in rixs} == {(847.8, 150.0)}
    assert Counter(r["sheet"] for r in poles) == {
        s["name"]: s["row_count"] for s in books["Figure3e"]["sheets"]
    }
    assert Counter(r["specimen_id"] for r in poles) == dict(zip(FILMS, (26, 9, 16)))
    assert all(r["pole_error_mev"] > 0 for r in poles)


def test_mounted_workbook_hashes_and_exact_numeric_transcription():
    mount = os.environ.get("MATTERCU_SECNO_SOURCE_DATA")
    if not mount:
        pytest.skip("Set MATTERCU_SECNO_SOURCE_DATA to check the external workbooks")
    openpyxl = pytest.importorskip("openpyxl")
    base = Path(mount)
    report = audit_source_data_directory(base)
    assert report["status"] == "verified_mounted"
    xas, rixs, poles = load_secno_ccby_xas(), load_secno_ccby_rixs_fig1f(), load_secno_ccby_dispersions()
    for row in report["workbooks"]:
        path = base / row["path"]
        w = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            assert w.sheetnames == [s["name"] for s in row["sheets"]]
            for sheet, meta in zip(w, row["sheets"]):
                cells = [r for r in sheet.values if any(v is not None for v in r)]
                assert len(cells) == meta["row_count"]
                if path.stem in ("Figure1c", "Figure1d"):
                    out = [
                        (r["incident_energy_ev"], r["intensity_au"]) for r in xas if r["panel"] == path.stem
                    ]
                elif path.stem == "Figure1f":
                    out = [(r["loss_ev"], r["intensity_au"]) for r in rixs]
                elif path.stem == "Figure3e":
                    out = [
                        (r["h_rlu"], r["pole_mev"], r["pole_error_mev"])
                        for r in poles
                        if r["sheet"] == sheet.title
                    ]
                else:
                    continue
                np.testing.assert_array_equal(out, cells)
        finally:
            w.close()


def test_audit_detects_partial_mount_and_changed_csv(tmp_path):
    with pytest.raises(ValueError, match="Workbook inventory mismatch"):
        audit_source_data_directory(tmp_path)
    output = tmp_path / "data/benchmarks"
    shutil.copytree(BENCH, output)
    with (output / "secno_ccby_xas_fig1cd.csv").open("a") as stream:
        stream.write("0,0\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        audit_source_data_directory(root=tmp_path)


def test_specimen_conditions_lineage_and_independent_density():
    films = secno_specimen_catalog()
    op, od, ps = (films[k] for k in FILMS)
    assert [s.nominal_doping_p for s in (op, od, ps)] == [0.19, 0.31, 0.20]
    assert all(s.independent_carrier_density is None for s in films.values())
    assert (op.dft_background_charge, od.dft_background_charge, ps.dft_background_charge) == (
        0.36,
        None,
        None,
    )
    assert (op.temperature_k, ps.temperature_k, op.instrument_fwhm_mev, ps.instrument_fwhm_mev) == (
        30,
        16,
        67,
        46,
    )
    assert (op.thickness_nm, ps.thickness_nm, ps.scattering_angle_deg) == (6, 8, 154)
    assert films["Lu2021_NdNiO2"].lattice_c_ang == 3.31 and op.transport_tc_onset_k == 35
    for value, source in (
        (op.nominal_doping_p, None),
        (0.19, "nominal_doping"),
        (0.36, "dft_background_charge"),
    ):
        with pytest.raises(ProvenanceViolationError):
            replace(op, independent_carrier_density=value, carrier_density_source=source)
    independent = replace(
        op, independent_carrier_density=0.19, carrier_density_source="Independent Hall measurement, fixture"
    )
    assert independent.independent_carrier_density == 0.19
    rows = secno_lineage_manifest()
    assert {
        "Fig. 1a",
        *(f"Fig. 1{i}" for i in "cdefgh"),
        *(f"Fig. {f}{i}" for f in (2, 3) for i in "abcde"),
    } <= {r.panel_ref for r in rows.values()}
    assert rows["j1_OP_SECNO"].measurement_or_processing == "J1 = 47.1 +/- 4.7 meV"
    assert rows["j2_PSNO_OP"].measurement_or_processing == "J2 = -1.6 +/- 5.6 meV"
    assert rows["lu_bandwidth"].data_role == "reused_literature_point"
    assert rows["paper_zc"].data_role == rows["rare_earth_interpretation"].data_role == "model_assumption"
    assert rows["fig1h_rixs"].source_file == "Figure1/Figure1e.xlsx"
    assert "transport task" in rows["fig1a_transport"].measurement_or_processing


@pytest.mark.parametrize("i", range(3))
def test_strict_blind_tiers(i):
    tier = default_input_tiers()[i]
    for role in ("target_spectrum", "derived_fit_parameter"):
        with pytest.raises(ProvenanceViolationError):
            replace(tier, allowed_roles=(*tier.allowed_roles, role), forbidden_roles=())
    with pytest.raises(ValueError):
        replace(tier, is_blind_prediction=False)
    for obs in (
        "j1_OP_SECNO",
        "j2_PSNO_OP",
        "damping_OP_SECNO",
        "fig3e_OP_SECNO",
        "fig1f_rixs",
        "paper_zc",
        "empirical_scale",
    ):
        with pytest.raises(ProvenanceViolationError):
            enforce_tier_anti_leakage(tier, [obs], [], secno_lineage_manifest())


def test_train_and_validation_scan_groups_are_disjoint_even_for_reconstruction():
    a, b, c, d = default_input_tiers()
    rows = secno_lineage_manifest()
    for inp, held in (
        ("fig2a", "fig3e_OP_SECNO"),
        ("fig3b", "fig2c"),
        ("fig2b", "fig2e"),
        ("fig2e", "fig3e_PSNO_OP"),
        ("fig1e_rixs", "fig1h_rixs"),
        ("fig1c_xas", "fig1d_xas"),
        ("conditions_OP_SECNO", "conditions_OP_SECNO"),
    ):
        for tier in (c, d):
            with pytest.raises(SplitLeakageError):
                enforce_tier_anti_leakage(tier, [inp], [held], rows)
    enforce_tier_anti_leakage(c, ["fig1c_xas", "lu_bandwidth"], ["fig1f_rixs", "fig2c"], rows)
    for tier, obs in ((a, "lu_bandwidth"), (b, "fig1d_xas"), (c, "unknown")):
        with pytest.raises(ProvenanceViolationError):
            enforce_tier_anti_leakage(tier, [obs], [], rows)
    with pytest.raises(ValueError):
        replace(d, is_blind_prediction=True)


def test_level_contracts_are_deeply_frozen():
    h0, h1, h2, h3 = default_nested_hierarchy()
    assert h0.free_parameter_names == () and h0.computational_cost_weight == 1
    assert len(h3.free_parameter_names) == 11 and h3.free_parameter_names[:8] == h2.free_parameter_names
    with pytest.raises(ValueError, match="Double counting"):
        replace(h1, derived_parameter_names=(*h1.derived_parameter_names, "u_eff_ev"))
    for invalid in ((4.0, 3.0), (3.0, 3.0), (3.0, float("inf")), (float("nan"), 3.0)):
        with pytest.raises(ValueError):
            replace(h1, parameter_bounds={**h1.parameter_bounds, "u_eff_ev": invalid})
    with pytest.raises(TypeError):
        h1.parameter_bounds["t1_ev"] = (0.0, 1.0)
    with pytest.raises(FrozenInstanceError):
        h1.level_id = "H2"


def test_four_solver_channels_and_causal_orbital_self_energy(model, monkeypatch):
    from mattercu.quantum.cuprate_bath import CuO4BathRIXSModel
    from mattercu.spectroscopy.lswt import LSWTSolver

    calls = Counter()

    def trace(cls, name):
        original = getattr(cls, name)

        def traced(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(cls, name, traced)

    trace(CuO4BathRIXSModel, "compute_xas")
    trace(CuO4BathRIXSModel, "compute_rixs_2d")
    trace(LSWTSolver, "solve")
    op = secno_specimen_catalog()["OP_SECNO"]
    p = model.nominal_params("H3", op)
    p.update(sigma_dx2y2_shift_ev=0.20, sigma_dz2_shift_ev=-0.25, zc_scale=1.05)
    q = [[0.35, 0.0], [0.25, 0.25]]
    r = model.evaluate("H3", p, op, q_points=q)
    assert set(r) == {"xas_l3", "high_energy_rixs", "dispersion_fig3e", "waterfall_fig2c"}
    assert all(calls[k] > 0 for k in ("compute_xas", "compute_rixs_2d", "solve"))
    for key in ("xas_l3", "high_energy_rixs", "waterfall_fig2c"):
        assert np.min(r[key]["spectrum"]) >= 0 and np.max(r[key]["spectrum"]) == pytest.approx(1.0)
    high = r["high_energy_rixs"]
    assert 0 < high["dd_weight_frac"] + high["sub1ev_re_weight_frac"] <= 1
    assert 2.4 < high["ct_onset_ev"] < 6.0
    np.testing.assert_allclose(model.poles("H3", p, q), r["dispersion_fig3e"]["pole_mev"], rtol=1.0e-10)
    water = r["waterfall_fig2c"]
    narrow = model.evaluate(
        "H3", p, replace(op, instrument_fwhm_mev=46.0), q_points=q, channels=("waterfall_fig2c",)
    )["waterfall_fig2c"]
    assert np.all(np.max(narrow["intensity"], axis=1) > np.max(water["intensity"], axis=1))
    assert np.ptp(water["kh_weight"]) > 0 and water["instrument_fwhm_mev"] == 67
    local = model._local(*model._local_key("H3", p))
    np.testing.assert_equal(local.config.orbital_self_energy_ev, (-0.25, 0, 0, 0.2, 0))
    _, sigma = local.schur_effective_d_hamiltonian(0.4 + 0.1j)
    assert np.max(np.linalg.eigvalsh((sigma - sigma.conj().T) / (2j))) < 1.0e-10
    # Explicit auxiliary pole contribution in the dz2 orbital at two frequencies.
    for z in (0.3 + 0.1j, 0.6 + 0.2j):
        v = local._V_d_bath[:, -4:]
        actual = v @ np.linalg.solve(z * np.eye(4) - local._H_bath[-4:, -4:], v.conj().T)
        assert actual[0, 0] == pytest.approx(0.25**2 / (z - p["delta_ct_ev"]))
    with pytest.raises(ValueError, match="derived coordinates"):
        model.evaluate("H1", {"j1_mev": 47.1}, op)
    assert "transport_tc_onset_k" not in r


@pytest.mark.parametrize("x0,status", [(0.0, "two_sided"), (1.9, "upper_prior_bound")])
def test_svd_sobol_and_profile_likelihood_with_known_solution(x0, status):
    class LinearProbe:
        def parameters(self, level, p, s):
            return p

        def features(self, level, p, s, names):
            return np.array([p["x"]])

    spec = NestedPhysicsLevelSpec(
        "H1",
        "Analytic check",
        ("x", "unused"),
        (),
        (),
        {"x": (-2.0, 2.0), "unused": (-10.0, 10.0)},
        1.0,
        1.0,
        (),
        "Scalar Gaussian observation",
    )
    report = analyze_identifiability(
        LinearProbe(), spec, None, {"x": x0, "unused": 0.0}, {"observation": 0.25}
    )
    np.testing.assert_allclose(report.singular_values, [16.0, 0.0])
    assert report.effective_rank == 1 and report.condition_number is None
    assert report.null_space_directions[0]["dominant_components"] == {"unused": 1.0}
    assert 0.9 < report.sobol_st["x"] <= 1.0 and report.sobol_st["unused"] == 0
    np.testing.assert_allclose(
        report.profile_likelihood_95ci["x"],
        (x0 - 1.959964 * 0.25, min(2.0, x0 + 1.959964 * 0.25)),
        atol=0.0005,
    )
    assert report.profile_likelihood_95ci["unused"] == (-10.0, 10.0)
    assert report.shared_vs_specimen_vs_nuisance_diagnostics["profile_status"] == {
        "x": status,
        "unused": "flat",
    }


def test_signed_sloppy_combinations_and_practical_rank(study):
    for rep, count in zip(study.identifiability_reports, (0, 4, 8, 11)):
        assert (
            len(rep.parameter_names) == count and len(rep.null_space_directions) == count - rep.effective_rank
        )
        assert rep.effective_rank == rep.identifiable_parameter_count
        assert all(0 <= rep.sobol_s1[k] <= rep.sobol_st[k] <= 1 for k in rep.parameter_names)
        if count:
            assert 0 < rep.effective_rank < count and np.all(np.diff(rep.singular_values) <= 0)
            fisher = np.asarray(rep.shared_vs_specimen_vs_nuisance_diagnostics["fisher_information"])
            for direction in rep.null_space_directions:
                v = np.array([direction["coefficients"][k] for k in rep.parameter_names])
                assert np.linalg.norm(v) == pytest.approx(1.0)
                assert abs(v @ fisher @ v) <= rep.rank_threshold**2 + 1.0e-8
            np.testing.assert_allclose(np.diag(rep.posterior_correlation_matrix), 1.0)
            assert (
                rep.profile_likelihood_95ci["gamma_over_w0"]
                == study.levels[int(rep.level_id[1])].parameter_bounds["gamma_over_w0"]
            )


def test_hierarchical_shrinkage_nuisance_and_identical_specimen_control(study, model):
    h = study.hierarchical_posterior
    assert h["sigma_disc"] > 0 and set(h["specimen_deltas"]) == set(FILMS)
    assert all(abs(h["specimen_deltas"][k]) < abs(h["unpooled_deltas"][k]) for k in FILMS)
    assert 0 < h["theta_shared"]["nominal_doping_slope"] ** 2
    op = h["nuisance_parameters"]["OP_SECNO"]
    assert op["overall_scale"] > 0 and 0 < op["gamma_over_w0"] < 1.3 and len(op["linear_background"]) == 2
    assert op["fit_scan_count"] == 26 and h["nuisance_parameters"]["OD_SECNO"]["status"] == "prior_only"
    forced = fit_hierarchical_mpf_posterior(model=model, force_identical=True)
    assert set(forced["specimen_deltas"].values()) == {0.0}
    assert h["negative_control"]["pooled_log_rmse"] > h["negative_control"]["hierarchical_log_rmse"]
    assert forced["marginal_nll"] == pytest.approx(h["negative_control"]["forced_identical_marginal_nll"])


def test_nested_transfers_thresholds_and_pareto_dominance(study):
    assert (
        study.thresholds
        == dict(PREDECLARED_ACCURACY_THRESHOLDS)
        == dict(pole_mae_mev=12.0, dd_peak_abs_err_ev=0.12, linewidth_mae_mev=25.0, rel_intensity_cos=0.85)
    )
    assert len(study.transfer_results) == 52 and len(study.pareto_points) == 16
    assert study.tier_a_conclusion == "no_adequate_blind_model_found_under_tier_a"
    assert study.protocol["aac_issue"] == 23 and study.missing_channel_diagnostics["issue"] == 22
    assert "transport" in study.missing_channel_diagnostics and study.aac_priority_parameters
    tiers = {t.tier_id: t for t in study.tiers}
    for r in study.transfer_results:
        enforce_tier_anti_leakage(tiers[r.tier_id], r.input_obs_ids, r.held_out_obs_ids, study.lineage)
        assert r.provenance_class == "published_paper_data"
        assert np.isfinite(r.weighted_nll) and 0 <= r.empirical_95_coverage <= 1
        assert r.is_blind_prediction == (r.tier_id[0] != "D")
        if r.tier_id.startswith("A"):
            assert not r.meets_predeclared_thresholds
        if r.experiment_id.endswith("target_calibrated_reconstruction"):
            assert not r.is_blind_prediction and not r.held_out_groups
            assert set(r.scored_obs_ids) <= set(r.input_obs_ids)
        else:
            assert set(r.held_out_groups) == {
                study.lineage[k].correlated_scan_group for k in r.scored_obs_ids
            }
        if "leave_PSNO_out" in r.experiment_id:
            assert "rare_earth_substitution" in r.ood_flags and "fig3e_PSNO_OP" not in r.input_obs_ids
        if r.experiment_id.startswith("D_H2_leave_PSNO_out"):
            assert set(study.protocol["fold_fits"][r.experiment_id]["inner_group_pole_mae_mev"]) == {
                "0.5",
                "1.0",
                "2.0",
            }
    for lid, ab in study.probe_ablation.items():
        assert ab["A"]["rank"] == 0
        if lid != "H0":
            assert ab["B"]["rank"] == 1 and ab["B"]["pole_mae_mev"] < ab["A"]["pole_mae_mev"]
        if lid in ("H2", "H3"):
            assert ab["C"]["rank"] == 2 and ab["C"]["dd_peak_abs_err_ev"] < ab["B"]["dd_peak_abs_err_ev"]

    def costs(p):
        return np.array(
            [p.effective_rank, p.independent_measurement_cost, p.computational_cost, p.out_of_group_error]
        )

    for p in study.pareto_points:
        dominators = [
            q for q in study.pareto_points if np.all(costs(q) <= costs(p)) and np.any(costs(q) < costs(p))
        ]
        assert p.pareto_rank == 1 + max((q.pareto_rank for q in dominators), default=0)
    assert all(p.pareto_rank == 1 for p in study.pareto_frontier)
    wire = study.to_dict()
    assert MPFStudyReport(**json.loads(json.dumps(wire, allow_nan=False))).study_sha256 == study.study_sha256
    assert wire.pop("study_sha256") == canonical_hash(wire)
    with pytest.raises(ValueError, match="canonical content"):
        replace(study, seed=study.seed + 1)


def test_changing_held_out_poles_preserves_training_fits(study, monkeypatch):
    from mattercu.mpf import evaluation

    original = load_secno_ccby_dispersions()
    monkeypatch.setattr(
        evaluation,
        "load_secno_ccby_dispersions",
        lambda root: tuple(
            {**r, "pole_mev": 1.3 * r["pole_mev"]} if r["specimen_id"] == "PSNO_OP" else r for r in original
        ),
    )
    changed = run_mpf_cross_experiment_study(ROOT)
    other = {r.experiment_id: r for r in changed.transfer_results}
    for r in study.transfer_results:
        rid = r.experiment_id
        if r.is_blind_prediction or rid.endswith("leave_PSNO_out"):
            assert changed.protocol["fold_fits"][rid] == study.protocol["fold_fits"][rid]
        if rid.endswith("leave_PSNO_out"):
            assert other[rid].weighted_nll != r.weighted_nll
        elif r.is_blind_prediction:
            assert other[rid].report_sha256 == r.report_sha256


def test_mpf_cli_json_output_and_seed_replay(study):
    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "mattercu.cli", "mpf", *args], capture_output=True, text=True, check=True
        ).stdout

    assert json.loads(cli("audit", "--json"))["workbook_count"] == 25
    assert "bundled CSV" in cli("audit")
    report = json.loads(cli("identifiability", "--level", "H2", "--json"))
    assert report == study.identifiability_reports[2].to_dict() and report["probe_configuration"] == list(
        PROBE_DESIGN
    )
    full = json.loads(cli("evaluate", "--json"))
    assert full["study_sha256"] == study.study_sha256


def test_spin_flip_weight_is_invariant_to_the_doublet_basis():
    from mattercu.contracts.geometry import RIXSGeometry
    from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
    from mattercu.rixs.secno_closure import _spin_flip_weight

    model = CuO4BathRIXSModel(config=CuO4BathConfig(n_bath_per_orbital=2, zeeman_splitting_ev=0.0))
    geom = RIXSGeometry(model.edge_energy_ev, 150, 118.3)
    assert model.evals_init_ev[1] < 1e-12
    weight = _spin_flip_weight(model, geom)
    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    model.evecs_init[:, :2] = model.evecs_init[:, :2] @ rotation
    model._D_eig[:, :, :2] = model._D_eig[:, :, :2] @ rotation
    assert weight > 0
    assert _spin_flip_weight(model, geom) == pytest.approx(weight, rel=1e-10, abs=1e-15)


def _check_archived_closure(closure):
    exchange = closure["exchange_closure"]
    a, b, c = (exchange[name] for name in ("mode_a", "mode_b", "mode_c"))
    assert a["target_fit_count"] == 0 and a["parent_t2_transferred"] is True
    assert [a["j1_eff_mev"], a["j2_eff_mev"], a["j_ring_mev"]] == pytest.approx(
        [138.445, 7.089, 22.340], abs=0.0005
    )
    assert exchange["anchor_reference"]["energy_mev"] == [127.1, 109.1]
    assert [row["measured_anchor_mae_mev"] for row in (a, b, c)] == pytest.approx(
        [184.009, 67.569, 5.067], abs=0.0005
    )
    assert b["epistemic_status"] == "independent_literature_prior" and c["target_fit_count"] == 2
    charged, fm = (exchange["audit"][key] for key in ("charged_surrogate", "fm_instability"))
    assert [charged["tot_charge"], charged["jc_mev"], fm["u_dfpt_ev"], fm["j1_mev"]] == pytest.approx(
        [0.36, -80.5852, 9.3775, -194.9302], abs=1e-10
    )

    ablation = closure["dd_ct_ablation"]
    full, ed = (ablation["mode_a"][key] for key in ("ni_plus_o_plus_r", "correlated_self_energy"))
    assert full["ground_state"]["n_rare_earth_holes"] == pytest.approx(0.00128348, abs=1e-8)
    assert full["low_energy_peaks_ev"] == ed["low_energy_peaks_ev"] == []
    assert [ablation["reference_peak_ev"], full["peak_ev"], ed["peak_ev"], ed["peak_residual_ev"]] == (
        pytest.approx([1.10, 1.588, 1.414, 0.314], abs=1e-10)
    )
    assert all(row["epistemic_status"] == "zero_target_fit_ab_initio" for row in ablation["mode_a"].values())
    calibrated = ablation["mode_c"]["scaling_and_ct"]
    assert (calibrated["global_scale"], calibrated["peak_ev"], calibrated["epistemic_status"]) == (
        0.71,
        1.120,
        "target_calibrated_not_blind",
    )

    water = closure["dynamical_waterfalls"]
    assert water["scoring"]["window_mev"] == [25, 340] and water["scoring"]["conditional_holdout_count"] == 24
    assert water["loss_grid"] == dict(start_ev=-0.2, stop_ev=0.9, count=2201, step_ev=0.0005)
    expected = {
        "resolution_only_lswt": (0.2805, 0.2369, 19.1900),
        "causal_dho_mode_a": (0.6793, 0.6030, 7.5877),
        "legacy_gaussian_95mev": (0.9016, 0.9101, 7.5047),
        "causal_dho_mode_c": (0.9420, 0.9601, 7.2552),
    }
    assert water["models"].keys() == expected.keys()
    for key, values in expected.items():
        model = water["models"][key]
        assert len(model["scans"]) == 26 and sum(row["conditional_holdout"] for row in model["scans"]) == 24
        assert [model["holdout_cosine"]["h0"], model["holdout_cosine"]["hh"], model["weighted_nll"]] == (
            pytest.approx(values, abs=0.00005)
        )
    assert closure["negative_controls"] == {
        "mode_a_empirical_scale": dict(
            rejected=True,
            exception="ProvenanceViolationError",
            reason="Strict Mode A forbids target-calibrated global empirical scaling.",
        )
    }


def _check_archived_mpf(study):
    manifest = json.loads((BENCH / "yan2026_secno_moesm3_manifest.json").read_bytes())
    assert study["source_manifest"] == dict(manifest, workbook_count=25, bundled_csvs_verified=True)
    assert (
        len({r["path"] for r in manifest["workbooks"]})
        == len({r["sha256"] for r in manifest["workbooks"]})
        == 25
    )
    assert manifest["full_detector_raw_data_public"] is False and manifest["license"] == "CC BY 4.0"
    assert study["protocol"]["source_csv_hashes"] == {
        name: file_hash(BENCH / name) for name in manifest["bundled_csvs"]
    }
    assert study["seed"] == 2401 and study["thresholds"] == dict(PREDECLARED_ACCURACY_THRESHOLDS) == dict(
        pole_mae_mev=12.0, dd_peak_abs_err_ev=0.12, linewidth_mae_mev=25.0, rel_intensity_cos=0.85
    )
    assert study["tier_a_conclusion"] == "no_adequate_blind_model_found_under_tier_a"
    assert [
        (r["level_id"], r["effective_rank"], len(r["parameter_names"]))
        for r in study["identifiability_reports"]
    ] == [("H0", 0, 0), ("H1", 1, 4), ("H2", 2, 8), ("H3", 2, 11)]
    ranks = {p["model_id"]: p["pareto_rank"] for p in study["pareto_points"]}
    assert len(study["pareto_points"]) == len(ranks) == 16
    assert [[ranks[f"{tier}_H{i}"] for tier in "ABCD"] for i in range(4)] == [
        [1, 2, 1, 2],
        [2, 3, 3, 1],
        [3, 4, 3, 1],
        [2, 3, 3, 1],
    ]
    assert all(p["is_adequate"] is False for p in study["pareto_points"])
    transfers = study["transfer_results"]
    assert len(transfers) == len({r["experiment_id"] for r in transfers}) == 52
    assert sum(r["is_blind_prediction"] for r in transfers) == 36
    for row in transfers:
        assert row["is_blind_prediction"] is (row["tier_id"][0] != "D")
        assert row["meets_predeclared_thresholds"] is False
    assert study["negative_controls"] == {
        "correlated_scan_overlap": dict(
            rejected=True,
            exception="SplitLeakageError",
            reason="Fit and held-out observations overlap: ['OP_SECNO_momentum']",
        ),
        "tier_a_fitted_exchange": dict(
            rejected=True,
            exception="ProvenanceViolationError",
            reason="j1_OP_SECNO (derived_fit_parameter) is inadmissible in A_ab_initio_only",
        ),
    }


def _mpf_metrics(study):
    # Validate both layers of numerical content hashes against their own payload on each stack.
    wire = {k: v for k, v in study.items() if k not in ("source_manifest", "negative_controls")}
    digest = wire.pop("study_sha256")
    assert MPFStudyReport(**wire).study_sha256 == digest
    wire["transfer_results"] = [
        {k: v for k, v in report.items() if k != "report_sha256"} for report in wire["transfer_results"]
    ]
    return wire


def _assert_metric_parity(actual, expected, path):
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_metric_parity(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (got, ref) in enumerate(zip(actual, expected, strict=True)):
            _assert_metric_parity(got, ref, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-10), path
    else:
        assert actual == expected, path


def test_issue22_24_archive_integrity_provenance_and_negative_results(tmp_path):
    def finite(token):
        value = float(token)
        assert math.isfinite(value), token
        return value

    archive = Path("benchmarks/results/issue22_24_secno_mpf_summary.json")
    driver = ROOT / "benchmarks/run_issue22_24_secno_mpf_benchmark.py"
    raw = (ROOT / archive).read_bytes()
    assert len(raw) < 500_000
    assert sha256(raw).hexdigest() == "3ca0a2a1ba0957b56d2ca75e0f06228124819ab7dec86a843932573ab7defe4e"
    assert (
        subprocess.run(["git", "check-ignore", "--no-index", "--quiet", "--", archive], cwd=ROOT).returncode
        == 1
    )
    data = json.loads(raw, parse_float=finite, parse_constant=finite)
    meta = data["metadata"]
    assert (meta["schema_version"], meta["issues"], meta["seed"], meta["blas_threads"]) == (
        "mattercu.issue22_24.secno_mpf.v1",
        [22, 24],
        2401,
        1,
    )
    assert meta["library_versions"].keys() == {"python", "numpy", "scipy"}
    assert meta["harness_hash"] == file_hash(driver)
    assert meta["scope_guardrails"] == dict(
        universal_minimal_model_claim="none",
        blind_tier_a_reproduction_claim="none (no_adequate_blind_model_found_under_tier_a)",
        transport_tc_prediction_claim="none (separate task)",
        full_detector_raw_data_public=False,
        missing_channels_and_inputs="full 5x5 Ni-Sm hopping matrix, d8R charge sectors, "
        "and cRPA/DMFT self-consistent screening deferred to #23 AAC",
    )
    sources = {
        "src/mattercu/quantum/cuprate_bath.py",
        "src/mattercu/rixs/secno_closure.py",
        "src/mattercu/contracts/mpf.py",
        *(
            f"src/mattercu/mpf/{name}.py"
            for name in ("__init__", "dataset", "evaluation", "hierarchy", "identifiability")
        ),
    }
    inputs = {
        *(
            f"data/benchmarks/{name}"
            for name in (
                "secno_ccby_dispersions_fig3e.csv",
                "secno_ccby_rixs_fig1f.csv",
                "secno_ccby_xas_fig1cd.csv",
                "secno_op_fig2c.csv",
                "secno_op_scan_conditions.csv",
                "yan2026_secno_moesm3_manifest.json",
            )
        ),
        *(
            f"benchmarks/results/{name}"
            for name in (
                "abinitio_smnio2_phy_summary.json",
                "abinitio_secno_op_exp_summary.json",
                "secno_open_source_data_metrics.json",
                "smnio2_u5_froz_k13_exchange.out",
                "secno_op_exp_u5_p018_exchange.out",
            )
        ),
    }
    assert meta["issue22_24_source_sha256"] == {name: file_hash(ROOT / name) for name in sources}
    assert meta["input_sha256"] == {name: file_hash(ROOT / name) for name in inputs}
    closure, study = data["issue22_secno_microscopic_closure"], data["issue24_mpf_study"]
    _check_archived_closure(closure)
    _check_archived_mpf(study)
    verification = data["local_verification"]
    assert verification["command"] == (
        "VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        'PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q'
    )
    assert verification["passed"] > 0 and verification["failed"] == 0 and verification["elapsed_seconds"] > 0
    assert re.fullmatch("[0-9a-f]{64}", verification["transcript_sha256"])
    assert verification["summary_line"].startswith(
        f"{verification['passed']} passed, {verification['skipped']} skipped, "
        f"{verification['warnings']} warnings in {verification['elapsed_seconds']:.2f}s"
    )

    replay1, replay2 = tmp_path / "replay1.json", tmp_path / "replay2.json"
    for output in (replay1, replay2):
        subprocess.run([sys.executable, driver, "--output", output], cwd=tmp_path, check=True)
    assert replay1.read_bytes() == replay2.read_bytes()
    replayed = json.loads(replay1.read_bytes(), parse_float=finite, parse_constant=finite)
    live = replayed["issue24_mpf_study"]
    if (
        replayed["metadata"]["library_versions"] == meta["library_versions"]
        and live["study_sha256"] == study["study_sha256"]
    ):
        assert replay1.read_bytes() == raw
    assert replayed.keys() == data.keys()
    assert replayed["metadata"] == dict(meta, library_versions=replayed["metadata"]["library_versions"])
    assert replayed["local_verification"] == data["local_verification"]
    assert (
        live["source_manifest"] == study["source_manifest"]
        and live["negative_controls"] == study["negative_controls"]
    )
    _assert_metric_parity(replayed["issue22_secno_microscopic_closure"], closure, "closure")
    _assert_metric_parity(_mpf_metrics(live), _mpf_metrics(study), "mpf")
