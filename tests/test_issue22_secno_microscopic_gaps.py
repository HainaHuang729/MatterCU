"""Physics, archive provenance, and public API regressions for SECNO slice M22-A."""

from __future__ import annotations

import ast
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.rixs.secno_closure import (
    _compute_abinitio_orbital_self_energy,
    compute_dynamical_magnetic_rixs,
    evaluate_secno_dd_ct_ablation,
    evaluate_secno_dynamical_waterfalls,
    evaluate_secno_exchange_closure,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


@pytest.fixture(scope="module")
def wannier():
    data = json.loads((RESULTS / "abinitio_secno_op_exp_summary.json").read_text())
    return tuple(data[key] for key in ("wannier_5wf", "wannier_11wf", "wannier_16wf"))


def test_default_bath_reproduces_pre_issue22_eigenvalues_spectrum_and_character():
    default = CuO4BathRIXSModel()
    explicit = CuO4BathRIXSModel(
        config=CuO4BathConfig(
            n_rare_earth_bath_per_orbital=0,
            orbital_self_energy_ev=None,
            rare_earth_delta_ev=-100,
            v_dr_ev=120,
            rare_earth_cf_ev=np.ones(5),
        )
    )
    np.testing.assert_array_equal(default.evals_init_ev, explicit.evals_init_ev)
    args = ([930.8], [0.65, 1.1, 1.6, 3.0], [0, 1, 0], [0.5, 0, np.sqrt(0.75)])
    spectrum = default.compute_rixs_2d(*args, intrinsic_fwhm_ev=0.16)
    np.testing.assert_array_equal(spectrum, explicit.compute_rixs_2d(*args, intrinsic_fwhm_ev=0.16))
    # Independent values from #21's unmodified default O-only solver.
    np.testing.assert_allclose(
        default.evals_init_ev[[0, 1, 2, 10, 15, 65, 129]],
        [
            0.0,
            7.50882886757509e-7,
            1.1014131085317196,
            3.140275952242166,
            3.1415722367673076,
            4.235105486491839,
            5.858382279965209,
        ],
        atol=1e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        spectrum[0],
        [
            0.018711153247094707,
            0.357698678098733,
            0.07898826464284567,
            0.003617842078092191,
        ],
        atol=1e-13,
        rtol=0,
    )
    gs = default.ground_state_character()
    assert gs == explicit.ground_state_character()
    assert gs["dim_init"] == 130 and gs["n_bath_per_orbital"] == 12
    np.testing.assert_allclose(
        [gs["n_d_holes"], gs["n_ligand_holes"], *gs["orbital_hole_weights"].values()],
        [
            0.7541424970571473,
            0.24585750294285305,
            0,
            0.000814893968237768,
            0.000814893968237766,
            0.7486477371543525,
            0.003864971966319305,
        ],
        rtol=0,
        atol=1e-13,
    )


@pytest.mark.parametrize("use_o,use_r", [(False, False), (False, True), (True, False), (True, True)])
def test_16wf_schur_and_sector_weights(wannier, use_o, use_r):
    _, w11, w16 = wannier
    model = CuO4BathRIXSModel.from_wannier_16wf_ni_o_r(
        *wannier,
        include_o_bath=use_o,
        include_rare_earth=use_r,
        n_bath_per_orbital=3,
        n_rare_earth_bath_per_orbital=2,
    )
    cfg, gs = model.config, model.ground_state_character()
    n_o, n_r = 3 * use_o, 2 * use_r
    assert gs["dim_init"] == 10 * (1 + n_o + n_r)
    assert gs["n_bath_per_orbital"] == n_o and gs["n_rare_earth_bath_per_orbital"] == n_r
    assert gs["n_o_ligand_holes"] > 0 if use_o else gs["n_o_ligand_holes"] == 0
    assert gs["n_rare_earth_holes"] > 0 if use_r else gs["n_rare_earth_holes"] == 0
    assert gs["n_ligand_holes"] == gs["n_o_ligand_holes"] + gs["n_rare_earth_holes"]
    assert gs["n_ligand_holes"] + gs["n_d_holes"] == pytest.approx(1, abs=1e-13)
    if use_o:
        assert cfg.delta_ct_ev == w11["onsite_d_electron_ev"][3] - w11["onsite_p_electron_ev"][1]
    else:
        np.testing.assert_array_equal(
            cfg.bare_cf_hole_ev, w16["onsite_ni_d_ev"][3] - np.asarray(w16["onsite_ni_d_ev"])
        )
    if use_r:
        np.testing.assert_allclose(
            cfg.rare_earth_delta_ev + cfg.rare_earth_cf_ev,
            np.array(w16["onsite_sm_d_ev"]) - w16["onsite_ni_d_ev"][3],
        )
        np.testing.assert_array_equal(cfg.v_dr_ev, [0.139538, 0, 0, 0.231264, 0])
    np.testing.assert_array_equal(model._H_init, model._H_init.conj().T)
    spin = model.projected_spin_basis(2)
    np.testing.assert_allclose(spin, spin.conj().transpose(0, 2, 1), atol=1e-13)
    assert spin.shape == (4, 2, 2)
    sigma = []
    for z in (1.1 + 0.24j, 3.5 + 0.13j):
        heff, g = model.schur_effective_d_hamiltonian(z)
        full = np.linalg.inv(z * np.eye(gs["dim_init"]) - model._H_init)
        np.testing.assert_allclose(g, full[:10, :10], atol=1e-12)
        sigma.append(heff - model._H_dd)
        assert np.linalg.eigvalsh((heff - heff.conj().T) / (2j)).max() < 1e-12
    if use_o or use_r:
        assert np.linalg.norm(sigma[0] - sigma[1]) > 1e-5
    else:
        np.testing.assert_array_equal(sigma, np.zeros((2, 10, 10)))


def test_complex_hopping_static_shifts_and_flat_r_band(wannier):
    base = CuO4BathConfig.from_wannier_16wf_ni_o_r(
        *wannier, include_o_bath=False, n_rare_earth_bath_per_orbital=3
    )
    hopping = np.zeros((5, 5), complex)
    hopping[0, 2], hopping[4, 1] = 0.3j, -0.14
    shift = np.diag(np.arange(5) / 10).astype(complex)
    shift[0, 2], shift[2, 0] = 0.02j, -0.02j
    cfg = replace(base, v_dr_ev=hopping, rare_earth_bandwidth_ev=0)
    a, b = CuO4BathRIXSModel(config=cfg), CuO4BathRIXSModel(config=replace(cfg, orbital_self_energy_ev=shift))
    assert b._H_init.shape == (40, 40)
    np.testing.assert_allclose(b._H_dd - a._H_dd, np.kron(shift, np.eye(2)), atol=1e-14)
    np.testing.assert_array_equal(b._H_bath, a._H_bath)
    v2 = np.kron(hopping @ hopping.conj().T, np.eye(2))
    np.testing.assert_allclose(b._V_d_bath @ b._V_d_bath.conj().T, v2, atol=1e-14)


def test_16wf_offsets_and_missing_nickel_hoppings(wannier):
    w5, w11, w16 = wannier
    cfg = CuO4BathConfig.from_wannier_16wf_ni_o_r(*wannier, delta_ct_ev=4, delta_r_ev=5)
    assert cfg.delta_ct_ev == 4 and cfg.rare_earth_delta_ev == 5
    incomplete = {k: v for k, v in w11.items() if k != "t_dxz_ox_pz_ev"}
    with pytest.raises(ValueError, match="t_dxz_ox_pz_ev"):
        CuO4BathConfig.from_wannier_16wf_ni_o_r(w5, incomplete, w16)
    pure = CuO4BathConfig.from_wannier_16wf_ni_o_r(
        {}, {}, w16, n_bath_per_orbital=0, n_rare_earth_bath_per_orbital=0
    )
    assert CuO4BathRIXSModel(config=pure).ground_state_character()["dim_init"] == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_rare_earth_bath_per_orbital": -1},
        {"n_rare_earth_bath_per_orbital": 1, "v_dr_ev": 0.3},
        {"n_rare_earth_bath_per_orbital": 1, "rare_earth_delta_ev": 2},
    ],
)
def test_incomplete_rare_earth_config_raises(kwargs):
    with pytest.raises(ValueError):
        CuO4BathConfig(**kwargs)


@pytest.mark.parametrize("factor", [0.71, 1.0, 0, float("nan")])
def test_strict_mode_a_guard_precedes_any_data_access(tmp_path, factor):
    with pytest.raises(
        ProvenanceViolationError,
        match=r"^Strict Mode A forbids target-calibrated global empirical scaling\.$",
    ):
        evaluate_secno_dd_ct_ablation(tmp_path, mode="ab_initio", emp_scale=factor)
    with pytest.raises(ValueError, match="ab_initio or sample_constrained"):
        evaluate_secno_dd_ct_ablation(tmp_path, mode="typo", emp_scale=factor)


def test_microscopic_and_legacy_ablation_invariants(wannier):
    ablation = evaluate_secno_dd_ct_ablation(ROOT)
    a, c = ablation["mode_a"], ablation["mode_c"]
    assert set(a) == {"ni_only", "ni_plus_o", "ni_plus_r", "ni_plus_o_plus_r", "correlated_self_energy"}
    assert set(ablation["five_way_ablation"]) == {
        "raw",
        "scaling_only",
        "ct_only",
        "scaling_and_ct",
        "microscopic",
    }
    assert set(c) == {"scaling_only", "ct_only", "scaling_and_ct"}
    for row in a.values():
        assert row["epistemic_status"] == "zero_target_fit_ab_initio"
        assert row["parameter_source"].startswith("ab_initio") and "global_scale" not in row
    for row in c.values():
        assert row["epistemic_status"] == row["parameter_source"] == "target_calibrated_not_blind"
    for row in (*a.values(), *c.values()):
        assert row["peak_residual_ev"] == pytest.approx(row["peak_ev"] - 1.10)
        assert set(row["window_weights"]) == {"low_energy", "dd", "ct"}
        assert min(row["window_weights"].values()) > 0
    assert c["scaling_only"]["delta_ct_ev"] == a["ni_plus_o"]["delta_ct_ev"] == pytest.approx(4.379503)
    assert c["scaling_and_ct"]["delta_ct_ev"] == c["ct_only"]["delta_ct_ev"] == 3.8
    assert c["scaling_and_ct"]["global_scale"] == c["scaling_only"]["global_scale"] == 0.71
    assert c["ct_only"]["global_scale"] == 1.0
    assert a["ni_plus_o_plus_r"]["peak_ev"] == pytest.approx(1.588, abs=0.003)
    assert a["ni_plus_o_plus_r"]["low_energy_peaks_ev"] == []
    assert a["correlated_self_energy"]["peak_ev"] == pytest.approx(1.414, abs=0.003)
    assert c["scaling_and_ct"]["peak_ev"] == pytest.approx(1.120, abs=0.003)
    assert a["ni_plus_r"]["ground_state"]["n_rare_earth_holes"] > 0
    shifts = ablation["self_energy"]["orbital_shifts_ev"]
    assert shifts[1] == pytest.approx(shifts[2]) and shifts[3] == 0
    assert len(set(np.round(shifts, 5))) == 4
    np.testing.assert_allclose(_compute_abinitio_orbital_self_energy(wannier[0], 0), 0, atol=1e-14)
    changed = evaluate_secno_dd_ct_ablation(mode="sample_constrained", emp_scale=0.83)

    def _assert_close_tree(got, ref):
        if isinstance(ref, dict):
            assert got.keys() == ref.keys()
            for key in ref:
                _assert_close_tree(got[key], ref[key])
        elif isinstance(ref, list):
            assert len(got) == len(ref)
            for item_g, item_r in zip(got, ref, strict=True):
                _assert_close_tree(item_g, item_r)
        elif isinstance(ref, (float, np.floating)):
            assert float(got) == pytest.approx(float(ref), rel=1e-12, abs=1e-12)
        else:
            assert got == ref

    _assert_close_tree(changed["mode_a"], a)
    _assert_close_tree(changed["mode_c"]["ct_only"], c["ct_only"])
    assert changed["mode_c"]["scaling_only"]["peak_ev"] != c["scaling_only"]["peak_ev"]


def test_exchange_provenance_uncertainty_and_raw_replay():
    result = evaluate_secno_exchange_closure()
    a, b, c = (result[k] for k in ("mode_a", "mode_b", "mode_c"))
    t1, t2, u = a["t1_ev"], a["t2_ev"], a["u_eff_nominal_ev"]
    assert (a["epistemic_status"], a["target_fit_count"]) == ("zero_target_fit_ab_initio", 0)
    assert a["parent_t2_transferred"] and "smnio2" in a["t2_source"] and "secno" in a["t1_source"]
    assert (t1, t2, u) == pytest.approx((-0.3994, 0.096084, 4.5))
    ring, j = 1000 * 80 * t1**4 / u**3, 1000 * 4 * t1**2 / u
    j1, j2 = j - 0.6 * ring * 0.25, 1000 * 4 * t2**2 / u - 0.2 * ring * 0.25
    assert [a["j1_eff_mev"], a["j2_eff_mev"], a["j_ring_mev"], a["ring_over_j1"]] == pytest.approx(
        [j1, j2, ring, ring / j]
    )
    # Independent square-lattice boundary formulas in the positive-AF, S=1/2 convention.
    expected = 2 * 1.18 * np.array([j1 - 2 * j2, j1 - j2])
    np.testing.assert_allclose(list(a["boundary_mev"].values()), expected, rtol=1e-12)
    assert a["boundary_proxy_mae_mev"] == pytest.approx(np.abs(expected - [127.1, 109.1]).mean())
    assert a["boundary_proxy_mae_mev"] != a["measured_anchor_mae_mev"]
    assert b["source"] == "lu2021_ndnio2" and b["j2_mev"] == -10.3
    assert c["epistemic_status"] == "target_calibrated_not_blind"
    assert c["fit_q_hk"] == [[0.38, 0], [0.25, 0.25]]
    for k, (lo, hi) in a["u_intervals"].items():
        assert lo < (a[k] if k in a else a["boundary_mev"][k]) < hi
    audit = result["audit"]
    assert list(audit["parent_kmesh"].values()) == pytest.approx([62.6686, 62.7514, 0.0828])
    assert audit["frozen_window"]["j2_frozen_mev"] == pytest.approx(0.576)
    assert audit["frozen_window"]["j2_unfrozen_mev"] == pytest.approx(50.524)
    assert "RKKY" in audit["frozen_window"]["interpretation"]
    assert audit["fm_instability"]["u_dfpt_ev"] == pytest.approx(9.3775)
    assert audit["fm_instability"]["j1_mev"] == pytest.approx(-194.9302)
    assert audit["charged_surrogate"]["tot_charge"] == 0.36
    assert audit["charged_surrogate"]["jc_mev"] == pytest.approx(-80.5852)
    p, d = audit["parent_tb2j"], audit["op_tb2j"]
    assert d["boundary_mev"]["h0_0p5"] > p["boundary_mev"]["h0_0p5"]
    assert d["h0_0p5_without_nearest_jc_mev"] == pytest.approx(d["boundary_mev"]["h0_0p5"], abs=1e-10)
    assert d["measured_l_mae_mev"] > d["paths"]["h0"]["mae_mev"]
    assert [p["paths"]["h0"]["mae_mev"], d["paths"]["h0"]["mae_mev"]] == pytest.approx(
        [11.83027, 30.10346], abs=1e-5
    )
    alternate = evaluate_secno_exchange_closure(u_eff_range_ev=(5, 5), u_eff_nominal_ev=5, zc=1.0)
    assert alternate["mode_c"] == c  # frozen Zc and two-point fit in #21
    assert alternate["mode_a"]["j_ring_mev"] < ring
    with pytest.raises(ValueError):
        evaluate_secno_exchange_closure(u_eff_range_ev=(5, 3))


def test_exchange_inputs_isolated_from_target_poles_and_fitted_parameters(tmp_path):
    results = tmp_path / "benchmarks/results"
    results.mkdir(parents=True)
    for filename in (
        "abinitio_secno_op_exp_summary.json",
        "abinitio_smnio2_phy_summary.json",
        "secno_open_source_data_metrics.json",
        "smnio2_u5_froz_k13_exchange.out",
        "secno_op_exp_u5_p018_exchange.out",
    ):
        shutil.copyfile(RESULTS / filename, results / filename)
    conditions = tmp_path / "data/benchmarks/secno_op_scan_conditions.csv"
    conditions.parent.mkdir(parents=True)
    with (ROOT / "data/benchmarks" / conditions.name).open() as src:
        rows = list(csv.DictReader(line for line in src if not line.startswith("#")))
    for row in rows:
        row["pole_mev"] = float(row["pole_mev"]) + 15
    with conditions.open("w") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metrics = results / "secno_open_source_data_metrics.json"
    params = json.loads(metrics.read_text())
    params["mode_c_j1_mev"] += 7
    metrics.write_text(json.dumps(params))
    orig, changed = evaluate_secno_exchange_closure(), evaluate_secno_exchange_closure(tmp_path)
    assert orig["mode_a"]["boundary_mev"] == changed["mode_a"]["boundary_mev"]
    assert orig["mode_b"]["boundary_mev"] == changed["mode_b"]["boundary_mev"]
    assert orig["mode_c"]["boundary_mev"] != changed["mode_c"]["boundary_mev"]
    assert orig["mode_a"]["measured_anchor_mae_mev"] - changed["mode_a"][
        "measured_anchor_mae_mev"
    ] == pytest.approx(15)
    assert changed["anchor_reference"]["energy_mev"] == pytest.approx([142.1, 124.1])
    op_path = results / "abinitio_secno_op_exp_summary.json"
    op = json.loads(op_path.read_text())
    op["wannier_5wf"]["t_nnn_dx2y2_ev"] = 0.07
    op_path.write_text(json.dumps(op))
    direct = evaluate_secno_exchange_closure(tmp_path)["mode_a"]
    assert direct["t2_ev"] == 0.07 and not direct["parent_t2_transferred"]
    assert direct["j2_eff_mev"] != orig["mode_a"]["j2_eff_mev"]


def test_dho_oddness_balance_zero_limit_first_moment_and_kh_scale():
    axis = np.arange(-500, 501) / 1000
    amplitude, w0, gamma, kbt = 1.7, 0.12, 0.04, KB_MEV_PER_K * 300 / 1000
    d = compute_dynamical_magnetic_rixs(
        axis, 120, 40, amplitude=amplitude, temperature_k=300, instrument_fwhm_ev=0, kh_weight=0.3
    )
    chi = d["chi_double_prime"]
    expected = amplitude * 2 * gamma * axis / ((axis**2 - w0**2) ** 2 + (2 * gamma * axis) ** 2)
    np.testing.assert_allclose(chi, expected, rtol=1e-14)
    np.testing.assert_array_equal(chi, -chi[::-1])
    s = d["structure_factor"]
    np.testing.assert_allclose(s[499::-1] / s[501:], np.exp(-axis[501:] / kbt), rtol=2e-14, atol=0)
    assert s[500] == pytest.approx(2 * gamma * amplitude * kbt / w0**4)
    np.testing.assert_array_equal(d["intrinsic_intensity"], 0.3 * s)
    np.testing.assert_array_equal(d["convolved_intensity"], d["intrinsic_intensity"])
    assert d["oddness_residual"] == 0
    # Compare with independent quadrature in physical eV and with the finite experimental window.
    integral = quad(
        lambda w: 4 * gamma * amplitude * w**2 / (np.pi * ((w * w - w0 * w0) ** 2 + (2 * gamma * w) ** 2)),
        0,
        np.inf,
    )[0]
    assert d["first_moment_full"] == pytest.approx(integral, abs=1e-10)
    assert d["sum_rule_residual"] < 1e-10 and d["first_moment_full"] == pytest.approx(amplitude)
    assert d["first_moment_grid"] == pytest.approx(trapezoid(axis * chi, axis) / np.pi)
    assert 0 < d["first_moment_grid"] < amplitude
    cold = compute_dynamical_magnetic_rixs(axis, 120, 40, temperature_k=0)
    np.testing.assert_array_equal(cold["structure_factor"][axis <= 0], 0)
    bare = compute_dynamical_magnetic_rixs(axis, 120, 40, include_bose_factor=False, kh_weight=0)
    np.testing.assert_array_equal(bare["structure_factor"], bare["chi_double_prime"])
    np.testing.assert_array_equal(bare["convolved_intensity"], 0)


@pytest.mark.parametrize("resolution", [0.046, 0.067])
def test_instrument_convolution_on_cropped_irregular_grid(resolution):
    axis = np.array([0.114, 0.117, 0.12, 0.130, 0.155, 0.25])
    d = compute_dynamical_magnetic_rixs(axis, 120, 17, instrument_fwhm_ev=resolution, temperature_k=0)
    sigma = resolution / np.sqrt(8 * np.log(2))

    def profile(w):
        chi = 0.034 * w / ((w * w - 0.12**2) ** 2 + (0.034 * w) ** 2)
        return chi * np.exp(-0.5 * ((w - 0.12) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)

    # Nonzero contributions outside the supplied axis must survive convolution.
    assert d["convolved_intensity"][2] == pytest.approx(quad(profile, 0, np.inf)[0], rel=4e-4)
    assert d["convolved_intensity"][2] < d["intrinsic_intensity"][2]


def test_unresolved_dho_retains_delta_pole_area_and_overdamped_sum_rule():
    axis = np.array([0, 0.11, 0.12, 0.14])
    narrow = compute_dynamical_magnetic_rixs(axis, 120, 1e-5, temperature_k=0, instrument_fwhm_ev=0.067)
    sigma = 0.067 / np.sqrt(8 * np.log(2))
    delta_area = np.pi / (2 * 0.12)
    assert narrow["convolved_intensity"][2] == pytest.approx(
        delta_area / (np.sqrt(2 * np.pi) * sigma), rel=2e-6
    )
    overdamped = compute_dynamical_magnetic_rixs(axis, 30, 150, amplitude=2, instrument_fwhm_ev=0)
    assert overdamped["first_moment_full"] == pytest.approx(2, abs=1e-10)


@pytest.mark.parametrize(
    "axis,w,g,params",
    [
        ([0.0, 0.0], 120, 20, {}),
        ([0.0, 1.0], 0, 20, {}),
        ([0.0, 1.0], 120, 0, {}),
        ([0.0, 1.0], 120, 20, {"temperature_k": -1}),
        ([0.0, 1.0], 120, 20, {"instrument_fwhm_ev": -1}),
    ],
)
def test_dho_invalid_inputs(axis, w, g, params):
    with pytest.raises(ValueError):
        compute_dynamical_magnetic_rixs(axis, w, g, **params)


def test_waterfalls_score_real_data_with_common_holdouts_and_physical_widths():
    report = evaluate_secno_dynamical_waterfalls(ROOT)
    assert report["scoring"]["window_mev"] == [25, 340]
    assert report["scoring"]["conditional_holdout_count"] == 24
    assert set(report["models"]) == {
        "legacy_gaussian_95mev",
        "resolution_only_lswt",
        "causal_dho_mode_a",
        "causal_dho_mode_c",
    }
    res, old, a, c = (
        report["models"][k]
        for k in ("resolution_only_lswt", "legacy_gaussian_95mev", "causal_dho_mode_a", "causal_dho_mode_c")
    )
    for case in (res, old, a, c):
        assert len(case["scans"]) == 26
        assert sum(r["conditional_holdout"] for r in case["scans"]) == 24
        assert np.isfinite(case["weighted_nll"])
        assert all(0 < v <= 1 for v in case["holdout_cosine"].values())
    for row in (r for case in (a, c) for r in case["scans"]):
        assert row["first_moment"] == pytest.approx(row["amplitude"], rel=1e-10)
        assert row["oddness_residual"] == 0 and row["sum_rule_residual"] < 1e-10
        assert row["gamma_mev"] == row["pole_mev"] / 2
        assert row["observed_fwhm_mev"] > row["fwhm_at_46mev"] > row["intrinsic_fwhm_mev"] > 0
    assert len({r["kh_weight"] for r in a["scans"]}) > 10
    for i, row in enumerate(res["scans"]):
        assert row["instrument_fwhm_mev"] == 67 and row["intrinsic_fwhm_mev"] == 0
        assert a["scans"][i]["pole_mev"] == row["pole_mev"]
        assert old["scans"][i]["pole_mev"] == c["scans"][i]["pole_mev"]
        assert a["scans"][i]["kh_weight"] == c["scans"][i]["kh_weight"]
    assert old["scans"][0]["observed_fwhm_mev"] == pytest.approx(95, abs=0.01)
    np.testing.assert_allclose(list(old["holdout_cosine"].values()), [0.90163035, 0.91008825], atol=0.0001)
    assert a["epistemic_status"] == res["epistemic_status"] == "zero_target_fit_ab_initio"
    assert old["epistemic_status"] == c["epistemic_status"] == "target_calibrated_not_blind"


def test_domain_boundaries_and_lazy_public_api():
    for rel in ("quantum/cuprate_bath.py", "rixs/secno_closure.py"):
        tree = ast.parse((ROOT / "src/mattercu" / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [n.name for n in node.names]
            else:
                continue
            for module in modules:
                parts = module.split(".")
                if rel.startswith("quantum"):
                    if parts[0] == "mattercu":
                        assert parts[1] in {"constants", "contracts", "structure", "hamiltonian", "quantum"}
                    else:
                        assert parts[0] in sys.stdlib_module_names | {"numpy", "scipy"}
                else:
                    assert parts[0] != "benchmarks"
                    assert not (
                        parts[0] == "mattercu" and parts[1] in {"discovery", "workflows", "mpf", "cli"}
                    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import mattercu
import mattercu.rixs as rixs
assert 'mattercu.rixs.secno_closure' not in sys.modules
for facade in (mattercu, rixs):
    assert callable(facade.CuO4BathConfig.from_wannier_16wf_ni_o_r)
    assert callable(facade.CuO4BathRIXSModel.from_wannier_16wf_ni_o_r)
assert 'mattercu.rixs.secno_closure' not in sys.modules
for name in ('evaluate_secno_exchange_closure', 'evaluate_secno_dd_ct_ablation',
             'compute_dynamical_magnetic_rixs', 'evaluate_secno_dynamical_waterfalls'):
    assert name in mattercu.__all__ and name in rixs.__all__
    assert getattr(mattercu, name) is getattr(rixs, name)
assert 'mattercu.rixs.secno_closure' in sys.modules
""",
        ],
        check=True,
    )
