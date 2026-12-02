"""Tests for Issue #4 M0 & M2: unified contracts, plugin registry, doctor, XPS, Raman, INS, and cross-observable prediction."""

from __future__ import annotations

import json

import numpy as np
import pytest

import nickelsim as ns
from nickelsim.cli import main as cli_main
from nickelsim.rixs.prediction_config import ProvenanceViolationError


def test_platform_contracts_and_blind_anti_leakage(tmp_path) -> None:
    mat = ns.MaterialState(formula="La3Ni2O7", space_group="Amam", temperature_k=20.0)
    assert ns.MaterialState.from_dict(mat.to_dict()) == mat

    ham = ns.HamiltonianSpec(
        model_family="cluster_multiplet",
        parameters={"U_dd": {"value": 6.0, "unit": "eV"}, "t_perp": {"value": 0.65, "unit": "eV"}},
        supported_channels=("rixs", "xas", "xps"),
    )
    assert ns.HamiltonianSpec.from_dict(ham.to_dict()).value_of("U_dd") == 6.0

    exp = ns.ExperimentSpec(technique="xps", energy_grid=np.linspace(848.0, 876.0, 57), resolution_fwhm_mev=350.0)
    assert ns.ExperimentSpec.from_dict(exp.to_dict()).energy_grid_ev().size == 57

    prov_ok = ns.ProvenanceRecord(
        data_category="synthetic",
        parameter_source="xps_and_raman",
        evaluation_class="blind_prediction",
        used_target_observables=("xps", "raman"),
    )
    prov_ok.assert_blind_for("ins")
    with pytest.raises(ProvenanceViolationError):
        prov_ok.assert_blind_for("xps")

    res = ns.ObservableResult(
        technique="ins",
        material_formula="La3Ni2O7",
        x_axis=np.linspace(10.0, 120.0, 12),
        x_unit="meV",
        intrinsic_signal=np.ones(12),
        instrument_signal=np.ones(12),
        provenance=prov_ok,
    )
    saved = res.save_json(tmp_path / "obs.json")
    loaded = json.loads(saved.read_text())
    assert loaded["technique"] == "ins" and loaded["provenance"]["evaluation_class"] == "blind_prediction"


def test_plugin_registry_and_doctor_cli(capsys) -> None:
    reg = ns.default_registry()
    assert len(reg.list_plugins("observable")) >= 5
    assert reg.get("observable", "xps").license_spdx == "BSD-3-Clause"
    assert reg.get("solver", "lswt").status == "implemented"

    rep = ns.run_platform_doctor()
    assert rep["core_ok"] is True
    assert rep["registry_counts"]["solver"] >= 6

    rc = cli_main(["doctor", "--json"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["core_ok"] is True
    assert "multi_observable_xps_raman_ins" in captured["capability_matrix"]


def test_xps_sudden_sum_rule_soc_and_ct_sensitivity() -> None:
    eb = np.linspace(849.0, 878.0, 146)
    xps_lo = ns.XPSSpectrumModel("nio6_3d9_ct", delta_ct_ev=2.5, v_pd_ev=1.4, zeta_2p_ev=11.51)
    xps_hi = ns.XPSSpectrumModel("nio6_3d9_ct", delta_ct_ev=5.0, v_pd_ev=1.4, zeta_2p_ev=11.51)
    xps_qhi = ns.XPSSpectrumModel("nio6_3d9_ct", delta_ct_ev=2.5, F0_dp_ev=8.2, v_pd_ev=1.4, zeta_2p_ev=11.51)

    assert xps_lo.total_spectral_weight_sum_rule() == pytest.approx(6.0, abs=1e-11)
    assert xps_hi.total_spectral_weight_sum_rule() == pytest.approx(6.0, abs=1e-11)

    res_lo = xps_lo.compute_xps(eb, resolution_fwhm_mev=350.0, draw_counts=True, seed=9)
    res_hi = xps_hi.compute_xps(eb, resolution_fwhm_mev=350.0, draw_counts=False)
    res_qhi = xps_qhi.compute_xps(eb, resolution_fwhm_mev=350.0, draw_counts=False)
    assert res_lo.observed_counts is not None
    assert res_lo.metadata["soc_2p_splitting_ev"] == pytest.approx(1.5 * 11.51, abs=1.8)
    # In the Zaanen-Sawatzky-Allen regime (delta_ct < F0_dp=6.8 eV), main-satellite gap follows |F0_dp - delta_ct|
    assert res_hi.metadata["main_satellite_splitting_ev"] < res_lo.metadata["main_satellite_splitting_ev"]
    assert res_qhi.metadata["main_satellite_splitting_ev"] > res_lo.metadata["main_satellite_splitting_ev"]

    # Also verify d8 multi-electron sudden sum rule (205-250ms exact ED on 1140-dim space)
    xps_d8 = ns.XPSSpectrumModel("nio6_3d8_ct", delta_ct_ev=3.0, v_pd_ev=1.4)
    assert xps_d8.total_spectral_weight_sum_rule() == pytest.approx(6.0, abs=1e-11)


def test_raman_two_magnon_selection_rules_and_phonon_detailed_balance() -> None:
    w = np.linspace(20.0, 280.0, 131)
    ham_50 = ns.SpinHamiltonian.heisenberg_square(J1=50.0, spin=0.5)
    ham_70 = ns.SpinHamiltonian.heisenberg_square(J1=70.0, spin=0.5)

    r_b1g_50 = ns.RamanSpectrumModel(ham_50, nk=24, gamma_mev=8.0).compute_two_magnon(w, symmetry="B1g")
    r_b1g_70 = ns.RamanSpectrumModel(ham_70, nk=24, gamma_mev=8.0).compute_two_magnon(w, symmetry="B1g")
    r_a1g_50 = ns.RamanSpectrumModel(ham_50, nk=24, gamma_mev=8.0).compute_two_magnon(w, symmetry="A1g")

    # Elliott-Thorpe ladder interaction redshifts peak from bare ~4J toward ~2.7-3.0J
    assert r_b1g_50.metadata["interacting_peak_mev"] < r_b1g_50.metadata["bare_peak_mev"]
    # Linear scaling with J1
    assert r_b1g_70.metadata["interacting_peak_mev"] > r_b1g_50.metadata["interacting_peak_mev"]
    # A1g strongly suppressed relative to B1g in pure NN Heisenberg square lattice
    assert np.max(r_a1g_50.intrinsic_signal) < 1e-3 * np.max(r_b1g_50.intrinsic_signal)

    # Phonon Raman Stokes vs anti-Stokes exact Boltzmann detailed balance
    w_ph = np.linspace(-80.0, 80.0, 161)
    ph = ns.RamanSpectrumModel().compute_phonon_raman(w_ph, mode_energies_mev=[35.0], temperature_k=300.0)
    assert ph.metadata["stokes_antistokes_ratio_mode0"] == pytest.approx(
        ph.metadata["expected_boltzmann_mode0"], rel=1e-12
    )


def test_ins_spectrum_and_cross_observable_blind_prediction() -> None:
    ham = ns.SpinHamiltonian.heisenberg_square(J1=58.0, spin=0.5)
    w_mag = np.linspace(10.0, 220.0, 106)
    ins_res = ns.INSSpectrumModel(ham, resolution_fwhm_mev=8.0).compute_q_cut([0.5, 0.0, 0.0], w_mag)
    # 2D square AFM S=1/2 at Q=(0.5, 0, 0) has omega = 2 * J1 = 116 meV
    assert ins_res.metadata["peak_mev"] == pytest.approx(116.0, abs=4.0)
    assert 0.0 < ins_res.metadata["magnetic_form_factor_sq"] <= 1.0

    cross = ns.run_cross_observable_blind_prediction(seed=42)
    ta = cross["transfer_a_xps_raman_to_ins_rixs"]
    tb = cross["transfer_b_ins_xas_to_raman_xps"]
    assert ta["ins_blind_rmse"] < ta["ins_prior_rmse"]
    assert ta["rixs_blind_rmse"] < ta["rixs_prior_rmse"]
    assert tb["raman_blind_rmse"] < tb["raman_prior_rmse"]
    assert tb["xps_blind_rmse"] < tb["xps_prior_rmse"]
