"""Tests for Wave 2 S4 (#13) CuO4 multi-bath CT RIXS, two-magnon wiring, and wide zero-loss phonon calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg
from scipy.integrate import trapezoid

from mattercu.electronic.abinitio_params import get_atomic_edge_reference
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.rixs.rxis_benchmark import (
    CuL3QScanModel,
    CuL3VirtualSpectrometerInverter,
    create_synthetic_rxis_qscan_fixture,
    load_rxis_qscan_dataset,
)


def test_cuo4_bath_atomic_and_single_bath_limits() -> None:
    ref = get_atomic_edge_reference("Cu_L3")
    cf = np.array([2.31, 1.98, 1.98, 0.0, 1.43], dtype=np.float64)
    om = np.array([930.8], dtype=np.float64)
    el = np.linspace(0.5, 3.5, 151)
    e_in = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    e_out = [np.array([0.0, 1.0, 0.0], dtype=np.complex128), np.array([0.5, 0.0, 0.8660254], dtype=np.complex128)]

    # 1. Exact V_pd = 0 atomic limit parity with NiOClusterRIXSModel("atomic_3d9")
    m_atomic_ref = NiOClusterRIXSModel(
        model_type="atomic_3d9",
        crystal_field_ev=cf,
        zeta_3d_ev=ref.zeta_3d_ev,
        zeta_2p_ev=ref.zeta_2p_ev,
        edge_energy_ev=930.8,
        gamma_ev=ref.core_hole_gamma_ev,
    )
    m_bath_zero = CuO4BathRIXSModel(
        config=CuO4BathConfig(
            bare_cf_hole_ev=cf,
            v_pd_ev=0.0,
            delta_ct_ev=4.0,
            ligand_bandwidth_ev=2.0,
            n_bath_per_orbital=6,
            zeta_3d_ev=ref.zeta_3d_ev,
            zeta_2p_ev=ref.zeta_2p_ev,
            edge_energy_ev=930.8,
            gamma_ev=ref.core_hole_gamma_ev,
        )
    )
    xas_ref = m_atomic_ref.compute_xas(np.linspace(929.5, 932.5, 61), e_in, temperature_k=32.0)
    xas_bath = m_bath_zero.compute_xas(np.linspace(929.5, 932.5, 61), e_in, temperature_k=32.0)
    np.testing.assert_allclose(xas_bath, xas_ref, atol=1e-11, rtol=1e-11)

    rixs_ref = m_atomic_ref.compute_rixs_2d(om, el, e_in, e_out, intrinsic_fwhm_ev=0.12, temperature_k=32.0)
    rixs_bath = m_bath_zero.compute_rixs_2d(om, el, e_in, e_out, intrinsic_fwhm_ev=0.12, temperature_k=32.0)
    np.testing.assert_allclose(rixs_bath, rixs_ref, atol=1e-11, rtol=1e-11)

    # 2. Exact n_bath=1, W_p=0 single-ligand limit parity with NiOClusterRIXSModel("nio6_3d9_ct")
    v_pd = np.array([1.3, 0.9, 0.9, 2.3, 1.3], dtype=np.float64)
    m_ct_ref = NiOClusterRIXSModel(
        model_type="nio6_3d9_ct",
        crystal_field_ev=cf,
        zeta_3d_ev=ref.zeta_3d_ev,
        zeta_2p_ev=ref.zeta_2p_ev,
        edge_energy_ev=930.8,
        gamma_ev=ref.core_hole_gamma_ev,
        delta_ct_ev=2.5,
        v_pd_ev=v_pd,
    )
    m_bath_1 = CuO4BathRIXSModel(
        config=CuO4BathConfig(
            bare_cf_hole_ev=cf,
            v_pd_ev=v_pd,
            delta_ct_ev=2.5,
            ligand_bandwidth_ev=0.0,
            n_bath_per_orbital=1,
            zeta_3d_ev=ref.zeta_3d_ev,
            zeta_2p_ev=ref.zeta_2p_ev,
            edge_energy_ev=930.8,
            gamma_ev=ref.core_hole_gamma_ev,
        )
    )
    np.testing.assert_allclose(m_bath_1.evals_init_ev, m_ct_ref.evals_init_ev, atol=1e-10)
    rixs_ct_ref = m_ct_ref.compute_rixs_2d(om, el, e_in, e_out, intrinsic_fwhm_ev=0.12, temperature_k=32.0)
    rixs_bath_1 = m_bath_1.compute_rixs_2d(om, el, e_in, e_out, intrinsic_fwhm_ev=0.12, temperature_k=32.0)
    np.testing.assert_allclose(rixs_bath_1, rixs_ct_ref, atol=1e-10, rtol=1e-10)


def test_cuo4_bath_schur_self_energy_exact_parity() -> None:
    model = CuO4BathRIXSModel(
        config=CuO4BathConfig(
            bare_cf_hole_ev=[0.39, 0.31, 0.31, 0.0, 0.42],
            v_pd_ev=[1.35, 0.89, 0.89, 2.38, 1.32],
            delta_ct_ev=2.6,
            ligand_bandwidth_ev=2.4,
            n_bath_per_orbital=10,
        )
    )
    z = model._gs_energy_ev + 2.15 + 0.12j
    _, g_schur = model.schur_effective_d_hamiltonian(z)
    g_full = linalg.inv(z * np.eye(model._H_init.shape[0], dtype=np.complex128) - model._H_init)[:10, :10]
    np.testing.assert_allclose(g_schur, g_full, atol=1e-12, rtol=1e-12)


def test_cuo4_bath_from_srcuo2_11wf_produces_ct_continuum_and_crossover() -> None:
    src_path = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "abinitio_srcuo2_phy_summary.json"
    src_data = json.loads(src_path.read_text(encoding="utf-8"))
    model = CuO4BathRIXSModel.from_wannier_11wf_summary(
        src_data["wannier_11wf"],
        delta_ct_ev=1.5,
        ligand_bandwidth_ev=2.4,
        n_bath_per_orbital=12,
    )
    gs = model.ground_state_character()
    assert 0.55 < gs["n_d_holes"] < 0.85
    assert gs["orbital_hole_weights"]["dx2-y2"] > 0.50

    el = np.linspace(0.5, 4.5, 201)
    om = np.array([930.8], dtype=np.float64)
    phi = np.deg2rad(45.0)
    e_ab = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=np.complex128)
    e_sig = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.complex128)
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.complex128)

    # theta=85 (beta_out=65 deg -> in-plane out) vs theta=126.8 (beta_out=23.2 deg -> mostly out-of-plane z)
    sp_low_h = model.compute_rixs_2d(
        om, el, e_sig, [e_sig, np.sin(np.deg2rad(65.0)) * e_ab + np.cos(np.deg2rad(65.0)) * e_z], intrinsic_fwhm_ev=0.14
    )[0]
    sp_high_h = model.compute_rixs_2d(
        om, el, e_sig, [e_sig, np.sin(np.deg2rad(23.2)) * e_ab + np.cos(np.deg2rad(23.2)) * e_z], intrinsic_fwhm_ev=0.14
    )[0]

    # Angular dd crossover: high-H shifts peak upward toward dxz/yz relative to low-H
    dd_mask = (el >= 1.0) & (el <= 2.3)
    pk_low = float(el[dd_mask][np.argmax(sp_low_h[dd_mask])])
    pk_high = float(el[dd_mask][np.argmax(sp_high_h[dd_mask])])
    assert pk_high > pk_low + 0.10

    # Microscopic broad O-2p CT continuum weight in [2.3, 4.0] eV is non-trivial
    ct_mask = (el >= 2.3) & (el <= 4.0)
    assert float(trapezoid(sp_high_h[ct_mask], el[ct_mask])) > 0.05 * float(trapezoid(sp_high_h[dd_mask], el[dd_mask]))


def test_cul3_qscan_microscopic_two_magnon_and_bath_wiring() -> None:
    pred = CuL3QScanModel(
        material_preset="srcuo2",
        j1_mev=150.0,
        j2_mev=0.0,
        ring_exchange_mev=25.0,
        include_two_magnon=True,
        pair_mesh=(8, 8),
        dd_model="cuo4_bath",
        two_theta_deg=150.0,
    ).predict(h_values=(0.07, 0.245), pol_in="sigma")

    assert pred.magnon_q_map is not None
    assert pred.magnon_q_map.shape == (2, len(pred.w_loss_mev))
    assert np.all(np.isfinite(pred.magnon_q_map))
    assert float(np.max(pred.magnon_q_map)) > 0.0

    assert pred.two_magnon_q_map is not None
    assert pred.two_magnon_q_map.shape == (2, len(pred.w_loss_mev))
    assert np.all(np.isfinite(pred.two_magnon_q_map))
    assert float(np.max(pred.two_magnon_q_map)) > 0.0
    # Verify instrumental resolution broadening was applied in eV (smoothness guard against 1000x unit bug)
    for row in pred.two_magnon_q_map:
        roughness = float(np.max(np.abs(np.diff(row))) / np.max(row))
        assert roughness < 0.25

    assert pred.dd_q_map is not None
    assert pred.dd_q_map.shape == (2, len(pred.dd_eloss_ev))
    assert not np.allclose(pred.dd_q_map[0], pred.dd_q_map[1])


def test_cuo4_bath_t_pp_and_5wf_11wf_hybrid_matching() -> None:
    src_path = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "abinitio_srcuo2_phy_summary.json"
    src_data = json.loads(src_path.read_text(encoding="utf-8"))

    m_no_tpp = CuO4BathRIXSModel.from_wannier_11wf_summary(src_data["wannier_11wf"], delta_ct_ev=2.5, t_pp_ev=0.0)
    m_with_tpp = CuO4BathRIXSModel.from_wannier_11wf_summary(src_data["wannier_11wf"], delta_ct_ev=2.5, t_pp_ev=0.60)
    assert float(m_with_tpp.evals_init_ev[2]) > float(m_no_tpp.evals_init_ev[2]) + 0.15

    m_hyb = CuO4BathRIXSModel.from_wannier_5wf_11wf_hybrid(
        src_data["wannier_5wf"],
        src_data["wannier_11wf"],
        delta_ct_ev=1.25,
        ligand_bandwidth_ev=2.40,
        n_bath_per_orbital=12,
    )
    w5 = np.asarray(src_data["wannier_5wf"]["cf_hole_diag_ev"], dtype=np.float64)
    w5 = w5 - w5[3]
    dom_e = np.zeros(5, dtype=np.float64)
    for orb in range(5):
        w_orb = np.abs(m_hyb.evecs_init[2 * orb, :]) ** 2 + np.abs(m_hyb.evecs_init[2 * orb + 1, :]) ** 2
        dom_e[orb] = float(m_hyb.evals_init_ev[int(np.argmax(w_orb))])
    dom_e -= dom_e[3]
    assert np.max(np.abs(dom_e - w5)) < 0.03

    el = np.linspace(0.8, 3.1, 231)
    om = np.array([930.8], dtype=np.float64)
    phi = np.deg2rad(45.0)
    e_ab = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=np.complex128)
    e_sig = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.complex128)
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    sp_lo = m_hyb.compute_rixs_2d(
        om, el, e_sig, [e_sig, np.sin(np.deg2rad(65.0)) * e_ab + np.cos(np.deg2rad(65.0)) * e_z], intrinsic_fwhm_ev=0.14
    )[0]
    sp_hi = m_hyb.compute_rixs_2d(
        om, el, e_sig, [e_sig, np.sin(np.deg2rad(23.2)) * e_ab + np.cos(np.deg2rad(23.2)) * e_z], intrinsic_fwhm_ev=0.14
    )[0]
    assert abs(float(el[np.argmax(sp_lo)]) - 1.43) < 0.08
    assert abs(float(el[np.argmax(sp_hi)]) - 1.98) < 0.08

    ct_m = (el >= 2.45) & (el <= 3.10)
    dd_m = (el >= 1.00) & (el <= 2.35)
    assert float(trapezoid(sp_hi[ct_m], el[ct_m]) / trapezoid(sp_hi[dd_m], el[dd_m])) > 0.14


def test_inverter_joint_phonon_recovers_wide_zero_shift(tmp_path: Path) -> None:
    cfg_path, wb_path = create_synthetic_rxis_qscan_fixture(
        tmp_path,
        dataset_name="SCO_phonon_shift_test",
        j1_true_mev=145.0,
        j2_true_mev=-5.0,
        seed=7,
    )
    ds = load_rxis_qscan_dataset(cfg_path, workbook_path=wb_path, exclude_h_values=(0.035,))
    # Inject a systematic -45 meV elastic offset across scans beyond the default ±20 meV box
    for b in ds.benchmarks:
        b.eloss_ev = b.eloss_ev - 0.045
    inv = CuL3VirtualSpectrometerInverter(
        resolution_fwhm_mev=104.0,
        temperature_k=32.0,
        include_phonon=True,
        wide_zero_loss_bounds_ev=(-0.12, 0.04),
    ).fit_dataset(ds)
    x0s = [d["elastic_x0_mev"] for d in inv.per_q_details]
    ph_centers = [d["fitted_phonon_center_mev"] for d in inv.per_q_details]
    assert np.mean(x0s) == pytest.approx(-43.0, abs=15.0)
    assert np.mean(ph_centers) == pytest.approx(68.0, abs=15.0)
    assert inv.full_model_rmse < 0.08
