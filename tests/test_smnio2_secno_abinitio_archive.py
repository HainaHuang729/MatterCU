"""Offline provenance and physics regression tests for phy-gpus SmNiO2 & OP SECNO ab-initio archives."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.electronic.abinitio_params import get_atomic_edge_reference
from mattercu.electronic.downfolding import HamiltonianBuilder
from mattercu.electronic.tb2j import parse_tb2j_exchange
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.spectroscopy.kpath import KPath
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.structure.presets import smnio2

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


def _make_sqrt2_smnio2(a_ang: float, c_ang: float):
    mat_p = smnio2()
    mat_p.lattice = np.diag([a_ang, a_ang, c_ang])
    mat_sc = mat_p.make_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int))
    ni_idx = 0
    for site in mat_sc.sites:
        if site.species == "Ni":
            ni_idx += 1
            site.label = f"Ni{ni_idx}"
    return mat_sc


def test_smnio2_parent_abinitio_archive_and_diagnostics() -> None:
    """Verify converged phy-gpus SmNiO2 DFPT U, 5/11/16-WF, and frozen-window TB2J convergence."""
    data = json.loads((RESULTS / "abinitio_smnio2_phy_summary.json").read_text(encoding="utf-8"))
    assert data["material"] == "SmNiO2"
    assert data["data_category"] == "dft_computed"
    assert data["hp_x"]["u_ni3d_ev"] == pytest.approx(9.3775, abs=1e-4)

    # 5-WF, 11-WF, and 16-WF hierarchical downfolding invariants
    w5 = data["wannier_5wf"]
    w11 = data["wannier_11wf"]
    w16 = data["wannier_16wf"]
    assert w5["cf_hole_diag_ev"][3] == pytest.approx(0.0, abs=1e-12)
    assert w5["cf_hole_diag_ev"][0] > w5["cf_hole_diag_ev"][1] > 0.0
    assert abs(w11["t_dx2y2_ox_px_ev"]) == pytest.approx(1.287555, abs=1e-4)
    assert w16["max_abs_ni_sm_ev"] == pytest.approx(0.22177, abs=1e-4)

    # Frozen-window k-mesh convergence (9x9x9 vs 13x13x13) and negative diagnostics
    k13 = data["tb2j_32wf"]["u5_froz_k13"]
    k9 = data["tb2j_32wf"]["u5_froz_k9"]
    assert k13["atoms"]["total_w_charge"] == pytest.approx(42.0664, abs=0.1)
    j1_k13 = next(s["j_ns_mean_mev"] for s in k13["shells"] if abs(s["distance_ang"] - 3.91) < 0.02)
    j1_k9 = next(s["j_ns_mean_mev"] for s in k9["shells"] if abs(s["distance_ang"] - 3.91) < 0.02)
    j2_k13 = next(s["j_ns_mean_mev"] for s in k13["shells"] if abs(s["distance_ang"] - 5.53) < 0.02)
    assert j1_k13 == pytest.approx(62.7514, abs=0.05)
    assert abs(j1_k13 - j1_k9) < 0.15
    assert abs(j2_k13) < 1.0  # RKKY artifact removed by dis_froz_max

    # Honest negative diagnostics preserved
    nofroz = data["tb2j_32wf"]["u5_nofroz_k11"]
    j2_nofroz = next(s["j_ns_mean_mev"] for s in nofroz["shells"] if abs(s["distance_ang"] - 5.53) < 0.02)
    assert j2_nofroz > 40.0  # Unfrozen disentanglement mixes bands across EF
    udft = data["tb2j_32wf"]["udft_froz_k9"]
    j1_udft = next(s["j_ns_mean_mev"] for s in udft["shells"] if abs(s["distance_ang"] - 3.91) < 0.02)
    assert j1_udft < -150.0  # Unscreened DFPT U=9.38 eV triggers FM Stoner instability


def test_secno_exp_condition_archive_and_tb2j_lswt_replay() -> None:
    """Verify experimental-condition (a=3.86 A, c=3.27 A, p=0.18) archive and live TB2J->LSWT replay."""
    exp = json.loads((RESULTS / "abinitio_secno_op_exp_summary.json").read_text(encoding="utf-8"))
    parent = json.loads((RESULTS / "abinitio_smnio2_phy_summary.json").read_text(encoding="utf-8"))

    assert exp["lattice_ang"] == {"a": 3.86, "c": 3.27}
    assert exp["hole_doping_p" if "hole_doping_p" in exp else "hole_doping_per_ni"] == pytest.approx(0.18)
    assert abs(exp["wannier_11wf"]["t_dx2y2_ox_px_ev"]) > abs(parent["wannier_11wf"]["t_dx2y2_ox_px_ev"])
    assert exp["wannier_16wf"]["max_abs_ni_sm_ev"] > parent["wannier_16wf"]["max_abs_ni_sm_ev"]

    # Live replay from bundled TB2J exchange.out files via HamiltonianBuilder.from_tb2j + LSWTSolver
    sc_m = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=np.float64)
    q_zb = np.array([[0.44, 0.0, 0.0]]) @ sc_m.T
    kp = KPath(q_rlu=q_zb, distance=np.array([0.44]), tick_positions=[0.44], tick_labels=["ZB"], points_rlu=q_zb)

    tb_par = parse_tb2j_exchange(RESULTS / "smnio2_u5_froz_k13_exchange.out")
    ham_par = HamiltonianBuilder.from_tb2j(_make_sqrt2_smnio2(3.91, 3.25), tb_par, r_cutoff_ang=8.5, j_cutoff_mev=0.05)
    w_par_zb = float(np.mean(LSWTSolver(ham_par).solve(kp, temperature_K=20.0).energies_mev))
    assert w_par_zb == pytest.approx(123.6, abs=0.5)

    tb_exp = parse_tb2j_exchange(RESULTS / "secno_op_exp_u5_p018_exchange.out")
    ham_exp = HamiltonianBuilder.from_tb2j(_make_sqrt2_smnio2(3.86, 3.27), tb_exp, r_cutoff_ang=8.5, j_cutoff_mev=0.05)
    w_exp_zb = float(np.mean(LSWTSolver(ham_exp).solve(kp, temperature_K=20.0).energies_mev))
    assert w_exp_zb == pytest.approx(152.5, abs=3.0)


def test_secno_wannier_bath_dd_ct_resonance() -> None:
    """Verify CuO4BathConfig.from_wannier_5wf_11wf_hybrid on strained p=0.18 SmNiO2 archive."""
    exp = json.loads((RESULTS / "abinitio_secno_op_exp_summary.json").read_text(encoding="utf-8"))
    ni_ref = get_atomic_edge_reference("Ni_L3")
    w5 = exp["wannier_5wf"]
    w11 = exp["wannier_11wf"]
    s4_scale = 0.71
    cfg = CuO4BathConfig.from_wannier_5wf_11wf_hybrid(
        {"cf_hole_diag_ev": (np.asarray(w5["cf_hole_diag_ev"]) * s4_scale).tolist()},
        {
            "bare_cf_hole_diag_ev": (np.asarray(w11["bare_cf_hole_diag_ev"]) * s4_scale).tolist(),
            "t_dx2y2_ox_px_ev": abs(float(w11["t_dx2y2_ox_px_ev"])) * s4_scale,
            "t_dz2_ox_px_ev": abs(float(w11["t_dz2_ox_px_ev"])) * s4_scale,
            "t_dxy_ox_py_ev": abs(float(w11["t_dxy_ox_py_ev"])) * s4_scale,
            "t_dxz_ox_pz_ev": abs(float(w11["t_dxz_ox_pz_ev"])) * s4_scale,
        },
        delta_ct_ev=3.8,
        ligand_bandwidth_ev=2.6,
        n_bath_per_orbital=8,
        edge_energy_ev=853.0,
        zeta_3d_ev=ni_ref.zeta_3d_ev,
        zeta_2p_ev=ni_ref.zeta_2p_ev,
        gamma_ev=ni_ref.core_hole_gamma_ev,
    )
    geom = RIXSGeometry(omega_in_ev=847.8, two_theta_deg=150.0, theta_deg=20.0)
    el = np.linspace(0.6, 1.8, 121)
    sp = CuO4BathRIXSModel(config=cfg).compute_rixs_2d(
        np.array([ni_ref.atomic_edge_energy_ev]),
        el,
        geom.polarization_in("sigma"),
        geom.polarization_out("pi"),
        intrinsic_fwhm_ev=0.16,
    )[0]
    peak_ev = float(el[int(np.argmax(sp))])
    assert 1.05 <= peak_ev <= 1.18
