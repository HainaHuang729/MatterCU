"""Comprehensive Phase 1 scientific validation and publication-figure suite.

Outputs:
- benchmarks/results/phase1_validation_summary.json
- benchmarks/results/fig1_la2cuo4_lswt.png
- benchmarks/results/fig2_la3ni2o7_bilayer_lswt.png
- benchmarks/results/fig3_llg_vs_lswt_sqw.png
- benchmarks/results/fig4_mc_binder_tc.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nickelsim as ns
from nickelsim.montecarlo import MonteCarloSimulator, estimate_tc_binder_crossing
from nickelsim.spectroscopy import (
    KPath,
    LSWTSolver,
    compute_dynamical_structure_factor,
    compute_static_structure_factor,
    ins_intensity,
    square_2d_path,
)


def run_validation(quick: bool = False) -> dict[str, Any]:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "nickelsim_version": ns.__version__,
        "quick_mode": quick,
        "benchmarks": {},
    }

    t0 = time.perf_counter()

    # 1. Analytical LSWT Suite (1D FM, 2D Square AFM, Bilayer AFM, Trilayer AFM)
    # -----------------------------------------------------------------------
    ham_1d = ns.SpinHamiltonian.heisenberg_chain(J=-12.5, spin=1.5)
    gs_1d = ns.ferromagnetic_state(ham_1d)[0, 0, 0]
    q_1d = np.column_stack([np.linspace(0, 1, 61), np.zeros(61), np.zeros(61)])
    res_1d = LSWTSolver(ham_1d, gs_1d).solve(q_1d)
    exact_1d = 2.0 * 12.5 * 1.5 * (1.0 - np.cos(2 * np.pi * q_1d[:, 0]))
    err_1d = float(np.max(np.abs(res_1d.energies_mev[:, 0] - exact_1d)))

    ham_2d = ns.SpinHamiltonian.heisenberg_square(J1=146.3, spin=0.5, magnetic_cell="sqrt2")
    sc_2d = ham_2d.material.metadata["supercell_matrix"]
    kp_2d_s = square_2d_path(n_per_segment=40)
    kp_2d_m = square_2d_path(n_per_segment=40, supercell_matrix=sc_2d)
    res_2d = LSWTSolver(ham_2d).solve(kp_2d_m)
    gamma_q = 0.5 * (np.cos(2 * np.pi * kp_2d_s.q_rlu[:, 0]) + np.cos(2 * np.pi * kp_2d_s.q_rlu[:, 1]))
    exact_2d = 4.0 * 146.3 * 0.5 * np.sqrt(np.maximum(1.0 - gamma_q ** 2, 0.0))
    err_2d = float(np.max(np.abs(res_2d.energies_mev[:, 0] - exact_2d)))

    ham_bi = ns.SpinHamiltonian.bilayer_heisenberg(J_parallel=3.5, J_perp=64.0, spin=0.5, magnetic_cell="sqrt2")
    sc_bi = ham_bi.material.metadata["supercell_matrix"]
    kp_bi_m = square_2d_path(n_per_segment=40, supercell_matrix=sc_bi)
    res_bi = LSWTSolver(ham_bi).solve(kp_bi_m)
    w_ac = 0.5 * np.sqrt(np.maximum((4 * 3.5 + 64.0) ** 2 - (4 * 3.5 * gamma_q + 64.0) ** 2, 0.0))
    w_op = 0.5 * np.sqrt(np.maximum((4 * 3.5 + 64.0) ** 2 - (4 * 3.5 * gamma_q - 64.0) ** 2, 0.0))
    exact_bi = np.sort(np.column_stack([w_ac, w_ac, w_op, w_op]), axis=1)
    err_bi = float(np.max(np.abs(res_bi.energies_mev - exact_bi)))

    ham_tri = ns.SpinHamiltonian.trilayer_heisenberg(J_parallel=5.0, J_perp=50.0, spin=0.5, magnetic_cell="sqrt2")
    res_tri = LSWTSolver(ham_tri).solve(np.array([[0.0, 0.0, 0.0]]))
    tri_modes = np.unique(np.round(res_tri.energies_mev[0], 7))
    exact_tri = np.array([0.0, 0.5 * np.sqrt(50 * (40 + 50)), 0.5 * np.sqrt(50 * (120 + 50))])
    err_tri = float(np.max(np.abs(tri_modes - exact_tri)))

    assert err_1d < 1e-9 and err_2d < 1e-9 and err_bi < 1e-9 and err_tri < 1e-6

    summary["benchmarks"]["lswt_analytical"] = {
        "data_category": "analytical_benchmark",
        "1d_fm_max_err_mev": err_1d,
        "2d_afm_max_err_mev": err_2d,
        "bilayer_afm_max_err_mev": err_bi,
        "trilayer_gamma_max_err_mev": err_tri,
    }

    # 2. La2CuO4 Coldea 2001 Figure 1
    # ------------------------------
    ham_lco = ns.SpinHamiltonian.la2cuo4_coldea2001("10K")
    sc_lco = ham_lco.material.metadata["supercell_matrix"]
    prim_lco = ns.structure.square_lattice_2d(a=3.803, c=13.153, magnetic_cell="primitive")
    kp_lco_s = square_2d_path(n_per_segment=50, reciprocal_lattice=prim_lco.reciprocal_lattice)
    kp_lco_m = square_2d_path(
        n_per_segment=50, supercell_matrix=sc_lco, reciprocal_lattice=prim_lco.reciprocal_lattice
    )
    lswt_lco = LSWTSolver(ham_lco).solve(kp_lco_m)
    omega_lco = np.linspace(0.0, 350.0, 260)
    ins_w_lco = ins_intensity(lswt_lco.s_alpha_beta, lswt_lco.q_rlu, ham_lco.material.reciprocal_lattice, ion="Cu2+")
    ins_map_lco = lswt_lco.broadened_spectrum(omega_lco, fwhm_mev=14.0, weights=ins_w_lco)

    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ns.visualization.plot_lswt_spectrum(
        lswt_lco,
        omega_grid=omega_lco,
        intensity=ins_map_lco,
        title=r"La$_2$CuO$_4$ INS $I(\mathbf{Q},\omega)$ (Coldea 2001 eff. $J$)",
        ax=ax1a,
    )
    ax1b.plot(kp_2d_s.distance, exact_2d, "k-", lw=2.0, label="Analytical $4JS\\sqrt{1-\\gamma_q^2}$")
    ax1b.plot(kp_2d_s.distance, res_2d.energies_mev[:, 0], "r--", lw=1.4, label="Colpa LSWT")
    ax1b.set_xticks(kp_2d_s.tick_positions)
    ax1b.set_xticklabels(kp_2d_s.tick_labels)
    ax1b.set_ylabel(r"Energy $\hbar\omega$ [meV]")
    ax1b.set_title(f"2D Square AFM Benchmark (max err = {err_2d:.2e} meV)")
    ax1b.legend(frameon=True)
    fig1.tight_layout()
    fig1.savefig(results_dir / "fig1_la2cuo4_lswt.png", dpi=220, bbox_inches="tight")
    plt.close(fig1)

    # 3. La3Ni2O7 Bilayer Figure 2 (qz=0 Acoustic vs qz*d_perp=pi Optical)
    # ------------------------------------------------------------------
    ham_327 = ns.SpinHamiltonian.la3ni2o7_bilayer_model(J_perp=64.0, J_parallel=3.5)
    sc_327 = ham_327.material.metadata["supercell_matrix"]
    c_327 = float(ham_327.material.lattice[2, 2])
    d_perp_327 = float(ham_327.material.metadata["d_perp_angstrom"])
    kp_ac = square_2d_path(n_per_segment=50, supercell_matrix=sc_327, qz=0.0)
    kp_op = square_2d_path(n_per_segment=50, supercell_matrix=sc_327, qz=c_327 / (2.0 * d_perp_327))
    res_ac = LSWTSolver(ham_327).solve(kp_ac)
    res_op = LSWTSolver(ham_327).solve(kp_op)
    omega_327 = np.linspace(0.0, 90.0, 240)

    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    ns.visualization.plot_lswt_spectrum(
        res_ac, omega_grid=omega_327, fwhm_mev=3.5, title=r"La$_3$Ni$_2$O$_7$ ($q_z d_\perp = 0$: Acoustic)", ax=ax2a
    )
    ns.visualization.plot_lswt_spectrum(
        res_op, omega_grid=omega_327, fwhm_mev=3.5, title=r"La$_3$Ni$_2$O$_7$ ($q_z d_\perp = \pi$: Optical)", ax=ax2b
    )
    ax2b.set_ylabel("")
    fig2.tight_layout()
    fig2.savefig(results_dir / "fig2_la3ni2o7_bilayer_lswt.png", dpi=220, bbox_inches="tight")
    plt.close(fig2)

    # 4. LLG Conservation + FFT S(q, w) vs LSWT Cross-Check (Figure 3)
    # ----------------------------------------------------------------
    ham_llg = ns.SpinHamiltonian.heisenberg_square(J1=10.0, spin=1.0, magnetic_cell="sqrt2")
    sc_llg = ham_llg.material.metadata["supercell_matrix"]
    lx_llg = 8 if quick else 12
    sim_th = ns.LLGSimulator(ham_llg, supercell_size=(lx_llg, lx_llg, 1), dt_ps=0.004, damping=0.05, temperature_K=2.0, seed=42)
    sim_th.thermalize(1000)
    sim_mic = ns.LLGSimulator(
        ham_llg, supercell_size=(lx_llg, lx_llg, 1), dt_ps=0.004, damping=0.0, temperature_K=0.0, initial_spins=sim_th.spins
    )
    dyn = sim_mic.run(n_steps=2000 if quick else 3000, sample_interval=2, store_trajectory=True)
    rel_e_drift = float(np.max(np.abs(dyn.energies_mev - dyn.energies_mev[0])) / abs(dyn.energies_mev[0]))
    assert dyn.max_spin_length_drift < 1e-12
    assert rel_e_drift < 1e-11

    # Build exact on-grid path for the (lx_llg x lx_llg) periodic supercell
    n_half = lx_llg // 2
    q_seg1 = np.column_stack([np.linspace(0.0, 0.5, n_half, endpoint=False), np.zeros(n_half), np.zeros(n_half)])
    q_seg2 = np.column_stack([np.full(n_half + 1, 0.5), np.linspace(0.0, 0.5, n_half + 1, endpoint=True), np.zeros(n_half + 1)])
    q_struct_grid = np.vstack([q_seg1, q_seg2])
    q_mag_grid = q_struct_grid @ sc_llg.T
    # Arc-length distance in structural r.l.u. for clean x-axis ticks
    dq_s = np.diff(q_struct_grid, axis=0)
    dist_fft = np.concatenate([[0.0], np.cumsum(np.linalg.norm(dq_s, axis=1))])
    ticks_fft = [0.0, float(dist_fft[n_half]), float(dist_fft[-1])]
    labels_fft = ["Γ", "X", "M"]

    sqw_fft = compute_dynamical_structure_factor(
        dyn.trajectory, dyn.dt_samp_ps, ham_llg.material, q_rlu=q_mag_grid, window="hann"
    )
    lswt_fft = LSWTSolver(ham_llg).solve(q_mag_grid)

    # Check Parseval sum rule (boxcar)
    fluct = dyn.trajectory - np.mean(dyn.trajectory, axis=0, keepdims=True)
    _, s_stat_f = compute_static_structure_factor(fluct, ham_llg.material, q_rlu=q_mag_grid)
    sqw_box = compute_dynamical_structure_factor(
        dyn.trajectory, dyn.dt_samp_ps, ham_llg.material, q_rlu=q_mag_grid, window="boxcar", positive_only=False
    )
    parseval_err = float(np.max(np.abs(np.sum(sqw_box.s_alpha_beta, axis=1) * sqw_box.delta_e_mev - s_stat_f)))
    assert parseval_err < 1e-9

    # Peak agreement excluding q=0 / q=M zero modes
    nz = lswt_fft.energies_mev[:, 0] > 5.0
    e_pos = sqw_fft.energies_mev[1:]
    w_peaks = e_pos[np.argmax(sqw_fft.s_trace[nz, 1:], axis=1)]
    max_fft_lswt_rel_err = float(np.max(np.abs(w_peaks - lswt_fft.energies_mev[nz, 0]) / lswt_fft.energies_mev[nz, 0]))
    assert max_fft_lswt_rel_err < 0.05

    summary["benchmarks"]["llg_and_fft_sqw"] = {
        "data_category": "analytical_benchmark",
        "max_spin_length_drift": dyn.max_spin_length_drift,
        "relative_energy_drift": rel_e_drift,
        "parseval_boxcar_max_abs_err": parseval_err,
        "fft_vs_lswt_max_rel_peak_err": max_fft_lswt_rel_err,
    }

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    lswt_fft.kpath = KPath(q_rlu=q_mag_grid, distance=dist_fft, tick_positions=ticks_fft, tick_labels=labels_fft, points_rlu=q_mag_grid)
    ns.visualization.plot_dynamical_structure_factor(
        sqw_fft,
        kpath_distance=dist_fft,
        tick_positions=ticks_fft,
        tick_labels=labels_fft,
        lswt_overlay=lswt_fft,
        e_max=48.0,
        title=r"2D AFM: LLG FFT $S(\mathbf{q}, \omega)$ vs Colpa LSWT",
        ax=ax3a,
    )
    ax3b.plot(dyn.times_ps, (dyn.energies_mev - dyn.energies_mev[0]) / abs(dyn.energies_mev[0]), color="navy", lw=1.2)
    ax3b.set_xlabel("Time $t$ [ps]")
    ax3b.set_ylabel(r"Relative Energy Drift $\Delta E / |E_0|$")
    ax3b.set_title(f"Implicit Midpoint Conservation\nmax |$\\Delta|S||$ = {dyn.max_spin_length_drift:.1e}")
    ax3b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig3.tight_layout()
    fig3.savefig(results_dir / "fig3_llg_vs_lswt_sqw.png", dpi=220, bbox_inches="tight")
    plt.close(fig3)

    # 5. Monte Carlo Critical Temperature Benchmarks (2D Ising & 3D Heisenberg, Figure 4)
    # ---------------------------------------------------------------------------------
    ham_ising = ns.SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    tc_onsager = 2.0 / np.log(1.0 + np.sqrt(2.0))
    kbt_2d = np.linspace(2.12, 2.42, 7 if quick else 9)
    scans_2d = {}
    u_2d, u_err_2d = {}, {}
    sizes_2d = (8, 12) if quick else (8, 12, 16)
    for L in sizes_2d:
        mc = MonteCarloSimulator(ham_ising, supercell_size=(L, L, 1), spin_type="ising", seed=100 + L)
        sc = mc.scan_temperatures(kbt_2d / ns.KB_MEV_PER_K, n_therm=1500, n_measure=4500)
        scans_2d[L] = sc
        u_2d[L] = sc.array("binder_cumulant")
        u_err_2d[L] = sc.array("binder_err")
    tc_2d, tc_2d_err, _ = estimate_tc_binder_crossing(kbt_2d, u_2d, u_err_2d)

    ham_3d = ns.SpinHamiltonian.heisenberg_cubic(J1=-1.0, spin=1.0)
    tc_3d_ref = 1.4429
    kbt_3d = np.linspace(1.32, 1.56, 7 if quick else 9)
    scans_3d = {}
    u_3d, u_err_3d = {}, {}
    for L in (6, 8):
        mc = MonteCarloSimulator(ham_3d, supercell_size=(L, L, L), spin_type="heisenberg", seed=200 + L, n_overrelax=2)
        sc = mc.scan_temperatures(kbt_3d / ns.KB_MEV_PER_K, n_therm=1000, n_measure=2500)
        scans_3d[L] = sc
        u_3d[L] = sc.array("binder_cumulant")
        u_err_3d[L] = sc.array("binder_err")
    tc_3d, tc_3d_err, _ = estimate_tc_binder_crossing(kbt_3d, u_3d, u_err_3d)

    summary["benchmarks"]["monte_carlo_tc"] = {
        "data_category": "analytical_benchmark",
        "2d_ising": {
            "tc_est_kbt": tc_2d,
            "tc_err_kbt": tc_2d_err,
            "tc_exact_onsager_kbt": tc_onsager,
            "rel_err": abs(tc_2d - tc_onsager) / tc_onsager,
        },
        "3d_heisenberg": {
            "tc_est_kbt": tc_3d,
            "tc_err_kbt": tc_3d_err,
            "tc_ref_kbt": tc_3d_ref,
            "rel_err": abs(tc_3d - tc_3d_ref) / tc_3d_ref,
        },
    }

    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ns.visualization.plot_binder_crossings(
        scans_2d, tc_ref_kbt=tc_onsager, title="2D Ising Model (Onsager Benchmark)", ax=ax4a
    )
    ns.visualization.plot_binder_crossings(
        scans_3d, tc_ref_kbt=tc_3d_ref, title="3D Heisenberg Model (Cubic Benchmark)", ax=ax4b
    )
    fig4.tight_layout()
    fig4.savefig(results_dir / "fig4_mc_binder_tc.png", dpi=220, bbox_inches="tight")
    plt.close(fig4)

    summary["elapsed_seconds"] = time.perf_counter() - t0
    out_json = results_dir / "phase1_validation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NickelSim Phase 1 validation benchmarks.")
    parser.add_argument("--quick", action="store_true", help="Run reduced grid sizes for fast CI checks.")
    args = parser.parse_args()
    run_validation(quick=args.quick)


if __name__ == "__main__":
    main()
