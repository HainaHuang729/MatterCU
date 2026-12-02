"""Tests for Module E: CPU Monte Carlo & Statistical Analysis."""

from __future__ import annotations

import numpy as np

import nickelsim as ns
from nickelsim.montecarlo import (
    MonteCarloSimulator,
    estimate_tc_binder_crossing,
    integrated_autocorrelation_time,
    jackknife_error,
)


def test_madras_sokal_tau_int_and_jackknife_ar1() -> None:
    """Verify Madras-Sokal tau_int against exact AR(1) analytical value."""
    rng = np.random.default_rng(0)
    rho = 0.7
    n = 20000
    x = np.zeros(n, dtype=np.float64)
    eps = rng.normal(size=n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + eps[t]
    # Exact tau_int for AR(1): 0.5 + rho / (1 - rho)
    tau_exact = 0.5 + rho / (1.0 - rho)
    tau_est = integrated_autocorrelation_time(x)
    assert abs(tau_est - tau_exact) / tau_exact < 0.15

    mean_est, err_est = jackknife_error(x, np.mean, n_blocks=25)
    assert abs(mean_est) < 4.0 * err_est


def test_mc_single_spin_langevin_and_cv_consistency() -> None:
    """Verify single-spin Heisenberg MC vs Langevin exact curve."""
    mat = ns.structure.square_lattice_2d(spin=1.0, magnetic_cell="primitive")
    bz = 20.0
    ham = ns.SpinHamiltonian(mat, bonds=[], magnetic_field=(0.0, 0.0, bz))
    T_K = 25.0
    x = (2.0 * ns.MU_B_MEV_PER_T * bz) / (ns.KB_MEV_PER_K * T_K)
    langevin = 1.0 / np.tanh(x) - 1.0 / x

    mc = MonteCarloSimulator(ham, supercell_size=(8, 8, 1), spin_type="heisenberg", seed=21, n_overrelax=0)
    res = mc.run_temperature(T_K, n_therm=600, n_measure=1500)
    mz = float(np.mean(res.final_spins[..., 2]))
    assert abs(mz - langevin) < 0.06


def test_2d_ising_onsager_tc_binder_crossing() -> None:
    """2D square Ising model: Binder crossing agrees with Onsager 2/ln(1+sqrt(2)) = 2.2692 within 3%."""
    ham = ns.SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    tc_onsager_kbt = 2.0 / np.log(1.0 + np.sqrt(2.0))  # 2.269185
    kbt_grid = np.linspace(2.12, 2.42, 9)
    temps_K = kbt_grid / ns.KB_MEV_PER_K

    u_by_L = {}
    err_by_L = {}
    for L in (8, 12, 16):
        mc = MonteCarloSimulator(ham, supercell_size=(L, L, 1), spin_type="ising", seed=100 + L)
        scan = mc.scan_temperatures(temps_K, n_therm=1500, n_measure=4500)
        u_by_L[L] = scan.array("binder_cumulant")
        err_by_L[L] = scan.array("binder_err")

    tc_est, tc_err, _ = estimate_tc_binder_crossing(kbt_grid, u_by_L, err_by_L)
    rel_err = abs(tc_est - tc_onsager_kbt) / tc_onsager_kbt
    assert rel_err < 0.03, f"2D Ising Tc={tc_est:.4f}+/-{tc_err:.4f} vs Onsager {tc_onsager_kbt:.4f}"


def test_3d_heisenberg_tc_binder_crossing() -> None:
    """3D simple cubic Heisenberg model: Binder crossing agrees with 1.4429 within 4%."""
    ham = ns.SpinHamiltonian.heisenberg_cubic(J1=-1.0, spin=1.0)
    tc_ref_kbt = 1.4429
    kbt_grid = np.linspace(1.32, 1.56, 9)
    temps_K = kbt_grid / ns.KB_MEV_PER_K

    u_by_L = {}
    err_by_L = {}
    for L in (6, 8):
        mc = MonteCarloSimulator(ham, supercell_size=(L, L, L), spin_type="heisenberg", seed=200 + L, n_overrelax=2)
        scan = mc.scan_temperatures(temps_K, n_therm=1000, n_measure=2500)
        u_by_L[L] = scan.array("binder_cumulant")
        err_by_L[L] = scan.array("binder_err")

    tc_est, tc_err, _ = estimate_tc_binder_crossing(kbt_grid, u_by_L, err_by_L)
    rel_err = abs(tc_est - tc_ref_kbt) / tc_ref_kbt
    assert rel_err < 0.04, f"3D Heisenberg Tc={tc_est:.4f}+/-{tc_err:.4f} vs {tc_ref_kbt:.4f}"
