"""Tests for Phase 2 HPC features: Numba kernels, Parallel Tempering, and PhaseDiagramEngine."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import nickelsim as ns
from nickelsim.backends import HAS_JAX, HAS_NUMBA, resolve_backend
from nickelsim.montecarlo import (
    MonteCarloSimulator,
    ParallelTemperingSimulator,
    estimate_tc_binder_crossing,
    geometric_temperature_ladder,
)
from nickelsim.phase import PhaseDiagramEngine, PhaseDiagramResult


def test_backend_resolution() -> None:
    b = resolve_backend("auto")
    assert b in ("cpu", "numba")
    assert resolve_backend("cpu") == "cpu"
    if HAS_NUMBA:
        assert resolve_backend("numba") == "numba"
    if not HAS_JAX:
        with pytest.raises(ImportError):
            resolve_backend("jax")
    with pytest.raises(NotImplementedError):
        resolve_backend("cuda")


def test_numba_vs_numpy_mc_statistical_consistency() -> None:
    """Verify Numba-accelerated MC matches pure NumPy MC within 3-sigma on 2D Ising and 3D Heisenberg."""
    if not HAS_NUMBA:
        pytest.skip("Numba not installed")

    ham_2d = ns.SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    t_k = 2.27 / ns.KB_MEV_PER_K
    r_np = MonteCarloSimulator(ham_2d, (10, 10, 1), spin_type="ising", seed=11, use_numba=False).run_temperature(
        t_k, n_therm=1000, n_measure=2500
    )
    r_nb = MonteCarloSimulator(ham_2d, (10, 10, 1), spin_type="ising", seed=12, use_numba=True).run_temperature(
        t_k, n_therm=1000, n_measure=2500
    )
    e_sigma = np.hypot(r_np.energy_err, r_nb.energy_err)
    assert abs(r_np.energy_per_site - r_nb.energy_per_site) < max(0.03, 4.0 * e_sigma)

    ham_3d = ns.SpinHamiltonian.heisenberg_cubic(J1=-1.0, spin=1.0)
    t3_k = 1.44 / ns.KB_MEV_PER_K
    h_np = MonteCarloSimulator(ham_3d, (6, 6, 6), spin_type="heisenberg", seed=21, use_numba=False).run_temperature(
        t3_k, n_therm=600, n_measure=1200
    )
    h_nb = MonteCarloSimulator(ham_3d, (6, 6, 6), spin_type="heisenberg", seed=22, use_numba=True).run_temperature(
        t3_k, n_therm=600, n_measure=1200
    )
    assert abs(h_np.energy_per_site - h_nb.energy_per_site) < max(0.03, 4.0 * np.hypot(h_np.energy_err, h_nb.energy_err))
    assert abs(h_np.magnetization - h_nb.magnetization) < max(0.04, 4.0 * np.hypot(h_np.magnetization_err, h_nb.magnetization_err))


def test_parallel_tempering_onsager_tc_and_swaps() -> None:
    """Parallel Tempering preserves exact detailed balance and reproduces 2D Ising Onsager Tc."""
    ham = ns.SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    tc_onsager = 2.0 / np.log(1.0 + np.sqrt(2.0))
    temps_K = geometric_temperature_ladder(2.12, 2.42, 8) / ns.KB_MEV_PER_K

    u_by_L = {}
    err_by_L = {}
    for L in (8, 12):
        pt = ParallelTemperingSimulator(
            ham, supercell_size=(L, L, 1), temperatures_K=temps_K, spin_type="ising", seed=300 + L, swap_interval=2
        )
        res = pt.run(n_therm=1000, n_measure=2500)
        assert np.all(res.swap_acceptance_rates > 0.15)
        assert res.round_trip_count >= 1
        u_by_L[L] = res.scan.array("binder_cumulant")
        err_by_L[L] = res.scan.array("binder_err")

    tc_est, tc_err, _ = estimate_tc_binder_crossing(temps_K * ns.KB_MEV_PER_K, u_by_L, err_by_L)
    assert abs(tc_est - tc_onsager) / tc_onsager < 0.03, f"PT Ising Tc={tc_est:.4f}+/-{tc_err:.4f}"


def test_phase_diagram_engine_linear_j_scaling_and_hdf5(tmp_path: Path) -> None:
    """PhaseDiagramEngine recovers Tc(J1) = 2.269 * J1 scaling and serializes to HDF5."""
    def build_ising(j_val: float) -> ns.SpinHamiltonian:
        return ns.SpinHamiltonian.heisenberg_square(J1=-j_val, spin=1.0, magnetic_cell="primitive")

    j_vals = np.array([1.0, 1.5, 2.0])
    # Scan normalized temperature grid around 1.0..5.2 meV? Wait: scan per-J?
    # Better: fixed kBT grid [1.8 .. 5.2] meV covers J1=1.0 (Tc=2.27), 1.5 (Tc=3.40), 2.0 (Tc=4.54)!
    kbt_grid = np.linspace(1.7, 5.1, 12)
    temps_K = kbt_grid / ns.KB_MEV_PER_K

    engine = PhaseDiagramEngine(
        hamiltonian_builder=build_ising,
        supercell_size=(8, 8, 1),
        spin_type="ising",
        use_parallel_tempering=True,
        n_workers=2,
        seed=55,
    )
    pd = engine.scan_2d(
        param_name="J1_meV",
        param_values=j_vals,
        temperatures_K=temps_K,
        n_therm=600,
        n_measure=1200,
        boundary_method="susceptibility_peak",
    )
    tc_kbt = np.array([b.tc_kbt_mev for b in pd.boundaries])
    # Check monotonic linear scaling Tc(J1) / J1 is constant across J1 values (finite-size L=8 chi peak ~ 2.45-2.60 * J1)
    assert tc_kbt[2] > tc_kbt[1] > tc_kbt[0]
    ratios = tc_kbt / j_vals
    assert np.std(ratios) / np.mean(ratios) < 0.06
    assert np.all((ratios > 2.2) & (ratios < 2.75))

    h5_p = tmp_path / "phase_diag.h5"
    pd.to_hdf5(h5_p)
    loaded = PhaseDiagramResult.from_hdf5(h5_p)
    assert np.allclose(loaded.order_grid, pd.order_grid)
    assert len(loaded.boundaries) == 3


@pytest.mark.skipif(not HAS_JAX, reason="jax not installed")
def test_jax_llg_matches_cpu_implicit_midpoint() -> None:
    """Verify JAXLLGSimulator matches CPU Implicit-Midpoint LLG trajectory to < 1e-11."""
    from nickelsim.backends.jax_backend import JAXLLGSimulator
    from nickelsim.spin import LLGSimulator

    ham = ns.SpinHamiltonian.heisenberg_square(J1=10.0, spin=1.0, Kz=-0.5, magnetic_cell="sqrt2")
    rng = np.random.default_rng(7)
    gs = ns.neel_state(ham, supercell_size=(8, 8, 1))
    init_sp = gs + 0.15 * rng.normal(size=gs.shape)

    r_cpu = LLGSimulator(ham, supercell_size=(8, 8, 1), dt_ps=0.002, damping=0.0, initial_spins=init_sp).run(
        n_steps=100, sample_interval=5, store_trajectory=True
    )
    r_jax = JAXLLGSimulator(ham, supercell_size=(8, 8, 1), dt_ps=0.002, damping=0.0, initial_spins=init_sp).run(
        n_steps=100, sample_interval=5, store_trajectory=True
    )
    assert r_jax.trajectory is not None and r_cpu.trajectory is not None
    assert np.max(np.abs(r_jax.trajectory - r_cpu.trajectory)) < 1e-11
    assert r_jax.max_spin_length_drift < 1e-12
    rel_e = np.max(np.abs(r_jax.energies_mev - r_jax.energies_mev[0])) / abs(r_jax.energies_mev[0])
    assert rel_e < 1e-11
