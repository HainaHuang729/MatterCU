"""Tests for Module D: Classical & Stochastic LLG Spin Dynamics."""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns


def test_implicit_midpoint_conservation_and_larmor_convergence() -> None:
    """Verify |S| conservation (<1e-13), energy conservation (<1e-12), and O(dt^2) accuracy."""
    # 1. Multi-spin interacting bilayer AFM undamped evolution
    ham = ns.SpinHamiltonian.bilayer_heisenberg(J_parallel=5.0, J_perp=40.0, spin=0.5, magnetic_cell="sqrt2")
    gs = ns.neel_state(ham, supercell_size=(4, 4, 1))
    rng = np.random.default_rng(10)
    init = ns.hamiltonian.normalize_to_spin_lengths(gs + 0.15 * rng.normal(size=gs.shape), ham.spins_mag)

    sim = ns.LLGSimulator(ham, supercell_size=(4, 4, 1), dt_ps=0.002, damping=0.0, initial_spins=init)
    res = sim.run(n_steps=400, sample_interval=10, store_trajectory=False)
    rel_e_drift = np.max(np.abs(res.energies_mev - res.energies_mev[0])) / abs(res.energies_mev[0])
    assert res.max_spin_length_drift < 1e-13
    assert rel_e_drift < 1e-12

    # 2. Damped relaxation decreases energy monotonically
    sim_d = ns.LLGSimulator(ham, supercell_size=(4, 4, 1), dt_ps=0.002, damping=0.2, initial_spins=init)
    res_d = sim_d.run(n_steps=200, sample_interval=10, store_trajectory=False)
    assert res_d.max_spin_length_drift < 1e-13
    assert np.all(np.diff(res_d.energies_mev) <= 1e-11)

    # 3. Single-spin Larmor precession O(dt^2) timestep convergence
    mat_single = ns.structure.square_lattice_2d(spin=1.0, magnetic_cell="primitive")
    bz = 10.0  # T
    ham_larmor = ns.SpinHamiltonian(mat_single, bonds=[], magnetic_field=(0.0, 0.0, bz))
    s_init = np.zeros((1, 1, 1, 1, 3), dtype=np.float64)
    s_init[0, 0, 0, 0] = np.array([1.0, 0.0, 0.0])

    h_z = 2.0 * ns.MU_B_MEV_PER_T * bz
    omega = h_z / ns.HBAR_MEV_PS
    t_total = 1.0  # ps

    errs = []
    for dt in (0.04, 0.02, 0.01):
        n_steps = int(round(t_total / dt))
        s_sim = ns.LLGSimulator(ham_larmor, supercell_size=(1, 1, 1), dt_ps=dt, damping=0.0, initial_spins=s_init)
        out = s_sim.run(n_steps=n_steps, sample_interval=n_steps, store_trajectory=False)
        s_final = out.final_spins[0, 0, 0, 0]
        # Exact solution of dS/dt = -(1/hbar) S x B_z: S_x(t) = cos(wt), S_y(t) = sin(wt)
        s_exact = np.array([np.cos(omega * t_total), np.sin(omega * t_total), 0.0])
        errs.append(float(np.linalg.norm(s_final - s_exact)))

    # Order 2 => halving dt reduces error by ~4x
    assert errs[0] / errs[1] > 3.8
    assert errs[1] / errs[2] > 3.8


def test_stochastic_llg_langevin_thermal_equilibrium() -> None:
    """Single spin in external field under SLLG matches exact Langevin magnetization."""
    mat = ns.structure.square_lattice_2d(spin=1.0, magnetic_cell="primitive")
    bz = 20.0
    ham = ns.SpinHamiltonian(mat, bonds=[], magnetic_field=(0.0, 0.0, bz))
    T_K = 20.0
    beta = 1.0 / (ns.KB_MEV_PER_K * T_K)
    h_z = 2.0 * ns.MU_B_MEV_PER_T * bz
    x = beta * h_z * 1.0
    langevin_exact = 1.0 / np.tanh(x) - 1.0 / x

    # Ensemble of 64 independent non-interacting spins in (8, 8, 1) supercell
    sim = ns.LLGSimulator(ham, supercell_size=(8, 8, 1), dt_ps=0.005, damping=0.25, temperature_K=T_K, seed=99)
    sim.thermalize(1500)
    res = sim.run(n_steps=4000, sample_interval=10, store_trajectory=False)
    mz_mean = float(np.mean(res.magnetization[:, 2]))
    mz_std = float(np.std(res.magnetization[:, 2], ddof=1) / np.sqrt(len(res.magnetization) / 5.0))
    assert abs(mz_mean - langevin_exact) < max(0.05, 4.0 * mz_std)


def test_hdf5_checkpoint_restart_bit_exact(tmp_path: Path) -> None:
    """Save checkpoint mid-run, reload, and verify exact bit-identical trajectory continuation."""
    ham = ns.SpinHamiltonian.heisenberg_square(J1=10.0, spin=0.5, magnetic_cell="sqrt2")
    sim1 = ns.LLGSimulator(ham, supercell_size=(4, 4, 1), dt_ps=0.002, damping=0.1, temperature_K=20.0, seed=11)
    sim1.run(n_steps=50, store_trajectory=False)

    ckpt = tmp_path / "llg_ckpt.h5"
    sim1.save_checkpoint(ckpt)
    res1 = sim1.run(n_steps=50, sample_interval=10, store_trajectory=True)

    sim2 = ns.LLGSimulator(ham, supercell_size=(4, 4, 1), dt_ps=0.002, damping=0.1, temperature_K=20.0, seed=999)
    sim2.load_checkpoint(ckpt)
    res2 = sim2.run(n_steps=50, sample_interval=10, store_trajectory=True)

    assert np.array_equal(res1.final_spins, res2.final_spins)
    assert np.array_equal(res1.energies_mev, res2.energies_mev)
