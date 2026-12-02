"""Tests for Module F (Part 2): FFT Static/Dynamical Structure Factor & LLG-LSWT Cross-Check."""

from __future__ import annotations

import numpy as np

import nickelsim as ns
from nickelsim.spectroscopy import (
    LSWTSolver,
    compute_dynamical_structure_factor,
    compute_static_structure_factor,
    square_2d_path,
)


def test_static_and_parseval_sum_rules() -> None:
    """Verify total static sum rule and exact discrete Parseval sum rule."""
    ham = ns.SpinHamiltonian.heisenberg_chain(J=-10.0, spin=1.0)
    gs = ns.ferromagnetic_state(ham, supercell_size=(8, 1, 1))
    rng = np.random.default_rng(5)
    init = ns.hamiltonian.normalize_to_spin_lengths(gs + 0.1 * rng.normal(size=gs.shape), ham.spins_mag)

    sim = ns.LLGSimulator(ham, supercell_size=(8, 1, 1), dt_ps=0.005, damping=0.0, initial_spins=init)
    res = sim.run(n_steps=600, sample_interval=2, store_trajectory=True)

    # 1. Total static sum rule for N_sub == 1: (1/N_cell) * sum_q Tr S_static(q) == S^2
    q_grid, s_stat = compute_static_structure_factor(res.trajectory, ham.material)
    total_static = float(np.mean(np.real(np.trace(s_stat, axis1=-2, axis2=-1))))
    assert np.isclose(total_static, 1.0 ** 2, atol=1e-11)

    # 2. Exact Parseval sum rule with boxcar window (positive_only=False)
    q_probe = np.array([[0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    fluct_traj = res.trajectory - np.mean(res.trajectory, axis=0, keepdims=True)
    _, s_stat_fluct = compute_static_structure_factor(fluct_traj, ham.material, q_rlu=q_probe)
    sqw = compute_dynamical_structure_factor(
        res.trajectory,
        res.dt_samp_ps,
        ham.material,
        q_rlu=q_probe,
        window="boxcar",
        positive_only=False,
        subtract_static_mean=True,
    )
    integrated = np.sum(sqw.s_alpha_beta, axis=1) * sqw.delta_e_mev
    assert np.allclose(integrated, s_stat_fluct, rtol=1e-10, atol=1e-10)


def test_low_temp_llg_fft_matches_analytical_lswt_dispersion() -> None:
    """Cross-check: 2D square AFM classical LLG FFT peak energies match Colpa LSWT dispersion."""
    j1, spin_s = 10.0, 1.0
    ham = ns.SpinHamiltonian.heisenberg_square(J1=j1, spin=spin_s, magnetic_cell="sqrt2")
    sc_mat = ham.material.metadata["supercell_matrix"]

    # Supercell (8, 8, 1) of sqrt2 cell has exact grid points along (h, 0, 0) and (h, h, 0) in structural rlu
    # Note: structural (0.5, 0, 0) -> mag (0.5, 0.5, 0) [on 8x8 grid!]; structural (0.25, 0.25, 0) -> mag (0.5, 0, 0)
    q_struct = np.array(
        [
            [0.25, 0.0, 0.0],
            [0.50, 0.0, 0.0],
            [0.25, 0.25, 0.0],
            [0.375, 0.375, 0.0],
        ]
    )
    q_mag = q_struct @ sc_mat.T

    # Analytical / LSWT reference
    lswt = LSWTSolver(ham).solve(q_mag)
    w_lswt = lswt.energies_mev[:, 0]

    # Thermalize gently at low T = 2.0 K (kBT = 0.17 meV << J S^2 = 10 meV), then run undamped LLG
    sim = ns.LLGSimulator(ham, supercell_size=(8, 8, 1), dt_ps=0.004, damping=0.05, temperature_K=2.0, seed=42)
    sim.thermalize(1200)
    # Switch to undamped microcanonical evolution for sharp delta-like magnon peaks
    sim_micro = ns.LLGSimulator(
        ham, supercell_size=(8, 8, 1), dt_ps=0.004, damping=0.0, temperature_K=0.0, initial_spins=sim.spins
    )
    dyn = sim_micro.run(n_steps=2500, sample_interval=2, store_trajectory=True)

    sqw = compute_dynamical_structure_factor(
        dyn.trajectory, dyn.dt_samp_ps, ham.material, q_rlu=q_mag, window="hann", positive_only=True
    )
    # Find peak energy at each q (skipping k=0 elastic bin)
    e_axis = sqw.energies_mev[1:]
    spec = sqw.s_trace[:, 1:]
    w_fft = e_axis[np.argmax(spec, axis=1)]

    rel_err = np.abs(w_fft - w_lswt) / w_lswt
    assert np.all(rel_err < 0.05), f"FFT peaks {w_fft} vs LSWT {w_lswt}, rel_err={rel_err}"
