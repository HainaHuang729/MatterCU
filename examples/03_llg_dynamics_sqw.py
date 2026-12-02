"""Example 03: Classical LLG Spin Dynamics & FFT S(q, omega) Cross-Checked vs Colpa LSWT.

Provenance category: analytical_benchmark
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns
from nickelsim.spectroscopy import KPath, LSWTSolver, compute_dynamical_structure_factor


def main() -> None:
    j1, spin_s = 10.0, 1.0
    ham = ns.SpinHamiltonian.heisenberg_square(J1=j1, spin=spin_s, magnetic_cell="sqrt2")
    sc_mat = ham.material.metadata["supercell_matrix"]

    # Sample thermal fluctuations at T = 2 K, then evolve microcanonically with Implicit Midpoint LLG
    lx, ly = 12, 12
    sim = ns.LLGSimulator(ham, supercell_size=(lx, ly, 1), dt_ps=0.004, damping=0.05, temperature_K=2.0, seed=42)
    sim.thermalize(1200)

    sim_micro = ns.LLGSimulator(
        ham, supercell_size=(lx, ly, 1), dt_ps=0.004, damping=0.0, temperature_K=0.0, initial_spins=sim.spins
    )
    dyn = sim_micro.run(n_steps=2400, sample_interval=2, store_trajectory=True)
    rel_e_drift = np.max(np.abs(dyn.energies_mev - dyn.energies_mev[0])) / abs(dyn.energies_mev[0])
    print(f"LLG max |S| drift: {dyn.max_spin_length_drift:.3e}, rel energy drift: {rel_e_drift:.3e}")

    # Build exact on-grid path for the (12 x 12) periodic supercell: Gamma -> X -> M
    n_half = lx // 2
    q_seg1 = np.column_stack([np.linspace(0.0, 0.5, n_half, endpoint=False), np.zeros(n_half), np.zeros(n_half)])
    q_seg2 = np.column_stack([np.full(n_half + 1, 0.5), np.linspace(0.0, 0.5, n_half + 1, endpoint=True), np.zeros(n_half + 1)])
    q_struct_grid = np.vstack([q_seg1, q_seg2])
    q_mag_grid = q_struct_grid @ sc_mat.T
    dq_s = np.diff(q_struct_grid, axis=0)
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(dq_s, axis=1))])
    ticks = [0.0, float(dist[n_half]), float(dist[-1])]
    labels = ["Γ", "X", "M"]

    sqw = compute_dynamical_structure_factor(
        dyn.trajectory, dyn.dt_samp_ps, ham.material, q_rlu=q_mag_grid, window="hann"
    )
    lswt = LSWTSolver(ham).solve(q_mag_grid)
    lswt.kpath = KPath(q_rlu=q_mag_grid, distance=dist, tick_positions=ticks, tick_labels=labels, points_rlu=q_mag_grid)

    out_path = Path(__file__).resolve().parent / "output" / "llg_vs_lswt_sqw.png"
    ns.visualization.plot_dynamical_structure_factor(
        sqw,
        kpath_distance=dist,
        tick_positions=ticks,
        tick_labels=labels,
        lswt_overlay=lswt,
        e_max=48.0,
        title=r"2D Square AFM: Classical LLG $S(\mathbf{q}, \omega)$ vs Colpa LSWT",
        save_path=out_path,
    )
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
