"""Example 04: Monte Carlo Finite-Size Scaling & Binder Cumulant Critical Temperature.

Provenance category: analytical_benchmark
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns
from nickelsim.montecarlo import MonteCarloSimulator, estimate_tc_binder_crossing


def main() -> None:
    ham = ns.SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    tc_onsager = 2.0 / np.log(1.0 + np.sqrt(2.0))
    kbt_grid = np.linspace(2.0, 2.55, 11)
    temps_K = kbt_grid / ns.KB_MEV_PER_K

    scans = {}
    u_by_L = {}
    err_by_L = {}
    for L in (8, 12, 16):
        mc = MonteCarloSimulator(ham, supercell_size=(L, L, 1), spin_type="ising", seed=100 + L)
        scan = mc.scan_temperatures(temps_K, n_therm=1000, n_measure=2500)
        scans[L] = scan
        u_by_L[L] = scan.array("binder_cumulant")
        err_by_L[L] = scan.array("binder_err")

    tc_est, tc_err, crossings = estimate_tc_binder_crossing(kbt_grid, u_by_L, err_by_L)
    print(f"2D Ising Binder Crossing: kB*Tc/J = {tc_est:.4f} +/- {tc_err:.4f} (Onsager exact: {tc_onsager:.4f})")
    for l1, l2, tc in crossings:
        print(f"  Pair ({l1}, {l2}): {tc:.4f}")

    out_path = Path(__file__).resolve().parent / "output" / "ising_2d_binder_crossing.png"
    ns.visualization.plot_binder_crossings(
        scans, tc_ref_kbt=tc_onsager, title="2D Ising Model Binder Cumulant Crossing", save_path=out_path
    )
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
