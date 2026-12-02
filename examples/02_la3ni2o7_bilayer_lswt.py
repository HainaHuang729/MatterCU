"""Example 02: La3Ni2O7 Bilayer Nickelate Strong-J_perp LSWT & q_z Modulation.

Provenance category: published_experiment
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns
from nickelsim.spectroscopy import LSWTSolver, square_2d_path


def main() -> None:
    ham = ns.SpinHamiltonian.la3ni2o7_bilayer_model(J_perp=64.0, J_parallel=3.5)
    sc_mat = ham.material.metadata["supercell_matrix"]
    c_lat = float(ham.material.lattice[2, 2])
    d_perp = float(ham.material.metadata["d_perp_angstrom"])

    kp_ac = square_2d_path(n_per_segment=50, supercell_matrix=sc_mat, qz=0.0)
    kp_op = square_2d_path(n_per_segment=50, supercell_matrix=sc_mat, qz=c_lat / (2.0 * d_perp))

    solver = LSWTSolver(ham)
    res_ac = solver.solve(kp_ac)
    res_op = solver.solve(kp_op)

    print(f"La3Ni2O7 Bilayer Model | Provenance: {ham.metadata['data_category']}")
    print(f"Ref: {ham.metadata['reference']}")
    print(f"Optical gap at Gamma (exact 4*S*sqrt(J_par*J_perp)): {res_ac.energies_mev[0, 2]:.3f} meV")
    print(f"Zone-boundary acoustic / optical max: {np.max(res_ac.energies_mev[:, 0]):.2f} / {np.max(res_ac.energies_mev[:, 2]):.2f} meV")

    out_path = Path(__file__).resolve().parent / "output" / "la3ni2o7_bilayer_qz_pi.png"
    omega = np.linspace(0.0, 90.0, 250)
    ns.visualization.plot_lswt_spectrum(
        res_op,
        omega_grid=omega,
        fwhm_mev=3.5,
        title=r"La$_3$Ni$_2$O$_7$ Bilayer LSWT ($q_z d_\perp = \pi$, Optical Mode Active)",
        save_path=out_path,
    )
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
