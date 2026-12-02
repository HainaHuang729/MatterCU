"""Example 01: La2CuO4 Linear Spin-Wave Theory & Inelastic Neutron Scattering (Coldea et al., PRL 2001).

Provenance category: published_experiment
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns
from nickelsim.spectroscopy import LSWTSolver, ins_intensity, square_2d_path


def main() -> None:
    ham = ns.SpinHamiltonian.la2cuo4_coldea2001(temperature_label="10K")
    sc_mat = ham.material.metadata["supercell_matrix"]

    kp_struct = square_2d_path(n_per_segment=50)
    kp_mag = square_2d_path(
        n_per_segment=50,
        supercell_matrix=sc_mat,
        reciprocal_lattice=ns.structure.square_lattice_2d(a=3.803, c=13.153, magnetic_cell="primitive").reciprocal_lattice,
    )

    lswt = LSWTSolver(ham).solve(kp_mag)
    omega = np.linspace(0.0, 350.0, 300)
    # Apply Cu2+ magnetic form factor + INS polarization factor
    ins_weights = ins_intensity(
        lswt.s_alpha_beta,
        lswt.q_rlu,
        ham.material.reciprocal_lattice,
        ion="Cu2+",
    )
    ins_map = lswt.broadened_spectrum(omega, fwhm_mev=14.0, weights=ins_weights)

    print(f"La2CuO4 [10K Coldea et al. effective J1=146.3 meV, J2=2.0 meV]")
    print(f"Provenance: {ham.metadata['data_category']} | Ref: {ham.metadata['reference']}")
    print(f"Max magnon energy at (0.5, 0, 0) / (0.25, 0.25, 0): {np.max(lswt.energies_mev):.2f} meV")

    out_path = Path(__file__).resolve().parent / "output" / "la2cuo4_ins_lswt.png"
    ns.visualization.plot_lswt_spectrum(
        lswt,
        omega_grid=omega,
        intensity=ins_map,
        title="La$_2$CuO$_4$ INS Spin-Wave Spectrum (Coldea et al. 2001, effective J)",
        save_path=out_path,
    )
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
