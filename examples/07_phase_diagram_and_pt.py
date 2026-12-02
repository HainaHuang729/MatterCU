"""Example 07: Automated 2D Magnetic Phase Diagram & Parallel Tempering (Phase 2).

Computes the finite-temperature Neel phase boundary of an easy-axis anisotropic
2D square-lattice Heisenberg AFM as a function of single-ion anisotropy |Kz| / J_1
using `PhaseDiagramEngine` + `ParallelTemperingSimulator`.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns


def main() -> None:
    j1 = 10.0  # meV

    def build_anisotropic_afm(kz_ratio: float) -> ns.SpinHamiltonian:
        return ns.SpinHamiltonian.heisenberg_square(
            J1=j1,
            spin=1.0,
            Kz=-float(kz_ratio) * j1,
            magnetic_cell="sqrt2",
        )

    kz_ratios = np.array([0.02, 0.15, 0.35, 0.60, 1.00, 1.50])
    # kBT / J1 in [0.5, 1.8] => kBT in [5.0, 18.0] meV
    kbt_grid = np.linspace(5.0, 18.0, 14)
    temps_K = kbt_grid / ns.KB_MEV_PER_K

    engine = ns.PhaseDiagramEngine(
        hamiltonian_builder=build_anisotropic_afm,
        supercell_size=(12, 12, 1),
        spin_type="heisenberg",
        use_parallel_tempering=True,
        n_workers=3,
        seed=42,
    )
    pd = engine.scan_2d(
        param_name=r"$|K_z| / J_1$",
        param_values=kz_ratios,
        temperatures_K=temps_K,
        n_therm=1000,
        n_measure=2500,
        boundary_method="susceptibility_peak",
    )

    print("2D Easy-Axis Heisenberg AFM Phase Boundary (J1 = 10 meV, S = 1):")
    for b in pd.boundaries:
        print(
            f"  |Kz|/J1 = {b.param_value:.2f}: "
            f"kB*Tc = {b.tc_kbt_mev:.2f} +/- {b.tc_err_kbt_mev:.2f} meV "
            f"(Tc = {b.tc_K:.1f} K, phase = {b.order_phase})"
        )

    out_png = Path(__file__).resolve().parent / "output" / "phase_diagram_kz.png"
    ns.visualization.plot_phase_diagram(
        pd, title="2D Easy-Axis Heisenberg AFM Phase Diagram (Parallel Tempering)", save_path=out_png
    )
    print(f"Saved phase diagram plot to {out_png}")


if __name__ == "__main__":
    main()
