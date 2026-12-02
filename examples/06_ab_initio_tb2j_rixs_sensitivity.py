"""Example 06: Independent DFT/Wannier90/TB2J RIXS Prediction & Sensitivity Quantification (Issue #1).

Compares:
- Independent ab-initio pathway: Wannier90 (`ndnio2_wannier90_hr.dat`) -> `ModelDownfolding` crystal field
  + TB2J (`ndnio2_tb2j_exchange.out`) -> `HamiltonianBuilder` (`parameter_source="ab_initio"`)
- Fitted-model pathway: Lu et al., Science 373, 213 (2021) (`J1=63.6, J2=-10.3 meV`, `parameter_source="fitted_model"`)

Quantifies parameter sensitivity (`dE_peak / dJ`, `dI / d(zeta_3d)`) and reports discrepancies without tuning.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns
from nickelsim.electronic import (
    HamiltonianBuilder,
    ModelDownfolding,
    TB2JBond,
    TB2JData,
    parse_tb2j_exchange,
    parse_wannier90_hr,
)
from nickelsim.rixs import (
    AtomicRIXSModel,
    CollectiveResponse,
    ScatteringOperator,
    VirtualSpectrometer,
    compare_ab_initio_vs_fitted,
    geometry_for_inplane_q,
    quantify_rixs_sensitivity,
)
from nickelsim.spectroscopy import LSWTSolver


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    hr = parse_wannier90_hr(root / "data" / "electronic" / "ndnio2_wannier90_hr.dat")
    tb2j_data = parse_tb2j_exchange(root / "data" / "electronic" / "ndnio2_tb2j_exchange.out")
    mat_prim = ns.structure.square_lattice_2d(
        a=3.920, c=3.281, spin=0.5, magnetic_cell="primitive", ion_type="Ni1+"
    )
    sc_mat = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)

    h_vals = np.linspace(0.06, 0.48, 22)
    q_struct = np.column_stack([h_vals, np.zeros_like(h_vals), np.zeros_like(h_vals)])
    geoms = [geometry_for_inplane_q(q, mat_prim, 853.0, 150.0)[0] for q in q_struct]
    q_mag = q_struct @ sc_mat.T
    w_loss = np.linspace(0.0, 260.0, 131)

    # Also inspect 2nd-order Wannier90 4t^2/U_eff downfolding diagnostic
    dx_diag = ModelDownfolding.superexchange_from_wannier(hr, U_eff_ev=5.0, orbital_index="dx2-y2")
    print(
        f"Wannier90 4t^2/U_eff check (U_eff=5.0 eV): max|t|/U={dx_diag['max_t_over_U']:.3f}, "
        f"localized_valid={dx_diag['localized_spin_valid']}, "
        f"J_NN={dx_diag['couplings'][0]['j_mev']:.1f} meV"
    )

    def eval_ab_initio(params: dict[str, float]) -> ns.RIXSSpectrum:
        scaled = TB2JData(
            bonds=[
                TB2JBond(
                    b.sub_a, b.sub_b, b.dR, b.j_iso_mev * params["j_scale"], b.dmi_mev, b.j_ani_mev, b.distance_ang
                )
                for b in tb2j_data.bonds
            ],
            metadata=tb2j_data.metadata,
        )
        ham_m = HamiltonianBuilder.from_tb2j(mat_prim, scaled).to_magnetic_supercell(sc_mat)
        gs_x = ns.neel_state(ham_m, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
        resp = CollectiveResponse.from_lswt(LSWTSolver(ham_m, gs_x).solve(q_mag, 20.0), ham_m.material)
        atomic_m = ModelDownfolding.build_atomic_rixs_model(
            hr,
            configuration="3d9",
            edge_energy_ev=853.0,
            zeta_2p_ev=11.5,
            zeta_3d_ev=params["zeta_3d_ev"],
            gamma_ev=0.30,
        )
        op = ScatteringOperator(atomic_m, n_sublattices=ham_m.n_sub)
        spec = VirtualSpectrometer(op, resp, ham_m.material, 853.0, 150.0, resolution_fwhm_mev=35.0)
        return spec.measure_map(q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms)

    sens = quantify_rixs_sensitivity(
        eval_ab_initio,
        base_params={"j_scale": 1.0, "zeta_3d_ev": 0.08},
        param_uncertainties={"j_scale": 0.20, "zeta_3d_ev": 0.02},
    )

    # Fitted-model reference (Lu et al., Science 2021)
    ham_fit = ns.SpinHamiltonian.from_parameters(
        mat_prim,
        {"J_parallel": 63.6, "J2": -10.3, "J_perp": 0.0, "r_max": 5.8},
        data_category="published_experiment",
        reference="Lu et al., Science 373, 213 (2021)",
    ).to_magnetic_supercell(sc_mat)
    gs_fit = ns.neel_state(ham_fit, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    resp_fit = CollectiveResponse.from_lswt(LSWTSolver(ham_fit, gs_fit).solve(q_mag, 20.0), ham_fit.material)
    op_fit = ScatteringOperator(AtomicRIXSModel.ni_l3_d9(), n_sublattices=ham_fit.n_sub)
    fit_spec = VirtualSpectrometer(op_fit, resp_fit, ham_fit.material, 853.0, 150.0, 35.0).measure_map(
        q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms
    )

    cmp = compare_ab_initio_vs_fitted(sens.baseline_spectrum, fit_spec)
    print("Ab-initio TB2J/Wannier vs Fitted Lu et al. 2021 (reported without tuning):")
    for k, v in cmp.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
