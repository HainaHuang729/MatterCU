"""Example 05: Forward Quantum RIXS Pipeline on NdNiO2 and Bilayer La3Ni2O7 (Issue #1).

Demonstrates:
1. Reproduction of infinite-layer NdNiO2 Ni L3-edge RIXS along (H, 0) in pi polarization
   (Lu et al., Science 373, 213 (2021) effective J1 = 63.6 meV, J2 = -10.3 meV; parameter_source="fitted_model").
2. Zero-refit held-out predictions:
   - Out-of-fit sigma polarization cut along (H, 0) and exact I_sigma / I_pi ratio
   - Out-of-fit nodal (H, H) momentum cut in both pi and sigma polarizations
3. Bilayer La3Ni2O7 hybrid e_g RIXS (Chen et al., Nat. Commun. 15, 9597 (2024)) showing
   coherent qz acoustic vs optical selection rules and explicit approximation/missing-channel flags.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

import nickelsim as ns
from nickelsim.rixs import (
    AtomicRIXSModel,
    CollectiveResponse,
    RIXSGeometry,
    ScatteringOperator,
    VirtualSpectrometer,
    geometry_for_inplane_q,
)
from nickelsim.spectroscopy import LSWTSolver


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. NdNiO2 (fitted_model reproduction + held-out pol & q predictions)
    # ------------------------------------------------------------------
    mat_prim = ns.structure.square_lattice_2d(
        a=3.920, c=3.281, spin=0.5, magnetic_cell="primitive", ion_type="Ni1+"
    )
    ham_prim = ns.SpinHamiltonian.from_parameters(
        mat_prim,
        exchange_parameters={"J_parallel": 63.6, "J2": -10.3, "J_perp": 0.0, "r_max": 5.8},
        data_category="published_experiment",
        reference="Lu et al., Science 373, 213 (2021) [NdNiO2 effective J1=63.6, J2=-10.3 meV]",
    )
    sc_mat = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)
    ham_mag = ham_prim.to_magnetic_supercell(sc_mat)

    # Planar Neel spins in the NiO2 plane
    gs_planar = ns.neel_state(ham_mag, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    solver = LSWTSolver(ham_mag, ground_state_sublattices=gs_planar)

    atomic_ni = AtomicRIXSModel.ni_l3_d9(zeta_3d_ev=0.08)
    scat_op = ScatteringOperator(atomic_ni, n_sublattices=ham_mag.n_sub)

    def resp_factory(q_mag_pts: np.ndarray) -> CollectiveResponse:
        lswt = solver.solve(q_mag_pts, temperature_K=20.0)
        return CollectiveResponse.from_lswt(lswt, ham_mag.material)

    spec = VirtualSpectrometer(
        scattering_operator=scat_op,
        collective_response=resp_factory,
        material=ham_mag.material,
        omega_in_ev=853.0,
        two_theta_deg=150.0,
        resolution_fwhm_mev=35.0,
        resolution_kernel="gaussian",
    )

    w_loss = np.linspace(0.0, 320.0, 161)

    # Reproduction cut along (H, 0, 0) in pi polarization (kinematic range H <= ~0.50 at 853 eV)
    h_vals = np.linspace(0.06, 0.48, 22)
    q_h0_struct = np.column_stack([h_vals, np.zeros_like(h_vals), np.zeros_like(h_vals)])
    geoms_h0 = [geometry_for_inplane_q(q, mat_prim, 853.0, 150.0)[0] for q in q_h0_struct]
    q_h0_mag = q_h0_struct @ sc_mat.T

    rixs_h0_pi = spec.measure_map(q_h0_mag, w_loss, pol_in="pi", pol_out="unpolarized", geometries=geoms_h0)
    # Held-out prediction 1: sigma polarization along (H, 0) without refitting
    rixs_h0_sig = spec.measure_map(q_h0_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms_h0)

    # Held-out prediction 2: nodal (H, H) momentum cut in pi and sigma polarizations
    hh_vals = np.linspace(0.05, 0.34, 18)
    q_hh_struct = np.column_stack([hh_vals, hh_vals, np.zeros_like(hh_vals)])
    geoms_hh = [geometry_for_inplane_q(q, mat_prim, 853.0, 150.0)[0] for q in q_hh_struct]
    q_hh_mag = q_hh_struct @ sc_mat.T

    rixs_hh_pi = spec.measure_map(q_hh_mag, w_loss, pol_in="pi", pol_out="unpolarized", geometries=geoms_hh)
    rixs_hh_sig = spec.measure_map(q_hh_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms_hh)

    h5_file = out_dir / "ndnio2_rixs_h0_pi.h5"
    rixs_h0_pi.to_hdf5(h5_file)

    ratio_sig_pi = rixs_h0_sig.integrated_intensity() / np.maximum(rixs_h0_pi.integrated_intensity(), 1e-12)
    print("NdNiO2 Ni L3-edge Forward RIXS (omega_in = 853.0 eV, 2theta = 150 deg, FWHM = 35 meV)")
    print(f"  Parameter source: {rixs_h0_pi.metadata['parameter_source']} | Schema v{rixs_h0_pi.metadata['schema_version']}")
    print(f"  Approximations: {rixs_h0_pi.metadata['approximations']}")
    print(f"  Missing channels: {rixs_h0_pi.metadata['missing_channels']}")
    print(f"  Max rank-(0,1) projection residual: {rixs_h0_pi.metadata['max_projection_residual']:.3e}")
    print(f"  (H,0) grazing-incidence I_sigma/I_pi range: {ratio_sig_pi.min():.2f} -> {ratio_sig_pi.max():.2f}")
    print(f"  Saved HDF5 RIXS map to {h5_file}")

    # ------------------------------------------------------------------
    # 2. Bilayer La3Ni2O7 hybrid e_g RIXS (coherent qz optical/acoustic)
    # ------------------------------------------------------------------
    ham_327 = ns.SpinHamiltonian.la3ni2o7_bilayer_model(J_perp=64.0, J_parallel=3.5)
    sc_327 = ham_327.material.metadata["supercell_matrix"]
    gs_327 = ns.neel_state(ham_327, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    solver_327 = LSWTSolver(ham_327, ground_state_sublattices=gs_327)
    op_327 = ScatteringOperator(AtomicRIXSModel.ni_l3_hybrid_eg(dz2_mixing=0.35), n_sublattices=ham_327.n_sub)

    c_lat = float(ham_327.material.lattice[2, 2])
    d_perp = float(ham_327.material.metadata["d_perp_angstrom"])
    qz_pi = c_lat / (2.0 * d_perp)
    q_327_ac = np.column_stack([h_vals, np.zeros_like(h_vals), np.zeros_like(h_vals)]) @ sc_327.T
    q_327_op = np.column_stack([h_vals, np.zeros_like(h_vals), np.full_like(h_vals, qz_pi)]) @ sc_327.T

    spec_327 = VirtualSpectrometer(
        scattering_operator=op_327,
        collective_response=lambda qm: CollectiveResponse.from_lswt(solver_327.solve(qm, 100.0), ham_327.material),
        material=ham_327.material,
        omega_in_ev=853.0,
        two_theta_deg=150.0,
        resolution_fwhm_mev=30.0,
    )
    w_327 = np.linspace(0.0, 120.0, 121)
    rixs_327_ac = spec_327.measure_map(q_327_ac, w_327, pol_in="pi", pol_out="unpolarized", geometries=geoms_h0)
    rixs_327_op = spec_327.measure_map(q_327_op, w_327, pol_in="pi", pol_out="unpolarized", geometries=geoms_h0)
    print(f"La3Ni2O7 Bilayer peak energy (qz=0 vs qz*d_perp=pi at H=0.06): "
          f"{w_327[np.argmax(rixs_327_ac.intensity[0])]:.1f} vs {w_327[np.argmax(rixs_327_op.intensity[0])]:.1f} meV")


if __name__ == "__main__":
    main()
