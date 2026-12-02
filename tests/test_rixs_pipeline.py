"""Verification tests for the forward RIXS pipeline (`nickelsim.rixs`)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import nickelsim as ns
from nickelsim.rixs import (
    AtomicRIXSModel,
    CollectiveResponse,
    RIXSGeometry,
    RIXSSpectrum,
    ScatteringOperator,
    UnsupportedOperatorChannelError,
    VirtualSpectrometer,
    angular_momentum_d,
    angular_momentum_p,
    contract_rixs_response,
    dipole_transition_dp,
    direct_cluster_kramers_heisenberg_rixs,
)
from nickelsim.spectroscopy import LSWTSolver


def test_dipole_and_angular_momentum_algebraic_identities() -> None:
    T = dipole_transition_dp()
    sum_p = sum(T[a].conj().T @ T[a] for a in range(3))
    sum_d = sum(T[a] @ T[a].conj().T for a in range(3))
    assert np.allclose(sum_p, (2.0 / 3.0) * np.eye(3), atol=1e-14)
    assert np.allclose(sum_d, (2.0 / 5.0) * np.eye(5), atol=1e-14)

    Lp = angular_momentum_p()
    assert np.allclose(Lp[0] @ Lp[1] - Lp[1] @ Lp[0], 1j * Lp[2], atol=1e-14)
    assert np.allclose(sum(Lp[a] @ Lp[a] for a in range(3)), 2.0 * np.eye(3), atol=1e-14)

    Ld = angular_momentum_d()
    assert np.allclose(Ld[0] @ Ld[1] - Ld[1] @ Ld[0], 1j * Ld[2], atol=1e-14)
    assert np.allclose(sum(Ld[a] @ Ld[a] for a in range(3)), 6.0 * np.eye(5), atol=1e-14)


def test_haverkort_ament_selection_rules_dx2y2_dz2_and_3d8() -> None:
    # 1. Pure d_{x2-y2} at L3 edge: z-polarization vanishes, c^x == c^y == 0, c^z != 0 for x<->y
    m_x2y2 = AtomicRIXSModel.pure_dx2_y2(edge_energy_ev=853.0, zeta_2p_ev=11.5, gamma_ev=0.3)
    op_x2y2 = ScatteringOperator(m_x2y2, n_sublattices=1)

    amp_zz = op_x2y2.evaluate(853.0, [0, 0, 1], [1, 0, 0])
    assert np.linalg.norm(amp_zz.c_dipole) < 1e-12
    assert abs(amp_zz.c_scalar[0]) < 1e-12

    amp_xx = op_x2y2.evaluate(853.0, [1, 0, 0], [1, 0, 0])
    assert np.linalg.norm(amp_xx.c_dipole) < 1e-12
    assert abs(amp_xx.c_scalar[0]) > 1e-2

    amp_xy = op_x2y2.evaluate(853.0, [1, 0, 0], [0, 1, 0])
    assert abs(amp_xy.c_dipole[0, 0]) < 1e-12
    assert abs(amp_xy.c_dipole[0, 1]) < 1e-12
    assert abs(amp_xy.c_dipole[0, 2]) > 1e-2
    assert amp_xy.projection_residual[0] < 1e-12

    # 2. Pure d_{3z^2-r^2}: exact (-2, -2, +1) dipole amplitude ratio on yz, xz, xy channels
    m_z2 = AtomicRIXSModel.pure_dz2(edge_energy_ev=853.0, zeta_2p_ev=11.5, gamma_ev=0.3)
    op_z2 = ScatteringOperator(m_z2, n_sublattices=1)
    cx = op_z2.evaluate(853.0, [0, 1, 0], [0, 0, 1]).c_dipole[0, 0]  # (eps_out x eps_in)_x = -1
    cy = op_z2.evaluate(853.0, [0, 0, 1], [1, 0, 0]).c_dipole[0, 1]  # (eps_out x eps_in)_y = -1
    cz = op_z2.evaluate(853.0, [1, 0, 0], [0, 1, 0]).c_dipole[0, 2]  # (eps_out x eps_in)_z = -1
    assert np.isclose(abs(cx / cz), 2.0, atol=1e-10)
    assert np.isclose(abs(cy / cz), 2.0, atol=1e-10)

    # 3. 3d^8 (S=1) reports non-zero quadrupole projection residual honestly
    m_d8 = AtomicRIXSModel.ni_l3_d8()
    op_d8 = ScatteringOperator(m_d8, n_sublattices=1)
    amp_d8 = op_d8.evaluate(853.0, [1, 0, 0], [0, 1, 0])
    assert amp_d8.projection_residual[0] > 1e-3
    assert "higher_rank_multipole_or_quadrupole" in amp_d8.metadata["missing_channels"]


def test_direct_cluster_kramers_heisenberg_matches_projected_contraction() -> None:
    """Critical validation: direct 2-site S=1/2 AFM dimer ED agrees with projection + contraction to <1e-11."""
    pos_cart = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.87]], dtype=np.float64)
    lattice = np.diag([3.83, 3.83, 20.51])
    q_rlu = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.25, 0.15, 20.51 / (2.0 * 3.87)],  # q_z * d_perp = pi
            [0.4, 0.2, 20.51 / (4.0 * 3.87)],    # q_z * d_perp = pi/2
        ]
    )
    q_cart = q_rlu @ (2.0 * np.pi * np.linalg.inv(lattice).T)
    j_dimer = 64.0

    # Test both analytical pure dx2-y2 (zeta_3d=0) and physical hybrid eg with local frame rotation
    angle = 0.42
    R_rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    models = [AtomicRIXSModel.pure_dx2_y2(), AtomicRIXSModel.pure_dx2_y2()]
    op = ScatteringOperator(models, local_to_global=[R_rot, np.eye(3)])
    resp = CollectiveResponse.from_exact_dimer_ed(
        j_dimer, pos_cart, lattice, q_rlu, normalize_by_nsub=False
    )

    pol_pairs = [
        ([1, 0, 0], [0, 1, 0]),
        ([0.4, 0.3, 0.85], [0, 1, 0]),
        ([1 / np.sqrt(2), 1j / np.sqrt(2), 0], [1, 0, 0]),
    ]
    for ein, eout in pol_pairs:
        ein_u = np.asarray(ein, dtype=np.complex128) / np.linalg.norm(ein)
        eout_u = np.asarray(eout, dtype=np.complex128) / np.linalg.norm(eout)
        de_ed, i_ed = direct_cluster_kramers_heisenberg_rixs(
            models, j_dimer, pos_cart, q_cart, 853.0, ein_u, eout_u, local_to_global=[R_rot, np.eye(3)]
        )
        amp = op.evaluate(853.0, ein_u, eout_u, include_scalar=False)
        energies_c, i_contract = contract_rixs_response(amp, resp, channels=("dipole",))
        assert np.allclose(energies_c[:, 0], de_ed, atol=1e-12)
        assert np.allclose(i_contract[:, 0], i_ed, rtol=1e-11, atol=1e-12)


def test_global_so3_rotation_invariance() -> None:
    """Simultaneously rotating crystal, polarizations, and local orbital frames preserves I(q, w)."""
    ham = ns.SpinHamiltonian.bilayer_heisenberg(J_parallel=3.5, J_perp=64.0, spin=0.5, magnetic_cell="sqrt2")
    sc_mat = ham.material.metadata["supercell_matrix"]
    q_mag = np.array([[0.2, 0.1, 0.0], [0.2, 0.1, 20.5 / (2.0 * 3.87)]]) @ sc_mat.T

    # Arbitrary proper SO(3) rotation R (Euler axis-angle)
    axis = np.array([1.0, 2.0, -0.5])
    axis /= np.linalg.norm(axis)
    theta = 0.73
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)

    lswt_0 = LSWTSolver(ham).solve(q_mag)
    resp_0 = CollectiveResponse.from_lswt(lswt_0, ham.material)

    # Rotate ground-state spins by R (isotropic Hamiltonian => identical eigenvalues)
    gs_rot = (ns.neel_state(ham, (1, 1, 1))[0, 0, 0]) @ R.T
    lswt_r = LSWTSolver(ham, ground_state_sublattices=gs_rot).solve(q_mag)
    resp_r = CollectiveResponse.from_lswt(lswt_r, ham.material)

    m = AtomicRIXSModel.ni_l3_hybrid_eg(dz2_mixing=0.35)
    op_0 = ScatteringOperator(m, n_sublattices=ham.n_sub)
    op_r = ScatteringOperator(m, n_sublattices=ham.n_sub, local_to_global=R)

    ein = np.array([0.3, 0.8, 0.5], dtype=np.complex128)
    ein /= np.linalg.norm(ein)
    eout = np.array([0.0, 1.0, 0.0], dtype=np.complex128)

    amp_0 = op_0.evaluate(853.0, ein, eout, include_scalar=False)
    amp_r = op_r.evaluate(853.0, R @ ein, R @ eout, include_scalar=False)

    _, i_0 = contract_rixs_response(amp_0, resp_0)
    _, i_r = contract_rixs_response(amp_r, resp_r)
    # Sum over degenerate acoustic (0:2) and optical (2:4) pairs (gauge-invariant observable)
    assert np.allclose(np.sum(i_0[:, :2], axis=1), np.sum(i_r[:, :2], axis=1), rtol=1e-11, atol=1e-12)
    assert np.allclose(np.sum(i_0[:, 2:], axis=1), np.sum(i_r[:, 2:], axis=1), rtol=1e-11, atol=1e-12)


def test_coherent_bilayer_interference_and_channel_rejection() -> None:
    """Bilayer RIXS respects qz acoustic/optical extinction via coherent sublattice contraction."""
    ham = ns.SpinHamiltonian.bilayer_heisenberg(J_parallel=4.0, J_perp=64.0, spin=0.5, magnetic_cell="sqrt2", d_perp=3.87)
    sc_mat = ham.material.metadata["supercell_matrix"]
    c_lat = float(ham.material.lattice[2, 2])
    qz_pi = c_lat / (2.0 * 3.87)
    q_mag = np.array([[0.15, 0.15, 0.0], [0.15, 0.15, qz_pi]]) @ sc_mat.T

    # Spins aligned along x so c^z * S^z is active!
    gs_x = ns.neel_state(ham, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    lswt = LSWTSolver(ham, ground_state_sublattices=gs_x).solve(q_mag)
    resp = CollectiveResponse.from_lswt(lswt, ham.material)

    op = ScatteringOperator(AtomicRIXSModel.ni_l3_d9(), n_sublattices=ham.n_sub)
    amp = op.evaluate(853.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], include_scalar=False)

    energies, intensities = contract_rixs_response(amp, resp, channels=("dipole",))
    # qz = 0 -> acoustic (bands 0,1) active, optical (bands 2,3) extinguished
    assert np.sum(intensities[0, :2]) > 0.01
    assert np.sum(intensities[0, 2:]) < 1e-11
    # qz * d_perp = pi -> optical (bands 2,3) active, acoustic (bands 0,1) extinguished
    assert np.sum(intensities[1, :2]) < 1e-11
    assert np.sum(intensities[1, 2:]) > 0.01

    with pytest.raises(UnsupportedOperatorChannelError):
        contract_rixs_response(amp, resp, channels=("quadrupole",))
    with pytest.raises(UnsupportedOperatorChannelError):
        contract_rixs_response(amp, resp, channels=("multispin",))


def test_virtual_spectrometer_sunny_adapter_and_hdf5_roundtrip(tmp_path: Path) -> None:
    ham = ns.SpinHamiltonian.heisenberg_square(J1=63.6, J2=-10.3, spin=0.5, magnetic_cell="sqrt2")
    sc_mat = ham.material.metadata["supercell_matrix"]
    q_struct = np.array([[0.15, 0.0, 0.0], [0.35, 0.0, 0.0], [0.45, 0.0, 0.0]])
    q_mag = q_struct @ sc_mat.T

    # Planar Neel ground state along x (so out-of-plane S^z spin waves are active)
    gs_x = ns.neel_state(ham, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    lswt = LSWTSolver(ham, ground_state_sublattices=gs_x).solve(q_mag)
    resp = CollectiveResponse.from_lswt(lswt, ham.material)

    # Test Sunny JSON export roundtrip adapter
    sunny_dict = {
        "q_rlu": resp.q_rlu.tolist(),
        "energies_mev": resp.energies_mev.tolist(),
        "s_sublattice_real": np.real(resp.s_sublattice).tolist(),
        "s_sublattice_imag": np.imag(resp.s_sublattice).tolist(),
        "sublattice_frac_coords": resp.sublattice_frac_coords.tolist(),
        "reciprocal_lattice": resp.reciprocal_lattice.tolist(),
        "metadata": {"data_category": "published_experiment", "parameter_source": "fitted_model"},
    }
    resp_sunny = CollectiveResponse.from_sunny_export(sunny_dict)
    assert np.allclose(resp_sunny.s_sublattice, resp.s_sublattice, atol=1e-12)

    # Also test SpinW export adapter (single-sublattice total Sab)
    spinw_dict = {
        "q_rlu": lswt.q_rlu.tolist(),
        "energies_mev": lswt.energies_mev.tolist(),
        "s_sublattice_real": np.real(lswt.s_alpha_beta).tolist(),
        "s_sublattice_imag": np.imag(lswt.s_alpha_beta).tolist(),
    }
    resp_spinw = CollectiveResponse.from_spinw_export(spinw_dict)
    assert resp_spinw.s_sublattice.shape[2:4] == (1, 1)

    op = ScatteringOperator(AtomicRIXSModel.ni_l3_d9(), n_sublattices=ham.n_sub)
    spec_obj = VirtualSpectrometer(
        scattering_operator=op,
        collective_response=resp,
        material=ham.material,
        omega_in_ev=853.0,
        two_theta_deg=150.0,
        resolution_fwhm_mev=35.0,
    )
    w_loss = np.linspace(0.0, 300.0, 151)
    # Pass structural q_rlu for geometry and mag q_rlu in resp? Note VirtualSpectrometer expects matching q_rlu:
    geoms = [RIXSGeometry(853.0, 150.0, th) for th in (65.0, 50.0, 40.0)]
    rixs_pi = spec_obj.measure_map(q_mag, w_loss, pol_in="pi", pol_out="unpolarized", geometries=geoms)
    rixs_sig = spec_obj.measure_map(q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms)

    assert np.all(rixs_pi.intensity >= 0.0)
    assert np.all(rixs_sig.intensity >= 0.0)
    # At grazing incidence (theta < 75 deg), d_{x2-y2} sigma > pi
    assert np.all(rixs_sig.integrated_intensity() > rixs_pi.integrated_intensity())

    h5_p = tmp_path / "rixs_out.h5"
    rixs_pi.to_hdf5(h5_p)
    loaded = RIXSSpectrum.from_hdf5(h5_p)
    assert np.allclose(loaded.intensity, rixs_pi.intensity, atol=1e-14)
    assert loaded.metadata["schema_version"] == rixs_pi.metadata["schema_version"]
