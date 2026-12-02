"""Tests for Module F (Part 1): General Colpa Linear Spin-Wave Theory (LSWT)."""

from __future__ import annotations

import numpy as np
import pytest

import nickelsim as ns
from nickelsim.spectroscopy import KPath, LSWTSolver, UnstableMagneticStateError, square_2d_path


def test_1d_fm_chain_exact_dispersion_and_sum_rule() -> None:
    """1D FM Heisenberg chain: w(q) = 2|J|S(1 - cos(2pi q)) and Sxx + Syy == S."""
    j_fm, spin_s = -12.5, 1.5
    ham = ns.SpinHamiltonian.heisenberg_chain(J=j_fm, spin=spin_s)
    gs = ns.ferromagnetic_state(ham, supercell_size=(1, 1, 1))[0, 0, 0]
    solver = LSWTSolver(ham, ground_state_sublattices=gs)

    q_pts = np.column_stack([np.linspace(0.0, 1.0, 51), np.zeros(51), np.zeros(51)])
    res = solver.solve(q_pts)

    exact_w = 2.0 * abs(j_fm) * spin_s * (1.0 - np.cos(2.0 * np.pi * q_pts[:, 0]))
    assert np.allclose(res.energies_mev[:, 0], exact_w, atol=1e-10)
    # Transverse spectral sum S^{xx} + S^{yy} == S everywhere
    assert np.allclose(res.s_trace[:, 0], spin_s, atol=1e-10)


def test_2d_square_neel_afm_exact_dispersion_and_weights() -> None:
    """2D square Neel AFM: w(q) = 4JS sqrt(1 - gamma_q^2) to machine precision."""
    j1, spin_s = 146.3, 0.5
    ham = ns.SpinHamiltonian.heisenberg_square(J1=j1, spin=spin_s, magnetic_cell="sqrt2")
    sc_mat = ham.material.metadata["supercell_matrix"]

    kp_struct = square_2d_path(n_per_segment=30)
    kp_mag = square_2d_path(n_per_segment=30, supercell_matrix=sc_mat)

    solver = LSWTSolver(ham)
    res = solver.solve(kp_mag)

    gamma_q = 0.5 * (
        np.cos(2.0 * np.pi * kp_struct.q_rlu[:, 0])
        + np.cos(2.0 * np.pi * kp_struct.q_rlu[:, 1])
    )
    exact_w = 4.0 * j1 * spin_s * np.sqrt(np.maximum(1.0 - gamma_q ** 2, 0.0))

    # Both degenerate magnon branches must match exact_w
    assert np.allclose(res.energies_mev[:, 0], exact_w, atol=1e-9)
    assert np.allclose(res.energies_mev[:, 1], exact_w, atol=1e-9)

    # Spectral weight vanishes at Gamma=(0,0,0) and peaks strongly near M=(0.5,0.5,0)
    gamma_idx = 0
    m_idx = int(np.argmin(np.linalg.norm(kp_struct.q_rlu - np.array([0.5, 0.5, 0.0]), axis=1)))
    assert np.sum(res.s_trace[gamma_idx]) < 1e-4
    assert np.sum(res.s_trace[m_idx]) > 10.0


def test_bilayer_heisenberg_exact_acoustic_optical_and_qz_modulation() -> None:
    """Bilayer Heisenberg AFM: exact w_pm(q), optical gap 4S*sqrt(J_par*J_perp), and qz intensity."""
    j_par, j_perp, spin_s, d_perp = 4.0, 64.0, 0.5, 3.87
    ham = ns.SpinHamiltonian.bilayer_heisenberg(
        J_parallel=j_par, J_perp=j_perp, spin=spin_s, magnetic_cell="sqrt2", d_perp=d_perp
    )
    sc_mat = ham.material.metadata["supercell_matrix"]
    c_lat = float(ham.material.lattice[2, 2])

    kp_struct = square_2d_path(n_per_segment=25)
    kp_mag = square_2d_path(n_per_segment=25, supercell_matrix=sc_mat)
    res = LSWTSolver(ham).solve(kp_mag)

    gamma_q = 0.5 * (
        np.cos(2.0 * np.pi * kp_struct.q_rlu[:, 0])
        + np.cos(2.0 * np.pi * kp_struct.q_rlu[:, 1])
    )
    w_ac = spin_s * np.sqrt(
        np.maximum((4.0 * j_par + j_perp) ** 2 - (4.0 * j_par * gamma_q + j_perp) ** 2, 0.0)
    )
    w_op = spin_s * np.sqrt(
        np.maximum((4.0 * j_par + j_perp) ** 2 - (4.0 * j_par * gamma_q - j_perp) ** 2, 0.0)
    )
    exact_sorted = np.sort(np.column_stack([w_ac, w_ac, w_op, w_op]), axis=1)
    assert np.allclose(res.energies_mev, exact_sorted, atol=1e-9)

    # Optical gap at Gamma (0, 0, 0): 4 * S * sqrt(J_par * J_perp)
    expected_gap = 4.0 * spin_s * np.sqrt(j_par * j_perp)
    assert np.isclose(res.energies_mev[0, 2], expected_gap, atol=1e-9)

    # Check qz modulation at (0.15, 0.15, qz) where acoustic and optical bands are non-degenerate:
    # q_z * d_perp = 0 => pure acoustic; q_z * d_perp = pi (qz = c / (2*d_perp)) => pure optical
    qz_pi = c_lat / (2.0 * d_perp)
    q_test_struct = np.array([[0.15, 0.15, 0.0], [0.15, 0.15, qz_pi]])
    q_test_mag = q_test_struct @ sc_mat.T
    res_qz = LSWTSolver(ham).solve(q_test_mag)

    # At qz = 0: acoustic (bands 0,1) active, optical (bands 2,3) suppressed
    assert np.sum(res_qz.s_trace[0, :2]) > 0.05
    assert np.sum(res_qz.s_trace[0, 2:]) < 1e-10
    # At qz * d_perp = pi: optical (bands 2,3) active, acoustic (bands 0,1) suppressed
    assert np.sum(res_qz.s_trace[1, :2]) < 1e-10
    assert np.sum(res_qz.s_trace[1, 2:]) > 0.05


def test_trilayer_heisenberg_exact_gamma_modes() -> None:
    """Trilayer Heisenberg AFM at Gamma: exact w1=0, w2=S*sqrt(Jp(8J+Jp)), w3=S*sqrt(Jp(24J+Jp))."""
    j_par, j_perp, spin_s = 5.0, 50.0, 0.5
    ham = ns.SpinHamiltonian.trilayer_heisenberg(
        J_parallel=j_par, J_perp=j_perp, spin=spin_s, magnetic_cell="sqrt2"
    )
    res = LSWTSolver(ham).solve(np.array([[0.0, 0.0, 0.0]]))
    w_modes = np.unique(np.round(res.energies_mev[0], 7))

    w1 = 0.0
    w2 = spin_s * np.sqrt(j_perp * (8.0 * j_par + j_perp))
    w3 = spin_s * np.sqrt(j_perp * (24.0 * j_par + j_perp))
    assert np.allclose(w_modes, np.array([w1, w2, w3]), atol=1e-6)


def test_zeeman_and_easy_axis_anisotropy_gap_and_instability_detection() -> None:
    """FM with easy-axis Kz < 0 and field Bz > 0 has exact gap w(0) = 2|Kz|S + g*mu_B*B."""
    kz, bz, spin_s = -1.5, 5.0, 1.0
    ham = ns.SpinHamiltonian.heisenberg_chain(J=-10.0, spin=spin_s, Kz=kz)
    # Rebuild with external magnetic field along z
    ham_b = ns.SpinHamiltonian(
        ham.material,
        bonds=ham.bonds,
        anisotropy=ham.anisotropy,
        magnetic_field=(0.0, 0.0, bz),
    )
    gs = ns.ferromagnetic_state(ham_b, supercell_size=(1, 1, 1))[0, 0, 0]
    res = LSWTSolver(ham_b, ground_state_sublattices=gs).solve(np.array([[0.0, 0.0, 0.0]]))
    expected_gap = 2.0 * abs(kz) * spin_s + 2.0 * ns.MU_B_MEV_PER_T * bz
    assert np.isclose(res.energies_mev[0, 0], expected_gap, atol=1e-10)

    # Check unstable FM state on an AFM Hamiltonian raises UnstableMagneticStateError
    afm = ns.SpinHamiltonian.heisenberg_square(J1=10.0, spin=0.5, magnetic_cell="sqrt2")
    bad_gs = ns.ferromagnetic_state(afm, supercell_size=(1, 1, 1))[0, 0, 0]
    with pytest.raises(UnstableMagneticStateError):
        LSWTSolver(afm, ground_state_sublattices=bad_gs).solve(np.array([[0.1, 0.1, 0.0]]))
