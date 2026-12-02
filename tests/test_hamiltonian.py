"""Tests for Module C: Spin Hamiltonian Engine and Ground State Relaxation."""

from __future__ import annotations

import numpy as np

import nickelsim as ns


def test_effective_field_matches_numerical_gradient() -> None:
    """Verify B_eff == -dH/dS by central finite differences across isotropic, XXZ, DM, A, and Zeeman."""
    mat = ns.structure.bilayer_square_lattice(a=3.83, d_perp=3.87, c=20.5, spin=0.5, magnetic_cell="sqrt2")
    aniso = np.diag([0.15, -0.05, -0.45])
    ham = ns.SpinHamiltonian.from_parameters(
        mat,
        exchange_parameters={
            "J_parallel": 12.0,
            "J_perp": 55.0,
            "xxz_delta": 1.15,
            "dm_vector": (1.2, -0.7, 0.4),
        },
        anisotropy=aniso,
        magnetic_field=(1.5, -0.8, 3.2),
    )

    spins = ns.random_spins(ham, supercell_size=(3, 3, 1), seed=123)
    b_analytic = ham.effective_field(spins)

    eps = 1e-6
    b_numeric = np.zeros_like(spins)
    for idx in np.ndindex(spins.shape):
        sp_p = spins.copy()
        sp_m = spins.copy()
        sp_p[idx] += eps
        sp_m[idx] -= eps
        b_numeric[idx] = -(ham.energy(sp_p) - ham.energy(sp_m)) / (2.0 * eps)

    assert np.allclose(b_analytic, b_numeric, atol=1e-7, rtol=1e-7)


def test_analytical_neel_energy_and_relaxation() -> None:
    """Verify exact Neel ground-state energy and damped LLG relaxation from random start."""
    j1, spin_s = 100.0, 0.5
    ham = ns.SpinHamiltonian.heisenberg_square(J1=j1, spin=spin_s, Kz=-0.5, magnetic_cell="sqrt2")
    gs = ns.neel_state(ham, supercell_size=(2, 2, 1), axis=(0, 0, 1))
    # Per site: 4 neighbors / 2 * (-J1 S^2) + Kz S^2 = (-2 * 100 - 0.5) * 0.25 = -50.125 meV
    expected_e_per_spin = -2.0 * j1 * (spin_s ** 2) - 0.5 * (spin_s ** 2)
    assert np.isclose(ham.energy_per_spin(gs), expected_e_per_spin, atol=1e-12)

    # Relax a perturbed state to verify torque vanishes
    rng = np.random.default_rng(7)
    noisy = gs + 0.15 * rng.normal(size=gs.shape)
    relaxed, max_torque = ns.relax_ground_state(ham, noisy, max_steps=6000, dt_ps=0.001, torque_tol=1e-8)
    assert max_torque < 1e-7
    assert np.isclose(ham.energy_per_spin(relaxed), expected_e_per_spin, atol=1e-7)


def test_cubic_3d_isotropic_bonds_and_energy() -> None:
    """Verify 3D simple cubic Heisenberg has 3 undirected NN bonds and E/site == -3.0."""
    ham = ns.SpinHamiltonian.heisenberg_cubic(J1=-1.0, spin=1.0)
    assert len(ham.bonds) == 3
    assert len(ham.directed_bonds) == 6
    fm = ns.ferromagnetic_state(ham, supercell_size=(4, 4, 4))
    assert np.isclose(ham.energy_per_spin(fm), -3.0, atol=1e-12)


def test_hubbard_stubs_raise_not_implemented() -> None:
    import pytest

    h = ns.HubbardModel(t=0.4, U=3.2, n_sites=2)
    ed_res = h.solve()
    assert ed_res.ground_state_energy < 0.0
    with pytest.raises(NotImplementedError):
        h.solve(backend="dmft")
    mh = ns.MultiOrbitalHubbardModel(U=4.0, JH=0.6, n_sites=1)
    mh_res = mh.solve()
    assert mh_res.hilbert_dim == 4
    with pytest.raises(NotImplementedError):
        ns.MultiOrbitalHubbardModel(U=4.0, JH=0.6, n_sites=4).solve()
