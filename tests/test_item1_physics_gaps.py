"""Verification tests for Item 1: Hubbard d-wave/singlet pair correlations, Spin-Lattice Dynamics, and Simulation API."""

from __future__ import annotations

import numpy as np
import pytest

import nickelsim as ns
from nickelsim.hamiltonian import HubbardModel, SpinHamiltonian
from nickelsim.spin import SpinLatticeSimulator


def test_hubbard_singlet_and_dwave_pair_correlations() -> None:
    # 1. Exact 2-site Hubbard dimer NN singlet pair correlation:
    #    - At U = 0: |GS> = 1/2 (|u0,d0> + |u1,d1> + |u0,d1> + |u1,d0>) -> ||b_01 |GS>||^2 = 0.5
    #    - At large U/t -> inf: Heisenberg singlet -> ||b_01 |GS>||^2 -> 1.0
    r_u0 = HubbardModel(t=0.5, U=0.0, n_sites=2, geometry="chain").solve(n_up=1, n_down=1)
    assert np.isclose(r_u0.metadata["nn_singlet_pair_correlation"], 0.5, atol=1e-12)

    r_u_large = HubbardModel(t=0.1, U=200.0, n_sites=2, geometry="chain").solve(n_up=1, n_down=1)
    assert r_u_large.metadata["nn_singlet_pair_correlation"] > 0.999

    # 2. 2x2 square plaquette d_{x^2-y^2} pair correlation:
    #    - At U = 0, N = 2 (s-wave k=(0,0) two-electron product): vanishing d-wave overlap
    r_2x2_u0 = HubbardModel(t=0.5, U=0.0, n_sites=4, geometry="square_2x2").solve(n_up=1, n_down=1)
    assert r_2x2_u0.d_wave_pair_correlation is not None
    assert abs(r_2x2_u0.d_wave_pair_correlation) < 1e-12

    #    - At half-filling N = 4 (U = 4t): positive finite d-wave pair fluctuation
    r_2x2_hf = HubbardModel(t=0.5, U=2.0, n_sites=4, geometry="square_2x2").solve(n_up=2, n_down=2)
    assert r_2x2_hf.d_wave_pair_correlation is not None
    assert r_2x2_hf.d_wave_pair_correlation > 0.1

    # 3. 8-site bilayer_2x2 ED with interlayer t_perp populates both d-wave and interlayer pair correlations
    r_bi = HubbardModel(t=0.4, U=3.2, n_sites=8, geometry="bilayer_2x2", t_perp=0.5).solve(n_up=2, n_down=2)
    assert r_bi.d_wave_pair_correlation is not None
    assert r_bi.metadata["interlayer_pair_correlation"] > 0.05


def test_spin_lattice_forces_conservation_and_exchange_striction() -> None:
    ham = SpinHamiltonian.heisenberg_square(J1=20.0, spin=1.0, Kz=-0.5, magnetic_cell="sqrt2")

    # 1. Exact central finite-difference verification of analytical lattice_forces = -dE_tot/du
    rng = np.random.default_rng(7)
    spins0 = ns.random_spins(ham, supercell_size=(3, 3, 1), seed=7)
    disp0 = rng.normal(0.0, 0.03, size=spins0.shape)
    vel0 = np.zeros_like(disp0)
    sim_fd = SpinLatticeSimulator(
        ham,
        supercell_size=(3, 3, 1),
        dt_ps=0.002,
        k_spring_mev_a2=450.0,
        k_onsite_mev_a2=180.0,
        magnetoelastic_exponent=10.0,
        initial_spins=spins0,
        initial_displacements=disp0,
        initial_velocities=vel0,
    )
    f_analytic = sim_fd.lattice_forces(spins0, disp0)
    eps = 1e-6
    f_numeric = np.zeros_like(f_analytic)
    for idx in np.ndindex(disp0.shape):
        dp = disp0.copy()
        dm = disp0.copy()
        dp[idx] += eps
        dm[idx] -= eps
        ep = sim_fd.total_energy(spins0, dp, vel0)[3]
        em = sim_fd.total_energy(spins0, dm, vel0)[3]
        f_numeric[idx] = -(ep - em) / (2.0 * eps)
    assert np.allclose(f_analytic, f_numeric, atol=1e-7, rtol=1e-7)

    # 2. Zero-damping energy conservation and spin-lattice energy exchange
    gs = ns.neel_state(ham, supercell_size=(2, 2, 1))
    noisy_spins = gs + 0.15 * rng.normal(size=gs.shape)
    init_disp = rng.normal(0.0, 0.02, size=gs.shape)
    sim_cons = SpinLatticeSimulator(
        ham,
        supercell_size=(2, 2, 1),
        dt_ps=0.001,
        k_spring_mev_a2=400.0,
        k_onsite_mev_a2=150.0,
        magnetoelastic_exponent=10.0,
        spin_damping=0.0,
        lattice_damping=0.0,
        initial_spins=noisy_spins,
        initial_displacements=init_disp,
    )
    res_cons = sim_cons.run(n_steps=400, sample_interval=10)
    rel_e_drift = np.max(np.abs(res_cons.total_energies_mev - res_cons.total_energies_mev[0])) / abs(
        res_cons.total_energies_mev[0]
    )
    assert res_cons.max_spin_length_drift < 1e-12
    assert rel_e_drift < 1e-5
    assert np.std(res_cons.kinetic_energies_mev) > 1e-3  # Kinetic & spin/potential actively exchange

    # 3. Damped exchange-striction contraction on a 2-site AFM dimer with free ends
    dimer_mat = ns.structure.chain_1d(a=4.0, spin=1.0)
    dimer_ham = SpinHamiltonian(
        dimer_mat,
        bonds=[],
        data_category="analytical_benchmark",
    )
    # Build 2-site open dimer using 2 sublattices with bond (0, 1, (0,0,0)) along x
    from nickelsim.hamiltonian import ExchangeBond
    from nickelsim.structure import Material, Site

    m_pair = Material(
        lattice=np.diag([12.0, 12.0, 12.0]),
        sites=[
            Site("Ni", np.array([0.0, 0.0, 0.0]), spin=1.0, magnetic=True, label="Ni1"),
            Site("Ni", np.array([3.8 / 12.0, 0.0, 0.0]), spin=1.0, magnetic=True, label="Ni2"),
        ],
        name="AFM_Dimer",
        metadata={"data_category": "analytical_benchmark"},
    )
    h_pair = SpinHamiltonian(
        m_pair,
        bonds=[ExchangeBond(0, 1, (0, 0, 0), 25.0 * np.eye(3), label="J_afm")],
        data_category="analytical_benchmark",
    )
    gs_pair = np.array([[[[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]]]])
    sim_eq = SpinLatticeSimulator(
        h_pair,
        supercell_size=(1, 1, 1),
        dt_ps=0.002,
        k_spring_mev_a2=4000.0,
        k_onsite_mev_a2=500.0,
        magnetoelastic_exponent=10.0,
        spin_damping=0.1,
        lattice_damping=4.0,
        initial_spins=gs_pair,
    )
    res_eq = sim_eq.run(n_steps=800, sample_interval=20)
    dx_bond = res_eq.final_displacements[0, 0, 0, 1, 0] - res_eq.final_displacements[0, 0, 0, 0, 0]
    # Satisfied AFM bond contracts (delta r < 0) via exchange striction!
    assert -0.1 < dx_bond < -0.005


def test_unified_simulation_modes_pt_and_spin_lattice() -> None:
    ham = SpinHamiltonian.heisenberg_square(J1=10.0, spin=1.0, Kz=-1.0, magnetic_cell="sqrt2")

    res_sl = ns.Simulation(
        ham,
        mode="spin_lattice",
        supercell_size=(2, 2, 1),
        dt_ps=0.002,
        n_steps=40,
        sample_interval=4,
    ).run()
    sqw_sl = res_sl.structure_factor()
    assert sqw_sl.s_trace.shape[0] >= 2

    res_pt = ns.Simulation(
        ham,
        mode="pt",
        supercell_size=(4, 4, 1),
        t_min=40.0,
        t_max=120.0,
        n_replicas=4,
        n_therm=50,
        n_measure=100,
    ).run()
    q_pt, sq_pt = res_pt.structure_factor()
    assert q_pt.shape[0] == 16
    assert np.max(np.real(np.trace(sq_pt, axis1=-2, axis2=-1))) > 0.0
