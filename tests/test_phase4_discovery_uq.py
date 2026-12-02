"""Tests for Phase 4: High-throughput Screening, GP/BO, MCMC, SBI, Sobol UQ, and Hubbard/Kanamori ED."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import nickelsim as ns
from nickelsim.electronic import BirchMurnaghanEOS
from nickelsim.hamiltonian import HubbardModel, MultiOrbitalHubbardModel, SpinHamiltonian
from nickelsim.screening import (
    CandidateGenerator,
    CandidateMaterial,
    MaterialsScreener,
    ScreeningCriteria,
    pareto_non_dominated_ranks,
)
from nickelsim.spectroscopy import LSWTSolver
from nickelsim.structure import ndnio2, square_lattice_2d
from nickelsim.uncertainty import (
    BayesianOptimizer,
    GaussianProcessSurrogate,
    SimulationBasedInference,
    infer_hamiltonian_parameters,
    propagate_parameter_uncertainty,
    sobol_sensitivity_analysis,
)


def test_gp_surrogate_and_bayesian_optimization() -> None:
    def branin_like(x: np.ndarray) -> float:
        x0, x1 = float(x[0]), float(x[1])
        return (x0 - 1.2) ** 2 + 2.0 * (x1 + 0.7) ** 2 + 0.1 * np.sin(3.0 * x0) * np.cos(2.0 * x1)

    rng = np.random.default_rng(7)
    X_tr = rng.uniform([-2.0, -2.0], [3.0, 2.0], size=(45, 2))
    y_tr = np.array([branin_like(row) for row in X_tr])
    gp = GaussianProcessSurrogate(kernel="matern52", normalize_y=True).fit(X_tr, y_tr, n_restarts=3, seed=42)

    X_te = rng.uniform([-1.8, -1.8], [2.8, 1.8], size=(25, 2))
    y_te = np.array([branin_like(row) for row in X_te])
    mu, std = gp.predict(X_te, return_std=True)
    rmse = float(np.sqrt(np.mean((mu - y_te) ** 2)))
    assert rmse < 0.08
    assert np.all(std > 0.0)

    bo = BayesianOptimizer(
        func=branin_like,
        bounds=[(-2.0, 3.0), (-2.0, 2.0)],
        param_names=("J1", "J2"),
        minimize=True,
        acquisition="ei",
        seed=11,
    )
    bo_res = bo.run(n_init=8, n_iter=15, n_candidates=256)
    # Global minimum near (1.175, -0.70) with f ~ -0.008
    assert bo_res.best_y < 0.05
    assert np.linalg.norm(bo_res.best_x - np.array([1.2, -0.7])) < 0.25


def test_mcmc_parameter_inference_and_sbi() -> None:
    # Recover J1, J2 of a 2D square AFM from noisy LSWT dispersion via GP-accelerated Bayesian MCMC
    q_pts = np.array(
        [
            [0.125, 0.0, 0.0],
            [0.250, 0.0, 0.0],
            [0.500, 0.0, 0.0],
            [0.250, 0.250, 0.0],
            [0.375, 0.125, 0.0],
        ]
    )
    q_rot = np.column_stack([q_pts[:, 0] + q_pts[:, 1], q_pts[:, 1] - q_pts[:, 0], np.zeros(len(q_pts))])

    def lswt_model(theta: np.ndarray) -> np.ndarray:
        j1, j2 = float(theta[0]), float(theta[1])
        ham = SpinHamiltonian.heisenberg_square(J1=j1, J2=j2, spin=0.5, Kz=-0.5, magnetic_cell="sqrt2")
        return LSWTSolver(ham).solve(q_rot).energies_mev[:, 0]

    true_theta = np.array([100.0, -15.0])
    y_clean = lswt_model(true_theta)
    rng = np.random.default_rng(123)
    sigma = 0.6
    y_obs = y_clean + rng.normal(0.0, sigma, size=len(y_clean))

    # Build GP surrogates per q-point from a coarse 5x5 exact LSWT design (~0.1s)
    j1_grid = np.linspace(80.0, 120.0, 5)
    j2_grid = np.linspace(-30.0, 0.0, 5)
    X_design = np.array([[j1, j2] for j1 in j1_grid for j2 in j2_grid], dtype=np.float64)
    Y_design = np.vstack([lswt_model(row) for row in X_design])
    gp_list = [
        GaussianProcessSurrogate(kernel="matern52", normalize_y=True).fit(X_design, Y_design[:, iq], n_restarts=1)
        for iq in range(len(q_pts))
    ]

    def surrogate_lswt(theta: np.ndarray) -> np.ndarray:
        t2 = theta[None, :]
        return np.array([float(g.predict(t2, return_std=False)[0]) for g in gp_list], dtype=np.float64)

    mcmc = infer_hamiltonian_parameters(
        forward_model=surrogate_lswt,
        y_obs=y_obs,
        y_sigma=sigma,
        bounds=[(80.0, 120.0), (-30.0, 0.0)],
        param_names=("J1", "J2"),
        n_walkers=16,
        n_steps=1200,
        burn_in=400,
        seed=42,
    )
    assert np.all(mcmc.r_hat < 1.1)
    assert 0.15 < mcmc.acceptance_rate < 0.85
    assert np.all(np.abs(mcmc.posterior_mean - true_theta) < 2.5 * np.maximum(mcmc.posterior_std, 1.0))

    # Simulation-Based Inference (likelihood-free ABC + local linear regression)
    sbi_rng = np.random.default_rng(99)

    def stoch_sim(th: np.ndarray) -> np.ndarray:
        return np.array([2.0 * th[0] + 0.5 * th[1], th[0] - 1.5 * th[1]]) + sbi_rng.normal(0.0, 0.08, size=2)

    sbi_true = np.array([1.2, -0.4])
    obs_sum = np.array([2.0 * 1.2 + 0.5 * (-0.4), 1.2 - 1.5 * (-0.4)])
    sbi = SimulationBasedInference(stoch_sim, bounds=[(0.0, 2.5), (-1.5, 1.0)], param_names=("a", "b"))
    sbi_res = sbi.run(obs_sum, n_simulations=600, accept_fraction=0.12, seed=42)
    assert np.all(np.abs(sbi_res.posterior_mean - sbi_true) < 2.5 * sbi_res.posterior_std)


def test_ishigami_sobol_sensitivity_and_propagation() -> None:
    # Exact analytical Sobol indices for Ishigami (a=7, b=0.1) over [-pi, pi]^3:
    # S1 = 0.3139, S2 = 0.4424, S3 = 0.0
    # ST1 = 0.5576, ST2 = 0.4424, ST3 = 0.2437
    def ishigami(x: np.ndarray) -> float:
        return float(np.sin(x[0]) + 7.0 * (np.sin(x[1]) ** 2) + 0.1 * (x[2] ** 4) * np.sin(x[0]))

    res = sobol_sensitivity_analysis(
        ishigami,
        bounds=[(-np.pi, np.pi)] * 3,
        param_names=("x1", "x2", "x3"),
        n_base=1024,
        seed=42,
    )
    assert np.allclose(res.first_order, [0.3139, 0.4424, 0.0], atol=0.04)
    assert np.allclose(res.total_order, [0.5576, 0.4424, 0.2437], atol=0.04)

    prop = propagate_parameter_uncertainty(
        lambda x: 4.0 * x[0] * 0.5 + 0.5 * x[1],
        param_means=[100.0, 10.0],
        param_stds=[5.0, 1.0],
        n_samples=300,
        seed=7,
    )
    assert prop.p025 < prop.p16 < prop.p50 < prop.p84 < prop.p975
    assert np.isclose(prop.mean, 205.0, atol=2.0)


def test_high_throughput_screening_and_pareto(tmp_path: Path) -> None:
    nd = ndnio2()
    re_cands = CandidateGenerator.from_rare_earth_substitutions(
        nd, target_species="Nd", replacements=["La", "Pr", "Sm"], lattice_scales={"La": 1.01, "Pr": 1.005, "Sm": 0.99}
    )
    eos = BirchMurnaghanEOS(v0_ang3=nd.volume, b0_gpa=140.0)
    p_cands = CandidateGenerator.from_pressure_strain_grid(nd, eos=eos, pressures_gpa=[0.0, 15.0, 30.0])
    vac_cands = CandidateGenerator.from_oxygen_vacancies(nd.make_supercell((2, 1, 1)), vacancy_counts=[1], max_configs_per_count=2)

    # Inject one unphysical heavily crushed cell violating steric min distance (< 1.4 A)
    crushed = nd.apply_strain((-0.65, -0.65, -0.65))
    bad_cand = CandidateMaterial(candidate_id="NdNiO2_crushed", material=crushed, provenance="synthetic")

    all_cands = re_cands + p_cands + vac_cands + [bad_cand]

    def build_ham(cand: CandidateMaterial) -> SpinHamiltonian:
        # Scale J1 monotonically with inverse cube of in-plane Ni-Ni distance for realistic trend
        a_cur = float(np.linalg.norm(cand.material.lattice[0]))
        if "supercell" in cand.material.name:
            a_cur *= 0.5
        j_eff = 60.0 * (3.92 / a_cur) ** 6
        sq = square_lattice_2d(a=a_cur, spin=0.5, magnetic_cell="sqrt2")
        return SpinHamiltonian.heisenberg_square(J1=j_eff, spin=0.5, Kz=-1.0, magnetic_cell="sqrt2")

    screener = MaterialsScreener(
        hamiltonian_builder=build_ham,
        criteria=ScreeningCriteria(
            min_interatomic_dist_ang=1.4,
            require_lswt_stable=True,
            objectives={"magnon_bandwidth_mev": "maximize", "volume_ang3": "minimize"},
        ),
        uncertainty_evaluator=lambda c, o: {"magnon_bandwidth_mev_std": 0.05 * o.get("magnon_bandwidth_mev", 0.0)},
        lswt_n_q=8,
    )
    res = screener.screen(all_cands)

    crushed_ev = [e for e in res.evaluations if e.candidate.candidate_id == "NdNiO2_crushed"][0]
    assert crushed_ev.passed_filters is False
    assert crushed_ev.pareto_rank is None
    assert "Steric clash" in crushed_ev.failure_reasons[0]

    assert len(res.pareto_front) >= 1
    for ev in res.pareto_front:
        assert ev.pareto_rank == 0
        assert "do NOT predict superconducting Tc" in ev.model_limitations
        assert len(ev.experimental_recommendation) > 10

    # Verify non-dominance of rank 0 vs all passed evaluations
    for p_ev in res.pareto_front:
        for q_ev in res.passed:
            if p_ev is q_ev:
                continue
            q_better_bw = q_ev.observables["magnon_bandwidth_mev"] > p_ev.observables["magnon_bandwidth_mev"] + 1e-12
            q_better_v = q_ev.observables["volume_ang3"] < p_ev.observables["volume_ang3"] - 1e-12
            q_ge_bw = q_ev.observables["magnon_bandwidth_mev"] >= p_ev.observables["magnon_bandwidth_mev"] - 1e-12
            q_le_v = q_ev.observables["volume_ang3"] <= p_ev.observables["volume_ang3"] + 1e-12
            assert not ((q_ge_bw and q_le_v) and (q_better_bw or q_better_v))

    out_json = tmp_path / "screening.json"
    res.to_json(out_json)
    assert out_json.exists()


def test_hubbard_dimer_pair_binding_and_kanamori_ed() -> None:
    # 1. Exact 2-site Hubbard dimer analytical benchmark: E_0 = (U - sqrt(U^2 + 16 t^2)) / 2
    t_val, u_val = 0.5, 4.0
    dimer = HubbardModel(t=t_val, U=u_val, n_sites=2, geometry="chain")
    res2 = dimer.solve(n_up=1, n_down=1, n_eigenvalues=4)
    e_exact = 0.5 * (u_val - np.sqrt(u_val ** 2 + 16.0 * (t_val ** 2)))
    assert np.isclose(res2.ground_state_energy, e_exact, atol=1e-12)
    assert np.isclose(res2.eigenvalues[1] - res2.eigenvalues[0], -e_exact, atol=1e-12)  # Triplet sits at E=0
    assert res2.spin_correlations[0, 1] < -0.5  # Singlet AFM correlation
    assert "do NOT predict superconducting Tc" in res2.metadata["scientific_warning"]

    # 2. 4-site Hubbard chain exploratory pair binding (n_up=2, n_down=2)
    chain4 = HubbardModel(t=0.4, U=3.2, n_sites=4, geometry="chain")
    res4 = chain4.solve(n_up=2, n_down=2, compute_pair_binding=True)
    assert res4.pair_binding_energy is not None
    assert np.isfinite(res4.pair_binding_energy)

    # 3. 1-site 2-orbital Kanamori multiplet exact spectrum:
    # Triplet: U - 3*JH (S^2 = 2), Singlets: U - JH (x2), U + JH (x1) -> in Sz=0 sector 4 states
    U_k, JH_k = 5.0, 0.8
    kan1 = MultiOrbitalHubbardModel(U=U_k, JH=JH_k, orbitals=("dx2-y2", "dz2"), n_sites=1)
    kres1 = kan1.solve(n_up=1, n_down=1, n_eigenvalues=4)
    expected_e = np.sort([U_k - 3.0 * JH_k, U_k - JH_k, U_k - JH_k, U_k + JH_k])
    assert np.allclose(kres1.eigenvalues, expected_e, atol=1e-12)
    assert np.isclose(kres1.total_spin_squared, 2.0, atol=1e-10)  # High-spin S=1 ground state!

    # 4. 2-site 2-orbital bilayer nickelate dimer: t_perp on dz2 + Hund JH transmits AFM correlation to dx2-y2
    t_hop_0 = np.zeros((4, 4), dtype=np.float64)
    # modes: (site0 dx2, site0 dz2, site1 dx2, site1 dz2) = (0, 1, 2, 3)
    t_hop_0[1, 3] = t_hop_0[3, 1] = 0.65  # Interlayer dz2 hopping only!
    dimer_jh0 = MultiOrbitalHubbardModel(U=4.0, JH=0.0, n_sites=2, t_hopping=t_hop_0)
    r0 = dimer_jh0.solve(n_up=2, n_down=2, n_eigenvalues=4)
    dimer_jh = MultiOrbitalHubbardModel(U=4.0, JH=0.8, n_sites=2, t_hopping=t_hop_0)
    rj = dimer_jh.solve(n_up=2, n_down=2, n_eigenvalues=4)

    # Without JH, dx2-y2 ground state is 2-fold spin degenerate in Sz=0 (no singlet locking)
    assert np.isclose(r0.eigenvalues[0], r0.eigenvalues[1], atol=1e-10)
    # With Hund JH > 0, dz2 interlayer AFM singlet correlation locks unique S_tot=0 singlet
    # and transmits quantum AFM spin correlation (< -0.45) into dx2-y2!
    assert np.isclose(rj.total_spin_squared, 0.0, atol=1e-10)
    assert rj.eigenvalues[1] > rj.eigenvalues[0] + 0.05
    assert rj.spin_correlations[0, 2] < -0.45
