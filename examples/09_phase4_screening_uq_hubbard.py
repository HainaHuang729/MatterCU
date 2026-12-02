"""Example 09: Phase 4 High-Throughput Screening, Bayesian UQ & Kanamori Bilayer ED."""

from __future__ import annotations

import numpy as np

import nickelsim as ns


def main() -> None:
    print("1. High-Throughput Rare-Earth & Pressure Screening on Infinite-Layer Nickelates:")
    nd = ns.structure.ndnio2()
    eos = ns.BirchMurnaghanEOS(v0_ang3=nd.volume, b0_gpa=140.0)
    cands = (
        ns.CandidateGenerator.from_rare_earth_substitutions(
            nd, "Nd", ["Pr", "Sm", "La"], lattice_scales={"Pr": 1.005, "Sm": 0.992, "La": 1.012}
        )
        + ns.CandidateGenerator.from_pressure_strain_grid(nd, eos=eos, pressures_gpa=[0.0, 15.0, 30.0])
    )

    def build_ham(cand: ns.CandidateMaterial) -> ns.SpinHamiltonian:
        a_cur = float(np.linalg.norm(cand.material.lattice[0]))
        j_eff = 63.0 * (3.92 / a_cur) ** 6
        return ns.SpinHamiltonian.heisenberg_square(J1=j_eff, spin=0.5, Kz=-1.0, magnetic_cell="sqrt2")

    screener = ns.MaterialsScreener(
        hamiltonian_builder=build_ham,
        criteria=ns.ScreeningCriteria(
            objectives={"magnon_bandwidth_mev": "maximize", "volume_ang3": "minimize"}
        ),
        lswt_n_q=10,
    )
    res = screener.screen(cands)
    print(f"   Screened {len(res.evaluations)} candidates -> {len(res.pareto_front)} Pareto-optimal (rank 0):")
    for ev in res.pareto_front:
        print(
            f"   * {ev.candidate.candidate_id:24s} "
            f"BW={ev.observables['magnon_bandwidth_mev']:6.1f} meV  "
            f"V={ev.observables['volume_ang3']:5.2f} A^3"
        )

    print("\n2. Bayesian MCMC Inversion of LSWT Dispersion (True J1=100 meV, J2=-15 meV):")
    q_pts = np.array([[0.125, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25, 0.0]])
    q_rot = np.column_stack([q_pts[:, 0] + q_pts[:, 1], q_pts[:, 1] - q_pts[:, 0], np.zeros(len(q_pts))])

    def fwd(theta: np.ndarray) -> np.ndarray:
        ham = ns.SpinHamiltonian.heisenberg_square(J1=float(theta[0]), J2=float(theta[1]), spin=0.5, Kz=-0.5, magnetic_cell="sqrt2")
        return ns.LSWTSolver(ham).solve(q_rot).energies_mev[:, 0]

    j1_g = np.linspace(80.0, 120.0, 5)
    j2_g = np.linspace(-30.0, 0.0, 5)
    X_des = np.array([[a, b] for a in j1_g for b in j2_g], dtype=float)
    Y_des = np.vstack([fwd(row) for row in X_des])
    gps = [ns.GaussianProcessSurrogate("matern52").fit(X_des, Y_des[:, i], n_restarts=1) for i in range(len(q_pts))]
    fwd_surr = lambda th: np.array([float(g.predict(th[None, :], return_std=False)[0]) for g in gps])

    rng = np.random.default_rng(7)
    y_obs = fwd(np.array([100.0, -15.0])) + rng.normal(0.0, 0.8, size=len(q_pts))
    mcmc = ns.infer_hamiltonian_parameters(
        fwd_surr, y_obs, y_sigma=0.8, bounds=[(80.0, 120.0), (-30.0, 0.0)], param_names=("J1", "J2"), n_walkers=16, n_steps=1200, burn_in=400
    )
    for name, mean, std, rhat in zip(mcmc.param_names, mcmc.posterior_mean, mcmc.posterior_std, mcmc.r_hat):
        print(f"   {name}: {mean:.2f} +/- {std:.2f} meV  (R_hat={rhat:.3f})")

    print("\n3. Bilayer 2-Orbital Kanamori Nickelate Dimer ED (dx2-y2 + dz2):")
    t_hop = np.zeros((4, 4), dtype=float)
    t_hop[1, 3] = t_hop[3, 1] = 0.65
    ed_res = ns.MultiOrbitalHubbardModel(U=4.0, JH=0.8, n_sites=2, t_hopping=t_hop).solve(n_up=2, n_down=2)
    print(f"   E0 = {ed_res.ground_state_energy:.4f} eV | <S0(dx2).S1(dx2)> = {ed_res.spin_correlations[0, 2]:.4f}")
    print(f"   Disclaimer: {ed_res.metadata['scientific_warning']}")


if __name__ == "__main__":
    main()
