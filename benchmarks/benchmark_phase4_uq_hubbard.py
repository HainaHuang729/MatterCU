"""Phase 4 Validation & Benchmark Suite:
1. Ishigami Global Sobol Sensitivity Indices & LSWT Bayesian MCMC Posterior
2. Multi-Objective Pareto Screening Frontier (Magnon Bandwidth vs Unit-Cell Volume)
3. Exact 2-Site Hubbard Dimer & 2-Orbital Bilayer Nickelate Kanamori Spin Correlations

Outputs:
- benchmarks/results/phase4_uq_hubbard_summary.json
- benchmarks/results/fig9_phase4_uq_screening_hubbard.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nickelsim as ns


def run_phase4_benchmark() -> dict[str, Any]:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact 2-site Hubbard dimer curve vs U/t
    t_val = 0.5
    u_grid = np.linspace(0.5, 10.0, 20)
    e0_num, e0_exact, gap_num, gap_exact = [], [], [], []
    for u in u_grid:
        r = ns.HubbardModel(t=t_val, U=float(u), n_sites=2).solve(n_up=1, n_down=1, n_eigenvalues=4)
        ee = 0.5 * (u - np.sqrt(u ** 2 + 16.0 * (t_val ** 2)))
        e0_num.append(r.ground_state_energy)
        e0_exact.append(ee)
        gap_num.append(float(r.eigenvalues[1] - r.eigenvalues[0]))
        gap_exact.append(-ee)
    max_dimer_err = float(np.max(np.abs(np.array(e0_num) - np.array(e0_exact))))

    # 2. Bilayer 2-orbital Kanamori dimer: Hund JH transmits dz2 interlayer AFM into dx2-y2
    jh_vals = np.linspace(0.0, 1.0, 11)
    t_hop = np.zeros((4, 4), dtype=float)
    t_hop[1, 3] = t_hop[3, 1] = 0.65
    corr_dx2 = []
    corr_dz2 = []
    for jh in jh_vals:
        r_m = ns.MultiOrbitalHubbardModel(U=4.0, JH=float(jh), n_sites=2, t_hopping=t_hop).solve(
            n_up=2, n_down=2, n_eigenvalues=4
        )
        corr_dx2.append(float(r_m.spin_correlations[0, 2]))
        corr_dz2.append(float(r_m.spin_correlations[1, 3]))

    # 3. Ishigami Sobol sensitivity validation
    sobol_res = ns.sobol_sensitivity_analysis(
        lambda x: float(np.sin(x[0]) + 7.0 * (np.sin(x[1]) ** 2) + 0.1 * (x[2] ** 4) * np.sin(x[0])),
        bounds=[(-np.pi, np.pi)] * 3,
        param_names=("x1", "x2", "x3"),
        n_base=1024,
        seed=42,
    )

    # 4. LSWT Bayesian MCMC parameter inference
    q_pts = np.array([[0.125, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25, 0.0], [0.375, 0.125, 0.0]])
    q_rot = np.column_stack([q_pts[:, 0] + q_pts[:, 1], q_pts[:, 1] - q_pts[:, 0], np.zeros(len(q_pts))])

    def fwd(theta: np.ndarray) -> np.ndarray:
        ham = ns.SpinHamiltonian.heisenberg_square(
            J1=float(theta[0]), J2=float(theta[1]), spin=0.5, Kz=-0.5, magnetic_cell="sqrt2"
        )
        return ns.LSWTSolver(ham).solve(q_rot).energies_mev[:, 0]

    j1_g = np.linspace(80.0, 120.0, 5)
    j2_g = np.linspace(-30.0, 0.0, 5)
    X_des = np.array([[a, b] for a in j1_g for b in j2_g], dtype=float)
    Y_des = np.vstack([fwd(row) for row in X_des])
    gps = [ns.GaussianProcessSurrogate("matern52").fit(X_des, Y_des[:, i], n_restarts=1) for i in range(len(q_pts))]
    fwd_surr = lambda th: np.array([float(g.predict(th[None, :], return_std=False)[0]) for g in gps])

    rng = np.random.default_rng(123)
    y_obs = fwd(np.array([100.0, -15.0])) + rng.normal(0.0, 0.6, size=len(q_pts))
    mcmc = ns.infer_hamiltonian_parameters(
        fwd_surr,
        y_obs,
        y_sigma=0.6,
        bounds=[(80.0, 120.0), (-30.0, 0.0)],
        param_names=("J1", "J2"),
        n_walkers=16,
        n_steps=1200,
        burn_in=400,
        seed=42,
    )

    # 5. High-throughput Pareto screening demo
    nd = ns.structure.ndnio2()
    eos = ns.BirchMurnaghanEOS(v0_ang3=nd.volume, b0_gpa=140.0)
    cands = (
        ns.CandidateGenerator.from_rare_earth_substitutions(
            nd, "Nd", ["Pr", "Sm", "La"], lattice_scales={"Pr": 1.005, "Sm": 0.992, "La": 1.012}
        )
        + ns.CandidateGenerator.from_pressure_strain_grid(nd, eos=eos, pressures_gpa=[0.0, 10.0, 20.0, 30.0])
    )
    screen_res = ns.MaterialsScreener(
        hamiltonian_builder=lambda c: ns.SpinHamiltonian.heisenberg_square(
            J1=63.0 * (3.92 / float(np.linalg.norm(c.material.lattice[0]))) ** 6,
            spin=0.5,
            Kz=-1.0,
            magnetic_cell="sqrt2",
        ),
        criteria=ns.ScreeningCriteria(
            objectives={"magnon_bandwidth_mev": "maximize", "volume_ang3": "minimize"}
        ),
        lswt_n_q=10,
    ).screen(cands)

    summary = {
        "max_2site_hubbard_dimer_error_ev": max_dimer_err,
        "kanamori_bilayer_dx2_corr_jh0": corr_dx2[0],
        "kanamori_bilayer_dx2_corr_jh1": corr_dx2[-1],
        "sobol_ishigami_S1": [float(v) for v in sobol_res.first_order],
        "sobol_ishigami_ST": [float(v) for v in sobol_res.total_order],
        "mcmc_posterior_mean": [float(v) for v in mcmc.posterior_mean],
        "mcmc_posterior_std": [float(v) for v in mcmc.posterior_std],
        "mcmc_rhat": [float(v) for v in mcmc.r_hat],
        "n_screened": len(screen_res.evaluations),
        "n_pareto_front": len(screen_res.pareto_front),
    }
    (results_dir / "phase4_uq_hubbard_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)

    # Panel A: MCMC 2D posterior (J1, J2)
    axes[0].scatter(mcmc.samples[::2, 0], mcmc.samples[::2, 1], s=5, alpha=0.3, color="#2b6cb0", label="MCMC draws")
    axes[0].plot(100.0, -15.0, "r*", markersize=12, label="True (100, -15)")
    axes[0].set_xlabel(r"$J_1$ (meV)")
    axes[0].set_ylabel(r"$J_2$ (meV)")
    axes[0].set_title(
        f"(a) LSWT Bayesian MCMC\n"
        f"$J_1={mcmc.posterior_mean[0]:.1f}\\pm{mcmc.posterior_std[0]:.1f}$, "
        f"$J_2={mcmc.posterior_mean[1]:.1f}\\pm{mcmc.posterior_std[1]:.1f}$"
    )
    axes[0].legend(frameon=False)

    # Panel B: Pareto Screening Frontier
    vols = [e.observables["volume_ang3"] for e in screen_res.passed]
    bws = [e.observables["magnon_bandwidth_mev"] for e in screen_res.passed]
    ranks = [e.pareto_rank for e in screen_res.passed]
    p_vol = [v for v, r in zip(vols, ranks) if r == 0]
    p_bw = [b for b, r in zip(bws, ranks) if r == 0]
    axes[1].scatter(vols, bws, c="#718096", s=45, label="Dominated candidates")
    order_p = np.argsort(p_vol)
    axes[1].plot(np.array(p_vol)[order_p], np.array(p_bw)[order_p], "o-", color="#2f855a", lw=2.0, label="Pareto front (rank 0)")
    axes[1].set_xlabel(r"Unit-cell volume ($\mathrm{\AA}^3$)")
    axes[1].set_ylabel("Magnon bandwidth (meV)")
    axes[1].set_title(f"(b) High-Throughput Pareto Screening\n({len(screen_res.pareto_front)} / {len(screen_res.evaluations)} rank-0)")
    axes[1].legend(frameon=False)

    # Panel C: Bilayer Nickelate 2-Orbital Kanamori ED
    axes[2].plot(jh_vals, corr_dx2, "-o", color="#c53030", lw=2.0, label=r"$\langle \mathbf{S}_{0,d_{x^2-y^2}}\cdot\mathbf{S}_{1,d_{x^2-y^2}}\rangle$")
    axes[2].plot(jh_vals, corr_dz2, "--s", color="#2b6cb0", lw=1.8, label=r"$\langle \mathbf{S}_{0,d_{z^2}}\cdot\mathbf{S}_{1,d_{z^2}}\rangle$")
    axes[2].axhline(0.0, color="0.7", lw=0.8)
    axes[2].set_xlabel(r"Hund's coupling $J_H$ (eV)")
    axes[2].set_ylabel("Interlayer spin correlation")
    axes[2].set_title(f"(c) Bilayer Kanamori ED ($U=4$ eV)\nDimer err = {max_dimer_err:.1e} eV")
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(results_dir / "fig9_phase4_uq_screening_hubbard.png", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_phase4_benchmark()
