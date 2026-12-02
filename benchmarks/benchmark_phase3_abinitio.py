"""Phase 3 Validation & Benchmark Suite:
1. Harmonic 1D Phonon Dispersion Accuracy & Stability Report
2. Birch-Murnaghan EOS + Harrison Superexchange Pressure-Temperature Phase Diagram
3. d-Wave Altermagnetic Chiral Magnon Splitting omega_+(q) vs omega_-(q)

Outputs:
- benchmarks/results/phase3_abinitio_summary.json
- benchmarks/results/fig8_phase3_abinitio_validation.png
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
from nickelsim.electronic import (
    BirchMurnaghanEOS,
    HarrisonSuperexchangeModel,
    PressureStrainWorkflow,
    compute_harmonic_phonons_from_force_constants,
)
from nickelsim.hamiltonian import ExchangeBond, SpinHamiltonian
from nickelsim.phase import PhaseDiagramEngine
from nickelsim.spectroscopy import LSWTSolver, altermagnetic_magnon_chirality
from nickelsim.structure import Material, Site, chain_1d


def run_phase3_benchmark() -> dict[str, Any]:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact 1D harmonic phonon chain benchmark
    c1d = chain_1d(a=4.0, spin=1.0)
    k_spring = 2.0
    mass = 58.693
    r_vecs = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=int)
    phi = np.zeros((3, 1, 1, 3, 3), dtype=np.float64)
    phi[0, 0, 0, 0, 0] = -k_spring
    phi[2, 0, 0, 0, 0] = -k_spring
    phi[1, 0, 0, 0, 0] = 2.0 * k_spring
    phi[1, 0, 0, 1, 1] = 0.05
    phi[1, 0, 0, 2, 2] = 0.05

    h_q = np.linspace(0.0, 0.5, 51)
    q_ph = np.column_stack([h_q, np.zeros((51, 2))])
    ph_res = compute_harmonic_phonons_from_force_constants(c1d, phi, r_vecs, q_ph, masses_amu=[mass])
    exact_lon = 15.633302 * 2.0 * np.sqrt(k_spring / mass) * np.abs(np.sin(np.pi * h_q))
    num_lon = np.max(ph_res.frequencies_thz, axis=1)
    mask = h_q > 0.1
    max_phonon_err_thz = float(np.max(np.abs(num_lon[mask] - exact_lon[mask])))

    # 2. EOS + Harrison Pressure Phase Diagram on 2D Easy-Axis Square AFM (S=0.5, J1=12 meV)
    sq0 = ns.structure.square_lattice_2d(a=3.90, spin=0.5, magnetic_cell="sqrt2")
    h0 = SpinHamiltonian.heisenberg_square(J1=12.0, spin=0.5, Kz=-1.2, magnetic_cell="sqrt2")
    eos = BirchMurnaghanEOS(v0_ang3=sq0.volume, b0_gpa=140.0, b0_prime=4.2)
    harrison = HarrisonSuperexchangeModel(
        material_ref=sq0, base_hamiltonian=h0, exponent_n=10.0, use_angle_cos2=False
    )
    wf = PressureStrainWorkflow(mode="pressure", eos=eos, harrison_model=harrison)
    pressures = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    temps_K = np.linspace(25.0, 85.0, 13)
    pd = PhaseDiagramEngine(
        hamiltonian_builder=wf.hamiltonian_builder(),
        supercell_size=(10, 10, 1),
        spin_type="heisenberg",
        use_parallel_tempering=True,
        n_workers=3,
        seed=42,
    ).scan_2d(
        param_name="Pressure (GPa)",
        param_values=pressures,
        temperatures_K=temps_K,
        n_therm=600,
        n_measure=1500,
        boundary_method="susceptibility_peak",
    )

    # 3. d-Wave Altermagnet Chiral Magnon Dispersion along Gamma -> X -> M -> Y -> Gamma
    lat = np.diag([4.0, 4.0, 12.0])
    sites = [
        Site("M", np.array([0.0, 0.0, 0.0]), spin=1.0, magnetic=True, label="M_A"),
        Site("M", np.array([0.5, 0.5, 0.0]), spin=1.0, magnetic=True, label="M_B"),
    ]
    mat_am = Material(lattice=lat, sites=sites, name="DWave_Altermagnet", metadata={"data_category": "analytical_benchmark"})
    j_ab = 10.0 * np.eye(3)
    ham_am = SpinHamiltonian(
        mat_am,
        bonds=[
            ExchangeBond(0, 1, (0, 0, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (-1, 0, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (0, -1, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (-1, -1, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 0, (1, 0, 0), -3.0 * np.eye(3), label="Jx_A"),
            ExchangeBond(0, 0, (0, 1, 0), -0.5 * np.eye(3), label="Jy_A"),
            ExchangeBond(1, 1, (1, 0, 0), -0.5 * np.eye(3), label="Jx_B"),
            ExchangeBond(1, 1, (0, 1, 0), -3.0 * np.eye(3), label="Jy_B"),
        ],
        anisotropy=np.diag([0.0, 0.0, -0.2]),
        data_category="analytical_benchmark",
    )
    gs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    n_seg = 40
    seg1 = np.column_stack([np.linspace(0.0, 0.5, n_seg, endpoint=False), np.zeros((n_seg, 2))])  # Gamma -> X
    seg2 = np.column_stack([np.full(n_seg, 0.5), np.linspace(0.0, 0.5, n_seg, endpoint=False), np.zeros(n_seg)])  # X -> M
    seg3 = np.column_stack([np.linspace(0.5, 0.0, n_seg, endpoint=False), np.full(n_seg, 0.5), np.zeros(n_seg)])  # M -> Y
    seg4 = np.column_stack([np.zeros(n_seg + 1), np.linspace(0.5, 0.0, n_seg + 1), np.zeros(n_seg + 1)])  # Y -> Gamma
    q_am = np.vstack([seg1, seg2, seg3, seg4])
    res_am = LSWTSolver(ham_am, ground_state_sublattices=gs).solve(q_am)
    ch_am = altermagnetic_magnon_chirality(res_am)

    summary = {
        "max_1d_phonon_error_thz": max_phonon_err_thz,
        "pressure_phase_diagram": [
            {
                "pressure_gpa": float(b.param_value),
                "tc_K": float(b.tc_K),
                "tc_err_K": float(b.tc_err_K),
            }
            for b in pd.boundaries
        ],
        "altermagnet_max_splitting_mev": float(ch_am["max_abs_splitting_mev"]),
        "altermagnet_x_point_splitting_mev": float(ch_am["chiral_splitting_mev"][n_seg // 2]),
        "altermagnet_y_point_splitting_mev": float(ch_am["chiral_splitting_mev"][3 * n_seg + n_seg // 2]),
    }

    (results_dir / "phase3_abinitio_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)

    # Panel A: 1D Phonon dispersion
    axes[0].plot(h_q, exact_lon, "o", markersize=3, color="#2b6cb0", label="Exact 1D chain")
    axes[0].plot(h_q[mask], num_lon[mask], "-", lw=1.8, color="#dd6b20", label="NickelSim D(q)")
    axes[0].set_xlabel(r"$q_x$ (RLU)")
    axes[0].set_ylabel("Frequency (THz)")
    axes[0].set_title(f"(a) 1D Phonon Validation\nmax err = {max_phonon_err_thz:.2e} THz")
    axes[0].legend(frameon=False)

    # Panel B: Pressure-Temperature Phase Diagram
    p_vals = [b.param_value for b in pd.boundaries]
    tc_vals = [b.tc_K for b in pd.boundaries]
    tc_errs = [b.tc_err_K for b in pd.boundaries]
    axes[1].errorbar(p_vals, tc_vals, yerr=tc_errs, fmt="-o", color="#2f855a", capsize=4, lw=2.0)
    axes[1].set_xlabel("Hydrostatic Pressure (GPa)")
    axes[1].set_ylabel(r"$T_c$ (K)")
    axes[1].set_title("(b) EOS + Harrison P-T Boundary\n(10x10 Square AFM, PT-MC)")

    # Panel C: Altermagnetic Magnon Splitting
    k_idx = np.arange(len(q_am))
    axes[2].plot(k_idx, ch_am["omega_plus_mev"], "-", lw=2.0, color="#c53030", label=r"$\omega_+(\mathbf{q})$ ($C>0$)")
    axes[2].plot(k_idx, ch_am["omega_minus_mev"], "--", lw=2.0, color="#2b6cb0", label=r"$\omega_-(\mathbf{q})$ ($C<0$)")
    ticks = [0, n_seg, 2 * n_seg, 3 * n_seg, 4 * n_seg]
    axes[2].set_xticks(ticks)
    axes[2].set_xticklabels([r"$\Gamma$", "X", "M", "Y", r"$\Gamma$"])
    for tk in ticks[1:-1]:
        axes[2].axvline(tk, color="0.75", lw=0.8)
    axes[2].set_ylabel("Energy (meV)")
    axes[2].set_title(fr"(c) d-Wave Altermagnet Magnons" + f"\nmax $|\\Delta\\omega|$ = {ch_am['max_abs_splitting_mev']:.2f} meV")
    axes[2].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(results_dir / "fig8_phase3_abinitio_validation.png", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_phase3_benchmark()
