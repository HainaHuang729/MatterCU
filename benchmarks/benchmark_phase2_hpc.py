"""Phase 2 HPC Profiling Benchmark: NumPy vs Numba Throughput & 2D Phase Diagram Figure.

Outputs:
- benchmarks/results/phase2_hpc_summary.json
- benchmarks/results/fig7_phase2_hpc_and_phase_diagram.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nickelsim as ns
from nickelsim.backends import HAS_NUMBA
from nickelsim.montecarlo import MonteCarloSimulator
from nickelsim.phase import PhaseDiagramEngine


def run_phase2_benchmark() -> dict[str, Any]:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ham_2d = ns.SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    t_k = 2.27 / ns.KB_MEV_PER_K

    # Warm up Numba JIT compilation first (not counted in steady-state throughput)
    if HAS_NUMBA:
        MonteCarloSimulator(ham_2d, (16, 16, 1), spin_type="ising", use_numba=True).run_temperature(
            t_k, n_therm=5, n_measure=5
        )
        MonteCarloSimulator(ham_2d, (16, 16, 1), spin_type="heisenberg", use_numba=True).run_temperature(
            t_k, n_therm=5, n_measure=5
        )

    sizes = [16, 32, 64, 128, 256]
    perf_rows: list[dict[str, Any]] = []
    for L in sizes:
        n_sites = L * L
        n_sweeps = 40 if L >= 128 else 120

        mc_np = MonteCarloSimulator(ham_2d, (L, L, 1), spin_type="heisenberg", seed=1, n_overrelax=0, use_numba=False)
        beta = 1.0 / (ns.KB_MEV_PER_K * t_k)
        t0 = time.perf_counter()
        for _ in range(n_sweeps):
            mc_np.metropolis_sweep(beta)
        dt_np = time.perf_counter() - t0
        rate_np = (n_sites * n_sweeps) / dt_np

        rate_nb = None
        speedup = None
        if HAS_NUMBA:
            mc_nb = MonteCarloSimulator(ham_2d, (L, L, 1), spin_type="heisenberg", seed=1, n_overrelax=0, use_numba=True)
            t1 = time.perf_counter()
            for _ in range(n_sweeps):
                mc_nb.metropolis_sweep(beta)
            dt_nb = time.perf_counter() - t1
            rate_nb = (n_sites * n_sweeps) / dt_nb
            speedup = rate_nb / rate_np

        perf_rows.append(
            {
                "L": L,
                "n_sites": n_sites,
                "numpy_updates_per_s": rate_np,
                "numba_updates_per_s": rate_nb,
                "speedup": speedup,
            }
        )

    # 2D Easy-Axis Heisenberg AFM Phase Diagram (|Kz|/J1 vs kBT)
    j1 = 10.0
    kz_ratios = np.array([0.02, 0.15, 0.35, 0.60, 1.00, 1.50])
    kbt_grid = np.linspace(5.0, 18.0, 14)
    temps_K = kbt_grid / ns.KB_MEV_PER_K

    engine = PhaseDiagramEngine(
        hamiltonian_builder=lambda kz_r: ns.SpinHamiltonian.heisenberg_square(
            J1=j1, spin=1.0, Kz=-float(kz_r) * j1, magnetic_cell="sqrt2"
        ),
        supercell_size=(12, 12, 1),
        spin_type="heisenberg",
        use_parallel_tempering=True,
        n_workers=3,
        seed=42,
    )
    pd = engine.scan_2d(
        param_name=r"$|K_z| / J_1$",
        param_values=kz_ratios,
        temperatures_K=temps_K,
        n_therm=1000,
        n_measure=2500,
        boundary_method="susceptibility_peak",
    )

    # Plot 2-panel summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    n_arr = [r["n_sites"] for r in perf_rows]
    np_rates = [r["numpy_updates_per_s"] / 1e6 for r in perf_rows]
    ax1.plot(n_arr, np_rates, "o-", label="NumPy CPU", lw=1.8)
    if HAS_NUMBA:
        nb_rates = [r["numba_updates_per_s"] / 1e6 for r in perf_rows]
        ax1.plot(n_arr, nb_rates, "s-", label="Numba JIT CPU", lw=1.8)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Lattice Size $N_{\\mathrm{spins}} = L \\times L$")
    ax1.set_ylabel("Throughput [$10^6$ spin updates / s]")
    ax1.set_title("Heisenberg Metropolis MC Scaling (up to 65,536 spins)")
    ax1.legend(frameon=True)

    ns.visualization.plot_phase_diagram(
        pd,
        field="order_grid",
        use_kbt=True,
        title=r"2D Easy-Axis Heisenberg AFM ($J_1=10$ meV, PT-MC)",
        ax=ax2,
    )
    fig.tight_layout()
    fig.savefig(results_dir / "fig7_phase2_hpc_and_phase_diagram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "has_numba": HAS_NUMBA,
        "throughput_benchmarks": perf_rows,
        "phase_diagram_boundaries": [b.__dict__ for b in pd.boundaries],
    }
    (results_dir / "phase2_hpc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_phase2_benchmark()
