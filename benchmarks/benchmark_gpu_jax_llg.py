"""GPU vs CPU Benchmark for JAXLLGSimulator Implicit-Midpoint LLG Spin Dynamics.

Outputs:
- benchmarks/results/gpu_jax_llg_summary.json
- benchmarks/results/fig10_gpu_jax_llg_benchmark.png (when `--plot` is passed)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

import nickelsim as ns
from nickelsim.backends.jax_backend import HAS_JAX, JAXLLGSimulator, require_jax
from nickelsim.spin import LLGSimulator


def _query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "none"


def run_gpu_benchmark(make_plot: bool = False) -> dict[str, Any]:
    require_jax()
    import jax

    jax.config.update("jax_enable_x64", True)
    devices = [str(d) for d in jax.devices()]
    platforms = [str(d.platform) for d in jax.devices()]
    gpu_name = _query_gpu_name()

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ham = ns.SpinHamiltonian.heisenberg_square(J1=10.0, spin=1.0, Kz=-0.5, magnetic_cell="sqrt2")

    # 1. Exact CPU vs JAX/GPU trajectory consistency check (16x16 sqrt2 cell = 512 spins)
    rng = np.random.default_rng(42)
    gs = ns.neel_state(ham, supercell_size=(16, 16, 1))
    init_sp = gs + 0.15 * rng.normal(size=gs.shape)

    res_cpu = LLGSimulator(
        ham, supercell_size=(16, 16, 1), dt_ps=0.002, damping=0.0, initial_spins=init_sp
    ).run(n_steps=200, sample_interval=10, store_trajectory=True)
    res_jax = JAXLLGSimulator(
        ham, supercell_size=(16, 16, 1), dt_ps=0.002, damping=0.0, initial_spins=init_sp
    ).run(n_steps=200, sample_interval=10, store_trajectory=True)

    assert res_cpu.trajectory is not None and res_jax.trajectory is not None
    max_traj_diff = float(np.max(np.abs(res_jax.trajectory - res_cpu.trajectory)))
    gpu_rel_energy_drift = float(
        np.max(np.abs(res_jax.energies_mev - res_jax.energies_mev[0])) / abs(res_jax.energies_mev[0])
    )
    gpu_spin_drift = float(res_jax.max_spin_length_drift)

    # 2. Steady-state throughput scaling across L in [16, 32, 64, 128, 256]
    sizes = [16, 32, 64, 128, 256]
    perf_rows: list[dict[str, Any]] = []
    for L in sizes:
        n_spins = L * L * ham.n_sub
        n_steps_gpu = 200
        n_steps_cpu = 40 if L >= 128 else 100

        gs_L = ns.neel_state(ham, supercell_size=(L, L, 1))
        init_L = gs_L + 0.05 * rng.normal(size=gs_L.shape)

        sim_cpu = LLGSimulator(
            ham, supercell_size=(L, L, 1), dt_ps=0.002, damping=0.0, initial_spins=init_L
        )
        t0 = time.perf_counter()
        sim_cpu.run(n_steps=n_steps_cpu, sample_interval=n_steps_cpu, store_trajectory=False)
        dt_cpu = time.perf_counter() - t0
        cpu_rate = (n_spins * n_steps_cpu) / dt_cpu

        sim_jax = JAXLLGSimulator(
            ham, supercell_size=(L, L, 1), dt_ps=0.002, damping=0.0, initial_spins=init_L
        )
        # Warm-up XLA JIT compile before timing steady state
        sim_jax.run(n_steps=n_steps_gpu, sample_interval=n_steps_gpu, store_trajectory=False)
        t1 = time.perf_counter()
        sim_jax.run(n_steps=n_steps_gpu, sample_interval=n_steps_gpu, store_trajectory=False)
        dt_gpu = time.perf_counter() - t1
        gpu_rate = (n_spins * n_steps_gpu) / dt_gpu

        perf_rows.append(
            {
                "L": L,
                "n_spins": n_spins,
                "cpu_spin_steps_per_s": cpu_rate,
                "jax_spin_steps_per_s": gpu_rate,
                "speedup": gpu_rate / cpu_rate,
                "cpu_wall_s": dt_cpu,
                "jax_wall_s": dt_gpu,
            }
        )

    summary = {
        "has_jax": HAS_JAX,
        "jax_version": jax.__version__,
        "jax_devices": devices,
        "jax_platforms": platforms,
        "gpu_hardware": gpu_name,
        "max_cpu_vs_gpu_trajectory_diff": max_traj_diff,
        "gpu_max_spin_length_drift": gpu_spin_drift,
        "gpu_rel_energy_drift": gpu_rel_energy_drift,
        "scaling": perf_rows,
    }
    (results_dir / "gpu_jax_llg_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
        n_sp = [r["n_spins"] for r in perf_rows]
        cpu_m = [r["cpu_spin_steps_per_s"] / 1e6 for r in perf_rows]
        gpu_m = [r["jax_spin_steps_per_s"] / 1e6 for r in perf_rows]
        sp_up = [r["speedup"] for r in perf_rows]

        axes[0].loglog(n_sp, cpu_m, "o--", color="#718096", lw=1.8, label="CPU NumPy LLG")
        axes[0].loglog(n_sp, gpu_m, "s-", color="#2b6cb0", lw=2.2, label=f"JAX ({platforms[0].upper()}) LLG")
        axes[0].set_xlabel("Total Spins ($N = 2 L^2$)")
        axes[0].set_ylabel("Throughput ($10^6$ spin-steps / s)")
        axes[0].set_title(f"(a) Implicit-Midpoint LLG Throughput\n{gpu_name}")
        axes[0].legend(frameon=False)

        axes[1].semilogx(n_sp, sp_up, "D-", color="#2f855a", lw=2.2)
        axes[1].axhline(1.0, color="0.7", ls="--", lw=1.0)
        axes[1].set_xlabel("Total Spins ($N = 2 L^2$)")
        axes[1].set_ylabel("GPU / CPU Speedup Factor")
        axes[1].set_title(f"(b) CPU vs GPU Exact Trajectory\nmax diff = {max_traj_diff:.2e}")

        fig.tight_layout()
        fig.savefig(results_dir / "fig10_gpu_jax_llg_benchmark.png", bbox_inches="tight")
        plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    run_gpu_benchmark(make_plot=args.plot)
