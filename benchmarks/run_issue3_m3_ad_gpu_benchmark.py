"""Reproduce Issue #3 M3 derivative, design and batch parity measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
BLUE, ORANGE, GREEN = "#0072B2", "#C44E10", "#008467"
PARAM_LABELS = {
    "F0_dd_ev": r"$F^0_{dd}$", "F2_dd_ev": r"$F^2_{dd}$", "F4_dd_ev": r"$F^4_{dd}$",
    "F0_dp_ev": r"$F^0_{dp}$", "F2_dp_ev": r"$F^2_{dp}$", "G1_dp_ev": r"$G^1_{dp}$",
    "G3_dp_ev": r"$G^3_{dp}$", "zeta_3d_ev": r"$\zeta_{3d}$", "zeta_2p_ev": r"$\zeta_{2p}$",
    "ten_dq_ev": r"$10Dq$", "ds_ev": r"$D_s$", "dt_ev": r"$D_t$",
    "gamma_ev": r"$\Gamma$", "edge_energy_ev": r"$E_{edge}$", "theta_deg": r"$\theta$",
    "two_theta_deg": r"$2\theta$", "phi_deg": r"$\phi$", "t_perp_ev": r"$t_\perp$",
    "delta_apical_ev": r"$\Delta_{ap}$", "v_planar_bath_ev": r"$V_{pl}$",
    "delta_planar_ev": r"$\Delta_{pl}$", "u_pd_screen_ev": r"$U_{pd}$",
    "j_interlayer_ev": r"$J_\perp$",
}


def plot_results(data: dict[str, Any], path: Path) -> None:
    """Plot absolute derivative errors, design metrics, parity and measured scaling."""
    import matplotlib.pyplot as plt
    import numpy as np

    with plt.rc_context({"font.size": 9, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False}):
        fig = plt.figure(figsize=(11.8, 7.1), layout="constrained")
        outer = fig.add_gridspec(2, 2, wspace=0.08, hspace=0.12)
        a = fig.add_subplot(outer[0, 0])
        cases = [case["rixs"] for case in data["ad"].values()]
        names = [name for case in cases for name in case["parameter_names"]]
        indices = np.arange(len(names))
        styles = [(BLUE, "o"), (ORANGE, "x"), (GREEN, "^")]
        for k, (color, marker) in enumerate(styles):
            errors = [e for case in cases for e in case["steps"][k]["per_parameter_abs_error"]]
            a.scatter(indices + (k - 1) * 0.14, errors, s=19, marker=marker, color=color,
                      label=rf"$h=10^{{{-4-k}}}$")
        a.set_yscale("symlog", linthresh=1e-13)
        max_error = max(row["max_abs_error"] for case in cases for row in case["steps"])
        a.set_ylim(top=max_error * 20)
        a.set_xticks(indices, [PARAM_LABELS[n] for n in names], rotation=75)
        a.set_yticks([0., 1e-12, 1e-10, 1e-8, 1e-6, 1e-4])
        a.set_xlim(-0.8, len(names) - 0.2)
        a.grid(axis="y", alpha=0.20)
        a.set_ylabel("Max. absolute derivative error")
        a.set_xlabel("Hamiltonian (eV) and geometry (degrees)")
        a.set_title("a   RIXS Jacobian vs central differences", loc="left")
        a.legend(ncols=3, fontsize=8, columnspacing=0.8, handletextpad=0.15)

        bgrid = outer[0, 1].subgridspec(1, 2, width_ratios=(1, 1.2), wspace=0.12)
        b, probes = fig.add_subplot(bgrid[0, 0]), fig.add_subplot(bgrid[0, 1])
        sv = data["fisher"]["whitened_j_singular_values"]
        b.semilogy(np.arange(1, len(sv) + 1), sv, color=BLUE, marker="o")
        b.set_xticks(np.arange(1, len(sv) + 1))
        b.set_xlabel("Singular direction")
        b.set_ylabel("Whitened Jacobian singular value")
        b.grid(axis="y", alpha=0.20)
        b.set_title("b   Fisher directions", loc="left")
        ranks = data["design"]["ranking"]
        probes.barh([r["probe"].upper() for r in ranks], [r["eig_nats"] for r in ranks],
                    height=0.55, color=GREEN)
        probes.invert_yaxis()
        probes.set_xlabel("Expected information gain (nats)")
        probes.set_title("Auxiliary probe design", loc="left")

        c = fig.add_subplot(outer[1, 0])
        parity = data["parity"]
        row = 1
        c.semilogy(data["loss_ev"], parity["strict"][row], color=BLUE, lw=1.8, label="Strict FP64")
        fallback = parity["report"]["fallback_triggered"]
        c.semilogy(data["loss_ev"], parity["fast_effective"][row], color=ORANGE, ls="--",
                   lw=1.3, label="FP64 fallback" if fallback else "Mixed precision")
        report = parity["report"]
        summary = (f"Peak MAE  {report['peak_mae_mev']:.2g} meV\n"
                   f"Relative area error  {report['rel_area_err']:.2g}\n"
                   f"Normalized max. error  {report['norm_spec_err']:.2g}")
        c.text(0.98, 0.96, summary, transform=c.transAxes, ha="right", va="top",
               fontsize=8, bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none"})
        c.legend(loc="lower left", fontsize=8)
        c.set_xlabel("Energy loss (eV)")
        c.set_ylabel("RIXS intensity (arb. units)")
        c.set_title(f"c   Precision gate at {data['incident_ev'][row]:.2f} eV", loc="left")

        d = fig.add_subplot(outer[1, 1])
        mem = d.twinx()
        mem.spines["right"].set_visible(True)
        rows = data["throughput"]
        batch = [r["batch_size"] for r in rows]
        rate, = d.plot(batch, [r["spectra_per_s"] for r in rows], color=BLUE,
                       marker="o", label="Maps per second")
        traced, = mem.plot(batch, [r["peak_cpu_alloc_kb"] / 1024 for r in rows],
                           color=ORANGE, ls="--", marker="s", label="Traced host memory")
        lines = [rate, traced]
        if all(r["peak_gpu_bytes"] is not None for r in rows) and data["hardware_info"]["device_kind"] == "gpu":
            gpu, = mem.plot(batch, [r["peak_gpu_bytes"] / 2**20 for r in rows],
                            color=GREEN, ls=":", marker="^", label="Device high-water mark")
            lines.append(gpu)
        d.set_xscale("log", base=2)
        d.set_xticks(batch, [str(b) for b in batch])
        d.set_xlabel("Distinct Hamiltonians per batch")
        d.set_ylabel("End-to-end throughput (maps/s)", color=BLUE)
        mem.set_ylabel("Peak allocation (MiB)", color=ORANGE)
        d.set_ylim(0, 1.30 * max(r["spectra_per_s"] for r in rows))
        mem.set_ylim(0, 1.15 * max(float(max(line.get_ydata())) for line in lines[1:]))
        d.legend(handles=lines, loc="upper left", fontsize=8)
        d.set_title(f"d   Strict batch scaling · {data['hardware_info']['device_kind'].upper()}", loc="left")
        fig.savefig(path, dpi=320, facecolor="white")
        plt.close(fig)


def main() -> None:
    """Record the exact inputs, code fingerprints and software/hardware environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--output-json", type=Path, default=RESULTS / "issue3_m3_ad_gpu_benchmark.json")
    parser.add_argument("--output-fig", type=Path, default=RESULTS / "fig13_issue3_m3_ad_gpu.png")
    args = parser.parse_args()
    thread_env = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
    for key in thread_env:
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    from nickelsim.rixs.gpu_backend import benchmark_ad_and_gpu_parity

    data = benchmark_ad_and_gpu_parity(args.device, batch_sizes=(1, 2, 4, 8, 16, 32))
    sources = [Path(__file__).resolve()] + [ROOT / "src/nickelsim/rixs" / (mod + ".py")
               for mod in ("differentiable", "gpu_backend", "cluster_multiplet", "bilayer_embedding",
                           "spectrometer")]
    data["reproducibility"] = {
        "requested_device": args.device, "python": platform.python_version(),
        "platform": platform.platform(), "machine": platform.machine(),
        "versions": {p: version(p) for p in ("numpy", "scipy", "matplotlib", "h5py")},
        "thread_environment": {k: os.environ[k] for k in thread_env},
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    }
    for output in (args.output_json, args.output_fig):
        output.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(data, args.output_fig)
    gate = data["parity"]["report"]
    print(f"{data['hardware_info']['device_name']} | parity_passed={gate['parity_passed']} | "
          f"dense FP64 max error={data['parity']['dense_strict_max_abs_error']:.3g}")
    print(args.output_json)
    print(args.output_fig)


if __name__ == "__main__":
    main()
