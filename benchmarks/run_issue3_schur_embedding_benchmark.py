"""Reproduce the FP64 parity and frozen-parameter La3Ni2O7 ablation archive."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
NAMES = {"atomic_3d8": "Ni $3d^8$", "nio6_3d8_ct": "NiO$_6$", "bilayer_ni2o_ct": "Minimal bilayer"}
VARIANTS = {
    "baseline_minimal_bilayer": "Minimal bilayer",
    "planar_o_bath_1": "Planar bath, cap 1",
    "planar_o_bath_2": "Planar bath, cap 2",
    "enhanced_c4v_cf": "Crystal field",
    "hund_jh_shift": "Hund coupling",
    "apical_hybridization_shift": "Apical hopping / CT",
    "core_hole_screening": "Core-hole screening",
    "single_site_ct_comparison": "Single-site NiO$_6$",
}
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#C45016", "#008667", "#666A70"
SOLVERS = [
    ("Dense ED", "dense", None, GREY, "x"),
    ("Schur", "schur", "max_amp_error", BLUE, "o"),
    ("Block Lanczos", "block_lanczos", "block_max_amp_error", ORANGE, "s"),
    ("Direct Lanczos", "direct_lanczos", "direct_max_amp_error", GREEN, "^"),
]


def plot_results(schur: dict[str, Any], ablation: dict[str, Any], path: Path) -> None:
    """Plot numerical error and elapsed time separately from the physical spectra."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    with plt.rc_context({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 11, "legend.fontsize": 8,
        "axes.spines.right": False, "axes.spines.top": False, "savefig.facecolor": "white",
    }):
        fig, panels = plt.subplots(2, 2, figsize=(9.7, 6.6), layout="constrained")
        a, b, c, d = panels.ravel()
        models = schur["models"]
        axis = np.arange(len(models))
        for k, (label, timing, error, color, marker) in enumerate(SOLVERS):
            if error:
                a.plot(axis + (k - 2) * 0.085, [models[m][error] for m in models],
                       marker, color=color, ms=6, label=label)
            b.plot(axis + (k - 1.5) * 0.085, [1e3 * models[m]["wall_time_s"][timing] for m in models],
                   marker, color=color, ms=6, label=label)
        for ax in (a, b):
            ax.set_xticks(axis, [NAMES[m] for m in models])
            ax.set_xlim(-0.45, len(models) - 0.55)
            ax.grid(axis="y", color="0.9", lw=0.7)
            ax.set_axisbelow(True)
            ax.set_yscale("log")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
                      handlelength=1.1, columnspacing=0.9, borderaxespad=0)
        a.set_ylabel("Max. absolute amplitude error")
        b.set_ylabel("Wall time (ms)")
        a.set_title("a   Amplitude parity with dense ED", loc="left", pad=34)
        b.set_title("b   Wall time by solver", loc="left", pad=34)

        rows = ablation["variants"]
        loss = np.asarray(ablation["eloss_ev"])
        for name, style, color in [("baseline_minimal_bilayer", "-", GREY),
                                   ("planar_o_bath_1", ":", ORANGE), ("planar_o_bath_2", "--", BLUE)]:
            c.plot(loss, rows[name]["rixs_pi"], style, color=color, lw=1.5, label=VARIANTS[name])
        c.set_xlim(1.0, 2.5)
        window = (loss >= 1.0) & (loss <= 2.5)
        ymax = max(np.max(np.asarray(rows[name]["rixs_pi"])[window]) for name in list(VARIANTS)[:3])
        c.set_ylim(0, 1.09 * ymax)
        c.axvline(1.6, ls=":", lw=1, color="0.45", zorder=0)
        c.set_xlabel("Energy loss (eV)")
        c.set_ylabel(r"$\pi$-in RIXS intensity (arb. units)")
        c.legend(frameon=False, loc="upper right")
        c.set_title(r"c   Resonant Ni $L_3$ spectra", loc="left")

        for y, name in enumerate(VARIANTS):
            peak = rows[name]["peak_ev"]
            if peak is None:
                d.text(1.03, y, "No resolved peak", va="center", color=GREY, fontsize=8)
            else:
                d.plot(peak, y, marker="D" if y == 0 else "o", color=GREY if y == 0 else BLUE, ms=5)
        d.axvline(1.6, color=ORANGE, ls="--", lw=1)
        d.text(1.6, 1.015, "1.60 eV", color=ORANGE, transform=d.get_xaxis_transform(),
               ha="center", fontsize=8)
        d.set_xlim(1, 2.5)
        d.set_ylim(len(VARIANTS) - 0.5, -0.55)
        d.set_yticks(range(len(VARIANTS)), VARIANTS.values(), fontsize=8)
        d.xaxis.set_major_locator(MaxNLocator(5))
        d.set_xlabel("Peak energy loss (eV)")
        d.set_title("d   Feature nearest 1.60 eV", loc="left", pad=16)
        fig.savefig(path, dpi=400)
        plt.close(fig)


def main() -> None:
    """Archive measured values, simulation grids, input parameters and code fingerprints."""
    # Apply the same CPU thread budget to all timed solvers before loading BLAS.
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    import numpy as np
    import scipy

    from nickelsim.rixs import NiOClusterRIXSModel, benchmark_schur_vs_dense, run_la3ni2o7_1p6ev_ablation

    baseline = NiOClusterRIXSModel(model_type="bilayer_ni2o_ct")
    frozen = {
        "audit": "docs/cu_suite_transfer_audit.md",
        "model_type": baseline.model_type,
        "provenance": "literature_baseline_frozen",
        "initial_gap_ev": float(baseline.evals_init_ev[1]),
        "initial_state_9_excitation_ev": float(baseline.evals_init_ev[9]),
        "mean_apical_holes": baseline.ground_state_character()["n_apical_o_holes"],
        "z_polarized_xas_at_853_ev_20_k": baseline.compute_xas([853.0], [0, 0, 1], 20.0).item(),
    }
    del baseline
    schur = benchmark_schur_vs_dense()
    for name, row in schur["models"].items():
        if row["max_amp_error"] >= 1e-11 or max(row["block_max_amp_error"], row["direct_max_amp_error"]) >= 1e-10:
            raise ArithmeticError(f"FP64 amplitude parity failed for {name}: {row}")
        for parity in (row, row["block_spectral_parity"], row["direct_spectral_parity"]):
            if (parity["peak_mae_mev"] != 0 or parity["rel_area_error"] >= 1e-10
                    or parity["rixs_max_abs_error"] >= 1e-10 or parity.get("xas_max_abs_error", 0) >= 1e-10):
                raise ArithmeticError(f"Spectral parity failed for {name}")
    ablation = run_la3ni2o7_1p6ev_ablation()
    for name, row in ablation["variants"].items():
        if row["schur_spectrum_max_abs_error"] >= 1e-10:
            raise ArithmeticError(f"Embedded Schur spectrum disagrees with dense ED for {name}")
    inputs = ("src/nickelsim/rixs/cluster_multiplet.py", "src/nickelsim/rixs/schur_embedding.py",
              "src/nickelsim/rixs/bilayer_embedding.py", "benchmarks/run_issue3_schur_embedding_benchmark.py")
    report = {
        "issue": 3,
        "reference_model_revision": "4e67476",
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in inputs},
        "environment": {
            "platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0],
            "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
            "blas_threads": {name: os.environ.get(name) for name in THREAD_ENV},
            "memory_measurement": "tracemalloc peak in KiB; native solver workspace may be untracked",
        },
        "m0": frozen,
        "schur": schur,
        "ablation": ablation,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "issue3_m0_m2_schur_benchmark.json"
    serialized = json.dumps(report, indent=2, allow_nan=False)
    figure = RESULTS / "fig12_issue3_schur_embedding.png"
    plot_results(schur, ablation, figure)
    output.write_text(serialized + "\n", encoding="utf-8")
    print(output.relative_to(ROOT))
    print(figure.relative_to(ROOT))


if __name__ == "__main__":
    main()
