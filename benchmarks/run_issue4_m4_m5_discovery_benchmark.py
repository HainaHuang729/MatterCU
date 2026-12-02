"""Benchmark & Figure 17 generator for Issue #4 M4 (cross-material extrapolation) & M5 (inverse design & beamtime EIG)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nickelsim.platform import (
    InverseDesignTarget,
    optimize_experimental_beamtime,
    run_cross_material_extrapolation,
    run_inverse_materials_design,
)


def main() -> None:
    t0 = time.perf_counter()
    m4_report = run_cross_material_extrapolation(seed=42)
    inv_res = run_inverse_materials_design(
        InverseDesignTarget(
            target_magnon_bandwidth_mev=165.0,
            target_raman_b1g_mev=198.0,
            target_dd_peak_ev=1.65,
            target_dz2_hole_fraction=None,
        ),
        seed=42,
    )
    beam_res = optimize_experimental_beamtime(target_risk_mev=12.0, seed=42)
    wall_s = round(time.perf_counter() - t0, 3)

    payload = {
        "wall_time_s": wall_s,
        "m4_cross_material": m4_report.to_dict(),
        "m5_inverse_design": inv_res.to_dict(),
        "m5_beamtime_optimizer": beam_res.to_dict(),
    }

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "issue4_m4_m5_discovery_benchmark.json"
    fig_path = out_dir / "fig17_issue4_m4_m5_discovery.png"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=180)
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel (a): Cross-material INS & Raman landmarks across 4 material families
    ax = axes[0, 0]
    e_lno, e_nd, e_lco, e_am = m4_report.entries
    names = ["La3Ni2O7\n(Bilayer)", "NdNiO2\n(d9)", "La2CuO4\n(Cuprate)", "d-Wave\nAltermagnet"]
    ins_vals = [
        e_lno.metrics["ins_peak_mev"],
        e_nd.metrics["ins_zone_boundary_mev"],
        e_lco.metrics["ins_zone_boundary_mev"],
        e_am.metrics["max_splitting_h00_mev"],
    ]
    ram_vals = [
        e_lno.metrics["raman_b1g_peak_mev"],
        e_nd.metrics["raman_b1g_peak_mev"],
        e_lco.metrics["raman_b1g_peak_mev"],
        0.0,
    ]
    x = np.arange(len(names))
    w = 0.34
    ax.bar(x - w / 2, ins_vals, width=w, color="#1f77b4", label="Magnon / Splitting (meV)")
    ax.bar(x + w / 2, ram_vals, width=w, color="#d62728", alpha=0.85, label="Raman B1g 2-Magnon (meV)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Energy Scale (meV)")
    ax.set_title("(a) M4 Cross-Material Validation (4 Quantum Families)")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Out-of-condition extrapolation & 95% UQ breakdown at structural transition
    ax = axes[0, 1]
    diags = m4_report.extrapolation_diagnostics
    c_labels = ["Ambient", "P=5 GPa", "eps=-2%", "eps=+2%", "P=20 GPa\n(OOD Tilt)"]
    preds = [d.predicted_peak_mev for d in diags]
    refs = [d.reference_peak_mev for d in diags]
    ci95 = [1.96 * d.uncertainty_mev for d in diags]
    xc = np.arange(len(c_labels))
    ax.errorbar(xc, preds, yerr=ci95, fmt="o", capsize=4, color="#1f77b4", label="Surrogate +/- 95% CI")
    ax.plot(xc, refs, "s--", color="#ff7f0e", markersize=6, label="Reference w/ Tilt Transition")
    ax.axvspan(3.55, 4.45, color="#d62728", alpha=0.10, label="OOD Failure Regime")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8.5)
    ax.set_ylabel("Zone-Boundary Magnon (meV)")
    ax.set_title("(b) Cross-Condition Extrapolation & Domain Breakdown")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # Panel (c): M5 Inverse materials design Pareto front & multi-solution degeneracy
    ax = axes[1, 0]
    feasible = [c for c in inv_res.candidates if c.passed_stability and c.pareto_rank != 0]
    pfront = inv_res.pareto_front
    degen = inv_res.degenerate_solutions
    ax.scatter(
        [c.strain_energy_cost for c in feasible],
        [c.target_mismatch for c in feasible],
        s=32,
        c="#7f7f7f",
        alpha=0.55,
        label="Stable Dominated",
    )
    ax.scatter(
        [c.strain_energy_cost for c in pfront],
        [c.target_mismatch for c in pfront],
        s=65,
        c="#1f77b4",
        edgecolor="black",
        zorder=4,
        label="Pareto Front (Rank 0)",
    )
    ax.scatter(
        [c.strain_energy_cost for c in degen],
        [c.target_mismatch for c in degen],
        s=95,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=1.8,
        zorder=5,
        label=f"Degenerate Routes ({len(degen)})",
    )
    ax.set_xlabel("Tuning / Strain Energy Cost (dimless)")
    ax.set_ylabel("Normalized Observable Mismatch")
    ax.set_title("(c) M5 Pareto Inverse Design (No Tc Heuristic)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # Panel (d): M5 Cost-aware beamtime optimization vs expensive-first baseline
    ax = axes[1, 1]
    h_cost = [r.cumulative_beamtime_hours for r in beam_res.cost_aware_schedule]
    s_cost = [max(r.blind_rixs_peak_std_mev, r.blind_ins_peak_std_mev) for r in beam_res.cost_aware_schedule]
    h_exp = [r.cumulative_beamtime_hours for r in beam_res.expensive_first_baseline]
    s_exp = [max(r.blind_rixs_peak_std_mev, r.blind_ins_peak_std_mev) for r in beam_res.expensive_first_baseline]
    ax.plot(h_cost, s_cost, "o-", color="#2ca02c", lw=2.0, label="Cost-Aware (EIG/h)")
    ax.plot(h_exp, s_exp, "s--", color="#9467bd", lw=1.8, label="INS+RIXS First Baseline")
    ax.axhline(beam_res.target_risk_mev, color="#d62728", ls=":", lw=1.4, label=f"Target Risk ({beam_res.target_risk_mev:.0f} meV)")
    offsets = {
        "xrd": (-4, -12),
        "raman": (6, 6),
        "xps": (7, 5),
        "rixs": (6, 6),
    }
    for row in beam_res.cost_aware_schedule[:4]:
        ax.annotate(
            row.chosen_channel.upper(),
            (row.cumulative_beamtime_hours, max(row.blind_rixs_peak_std_mev, row.blind_ins_peak_std_mev)),
            textcoords="offset points",
            xytext=offsets.get(row.chosen_channel, (6, 5)),
            fontsize=7.5,
            color="#1b5e20",
        )
    ax.set_xlabel("Cumulative Synchrotron/Neutron Beamtime (hours)")
    ax.set_ylabel("Max Blind Predictive Std (meV)")
    ax.set_title(f"(d) Beamtime Optimizer (Saved {beam_res.beamtime_saved_hours:.2f} h)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved Figure: {fig_path}")
    print(f"Wall time: {wall_s:.3f} s")
    print(f"M4 summary: {m4_report.summary}")
    print(f"M5 Pareto front: {len(inv_res.pareto_front)}, Degenerate solutions: {len(inv_res.degenerate_solutions)}")
    print(
        f"M5 Beamtime saved: {beam_res.beamtime_saved_hours:.2f} h "
        f"({100.0 * beam_res.beamtime_reduction_fraction:.1f}%), "
        f"OOD nominal chi2/dof={beam_res.ood_nominal.chi2_per_dof:.2f}, "
        f"anomaly chi2/dof={beam_res.ood_anomaly.chi2_per_dof:.2f}"
    )


if __name__ == "__main__":
    main()
