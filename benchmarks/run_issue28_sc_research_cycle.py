"""Replay and archive Issue #28 MatterCU-SC Research Cycle 1 (R0-R5), Figure 26 & journal."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.update(
    VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from mattercu.contracts.hashing import file_hash
from mattercu.research import run_issue28_sc_research_cycle

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue28_sc_research_cycle1_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig26_issue28_sc_research_cycle1.png"
DEFAULT_JOURNAL = ROOT / "docs/sc_research_journal.md"


def plot_research_cycle1(payload: dict, out_path: Path) -> Path:
    """Render 4-panel Issue #28 SC Research Cycle 1 figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4), dpi=180)

    # Panel (a): R2 H-R2-1 Interlayer hopping t_perp sweep (non-monotonic channel switch)
    ax = axes[0, 0]
    t_rows = payload["r2_mechanism_tradeoffs"]["t_perp_tradeoff_sweep"]
    tp_ev = [r["t_perp_ev"] for r in t_rows]
    lam_a1g = [r["lambda_a1g_60k"] for r in t_rows]
    lam_b1g = [r["lambda_b1g_60k"] for r in t_rows]
    spin_abs = [abs(r["dimer_dz2_spin_corr_n4"]) for r in t_rows]
    ax.plot(tp_ev, lam_b1g, "o-", color="#c44e52", lw=2.0, label=r"RPA $\lambda_{B_{1g}}$ ($60\,\mathrm{K}$)")
    ax.plot(tp_ev, lam_a1g, "s-", color="#4c72b0", lw=2.0, label=r"RPA $\lambda_{A_{1g}}$ ($60\,\mathrm{K}$)")
    ax2 = ax.twinx()
    ax2.plot(
        tp_ev,
        spin_abs,
        "^--",
        color="#55a868",
        lw=1.6,
        label=r"$|\langle S_{z,0}^{d_{z^2}} S_{z,1}^{d_{z^2}}\rangle|$ (dimer ED)",
    )
    ax.set_xlabel(r"Interlayer hopping $t_\perp$ ($\mathrm{eV}$)")
    ax.set_ylabel(r"Bilayer RPA pairing $\lambda_\Gamma$")
    ax2.set_ylabel(r"Dimer ED $|\langle S_z S_z \rangle|$", color="#55a868")
    ax.set_title(r"(a) H-R2-1: Non-Monotonic $t_\perp$ & Channel Crossover")
    ax.set_ylim(0.0, 1.25)
    ax2.set_ylim(0.495, 0.540)
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left")

    # Panel (b): R2 H-R2-2 Correlation narrowing Z -> Pairing vs Stiffness Dome
    ax = axes[0, 1]
    z_rows = payload["r2_mechanism_tradeoffs"]["z_pairing_vs_coherence_sweep"]
    zs = [r["quasiparticle_z"] for r in z_rows]
    z_lam = [r["lambda_b1g_60k"] for r in z_rows]
    z_rho = [r["rho_s_5k_ev"] * 1000.0 for r in z_rows]
    ax.plot(zs, z_lam, "o-", color="#c44e52", lw=2.0, label=r"Pairing $\lambda_{B_{1g}}$ ($60\,\mathrm{K}$)")
    ax.set_xlabel(r"Quasiparticle weight $Z$ (more correlated $\leftarrow$)")
    ax.set_ylabel(r"$\lambda_{B_{1g}}$ (dimensionless)", color="#c44e52")
    ax.invert_xaxis()
    axb2 = ax.twinx()
    axb2.plot(
        zs,
        z_rho,
        "s-",
        color="#4c72b0",
        lw=2.0,
        label=r"Phase stiffness $\rho_s$ ($\mathrm{meV}$, $T=5\,\mathrm{K}$)",
    )
    axb2.set_ylabel(r"$\rho_s$ ($\mathrm{meV}$)", color="#4c72b0")
    ax.set_title(r"(b) H-R2-2: Correlation Pairing vs Stiffness Trade-Off")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axb2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper center")
    r3 = payload["r3_ideal_hamiltonian_map"]
    ax.text(
        0.04,
        0.18,
        f"Admissible ideal Z window: {r3['admissible_target_ranges']['quasiparticle_z_window']}\nPeak proxy scale @ Z={r3['optimal_tradeoff_window_z']:.2f} (NOT exp. Tc)",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (c): R2 delta_eg & mesh convergence check (12x12 vs 14x14)
    ax = axes[1, 0]
    deg_rows = payload["r2_mechanism_tradeoffs"]["delta_eg_and_mesh_check"]
    degs = [r["delta_eg_ev"] for r in deg_rows]
    l14 = [r["lambda_b1g_14x14"] for r in deg_rows]
    l12 = [r["lambda_b1g_12x12"] for r in deg_rows]
    x = np.arange(len(degs))
    w = 0.35
    ax.bar(x - w / 2, l14, width=w, color="#4c72b0", label="14x14 k-mesh")
    ax.bar(x + w / 2, l12, width=w, color="#dd8452", label="12x12 k-mesh")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d:.2f}" for d in degs])
    ax.set_xlabel(r"$e_g$ crystal-field splitting $\Delta_{e_g}$ ($\mathrm{eV}$)")
    ax.set_ylabel(r"$\lambda_{B_{1g}}$ ($60\,\mathrm{K}$)")
    ax.set_ylim(0.0, 1.35)
    ax.set_title(r"(c) R2 Orbital Splitting $\Delta_{e_g}$ & Mesh Parity")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper right")
    ax.text(
        0.03,
        0.95,
        f"Max |lam_14 - lam_12|: {max(r['mesh_diff_abs'] for r in deg_rows):.4f}\nLive R1 weak control: {payload['r1_regime_discrimination']['live_solver_discrimination']['weak_control_b1g_lambda']:.3f} vs LNO {payload['r1_regime_discrimination']['live_solver_discrimination']['correlated_lno_b1g_lambda']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (d): R4-R5 Multi-Metric Frontier & EPI Discriminating Cycle 2 Queue
    ax = axes[1, 1]
    q = payload["r4_r5_candidate_frontier"]["epi_ranked_next_actions"]
    q_names = [
        "SECNO Strain-Only\np=0 vs Jellium",
        "Integrate #18 SC3\nEPW on MgB2",
        "Live CHPC cRPA\nLa3Ni2O7 0-30 GPa",
    ]
    q_vals = [a["info_per_cost"] for a in q]
    ax.barh(q_names[::-1], q_vals[::-1], color=["#4c72b0", "#55a868", "#8172b3"][::-1], height=0.48)
    ax.set_xlabel("Expected discrimination bits / resource cost (#27 EPI)")
    ax.set_title("(d) R5 Research Gate & Cycle 2 Priority Queue")
    ax.grid(axis="x", alpha=0.3)
    fr = payload["r4_r5_candidate_frontier"]
    ax.text(
        0.38,
        0.42,
        (
            f"RT ambient candidates promoted: {fr['ambient_room_temp_candidates_promoted']}\n"
            f"Baselines tracked: {fr['baseline_references_tracked']} | Track A deferred: {fr['deferred_track_a_targets']}\n"
            f"Excluded cluster artifact: {fr['excluded_artifacts']}\n"
            f"New-Physics gate accepted: {fr['new_physics_gate']['new_physics_candidate_accepted']}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    fig.suptitle(
        f"MatterCU Issue #28 SC Research Cycle 1 | scientific_sha256={payload['scientific_payload_sha256'][:16]}...",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def write_research_journal(payload: dict, journal_path: Path) -> Path:
    """Persist structured, replayable Issue #28 research frontier journal."""
    journal_path = Path(journal_path)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MatterCU Superconductivity Research Journal (Issue #28)",
        "",
        f"> **Active Cycle**: `{payload['cycle_id']}` · **Sealed Scientific SHA-256**: `{payload['scientific_payload_sha256']}`",
        "> **Scope Guardrail**: Zero ambient-pressure room-temperature candidates promoted (`0`); Track A (`MgB2`/hydrides) remains explicitly deferred until `#18 SC3` DFPT/EPW/Eliashberg integration.",
        "",
        payload["research_note_markdown"].strip(),
        "",
        "## Frontier Candidates (Non-Collapsed Multi-Metric View)",
        "",
        "| Candidate ID | Formula | P (GPa) | Stability Class | Pairing $T_{\\mathrm{pair}}$ / Bound (K) | Status | Discovery Claimed |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for c in payload["candidates"]:
        p_str = f"{c['operating_pressure_gpa']:.1f}" if c["operating_pressure_gpa"] is not None else "N/A"
        sc_str = (
            f"{c['pairing_scale_k']:.2f} / {c['coherence_bound_k']:.2f}"
            if c["pairing_scale_k"] is not None and c["coherence_bound_k"] is not None
            else "deferred/excluded"
        )
        lines.append(
            f"| `{c['candidate_id']}` | {c['material_formula']} | {p_str} | `{c['stability_class']}` | {sc_str} | `{c['pareto_status']}` | `{c['experimental_discovery_claimed']}` |"
        )
    lines.extend(
        ["", "## Tracked Hypotheses", "", "| ID | Stage | Status | Summary |", "| --- | --- | --- | --- |"]
    )
    for h in payload["hypotheses"]:
        lines.append(f"| `{h['hypothesis_id']}` | `{h['stage']}` | `{h['status']}` | {h['statement']} |")
    lines.append("")
    journal_path.write_text("\n".join(lines), encoding="utf-8")
    return journal_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE, help="Output JSON archive path.")
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG plot path.")
    parser.add_argument("--journal", type=Path, default=None, help="Optional Markdown research journal path.")
    parser.add_argument(
        "--compare-scientific",
        type=Path,
        default=None,
        help="Compare deterministic scientific_payload_sha256 against an existing archived JSON.",
    )
    args = parser.parse_args()

    plot_target = args.plot
    journal_target = args.journal
    if args.output.resolve() == DEFAULT_ARCHIVE.resolve():
        plot_target = plot_target or DEFAULT_PLOT
        journal_target = journal_target or DEFAULT_JOURNAL

    ref_sha = None
    if args.compare_scientific is not None:
        ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
        ref_sha = ref.get("scientific_payload_sha256")

    report = run_issue28_sc_research_cycle(blind_mode=True)
    payload = report.to_dict()

    if ref_sha is not None and ref_sha != payload["scientific_payload_sha256"]:
        raise SystemExit(
            f"scientific_payload_sha256 mismatch: expected {ref_sha}, "
            f"got {payload['scientific_payload_sha256']}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    if plot_target is not None:
        plot_research_cycle1(payload, plot_target)
    if journal_target is not None:
        write_research_journal(payload, journal_target)

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
