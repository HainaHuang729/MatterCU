"""Replay and archive the Issue #27 MatterCU-EPI (Epistemic Physics Inference) pilot."""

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
from mattercu.epi import run_issue27_epi_pilot

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue27_epi_pilot_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig25_issue27_epi_summary.png"


def plot_epi_summary(payload: dict, out_path: Path) -> Path:
    """Render 4-panel publication-grade Issue #27 MatterCU-EPI summary figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4), dpi=180)

    # Panel (a): Pilot A SECNO J1 conditional ladder & DAG N_eff
    ax = axes[0, 0]
    j1 = payload["pilot_a_secno"]["archived_j1_comparison"]
    dag = payload["evidence_dag_summary"]
    labels_a = [
        "Parent\nSmNiO2",
        "Strained p=0.18\nSurrogate",
        "Published OP\nFit (+/-4.7)",
        "MatterCU\nMode C (2-anc.)",
    ]
    vals_a = [
        j1["parent_smnio2_u5_k13_mev"],
        j1["strained_charged_p018_mev"],
        j1["published_op_fit_mev"],
        j1["mattercu_mode_c_mev"],
    ]
    errs_a = [0.0, 0.0, j1["published_op_fit_err_mev"], 0.0]
    colors_a = ["#4c72b0", "#c44e52", "#55a868", "#8172b3"]
    bars = ax.bar(labels_a, vals_a, yerr=errs_a, capsize=4, color=colors_a, width=0.56, alpha=0.92)
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel(r"$J_1$ ($\mathrm{meV}$, $S=1/2$ equiv.)")
    ax.set_title(r"(a) Pilot A SECNO: Conditional $J_1$ & Evidence DAG")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals_a):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + (6.0 if v == j1["published_op_fit_mev"] else 2.2),
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax.text(
        0.03,
        0.95,
        (
            f"Raw gap p=0.18 vs OP fit: {j1['arithmetic_gap_p018_minus_paper_mev']:.2f} meV (Jc={j1['strained_charged_p018_jc_mev']:.1f} meV)\n"
            f"-8x TB2J convention verified: {j1['tb2j_minus8x_convention_verified']} (ruled out)\n"
            f"DAG N_raw={dag['n_raw']} -> N_eff={dag['n_effective']:.2f} (OP fit & Mode C share sample)"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (b): EPI1 PhysicsConsistencySuite pass residuals vs bug injections
    ax = axes[0, 1]
    checks = payload["consistency_checks"]
    short_names = ["Herm.", "Hubb.", "D4h", "Schur", "Raman", "Ward", "BCS-AD"]
    pass_res = [max(c["residual_value"], 1e-16) for c in checks]
    bug_res = [max(c["counterexample_residual"], 1e-16) for c in checks]
    x = np.arange(len(checks))
    w = 0.36
    ax.bar(x - w / 2, pass_res, width=w, color="#55a868", label="Verified solver residual")
    ax.bar(x + w / 2, bug_res, width=w, color="#c44e52", label="Injected bug / regime break")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e3)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.3)
    ax.set_ylabel("Dimensionless / relative residual")
    ax.set_title("(b) EPI1 PhysicsConsistencySuite & Bug Injections")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper right")
    ax.text(
        0.03,
        0.95,
        f"{sum(1 for c in checks if c['passed'])}/{len(checks)} checks passed\n(establishes conditional parity only, NEVER truth)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (c): EPI3 Synthetic Discrepancy Controls (covariance & outlier robustness)
    ax = axes[1, 0]
    syn = payload["synthetic_validation_controls"]
    single = syn["single_pair_nonidentifiable_control"]
    sh = syn["shared_source_double_counting_control"]
    rob = syn["outlier_robustness_control"]
    ctrl_labels = [
        "Naive Indep.\nStd (Shared)",
        "DAG Cov.\nStd (Shared)",
        "Gaussian Fit\nL2 Err (Outlier)",
        "Student-t IRLS\nL2 Err (Outlier)",
    ]
    ctrl_vals = [
        sh["naive_indep_std"],
        sh["dag_cov_corrected_std"],
        rob["gaussian_l2_err"],
        rob["student_t_irls_l2_err"],
    ]
    ax.bar(ctrl_labels, ctrl_vals, color=["#8c8c8c", "#4c72b0", "#c44e52", "#55a868"], width=0.55)
    ax.set_ylim(0.0, 2.45)
    ax.set_ylabel("Uncertainty std / L2 recovery error")
    ax.set_title("(c) EPI3 Discrepancy Controls: Shared Sources & Outliers")
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.03,
        0.95,
        (
            f"Single pair (model vs exp): rank={single['identifiable_rank']}/{single['parameter_dim']} -> {single['status']}\n"
            f"Multi-modality rank={syn['multi_modality_identifiable_control']['fit']['identifiable_rank']}/3\n"
            f"Null control delta_logZ={syn['null_and_multiple_testing_control']['null_delta_log_z']:.2f} (< 2.5)"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (d): EPI4 DiagnosticAcquisition ranking & New-Physics Gate
    ax = axes[1, 1]
    queue = payload["pilot_a_secno"]["diagnostic_queue"]
    q_labels = ["Strain-Only\np=0 DFT", "Neutral\nSupercell", "Conv./k-grid\n(Ruled Out)", "cRPA+DMFT\n+BSE"]
    q_vals = [d["info_per_cost"] for d in queue]
    q_colors = ["#4c72b0", "#dd8452", "#8c8c8c", "#8172b3"]
    ax.barh(q_labels[::-1], q_vals[::-1], color=q_colors[::-1], height=0.52)
    ax.set_xlabel("Expected discrimination bits / resource cost")
    ax.set_title("(d) EPI4 DiagnosticAcquisition & Pilot B Gate")
    ax.grid(axis="x", alpha=0.3)
    pb = payload["pilot_b_pairing"]
    ax.text(
        0.42,
        0.34,
        (
            f"Top next run: {queue[0]['action_id']}\n"
            f"RPA vs ED comparable: {pb['comparability_rpa_vs_cluster_ed']['comparable']}\n"
            f"MgB2 EPC status: {pb['conventional_mgb2_epc_eliashberg']['status']}\n"
            f"New-Physics gate accepted: {pb['new_physics_gate_check']['new_physics_candidate_accepted']}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    fig.suptitle(
        f"MatterCU Issue #27 EPI Pilot | scientific_sha256={payload['scientific_payload_sha256'][:16]}...",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE, help="Output JSON archive path.")
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG plot path.")
    parser.add_argument(
        "--compare-scientific",
        type=Path,
        default=None,
        help="Compare deterministic scientific_payload_sha256 against an existing archived JSON.",
    )
    args = parser.parse_args()

    plot_target = args.plot
    if plot_target is None and args.output.resolve() == DEFAULT_ARCHIVE.resolve():
        plot_target = DEFAULT_PLOT

    ref_sha = None
    if args.compare_scientific is not None:
        ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
        ref_sha = ref.get("scientific_payload_sha256")

    report = run_issue27_epi_pilot(blind_mode=True)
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
        plot_epi_summary(payload, plot_target)

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
