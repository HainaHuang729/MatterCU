"""Replay and archive the Issue #26 MatterCU CU-Transfer autonomous superconductivity pilot."""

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
from mattercu.cu_transfer import run_issue26_cu_transfer_pilot

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue26_cu_transfer_pilot_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig24_issue26_cu_transfer_summary.png"


def plot_cu_transfer_summary(payload: dict, out_path: Path) -> Path:
    """Render 4-panel publication-grade Issue #26 CU-Transfer pilot figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.4), dpi=180)

    # Panel (a): M1 PairingAD parameter sensitivities & AD-vs-FD verification
    ax = axes[0, 0]
    a1g = payload["m1_pairing_ad"]["la3ni2o7_a1g_report"]
    b1g = payload["m1_pairing_ad"]["la3ni2o7_b1g_report"]
    p_labels = ["t_par", "t_perp", "delta_eg", "u_eff", "jh", "filling"]
    p_keys = ["t_parallel_ev", "t_perp_ev", "delta_eg_ev", "u_eff_ev", "jh_ev", "filling"]
    x = np.arange(len(p_keys))
    w = 0.36
    vals_a1g = [a1g["gradients"][k] for k in p_keys]
    vals_b1g = [b1g["gradients"][k] for k in p_keys]
    ax.bar(
        x - w / 2,
        vals_a1g,
        width=w,
        color="#4c72b0",
        label=r"$A_{1g}$ ($s_\pm$, $\lambda=%.2f$)" % a1g["lambda_pair"],
    )
    ax.bar(
        x + w / 2,
        vals_b1g,
        width=w,
        color="#c44e52",
        label=r"$B_{1g}$ ($d$, $\lambda=%.2f$)" % b1g["lambda_pair"],
    )
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_ylim(-24.0, 42.0)
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels, fontsize=8.5)
    ax.set_ylabel(r"Pairing sensitivity $\partial\lambda / \partial\theta_j$")
    ax.set_title("(a) M1 PairingAD: Implicit Fixed-$n$ Gradients")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower right")
    ax.text(
        0.03,
        0.95,
        (
            f"AD vs FD rel err: {max(a1g['ad_vs_fd_max_rel_err'], b1g['ad_vs_fd_max_rel_err']):.2e}\n"
            f"Non-Hermitian L/R: {max(a1g['nonhermitian_lr_err'], b1g['nonhermitian_lr_err']):.2e}\n"
            f"B1g pressure grad: {b1g['physical_pressure_path_grad']:+.4f}/GPa"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (b): M2 FreeKnotPairing averaging-kernel diagonal & probe-identifiability rank
    ax = axes[0, 1]
    m2_inj = payload["m2_freeknot_pairing"]["known_truth_injection"]
    m2_null = payload["m2_freeknot_pairing"]["null_reference_control"]
    mpf_gain = payload["m2_freeknot_pairing"]["mpf_sc2_information_gain"]
    r_diag = np.asarray(m2_inj["averaging_kernel_diag"], dtype=float)
    kx = np.arange(len(r_diag))
    knot_labels = ["S0(0)", "S1(M/2)", "S2(M)", "C(0)", "Ph(B1g)", "U_ref"]
    colors_k = ["#4c72b0", "#4c72b0", "#4c72b0", "#dd8452", "#55a868", "#8172b3"]
    ax.bar(kx, r_diag, color=colors_k, width=0.62, alpha=0.9)
    ax.axhline(1.0, color="#222222", ls="--", lw=1.0, alpha=0.6)
    ax.set_ylim(0.0, 1.15)
    ax.set_xticks(kx)
    ax.set_xticklabels(knot_labels, fontsize=8.0)
    ax.set_ylabel(r"Averaging-kernel diagonal $R_{kk}$")
    ax.set_title("(b) M2 FreeKnotPairing: Identifiability & Null Controls")
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.03,
        0.22,
        (
            f"Eff. rank: {mpf_gain['arpes_raman_only_rank']:.2f} (ARPES/Raman) -> {mpf_gain['full_multiprobes_rank']:.2f} (+RIXS/INS)\n"
            f"Inj ΔlogZ={m2_inj['delta_log_z']:.1f} (p={m2_inj['look_elsewhere_global_p']:.3f}, RMSE={m2_inj['injection_recovery_rmse']:.3f})\n"
            f"Null ΔlogZ={m2_null['delta_log_z']:.1f} (p={m2_null['look_elsewhere_global_p']:.3f}, {m2_null['verdict']})"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (c): M3 QuantumZoom Schur vs Naive static drop & finite-size stiffness
    ax = axes[1, 0]
    m3 = payload["m3_quantum_zoom"]
    errs = [max(m3["schur_vs_full_max_rel_err"], 1e-16), m3["naive_static_drop_err"]]
    ax.bar(
        ["Retarded\nFeshbach-Schur", "Naive Static\nO-2p Drop"],
        errs,
        color=["#55a868", "#c44e52"],
        width=0.52,
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 2.0)
    ax.set_ylabel(
        r"Resolvent error $\|G_{PP}^{\mathrm{approx}} - G_{PP}^{\mathrm{full}}\| / \|G_{PP}^{\mathrm{full}}\|$"
    )
    ax.set_title("(c) M3 QuantumZoom: Schur Downfolding vs O-2p Drop")
    ax.grid(axis="y", alpha=0.3)
    rho_map = m3["finite_size_stiffness"]["rho_s_by_mesh_ev"]
    stiff_str = ", ".join(f"{k}={v:.4f}" for k, v in rho_map.items())
    ax.text(
        0.04,
        0.94,
        (
            f"P={m3['p_dim']}, Q={m3['q_dim']} (Schur rel err={m3['schur_vs_full_max_rel_err']:.2e})\n"
            f"Static Q-drop rel err={m3['naive_static_drop_err']:.3f} | Σ_P norm={m3['complement_feedback_norm']:.2f}\n"
            f"Stiffness (eV): {stiff_str} (drift={m3['finite_size_stiffness']['l16_to_l32_rel_drift']:.2%})\n"
            f"2-site dimer ED: exploratory only (never -> Tc)"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (d): M4 ActiveMatterDiscovery CRN Sobol vs Active EIG RMSE & ESS
    ax = axes[1, 1]
    m4 = payload["m4_active_discovery"]["sobol_vs_active_ablation"]
    ess = payload["m4_active_discovery"]["importance_reweighting_ess"]
    rmses = [m4["uncalibrated_lf_rmse"], m4["sobol_crn_rmse"], m4["active_eig_rmse"]]
    ax.bar(
        ["Uncalibrated LF\n(10x10)", "CRN Sobol + GP\n(N=8 HF)", "Active EIG + GP\n(N=8 HF)"],
        rmses,
        color=["#8c8c8c", "#4c72b0", "#dd8452"],
        width=0.55,
    )
    ax.set_ylabel(r"Held-out HF $\lambda_{A_{1g}}$ RMSE")
    ax.set_ylim(0.0, 0.195)
    ax.set_title("(d) M4 ActiveMatterDiscovery: LF->HF GP Calibration")
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.04,
        0.94,
        (
            f"HF budget N={m4['hf_budget']} ({m4['n_seed']} seed + {m4['hf_budget'] - m4['n_seed']} acq)\n"
            f"ESS={ess['ess']:.2f}/{ess['n_samples']} (frac={ess['ess_fraction']:.3f} >= 0.25)\n"
            f"95% CI coverage={m4['active_95pct_interval_coverage']:.2%} | OOD guard={m4['ood_probe_rejected']}\n"
            f"Pilot B (MgB2): {payload['m5_pilot_b_conventional_epc']['status']}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    fig.suptitle(
        f"MatterCU Issue #26 CU-Transfer Pilot | scientific_sha256={payload['scientific_payload_sha256'][:16]}...",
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
    parser.add_argument("--budget", type=int, default=8, help="HF acquisition budget for M4.")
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

    report = run_issue26_cu_transfer_pilot(hf_budget=int(args.budget), blind_mode=True)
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
        plot_cu_transfer_summary(payload, plot_target)

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
