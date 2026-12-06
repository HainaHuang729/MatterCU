"""Replay and archive the Issue #25 MatterCU-SIS (Symmetry & Invariant Solver) pilot."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import math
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
from mattercu.sis import KB_EV_PER_K, run_issue25_sis_pilot

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue25_sis_pilot_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig23_issue25_sis_summary.png"


def plot_sis_summary(payload: dict, out_path: Path) -> Path:
    """Render 4-panel publication-grade Issue #25 SIS pilot figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=180)

    # Panel (a): Symmetry-resolved lambda_Gamma(T) for OP_SECNO_5wf_DMFT_Z_RPA
    ax = axes[0, 0]
    pilots = payload["p1_pairing"]["nickelate_pairing_pilots"]
    pilot_key = "OP_SECNO_5wf_DMFT_Z_RPA" if "OP_SECNO_5wf_DMFT_Z_RPA" in pilots else next(iter(pilots))
    chans = pilots[pilot_key]["channels"]
    colors = {"B1g": "#c44e52", "A1g": "#4c72b0", "B2g": "#55a868", "Eu": "#8172b3"}
    for ir, ch in chans.items():
        ax.plot(
            ch["temperatures_k"],
            ch["lambdas"],
            "o-",
            color=colors.get(ir, "#555555"),
            lw=1.8,
            ms=4.5,
            label=f"{ir} ({ch['status']})",
        )
    ax.axhline(1.0, color="#222222", ls="--", lw=1.2, label=r"$\lambda = 1$")
    tp = chans["B1g"].get("t_pair_k")
    if tp is not None:
        ax.axvline(
            tp,
            color="#c44e52",
            ls=":",
            lw=1.2,
            label=f"$T_{{\\mathrm{{pair}}}}^{{B_{{1g}}}} = {tp:.1f}\\,\\mathrm{{K}}$",
        )
    ax.set_xlabel("Temperature $T$ (K)")
    ax.set_ylabel(r"Leading eigenvalue $\lambda_\Gamma(T)$")
    ax.set_title(f"(a) Symmetry-Resolved Pairing ({pilot_key})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel (b): Phase stiffness rho_s^bare vs KT-RG rho_s^R and BKT crossing
    ax = axes[0, 1]
    coh_dict = payload["p1_phase_coherence"]
    coh_key = "NdNiO2_5wf_RPA" if "NdNiO2_5wf_RPA" in coh_dict else next(iter(coh_dict))
    if coh_dict[coh_key].get("t_bkt_rg_k") is None:
        for k, v in coh_dict.items():
            if v.get("t_bkt_rg_k") is not None:
                coh_key = k
                break
    coh = coh_dict[coh_key]
    ts = np.asarray(coh["temperatures_k"], dtype=float)
    rho_bare_k = np.asarray(coh["rho_s_bare_ev"], dtype=float) / KB_EV_PER_K
    rho_rg_k = np.asarray(coh["rho_s_rg_ev"], dtype=float) / KB_EV_PER_K
    bkt_line = (2.0 / math.pi) * ts
    ax.plot(ts, rho_bare_k, "o-", color="#4c72b0", lw=1.8, ms=4, label=r"$\rho_s^{\mathrm{bare}} / k_B$")
    ax.plot(
        ts, rho_rg_k, "s-", color="#dd8452", lw=1.8, ms=4, label=r"$\rho_s^{\mathrm{RG}} / k_B$ (KT vortex)"
    )
    ax.plot(ts, bkt_line, "--", color="#222222", lw=1.2, label=r"$\frac{2}{\pi} T$ (BKT jump)")
    if coh.get("t_bkt_rg_k") is not None:
        ax.axvline(
            coh["t_bkt_rg_k"],
            color="#dd8452",
            ls=":",
            label=f"$T_{{\\mathrm{{BKT}}}}^{{\\mathrm{{RG}}}}={coh['t_bkt_rg_k']:.1f}$ K",
        )
    if coh.get("t_pair_k") is not None:
        ax.axvline(
            coh["t_pair_k"],
            color="#c44e52",
            ls=":",
            label=f"$T_{{\\mathrm{{pair}}}}={coh['t_pair_k']:.1f}$ K",
        )
    ax.set_xlabel("Temperature $T$ (K)")
    ax.set_ylabel(r"Phase stiffness $\rho_s / k_B$ (K)")
    ax.set_title(f"(b) Bare vs KT-RG Phase Stiffness ({coh_key})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (c): alpha_computed across controlled families (xi_GL vs xi_pair) against 1/(16*pi)
    ax = axes[1, 0]
    pts = payload["p1_p2_discovery"]["sweep_summary"]["points"]
    fam_order = ["hubbard_2d_rpa", "nickelate_hyb_strain", "holdout_layered_3d", "holdout_bcs_control"]
    fam_labels = ["2D Hubbard", "Ni Hyb/Strain", "3D Crossover", "BCS Ctrl (U fixed)"]
    for idx, (fam, flab) in enumerate(zip(fam_order, fam_labels)):
        fpts = [p for p in pts if p["family"] == fam]
        if not fpts:
            continue
        x_gl = np.full(len(fpts), idx - 0.14) + np.linspace(-0.04, 0.04, len(fpts))
        x_pr = np.full(len(fpts), idx + 0.14) + np.linspace(-0.04, 0.04, len(fpts))
        y_gl = [p["alpha_gl"] for p in fpts]
        y_pr = [p["alpha_pair"] for p in fpts]
        ax.semilogy(
            x_gl, y_gl, "o", color="#3b6e8c", ms=6, label=r"$\alpha(\xi_{\mathrm{GL}})$" if idx == 0 else None
        )
        ax.semilogy(
            x_pr,
            y_pr,
            "^",
            color="#e08e45",
            ms=6,
            label=r"$\alpha(\xi_{\mathrm{pair}})$" if idx == 0 else None,
        )
    alpha_ref = 1.0 / (16.0 * math.pi)
    ax.axhline(alpha_ref, color="#c44e52", ls="--", lw=1.4, label=rf"Candidate $1/(16\pi) = {alpha_ref:.4f}$")
    ax.set_xticks(np.arange(len(fam_labels)))
    ax.set_xticklabels(fam_labels, fontsize=8, rotation=10)
    ax.set_ylabel(r"Computed $\alpha = N_{\mathrm{CP}} k_B T_c / U$")
    ax.set_title("(c) Target-Tc-Blind Scaling Tests & Falsification Controls")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (d): Model comparison (discovery vs frozen holdouts)
    ax = axes[1, 1]
    mods = payload["p1_p2_discovery"]["model_comparisons"]
    disc_e = [m["discovery_rmse_log10_tc"] for m in mods]
    h3d_e = [m["holdout_3d_rmse_log10_tc"] for m in mods]
    hbcs_e = [m["holdout_bcs_control_rmse_log10_tc"] for m in mods]
    mx = np.arange(len(mods))
    w = 0.25
    ax.bar(mx - w, disc_e, width=w, color="#4c72b0", label="Discovery RMSE")
    ax.bar(mx, h3d_e, width=w, color="#55a868", label="Holdout 3D Crossover")
    ax.bar(mx + w, hbcs_e, width=w, color="#c44e52", label="Holdout BCS Control")
    ax.set_xticks(mx)
    ax.set_xticklabels([f"M{i}" for i in range(len(mods))], fontsize=8.5)
    ax.set_ylabel(r"RMSE in $\log_{10}(T_c / \mathrm{K})$")
    ax.set_title(r"(d) Frozen Model Comparison (M0:$1/16\pi$, M4:$\rho_s$, M5:$\Pi$)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.suptitle(
        "MatterCU Issue #25 — Symmetry & Invariant Solver (SIS) Pilot Summary",
        fontsize=12,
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

    report = run_issue25_sis_pilot(blind_mode=True)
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
        plot_sis_summary(payload, plot_target)

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
