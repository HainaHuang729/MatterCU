"""Replay and archive Issue #31 MatterCU SC3 predictive loop validation, HDF5 & Figure 29."""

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
from mattercu.sc3 import render_sc3_journal_section, run_issue31_sc3_validation_pilot

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue31_sc3_validation_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig29_issue31_sc3_predictive_loop.png"
DEFAULT_SPECTRA = ROOT / "data/sc3_epc/a2f_spectra.json"


def plot_sc3_validation_figure(payload: dict, out_path: Path, spectra_path: Path = DEFAULT_SPECTRA) -> Path:
    """Render 6-panel Issue #31 SC3 predictive loop figure strictly from saved arrays."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0), dpi=220)

    p0a = payload["p0a_conventional_epc"]
    p0b = payload["p0b_manybody_validation"]
    p1 = payload["p1_promotion_gates"]
    recs = p0a["material_records"]
    spectra = json.loads(Path(spectra_path).read_text(encoding="utf-8"))

    # Panel (a): P0-A Blind Conventional Tc Parity Plot (calibration vs sealed holdout)
    ax = axes[0, 0]
    ev_recs = [r for r in recs if r["tc_primary_k"] is not None]
    for split, color, marker, lbl in (
        ("calibration", "#4c72b0", "s", "Calibration (Al, Cu=0 ctrl)"),
        ("sealed_holdout", "#c44e52", "o", "Sealed Holdout (Pb, Nb, MgB2, H3S/D3S)"),
    ):
        sub = [r for r in ev_recs if r["spec"]["split"] == split]
        if not sub:
            continue
        x_exp = np.array([max(r["spec"]["tc_exp_k"] or 0.0, 0.15) for r in sub], dtype=np.float64)
        x_err = np.array([r["spec"]["tc_exp_unc_k"] for r in sub], dtype=np.float64)
        y_pred = np.array([max(r["tc_primary_k"], 0.15) for r in sub], dtype=np.float64)
        y_lo = np.array(
            [max(0.0, max(r["tc_primary_k"], 0.15) - max(r["tc_mu_star_low_k"], 0.15)) for r in sub]
        )
        y_hi = np.array(
            [max(0.0, max(r["tc_mu_star_high_k"], 0.15) - max(r["tc_primary_k"], 0.15)) for r in sub]
        )
        ax.errorbar(
            x_exp,
            y_pred,
            xerr=x_err,
            yerr=[y_lo, y_hi],
            fmt=marker,
            color=color,
            capsize=3.5,
            ms=6.5,
            lw=1.4,
            label=lbl,
        )
        for xi, yi, r in zip(x_exp, y_pred, sub):
            tag = r["spec"]["formula"]
            dx, dy = (1.14, 0.86) if tag != "H3S" else (0.60, 0.88)
            ax.annotate(tag, (xi, yi), xytext=(xi * dx, yi * dy), fontsize=7.6)

    lims = [0.1, 320.0]
    ax.plot(lims, lims, "k--", lw=1.1, label="Exact parity $T_c^{\\mathrm{pred}} = T_c^{\\mathrm{exp}}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"Experimental $T_c^{\mathrm{exp}}$ (K, log; Cu floor=0.15)")
    ax.set_ylabel(r"QE 7.6 DFPT + Eliashberg $T_c$ ($\mu^*=0.10$, K)")
    ax.set_title(r"(a) P0-A Blind $T_c$ Parity (zero target-$T_c$ fitting)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.2, loc="upper left")
    m_sum = p0a["summary_metrics"]
    pend = ", ".join(m_sum["pending_blockers"]) or "none"
    n_hold = int(m_sum["blind_holdout_evaluated"])
    n_hold_cov = int(round(m_sum["holdout_interval_coverage_rate"] * n_hold))
    ax.text(
        0.31,
        0.04,
        (
            f"Holdout MRE: {100.0 * m_sum['mean_rel_err_holdout']:.1f}% | "
            f"Non-H: {100.0 * m_sum['non_hydride_holdout_mre']:.1f}%\n"
            f"Holdout cov: {100.0 * m_sum['holdout_interval_coverage_rate']:.0f}% ({n_hold_cov}/{n_hold}); "
            f"All: {100.0 * m_sum['all_interval_coverage_rate']:.1f}%\n"
            f"Blind-val: {m_sum['material_blind_validated_count']} | Pending: {pend}"
        ),
        transform=ax.transAxes,
        fontsize=6.7,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (b): Real QE 7.6 Eliashberg Spectral Functions alpha^2F(omega)
    ax = axes[0, 1]
    spec_styles = [
        ("al_fcc_0gpa", "Al (cal)", "#4c72b0"),
        ("cu_fcc_0gpa", "Cu (neg ctrl)", "#8c8c8c"),
        ("pb_fcc_0gpa", "Pb", "#dd8452"),
        ("nb_bcc_0gpa", "Nb", "#8172b3"),
        ("mgb2_p6mmm_0gpa", "MgB2", "#55a868"),
        ("h3s_im3m_200gpa", "H3S", "#c44e52"),
    ]
    for mid, lbl, col in spec_styles:
        if mid not in spectra:
            continue
        sp = spectra[mid]
        w = np.asarray(sp["omega_mev"], dtype=np.float64)
        f = np.asarray(sp["a2f"], dtype=np.float64)
        ax.plot(w, f, lw=1.6, color=col, label=f"{lbl} ($\\lambda={sp['lambda_qe']:.2f}$)")
    ax.set_xlabel(r"Phonon frequency $\omega$ (meV)")
    ax.set_ylabel(r"QE 7.6 $\alpha^2 F(\omega)$")
    ax.set_title(r"(b) Real QE 7.6 DFPT Spectral Functions $\alpha^2 F(\omega)$")
    ax.set_xlim(0.0, 240.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel (c): #27 EPI Error Attribution Across Evaluated Materials
    ax = axes[0, 2]
    eval_sc = [r for r in recs if r["tc_primary_k"] is not None and r["spec"]["tc_exp_k"] is not None]
    names_c = [r["spec"]["formula"] for r in eval_sc]
    num_e = [
        max(float(r["epi_error_attribution"]["by_class"]["numerical_discretization"] or 0.0), 1e-3)
        for r in eval_sc
    ]
    par_e = [
        max(float(r["epi_error_attribution"]["by_class"]["parameter_sample_mismatch"] or 0.0), 1e-3)
        for r in eval_sc
    ]
    phys_e = [
        max(float(r["epi_error_attribution"]["by_class"]["physical_model_discrepancy"] or 0.0), 1e-3)
        for r in eval_sc
    ]
    exp_e = [
        max(float(r["epi_error_attribution"]["by_class"]["experimental_uncertainty"] or 0.0), 1e-3)
        for r in eval_sc
    ]
    xc = np.arange(len(names_c), dtype=np.float64)
    w = 0.55
    ax.bar(xc, num_e, width=w, color="#4c72b0", label="Numerical (grid/ecut)")
    ax.bar(xc, par_e, width=w, bottom=num_e, color="#dd8452", label=r"Param ($\mu^*$ span)")
    bot2 = np.array(num_e) + np.array(par_e)
    ax.bar(xc, phys_e, width=w, bottom=bot2, color="#c44e52", label="Physical (SOC/SF/anharm.)")
    bot3 = bot2 + np.array(phys_e)
    ax.bar(xc, exp_e, width=w, bottom=bot3, color="#55a868", label="Exp $T_c$ uncertainty")
    ax.set_xticks(xc)
    ax.set_xticklabels(names_c, fontsize=8.0)
    ax.set_yscale("log")
    ax.set_ylim(0.15, float(np.max(bot3 + np.array(exp_e))) * 2.0)
    ax.set_ylabel("Error budget component (K, log)")
    ax.set_title("(c) #27 EPI Discrepancy Attribution & Al Grid Drift")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7.1, loc="upper left")
    al_drift = p0a["al_convergence_audit"]["numerical_grid_cutoff_diff_k"]
    ax.text(
        0.03,
        0.51,
        f"Al ecut60/q4 vs ec80/q6:\n$\\Delta T_c={al_drift:.3f}$ K",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (d): P0-B Multi-Size Fermionic DQMC Stiffness Ds/pi, Ward Residual & Controls
    ax = axes[1, 0]
    fss = p0b["dqmc_fss"]["attractive_fss_stiffness"]
    for L_val, col, fmt in (
        (4, "#4c72b0", "o-"),
        (6, "#55a868", "s-"),
        (8, "#dd8452", "^-"),
        (12, "#c44e52", "D-"),
    ):
        sub_l = sorted([r for r in fss if r["L"] == L_val], key=lambda x: x["temp_over_t"])
        if not sub_l:
            continue
        ax.errorbar(
            [r["temp_over_t"] for r in sub_l],
            [r["ds_over_pi_mean"] for r in sub_l],
            yerr=[r["ds_over_pi_mcse"] for r in sub_l],
            fmt=fmt,
            color=col,
            capsize=3.0,
            lw=1.7,
            label=f"DQMC $L={L_val}$ ($U=-4$)",
        )
    ts_line = np.linspace(0.05, 0.52, 50)
    ax.plot(ts_line, 2.0 * ts_line / np.pi, "k--", lw=1.2, label=r"2D BKT line $2T/(\pi t)$")
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel(r"Temperature $T / t$")
    ax.set_ylabel(r"Superfluid stiffness $D_s / \pi t$")
    ax.set_title(r"(d) P0-B Fermionic DQMC Stiffness & Ward Control")
    ax.set_xlim(0.08, 0.54)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.1, loc="upper left")
    u0_8 = next(r for r in p0b["dqmc_fss"]["free_fermion_u0_controls"] if r["L"] == 8)
    max_w = max(r["ward_residual_mean"] for r in fss)
    ax.text(
        0.43,
        0.52,
        (
            f"Max Ward res: {max_w:.1e}\n"
            f"$U=0$ 8x8 $D_s/\\pi$={u0_8['ds_over_pi']:.3f}\n"
            f"$U=0$ Drude={u0_8['drude_est_over_pi']:.3f}"
        ),
        transform=ax.transAxes,
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (e): P0-B Pairing vs Coherence Applicability Domain + Track B U(iw) BSE
    ax = axes[1, 1]
    dom = p0b["pairing_coherence_domain"]
    u_sw = dom["u_sweep_fixed_bandwidth"]
    abs_u = [r["abs_U_over_t"] for r in u_sw]
    bind = [abs(r["pair_binding_t"]) for r in u_sw]
    ds_k = [r["ds_kubo"] for r in u_sw]
    ax.plot(abs_u, ds_k, "o-", color="#4c72b0", lw=1.9, label=r"Stiffness $D_s^{\mathrm{Kubo}}/t$ ($t=1$)")
    ax.set_xlabel(r"Attractive coupling $|U|/t$ (fixed $t=1$)")
    ax.set_ylabel(r"Superfluid stiffness $D_s^{\mathrm{Kubo}}/t$", color="#4c72b0")
    ax.set_title(r"(e) Pairing vs Stiffness Domain & Track B $U(i\nu_n)$ BSE")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(abs_u, bind, "s--", color="#c44e52", lw=1.8, label=r"Pair binding $|E_{\mathrm{bind}}|/t$")
    ax2.set_ylabel(r"Binding $|E_{\mathrm{bind}}|/t$", color="#c44e52")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.0, loc="center right")
    bse_row = p0b["track_b_bse"]["static_rpa_vs_dynamical_bse"][0]
    ax.text(
        0.33,
        0.04,
        (
            f"Track B NdNiO2 (d^9 n={bse_row['achieved_electrons']:.1f}, reduced kernel):\n"
            f"$\\lambda_{{\\mathrm{{RPA}}}}={bse_row['lambda_static_rpa']:.2f}$, "
            f"$\\lambda_{{\\mathrm{{BSE}}}}={bse_row['lambda_dynamical_bse']:.2f}$\n"
            "(not material cRPA; not Tc)"
        ),
        transform=ax.transAxes,
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (f): P1 Promotion Gates & 4-Tier Validation Matrix
    ax = axes[1, 2]
    lvl_keys = ["numerical_verified", "model_validated", "material_blind_validated", "pending"]
    lvl_vals = [p1["counts_by_validation_level"].get(k, 0) for k in lvl_keys]
    promo_keys = ["excluded", "deferred", "experimental_verification_required", "computational_candidate"]
    promo_vals = [p1["counts_by_promotion_status"].get(k, 0) for k in promo_keys]

    y_pos = np.arange(len(lvl_keys), dtype=np.float64)
    bars = ax.barh(y_pos + 0.18, lvl_vals, height=0.34, color="#4c72b0", label="By validation tier")
    bars2 = ax.barh(y_pos - 0.18, promo_vals, height=0.34, color="#dd8452", label="By P1 gate status")
    y_lbls = [
        "num_verified / excluded",
        "model_val / deferred",
        "blind_val / exp_ver_req",
        "pending / comp_cand",
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_lbls, fontsize=7.4)
    for b in list(bars) + list(bars2):
        w_b = int(b.get_width())
        ax.text(w_b + 0.2, b.get_y() + b.get_height() / 2.0, str(w_b), va="center", fontsize=7.4)
    ax.set_xlabel("Audited conditions count")
    ax.set_xlim(0.0, max(lvl_vals + promo_vals) + 3.0)
    n_disc_ok = sum(1 for c in p1["gate_discriminator_controls"]["controls"] if c["passed"])
    n_disc_tot = len(p1["gate_discriminator_controls"]["controls"])
    ax.set_title(
        f"(f) P1 Gates ({n_disc_ok}/{n_disc_tot} discrim. pass; {p1['ambient_room_temp_candidates_promoted']} RT promoted)"
    )
    ax.grid(alpha=0.3, axis="x")
    ax.legend(fontsize=7.2, loc="lower right")

    fig.suptitle(
        (
            "MatterCU Issue #31 SC3 Predictive Superconductivity Loop | "
            f"scientific_sha256={payload['scientific_payload_sha256'][:16]}..."
        ),
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE, help="Output JSON archive path.")
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG plot path.")
    parser.add_argument("--h5-out", type=Path, default=None, help="Optional HDF5 raw arrays path.")
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=None, help="Optional TaskStore cache directory."
    )
    parser.add_argument("--journal-section", type=Path, default=None, help="Optional Markdown section file.")
    parser.add_argument(
        "--compare-scientific",
        type=Path,
        default=None,
        help="Compare deterministic scientific_payload_sha256 against an existing archived JSON.",
    )
    args = parser.parse_args()

    plot_target = args.plot
    if args.output.resolve() == DEFAULT_ARCHIVE.resolve():
        plot_target = plot_target or DEFAULT_PLOT

    ref_sha = None
    if args.compare_scientific is not None:
        ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
        ref_sha = ref.get("scientific_payload_sha256")

    report = run_issue31_sc3_validation_pilot(cache_dir=args.checkpoint_dir, out_h5=args.h5_out)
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
        plot_sc3_validation_figure(payload, plot_target)
    if args.journal_section is not None:
        args.journal_section.parent.mkdir(parents=True, exist_ok=True)
        args.journal_section.write_text(render_sc3_journal_section(report), encoding="utf-8")

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
