"""Replay and archive Issue #30 MatterCU GQMC pilot (GQ0-GQ6), HDF5 & Figure 28."""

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
from mattercu.gqmc import render_gqmc_journal_section, run_issue30_gqmc_pilot

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue30_gqmc_pilot_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig28_issue30_gqmc_pilot.png"


def plot_gqmc_pilot_figure(payload: dict, out_path: Path) -> Path:
    """Render 6-panel Issue #30 GQMC figure strictly from saved JSON arrays."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.8), dpi=220)

    # Panel (a): GQ0 2x2 DQMC vs exact grand-canonical ED across dtau
    ax = axes[0, 0]
    gq0 = payload["ed_vs_dqmc_gq0"]
    ed_ref = gq0["ed_doped_reference"]
    ladder = gq0["dtau_ladder"]
    dt2 = np.array([row["dtau"] ** 2 for row in ladder], dtype=np.float64)
    ps_mean = np.array([row["result"]["observables"]["pair_structure_factor"]["mean"] for row in ladder])
    ps_err = np.array([row["result"]["observables"]["pair_structure_factor"]["mcse"] for row in ladder])
    n_mean = np.array([row["result"]["observables"]["density"]["mean"] for row in ladder])
    n_err = np.array([row["result"]["observables"]["density"]["mcse"] for row in ladder])

    ax.errorbar(
        dt2, ps_mean, yerr=ps_err, fmt="o-", color="#c44e52", capsize=3.5, lw=1.8, label=r"DQMC $P_s$"
    )
    ax.axhline(ed_ref["pair_structure_factor"], color="#c44e52", ls="--", lw=1.2, label=r"Exact ED $P_s$")
    ax.errorbar(
        dt2,
        n_mean,
        yerr=n_err,
        fmt="s-",
        color="#4c72b0",
        capsize=3.5,
        lw=1.8,
        label=r"DQMC $\langle n\rangle$",
    )
    ax.axhline(ed_ref["density"], color="#4c72b0", ls=":", lw=1.4, label=r"Exact ED $\langle n\rangle$")
    ax.set_xlabel(r"Trotter step squared $(\Delta\tau)^2$")
    ax.set_ylabel("Expectation value")
    ax.set_title(r"(a) GQ0 Exact $2\times 2$ ED vs DQMC ($U=-4,\mu=-2.6,\beta=2$)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="best")
    c0 = gq0["checks"]
    ax.text(
        0.03,
        0.04,
        (
            f"$U=0,\\beta=20$ $G$ err: {c0['free_fermion_u0_beta20_equal_err']:.1e}\n"
            f"$t=0$ $D$ err: {c0['atomic_t0_docc_err']:.3f} ($\\pm${c0['atomic_t0_docc_mcse']:.3f})\n"
            f"Shiba $|P_s-S_{{\\mathrm{{CDW}}}}|$: {c0['dqmc_half_ps_minus_cdw']:.3f}"
        ),
        transform=ax.transAxes,
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (b): GQ1 Update-Strategy Throughput (sweeps/s & ESS/s)
    ax = axes[0, 1]
    b4 = payload["incremental_updates_gq1"]["bench_4x4"]
    b8 = payload["incremental_updates_gq1"]["bench_8x8"]
    short_names = {
        "full_recompute": "Full\nUDT",
        "sherman_morrison_rank1": "Rank-1\nSM",
        "woodbury_delayed_gemm_k4": "Delay\nk=4",
        "woodbury_delayed_gemm_k8": "Delay\nk=8",
        "woodbury_delayed_gemm_k16": "Delay\nk=16",
    }
    labels_b = [f"4x4\n{short_names[r['strategy']]}" for r in b4] + [
        f"8x8\n{short_names[r['strategy']]}" for r in b8
    ]
    all_b = b4 + b8
    sweeps_s = [r["sweep_rate_per_s"] for r in all_b]
    ess_s = [r["ess_pair_sf_per_second"] for r in all_b]
    x_pos = np.arange(len(labels_b), dtype=np.float64)
    w = 0.36
    ax.bar(x_pos - w / 2, sweeps_s, width=w, color="#4c72b0", label="Sweeps / s")
    ax.bar(x_pos + w / 2, ess_s, width=w, color="#dd8452", label=r"ESS($P_s$) / s")
    ax.axvline(len(b4) - 0.5, color="#555555", ls="--", lw=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_b, fontsize=7.0)
    ax.set_yscale("log")
    ax.set_ylim(top=max(sweeps_s) * 2.4)
    ax.set_ylabel("Throughput (rate / s, log)")
    ax.set_title(r"(b) GQ1 Incremental Update Throughput & ESS/s ($\beta t=2$)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7.6, loc="upper right")
    par = payload["incremental_updates_gq1"]["parity"]
    ax.text(
        0.02,
        0.84,
        (
            f"RNG parity G diff: {par['max_green_diff_full_vs_delayed']:.1e}\n"
            f"UDT drift: {par['max_drift_delayed']:.1e}"
        ),
        transform=ax.transAxes,
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (c): GQ2 Continuous HMC Integrators vs Exact 2x2 ED
    ax = axes[0, 2]
    hmc = payload["hmc_gq2"]
    ed_hmc = hmc["ed_reference_2x2"]
    cats = [r"Density $\langle n\rangle$", r"Pairing $P_s$", r"$\mathrm{Acc.\ rate}$"]
    xc = np.arange(len(cats), dtype=np.float64)
    w3 = 0.24
    ed_vals = [ed_hmc["density"], ed_hmc["pair_structure_factor"], 1.0]
    lf_vals = [
        hmc["leapfrog"]["density_mean"],
        hmc["leapfrog"]["pair_sf_mean"],
        hmc["leapfrog"]["acceptance_rate"],
    ]
    lf_errs = [
        hmc["leapfrog"]["density_mcse"],
        hmc["leapfrog"]["pair_sf_mcse"],
        0.0,
    ]
    om_vals = [
        hmc["omelyan"]["density_mean"],
        hmc["omelyan"]["pair_sf_mean"],
        hmc["omelyan"]["acceptance_rate"],
    ]
    om_errs = [
        hmc["omelyan"]["density_mcse"],
        hmc["omelyan"]["pair_sf_mcse"],
        0.0,
    ]
    ax.bar(xc[:2] - w3, ed_vals[:2], width=w3, color="#55a868", label="Exact 2x2 ED")
    ax.bar(xc, lf_vals, width=w3, yerr=lf_errs, capsize=3, color="#4c72b0", label="HMC Leapfrog")
    ax.bar(xc + w3, om_vals, width=w3, yerr=om_errs, capsize=3, color="#c44e52", label="HMC Omelyan")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Value / acceptance")
    ax.set_ylim(0.0, 1.25)
    ax.set_title(r"(c) GQ2 Continuous HS HMC (research hypothesis)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7.3, loc="upper left")
    ax.text(
        0.48,
        0.72,
        (
            f"FD force err: {hmc['force_vs_fd_max_err']:.1e}\n"
            f"LF |dH|={hmc['leapfrog']['mean_abs_delta_h']:.3f} | rev={hmc['leapfrog']['reversibility_max_phi_err']:.1e}\n"
            f"Om |dH|={hmc['omelyan']['mean_abs_delta_h']:.3f} | rev={hmc['omelyan']['reversibility_max_phi_err']:.1e}"
        ),
        transform=ax.transAxes,
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (d): GQ3 Screened Yukawa Direct O(N^2) vs 2D FFT
    ax = axes[1, 0]
    gq3 = payload["long_range_fft_gq3"]
    rows_q3 = gq3["scaling_table"]
    n_sites_q3 = np.array([r["n_sites"] for r in rows_q3], dtype=np.float64)
    t_direct = np.array([1e3 * r["direct_wall_s"] for r in rows_q3], dtype=np.float64)
    t_fft = np.array([1e3 * r["fft_wall_s"] for r in rows_q3], dtype=np.float64)
    speedup_last = t_direct[-1] / max(t_fft[-1], 1e-12)
    l_last = rows_q3[-1]["l_side"]
    ax.loglog(n_sites_q3, t_direct, "o-", color="#c44e52", lw=2.0, label=r"Direct $O(N^2)$ sum")
    ax.loglog(n_sites_q3, t_fft, "s-", color="#4c72b0", lw=2.0, label=r"2D rfft2 convolution $O(N\log N)$")
    ax.set_xlabel(r"Lattice sites $N = L^2$")
    ax.set_ylabel("Kernel time per apply (ms, log)")
    ax.set_title(r"(d) GQ3 Periodic Screened Yukawa FFT Parity & Scaling")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.text(
        0.42,
        0.10,
        (f"Max FFT parity err:\n{gq3['max_parity_err']:.2e}\n" f"Ratio @ ${l_last}^2$: {speedup_last:.2f}x"),
        transform=ax.transAxes,
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (e): GQ4 8x8 Off-Diagonal Green SVD Spectrum
    ax = axes[1, 1]
    regimes = payload["low_rank_audit_gq4"]["regimes"]
    palette = ["#c44e52", "#4c72b0", "#55a868"]
    nice_reg_names = {
        "metallic_u0_mu-0p5": "Metallic $U=0$",
        "intermediate_u-4_mu-2p5": "Interm. $U=-4$",
        "gapped_strong_u-6_mu-3p8": "Gapped $U=-6$",
    }
    for idx_r, reg in enumerate(regimes):
        sv = np.asarray(reg["offdiag_svd_spectrum"], dtype=np.float64)
        sv_norm = sv / max(float(sv[0]), 1e-15)
        k_idx = np.arange(1, len(sv_norm) + 1)
        r_lbl = nice_reg_names.get(reg["regime_id"], reg["regime_id"])
        ax.semilogy(
            k_idx,
            np.maximum(sv_norm, 1e-16),
            "o-",
            ms=3.8,
            lw=1.7,
            color=palette[idx_r % len(palette)],
            label=f"{r_lbl} (r@1e-4={reg['offdiag_16x16_rank_1e4']}/16)",
        )
    ax.axhline(1e-4, color="#555555", ls="--", lw=1.0)
    ax.set_xlabel(r"Singular value index $k$ ($16\times 16$ block)")
    ax.set_ylabel(r"Normalized $\sigma_k / \sigma_1$ (log)")
    ax.set_title(r"(e) GQ4 $8\times 8$ Green SVD (research hypothesis honesty)")
    ax.set_ylim(1e-11, 2.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower left")

    # Panel (f): GQ6 Sign-Free Attractive Pairing vs Repulsive <sign> Decay
    ax = axes[1, 2]
    gq56 = payload["scaling_and_sign_gq5_gq6"]
    att = gq56["attractive_sign_free_pairing"]
    rep = gq56["repulsive_doped_sign_decay"]

    b_rep = [r["beta_t"] for r in rep]
    s_rep = [r["mean_sign"] for r in rep]
    se_rep = [r["sign_mcse"] for r in rep]
    ax.errorbar(
        b_rep,
        s_rep,
        yerr=se_rep,
        fmt="D--",
        color="#c44e52",
        capsize=3.5,
        lw=2.0,
        label=r"Repulsive $U=+8,\mu=+2$ $\langle\mathrm{sign}\rangle$",
    )

    att_4 = [r for r in att if r["lattice"] == "4x4"]
    att_8 = [r for r in att if r["lattice"] == "8x8"]
    ax.errorbar(
        [r["beta_t"] for r in att_4],
        [r["result"]["observables"]["pair_structure_factor"]["mean"] for r in att_4],
        yerr=[r["result"]["observables"]["pair_structure_factor"]["mcse"] for r in att_4],
        fmt="o-",
        color="#4c72b0",
        capsize=3.5,
        lw=2.0,
        label=r"Attractive $4\times 4$ $P_s$ ($\langle\mathrm{sign}\rangle=1$)",
    )
    ax.errorbar(
        [r["beta_t"] for r in att_8],
        [r["result"]["observables"]["pair_structure_factor"]["mean"] for r in att_8],
        yerr=[r["result"]["observables"]["pair_structure_factor"]["mcse"] for r in att_8],
        fmt="s-",
        color="#55a868",
        capsize=3.5,
        lw=2.0,
        label=r"Attractive $8\times 8$ $P_s$ ($\langle\mathrm{sign}\rangle=1$)",
    )
    ax.set_xlabel(r"Inverse temperature $\beta t$")
    ax.set_ylabel(r"$P_s$ or $\langle\mathrm{sign}\rangle$")
    ax.set_title(r"(f) GQ6 Sign-Free $P_s$ Growth vs Repulsive Sign Decay")
    ax.set_xlim(0.7, 4.3)
    ax.set_ylim(0.0, 2.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper left")

    fig.suptitle(
        (
            "MatterCU Issue #30 Gravity-Inspired Quantum Many-Body Solver (GQ0-GQ6) | "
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

    report = run_issue30_gqmc_pilot(cache_dir=args.checkpoint_dir, out_h5=args.h5_out)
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
        plot_gqmc_pilot_figure(payload, plot_target)
    if args.journal_section is not None:
        args.journal_section.parent.mkdir(parents=True, exist_ok=True)
        args.journal_section.write_text(render_gqmc_journal_section(report), encoding="utf-8")

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
