"""Replay and archive Issue #29 MatterCU Digital Superconductor Lab (DSL0-DSL5), HDF5 & Figure 27."""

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
from mattercu.dsl import render_dsl_journal_section, run_issue29_dsl_pilot

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue29_dsl_pilot_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig27_issue29_dsl_pilot.png"
DEFAULT_H5 = ROOT / "benchmarks/results/issue29_dsl_raw_arrays.h5"


def plot_dsl_pilot_figure(payload: dict, out_path: Path) -> Path:
    """Render 6-panel Issue #29 Digital Superconductor Lab figure strictly from saved numerical arrays."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.6), dpi=180)

    # Panel (a): DSL0 BCS Gap Delta(T) & Condensation Free Energy
    ax = axes[0, 0]
    bcs = payload["bcs_benchmark"]
    b_sum = bcs["summary"]
    b_arr = bcs["arrays"]
    t_k = np.asarray(b_arr["temperatures_k"], dtype=np.float64)
    delta_mev = np.asarray(b_arr["delta_mev"], dtype=np.float64)
    df_n0 = np.asarray(b_arr["condensation_free_energy_per_n0_mev2"], dtype=np.float64)
    ax.plot(t_k, delta_mev, "-", color="#c44e52", lw=2.2, label=r"$\Delta(T)$ ($\mathrm{meV}$)")
    ax.axvline(b_sum["tc_mf_gl_k"], color="#555555", ls="--", lw=1.0)
    ax.set_xlabel(r"Temperature $T$ ($\mathrm{K}$)")
    ax.set_ylabel(r"BCS Gap $\Delta(T)$ ($\mathrm{meV}$)", color="#c44e52")
    ax.set_ylim(-0.15, 3.65)
    ax.set_title(r"(a) DSL0 BCS ($\lambda=0.3$, $\omega_c=40\,\mathrm{meV}$, Tier B MF)")
    ax.grid(alpha=0.3)
    axa2 = ax.twinx()
    axa2.plot(t_k, df_n0, "--", color="#4c72b0", lw=1.8, label=r"$\Delta F / N(0)$ ($\mathrm{meV}^2$)")
    axa2.set_ylabel(r"$\Delta F(T)/N(0)$ ($\mathrm{meV}^2$)", color="#4c72b0")
    axa2.set_ylim(-4.4, 1.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axa2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper right")
    ax.text(
        0.04,
        0.22,
        (
            f"$\\Delta(0)={b_sum['delta0_exact_mev']:.3f}\\,\\mathrm{{meV}}$\n"
            f"$T_c^{{\\mathrm{{MF}}}}={b_sum['tc_mf_gl_k']:.2f}\\,\\mathrm{{K}}$\n"
            f"$2\\Delta(0)/k_BT_c={b_sum['bcs_ratio_2delta0_over_kbtc']:.3f}$\n"
            f"GL vs quad: {b_sum['tc_quadrature_parity_k']:.1e} K"
        ),
        transform=ax.transAxes,
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (b): DSL1 Attractive Hubbard ED: Binding, Bilayer t_perp & Half-Filling Shiba SC=CDW
    ax = axes[0, 1]
    u_rows = [r for r in payload["hubbard_pairing_dsl1"]["square_2x2_u_sweep"] if r["U_over_t"] <= 0.0]
    u_rows.sort(key=lambda r: -r["U_over_t"])
    u_abs = [abs(r["U_over_t"]) for r in u_rows]
    eb_n2 = [abs(min(0.0, r["pair_binding_n2_t"])) for r in u_rows]
    bi_rows = payload["hubbard_pairing_dsl1"]["bilayer_8site_sweep"]
    bi_tp0 = sorted([r for r in bi_rows if abs(r["t_perp_over_t"]) < 1e-9], key=lambda r: -r["U_over_t"])
    bi_tp1 = sorted(
        [r for r in bi_rows if abs(r["t_perp_over_t"] - 1.0) < 1e-9], key=lambda r: -r["U_over_t"]
    )
    ax.plot(
        u_abs, eb_n2, "o-", color="#c44e52", lw=2.0, label=r"$|E_{\mathrm{bind}}|/t$ ($2\times 2$ $n=0.5$)"
    )
    ax.plot(
        [abs(r["U_over_t"]) for r in bi_tp0],
        [abs(min(0.0, r["pair_binding_t"])) for r in bi_tp0],
        "s--",
        color="#4c72b0",
        lw=1.8,
        mfc="none",
        label=r"8-site bilayer $t_\perp=0$",
    )
    ax.plot(
        [abs(r["U_over_t"]) for r in bi_tp1],
        [abs(min(0.0, r["pair_binding_t"])) for r in bi_tp1],
        "^:",
        color="#55a868",
        lw=1.8,
        label=r"8-site bilayer $t_\perp=t$",
    )
    ax.set_xlabel(r"Attractive $|U|/t$ (model units)")
    ax.set_ylabel(r"Pair Binding $|E_{\mathrm{bind}}|/t$")
    ax.set_title(r"(b) DSL1 Attractive Hubbard ED ($U(1)$ Symmetric)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.4, loc="upper left")
    shiba_diff = payload["hubbard_pairing_dsl1"]["checks"]["max_half_filling_shiba_sc_cdw_diff"]
    jw_err = payload["hubbard_pairing_dsl1"]["checks"]["jw_vs_hubbard_2x2_err"]
    ax.text(
        0.04,
        0.58,
        f"Half-filling Shiba |Ps - CDW|={shiba_diff:.1e}\nJW vs ED parity={jw_err:.1e} t",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (c): DSL2 Strong-Coupling Trade-Off (Pairing vs Stiffness & KT-RG Crossover)
    ax = axes[0, 2]
    sw2 = payload["coherence_stiffness_dsl2"]["ring4_pairing_vs_stiffness_u_sweep"]
    ua2 = [r["abs_U_over_t"] for r in sw2]
    eb2 = [r["pair_binding_abs_over_t"] for r in sw2]
    ds2 = [r["ds_twist_over_t"] for r in sw2]
    ax.plot(ua2, eb2, "o-", color="#c44e52", lw=2.0, label=r"$|E_{\mathrm{bind}}|/t$ (ring4 ED)")
    ax.set_xlabel(r"$|U|/t$ (4-site ring, $n=0.5, k_BT/t=0.05$)")
    ax.set_ylabel(r"Pair Binding $|E_{\mathrm{bind}}|/t$", color="#c44e52")
    ax.set_title(r"(c) DSL2 Pairing vs Stiffness Competition")
    ax.grid(alpha=0.3)
    axc2 = ax.twinx()
    axc2.plot(ua2, ds2, "s-", color="#4c72b0", lw=2.0, label=r"Stiffness $D_s^{\mathrm{twist}}/t$")
    axc2.set_ylabel(r"Superfluid Stiffness $D_s/t$", color="#4c72b0")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axc2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="center right")
    cc = payload["coherence_stiffness_dsl2"]["checks"]
    ax.text(
        0.04,
        0.52,
        f"Twist vs Kubo err: {cc['ed_twist_vs_kubo_err_1e3']:.1e}\n2t^2/|U| rel err (@20): {cc['pair_hopping_rel_err_at_U20']:.3f}",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel (d): DSL3 1D London-Maxwell Meissner Screening + h/(2e) Ring Flux Inset
    ax = axes[1, 0]
    slab = payload["electromagnetic_dsl3"]["london_slab_1d"]
    xb = np.asarray(slab["bulk_d_10_lambda"]["x"]) / 10.0
    bb = np.asarray(slab["bulk_d_10_lambda"]["B_num"])
    be = np.asarray(slab["bulk_d_10_lambda"]["B_exact"])
    xt = np.asarray(slab["thin_film_d_0p4_lambda"]["x"]) / 0.4
    bt = np.asarray(slab["thin_film_d_0p4_lambda"]["B_num"])
    bn = np.asarray(slab["normal_control"]["B_num"])
    ax.plot(xb, bb, "-", color="#4c72b0", lw=2.2, label=r"Bulk SC ($d=10\lambda_L$)")
    ax.plot(xb[::10], be[::10], "o", ms=3.4, color="#222222", label="Analytic cosh ref")
    ax.plot(xt, bt, "--", color="#55a868", lw=2.0, label=r"Thin film ($d=0.4\lambda_L$)")
    ax.plot(xb, bn, ":", color="#888888", lw=1.6, label=r"Normal control ($\chi=0$)")
    ax.set_xlabel(r"Normalized position $x / d$")
    ax.set_ylabel(r"$B(x) / B_{\mathrm{ext}}$")
    ax.set_title(r"(d) DSL3 Tier A London Slab & $h/(2e)$ Ring")
    ax.set_ylim(-0.05, 1.15)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.1, loc="lower left")

    ring = payload["electromagnetic_dsl3"]["little_parks_ring_1d"]
    ax_in = ax.inset_axes([0.36, 0.30, 0.56, 0.36])
    ax_in.plot(ring["phi_over_phi0_star"], ring["supercurrent"], "-", color="#c44e52", lw=1.3)
    ax_in.set_xlabel(r"$\Phi/\Phi_0^*$", fontsize=6.5, labelpad=1)
    ax_in.set_ylabel(r"$I(\Phi)$", fontsize=6.5, labelpad=1)
    ax_in.tick_params(labelsize=6.0)
    ax_in.grid(alpha=0.25)

    # Panel (e): DSL3 2D Type-II GL Single Vortex (Actual Numerical Field Array)
    ax = axes[1, 1]
    v2d = payload["electromagnetic_dsl3"]["type2_vortex_2d"]
    va = v2d["arrays"]
    vs = v2d["summary"]
    coords = np.asarray(va["coords_xi"], dtype=np.float64)
    abs_psi = np.asarray(va["abs_psi"], dtype=np.float64)
    jx = np.asarray(va["jx"], dtype=np.float64)
    jy = np.asarray(va["jy"], dtype=np.float64)
    im = ax.imshow(
        abs_psi.T,
        origin="lower",
        extent=[coords[0], coords[-1], coords[0], coords[-1]],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    stride = 2
    xg, yg = np.meshgrid(coords[::stride], coords[::stride], indexing="ij")
    ax.quiver(
        xg,
        yg,
        jx[::stride, ::stride],
        jy[::stride, ::stride],
        color="white",
        alpha=0.85,
        scale=3.2,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"$|\psi(x,y)|$", fontsize=8.0)
    ax.set_xlabel(r"$x / \xi$")
    ax.set_ylabel(r"$y / \xi$")
    ax.set_title(r"(e) DSL3 Tier A 2D GL Vortex ($\kappa=2.0, B_{\mathrm{ext}}=0.25$)")
    ax.text(
        0.04,
        0.95,
        f"w={vs['winding_number_measured']:.0f}, |psi(0)|={vs['abs_psi_core']:.1e}\nODE RMSE={vs['radial_ode_abs_psi_rmse_r0p5_to_3p5']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.2,
        color="black",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    # Panel (f): DSL4 Kubo Optical Conductivity & TDGL Quench Inset
    ax = axes[1, 2]
    kubo = payload["transport_dynamics_dsl4"]["kubo_regimes"]
    om = np.asarray(kubo["clean_normal_U0"]["omega"], dtype=np.float64)
    ax.plot(
        om,
        kubo["clean_normal_U0"]["sigma_total"],
        "--",
        color="#888888",
        lw=1.6,
        label=r"Clean $U=0$ (Drude control)",
    )
    ax.plot(
        om,
        kubo["disordered_normal_U0_W1p5"]["sigma_total"],
        ":",
        color="#dd8452",
        lw=1.8,
        label=r"Dirty $U=0, W=1.5t$",
    )
    ax.plot(
        om, kubo["clean_attractive_U-4"]["sigma_total"], "-", color="#c44e52", lw=2.0, label=r"Clean $U=-4t$"
    )
    ax.plot(
        om,
        kubo["disordered_attractive_U-4_W1p5"]["sigma_total"],
        "-",
        color="#4c72b0",
        lw=1.8,
        label=r"Dirty $U=-4t, W=1.5t$",
    )
    ax.set_xlabel(r"Frequency $\omega / t$")
    ax.set_ylabel(r"$\mathrm{Re}\,\sigma(\omega)$ (broadened $\eta=0.15t$)")
    ax.set_title(r"(f) DSL4 Kubo $\sigma(\omega)$ & Real-Time TDGL")
    ax.set_xlim(0.0, 7.5)
    ax.set_ylim(0.0, 2.2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.9, loc="upper right")

    td = payload["transport_dynamics_dsl4"]["tdgl_realtime"]
    ax_td = ax.inset_axes([0.38, 0.30, 0.56, 0.34])
    ax_td.plot(
        td["quench_q0_fine"]["times"],
        td["quench_q0_fine"]["mean_abs_psi"],
        "-",
        color="#4c72b0",
        lw=1.4,
        label="q=0 quench",
    )
    ax_td.plot(
        td["quench_q0_fine"]["times"],
        td["supercritical_drive_q1p40"]["mean_abs_psi"],
        "--",
        color="#c44e52",
        lw=1.3,
        label="q=1.40>1",
    )
    ax_td.set_xlabel(r"TDGL $t$", fontsize=6.4, labelpad=1)
    ax_td.set_ylabel(r"$\langle|\psi|\rangle$", fontsize=6.4, labelpad=1)
    ax_td.tick_params(labelsize=6.0)
    ax_td.legend(fontsize=5.8, loc="center right")
    ax_td.grid(alpha=0.25)

    fig.suptitle(
        f"MatterCU Issue #29 Digital Superconductor Lab (DSL0-DSL5) | scientific_sha256={payload['scientific_payload_sha256'][:16]}...",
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
    parser.add_argument("--h5-out", type=Path, default=None, help="Optional HDF5 raw arrays path.")
    parser.add_argument("--journal-section", type=Path, default=None, help="Optional Markdown section file.")
    parser.add_argument(
        "--compare-scientific",
        type=Path,
        default=None,
        help="Compare deterministic scientific_payload_sha256 against an existing archived JSON.",
    )
    args = parser.parse_args()

    plot_target = args.plot
    h5_target = args.h5_out
    if args.output.resolve() == DEFAULT_ARCHIVE.resolve():
        plot_target = plot_target or DEFAULT_PLOT

    ref_sha = None
    if args.compare_scientific is not None:
        ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
        ref_sha = ref.get("scientific_payload_sha256")

    report = run_issue29_dsl_pilot(out_h5=h5_target, blind_mode=True)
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
        plot_dsl_pilot_figure(payload, plot_target)
    if args.journal_section is not None:
        args.journal_section.parent.mkdir(parents=True, exist_ok=True)
        args.journal_section.write_text(render_dsl_journal_section(report), encoding="utf-8")

    if ref_sha is not None:
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
