"""Issue #6 M1 Benchmark & Figure Generator: Full-Orbital Ni2O11 EDRIXS Reproduction & 4-Level Ablation.

Loads the compact simulation summary `benchmarks/results/issue6_m1_ni2o11_edrixs_reproduction.json`
(optionally overlaying third-party reference curves from `--zenodo-dir` matching Zenodo 13955595
without committing third-party raw files into the repository) and generates:
  `benchmarks/results/fig20_issue6_ni2o11_edrixs_ablation.png`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _norm_window(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    m = (x >= lo) & (x <= hi)
    mx = float(np.max(y[m])) if np.any(m) else float(np.max(y))
    return np.asarray(y, dtype=float) / max(mx, 1e-12)


def generate_fig20(
    summary_path: str | Path | None = None,
    out_png: str | Path | None = None,
    zenodo_dir: str | Path | None = None,
) -> Path:
    rdir = Path(__file__).resolve().parent / "results"
    s_path = Path(summary_path) if summary_path else (rdir / "issue6_m1_ni2o11_edrixs_reproduction.json")
    data: dict[str, Any] = json.loads(s_path.read_text(encoding="utf-8"))
    png_path = Path(out_png) if out_png else (rdir / "fig20_issue6_ni2o11_edrixs_ablation.png")
    zdir = Path(zenodo_dir) if zenodo_dir else None

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0})
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=200)

    # Panel (a): Ni L3 XAS (L3 Table SI full 658k & L4 Ab-initio vs Exp/Quanty)
    ax = axes[0, 0]
    xas = data["xas_curves"]
    om = np.asarray(xas["om_ev"], dtype=float)
    l3_sig = _norm_window(om, np.asarray(xas["l3_sigma_conv"], dtype=float), 850.0, 856.0)
    l3_pi = _norm_window(om, np.asarray(xas["l3_pi_conv"], dtype=float), 850.0, 856.0)
    # Shift L4 XAS peak to align edge reference visually (annotate raw shift)
    l4_pk = float(data["xas_validation"]["l4_sigma_peak_ev"])
    om_l4_aligned = om + (852.35 - l4_pk)
    l4_sig = _norm_window(om, np.asarray(xas["l4_sigma_conv"], dtype=float), 850.0, 856.0)
    if zdir and (zdir / "Fig1d_LNO327_Ni_L_XAS.txt").exists():
        x_exp = np.loadtxt(zdir / "Fig1d_LNO327_Ni_L_XAS.txt")
        y_exp = np.interp(om, x_exp[:, 0], x_exp[:, 1])
        # Linear background subtract pre-edge at 849-850.5 eV
        bg = float(np.min(y_exp[(om >= 849.5) & (om <= 850.8)]))
        y_exp_n = np.maximum(y_exp - bg, 0.0)
        y_exp_n /= max(float(np.max(y_exp_n[(om >= 850.5) & (om <= 856.0)])), 1e-12)
        ax.plot(om, y_exp_n, color="#1a202c", lw=2.0, label=r"Chen et al. Exp ($L_3$=852.33 eV)")
    if zdir and (zdir / "Fig1d_LNO327_Ni_L_XAS_calculation.txt").exists():
        xc = np.loadtxt(zdir / "Fig1d_LNO327_Ni_L_XAS_calculation.txt")
        yc = _norm_window(xc[:, 0] + (852.35 - 852.20), xc[:, 1], 850.0, 856.0)
        ax.plot(xc[:, 0] + (852.35 - 852.20), yc, color="#718096", lw=2.4, alpha=0.55, label="Chen Quanty calc (852.20+0.15)")
    ax.plot(om, l3_sig, color="#2b6cb0", lw=1.8, label=rf"L3 Full 658k $\sigma$ (cos={data['xas_validation']['l3_vs_published_quanty_l3_cosine']:.4f})")
    ax.plot(om, l3_pi, color="#2b6cb0", lw=1.3, ls="--", label=r"L3 Full 658k $\pi$")
    ax.plot(om_l4_aligned, l4_sig, color="#c53030", lw=1.5, ls="-.", label=f"L4 Ab-initio $\\sigma$ (pk={l4_pk:.2f})")
    ax.axvline(853.70, color="#805ad5", ls=":", lw=1.1, label=r"+1.35 eV $d^8\bar{L}$ satellite")
    ax.set_xlim(850.2, 856.0)
    ax.set_ylim(-0.02, 1.15)
    ax.set_xlabel("Incident photon energy (eV)")
    ax.set_ylabel("Normalized XAS (L₃)")
    ax.set_title(r"(a) $\mathrm{Ni_2O_{11}}$ Ni $L_3$ XAS: Full 658,008 Basis vs Chen et al.")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.3)
    ax.grid(alpha=0.25)

    # Panel (b): Fig. S2(b) Delta Crossover & Truncation Convergence
    ax = axes[0, 1]
    ds = data["delta_crossover_series"]
    deltas = np.array([float(k) for k in sorted(ds.keys(), key=float)])
    d8_w = [ds[str(d)]["ground_state_character"]["local_weights_top"]["d8"] for d in deltas]
    d8l_w = [ds[str(d)]["ground_state_character"]["local_weights_top"]["d8L"] for d in deltas]
    d7_w = [ds[str(d)]["ground_state_character"]["local_weights_top"]["d7"] for d in deltas]
    g_d8d8l = [ds[str(d)]["ground_state_character"]["global_weights"]["d8d8L"] for d in deltas]
    g_d7d8 = [ds[str(d)]["ground_state_character"]["global_weights"]["d7d8"] for d in deltas]
    ax.plot(deltas, g_d8d8l, "o-", color="#2b6cb0", lw=2.0, label=r"Global $d^8 d^8 \bar{L}$ (cap=2)")
    ax.plot(deltas, g_d7d8, "s-", color="#c53030", lw=2.0, label=r"Global $d^7 d^8$ (cap=2)")
    ax.plot(deltas, d8_w, "^--", color="#2f855a", lw=1.4, label=r"Local $d^8$")
    ax.plot(deltas, d8l_w, "v:", color="#4299e1", lw=1.4, label=r"Local $d^8\bar{L}$")
    ax.plot(deltas, d7_w, "d:", color="#ed8936", lw=1.4, label=r"Local $d^7$")
    ax.axvline(0.5, color="#4a5568", ls="--", lw=1.0)
    conv = data["convergence_series"]
    ax.text(
        0.97, 0.96,
        "Full Basis Convergence ($\\Delta=0.5$):\n"
        f"cap1 (112k): $n_d={conv['cap1']['ground_state_character']['n_d_top']:.3f}$\n"
        f"cap2 (329k): $n_d={conv['cap2']['ground_state_character']['n_d_top']:.3f}$\n"
        f"cap3 (546k): $n_d={conv['cap3']['ground_state_character']['n_d_top']:.3f}$\n"
        f"full (658k): $n_d={conv['full']['ground_state_character']['n_d_top']:.4f}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7fafc", ec="#cbd5e0"),
    )
    ax.set_xlabel(r"Effective charge-transfer energy $\Delta$ (eV)")
    ax.set_ylabel("Ground-state weight")
    ax.set_ylim(0.0, 0.80)
    ax.set_title(r"(b) $\Delta$-Crossover (Fig. S2b) & Hilbert Convergence")
    ax.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=7.3)
    ax.grid(alpha=0.25)

    # Panel (c): 4-Level Progressive RIXS Ablation (pi-pol vs Fig1h_1)
    ax = axes[0, 2]
    r1d = data["rixs_1d_curves"]
    el = np.asarray(r1d["eloss_ev"], dtype=float)
    m_ab = data["metrics_4_level_ablation"]
    ax.axvspan(1.40, 1.85, color="#fed7d7", alpha=0.35, label="Itinerant continuum/fluores. (>1.45 eV)")
    curves_pi = [
        ("L1 eg-only bilayer", np.asarray(r1d["l1_pi"]), m_ab["L1_eg_only_bilayer"]["pi_vs_fig1h_1"]["cosine_similarity"], "#a0aec0", 0.0),
        ("L2 single-site NiO₆", np.asarray(r1d["l2_pi"]), m_ab["L2_single_site_full_3d_nio6"]["pi_vs_fig1h_1"]["cosine_similarity"], "#d69e2e", 1.05),
        ("L4 full 658k ab-initio (no fit)", np.asarray(r1d["l4_detune_pi"]), m_ab["L4_full_ni2o11_abinitio_detune_853p60"]["pi_vs_fig1h_1"]["cosine_similarity"], "#c53030", 2.10),
        ("L3 full 658k Table SI", np.asarray(r1d["l3_detune_pi"]), m_ab["L3_full_ni2o11_detune_852p75"]["pi_vs_fig1h_1"]["cosine_similarity"], "#2b6cb0", 3.15),
    ]
    for lbl, y_arr, cos_v, col, off in curves_pi:
        yn = _norm_window(el, y_arr, 0.15, 2.50)
        ax.plot(el, yn + off, color=col, lw=1.6, label=f"{lbl} (cos={cos_v:.3f})")
    if zdir and (zdir / "Fig1h_1.txt").exists():
        h1 = np.loadtxt(zdir / "Fig1h_1.txt")
        h1n = _norm_window(h1[:, 0], np.maximum(h1[:, 1], 0.0), 0.15, 2.50)
        ax.plot(h1[:, 0], h1n + 4.20, color="#1a202c", lw=1.7, label=r"Chen Exp Fig. 1h ($\pi$)")
    else:
        for pk in (0.348, 1.014, 1.554):
            ax.axvline(pk, color="#1a202c", ls=":", lw=1.0)
    ax.set_xlim(0.10, 2.60)
    ax.set_ylim(-0.05, 5.45)
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Normalized RIXS + offset")
    ax.set_title(r"(c) 4-Level Ablation: $\pi$-pol vs Fig. 1h_1")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0)
    ax.grid(alpha=0.25)

    # Panel (d): 4-Level Progressive RIXS Ablation (sigma-pol vs Fig1h_2)
    ax = axes[1, 0]
    curves_sig = [
        ("L1 eg-only bilayer", np.asarray(r1d["l1_sigma"]), m_ab["L1_eg_only_bilayer"]["sigma_vs_fig1h_2"]["cosine_similarity"], "#a0aec0", 0.0),
        ("L2 single-site NiO₆", np.asarray(r1d["l2_sigma"]), m_ab["L2_single_site_full_3d_nio6"]["sigma_vs_fig1h_2"]["cosine_similarity"], "#d69e2e", 1.05),
        ("L4 full 658k ab-initio (no fit)", np.asarray(r1d["l4_peak_sigma"]), m_ab["L4_full_ni2o11_abinitio_peak_853p20"]["sigma_vs_fig1h_2"]["cosine_similarity"], "#c53030", 2.10),
        ("L3 full 658k Table SI", np.asarray(r1d["l3_peak_sigma"]), m_ab["L3_full_ni2o11_peak_852p35"]["sigma_vs_fig1h_2"]["cosine_similarity"], "#2b6cb0", 3.15),
    ]
    for lbl, y_arr, cos_v, col, off in curves_sig:
        yn = _norm_window(el, y_arr, 0.15, 2.50)
        ax.plot(el, yn + off, color=col, lw=1.6, label=f"{lbl} (cos={cos_v:.3f})")
    if zdir and (zdir / "Fig1h_2.txt").exists():
        h2 = np.loadtxt(zdir / "Fig1h_2.txt")
        h2n = _norm_window(h2[:, 0], np.maximum(h2[:, 1], 0.0), 0.15, 2.50)
        ax.plot(h2[:, 0], h2n + 4.20, color="#1a202c", lw=1.7, label=r"Chen Exp Fig. 1h ($\sigma$)")
    else:
        ax.axvline(1.011, color="#1a202c", ls=":", lw=1.0)
    ax.set_xlim(0.10, 2.60)
    ax.set_ylim(-0.05, 5.45)
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Normalized RIXS + offset")
    ax.set_title(r"(d) 4-Level Ablation: $\sigma$-pol vs Fig. 1h_2")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0)
    ax.grid(alpha=0.25)

    # Panel (e): 2D RIXS (E_in, E_loss) Map (cap=3, 545,604 basis)
    ax = axes[1, 1]
    emap = data["rixs_2d_cap3_emap"]
    om_m = np.asarray(emap["om_in_ev"], dtype=float)
    el_m = np.asarray(emap["eloss_ev"], dtype=float)
    z_m = np.asarray(emap["pi_map"], dtype=float)
    m_in = (el_m >= 0.08) & (el_m <= 3.0)
    z_plot = np.log10(np.maximum(z_m[:, m_in], 1e-3))
    im = ax.pcolormesh(el_m[m_in], om_m, z_plot, shading="auto", cmap="inferno")
    fig.colorbar(im, ax=ax, label=r"$\log_{10} I_{\pi}$ (arb. u.)")
    ax.axhline(852.35, color="white", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(853.70, color="#90cdf4", ls=":", lw=1.1, alpha=0.9)
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Incident energy (eV)")
    ax.set_title(r"(e) 2D RIXS Map ($\pi$, cap=3 / 545,604)")

    # Panel (f): Quantitative Ablation Summary Bar Chart
    ax = axes[1, 2]
    lvl_labels = ["L1\neg-bilayer\n(calib)", "L2\n1-site NiO₆\n(calib)", "L3\nNi₂O₁₁ Full\n(calib)", "L4\nNi₂O₁₁ Full\n(BLIND)"]
    cos_pi = [
        m_ab["L1_eg_only_bilayer"]["pi_vs_fig1h_1"]["cosine_similarity"],
        m_ab["L2_single_site_full_3d_nio6"]["pi_vs_fig1h_1"]["cosine_similarity"],
        m_ab["L3_full_ni2o11_detune_852p75"]["pi_vs_fig1h_1"]["cosine_similarity"],
        m_ab["L4_full_ni2o11_abinitio_detune_853p60"]["pi_vs_fig1h_1"]["cosine_similarity"],
    ]
    cos_sig = [
        m_ab["L1_eg_only_bilayer"]["sigma_vs_fig1h_2"]["cosine_similarity"],
        m_ab["L2_single_site_full_3d_nio6"]["sigma_vs_fig1h_2"]["cosine_similarity"],
        m_ab["L3_full_ni2o11_peak_852p35"]["sigma_vs_fig1h_2"]["cosine_similarity"],
        m_ab["L4_full_ni2o11_abinitio_peak_853p20"]["sigma_vs_fig1h_2"]["cosine_similarity"],
    ]
    pk_err = [
        float(np.mean([p["abs_err_mev"] for p in m_ab["L1_eg_only_bilayer"]["pi_vs_fig1h_1"]["matched_peaks"]])),
        float(np.mean([p["abs_err_mev"] for p in m_ab["L2_single_site_full_3d_nio6"]["pi_vs_fig1h_1"]["matched_peaks"]])),
        float(np.mean([p["abs_err_mev"] for p in m_ab["L3_full_ni2o11_detune_852p75"]["pi_vs_fig1h_1"]["matched_peaks"]])),
        float(np.mean([p["abs_err_mev"] for p in m_ab["L4_full_ni2o11_abinitio_detune_853p60"]["pi_vs_fig1h_1"]["matched_peaks"]])),
    ]
    xx = np.arange(len(lvl_labels))
    bw = 0.34
    b1 = ax.bar(xx - bw / 2, cos_pi, width=bw, color="#2b6cb0", label=r"Cosine sim. ($\pi$ vs Fig. 1h_1)")
    b2 = ax.bar(xx + bw / 2, cos_sig, width=bw, color="#319795", label=r"Cosine sim. ($\sigma$ vs Fig. 1h_2)")
    ax.set_xticks(xx)
    ax.set_xticklabels(lvl_labels, fontsize=8.2)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Spectral cosine similarity [0.1, 2.5 eV]")
    ax2 = ax.twinx()
    ax2.plot(xx, pk_err, "o--", color="#c53030", lw=1.8, ms=6.0, label=r"Mean $\pi$ peak err (meV)")
    ax2.set_ylabel("Mean peak error (meV)", color="#c53030")
    ax2.tick_params(axis="y", labelcolor="#c53030")
    ax2.set_ylim(0.0, 160.0)
    for bar, v in zip(b1, cos_pi):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for bar, v in zip(b2, cos_sig):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("(f) 4-Level Quantitative Progression (Calibration vs Blind)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.3)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Issue #6 M1 · Full-Orbital 40-Valence Ni₂O₁₁ EDRIXS Reproduction & 4-Level Ablation (Chen et al., Nat. Commun. 2024)",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 20 for Issue #6 M1 Ni2O11 EDRIXS reproduction.")
    parser.add_argument("--summary-json", type=str, default=None)
    parser.add_argument("--out-png", type=str, default=None)
    parser.add_argument("--zenodo-dir", type=str, default=None)
    args = parser.parse_args()
    out = generate_fig20(args.summary_json, args.out_png, args.zenodo_dir)
    print("Generated:", out)


if __name__ == "__main__":
    main()
