"""Issue #2 Mode A First-Principles Ab-Initio Validation & Plotting Suite.

Reads the archived `phy-gpus` QE 7.6 (`pw.x` + DFPT `hp.x`) + Wannier90 +
`UnifiedRIXSPredictor` Mode A (`strict_physics=True`) summaries for:
  1. `SrCuO2` (`P4/mmm`, `benchmarks/results/abinitio_srcuo2_phy_summary.json`)
  2. `La3Ni2O7` (`I4/mmm` Z=1 bct primitive, `benchmarks/results/abinitio_la3ni2o7_phy_summary.json`)

and generates the 4-panel verification figure:
  `benchmarks/results/fig19_issue2_mode_a_abinitio.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Verbatim published Table SI hoppings (Chen et al., Nat. Commun. 15, 9597, 2024) for direct comparison
_CHEN2024_TDL_INTRA = [-2.06, -1.37, -1.37, -2.80, -1.55]
_CHEN2024_TDL_INTER = [1.02, 0.31, 0.31, 0.00, 0.00]
_CHEN2024_TLL_INTER = [-0.39, 0.20, 0.20, 0.00, 0.00]


def generate_fig19(results_dir: str | Path | None = None) -> Path:
    rdir = Path(results_dir) if results_dir else (Path(__file__).resolve().parent / "results")
    d_cu: dict[str, Any] = json.loads((rdir / "abinitio_srcuo2_phy_summary.json").read_text(encoding="utf-8"))
    d_ni: dict[str, Any] = json.loads((rdir / "abinitio_la3ni2o7_phy_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4), dpi=200)

    # Panel (a): SrCuO2 Mode A blind Cu L3 RIXS & real hp.x U / Wannier90 CF
    ax = axes[0, 0]
    ma_cu = d_cu["mode_a_predictor"]
    el_cu = np.asarray(ma_cu["eloss_ev"], dtype=float)
    y_cu = np.asarray(ma_cu["rixs_slice_ein931"], dtype=float)
    lo68_cu = np.asarray(ma_cu["uq_low_68"], dtype=float)
    hi68_cu = np.asarray(ma_cu["uq_high_68"], dtype=float)
    ax.fill_between(el_cu, lo68_cu, hi68_cu, color="#90cdf4", alpha=0.45, label="Mode A 68% UQ band")
    ax.plot(el_cu, y_cu, color="#1a365d", lw=2.0, label="Mode A blind (zero fit)")
    for ref_e, ref_lbl in [(1.47, "dd exp (~1.47–1.7 eV)"), (2.00, None)]:
        ax.axvline(ref_e, color="#c53030", ls="--", lw=1.2, alpha=0.8, label=ref_lbl)
    ax.set_xlim(-0.05, 3.2)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(r"(a) $\mathrm{SrCuO_2}$ ($P4/mmm$): Mode A Blind Cu $L_3$ RIXS")
    u_cu = d_cu["hp_x"]["u_ev"]
    pks_cu = [round(p["energy_ev"], 2) for p in ma_cu["peak_table"] if p["energy_ev"] > 0.2]
    ax.text(
        0.97, 0.94,
        f"QE hp.x: $U_{{3d}} = {u_cu:.2f}$ eV\n"
        f"11-WF $t(x^2-y^2, p_x) = {d_cu['wannier_11wf']['t_dx2y2_ox_px_ev']:.3f}$ eV\n"
        f"Mode A peaks: {pks_cu} eV",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7fafc", ec="#cbd5e0"),
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.2)
    ax.grid(alpha=0.25)

    # Panel (b): La3Ni2O7 Pure-PBE 10-WF & 31-WF PDOS + 10-WF CF & Hoppings
    ax = axes[0, 1]
    w10 = d_ni["wannier_10wf"]
    w31 = d_ni["wannier_31wf"]
    e10 = np.asarray(w10["dos_energies_ev"], dtype=float)
    pd10 = np.asarray(w10["pdos_ni_top"], dtype=float)
    e31 = np.asarray(w31["dos_energies_ev"], dtype=float)
    pd31_o = np.asarray(w31["pdos_o_sum"], dtype=float) * 0.1  # scale O-2p sum/10 per Ni for visual clarity
    ax.plot(e31, pd31_o, color="#a0aec0", lw=1.4, ls="--", label=r"O $2p$ sum ($\times 0.1$, 31-WF)")
    ax.plot(e10, pd10[0], color="#2b6cb0", lw=1.9, label=r"Ni $3d_{z^2}$ (10-WF)")
    ax.plot(e10, pd10[3], color="#c53030", lw=1.9, label=r"Ni $3d_{x^2-y^2}$ (10-WF)")
    ax.plot(e10, pd10[1] + pd10[2], color="#2f855a", lw=1.6, label=r"Ni $3d_{xz/yz}$ (10-WF)")
    ax.plot(e10, pd10[4], color="#805ad5", lw=1.4, label=r"Ni $3d_{xy}$ (10-WF)")
    ax.axvline(0.0, color="#1a202c", ls=":", lw=1.2)
    ax.set_xlim(-7.5, 3.0)
    ax.set_xlabel(r"$E - E_F$ (eV)")
    ax.set_ylabel("PDOS (states / eV / Ni)")
    ax.set_title(r"(b) $\mathrm{La_3Ni_2O_7}$ ($I4/mmm$): QE PBE + Wannier90 PDOS")
    ax.text(
        0.03, 0.94,
        f"QE hp.x: $U_{{3d}} = {d_ni['hp_x']['u_ev']:.4f}$ eV\n"
        f"10-WF $t_\\perp(d_{{z^2}}) = {w10['t_perp_diag_ev'][0]:.3f}$ eV\n"
        f"10-WF $t_\\parallel(d_{{x^2-y^2}}) = {w10['t_parallel_dx2y2_ev']:.3f}$ eV\n"
        f"31-WF $\\Omega_{{\\mathrm{{tot}}}} = {w31['omega_total_ang2']:.2f}\\,\\mathrm{{\\AA}}^2$",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7fafc", ec="#cbd5e0"),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel (c): La3Ni2O7 31-WF Löwdin-Orthonormalized D4h Hoppings vs Chen et al. Table SI
    ax = axes[1, 0]
    orbs = [r"$d_{z^2}$", r"$d_{xz/yz}$", r"$d_{x^2-y^2}$", r"$d_{xy}$"]
    idx4 = [0, 1, 3, 4]
    x = np.arange(len(orbs))
    w = 0.25
    dft_intra = np.abs([w31["t_dL_intra_ev"][i] for i in idx4])
    si_intra = np.abs([_CHEN2024_TDL_INTRA[i] for i in idx4])
    dft_inter = [abs(w31["t_dL_inter_ev"][i]) for i in idx4]
    si_inter = [abs(_CHEN2024_TDL_INTER[i]) for i in idx4]
    ax.bar(x - w, dft_intra, width=w, color="#2b6cb0", label=r"DFT 31-WF $|t_{dL}^{tt}|$")
    ax.bar(x, si_intra, width=w, color="#90cdf4", edgecolor="#2b6cb0", label=r"Chen Table SI $|t_{dL}^{tt}|$")
    ax.bar(x + w, dft_inter, width=w, color="#c53030", label=r"DFT 31-WF $|t_{dL}^{tb}|$")
    ax.plot(x + w, si_inter, "D", color="#742a2a", ms=6.0, label=r"Chen Table SI $|t_{dL}^{tb}|$")
    ax.set_xticks(x)
    ax.set_xticklabels(orbs)
    ax.set_ylabel("Hopping magnitude |t| (eV)")
    ax.set_ylim(0.0, 3.45)
    ax.set_title(r"(c) 31-WF $\mathrm{Ni_2O_{11}}$ $D_{4h}$ Hoppings vs Published Table SI")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.0, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): La3Ni2O7 Mode A Blind RIXS (UnifiedRIXSPredictor strict_physics=True)
    ax = axes[1, 1]
    ma_pi = d_ni["mode_a_predictor"]["pi"]
    ma_sig = d_ni["mode_a_predictor"]["sigma"]
    el_ni = np.asarray(ma_pi["eloss_ev"], dtype=float)
    y_pi = np.asarray(ma_pi["resonance_slice"], dtype=float)
    y_sig = np.asarray(ma_sig["resonance_slice"], dtype=float)
    lo95 = np.asarray(ma_pi["uq_low_95"], dtype=float)
    hi95 = np.asarray(ma_pi["uq_high_95"], dtype=float)
    ax.fill_between(el_ni, lo95, hi95, color="#bee3f8", alpha=0.5, label=r"Mode A $\pi$ 95% UQ band")
    ax.plot(el_ni, y_pi, color="#1a365d", lw=2.0, label=rf"Mode A $\pi$ (cos={ma_pi['blind_eval']['shape_cosine_similarity']:.3f})")
    ax.plot(el_ni, y_sig, color="#c53030", lw=1.7, ls="-.", label=rf"Mode A $\sigma$ (cos={ma_sig['blind_eval']['shape_cosine_similarity']:.3f})")
    for idx_ep, ep in enumerate([0.348, 1.014, 1.554]):
        lbl = "Exp peaks (0.35, 1.01, 1.55 eV)" if idx_ep == 0 else None
        ax.axvline(ep, color="#2f855a", ls="--", lw=1.1, alpha=0.85, label=lbl)
    ax.set_xlim(0.05, 3.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Normalized RIXS intensity")
    ax.set_title(r"(d) $\mathrm{La_3Ni_2O_7}$: Mode A Blind Ni $L_3$ RIXS (strict_physics)")
    err_pi = ma_pi["blind_eval"]["matched_peaks"][0]["abs_err_mev"]
    err_sig = ma_sig["blind_eval"]["matched_peaks"][0]["abs_err_mev"]
    ax.text(
        0.97, 0.94,
        f"evaluation_class: {ma_pi['evaluation_class']}\n"
        f"1.01 eV peak err: $\\pi$={err_pi:.1f} meV, $\\sigma$={err_sig:.1f} meV\n"
        f"(single-site omits 0.35 eV bilayer mode;\n"
        f"see Fig. 20 for full 40-orb $\\mathrm{{Ni_2O_{{11}}}}$)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffaf0", ec="#fbd38d"),
    )
    ax.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Issue #2 Mode A First-Principles Validation: SrCuO₂ & La₃Ni₂O₇ (QE 7.6 + DFPT hp.x + Wannier90, Zero Fitting)",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_png = rdir / "fig19_issue2_mode_a_abinitio.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    p = generate_fig19()
    print("Generated:", p)
