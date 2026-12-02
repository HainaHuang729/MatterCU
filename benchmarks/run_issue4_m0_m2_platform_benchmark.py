"""Reproducible Issue #4 M0/M2 benchmark: XPS 2p, two-magnon/phonon Raman, INS, doctor, and cross-observable blind prediction."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import nickelsim as ns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#C44E10", "#008467", "#7A5195"


def main() -> None:
    t0 = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    doctor_rep = ns.run_platform_doctor()

    # 1. Core-level 2p XPS spectra vs charge-transfer energy (exact sudden sum rule = 6.0)
    eb = np.linspace(849.0, 878.0, 146)
    xps_curves: dict[str, Any] = {}
    for label, dct in (("delta_ct_2p5", 2.5), ("delta_ct_4p5", 4.5)):
        xm = ns.XPSSpectrumModel("nio6_3d9_ct", delta_ct_ev=dct, v_pd_ev=1.4, zeta_2p_ev=11.51)
        xr = xm.compute_xps(eb, resolution_fwhm_mev=350.0)
        xps_curves[label] = {
            "sum_rule": xm.total_spectral_weight_sum_rule(),
            "main_2p32_ev": xr.metadata["main_2p32_ev"],
            "ct_satellite_ev": xr.metadata["ct_satellite_ev"],
            "main_satellite_splitting_ev": xr.metadata["main_satellite_splitting_ev"],
            "soc_2p_splitting_ev": xr.metadata["soc_2p_splitting_ev"],
            "spectrum": xr.instrument_signal.tolist(),
        }

    # 2. Fleury-Loudon Two-Magnon B1g vs A1g Raman + Bare vs Elliott-Thorpe
    w_ram = np.linspace(20.0, 280.0, 131)
    ham_58 = ns.SpinHamiltonian.heisenberg_square(J1=58.0, spin=0.5)
    r_b1g = ns.RamanSpectrumModel(ham_58, nk=28, gamma_mev=9.0).compute_two_magnon(w_ram, symmetry="B1g")
    r_bare = ns.RamanSpectrumModel(ham_58, nk=28, gamma_mev=9.0).compute_two_magnon(
        w_ram, symmetry="B1g", interaction_lambda=0.0
    )
    r_a1g = ns.RamanSpectrumModel(ham_58, nk=28, gamma_mev=9.0).compute_two_magnon(w_ram, symmetry="A1g")

    # Phonon Raman detailed balance check at 300 K
    w_ph = np.linspace(-80.0, 80.0, 161)
    ph_res = ns.RamanSpectrumModel().compute_phonon_raman(w_ph, mode_energies_mev=[35.0], temperature_k=300.0)

    # 3. Cross-Observable Blind Prediction (Transfer A & Transfer B)
    cross = ns.run_cross_observable_blind_prediction(seed=42)

    summary = {
        "issue": "Issue #4 M0 & M2: Unified Platform Contracts, Doctor, XPS/Raman/INS, Cross-Observable Blind Prediction",
        "doctor_summary": {
            "core_ok": doctor_rep["core_ok"],
            "registry_counts": doctor_rep["registry_counts"],
            "capability_matrix": doctor_rep["capability_matrix"],
        },
        "xps": {"eb_ev": eb.tolist(), **xps_curves},
        "raman_two_magnon": {
            "omega_mev": w_ram.tolist(),
            "b1g_interacting_peak_mev": r_b1g.metadata["interacting_peak_mev"],
            "b1g_bare_peak_mev": r_bare.metadata["bare_peak_mev"],
            "a1g_max_ratio_vs_b1g": float(np.max(r_a1g.intrinsic_signal) / max(np.max(r_b1g.intrinsic_signal), 1e-30)),
            "b1g_interacting": r_b1g.instrument_signal.tolist(),
            "b1g_bare": r_bare.instrument_signal.tolist(),
            "a1g_scaled_1e3": (1e3 * r_a1g.instrument_signal).tolist(),
        },
        "raman_phonon_detailed_balance": {
            "observed_ratio": ph_res.metadata["stokes_antistokes_ratio_mode0"],
            "boltzmann_expected": ph_res.metadata["expected_boltzmann_mode0"],
            "abs_diff": float(
                abs(ph_res.metadata["stokes_antistokes_ratio_mode0"] - ph_res.metadata["expected_boltzmann_mode0"])
            ),
        },
        "cross_observable_blind_prediction": cross,
        "wall_time_s": float(perf_counter() - t0),
    }

    json_path = RESULTS / "issue4_m0_m2_platform_benchmark.json"
    fig_path = RESULTS / "fig16_issue4_multi_observable_platform.png"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    with plt.rc_context({
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), layout="constrained")

        # Panel a: Ni 2p XPS vs Delta_CT
        ax = axes[0, 0]
        ax.plot(eb, xps_curves["delta_ct_2p5"]["spectrum"], color=BLUE, lw=1.8, label=r"$\Delta_{\mathrm{CT}}=2.5$ eV (sum=6.000)")
        ax.plot(eb, xps_curves["delta_ct_4p5"]["spectrum"], color=ORANGE, ls="--", lw=1.6, label=r"$\Delta_{\mathrm{CT}}=4.5$ eV (sum=6.000)")
        ax.annotate(r"$2p_{3/2}$", xy=(853.2, max(xps_curves["delta_ct_4p5"]["spectrum"]) * 0.9), xytext=(850.5, max(xps_curves["delta_ct_4p5"]["spectrum"]) * 0.96), fontsize=8)
        ax.annotate(r"$2p_{1/2}$", xy=(870.5, max(xps_curves["delta_ct_4p5"]["spectrum"]) * 0.45), xytext=(868.5, max(xps_curves["delta_ct_4p5"]["spectrum"]) * 0.56), fontsize=8)
        ax.set_xlabel("Binding energy (eV)")
        ax.set_ylabel("XPS intensity (arb. units)")
        ax.set_title("a   Ni $2p$ XPS (sudden approximation & CT satellite)", loc="left")
        ax.legend(loc="upper right", fontsize=8)

        # Panel b: Two-magnon Raman B1g bare vs Elliott-Thorpe vs A1g
        ax = axes[0, 1]
        ax.plot(w_ram, r_bare.instrument_signal, color="#777777", ls=":", lw=1.6, label=f"Bare $B_{{1g}}$ ({r_bare.metadata['bare_peak_mev']:.0f} meV)")
        ax.plot(w_ram, r_b1g.instrument_signal, color=GREEN, lw=1.9, label=f"Interacting $B_{{1g}}$ ({r_b1g.metadata['interacting_peak_mev']:.0f} meV)")
        ax.plot(w_ram, 1e3 * r_a1g.instrument_signal, color=PURPLE, ls="--", lw=1.3, label=r"$10^3 \times A_{1g}$ (suppressed)")
        ax.set_xlabel("Raman shift (meV)")
        ax.set_ylabel("Two-magnon intensity (arb. units)")
        ax.set_title("b   Fleury–Loudon two-magnon Raman ($J_1=58$ meV)", loc="left")
        ax.legend(loc="upper left", fontsize=8)

        # Panel c: Transfer A (XPS+Raman -> Blind INS & Blind RIXS)
        ax = axes[1, 0]
        ta = cross["transfer_a_xps_raman_to_ins_rixs"]
        w_mag = np.asarray(cross["grids"]["w_mag_mev"])
        ax.plot(w_mag, ta["spectra"]["ins_truth"], color="black", lw=1.9, label="Held-out INS truth")
        ax.plot(w_mag, ta["spectra"]["ins_prior"], color=ORANGE, ls=":", lw=1.6, label=f"Prior INS (RMSE={ta['ins_prior_rmse']:.4f})")
        ax.plot(w_mag, ta["spectra"]["ins_blind_pred"], color=BLUE, ls="--", lw=1.7, label=f"XPS+Raman blind (RMSE={ta['ins_blind_rmse']:.4f})")
        ax.set_xlabel("Energy loss (meV)")
        ax.set_ylabel("Normalized INS S(Q, w)")
        ax.set_title(r"c   Transfer A: XPS+Raman $\rightarrow$ blind INS at $(0.5,0,0)$", loc="left")
        ax.legend(loc="upper right", fontsize=8)

        # Panel d: Transfer B (INS+XAS -> Blind Raman B1g)
        ax = axes[1, 1]
        tb = cross["transfer_b_ins_xas_to_raman_xps"]
        ax.plot(w_mag, tb["spectra"]["raman_truth"], color="black", lw=1.9, label="Held-out Raman B1g truth")
        ax.plot(w_mag, tb["spectra"]["raman_prior"], color=ORANGE, ls=":", lw=1.6, label=f"Prior (RMSE={tb['raman_prior_rmse']:.4f})")
        ax.plot(w_mag, tb["spectra"]["raman_blind_pred"], color=GREEN, ls="--", lw=1.7, label=f"INS+XAS blind (RMSE={tb['raman_blind_rmse']:.4f})")
        ax.set_ylim(top=max(tb["spectra"]["raman_prior"]) * 1.25)
        ax.set_xlabel("Raman shift (meV)")
        ax.set_ylabel("Normalized Raman intensity")
        ax.set_title(r"d   Transfer B: INS+XAS $\rightarrow$ blind Raman $B_{1g}$", loc="left")
        ax.legend(loc="upper left", fontsize=8)

        fig.savefig(fig_path, dpi=220)
        plt.close(fig)

    ta = cross["transfer_a_xps_raman_to_ins_rixs"]
    tb = cross["transfer_b_ins_xas_to_raman_xps"]
    print(f"XPS sum rule: {xps_curves['delta_ct_2p5']['sum_rule']:.12f} | SOC={xps_curves['delta_ct_2p5']['soc_2p_splitting_ev']:.2f} eV")
    print(f"Raman B1g bare->{r_bare.metadata['bare_peak_mev']:.1f} meV, interacting->{r_b1g.metadata['interacting_peak_mev']:.1f} meV")
    print(f"Transfer A INS RMSE: {ta['ins_prior_rmse']:.5f}->{ta['ins_blind_rmse']:.5f} | RIXS RMSE: {ta['rixs_prior_rmse']:.4f}->{ta['rixs_blind_rmse']:.4f}")
    print(f"Transfer B Raman RMSE: {tb['raman_prior_rmse']:.5f}->{tb['raman_blind_rmse']:.5f} | XPS RMSE: {tb['xps_prior_rmse']:.4f}->{tb['xps_blind_rmse']:.4f}")
    print(f"Wall time: {summary['wall_time_s']:.2f} s")
    print(json_path)
    print(fig_path)


if __name__ == "__main__":
    main()
