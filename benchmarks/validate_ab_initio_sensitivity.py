"""Validation benchmark & figure for independent DFT/Wannier/TB2J RIXS + sensitivity (Issue #1).

Outputs:
- benchmarks/results/ab_initio_sensitivity_summary.json
- benchmarks/results/fig6_ab_initio_vs_fitted_sensitivity.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nickelsim as ns
from nickelsim.electronic import (
    HamiltonianBuilder,
    ModelDownfolding,
    TB2JBond,
    TB2JData,
    parse_tb2j_exchange,
    parse_wannier90_hr,
)
from nickelsim.rixs import (
    AtomicRIXSModel,
    CollectiveResponse,
    ScatteringOperator,
    VirtualSpectrometer,
    compare_ab_initio_vs_fitted,
    geometry_for_inplane_q,
    quantify_rixs_sensitivity,
)
from nickelsim.spectroscopy import LSWTSolver


def run_ab_initio_benchmark() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    hr = parse_wannier90_hr(root / "data" / "electronic" / "ndnio2_wannier90_hr.dat")
    tb2j_data = parse_tb2j_exchange(root / "data" / "electronic" / "ndnio2_tb2j_exchange.out")
    mat_prim = ns.structure.square_lattice_2d(
        a=3.920, c=3.281, spin=0.5, magnetic_cell="primitive", ion_type="Ni1+"
    )
    sc_mat = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)

    h_vals = np.linspace(0.06, 0.48, 22)
    q_struct = np.column_stack([h_vals, np.zeros_like(h_vals), np.zeros_like(h_vals)])
    geoms = [geometry_for_inplane_q(q, mat_prim, 853.0, 150.0)[0] for q in q_struct]
    q_mag = q_struct @ sc_mat.T
    w_loss = np.linspace(0.0, 260.0, 131)

    def eval_ab_initio(params: dict[str, float]) -> ns.RIXSSpectrum:
        scaled = TB2JData(
            bonds=[
                TB2JBond(
                    b.sub_a, b.sub_b, b.dR, b.j_iso_mev * params["j_scale"], b.dmi_mev, b.j_ani_mev, b.distance_ang
                )
                for b in tb2j_data.bonds
            ],
            metadata=tb2j_data.metadata,
        )
        ham_m = HamiltonianBuilder.from_tb2j(mat_prim, scaled).to_magnetic_supercell(sc_mat)
        gs_x = ns.neel_state(ham_m, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
        resp = CollectiveResponse.from_lswt(LSWTSolver(ham_m, gs_x).solve(q_mag, 20.0), ham_m.material)
        atomic_m = ModelDownfolding.build_atomic_rixs_model(
            hr,
            configuration="3d9",
            edge_energy_ev=853.0,
            zeta_2p_ev=11.5,
            zeta_3d_ev=params["zeta_3d_ev"],
            gamma_ev=0.30,
        )
        op = ScatteringOperator(atomic_m, n_sublattices=ham_m.n_sub)
        spec = VirtualSpectrometer(op, resp, ham_m.material, 853.0, 150.0, resolution_fwhm_mev=35.0)
        return spec.measure_map(q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms)

    sens = quantify_rixs_sensitivity(
        eval_ab_initio,
        base_params={"j_scale": 1.0, "zeta_3d_ev": 0.08},
        param_uncertainties={"j_scale": 0.20, "zeta_3d_ev": 0.02},
    )

    ham_fit = ns.SpinHamiltonian.from_parameters(
        mat_prim,
        {"J_parallel": 63.6, "J2": -10.3, "J_perp": 0.0, "r_max": 5.8},
        data_category="published_experiment",
        reference="Lu et al., Science 373, 213 (2021)",
    ).to_magnetic_supercell(sc_mat)
    gs_fit = ns.neel_state(ham_fit, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    resp_fit = CollectiveResponse.from_lswt(LSWTSolver(ham_fit, gs_fit).solve(q_mag, 20.0), ham_fit.material)
    op_fit = ScatteringOperator(AtomicRIXSModel.ni_l3_d9(), n_sublattices=ham_fit.n_sub)
    fit_spec = VirtualSpectrometer(op_fit, resp_fit, ham_fit.material, 853.0, 150.0, 35.0).measure_map(
        q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms
    )

    cmp = compare_ab_initio_vs_fitted(sens.baseline_spectrum, fit_spec)
    fit_peaks = fit_spec.omega_loss_mev[np.argmax(fit_spec.intensity, axis=1)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    ax1.fill_between(
        h_vals,
        sens.peak_energy_band_mev[0],
        sens.peak_energy_band_mev[1],
        color="#1f77b4",
        alpha=0.25,
        label=r"Ab-initio $\pm 20\%$ $J$ / $\pm 0.02$ eV $\zeta_{3d}$ band",
    )
    ax1.plot(h_vals, sens.peak_energy_mev, "o-", ms=4, color="#1f77b4", label="Ab-initio TB2J + Wannier90 ($J_1=30$ meV)")
    ax1.plot(h_vals, fit_peaks, "s--", ms=4, color="#d62728", label="Fitted Lu et al. 2021 ($J_1=63.6$ meV)")
    ax1.set_xlabel(r"$H$ [r.l.u.] along $(H, 0)$")
    ax1.set_ylabel(r"RIXS Magnon Peak $\hbar\omega_{\mathrm{peak}}$ [meV]")
    ax1.set_title("Independent Ab-Initio vs Fitted-Model RIXS Dispersion")
    ax1.legend(frameon=True, fontsize=8)

    # Energy cut at H = 0.40 with uncertainty envelope
    q_idx = int(np.argmin(np.abs(h_vals - 0.40)))
    ax2.fill_between(
        w_loss,
        sens.intensity_band[0][q_idx],
        sens.intensity_band[1][q_idx],
        color="#1f77b4",
        alpha=0.25,
        label="Ab-initio uncertainty band",
    )
    ax2.plot(w_loss, sens.baseline_spectrum.intensity[q_idx], lw=1.8, color="#1f77b4", label="Ab-initio TB2J/Wannier")
    ax2.plot(w_loss, fit_spec.intensity[q_idx], lw=1.8, ls="--", color="#d62728", label="Fitted Lu et al. 2021")
    ax2.set_xlabel(r"Energy Loss $\hbar\omega$ [meV]")
    ax2.set_ylabel(r"RIXS Intensity $I_\sigma$ [arb. u.]")
    ax2.set_title(f"RIXS Cut at $q=({h_vals[q_idx]:.2f}, 0)$ (RMS $\\Delta E = {cmp['rms_peak_energy_diff_mev']:.1f}$ meV)")
    ax2.legend(frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(results_dir / "fig6_ab_initio_vs_fitted_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "comparison": cmp,
        "max_dE_peak_per_j_scale_mev": float(np.max(sens.jacobian_peak_energy["j_scale"])),
        "max_abs_dI_per_zeta3d_ev": float(np.max(np.abs(sens.jacobian_integrated_weight["zeta_3d_ev"]))),
    }
    (results_dir / "ab_initio_sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_ab_initio_benchmark()
