"""Validation benchmark and publication figure for the Issue #1 forward RIXS pipeline.

Outputs:
- benchmarks/results/rixs_validation_summary.json
- benchmarks/results/fig5_nickelate_rixs_forward.png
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
from nickelsim.rixs import (
    AtomicRIXSModel,
    CollectiveResponse,
    ScatteringOperator,
    VirtualSpectrometer,
    contract_rixs_response,
    direct_cluster_kramers_heisenberg_rixs,
    geometry_for_inplane_q,
)
from nickelsim.spectroscopy import LSWTSolver


def run_rixs_validation() -> dict[str, Any]:
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact cluster ED benchmark (2-site dimer)
    pos_cart = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.87]])
    lat = np.diag([3.83, 3.83, 20.51])
    q_dimer_rlu = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 20.51 / (2.0 * 3.87)]])
    q_dimer_cart = q_dimer_rlu @ (2.0 * np.pi * np.linalg.inv(lat).T)
    models_dimer = [AtomicRIXSModel.pure_dx2_y2(), AtomicRIXSModel.pure_dx2_y2()]
    op_dimer = ScatteringOperator(models_dimer)
    resp_dimer = CollectiveResponse.from_exact_dimer_ed(64.0, pos_cart, lat, q_dimer_rlu, normalize_by_nsub=False)
    ein = np.array([0.4, 0.2, 0.89]) / np.linalg.norm([0.4, 0.2, 0.89])
    eout = np.array([0.0, 1.0, 0.0])
    _, i_ed = direct_cluster_kramers_heisenberg_rixs(models_dimer, 64.0, pos_cart, q_dimer_cart, 853.0, ein, eout)
    amp_dimer = op_dimer.evaluate(853.0, ein, eout, include_scalar=False)
    _, i_contract = contract_rixs_response(amp_dimer, resp_dimer)
    dimer_max_rel_err = float(np.max(np.abs(i_contract[:, 0] - i_ed) / np.maximum(i_ed, 1e-12)))
    assert dimer_max_rel_err < 1e-11

    # 2. NdNiO2 fitted reproduction + held-out predictions
    mat_prim = ns.structure.square_lattice_2d(a=3.920, c=3.281, spin=0.5, magnetic_cell="primitive", ion_type="Ni1+")
    ham_prim = ns.SpinHamiltonian.from_parameters(
        mat_prim,
        {"J_parallel": 63.6, "J2": -10.3, "J_perp": 0.0, "r_max": 5.8},
        data_category="published_experiment",
        reference="Lu et al., Science 373, 213 (2021)",
    )
    sc_mat = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)
    ham_mag = ham_prim.to_magnetic_supercell(sc_mat)
    gs_planar = ns.neel_state(ham_mag, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    solver = LSWTSolver(ham_mag, ground_state_sublattices=gs_planar)

    op_ni = ScatteringOperator(AtomicRIXSModel.ni_l3_d9(zeta_3d_ev=0.08), n_sublattices=ham_mag.n_sub)
    spec = VirtualSpectrometer(
        scattering_operator=op_ni,
        collective_response=lambda qm: CollectiveResponse.from_lswt(solver.solve(qm, 20.0), ham_mag.material),
        material=ham_mag.material,
        omega_in_ev=853.0,
        two_theta_deg=150.0,
        resolution_fwhm_mev=35.0,
    )

    w_loss = np.linspace(0.0, 320.0, 161)
    h_vals = np.linspace(0.06, 0.48, 22)
    q_h0_s = np.column_stack([h_vals, np.zeros_like(h_vals), np.zeros_like(h_vals)])
    geoms_h0 = [geometry_for_inplane_q(q, mat_prim, 853.0, 150.0)[0] for q in q_h0_s]
    q_h0_m = q_h0_s @ sc_mat.T

    rixs_h0_pi = spec.measure_map(q_h0_m, w_loss, pol_in="pi", pol_out="unpolarized", geometries=geoms_h0)
    rixs_h0_sig = spec.measure_map(q_h0_m, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms_h0)

    hh_vals = np.linspace(0.05, 0.34, 18)
    q_hh_s = np.column_stack([hh_vals, hh_vals, np.zeros_like(hh_vals)])
    geoms_hh = [geometry_for_inplane_q(q, mat_prim, 853.0, 150.0)[0] for q in q_hh_s]
    q_hh_m = q_hh_s @ sc_mat.T
    rixs_hh_pi = spec.measure_map(q_hh_m, w_loss, pol_in="pi", pol_out="unpolarized", geometries=geoms_hh)
    rixs_hh_sig = spec.measure_map(q_hh_m, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms_hh)

    # 3. Bilayer La3Ni2O7 acoustic vs optical qz selection
    ham_327 = ns.SpinHamiltonian.la3ni2o7_bilayer_model(J_perp=64.0, J_parallel=3.5)
    sc_327 = ham_327.material.metadata["supercell_matrix"]
    gs_327 = ns.neel_state(ham_327, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    solver_327 = LSWTSolver(ham_327, ground_state_sublattices=gs_327)
    op_327 = ScatteringOperator(AtomicRIXSModel.ni_l3_hybrid_eg(dz2_mixing=0.35), n_sublattices=ham_327.n_sub)
    c_lat = float(ham_327.material.lattice[2, 2])
    d_perp = float(ham_327.material.metadata["d_perp_angstrom"])
    qz_pi = c_lat / (2.0 * d_perp)
    q_327_ac = np.column_stack([h_vals, np.zeros_like(h_vals), np.zeros_like(h_vals)]) @ sc_327.T
    q_327_op = np.column_stack([h_vals, np.zeros_like(h_vals), np.full_like(h_vals, qz_pi)]) @ sc_327.T
    spec_327 = VirtualSpectrometer(
        op_327,
        lambda qm: CollectiveResponse.from_lswt(solver_327.solve(qm, 100.0), ham_327.material),
        ham_327.material,
        omega_in_ev=853.0,
        two_theta_deg=150.0,
        resolution_fwhm_mev=25.0,
    )
    w_327 = np.linspace(0.0, 100.0, 121)
    rixs_327_ac = spec_327.measure_map(q_327_ac, w_327, pol_in="pi", pol_out="unpolarized", geometries=geoms_h0)
    rixs_327_op = spec_327.measure_map(q_327_op, w_327, pol_in="pi", pol_out="unpolarized", geometries=geoms_h0)

    # Plot 4-panel scientific summary figure
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    vmax_ni = float(np.percentile(rixs_h0_sig.intensity, 99.5))

    m0 = axes[0, 0].pcolormesh(h_vals, w_loss, rixs_h0_pi.intensity.T, shading="auto", cmap="inferno", vmin=0, vmax=vmax_ni)
    fig.colorbar(m0, ax=axes[0, 0], label="RIXS Intensity [arb. u.]")
    axes[0, 0].set_title(r"NdNiO$_2$ $(H, 0)$ $\pi$-pol (Reproduced $J_1=63.6, J_2=-10.3$ meV)")
    axes[0, 0].set_xlabel(r"$H$ [r.l.u.]")
    axes[0, 0].set_ylabel(r"Energy Loss $\hbar\omega$ [meV]")

    m1 = axes[0, 1].pcolormesh(h_vals, w_loss, rixs_h0_sig.intensity.T, shading="auto", cmap="inferno", vmin=0, vmax=vmax_ni)
    fig.colorbar(m1, ax=axes[0, 1], label="RIXS Intensity [arb. u.]")
    axes[0, 1].set_title(r"NdNiO$_2$ $(H, 0)$ $\sigma$-pol (Held-Out Prediction)")
    axes[0, 1].set_xlabel(r"$H$ [r.l.u.]")

    axes[1, 0].plot(h_vals, rixs_h0_sig.integrated_intensity(), "o-", ms=4, label=r"$(H,0)$ $\sigma$-pol (held-out)")
    axes[1, 0].plot(h_vals, rixs_h0_pi.integrated_intensity(), "s-", ms=4, label=r"$(H,0)$ $\pi$-pol (reproduced)")
    axes[1, 0].plot(hh_vals * np.sqrt(2.0), rixs_hh_sig.integrated_intensity(), "^--", ms=4, label=r"$(H,H)$ $\sigma$-pol (held-out)")
    axes[1, 0].plot(hh_vals * np.sqrt(2.0), rixs_hh_pi.integrated_intensity(), "d--", ms=4, label=r"$(H,H)$ $\pi$-pol (held-out)")
    axes[1, 0].set_title("Polarization & Momentum Selection (No Refitting)")
    axes[1, 0].set_xlabel(r"In-plane $|q_\parallel| / (2\pi/a)$")
    axes[1, 0].set_ylabel("Energy-Integrated Magnetic Weight [arb. u.]")
    axes[1, 0].legend(frameon=True, fontsize=8)

    vmax_327 = float(np.percentile(rixs_327_op.intensity, 99.5))
    m3 = axes[1, 1].pcolormesh(h_vals, w_327, rixs_327_op.intensity.T, shading="auto", cmap="magma", vmin=0, vmax=vmax_327)
    fig.colorbar(m3, ax=axes[1, 1], label="RIXS Intensity [arb. u.]")
    axes[1, 1].plot(h_vals, solver_327.solve(q_327_ac).energies_mev[:, 0], "c--", lw=1.2, label="Acoustic branch")
    axes[1, 1].plot(h_vals, solver_327.solve(q_327_op).energies_mev[:, 2], "w:", lw=1.4, label="Optical branch (active)")
    axes[1, 1].set_title(r"La$_3$Ni$_2$O$_7$ Hybrid $e_g$ RIXS ($q_z d_\perp=\pi$, $\pi$-pol)")
    axes[1, 1].set_xlabel(r"$H$ [r.l.u.]")
    axes[1, 1].set_ylabel(r"Energy Loss $\hbar\omega$ [meV]")
    axes[1, 1].legend(frameon=True, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(results_dir / "fig5_nickelate_rixs_forward.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    ratio = rixs_h0_sig.integrated_intensity() / np.maximum(rixs_h0_pi.integrated_intensity(), 1e-12)
    summary = {
        "schema_version": rixs_h0_pi.metadata["schema_version"],
        "dimer_ed_vs_contraction_max_rel_err": dimer_max_rel_err,
        "ndnio2_h0_pi_max_proj_residual": rixs_h0_pi.metadata["max_projection_residual"],
        "ndnio2_h0_pi_dd_weight_outside": rixs_h0_pi.metadata["max_dd_weight_outside_manifold"],
        "ndnio2_h0_sigma_to_pi_ratio_min": float(np.min(ratio)),
        "ndnio2_h0_sigma_to_pi_ratio_max": float(np.max(ratio)),
        "la3ni2o7_ac_peak_mev_at_h06": float(w_327[np.argmax(rixs_327_ac.intensity[0])]),
        "la3ni2o7_op_peak_mev_at_h06": float(w_327[np.argmax(rixs_327_op.intensity[0])]),
        "approximations": rixs_h0_pi.metadata["approximations"],
        "missing_channels": rixs_h0_pi.metadata["missing_channels"],
    }
    (results_dir / "rixs_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_rixs_validation()
