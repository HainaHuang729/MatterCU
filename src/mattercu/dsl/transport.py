"""DSL4 Kubo optical conductivity + f-sum rule, GL depairing Jc, and real-time damped TDGL dynamics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mattercu.dsl.coherence import compute_ed_twist_and_kubo_stiffness
from mattercu.dsl.hubbard_lab import ExactFermionCluster


def compute_kubo_optical_conductivity(
    cluster: ExactFermionCluster,
    *,
    n_up: int,
    n_down: int,
    temp: float,
    omega_grid: np.ndarray,
    eta: float = 0.15,
    length_l: float = 4.0,
) -> dict[str, Any]:
    """Compute exact finite-T Kubo Re sigma(omega), Drude weight D_Drude, and optical f-sum rule residual."""
    stiff = compute_ed_twist_and_kubo_stiffness(
        cluster, n_up=n_up, n_down=n_down, temp=temp, length_l=length_l
    )
    sec = cluster.solve_sector(n_up, n_down, a_x=0.0)
    evals = sec["evals"]
    evecs = sec["evecs"]
    beta = 1.0 / float(temp)
    e_min = float(np.min(evals))
    boltz = np.exp(-beta * (evals - e_min))
    probs = boltz / float(np.sum(boltz))

    jx_eig = evecs.conj().T @ sec["jx_op"] @ evecs
    jx2 = np.abs(jx_eig) ** 2
    de = evals[None, :] - evals[:, None]
    pos_mask = de > 1e-10
    p_diff = probs[:, None] - probs[None, :]
    de_pos = de[pos_mask]
    # Exact regular optical weight per positive excitation omega_mn = E_m - E_n > 0:
    # Re sigma_reg(omega) = (pi / L) sum_{Em>En} (Pn - Pm)/(Em - En) |<m|Jx|n>|^2 delta_eta(omega - (Em - En))
    weights_pos = (math.pi / float(length_l)) * (p_diff[pos_mask] / de_pos) * jx2[pos_mask]

    # Broadened spectrum on omega >= 0 using symmetric Lorentzian in +-w so spectral shape integrates cleanly
    om = np.asarray(omega_grid, dtype=np.float64)[:, None]
    w_ex = de_pos[None, :]
    # Symmetrized Lorentzian Lorentz_eta(om - w_ex) + Lorentz_eta(om + w_ex) -> area on [0, inf) equals 1
    lor = (float(eta) / math.pi) * (
        1.0 / ((om - w_ex) ** 2 + float(eta) ** 2) + 1.0 / ((om + w_ex) ** 2 + float(eta) ** 2)
    )
    sigma_reg_broadened = lor @ weights_pos

    # Exact f-sum rule: (pi/2) * D_Drude + sum_{Em>En} weights_pos == (pi/2) * <-K_x>/L
    lhs_sum_rule = 0.5 * math.pi * stiff["d_drude"] + float(np.sum(weights_pos))
    rhs_diamag = 0.5 * math.pi * stiff["diamagnetic_weight"]
    f_sum_err = abs(lhs_sum_rule - rhs_diamag)

    # Also evaluate Drude + regular total Re sigma(omega) with broadened Drude Lorentzian peak
    drude_peak = stiff["d_drude"] * (float(eta) / (om[:, 0] ** 2 + float(eta) ** 2))
    sigma_total_broadened = drude_peak + sigma_reg_broadened
    return {
        "d_drude": float(stiff["d_drude"]),
        "ds_twist": float(stiff["ds_twist"]),
        "diamagnetic_weight": float(stiff["diamagnetic_weight"]),
        "exact_reg_spectral_weight": float(np.sum(weights_pos)),
        "f_sum_lhs": float(lhs_sum_rule),
        "f_sum_rhs": float(rhs_diamag),
        "f_sum_abs_err": float(f_sum_err),
        "omega": [float(v) for v in omega_grid],
        "sigma_reg": [float(v) for v in sigma_reg_broadened],
        "sigma_total": [float(v) for v in sigma_total_broadened],
    }


def _tdgl_1d_energy_and_rhs(
    psi: np.ndarray,
    *,
    a_x: float,
    alpha: float,
    gamma: float = 1.0,
    q_twist: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Free energy F and relaxational d(psi)/dt = -(1/gamma) dF/d(psi^*) on a 1D periodic ring."""
    link = float(q_twist) * float(a_x)
    psi_p = np.roll(psi, -1)
    psi_m = np.roll(psi, +1)
    e_kin = float(np.sum(np.abs(psi_p - np.exp(1j * link) * psi) ** 2) / float(a_x))
    e_pot = float(a_x) * float(np.sum(float(alpha) * (np.abs(psi) ** 2) + 0.5 * (np.abs(psi) ** 4)))
    energy = e_kin + e_pot

    # Variation dF / d(psi_j^*):
    # - (1/a_x) [ exp(-i link) psi_{j+1} - 2 psi_j + exp(+i link) psi_{j-1} ] + a_x (alpha + |psi_j|^2) psi_j
    d2_cov = (np.exp(-1j * link) * psi_p - 2.0 * psi + np.exp(+1j * link) * psi_m) / float(a_x)
    grad_psi = -d2_cov + float(a_x) * (float(alpha) + np.abs(psi) ** 2) * psi
    rhs = -grad_psi / float(gamma)
    return energy, rhs


def run_realtime_tdgl_quench_and_current(
    *,
    n_sites: int = 24,
    a_x: float = 0.5,
    dt: float = 0.01,
    t_max: float = 12.0,
) -> dict[str, Any]:
    """Run real-time damped 1D TDGL thermal quench and subcritical vs supercritical phase-twist controls."""

    def integrate_run(
        *, step_dt: float, q_twist: float, init_amp: float, noise_amp: float = 0.05
    ) -> dict[str, Any]:
        rng = np.random.default_rng(42)
        if noise_amp > 0.0:
            psi = init_amp * (
                1.0 + noise_amp * (rng.standard_normal(n_sites) + 1j * rng.standard_normal(n_sites))
            )
        else:
            psi = np.full(n_sites, float(init_amp), dtype=np.complex128)
        n_steps = int(round(float(t_max) / float(step_dt)))
        times = []
        energies = []
        mean_abs_psi = []
        dissipation_integral = 0.0
        e0, _ = _tdgl_1d_energy_and_rhs(psi, a_x=a_x, alpha=-1.0, q_twist=q_twist)

        for step in range(n_steps + 1):
            t_cur = step * float(step_dt)
            e_cur, k1 = _tdgl_1d_energy_and_rhs(psi, a_x=a_x, alpha=-1.0, q_twist=q_twist)
            times.append(float(t_cur))
            energies.append(float(e_cur))
            mean_abs_psi.append(float(np.mean(np.abs(psi))))
            if step == n_steps:
                break
            _, k2 = _tdgl_1d_energy_and_rhs(psi + 0.5 * step_dt * k1, a_x=a_x, alpha=-1.0, q_twist=q_twist)
            _, k3 = _tdgl_1d_energy_and_rhs(psi + 0.5 * step_dt * k2, a_x=a_x, alpha=-1.0, q_twist=q_twist)
            _, k4 = _tdgl_1d_energy_and_rhs(psi + step_dt * k3, a_x=a_x, alpha=-1.0, q_twist=q_twist)
            dpsi_dt = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            dissipation_integral += 2.0 * float(step_dt) * float(np.sum(np.abs(dpsi_dt) ** 2))
            psi = psi + float(step_dt) * dpsi_dt

        e_end = energies[-1]
        # Energy dissipation balance: F(0) - F(T) == 2 * gamma * int sum_j |dpsi_j/dt|^2 dt
        balance_err = abs((e0 - e_end) - dissipation_integral)
        max_uphill = float(np.max(np.diff(np.asarray(energies))))
        return {
            "times": times,
            "energies": energies,
            "mean_abs_psi": mean_abs_psi,
            "final_mean_abs_psi": float(mean_abs_psi[-1]),
            "dissipation_balance_err": float(balance_err),
            "max_uphill_energy_step": max_uphill,
        }

    # Thermal quench at q=0: dt vs 2*dt convergence check
    q0_fine = integrate_run(step_dt=float(dt), q_twist=0.0, init_amp=0.05)
    q0_coarse = integrate_run(step_dt=2.0 * float(dt), q_twist=0.0, init_amp=0.05)
    fine_on_coarse = np.asarray(q0_fine["mean_abs_psi"])[::2]
    coarse_arr = np.asarray(q0_coarse["mean_abs_psi"])
    m_len = min(len(fine_on_coarse), len(coarse_arr))
    dt_conv_err = float(np.max(np.abs(fine_on_coarse[:m_len] - coarse_arr[:m_len])))

    # Subcritical (q=0.25 < qc=1/sqrt(3)=0.577) vs supercritical pair-breaking (q=1.40 > 1.0, uniform wire)
    subcrit = integrate_run(step_dt=float(dt), q_twist=0.25, init_amp=1.0, noise_amp=0.0)
    supercrit = integrate_run(step_dt=float(dt), q_twist=1.40, init_amp=1.0, noise_amp=0.0)

    return {
        "quench_q0_fine": q0_fine,
        "subcritical_drive_q0p25": {
            "q": 0.25,
            "final_mean_abs_psi": subcrit["final_mean_abs_psi"],
            "dissipation_balance_err": subcrit["dissipation_balance_err"],
            "mean_abs_psi": subcrit["mean_abs_psi"],
        },
        "supercritical_drive_q1p40": {
            "q": 1.40,
            "final_mean_abs_psi": supercrit["final_mean_abs_psi"],
            "dissipation_balance_err": supercrit["dissipation_balance_err"],
            "mean_abs_psi": supercrit["mean_abs_psi"],
        },
        "dt_vs_2dt_max_abs_psi_diff": dt_conv_err,
    }


def compute_gl_depairing_current_diagnostic() -> dict[str, Any]:
    """Evaluate exact GL depairing curve J(q) = q * (1 - q^2) and Jc = 2 / (3 sqrt(3))."""
    q_grid = np.linspace(0.0, 1.0, 101)
    j_curve = q_grid * np.maximum(0.0, 1.0 - q_grid * q_grid)
    idx_max = int(np.argmax(j_curve))
    qc_num = float(q_grid[idx_max])
    jc_analytic = 2.0 / (3.0 * math.sqrt(3.0))
    qc_analytic = 1.0 / math.sqrt(3.0)
    # Fine bracket around analytic qc for < 1e-11 numerical parity
    q_fine = np.linspace(qc_analytic - 1e-3, qc_analytic + 1e-3, 2001)
    jc_fine = float(np.max(q_fine * (1.0 - q_fine * q_fine)))

    t_over_tc = np.linspace(0.0, 1.0, 21)
    jc_temp_scaling = [float(jc_analytic * (max(0.0, 1.0 - tr) ** 1.5)) for tr in t_over_tc]
    return {
        "q_over_q0": [float(v) for v in q_grid],
        "j_over_j0": [float(v) for v in j_curve],
        "qc_grid": qc_num,
        "qc_analytic": qc_analytic,
        "jc_fine_num": jc_fine,
        "jc_analytic": jc_analytic,
        "jc_analytic_err": abs(jc_fine - jc_analytic),
        "t_over_tc": [float(v) for v in t_over_tc],
        "jc_of_t_over_j0": jc_temp_scaling,
    }


def run_dsl4_transport_experiments() -> dict[str, Any]:
    """Run DSL4 Kubo optical conductivity + f-sum rule controls, GL depairing Jc, and TDGL dynamics."""
    omega_grid = np.linspace(0.0, 8.0, 161)
    disorder_vec = (1.10, -0.70, 1.30, -1.70)  # deterministic disorder W ~ 1.5t suppressing Drude weight
    regimes = {
        "clean_normal_U0": ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=0.0),
        "disordered_normal_U0_W1p5": ExactFermionCluster.from_geometry(
            "ring_4site", t=1.0, U=0.0, disorder_potentials=disorder_vec
        ),
        "clean_attractive_U-4": ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=-4.0),
        "disordered_attractive_U-4_W1p5": ExactFermionCluster.from_geometry(
            "ring_4site", t=1.0, U=-4.0, disorder_potentials=disorder_vec
        ),
    }
    kubo_results: dict[str, Any] = {}
    max_f_sum_err = 0.0
    for name, cl in regimes.items():
        res = compute_kubo_optical_conductivity(
            cl, n_up=1, n_down=1, temp=0.15, omega_grid=omega_grid, eta=0.15
        )
        kubo_results[name] = res
        max_f_sum_err = max(max_f_sum_err, res["f_sum_abs_err"])

    depairing = compute_gl_depairing_current_diagnostic()
    tdgl = run_realtime_tdgl_quench_and_current(n_sites=24, a_x=0.5, dt=0.01, t_max=12.0)

    return {
        "evidence_tier": "B_microscopic_emergence",
        "observable_claim_level": "finite_cluster_pairing",
        "guardrail_note": (
            "Kubo Drude weight D_Drude in clean finite Hamiltonians (including U=0 normal metal) does NOT by itself "
            "prove experimental zero-resistance superconductivity without inelastic scattering/bath modeling. "
            "Real-time TDGL dynamics operates at Tier A with explicit relaxation parameter gamma=1 and phenomenological alpha(T); "
            "equilibrium ED or imaginary-time scans are NOT real-time electron trajectories."
        ),
        "checks": {
            "max_kubo_f_sum_err_across_4_regimes": float(max_f_sum_err),
            "clean_normal_u0_drude_control": float(kubo_results["clean_normal_U0"]["d_drude"]),
            "disorder_normal_drude_suppression_ratio": float(
                kubo_results["disordered_normal_U0_W1p5"]["d_drude"]
                / max(kubo_results["clean_normal_U0"]["d_drude"], 1e-12)
            ),
            "gl_depairing_jc_analytic_err": float(depairing["jc_analytic_err"]),
            "tdgl_dt_convergence_max_diff": float(tdgl["dt_vs_2dt_max_abs_psi_diff"]),
            "tdgl_q0_dissipation_balance_err": float(tdgl["quench_q0_fine"]["dissipation_balance_err"]),
            "tdgl_q0_max_uphill_step": float(tdgl["quench_q0_fine"]["max_uphill_energy_step"]),
            "tdgl_subcritical_final_amp": float(tdgl["subcritical_drive_q0p25"]["final_mean_abs_psi"]),
            "tdgl_supercritical_final_amp": float(tdgl["supercritical_drive_q1p40"]["final_mean_abs_psi"]),
        },
        "kubo_regimes": kubo_results,
        "gl_depairing": depairing,
        "tdgl_realtime": tdgl,
    }
