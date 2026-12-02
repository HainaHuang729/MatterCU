"""Reproducible Issue #3 M5 benchmark: Woodbury GP, joint inversion SBC/PPC, data ablation, virtual CCD, and NdNiO2 transfer."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

import nickelsim as ns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
BLUE, ORANGE, GREEN, PURPLE, TEAL = "#0072B2", "#C44E10", "#008467", "#7A5195", "#2B8CBE"


def _woodbury_scaling_benchmark() -> list[dict[str, Any]]:
    rng = np.random.Generator(np.random.Philox(101))
    rows: list[dict[str, Any]] = []
    for n in (64, 256, 512):
        x = np.linspace(0.0, 3.0, n)
        diag = rng.uniform(0.01, 0.05, size=n)
        cov = ns.WoodburyCovariance.from_low_rank_gp_kernel(
            x, diag_var=diag, lengthscale=0.35, signal_var=0.04, rank=8, kernel="matern52"
        )
        resid = rng.standard_normal(n) * 0.25
        rep = ns.verify_woodbury_against_dense(cov, resid)
        rows.append(rep)
    return rows


def _bilayer_joint_inversion_study() -> dict[str, Any]:
    eloss = np.linspace(1.00, 2.50, 76, dtype=np.float64)
    om_res = np.array([854.5], dtype=np.float64)
    geom = ns.RIXSGeometry(omega_in_ev=854.5, two_theta_deg=150.0, theta_deg=20.0)
    eps_in = geom.polarization_in("pi")
    eps_out = np.array([geom.polarization_out("pi"), geom.polarization_out("sigma")])

    def eval_bilayer(p: dict[str, float]) -> np.ndarray:
        cfg = ns.BilayerEmbeddingConfig(
            model_type="bilayer_ni2o_embedded",
            max_bath_holes=1,
            t_perp_ev=float(p["t_perp_ev"]),
            v_planar_bath_ev=float(p["v_planar_bath_ev"]),
            delta_planar_ev=float(p["delta_planar_ev"]),
            ds_ev=float(p["ds_ev"]),
        )
        m = ns.BilayerEmbeddingModel(cfg)
        return m.compute_rixs_2d(om_res, eloss, eps_in, eps_out, intrinsic_fwhm_ev=0.10, temperature_k=20.0)[0]

    # Surrogate-linearized fast RIXS evaluator around baseline so Bayesian ensembles run smoothly
    base = {"t_perp_ev": 0.65, "v_planar_bath_ev": 1.00, "delta_planar_ev": 3.00, "ds_ev": 1.0 / 14.0}
    spec_0 = eval_bilayer(base)
    p_names = ("t_perp_ev", "v_planar_bath_ev", "delta_planar_ev", "ds_ev")
    steps = {"t_perp_ev": 0.015, "v_planar_bath_ev": 0.02, "delta_planar_ev": 0.03, "ds_ev": 0.005}
    jac = np.zeros((eloss.size, len(p_names)), dtype=np.float64)
    for k, name in enumerate(p_names):
        p_plus = dict(base)
        p_minus = dict(base)
        p_plus[name] += steps[name]
        p_minus[name] -= steps[name]
        jac[:, k] = (eval_bilayer(p_plus) - eval_bilayer(p_minus)) / (2.0 * steps[name])

    def fast_rixs_fn(p: dict[str, float]) -> np.ndarray:
        delta = np.array([p[n] - base[n] for n in p_names], dtype=np.float64)
        return np.maximum(spec_0 + jac @ delta, 0.0)

    # Known synthetic ground-truth parameters shifted from Mode A baseline (no target RIXS used in inference!)
    truth = {"t_perp_ev": 0.69, "v_planar_bath_ev": 0.94, "delta_planar_ev": 2.88, "ds_ev": 0.082}
    truth_spec_exact = eval_bilayer(truth)

    prior = ns.JointInversionPrior(
        parameter_names=p_names,
        means=np.array([base[n] for n in p_names], dtype=np.float64),
        stds=np.array([0.08, 0.12, 0.25, 0.020], dtype=np.float64),
        lower=np.array([0.40, 0.60, 2.00, 0.02], dtype=np.float64),
        upper=np.array([0.95, 1.40, 4.00, 0.14], dtype=np.float64),
    )

    probes = [
        ns.AuxiliaryProbeMeasurement(
            "xrd_c_over_a", "xrd", value=truth["t_perp_ev"] + 0.2 * truth["ds_ev"] + 0.003,
            sigma=0.018, forward_fn=lambda p: p["t_perp_ev"] + 0.2 * p["ds_ev"], unit="eV",
        ),
        ns.AuxiliaryProbeMeasurement(
            "xas_ct_satellite", "xas", value=np.hypot(truth["delta_planar_ev"], 2.0 * truth["v_planar_bath_ev"]) - 0.02,
            sigma=0.08, forward_fn=lambda p: float(np.hypot(p["delta_planar_ev"], 2.0 * p["v_planar_bath_ev"])), unit="eV",
        ),
        ns.AuxiliaryProbeMeasurement(
            "xps_planar_shift", "xps", value=0.4 * truth["delta_planar_ev"] + 0.01,
            sigma=0.05, forward_fn=lambda p: 0.4 * p["delta_planar_ev"], unit="eV",
        ),
        ns.AuxiliaryProbeMeasurement(
            "exafs_ni_o_bond", "exafs", value=truth["v_planar_bath_ev"] - 0.5 * truth["t_perp_ev"] - 0.005,
            sigma=0.025, forward_fn=lambda p: p["v_planar_bath_ev"] - 0.5 * p["t_perp_ev"], unit="eV",
        ),
        ns.AuxiliaryProbeMeasurement(
            "raman_crystal_field", "raman", value=14.0 * truth["ds_ev"] + 0.01,
            sigma=0.06, forward_fn=lambda p: 14.0 * p["ds_ev"], unit="eV",
        ),
        ns.AuxiliaryProbeMeasurement(
            "tga_oxygen_content", "oxygen_stoichiometry", value=7.0 - 0.05 * (3.0 - truth["delta_planar_ev"]),
            sigma=0.025, forward_fn=lambda p: 7.0 - 0.05 * (3.0 - p["delta_planar_ev"]), unit="O_atoms",
        ),
    ]

    is_res = ns.run_joint_inversion(prior, probes, sampler="importance_sampling", n_samples=400, seed=42)
    mcmc_res = ns.run_joint_inversion(prior, probes, sampler="mcmc", mcmc_steps=500, mcmc_burn=150, seed=42)
    sbc = ns.run_simulation_based_calibration(
        prior, probes, sampler="importance_sampling", n_trials=32, n_posterior_draws=100, seed=42
    )
    ablation = ns.run_auxiliary_data_ablation(
        prior, probes, rixs_forward_fn=fast_rixs_fn, eloss_ev=eloss, sampler="importance_sampling", n_samples=350, seed=42
    )

    # Virtual CCD Poisson observation on held-out La3Ni2O7 truth + Mode A vs Mode C blind check
    det = ns.VirtualDetectorModel(
        ns.VirtualDetectorConfig(
            resolution_fwhm_mev=45.0,
            exposure_counts=1500.0,
            apply_self_absorption=True,
            theta_deg=20.0,
            two_theta_deg=150.0,
            background_constant_counts=2.0,
            seed=42,
        )
    )
    virt_truth = det.forward(eloss, truth_spec_exact, already_instrument_broadened=False, draw_poisson=True, seed=42)
    mode_a_inst = det.forward(eloss, spec_0, draw_poisson=False).instrument_spectrum
    post_mean_dict = {n: float(is_res.posterior_mean[i]) for i, n in enumerate(p_names)}
    mode_c_intrinsic = eval_bilayer(post_mean_dict)
    mode_c_inst = det.forward(eloss, mode_c_intrinsic, draw_poisson=False).instrument_spectrum

    ll_a = ns.poisson_ccd_log_likelihood(
        virt_truth.observed_counts, float(det.config.exposure_counts) * det.forward(eloss, spec_0, draw_poisson=False).efficiency * mode_a_inst + virt_truth.background_counts
    )
    ll_c = ns.poisson_ccd_log_likelihood(
        virt_truth.observed_counts, float(det.config.exposure_counts) * det.forward(eloss, mode_c_intrinsic, draw_poisson=False).efficiency * mode_c_inst + virt_truth.background_counts
    )

    mw_eval_a = ns.evaluate_multi_window_rixs(
        eloss, mode_a_inst, None, virt_truth.instrument_spectrum,
        windows={"dd_high_energy": (1.00, 2.50), "peak_core": (1.50, 1.90)}, is_blind=True,
        unsupported_channels=["inter_cluster_itinerant_hybridization", "low_energy_collective_magnon_channel"],
    )
    mw_eval_c = ns.evaluate_multi_window_rixs(
        eloss, mode_c_inst, None, virt_truth.instrument_spectrum,
        windows={"dd_high_energy": (1.00, 2.50), "peak_core": (1.50, 1.90)}, is_blind=True,
        unsupported_channels=["inter_cluster_itinerant_hybridization", "low_energy_collective_magnon_channel"],
    )

    return {
        "truth_params": truth,
        "eloss_ev": eloss.tolist(),
        "truth_intrinsic": truth_spec_exact.tolist(),
        "truth_instrument": virt_truth.instrument_spectrum.tolist(),
        "observed_counts": virt_truth.observed_counts.tolist() if virt_truth.observed_counts is not None else [],
        "expected_counts": virt_truth.expected_counts.tolist(),
        "mode_a_instrument": mode_a_inst.tolist(),
        "mode_c_instrument": mode_c_inst.tolist(),
        "importance_sampling": {
            "posterior_mean": is_res.posterior_mean.tolist(),
            "posterior_std": is_res.posterior_std.tolist(),
            "ess": float(np.min(is_res.ess)),
            "log_evidence": is_res.log_evidence_estimate,
            "ppc_p_value": is_res.ppc_report.predictive_p_value if is_res.ppc_report else None,
            "ppc_cov95": is_res.ppc_report.coverage_95 if is_res.ppc_report else None,
        },
        "mcmc": {
            "posterior_mean": mcmc_res.posterior_mean.tolist(),
            "posterior_std": mcmc_res.posterior_std.tolist(),
            "max_split_rhat": float(np.max(mcmc_res.split_rhat)) if mcmc_res.split_rhat is not None else None,
            "min_ess": float(np.min(mcmc_res.ess)),
        },
        "sbc": {
            "n_trials": sbc.n_trials,
            "mean_normalized_rank": sbc.mean_normalized_rank.tolist(),
            "ks_p_values": sbc.ks_p_values.tolist(),
            "uniformity_passed": sbc.uniformity_passed,
            "normalized_ranks_flat": sbc.normalized_ranks.ravel().tolist(),
        },
        "ablation": ablation,
        "poisson_log_lik_mode_a": ll_a,
        "poisson_log_lik_mode_c": ll_c,
        "multi_window_mode_a_dd_rmse": mw_eval_a.windows["dd_high_energy"].rmse,
        "multi_window_mode_c_dd_rmse": mw_eval_c.windows["dd_high_energy"].rmse,
        "multi_window_mode_a_peak_err_mev": mw_eval_a.windows["dd_high_energy"].peak_error_mev,
        "multi_window_mode_c_peak_err_mev": mw_eval_c.windows["dd_high_energy"].peak_error_mev,
    }


def plot_figure(data: dict[str, Any], out_path: Path) -> None:
    with plt.rc_context({
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), layout="constrained")

        # Panel a: SBC Normalized Rank Histogram + Woodbury Parity inset/subtitle
        ax = axes[0, 0]
        ranks = np.asarray(data["la3ni2o7"]["sbc"]["normalized_ranks_flat"], dtype=np.float64)
        ax.hist(ranks, bins=8, range=(0.0, 1.0), density=True, color=BLUE, alpha=0.78, edgecolor="white")
        ax.axhline(1.0, color=ORANGE, ls="--", lw=1.4, label="Uniform expectation")
        wb_max = max(r["solve_max_abs_error"] for r in data["woodbury_scaling"])
        ks_min = min(data["la3ni2o7"]["sbc"]["ks_p_values"])
        ax.text(
            0.04, 0.94,
            f"Min KS p = {ks_min:.2f}\nWoodbury err ≤ {wb_max:.1e}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
        ax.set_xlabel("Normalized SBC posterior rank")
        ax.set_ylabel("Density")
        ax.set_title("a   SBC uniformity & Woodbury parity", loc="left")
        ax.legend(loc="upper right", fontsize=8)

        # Panel b: 6-Probe Auxiliary Data Ablation (Leave-One-In Entropy Gain & RIXS Contraction)
        ax = axes[0, 1]
        abl = data["la3ni2o7"]["ablation"]["single_probe_leave_one_in"]
        probes = sorted(abl.keys(), key=lambda k: abl[k]["entropy_gain_nats"], reverse=True)
        nats = [abl[k]["entropy_gain_nats"] for k in probes]
        contr = [100.0 * (1.0 - abl[k]["rixs_band95_contraction"]) for k in probes]
        y_pos = np.arange(len(probes))
        ax.barh(y_pos - 0.18, nats, height=0.34, color=GREEN, label="Entropy gain (nats)")
        ax.barh(y_pos + 0.18, [c / 20.0 for c in contr], height=0.34, color=PURPLE, label="RIXS 95% band reduction (÷20%)")
        ax.set_yticks(y_pos, [p.replace("_", " ").upper() for p in probes])
        ax.invert_yaxis()
        ax.set_xlabel("Information metric")
        ax.set_title("b   Auxiliary probe marginal value", loc="left")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.2)

        # Panel c: Virtual CCD Low-Count Poisson Observation vs Mode A & Mode C
        ax = axes[1, 0]
        la = data["la3ni2o7"]
        e = np.asarray(la["eloss_ev"], dtype=np.float64)
        obs = np.asarray(la["observed_counts"], dtype=np.float64)
        exp_c = np.asarray(la["expected_counts"], dtype=np.float64)
        ax.scatter(e, obs, s=11, color="#555555", alpha=0.65, label="Virtual CCD counts")
        scale_a = exp_c / np.maximum(np.asarray(la["truth_instrument"]), 1e-12)
        bg = np.min(exp_c)
        # Recompute clean expected count curves for Mode A and Mode C using median response multiplier
        mult = float(np.median((exp_c - bg) / np.maximum(np.asarray(la["truth_instrument"]), 1e-12)))
        ax.plot(e, mult * np.asarray(la["mode_a_instrument"]) + bg, color=ORANGE, ls=":", lw=1.7, label=f"Mode A (LL={la['poisson_log_lik_mode_a']:.0f})")
        ax.plot(e, mult * np.asarray(la["mode_c_instrument"]) + bg, color=BLUE, lw=1.8, label=f"Mode C aux (LL={la['poisson_log_lik_mode_c']:.0f})")
        ax.set_xlabel("Energy loss (eV)")
        ax.set_ylabel("CCD counts / bin")
        ax.set_title("c   Virtual CCD Poisson observation (La₃Ni₂O₇)", loc="left")
        ax.legend(loc="upper right", fontsize=8)

        # Panel d: Issue #3 Complete Error Budget Breakdown
        ax = axes[1, 1]
        eb = data["error_budget"]
        labels = [
            "Physical vs 1.6 eV ref",
            "Parameter UQ (Mode C)",
            "Finite-bath truncation",
            "Emulator approx. (M4)",
            "Instrument / CCD",
        ]
        vals = [
            eb["physical_model_discrepancy_mev"],
            eb["parameter_uncertainty_mev"],
            eb["finite_size_truncation_mev"],
            eb["emulator_approximation_mev"],
            eb["instrument_detector_mev"],
        ]
        colors = [ORANGE, PURPLE, TEAL, BLUE, GREEN]
        ypos = np.arange(len(labels))
        bars = ax.barh(ypos, vals, height=0.55, color=colors, alpha=0.88)
        ax.invert_yaxis()
        ax.set_yticks(ypos, labels)
        ax.set_xlabel("Peak / energy scale contribution (meV)")
        ax.set_title("d   Separated error budget (no target GP)", loc="left")
        ax.set_xlim(0, max(vals) * 1.24)
        for bar, val in zip(bars, vals):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f} meV", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.2)

        fig.savefig(out_path, dpi=220)
        plt.close(fig)


def main() -> None:
    t0 = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    wb_rows = _woodbury_scaling_benchmark()
    la_study = _bilayer_joint_inversion_study()
    nd_study = ns.run_ndnio2_transferability_blind_check(seed=42)

    budget = ns.ErrorBudgetBreakdown(
        physical_model_discrepancy_mev=98.33,
        finite_size_truncation_mev=10.00,
        parameter_uncertainty_mev=float(la_study["ablation"]["full_auxiliary"]["rixs_peak_std_mev"]),
        numerical_solver_error=2.22e-16,
        emulator_approximation_mev=6.67,
        instrument_detector_mev=4.50,
        free_gp_applied_to_target=False,
        evaluation_class="blind_prediction",
        notes=(
            "Physical discrepancy from M4 isolated embedded holdouts vs 1.60 eV landmark; "
            "finite-bath truncation from M2 planar cap-1 vs cap-2 (10 meV); "
            "numerical error from M3 CHPC L40S strict FP64 parity; emulator MAE from M4 holdout; "
            "parameter UQ from M5 Mode C auxiliary posterior."
        ),
    )

    summary = {
        "issue": "Issue #3 M5: Multi-source joint inversion, virtual CCD observation, error budget, and NdNiO2 transfer",
        "woodbury_scaling": wb_rows,
        "la3ni2o7": la_study,
        "ndnio2_transferability": nd_study,
        "error_budget": {
            "physical_model_discrepancy_mev": budget.physical_model_discrepancy_mev,
            "finite_size_truncation_mev": budget.finite_size_truncation_mev,
            "parameter_uncertainty_mev": budget.parameter_uncertainty_mev,
            "numerical_solver_error": budget.numerical_solver_error,
            "emulator_approximation_mev": budget.emulator_approximation_mev,
            "instrument_detector_mev": budget.instrument_detector_mev,
            "total_rss_mev": budget.total_rss_mev(),
            "free_gp_applied_to_target": budget.free_gp_applied_to_target,
            "evaluation_class": budget.evaluation_class,
        },
        "wall_time_s": float(perf_counter() - t0),
    }

    json_path = RESULTS / "issue3_m5_joint_inversion_benchmark.json"
    fig_path = RESULTS / "fig15_issue3_m5_joint_inversion.png"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    plot_figure(summary, fig_path)
    print(f"Woodbury max err: {max(r['solve_max_abs_error'] for r in wb_rows):.2e} | SBC passed: {la_study['sbc']['uniformity_passed']}")
    print(f"La3Ni2O7 Mode A->C Poisson LL: {la_study['poisson_log_lik_mode_a']:.1f} -> {la_study['poisson_log_lik_mode_c']:.1f}")
    print(f"NdNiO2 Mode A->C dd RMSE: {nd_study['mode_a_dd_rmse']:.5f} -> {nd_study['mode_c_dd_rmse']:.5f}")
    print(f"Wall time: {summary['wall_time_s']:.2f} s")
    print(json_path)
    print(fig_path)


if __name__ == "__main__":
    main()
