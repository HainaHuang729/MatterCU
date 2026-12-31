"""Tests for Issue #3 M5: Woodbury GP covariance, virtual CCD, joint inversion, SBC/PPC, and transferability."""

from __future__ import annotations

import numpy as np
import pytest

import mattercu as ns
from mattercu.rixs.prediction_config import ProvenanceViolationError


def test_woodbury_matches_dense_cholesky_and_nuisance_marginalization() -> None:
    rng = np.random.Generator(np.random.Philox(11))
    x = np.linspace(0.0, 3.0, 96)
    diag = rng.uniform(0.02, 0.08, size=96)
    cov = ns.WoodburyCovariance.from_low_rank_gp_kernel(
        x, diag_var=diag, lengthscale=0.45, signal_var=0.05, rank=8, kernel="matern52"
    )
    residual = rng.standard_normal(96) * 0.3
    report = ns.verify_woodbury_against_dense(cov, residual)
    assert report["is_spd"] is True
    assert report["min_eigenvalue"] > 0.0
    assert report["solve_max_abs_error"] < 1e-11
    assert report["logdet_abs_error"] < 1e-11
    assert report["log_likelihood_abs_error"] < 1e-11

    # Analytic marginalization of linear nuisance terms B alpha ~ N(0, W_alpha)
    b_mat = np.column_stack([np.ones(96), x - 1.5])
    w_alpha = np.diag([0.25, 0.04])
    marg = ns.marginalize_linear_nuisance(diag, b_mat, w_alpha)
    dense_ref = np.diag(diag) + b_mat @ w_alpha @ b_mat.T
    np.testing.assert_allclose(marg.dense_matrix(), dense_ref, atol=1e-13)
    rep_m = ns.verify_woodbury_against_dense(marg, residual)
    assert rep_m["log_likelihood_abs_error"] < 1e-11

    with pytest.raises(ValueError, match="positive definite"):
        ns.WoodburyCovariance(diag, b_mat, np.diag([1.0, -0.1]))
    with pytest.raises(ValueError, match="strictly positive"):
        ns.WoodburyCovariance(np.full(96, -0.01), b_mat, w_alpha)


def test_free_gp_masquerade_guard_and_error_budget() -> None:
    with pytest.raises(ns.FreeGPMasqueradeError):
        ns.ErrorBudgetBreakdown(
            physical_model_discrepancy_mev=90.0,
            finite_size_truncation_mev=10.0,
            parameter_uncertainty_mev=15.0,
            numerical_solver_error=1e-13,
            emulator_approximation_mev=6.7,
            instrument_detector_mev=4.0,
            free_gp_applied_to_target=True,
            evaluation_class="blind_prediction",
        )
    with pytest.raises(ns.FreeGPMasqueradeError):
        ns.validate_no_free_gp_masquerade(
            free_gp_applied_to_target=True,
            evaluation_class="reproduction_or_calibration",
            claims_physical_improvement=True,
        )
    budget = ns.ErrorBudgetBreakdown(
        physical_model_discrepancy_mev=90.0,
        finite_size_truncation_mev=10.0,
        parameter_uncertainty_mev=15.0,
        numerical_solver_error=1e-13,
        emulator_approximation_mev=6.7,
        instrument_detector_mev=4.0,
        free_gp_applied_to_target=False,
        evaluation_class="blind_prediction",
    )
    assert budget.total_rss_mev() > 90.0


def test_virtual_detector_double_convolution_guard_and_poisson_likelihood() -> None:
    e = np.linspace(0.0, 3.0, 121)
    intrinsic = np.exp(-0.5 * ((e - 1.65) / 0.04) ** 2)
    det = ns.VirtualDetectorModel(
        ns.VirtualDetectorConfig(
            resolution_fwhm_mev=45.0,
            exposure_counts=2500.0,
            efficiency_slope_per_ev=0.05,
            background_constant_counts=1.5,
            seed=7,
        )
    )
    obs1 = det.forward(e, intrinsic, already_instrument_broadened=False, draw_poisson=True, seed=7)
    obs2 = det.forward(e, intrinsic, already_instrument_broadened=False, draw_poisson=True, seed=7)
    assert obs1.already_instrument_broadened is True
    assert obs1.observed_counts is not None
    np.testing.assert_array_equal(obs1.observed_counts, obs2.observed_counts)
    assert np.all(obs1.observed_counts >= 0)

    # Double convolution guard
    with pytest.raises(ValueError, match="already_instrument_broadened"):
        det.forward(e, obs1.instrument_spectrum, already_instrument_broadened=True)

    # Poisson exact log-likelihood handles zero counts safely and prefers truth over mis-shifted model
    ll_zero = ns.poisson_ccd_log_likelihood(np.array([0, 2, 0]), np.array([0.0, 2.0, 0.5]))
    assert np.isfinite(ll_zero)
    ll_match = ns.poisson_ccd_log_likelihood(obs1.observed_counts, obs1.expected_counts)
    shifted = det.forward(e, np.exp(-0.5 * ((e - 1.95) / 0.04) ** 2), draw_poisson=False)
    ll_miss = ns.poisson_ccd_log_likelihood(obs1.observed_counts, shifted.expected_counts)
    assert ll_match > ll_miss


def test_joint_inversion_samplers_and_antiregression() -> None:
    with pytest.raises(ProvenanceViolationError):
        ns.AuxiliaryProbeMeasurement(
            name="forbidden_rixs",
            probe="rixs",
            value=1.6,
            sigma=0.05,
            forward_fn=lambda p: p["x"],
        )

    prior = ns.JointInversionPrior(
        parameter_names=("alpha", "beta"),
        means=np.array([0.0, 0.0]),
        stds=np.array([1.0, 1.0]),
    )
    probes = [
        ns.AuxiliaryProbeMeasurement("p_xrd", "xrd", value=1.2, sigma=0.15, forward_fn=lambda p: p["alpha"]),
        ns.AuxiliaryProbeMeasurement("p_xas", "xas", value=0.6, sigma=0.20, forward_fn=lambda p: p["beta"] + 0.5 * p["alpha"]),
    ]

    # Exact conjugate normal posterior analytical check:
    # A = [[1, 0], [0.5, 1]], Sig_n = diag(0.15^2, 0.20^2)
    a_mat = np.array([[1.0, 0.0], [0.5, 1.0]])
    prec_post = np.eye(2) + a_mat.T @ np.diag([1.0 / 0.15 ** 2, 1.0 / 0.20 ** 2]) @ a_mat
    cov_post = np.linalg.inv(prec_post)
    mean_post = cov_post @ (a_mat.T @ np.array([1.2 / 0.15 ** 2, 0.6 / 0.20 ** 2]))

    for sampler_name in ("importance_sampling", "hmc", "mcmc", "sbi"):
        res = ns.run_joint_inversion(
            prior,
            probes,
            sampler=sampler_name,
            n_samples=260,
            mcmc_steps=600,
            mcmc_burn=200,
            seed=19,
        )
        np.testing.assert_allclose(res.posterior_mean, mean_post, atol=0.12)
        if res.split_rhat is not None:
            assert np.all(res.split_rhat < 1.15)
        assert np.all(res.ess > 15.0)
        assert res.ppc_report is not None
        assert 0.0 <= res.ppc_report.predictive_p_value <= 1.0
        if sampler_name == "importance_sampling":
            assert res.log_evidence_estimate is not None and np.isfinite(res.log_evidence_estimate)


def test_simulation_based_calibration_and_auxiliary_ablation() -> None:
    prior = ns.JointInversionPrior(
        parameter_names=("theta1", "theta2"),
        means=np.array([1.5, 3.0]),
        stds=np.array([0.2, 0.4]),
    )
    templates = [
        ns.AuxiliaryProbeMeasurement("xrd", "xrd", 1.5, 0.08, lambda p: p["theta1"]),
        ns.AuxiliaryProbeMeasurement("xas", "xas", 3.0, 0.12, lambda p: p["theta2"]),
        ns.AuxiliaryProbeMeasurement("xps", "xps", 1.05, 0.10, lambda p: 0.35 * p["theta2"]),
        ns.AuxiliaryProbeMeasurement("exafs", "exafs", 1.5, 0.15, lambda p: p["theta1"]),
        ns.AuxiliaryProbeMeasurement("raman", "raman", 0.9, 0.12, lambda p: 0.6 * p["theta1"]),
        ns.AuxiliaryProbeMeasurement("ins", "ins", 1.5, 0.14, lambda p: p["theta1"]),
        ns.AuxiliaryProbeMeasurement("oxy", "oxygen_stoichiometry", 6.0, 0.15, lambda p: 2.0 * p["theta2"]),
    ]
    sbc = ns.run_simulation_based_calibration(
        prior, templates[:2], sampler="importance_sampling", n_trials=28, n_posterior_draws=90, seed=42
    )
    assert sbc.uniformity_passed is True
    assert np.all((sbc.mean_normalized_rank > 0.30) & (sbc.mean_normalized_rank < 0.70))

    eloss = np.linspace(0.5, 2.5, 81)
    ablation = ns.run_auxiliary_data_ablation(
        prior,
        templates,
        rixs_forward_fn=lambda p: np.exp(-0.5 * ((eloss - p["theta1"]) / 0.12) ** 2) + 0.4 * np.exp(-0.5 * ((eloss - 0.55 * p["theta2"]) / 0.14) ** 2),
        eloss_ev=eloss,
        seed=42,
    )
    assert ablation["full_auxiliary"]["total_entropy_gain_nats"] > 1.0
    assert ablation["full_auxiliary"]["rixs_band95_contraction"] < 0.75
    assert set(ablation["single_probe_leave_one_in"]) == set(ns.VALID_AUXILIARY_PROBES)


def test_multi_window_evaluation_and_ndnio2_transferability() -> None:
    e = np.linspace(0.05, 2.50, 99)
    # Strong elastic/low-E feature identical, weak high-E feature displaced by 100 meV
    ref = 5.0 * np.exp(-0.5 * ((e - 0.15) / 0.04) ** 2) + 0.5 * np.exp(-0.5 * ((e - 1.60) / 0.08) ** 2)
    pred = 5.0 * np.exp(-0.5 * ((e - 0.15) / 0.04) ** 2) + 0.5 * np.exp(-0.5 * ((e - 1.70) / 0.08) ** 2)
    ev = ns.evaluate_multi_window_rixs(
        e, pred, np.full_like(e, 0.05), ref, unsupported_channels=["phonon_channel"]
    )
    assert ev.windows["full_spectrum"].cosine_similarity > 0.99
    # Per-window evaluation exposes the 100 meV high-E peak offset despite high global similarity
    assert ev.windows["dd_high_energy"].peak_error_mev == pytest.approx(100.0, abs=30.0)
    assert ev.unsupported_channels == ["phonon_channel"]

    nd = ns.run_ndnio2_transferability_blind_check(seed=42)
    assert nd["material"] == "NdNiO2"
    assert nd["mode_c_dd_rmse"] < nd["mode_a_dd_rmse"]
    assert nd["mode_c_poisson_log_lik"] > nd["mode_a_poisson_log_lik"]
    assert len(nd["unsupported_channels"]) >= 1
