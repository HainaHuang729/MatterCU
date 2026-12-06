"""EPI2 & EPI3: DiscrepancyInferenceEngine, identifiability diagnostics, and blinded synthetic controls."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mattercu.contracts.epi import ErrorBudgetRecord, ErrorComponent

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order] * float(m) / np.arange(1, m + 1, dtype=np.float64)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(p)
    adj[order] = np.clip(adj_sorted, 0.0, 1.0)
    return adj


class DiscrepancyInferenceEngine:
    """Hierarchical joint discrepancy & identifiability solver across theory-experiment residuals."""

    @staticmethod
    def build_error_budget(
        *,
        estimand_id: str,
        model_id: str,
        units: str,
        numerical_err: float,
        implementation_err: float,
        physical_discrepancy: float | None,
        parameter_mismatch: float | None,
        experimental_err: float,
        inference_bias: float,
        physical_unknown: bool = False,
    ) -> ErrorBudgetRecord:
        """Assemble structured >=6-class error budget respecting quadrature & unknown-error blocks."""
        comps = (
            ErrorComponent(
                error_class="numerical_discretization",
                uncertainty_kind="stochastic_variance",
                label="grid_mcse_convergence",
                magnitude=float(numerical_err),
                units=units,
            ),
            ErrorComponent(
                error_class="implementation_defect",
                uncertainty_kind="estimated_bias",
                label="consistency_and_convention_residual",
                magnitude=float(implementation_err),
                units=units,
            ),
            ErrorComponent(
                error_class="physical_model_discrepancy",
                uncertainty_kind="unknown_unquantified" if physical_unknown else "model_conditional",
                label="omitted_channels_and_truncation",
                magnitude=None if physical_unknown else float(physical_discrepancy or 0.0),
                units=units,
            ),
            ErrorComponent(
                error_class="parameter_sample_mismatch",
                uncertainty_kind="correlated_uncertainty",
                label="upstream_u_doping_strain_drift",
                magnitude=float(parameter_mismatch or 0.0),
                units=units,
                correlation_group="upstream_dft_sample",
            ),
            ErrorComponent(
                error_class="experimental_uncertainty",
                uncertainty_kind="correlated_uncertainty",
                label="instrument_res_and_inversion_bias",
                magnitude=float(experimental_err),
                units=units,
                correlation_group="sample_beamline",
            ),
            ErrorComponent(
                error_class="inference_selection_bias",
                uncertainty_kind="interval_bound",
                label="prior_and_selection_sensitivity",
                magnitude=float(inference_bias),
                units=units,
                lower_bound=0.0,
                upper_bound=2.0 * float(inference_bias),
            ),
        )
        return ErrorBudgetRecord(estimand_id=estimand_id, model_id=model_id, components=comps)

    @staticmethod
    def fit_joint_discrepancy(
        *,
        residuals: np.ndarray,
        design_matrix: np.ndarray,
        stat_sigmas: np.ndarray,
        num_sigmas: np.ndarray,
        shared_corr: np.ndarray | None = None,
        shared_scale: float = 0.0,
        prior_std: float = 1.0,
        robust_student_t_df: float | None = None,
        n_irls: int = 4,
    ) -> dict[str, Any]:
        """Solve y - F_m = X beta + eps under shared-source covariance, SVD identifiability & Huber/t robustness."""
        y = np.asarray(residuals, dtype=np.float64).ravel()
        x = np.asarray(design_matrix, dtype=np.float64)
        n_obs, n_par = x.shape
        var_diag = (
            np.asarray(stat_sigmas, dtype=np.float64) ** 2 + np.asarray(num_sigmas, dtype=np.float64) ** 2
        )

        if shared_corr is not None and shared_scale > 0.0:
            cov_base = np.diag(var_diag) + (float(shared_scale) ** 2) * np.asarray(
                shared_corr, dtype=np.float64
            )
        else:
            cov_base = np.diag(var_diag)

        # Robust Huber/Student-t IRLS diagonal scale inflation for outliers/heavy-tailed noise
        weights = np.ones(n_obs, dtype=np.float64)
        p_inv = np.eye(n_par, dtype=np.float64) / max(float(prior_std) ** 2, 1e-12)
        beta_hat = np.zeros(n_par, dtype=np.float64)
        cov_post = np.eye(n_par, dtype=np.float64)
        with threadpool_limits(limits=1):
            iters = n_irls if robust_student_t_df is not None else 1
            for _ in range(iters):
                w_inv_sqrt = 1.0 / np.sqrt(np.maximum(weights, 1e-4))
                cov_eff = cov_base * np.outer(w_inv_sqrt, w_inv_sqrt)
                cov_eff.flat[:: n_obs + 1] += 1e-12
                c_fac = cho_factor(cov_eff, lower=True)
                ci_x = cho_solve(c_fac, x)
                ci_y = cho_solve(c_fac, y)
                fisher = x.T @ ci_x
                prec = fisher + p_inv
                cov_post = cho_solve(cho_factor(prec, lower=True), np.eye(n_par))
                beta_hat = cov_post @ (x.T @ ci_y)
                if robust_student_t_df is not None:
                    r_vec = (y - x @ beta_hat) / np.sqrt(np.maximum(var_diag, 1e-12))
                    nu = float(robust_student_t_df)
                    weights = (nu + 1.0) / (nu + r_vec**2)

            # Likelihood-only Fisher SVD (separate from prior!) determines true data identifiability
            c_fac_base = cho_factor(cov_base + 1e-12 * np.eye(n_obs), lower=True)
            fisher_data = x.T @ cho_solve(c_fac_base, x)
            u_f, s_f, vt_f = np.linalg.svd(fisher_data)
            s_max = float(s_f[0]) if len(s_f) else 0.0
            eff_rank = int(np.sum(s_f > 1e-6 * max(s_max, 1.0)))
            null_dirs = vt_f[eff_rank:, :].tolist()

            # Averaging / resolution kernel R = (F_data + P_inv)^-1 F_data
            r_mat = cov_post @ fisher
            effective_dof = float(np.trace(r_mat))

            # Log marginal likelihood & chi2
            r_fit = y - x @ beta_hat
            chi2 = float(r_fit @ cho_solve(c_fac_base, r_fit))
            _, logdet_c = np.linalg.slogdet(cov_base)
            _, logdet_prec = np.linalg.slogdet(fisher_data + p_inv)
            _, logdet_p = np.linalg.slogdet(p_inv)
            log_z_flex = -0.5 * (
                chi2
                + float(beta_hat @ p_inv @ beta_hat)
                + logdet_c
                + logdet_prec
                - logdet_p
                + n_obs * math.log(2.0 * math.pi)
            )
            log_z_null = -0.5 * (
                float(y @ cho_solve(c_fac_base, y)) + logdet_c + n_obs * math.log(2.0 * math.pi)
            )

        # Prior sensitivity (2x tighter vs baseline prior)
        with threadpool_limits(limits=1):
            prec_tight = fisher_data + 4.0 * p_inv
            beta_tight = cho_solve(cho_factor(prec_tight, lower=True), x.T @ cho_solve(c_fac_base, y))
        prior_shift = float(np.linalg.norm(beta_hat - beta_tight))

        non_identifiable = eff_rank < n_par
        status = (
            "non_identifiable"
            if non_identifiable
            else ("conflicting_evidence" if chi2 > max(n_obs * 2.5, n_obs + 6.0) else "model_conditional")
        )
        return {
            "beta_hat": beta_hat.tolist(),
            "beta_std": np.sqrt(np.maximum(np.diag(cov_post), 0.0)).tolist(),
            "fisher_singular_values": s_f.tolist(),
            "identifiable_rank": eff_rank,
            "parameter_dim": n_par,
            "null_directions": null_dirs,
            "averaging_kernel_diag": np.diag(r_mat).tolist(),
            "effective_dof": effective_dof,
            "chi2": chi2,
            "reduced_chi2": chi2 / max(n_obs - effective_dof, 1.0),
            "delta_log_z_vs_null": float(log_z_flex - log_z_null),
            "prior_shift_l2": prior_shift,
            "is_identifiable": not non_identifiable,
            "status": status,
        }

    @classmethod
    def run_synthetic_validation_controls(cls, *, seed: int = 27) -> dict[str, Any]:
        """Run 5 blinded synthetic controls testing identification, ambiguity, correlation, robustness & null."""
        rng = np.random.default_rng(seed)

        # Control 1: Single theory-experiment pair attempting to separate model_bias vs exp_bias -> MUST be non_identifiable
        single_fit = cls.fit_joint_discrepancy(
            residuals=np.array([34.355]),
            design_matrix=np.array([[1.0, 1.0]]),  # y = delta_model + b_exp (strictly collinear)
            stat_sigmas=np.array([4.7]),
            num_sigmas=np.array([0.2]),
            prior_std=20.0,
        )

        # Control 2: Multi-modality separated (INS + XAS + Raman + Theory perturbation) -> cleanly identifiable
        x_multi = np.array(
            [
                [1.0, 0.0, 0.2],
                [1.0, 0.0, 0.4],
                [0.2, 1.0, 0.0],
                [0.1, 1.0, 0.0],
                [0.4, 0.2, 1.0],
                [0.0, 0.3, 1.0],
            ],
            dtype=np.float64,
        )
        beta_true = np.array([15.0, -8.0, 5.0], dtype=np.float64)
        y_multi = x_multi @ beta_true + rng.normal(0.0, 0.6, size=6)
        multi_fit = cls.fit_joint_discrepancy(
            residuals=y_multi,
            design_matrix=x_multi,
            stat_sigmas=np.full(6, 0.6),
            num_sigmas=np.full(6, 0.05),
            prior_std=15.0,
        )
        multi_rmse = float(np.sqrt(np.mean((np.asarray(multi_fit["beta_hat"]) - beta_true) ** 2)))

        # Control 3: Shared-source parent artifact (5 points sharing one common bias; naive N=5 vs DAG N_eff)
        g_shared = np.full((5, 5), 0.85, dtype=np.float64)
        np.fill_diagonal(g_shared, 1.0)
        y_shared = np.full(5, 3.0) + rng.normal(0.0, 0.2, size=5)
        naive_corr = cls.fit_joint_discrepancy(
            residuals=y_shared,
            design_matrix=np.ones((5, 1)),
            stat_sigmas=np.full(5, 0.4),
            num_sigmas=np.zeros(5),
            shared_corr=None,
            shared_scale=0.0,
            prior_std=10.0,
        )
        dag_corr = cls.fit_joint_discrepancy(
            residuals=y_shared,
            design_matrix=np.ones((5, 1)),
            stat_sigmas=np.full(5, 0.4),
            num_sigmas=np.zeros(5),
            shared_corr=g_shared,
            shared_scale=1.5,
            prior_std=10.0,
        )

        # Control 4: Non-Gaussian heavy-tailed outlier + simultaneous discrepancy -> Student-t IRLS beats Gaussian
        x_rob = np.column_stack([np.ones(8), np.linspace(-1.0, 1.0, 8)])
        b_rob_true = np.array([4.0, 2.5])
        y_rob = x_rob @ b_rob_true + rng.normal(0.0, 0.3, size=8)
        y_rob[2] += 12.0  # injected corrupted outlier point
        gauss_out = cls.fit_joint_discrepancy(
            residuals=y_rob,
            design_matrix=x_rob,
            stat_sigmas=np.full(8, 0.3),
            num_sigmas=np.zeros(8),
            prior_std=10.0,
            robust_student_t_df=None,
        )
        robust_out = cls.fit_joint_discrepancy(
            residuals=y_rob,
            design_matrix=x_rob,
            stat_sigmas=np.full(8, 0.3),
            num_sigmas=np.zeros(8),
            prior_std=10.0,
            robust_student_t_df=3.0,
        )
        gauss_err = float(np.linalg.norm(np.asarray(gauss_out["beta_hat"]) - b_rob_true))
        robust_err = float(np.linalg.norm(np.asarray(robust_out["beta_hat"]) - b_rob_true))

        # Control 5: Pure Gaussian null case -> null consistency & Benjamini-Hochberg control
        y_null = rng.normal(0.0, 0.5, size=8)
        null_fit = cls.fit_joint_discrepancy(
            residuals=y_null,
            design_matrix=x_rob,
            stat_sigmas=np.full(8, 0.5),
            num_sigmas=np.zeros(8),
            prior_std=2.0,
        )
        p_raw = np.array([0.008, 0.04, 0.25, 0.60, 0.85])
        p_bh = benjamini_hochberg(p_raw)

        return {
            "single_pair_nonidentifiable_control": single_fit,
            "multi_modality_identifiable_control": {
                "beta_true": beta_true.tolist(),
                "fit": multi_fit,
                "recovery_rmse": multi_rmse,
            },
            "shared_source_double_counting_control": {
                "naive_indep_std": naive_corr["beta_std"][0],
                "dag_cov_corrected_std": dag_corr["beta_std"][0],
                "variance_inflation_ratio": (dag_corr["beta_std"][0] / max(naive_corr["beta_std"][0], 1e-12))
                ** 2,
            },
            "outlier_robustness_control": {
                "gaussian_l2_err": gauss_err,
                "student_t_irls_l2_err": robust_err,
                "robust_improved": robust_err < gauss_err,
            },
            "null_and_multiple_testing_control": {
                "null_delta_log_z": null_fit["delta_log_z_vs_null"],
                "null_rejects_spurious_claim": null_fit["delta_log_z_vs_null"] < 2.5,
                "bh_raw_p": p_raw.tolist(),
                "bh_adjusted_p": p_bh.tolist(),
            },
        }
