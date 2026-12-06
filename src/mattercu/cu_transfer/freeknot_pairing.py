"""M2 FreeKnotPairing: Clean-room GP-regularized free-knot vertex inference, LOPO, evidence & null calibration."""

from __future__ import annotations

from hashlib import sha256
import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mattercu.contracts.cu_transfer import FreeKnotVertexReport

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def _counter_normal(seed: int, n_rows: int, n_cols: int) -> np.ndarray:
    """Deterministic coordinate-indexed Box-Muller normals using SHA-256 counter hash (ICU pattern)."""
    total = n_rows * n_cols
    pairs = (total + 1) // 2
    vals = np.empty(2 * pairs, dtype=np.float64)
    for k in range(pairs):
        digest = sha256(f"{seed}:{k}".encode()).digest()
        u1_int = int.from_bytes(digest[:8], "big")
        u2_int = int.from_bytes(digest[8:16], "big")
        u1 = max((u1_int + 0.5) / (2.0**64), 1e-12)
        u2 = (u2_int + 0.5) / (2.0**64)
        r = math.sqrt(-2.0 * math.log(u1))
        ang = 2.0 * math.pi * u2
        vals[2 * k] = r * math.cos(ang)
        vals[2 * k + 1] = r * math.sin(ang)
    return vals[:total].reshape(n_rows, n_cols)


class FreeKnotPairing:
    """Clean-room Bayesian free-knot vertex reconstruction & identifiability solver across normal-state probes."""

    KNOT_LABELS: tuple[str, ...] = (
        "spin_knot_q0_0",
        "spin_knot_qpi_0",
        "spin_knot_qpi2_pi2",
        "spin_knot_qpi_pi",
        "charge_knot_q0",
        "phonon_b1g_knot",
    )
    PROBE_BLOCKS: dict[str, slice] = {
        "RIXS_magnon": slice(0, 4),
        "INS_spin_res": slice(4, 7),
        "ARPES_vf_renorm": slice(7, 10),
        "Raman_phonon": slice(10, 12),
    }

    @classmethod
    def forward_operator(cls) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build multi-probe resolution-convolved Jacobian J, nuisance design L, and noise variance sigma^2."""
        # 12 total normal-state channels across 4 probes (strictly distinct from chi or full vertex!)
        # Rows [0..3]: RIXS magnon dispersion energies at 4 Q points (sensitive to spin_knots + small charge leakage)
        # Rows [4..6]: INS spin resonance weights (sensitive to (pi,pi) and (pi,0) spin knots)
        # Rows [7..9]: ARPES Fermi velocity renormalization (sensitive to integrated spin + phonon knots)
        # Rows [10..11]: Raman B1g/A1g phonon linewidth/shift (sensitive mainly to phonon + charge knots; weakly constrains (0,0) spin)
        j_mat = np.array(
            [
                [0.45, 0.25, 0.10, 0.05, 0.04, 0.00],  # RIXS Q1
                [0.12, 0.52, 0.22, 0.08, 0.05, 0.01],  # RIXS Q2
                [0.05, 0.18, 0.50, 0.28, 0.03, 0.01],  # RIXS Q3
                [0.03, 0.10, 0.24, 0.58, 0.02, 0.00],  # RIXS Q4 (near AF zone boundary)
                [0.04, 0.30, 0.15, 0.72, 0.01, 0.00],  # INS AF1
                [0.02, 0.18, 0.32, 0.65, 0.01, 0.00],  # INS AF2
                [0.01, 0.10, 0.45, 0.42, 0.02, 0.00],  # INS AF3
                [0.20, 0.25, 0.22, 0.24, 0.08, 0.35],  # ARPES nodal v_F
                [0.10, 0.35, 0.20, 0.40, 0.10, 0.22],  # ARPES antinodal v_F
                [0.15, 0.22, 0.28, 0.32, 0.15, 0.18],  # ARPES zone edge
                [0.02, 0.03, 0.02, 0.02, 0.22, 0.68],  # Raman B1g phonon
                [0.01, 0.02, 0.02, 0.01, 0.38, 0.52],  # Raman A1g phonon
            ],
            dtype=np.float64,
        )
        # Shared probe nuisance design L (4 per-probe amplitude/background calibration offsets)
        l_nuis = np.zeros((12, 4), dtype=np.float64)
        for p_idx, (_, sl) in enumerate(cls.PROBE_BLOCKS.items()):
            l_nuis[sl, p_idx] = 0.35

        # Observation + model-discrepancy noise std per channel
        sigmas = np.array(
            [0.030, 0.030, 0.035, 0.035, 0.028, 0.028, 0.032, 0.025, 0.028, 0.030, 0.032, 0.035],
            dtype=np.float64,
        )
        return j_mat, l_nuis, sigmas

    @staticmethod
    def prior_covariance(prior_scale: float = 0.40, corr_length: float = 1.4) -> np.ndarray:
        """GP curvature-regularized prior covariance over the 4 ordered spin knots + independent charge/phonon blocks."""
        p_mat = np.zeros((6, 6), dtype=np.float64)
        for i in range(4):
            for j in range(4):
                d = abs(i - j) / float(corr_length)
                # Matern-3/2 smoothness prior across ordered momentum knots
                p_mat[i, j] = (prior_scale**2) * (1.0 + math.sqrt(3.0) * d) * math.exp(-math.sqrt(3.0) * d)
        p_mat[4, 4] = (0.75 * prior_scale) ** 2
        p_mat[5, 5] = (0.85 * prior_scale) ** 2
        p_mat += 1e-6 * np.eye(6)
        return p_mat

    @classmethod
    def marginal_data_covariance(
        cls,
        sigmas: np.ndarray,
        l_nuis: np.ndarray,
        *,
        nuisance_sigma: float = 0.08,
        probe_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Analytical nuisance-marginalized covariance C_marg = D_obs + L Sigma_nuis L^T."""
        d_obs = np.diag(sigmas**2)
        c_full = d_obs + (nuisance_sigma**2) * (l_nuis @ l_nuis.T)
        if probe_mask is None:
            return c_full
        return c_full[np.ix_(probe_mask, probe_mask)]

    @classmethod
    def solve_bayesian(
        cls,
        *,
        case_id: str,
        y_residual: np.ndarray,
        prior_scale: float = 0.40,
        reference_lambda: float = 1.05,
        lambda_sensitivities: np.ndarray | None = None,
        true_theta: np.ndarray | None = None,
        n_null_mocks: int = 60,
        seed: int = 26,
        probe_caveat: str = (
            "Normal-state probes constrain low-momentum and AF spin-knot combinations up to nuisance marginalization; "
            "a positive bosonic weight is NOT a unique decomposition of the full pairing vertex."
        ),
    ) -> FreeKnotVertexReport:
        """Run marginal posterior, averaging kernel, LOPO ablation, Bayesian evidence, & global null calibration."""
        j_all, l_all, sig_all = cls.forward_operator()
        c_marg = cls.marginal_data_covariance(sig_all, l_all)
        p_prior = cls.prior_covariance(prior_scale=prior_scale)
        y_arr = np.asarray(y_residual, dtype=np.float64)

        def fit_subset(mask: np.ndarray | None = None) -> dict[str, Any]:
            if mask is None:
                j, c, y = j_all, c_marg, y_arr
            else:
                j = j_all[mask, :]
                c = c_marg[np.ix_(mask, mask)]
                y = y_arr[mask]

            with threadpool_limits(limits=1):
                c_fac = cho_factor(c, lower=True)
                p_inv = np.linalg.inv(p_prior)
                c_inv_j = cho_solve(c_fac, j)
                c_inv_y = cho_solve(c_fac, y)
                prec_post = p_inv + j.T @ c_inv_j
                prec_post = 0.5 * (prec_post + prec_post.T)
                post_fac = cho_factor(prec_post, lower=True)
                theta_post = cho_solve(post_fac, j.T @ c_inv_y)
                cov_post = cho_solve(post_fac, np.eye(6))
                # Averaging / resolution kernel R = Sigma_post * J^T C^-1 J
                r_kern = cov_post @ (j.T @ c_inv_j)
                eff_rank = float(np.trace(r_kern))
                # Null directions in weighted Fisher J^T C^-1 J
                svals = np.linalg.svd(
                    cho_solve(c_fac, j) * sig_all[mask if mask is not None else slice(None), None],
                    compute_uv=False,
                )
                n_null = int(np.sum(svals < 0.05 * max(float(np.max(svals)), 1e-12)))

                # Exact log marginal likelihood (evidence) for fixed (delta=0) vs flexible (free-knot GP):
                # Fixed: y ~ N(0, C)
                logdet_c = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
                n_obs = len(y)
                log_z_fixed = -0.5 * (float(y @ c_inv_y) + logdet_c + n_obs * math.log(2.0 * math.pi))
                # Flexible: y ~ N(0, C + J P J^T)
                c_flex = c + j @ p_prior @ j.T
                c_flex = 0.5 * (c_flex + c_flex.T)
                cf_fac = cho_factor(c_flex, lower=True)
                logdet_cf = 2.0 * float(np.sum(np.log(np.diag(cf_fac[0]))))
                cf_inv_y = cho_solve(cf_fac, y)
                log_z_flex = -0.5 * (float(y @ cf_inv_y) + logdet_cf + n_obs * math.log(2.0 * math.pi))

            return {
                "theta_post": theta_post,
                "cov_post": cov_post,
                "r_diag": np.diag(r_kern),
                "effective_rank": eff_rank,
                "null_count": n_null,
                "log_z_fixed": log_z_fixed,
                "log_z_flex": log_z_flex,
                "delta_log_z": log_z_flex - log_z_fixed,
            }

        full = fit_subset(None)

        # Leave-one-probe-out (LOPO) ablation
        lopo: dict[str, Any] = {}
        n_ch = len(y_arr)
        for pname, sl in cls.PROBE_BLOCKS.items():
            keep = np.ones(n_ch, dtype=bool)
            keep[sl] = False
            sub = fit_subset(keep)
            lopo[pname] = {
                "effective_rank": float(sub["effective_rank"]),
                "delta_rank_on_drop": float(full["effective_rank"] - sub["effective_rank"]),
                "delta_log_z": float(sub["delta_log_z"]),
            }

        # Global look-elsewhere calibration via N deterministic null draws y ~ N(0, C_marg)
        with threadpool_limits(limits=1):
            chol_c = np.linalg.cholesky(c_marg)
            c_flex_full = 0.5 * (
                (c_marg + j_all @ p_prior @ j_all.T) + (c_marg + j_all @ p_prior @ j_all.T).T
            )
            c_fac = cho_factor(c_marg, lower=True)
            cf_fac = cho_factor(c_flex_full, lower=True)
            logdet_c = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
            logdet_cf = 2.0 * float(np.sum(np.log(np.diag(cf_fac[0]))))

        z_normals = _counter_normal(seed, n_null_mocks, n_ch)
        mock_dlz = np.empty(n_null_mocks, dtype=np.float64)
        for m in range(n_null_mocks):
            ym = chol_c @ z_normals[m]
            quad_c = float(ym @ cho_solve(c_fac, ym))
            quad_f = float(ym @ cho_solve(cf_fac, ym))
            mock_dlz[m] = -0.5 * ((quad_f + logdet_cf) - (quad_c + logdet_c))

        obs_dlz = float(full["delta_log_z"])
        p_global = float((1 + np.sum(mock_dlz >= obs_dlz)) / float(n_null_mocks + 1))

        # Propagate posterior vertex corrections into pairing lambda_pair(T) via PairingAD sensitivity weights
        sens = (
            np.array([0.05, 0.25, 0.30, 0.85, -0.20, 0.15], dtype=np.float64)
            if lambda_sensitivities is None
            else np.asarray(lambda_sensitivities, dtype=np.float64)
        )
        lam_mean = float(reference_lambda + sens @ full["theta_post"])
        lam_std = float(math.sqrt(max(float(sens @ full["cov_post"] @ sens), 0.0)))

        inj_rmse = (
            float(np.sqrt(np.mean((full["theta_post"] - np.asarray(true_theta)) ** 2)))
            if true_theta is not None
            else 0.0
        )

        if obs_dlz > 2.5 and p_global < 0.05 and full["effective_rank"] >= 2.0:
            verdict = "constrained_modification"
        elif full["effective_rank"] < 2.0:
            verdict = "unidentifiable_under_probes"
        else:
            verdict = "null_consistent"

        return FreeKnotVertexReport(
            case_id=case_id,
            reference_vertex_id="bilayer_rpa_reference_with_nuisance_discrepancy",
            num_knots=len(cls.KNOT_LABELS),
            channels_modeled=("spin_fluctuation", "charge", "phonon_b1g", "coulomb_reference"),
            effective_rank=float(full["effective_rank"]),
            averaging_kernel_diag=tuple(float(x) for x in full["r_diag"]),
            null_directions_count=int(full["null_count"]),
            leave_one_probe_out=lopo,
            log_evidence_fixed=float(full["log_z_fixed"]),
            log_evidence_flexible=float(full["log_z_flex"]),
            delta_log_z=obs_dlz,
            look_elsewhere_global_p=p_global,
            injection_recovery_rmse=inj_rmse,
            posterior_lambda_mean=lam_mean,
            posterior_lambda_std=lam_std,
            verdict=verdict,  # type: ignore[arg-type]
            probe_caveat=probe_caveat,
        )

    @classmethod
    def run_validation_suite(cls, *, la3ni2o7_lambda_ref: float = 1.08) -> dict[str, Any]:
        """Run known-truth injection-recovery, null mock control, off-grid mismatch, and La3Ni2O7 identifiability."""
        j_mat, l_nuis, sigs = cls.forward_operator()
        noise = (sigs[:, None] * _counter_normal(2601, 12, 1)).ravel()

        # 1) Blinded known-truth injection: enhanced AF (pi, pi) spin fluctuation
        theta_true = np.array([0.02, 0.14, 0.08, 0.36, -0.02, 0.05], dtype=np.float64)
        y_inj = j_mat @ theta_true + 0.5 * noise
        rep_inj = cls.solve_bayesian(
            case_id="synthetic_known_truth_af_injection",
            y_residual=y_inj,
            reference_lambda=la3ni2o7_lambda_ref,
            true_theta=theta_true,
        )

        # 2) Null calibration control (pure nuisance + Gaussian noise around fixed reference)
        y_null = l_nuis @ np.array([0.04, -0.03, 0.05, -0.02]) + noise
        rep_null = cls.solve_bayesian(
            case_id="synthetic_null_reference_control",
            y_residual=y_null,
            reference_lambda=la3ni2o7_lambda_ref,
            true_theta=np.zeros(6),
        )

        # 3) Off-grid unmodeled nematic mismatch control (not spanned by J columns!)
        off_grid = np.array([0.25, -0.25, 0.20, -0.20, 0.0, 0.0, 0.0, -0.18, 0.18, 0.0, 0.0, 0.0])
        rep_mismatch = cls.solve_bayesian(
            case_id="synthetic_offgrid_mismatch_control",
            y_residual=off_grid + noise,
            reference_lambda=la3ni2o7_lambda_ref,
        )

        # 4) La3Ni2O7 probe-identifiability + prior sensitivity (target Tc completely excluded!)
        # Synthetic proxy residual reflecting subtle AF enhancement relative to static DFT-RPA baseline
        y_lno = j_mat @ np.array([0.0, 0.08, 0.04, 0.18, -0.03, 0.06]) + 0.6 * noise
        rep_lno = cls.solve_bayesian(
            case_id="la3ni2o7_multiprobes_tc_blind",
            y_residual=y_lno,
            prior_scale=0.40,
            reference_lambda=la3ni2o7_lambda_ref,
        )
        rep_lno_tight = cls.solve_bayesian(
            case_id="la3ni2o7_tight_prior_check",
            y_residual=y_lno,
            prior_scale=0.20,
            reference_lambda=la3ni2o7_lambda_ref,
        )

        # MPF/SC2 information check: compare effective rank using static-only vs full multi-probe
        keep_arpes_raman = np.zeros(12, dtype=bool)
        keep_arpes_raman[cls.PROBE_BLOCKS["ARPES_vf_renorm"]] = True
        keep_arpes_raman[cls.PROBE_BLOCKS["Raman_phonon"]] = True
        c_marg = cls.marginal_data_covariance(sigs, l_nuis)
        p_inv = np.linalg.inv(cls.prior_covariance())
        with threadpool_limits(limits=1):
            c_sub = c_marg[np.ix_(keep_arpes_raman, keep_arpes_raman)]
            j_sub = j_mat[keep_arpes_raman, :]
            ci_j = cho_solve(cho_factor(c_sub, lower=True), j_sub)
            cov_sub = cho_solve(cho_factor(p_inv + j_sub.T @ ci_j, lower=True), np.eye(6))
            rank_static_only = float(np.trace(cov_sub @ (j_sub.T @ ci_j)))

        return {
            "known_truth_injection": rep_inj.to_dict(),
            "null_reference_control": rep_null.to_dict(),
            "offgrid_mismatch_control": rep_mismatch.to_dict(),
            "la3ni2o7_tc_blind": rep_lno.to_dict(),
            "la3ni2o7_prior_sensitivity": {
                "prior_0p40_lambda": rep_lno.posterior_lambda_mean,
                "prior_0p20_lambda": rep_lno_tight.posterior_lambda_mean,
                "prior_shift_abs": abs(rep_lno.posterior_lambda_mean - rep_lno_tight.posterior_lambda_mean),
            },
            "mpf_sc2_information_gain": {
                "arpes_raman_only_rank": rank_static_only,
                "full_multiprobes_rank": rep_lno.effective_rank,
                "added_identifiable_rank_from_spin_probes": rep_lno.effective_rank - rank_static_only,
            },
        }
