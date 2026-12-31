"""Multi-source joint Bayesian inversion, virtual CCD observation, error budgeting, and transferability validation (Issue #3 M5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import log, pi
from time import perf_counter
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import find_peaks
from scipy.special import gammaln
from scipy.stats import kstest

from mattercu.montecarlo.analysis import integrated_autocorrelation_time
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.inference.differentiable import run_hmc_posterior
from mattercu.rixs.literature_library import DEFAULT_LITERATURE_ENTRIES
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.rixs.spectrometer import self_absorption_factor
from mattercu.uncertainty.inference import (
    AffineInvariantMCMC,
    SimulationBasedInference,
    compute_split_rhat,
)

VALID_AUXILIARY_PROBES: tuple[str, ...] = (
    "xrd",
    "xas",
    "xps",
    "exafs",
    "raman",
    "ins",
    "oxygen_stoichiometry",
)


class FreeGPMasqueradeError(ProvenanceViolationError):
    """Raised when an empirical GP residual is mislabeled as a physical blind prediction."""


def validate_no_free_gp_masquerade(
    free_gp_applied_to_target: bool,
    evaluation_class: str,
    claims_physical_improvement: bool = False,
) -> None:
    """Enforce that unconstrained GP target-spectrum residuals cannot masquerade as physics."""
    if free_gp_applied_to_target and (
        evaluation_class == "blind_prediction" or claims_physical_improvement
    ):
        raise FreeGPMasqueradeError(
            "Applying a free GP residual directly to the target RIXS spectrum invalidates "
            "`blind_prediction` and cannot be reported as physical-model improvement."
        )


@dataclass
class WoodburyCovariance:
    """Structured SPD covariance `K = diag(diag_var) + basis @ weight_cov @ basis.T`."""

    diag_var: np.ndarray
    basis: np.ndarray
    weight_cov: np.ndarray
    label: str = "woodbury_low_rank_gp"

    def __post_init__(self) -> None:
        self.diag_var = np.asarray(self.diag_var, dtype=np.float64)
        self.basis = np.asarray(self.basis, dtype=np.float64)
        self.weight_cov = np.asarray(self.weight_cov, dtype=np.float64)

        if self.diag_var.ndim != 1 or self.diag_var.size == 0:
            raise ValueError("`diag_var` must be a non-empty 1D vector.")
        if not np.all(np.isfinite(self.diag_var)) or np.any(self.diag_var <= 0.0):
            raise ValueError("All entries of `diag_var` must be strictly positive and finite.")
        n = self.diag_var.size
        if self.basis.ndim != 2 or self.basis.shape[0] != n:
            raise ValueError(f"`basis` must have shape ({n}, r), got {self.basis.shape}.")
        r = self.basis.shape[1]
        if r > 0:
            if self.weight_cov.shape != (r, r):
                raise ValueError(f"`weight_cov` must have shape ({r}, {r}), got {self.weight_cov.shape}.")
            if not np.all(np.isfinite(self.weight_cov)) or not np.allclose(
                self.weight_cov, self.weight_cov.T, atol=1e-12
            ):
                raise ValueError("`weight_cov` must be finite and symmetric.")
            self.weight_cov = 0.5 * (self.weight_cov + self.weight_cov.T)
            try:
                self._w_cho = cho_factor(self.weight_cov, lower=True)
            except np.linalg.LinAlgError as exc:
                raise ValueError("`weight_cov` must be strictly positive definite.") from exc
            w_inv = cho_solve(self._w_cho, np.eye(r, dtype=np.float64))
            self._inv_d = 1.0 / self.diag_var
            self._u_invd = self._inv_d[:, None] * self.basis
            cap = w_inv + self.basis.T @ self._u_invd
            cap = 0.5 * (cap + cap.T)
            try:
                self._cap_cho = cho_factor(cap, lower=True)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Woodbury capacitance matrix `W^-1 + U^T D^-1 U` is not positive definite.") from exc
        else:
            self._w_cho = None
            self._inv_d = 1.0 / self.diag_var
            self._u_invd = np.zeros((n, 0), dtype=np.float64)
            self._cap_cho = None

    @property
    def n_dim(self) -> int:
        return int(self.diag_var.size)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Compute `K^-1 @ rhs` via the Sherman-Morrison-Woodbury identity."""
        v = np.asarray(rhs, dtype=np.float64)
        if v.shape[0] != self.n_dim:
            raise ValueError(f"Expected first dimension {self.n_dim}, got {v.shape[0]}.")
        d_inv_v = self._inv_d * v if v.ndim == 1 else self._inv_d[:, None] * v
        if self.rank == 0 or self._cap_cho is None:
            return d_inv_v
        rhs_cap = self._u_invd.T @ v
        corr = cho_solve(self._cap_cho, rhs_cap)
        return d_inv_v - self._u_invd @ corr

    def logdet(self) -> float:
        """Compute `log det K` via Sylvester / Matrix Determinant Lemma."""
        ld = float(np.sum(np.log(self.diag_var)))
        if self.rank == 0 or self._w_cho is None or self._cap_cho is None:
            return ld
        ld_w = 2.0 * float(np.sum(np.log(np.diag(self._w_cho[0]))))
        ld_cap = 2.0 * float(np.sum(np.log(np.diag(self._cap_cho[0]))))
        return ld + ld_w + ld_cap

    def quadratic_form(self, residual: np.ndarray) -> float:
        """Compute `residual^T K^-1 residual`."""
        r = np.asarray(residual, dtype=np.float64).ravel()
        return float(r @ self.solve(r))

    def log_likelihood(self, residual: np.ndarray) -> float:
        """Compute exact multivariate Gaussian log-likelihood for `residual`."""
        r = np.asarray(residual, dtype=np.float64).ravel()
        return -0.5 * (self.quadratic_form(r) + self.logdet() + r.size * log(2.0 * pi))

    def dense_matrix(self) -> np.ndarray:
        """Materialize explicit dense covariance `D + U W U^T` (small-n reference only)."""
        mat = np.diag(self.diag_var)
        if self.rank > 0:
            mat = mat + self.basis @ self.weight_cov @ self.basis.T
        return 0.5 * (mat + mat.T)

    @classmethod
    def from_low_rank_gp_kernel(
        cls,
        x_grid: np.ndarray,
        diag_var: np.ndarray,
        lengthscale: float = 0.25,
        signal_var: float = 1e-2,
        rank: int = 8,
        kernel: Literal["matern52", "rbf"] = "matern52",
        jitter: float = 1e-9,
    ) -> WoodburyCovariance:
        """Construct a low-rank eigendecomposed GP covariance `diag_var + U diag(lam) U^T`."""
        x = np.asarray(x_grid, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        n = x.shape[0]
        if lengthscale <= 0.0 or signal_var <= 0.0:
            raise ValueError("`lengthscale` and `signal_var` must be positive.")
        diff = (x[:, None, :] - x[None, :, :]) / float(lengthscale)
        r2 = np.sum(diff ** 2, axis=-1)
        if kernel == "rbf":
            k_full = float(signal_var) * np.exp(-0.5 * r2)
        elif kernel == "matern52":
            dist = np.sqrt(np.maximum(r2, 0.0))
            s5 = np.sqrt(5.0) * dist
            k_full = float(signal_var) * (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)
        else:
            raise ValueError(f"Unsupported kernel '{kernel}'.")
        evals, evecs = np.linalg.eigh(0.5 * (k_full + k_full.T))
        order = np.argsort(evals)[::-1]
        r_eff = min(int(rank), n)
        top_idx = order[:r_eff]
        lam = np.maximum(evals[top_idx], float(jitter))
        return cls(
            diag_var=diag_var,
            basis=evecs[:, top_idx],
            weight_cov=np.diag(lam),
            label=f"low_rank_{kernel}_r{r_eff}",
        )


def verify_woodbury_against_dense(cov: WoodburyCovariance, residual: np.ndarray) -> dict[str, Any]:
    """Compare Woodbury linear algebra directly against dense Cholesky factorization."""
    r = np.asarray(residual, dtype=np.float64).ravel()
    t0 = perf_counter()
    wb_solve = cov.solve(r)
    wb_ld = cov.logdet()
    wb_ll = cov.log_likelihood(r)
    t_wb = perf_counter() - t0

    t1 = perf_counter()
    k_dense = cov.dense_matrix()
    c_fac = cho_factor(k_dense, lower=True)
    dn_solve = cho_solve(c_fac, r)
    dn_ld = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
    dn_ll = -0.5 * (float(r @ dn_solve) + dn_ld + r.size * log(2.0 * pi))
    t_dense = perf_counter() - t1

    min_eig = float(np.min(np.linalg.eigvalsh(k_dense)))
    return {
        "n_dim": cov.n_dim,
        "rank": cov.rank,
        "is_spd": bool(min_eig > 0.0),
        "min_eigenvalue": min_eig,
        "solve_max_abs_error": float(np.max(np.abs(wb_solve - dn_solve))),
        "logdet_abs_error": float(abs(wb_ld - dn_ld)),
        "log_likelihood_abs_error": float(abs(wb_ll - dn_ll)),
        "woodbury_time_s": float(t_wb),
        "dense_time_s": float(t_dense),
        "speedup": float(t_dense / max(t_wb, 1e-12)),
    }


def marginalize_linear_nuisance(
    diag_var: np.ndarray,
    design_matrix: np.ndarray,
    nuisance_prior_cov: np.ndarray,
) -> WoodburyCovariance:
    """Analytically marginalize Gaussian linear nuisance parameters `y = m + B alpha + eps`."""
    return WoodburyCovariance(
        diag_var=diag_var,
        basis=design_matrix,
        weight_cov=nuisance_prior_cov,
        label="marginalized_linear_nuisance",
    )


@dataclass(frozen=True)
class VirtualDetectorConfig:
    """Instrument response, self-absorption, calibration, and CCD Poisson settings."""

    resolution_fwhm_mev: float = 45.0
    energy_offset_ev: float = 0.0
    energy_stretch: float = 1.0
    energy_pivot_ev: float = 0.0
    exposure_counts: float = 5000.0
    efficiency_slope_per_ev: float = 0.0
    apply_self_absorption: bool = True
    mu_in: float = 1.0
    mu_out: float = 0.9
    theta_deg: float = 20.0
    two_theta_deg: float = 150.0
    background_constant_counts: float = 2.0
    background_linear_counts_per_ev: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.resolution_fwhm_mev <= 0.0:
            raise ValueError("`resolution_fwhm_mev` must be strictly positive.")
        if self.exposure_counts <= 0.0:
            raise ValueError("`exposure_counts` must be strictly positive.")
        if self.energy_stretch <= 0.0:
            raise ValueError("`energy_stretch` must be strictly positive.")


@dataclass
class VirtualObservationResult:
    """Separated intrinsic spectrum, instrument-response spectrum, and CCD Poisson counts."""

    eloss_intrinsic_ev: np.ndarray
    eloss_calibrated_ev: np.ndarray
    intrinsic_spectrum: np.ndarray
    instrument_spectrum: np.ndarray
    response_matrix: np.ndarray
    efficiency: np.ndarray
    self_absorption: float
    background_counts: np.ndarray
    expected_counts: np.ndarray
    observed_counts: np.ndarray | None
    already_instrument_broadened: bool = True


class VirtualDetectorModel:
    """Forward detector model mapping intrinsic RIXS spectra to CCD counts without double convolution."""

    def __init__(self, config: VirtualDetectorConfig | None = None) -> None:
        self.config = config or VirtualDetectorConfig()

    def build_response_matrix(self, eloss_ev: np.ndarray) -> np.ndarray:
        """Build area-conserving discrete Gaussian LSF response matrix on `eloss_ev`."""
        e = np.asarray(eloss_ev, dtype=np.float64)
        if e.ndim != 1 or e.size < 3:
            raise ValueError("`eloss_ev` must be a 1D array with at least 3 points.")
        sigma = max(float(self.config.resolution_fwhm_mev) / 1000.0 / (2.0 * np.sqrt(2.0 * np.log(2.0))), 1e-6)
        e_cal = self.config.energy_pivot_ev + self.config.energy_stretch * (e - self.config.energy_pivot_ev) + self.config.energy_offset_ev
        diff = e_cal[:, None] - e[None, :]
        kernel = np.exp(-0.5 * (diff / sigma) ** 2)
        weights = np.gradient(e_cal)
        col_norm = kernel.T @ weights
        return kernel / np.maximum(col_norm[None, :], 1e-30)

    def forward(
        self,
        eloss_ev: np.ndarray,
        intrinsic_spectrum: np.ndarray,
        already_instrument_broadened: bool = False,
        draw_poisson: bool = False,
        seed: int | None = None,
    ) -> VirtualObservationResult:
        """Transform intrinsic spectrum via self-absorption, PSF/LSF, efficiency, background, and CCD counts."""
        if already_instrument_broadened:
            raise ValueError(
                "Input spectrum is already marked `already_instrument_broadened=True`; "
                "refusing double convolution."
            )
        e = np.asarray(eloss_ev, dtype=np.float64)
        spec = np.asarray(intrinsic_spectrum, dtype=np.float64)
        if spec.shape != e.shape:
            raise ValueError(f"`intrinsic_spectrum` shape {spec.shape} does not match `eloss_ev` {e.shape}.")
        if np.any(spec < -1e-12):
            raise ValueError("Intrinsic RIXS intensity must be non-negative.")
        spec_clean = np.maximum(spec, 0.0)

        sa = 1.0
        if self.config.apply_self_absorption:
            geom = RIXSGeometry(
                omega_in_ev=853.0,
                two_theta_deg=self.config.two_theta_deg,
                theta_deg=self.config.theta_deg,
            )
            sa = float(self_absorption_factor(self.config.mu_in, self.config.mu_out, geom))

        r_mat = self.build_response_matrix(e)
        de_in = np.gradient(e)
        inst_spec = np.maximum(r_mat @ (sa * spec_clean * de_in), 0.0)

        e_mid = 0.5 * (float(e[0]) + float(e[-1]))
        e_cal = (
            self.config.energy_pivot_ev
            + self.config.energy_stretch * (e - self.config.energy_pivot_ev)
            + self.config.energy_offset_ev
        )
        eta = np.clip(1.0 + self.config.efficiency_slope_per_ev * (e_cal - e_mid), 0.1, 2.0)
        bg = np.maximum(
            self.config.background_constant_counts
            + self.config.background_linear_counts_per_ev * (e_cal - e_mid),
            0.0,
        )
        expected = np.maximum(float(self.config.exposure_counts) * eta * inst_spec + bg, 1e-12)

        observed: np.ndarray | None = None
        if draw_poisson:
            rng_seed = self.config.seed if seed is None else int(seed)
            rng = np.random.Generator(np.random.Philox(rng_seed))
            observed = rng.poisson(expected).astype(np.int64)

        return VirtualObservationResult(
            eloss_intrinsic_ev=e,
            eloss_calibrated_ev=e_cal,
            intrinsic_spectrum=spec_clean,
            instrument_spectrum=inst_spec,
            response_matrix=r_mat,
            efficiency=eta,
            self_absorption=float(sa),
            background_counts=bg,
            expected_counts=expected,
            observed_counts=observed,
            already_instrument_broadened=True,
        )


def poisson_ccd_log_likelihood(
    observed_counts: np.ndarray,
    expected_counts: np.ndarray,
    floor: float = 1e-12,
) -> float:
    """Exact Poisson log-likelihood for low-count CCD spectra, safe at zero counts."""
    y = np.asarray(observed_counts, dtype=np.float64)
    lam = np.maximum(np.asarray(expected_counts, dtype=np.float64), float(floor))
    if y.shape != lam.shape:
        raise ValueError(f"Count arrays shape mismatch: {y.shape} vs {lam.shape}.")
    if np.any(y < 0.0):
        raise ValueError("Observed CCD counts must be non-negative.")
    return float(np.sum(y * np.log(lam) - lam - gammaln(y + 1.0)))


@dataclass(frozen=True)
class AuxiliaryProbeMeasurement:
    """Single non-RIXS physical/structural characterization datum for joint inversion."""

    name: str
    probe: str
    value: float
    sigma: float
    forward_fn: Callable[[dict[str, float]], float]
    unit: str = "eV"
    correlated_group: str | None = None

    def __post_init__(self) -> None:
        p = self.probe.strip().lower()
        if p == "rixs":
            raise ProvenanceViolationError(
                "Target RIXS spectra are forbidden in blind auxiliary joint inversion (`probe='rixs'`)."
            )
        if p not in VALID_AUXILIARY_PROBES:
            raise ValueError(f"Unsupported auxiliary probe '{self.probe}'. Expected {VALID_AUXILIARY_PROBES}.")
        if self.sigma <= 0.0 or not np.isfinite(self.sigma):
            raise ValueError(f"Probe '{self.name}' sigma must be strictly positive and finite.")
        if not np.isfinite(self.value):
            raise ValueError(f"Probe '{self.name}' value must be finite.")


@dataclass(frozen=True)
class JointInversionPrior:
    """Gaussian prior with optional hard parameter box bounds."""

    parameter_names: tuple[str, ...]
    means: np.ndarray
    stds: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    def __post_init__(self) -> None:
        m = np.asarray(self.means, dtype=np.float64)
        s = np.asarray(self.stds, dtype=np.float64)
        if m.ndim != 1 or s.shape != m.shape or len(self.parameter_names) != m.size:
            raise ValueError("Prior `parameter_names`, `means`, and `stds` must align.")
        if np.any(s <= 0.0) or not np.all(np.isfinite(s)) or not np.all(np.isfinite(m)):
            raise ValueError("Prior means/stds must be finite with stds > 0.")
        object.__setattr__(self, "means", m)
        object.__setattr__(self, "stds", s)
        if self.lower is not None:
            lo = np.asarray(self.lower, dtype=np.float64)
            if lo.shape != m.shape:
                raise ValueError("`lower` bounds shape mismatch.")
            object.__setattr__(self, "lower", lo)
        if self.upper is not None:
            hi = np.asarray(self.upper, dtype=np.float64)
            if hi.shape != m.shape:
                raise ValueError("`upper` bounds shape mismatch.")
            object.__setattr__(self, "upper", hi)
        if self.lower is not None and self.upper is not None:
            if np.any(self.lower >= self.upper):
                raise ValueError("All `lower` bounds must be strictly less than `upper`.")

    def in_bounds(self, theta: np.ndarray) -> bool:
        if self.lower is not None and np.any(theta < self.lower):
            return False
        if self.upper is not None and np.any(theta > self.upper):
            return False
        return True

    def log_prior(self, theta: np.ndarray) -> float:
        if not self.in_bounds(theta):
            return -np.inf
        z = (theta - self.means) / self.stds
        return -0.5 * float(np.sum(z ** 2) + np.sum(np.log(2.0 * pi * (self.stds ** 2))))


@dataclass
class PosteriorPredictiveReport:
    """Posterior predictive checks (chi-squared p-value and empirical probe coverage)."""

    observed_values: np.ndarray
    replicated_mean: np.ndarray
    replicated_std: np.ndarray
    z_scores: np.ndarray
    chi2_obs_mean: float
    chi2_rep_mean: float
    predictive_p_value: float
    coverage_68: float
    coverage_95: float


@dataclass
class JointInversionResult:
    """Unified posterior summary across MCMC, HMC, Importance Sampling, and SBI."""

    sampler: str
    parameter_names: tuple[str, ...]
    samples: np.ndarray
    weights: np.ndarray
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    credible_68: np.ndarray
    credible_95: np.ndarray
    split_rhat: np.ndarray | None
    ess: np.ndarray
    log_evidence_estimate: float | None
    ppc_report: PosteriorPredictiveReport | None
    wall_time_s: float
    provenance: dict[str, Any] = field(default_factory=dict)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    """Compute weighted 1D quantiles sorted cleanly by sample values."""
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    cdf = (cdf - 0.5 * w_s) / max(cdf[-1], 1e-30)
    return np.interp(probs, cdf, v_s)


def _summarize_weighted_posterior(
    samples: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    mean = np.sum(samples * w[:, None], axis=0)
    var = np.sum(((samples - mean[None, :]) ** 2) * w[:, None], axis=0)
    std = np.sqrt(np.maximum(var, 0.0))
    d = samples.shape[1]
    c68 = np.zeros((d, 2), dtype=np.float64)
    c95 = np.zeros((d, 2), dtype=np.float64)
    for k in range(d):
        c68[k] = _weighted_quantiles(samples[:, k], w, [0.16, 0.84])
        c95[k] = _weighted_quantiles(samples[:, k], w, [0.025, 0.975])
    return mean, std, c68, c95


def _compute_ppc(
    samples: np.ndarray,
    weights: np.ndarray,
    probes: Sequence[AuxiliaryProbeMeasurement],
    parameter_names: tuple[str, ...],
    cov_model: WoodburyCovariance | None,
    seed: int,
) -> PosteriorPredictiveReport | None:
    if not probes:
        return None
    rng = np.random.Generator(np.random.Philox(seed + 101))
    n_draws = min(150, len(samples))
    w_norm = weights / np.sum(weights)
    draw_idx = rng.choice(len(samples), size=n_draws, replace=True, p=w_norm)
    y_obs = np.array([p.value for p in probes], dtype=np.float64)
    sig = np.array([p.sigma for p in probes], dtype=np.float64)
    preds = np.zeros((n_draws, len(probes)), dtype=np.float64)
    for idx_k, s_i in enumerate(draw_idx):
        p_dict = {n: float(samples[s_i, j]) for j, n in enumerate(parameter_names)}
        preds[idx_k] = [pr.forward_fn(p_dict) for pr in probes]

    if cov_model is not None:
        chol = np.linalg.cholesky(cov_model.dense_matrix())
        noise = rng.standard_normal((n_draws, len(probes))) @ chol.T
        y_rep = preds + noise
        chi2_obs = np.array([cov_model.quadratic_form(y_obs - preds[k]) for k in range(n_draws)])
        chi2_rep = np.array([cov_model.quadratic_form(y_rep[k] - preds[k]) for k in range(n_draws)])
        total_std = np.sqrt(np.diag(cov_model.dense_matrix()))
    else:
        y_rep = preds + rng.standard_normal(preds.shape) * sig[None, :]
        chi2_obs = np.sum(((y_obs[None, :] - preds) / sig[None, :]) ** 2, axis=1)
        chi2_rep = np.sum(((y_rep - preds) / sig[None, :]) ** 2, axis=1)
        total_std = sig

    rep_mean = np.mean(y_rep, axis=0)
    rep_std = np.std(y_rep, axis=0, ddof=1)
    q16, q84 = np.percentile(y_rep, [16.0, 84.0], axis=0)
    q025, q975 = np.percentile(y_rep, [2.5, 97.5], axis=0)
    return PosteriorPredictiveReport(
        observed_values=y_obs,
        replicated_mean=rep_mean,
        replicated_std=np.maximum(rep_std, total_std * 1e-6),
        z_scores=(y_obs - rep_mean) / np.maximum(rep_std, 1e-12),
        chi2_obs_mean=float(np.mean(chi2_obs)),
        chi2_rep_mean=float(np.mean(chi2_rep)),
        predictive_p_value=float(np.mean(chi2_rep >= chi2_obs)),
        coverage_68=float(np.mean((y_obs >= q16) & (y_obs <= q84))),
        coverage_95=float(np.mean((y_obs >= q025) & (y_obs <= q975))),
    )


def run_joint_inversion(
    prior: JointInversionPrior,
    probes: Sequence[AuxiliaryProbeMeasurement],
    sampler: Literal["mcmc", "hmc", "importance_sampling", "sbi"] = "importance_sampling",
    correlated_systematics: WoodburyCovariance | None = None,
    n_samples: int = 300,
    seed: int = 42,
    hmc_step_size: float = 0.08,
    hmc_leapfrog: int = 8,
    mcmc_steps: int = 500,
    mcmc_burn: int = 150,
    compute_ppc: bool = True,
) -> JointInversionResult:
    """Run multi-source Bayesian joint inversion using auxiliary non-RIXS probes."""
    t0 = perf_counter()
    names = prior.parameter_names
    d = len(names)
    y_obs = np.array([p.value for p in probes], dtype=np.float64)
    sig = np.array([p.sigma for p in probes], dtype=np.float64)

    if correlated_systematics is not None and len(probes) > 0:
        if correlated_systematics.n_dim != len(probes):
            raise ValueError(
                f"Correlated systematics dimension {correlated_systematics.n_dim} != n_probes {len(probes)}."
            )

    def log_post(theta: np.ndarray) -> float:
        lp = prior.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        if not probes:
            return lp
        p_dict = {n: float(theta[i]) for i, n in enumerate(names)}
        pred = np.array([pr.forward_fn(p_dict) for pr in probes], dtype=np.float64)
        resid = pred - y_obs
        if correlated_systematics is not None:
            return lp + correlated_systematics.log_likelihood(resid)
        ll = -0.5 * float(np.sum((resid / sig) ** 2 + np.log(2.0 * pi * (sig ** 2))))
        return lp + ll

    split_rhat: np.ndarray | None = None
    log_z_est: float | None = None
    rng = np.random.Generator(np.random.Philox(seed))

    def _laplace_map_and_cov() -> tuple[np.ndarray, np.ndarray]:
        def neg_lp(th: np.ndarray) -> float:
            val = log_post(th)
            return 1e12 if not np.isfinite(val) else -val

        bounds = None
        if prior.lower is not None or prior.upper is not None:
            lo = prior.lower if prior.lower is not None else np.full(d, -np.inf)
            hi = prior.upper if prior.upper is not None else np.full(d, np.inf)
            bounds = list(zip(lo.tolist(), hi.tolist()))
        opt = minimize(neg_lp, prior.means.copy(), method="L-BFGS-B" if bounds else "BFGS", bounds=bounds)
        mu_map = np.asarray(opt.x, dtype=np.float64)
        eps = np.maximum(1e-4 * prior.stds, 1e-6)
        hess = np.zeros((d, d), dtype=np.float64)
        f0 = neg_lp(mu_map)
        for i in range(d):
            ei = np.zeros(d)
            ei[i] = eps[i]
            hess[i, i] = max(
                (neg_lp(mu_map + ei) - 2.0 * f0 + neg_lp(mu_map - ei)) / (eps[i] ** 2),
                1.0 / (prior.stds[i] ** 2),
            )
            for j in range(i + 1, d):
                ej = np.zeros(d)
                ej[j] = eps[j]
                hij = (
                    neg_lp(mu_map + ei + ej)
                    - neg_lp(mu_map + ei - ej)
                    - neg_lp(mu_map - ei + ej)
                    + neg_lp(mu_map - ei - ej)
                ) / (4.0 * eps[i] * eps[j])
                hess[i, j] = hess[j, i] = hij
        evals, evecs = np.linalg.eigh(0.5 * (hess + hess.T))
        evals_reg = np.maximum(evals, 1e-6)
        return mu_map, (evecs @ np.diag(1.0 / evals_reg) @ evecs.T)

    if sampler == "importance_sampling":
        mu_map, cov_lap = _laplace_map_and_cov()
        cov_prop = 1.4 * cov_lap  # slightly inflated for tail safety
        chol_prop = np.linalg.cholesky(0.5 * (cov_prop + cov_prop.T))
        chol_inv_ld = -float(np.sum(np.log(np.diag(chol_prop))))

        n_is = max(int(n_samples), 64)
        z_draw = rng.standard_normal((n_is, d))
        samples = mu_map[None, :] + z_draw @ chol_prop.T
        log_q = -0.5 * (np.sum(z_draw ** 2, axis=1) + d * log(2.0 * pi)) + chol_inv_ld
        log_p = np.array([log_post(s) for s in samples], dtype=np.float64)
        log_w = log_p - log_q
        valid = np.isfinite(log_w)
        if not np.any(valid):
            raise RuntimeError("Importance sampling proposal failed to hit finite posterior support.")
        max_lw = float(np.max(log_w[valid]))
        w_unnorm = np.where(valid, np.exp(log_w - max_lw), 0.0)
        log_z_est = max_lw + log(float(np.mean(w_unnorm)))
        weights = w_unnorm / float(np.sum(w_unnorm))
        ess_scalar = float(1.0 / np.sum(weights ** 2))
        ess = np.full(d, ess_scalar, dtype=np.float64)

    elif sampler == "hmc":
        mu_map, cov_lap = _laplace_map_and_cov()
        eps_fd = np.maximum(1e-5 * np.sqrt(np.diag(cov_lap)), 1e-6)

        def lp_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            v = log_post(th)
            if not np.isfinite(v):
                return -np.inf, np.zeros(d, dtype=np.float64)
            g = np.zeros(d, dtype=np.float64)
            for k in range(d):
                step = eps_fd[k]
                e_k = np.zeros(d)
                e_k[k] = step
                vp = log_post(th + e_k)
                vm = log_post(th - e_k)
                if np.isfinite(vp) and np.isfinite(vm):
                    g[k] = (vp - vm) / (2.0 * step)
                else:
                    return -np.inf, np.zeros(d, dtype=np.float64)
            return v, g

        hmc_res = run_hmc_posterior(
            lp_and_grad,
            q_init=mu_map,
            parameter_names=names,
            step_size=hmc_step_size,
            n_leapfrog=hmc_leapfrog,
            n_samples=max(int(n_samples) // 2, 80),
            n_warmup=100,
            n_chains=2,
            seed=seed,
            mass_matrix_inv=cov_lap,
        )
        samples = hmc_res.samples.reshape(-1, d)
        weights = np.full(samples.shape[0], 1.0 / samples.shape[0], dtype=np.float64)
        split_rhat = hmc_res.split_rhat
        ess = hmc_res.ess

    elif sampler == "mcmc":
        mu_map, cov_lap = _laplace_map_and_cov()
        nw = max(2 * d + 6, 16)
        spread = np.sqrt(np.diag(cov_lap))
        init = mu_map[None, :] + 0.5 * spread[None, :] * rng.standard_normal((nw, d))
        if prior.lower is not None:
            init = np.maximum(init, prior.lower[None, :] + 1e-6)
        if prior.upper is not None:
            init = np.minimum(init, prior.upper[None, :] - 1e-6)
        mc = AffineInvariantMCMC(log_post, n_dim=d, n_walkers=nw, seed=seed)
        res = mc.run(init, n_steps=mcmc_steps, burn_in=mcmc_burn, param_names=names)
        samples = res.samples
        weights = np.full(samples.shape[0], 1.0 / samples.shape[0], dtype=np.float64)
        split_rhat = res.r_hat
        ess = np.array(
            [
                float(samples.shape[0] / max(2.0 * integrated_autocorrelation_time(samples[:, k]), 1.0))
                for k in range(d)
            ],
            dtype=np.float64,
        )

    elif sampler == "sbi":
        if not probes:
            raise ValueError("SBI sampler requires at least one observable probe.")
        lo = prior.lower if prior.lower is not None else prior.means - 3.0 * prior.stds
        hi = prior.upper if prior.upper is not None else prior.means + 3.0 * prior.stds

        def sim_fn(th: np.ndarray) -> np.ndarray:
            p_dict = {n: float(th[i]) for i, n in enumerate(names)}
            return np.array([pr.forward_fn(p_dict) for pr in probes], dtype=np.float64) + rng.normal(0.0, sig)

        sbi = SimulationBasedInference(sim_fn, list(zip(lo.tolist(), hi.tolist())), param_names=names)
        s_res = sbi.run(y_obs, n_simulations=max(int(n_samples) * 3, 600), accept_fraction=0.15, seed=seed)
        samples = s_res.adjusted_params
        weights = np.full(samples.shape[0], 1.0 / samples.shape[0], dtype=np.float64)
        ess = np.full(d, float(samples.shape[0]), dtype=np.float64)

    else:
        raise ValueError(f"Unsupported joint-inversion sampler '{sampler}'.")

    mean, std, c68, c95 = _summarize_weighted_posterior(samples, weights)
    ppc = _compute_ppc(samples, weights, probes, names, correlated_systematics, seed) if compute_ppc else None

    return JointInversionResult(
        sampler=sampler,
        parameter_names=names,
        samples=samples,
        weights=weights,
        posterior_mean=mean,
        posterior_std=std,
        credible_68=c68,
        credible_95=c95,
        split_rhat=split_rhat,
        ess=ess,
        log_evidence_estimate=log_z_est,
        ppc_report=ppc,
        wall_time_s=float(perf_counter() - t0),
        provenance={
            "n_probes": len(probes),
            "probe_types": sorted({p.probe for p in probes}),
            "uses_target_rixs_in_inference": False,
            "seed": int(seed),
            "correlated_systematics": correlated_systematics.label if correlated_systematics else None,
        },
    )


@dataclass
class SBCReport:
    """Simulation-Based Calibration rank uniformity diagnostics across synthetic prior draws."""

    parameter_names: tuple[str, ...]
    n_trials: int
    n_posterior_draws: int
    ranks: np.ndarray
    normalized_ranks: np.ndarray
    mean_normalized_rank: np.ndarray
    ks_p_values: np.ndarray
    uniformity_passed: bool


def run_simulation_based_calibration(
    prior: JointInversionPrior,
    probe_templates: Sequence[AuxiliaryProbeMeasurement],
    sampler: Literal["importance_sampling", "mcmc", "hmc"] = "importance_sampling",
    n_trials: int = 36,
    n_posterior_draws: int = 120,
    seed: int = 42,
    alpha_ks: float = 0.01,
) -> SBCReport:
    """Validate posterior calibration via Talts et al. Simulation-Based Calibration ranks."""
    rng = np.random.Generator(np.random.Philox(seed))
    names = prior.parameter_names
    d = len(names)
    ranks = np.zeros((int(n_trials), d), dtype=np.int64)
    norm_ranks = np.zeros((int(n_trials), d), dtype=np.float64)

    for t in range(int(n_trials)):
        while True:
            th_true = prior.means + prior.stds * rng.standard_normal(d)
            if prior.in_bounds(th_true):
                break
        th_dict = {n: float(th_true[j]) for j, n in enumerate(names)}
        sim_probes = [
            AuxiliaryProbeMeasurement(
                name=p.name,
                probe=p.probe,
                value=float(p.forward_fn(th_dict) + rng.normal(0.0, p.sigma)),
                sigma=p.sigma,
                forward_fn=p.forward_fn,
                unit=p.unit,
                correlated_group=p.correlated_group,
            )
            for p in probe_templates
        ]
        res = run_joint_inversion(
            prior=prior,
            probes=sim_probes,
            sampler=sampler,
            n_samples=max(n_posterior_draws, 128),
            seed=seed + t + 1,
            compute_ppc=False,
        )
        draw_idx = rng.choice(len(res.samples), size=n_posterior_draws, replace=True, p=res.weights)
        draws = res.samples[draw_idx]
        for k in range(d):
            r_k = int(np.sum(draws[:, k] < th_true[k]))
            ranks[t, k] = r_k
            norm_ranks[t, k] = (r_k + 0.5) / float(n_posterior_draws + 1)

    ks_p = np.zeros(d, dtype=np.float64)
    for k in range(d):
        ks_p[k] = float(kstest(norm_ranks[:, k], "uniform").pvalue)

    return SBCReport(
        parameter_names=names,
        n_trials=int(n_trials),
        n_posterior_draws=int(n_posterior_draws),
        ranks=ranks,
        normalized_ranks=norm_ranks,
        mean_normalized_rank=np.mean(norm_ranks, axis=0),
        ks_p_values=ks_p,
        uniformity_passed=bool(np.all(ks_p >= float(alpha_ks))),
    )


def _predict_rixs_band_from_posterior(
    samples: np.ndarray,
    weights: np.ndarray,
    parameter_names: tuple[str, ...],
    rixs_forward_fn: Callable[[dict[str, float]], np.ndarray],
    eloss_ev: np.ndarray,
    n_eval: int = 36,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.Philox(seed))
    idx = rng.choice(len(samples), size=min(n_eval, len(samples)), replace=True, p=weights / np.sum(weights))
    specs = np.vstack(
        [rixs_forward_fn({n: float(samples[i, j]) for j, n in enumerate(parameter_names)}) for i in idx]
    )
    mean = np.mean(specs, axis=0)
    std = np.std(specs, axis=0, ddof=1)
    q025, q975 = np.percentile(specs, [2.5, 97.5], axis=0)
    peak_evs = eloss_ev[np.argmax(specs, axis=1)]
    return {
        "mean_spectrum": mean,
        "std_spectrum": std,
        "mean_band_95_width": float(np.mean(q975 - q025)),
        "peak_mean_ev": float(np.mean(peak_evs)),
        "peak_std_ev": float(np.std(peak_evs, ddof=1)) if len(peak_evs) > 1 else 0.0,
    }


def run_auxiliary_data_ablation(
    prior: JointInversionPrior,
    probes: Sequence[AuxiliaryProbeMeasurement],
    rixs_forward_fn: Callable[[dict[str, float]], np.ndarray],
    eloss_ev: np.ndarray,
    sampler: Literal["importance_sampling", "mcmc"] = "importance_sampling",
    n_samples: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Quantify marginal value of XRD/XAS/XPS/EXAFS/Raman/O-content on posterior & blind RIXS."""
    by_probe: dict[str, list[AuxiliaryProbeMeasurement]] = {}
    for p in probes:
        by_probe.setdefault(p.probe, []).append(p)

    # Prior-only baseline
    prior_res = run_joint_inversion(prior, [], sampler=sampler, n_samples=n_samples, seed=seed, compute_ppc=False)
    prior_det = float(np.linalg.det(np.cov(prior_res.samples.T, aweights=prior_res.weights)))
    prior_rixs = _predict_rixs_band_from_posterior(
        prior_res.samples, prior_res.weights, prior.parameter_names, rixs_forward_fn, eloss_ev, seed=seed
    )

    # Full auxiliary suite
    full_res = run_joint_inversion(prior, probes, sampler=sampler, n_samples=n_samples, seed=seed)
    full_det = float(np.linalg.det(np.cov(full_res.samples.T, aweights=full_res.weights)))
    full_rixs = _predict_rixs_band_from_posterior(
        full_res.samples, full_res.weights, prior.parameter_names, rixs_forward_fn, eloss_ev, seed=seed + 1
    )

    single_probe_effects: dict[str, dict[str, Any]] = {}
    for probe_kind, subset in sorted(by_probe.items()):
        r_s = run_joint_inversion(prior, subset, sampler=sampler, n_samples=n_samples, seed=seed + 2)
        det_s = float(np.linalg.det(np.cov(r_s.samples.T, aweights=r_s.weights)))
        rixs_s = _predict_rixs_band_from_posterior(
            r_s.samples, r_s.weights, prior.parameter_names, rixs_forward_fn, eloss_ev, seed=seed + 3
        )
        single_probe_effects[probe_kind] = {
            "entropy_gain_nats": 0.5 * float(np.log(max(prior_det, 1e-30) / max(det_s, 1e-30))),
            "param_std_contraction": (r_s.posterior_std / prior_res.posterior_std).tolist(),
            "rixs_band95_contraction": float(rixs_s["mean_band_95_width"] / max(prior_rixs["mean_band_95_width"], 1e-30)),
            "rixs_peak_std_mev": float(rixs_s["peak_std_ev"] * 1000.0),
        }

    leave_one_out: dict[str, dict[str, Any]] = {}
    for probe_kind in sorted(by_probe):
        rem = [p for p in probes if p.probe != probe_kind]
        r_loo = run_joint_inversion(prior, rem, sampler=sampler, n_samples=n_samples, seed=seed + 4)
        det_loo = float(np.linalg.det(np.cov(r_loo.samples.T, aweights=r_loo.weights)))
        rixs_loo = _predict_rixs_band_from_posterior(
            r_loo.samples, r_loo.weights, prior.parameter_names, rixs_forward_fn, eloss_ev, seed=seed + 5
        )
        leave_one_out[probe_kind] = {
            "marginal_nats_lost": 0.5 * float(np.log(max(det_loo, 1e-30) / max(full_det, 1e-30))),
            "rixs_band95_expansion": float(rixs_loo["mean_band_95_width"] / max(full_rixs["mean_band_95_width"], 1e-30)),
        }

    return {
        "parameter_names": list(prior.parameter_names),
        "prior_only": {
            "posterior_mean": prior_res.posterior_mean.tolist(),
            "posterior_std": prior_res.posterior_std.tolist(),
            "rixs_band95_width": prior_rixs["mean_band_95_width"],
            "rixs_peak_std_mev": float(prior_rixs["peak_std_ev"] * 1000.0),
        },
        "full_auxiliary": {
            "posterior_mean": full_res.posterior_mean.tolist(),
            "posterior_std": full_res.posterior_std.tolist(),
            "total_entropy_gain_nats": 0.5 * float(np.log(max(prior_det, 1e-30) / max(full_det, 1e-30))),
            "rixs_band95_contraction": float(full_rixs["mean_band_95_width"] / max(prior_rixs["mean_band_95_width"], 1e-30)),
            "rixs_peak_std_mev": float(full_rixs["peak_std_ev"] * 1000.0),
        },
        "single_probe_leave_one_in": single_probe_effects,
        "leave_one_out": leave_one_out,
    }


@dataclass(frozen=True)
class ErrorBudgetBreakdown:
    """Explicit decomposition separating physical, finite-size, parameter, numerical, emulator, and detector errors."""

    physical_model_discrepancy_mev: float
    finite_size_truncation_mev: float
    parameter_uncertainty_mev: float
    numerical_solver_error: float
    emulator_approximation_mev: float
    instrument_detector_mev: float
    free_gp_applied_to_target: bool = False
    evaluation_class: str = "blind_prediction"
    notes: str = ""

    def __post_init__(self) -> None:
        validate_no_free_gp_masquerade(self.free_gp_applied_to_target, self.evaluation_class)

    def total_rss_mev(self) -> float:
        """Quadrature sum of the energy-scale components in meV (excluding dimensionless solver error)."""
        vals = [
            self.physical_model_discrepancy_mev,
            self.finite_size_truncation_mev,
            self.parameter_uncertainty_mev,
            self.emulator_approximation_mev,
            self.instrument_detector_mev,
        ]
        return float(np.sqrt(np.sum(np.square(vals))))


@dataclass
class WindowEvaluationMetrics:
    """Per-energy-window spectral fidelity metrics so weak features are never masked."""

    window_name: str
    energy_range_ev: tuple[float, float]
    pred_peak_ev: float | None
    ref_peak_ev: float | None
    peak_error_mev: float | None
    relative_area_error: float
    rmse: float
    cosine_similarity: float
    coverage_68: float | None
    coverage_95: float | None


@dataclass
class MultiWindowRIXSEvaluation:
    """Multi-window blind evaluation report across low-energy, d-d/CT, and full spectrum."""

    is_blind: bool
    windows: dict[str, WindowEvaluationMetrics]
    resonance_offset_ev: float | None
    pol_ratio_error: float | None
    unsupported_channels: list[str]
    notes: str = ""


def _resolved_peak_ev(e: np.ndarray, y: np.ndarray) -> float | None:
    if e.size < 3 or np.max(y) <= 0.0:
        return None
    pks, _ = find_peaks(y, prominence=0.05 * max(float(np.ptp(y)), 1e-12))
    if len(pks) > 0:
        best = pks[int(np.argmax(y[pks]))]
        return float(e[best])
    return float(e[int(np.argmax(y))])


def evaluate_multi_window_rixs(
    eloss_ev: np.ndarray,
    pred_mean: np.ndarray,
    pred_std: np.ndarray | None,
    ref_spectrum: np.ndarray,
    windows: dict[str, tuple[float, float]] | None = None,
    pol_ratio_pred: float | None = None,
    pol_ratio_ref: float | None = None,
    resonance_pred_ev: float | None = None,
    resonance_ref_ev: float | None = None,
    is_blind: bool = True,
    unsupported_channels: Sequence[str] = (),
    notes: str = "",
) -> MultiWindowRIXSEvaluation:
    """Evaluate peak MAE, relative area, lineshape, resonance, polarization, and coverage per energy window."""
    from mattercu.rixs.evaluation import FROZEN_WINDOWS_EV, score_energy_windows

    e = np.asarray(eloss_ev, dtype=np.float64)
    pm = np.asarray(pred_mean, dtype=np.float64)
    rm = np.asarray(ref_spectrum, dtype=np.float64)
    if windows is None:
        windows = {
            **FROZEN_WINDOWS_EV,
            "low_energy": (0.05, 0.50),
            "dd_high_energy": (1.00, 2.50),
            "full_spectrum": (float(e[0]), float(e[-1])),
        }

    scores = score_energy_windows(e, pm, rm, windows=windows)
    total_pred_area = max(scores["full"]["predicted_area"], 1e-30)
    total_ref_area = max(scores["full"]["observed_area"], 1e-30)
    win_results: dict[str, WindowEvaluationMetrics] = {}

    for wname, (elo, ehi) in windows.items():
        mask = (e >= float(elo)) & (e <= float(ehi))
        if int(np.sum(mask)) < 3:
            continue
        ew = e[mask]
        pw = pm[mask]
        rw = rm[mask]
        p_pk = _resolved_peak_ev(ew, pw)
        r_pk = _resolved_peak_ev(ew, rw)
        pk_err = abs(p_pk - r_pk) * 1000.0 if (p_pk is not None and r_pk is not None) else None
        area_p = scores[wname]["predicted_area"] / total_pred_area
        area_r = scores[wname]["observed_area"] / total_ref_area
        rel_area = abs(area_p - area_r) / max(area_r, 1e-12)
        rmse = scores[wname]["rmse"]
        denom = float(np.linalg.norm(pw) * np.linalg.norm(rw))
        cos_sim = float(np.dot(pw, rw) / denom) if denom > 0.0 else 0.0

        cov68 = None
        cov95 = None
        if pred_std is not None:
            sw = np.asarray(pred_std, dtype=np.float64)[mask]
            cov68 = float(np.mean(np.abs(rw - pw) <= sw))
            cov95 = float(np.mean(np.abs(rw - pw) <= 1.96 * sw))

        win_results[wname] = WindowEvaluationMetrics(
            window_name=wname,
            energy_range_ev=(float(elo), float(ehi)),
            pred_peak_ev=p_pk,
            ref_peak_ev=r_pk,
            peak_error_mev=pk_err,
            relative_area_error=rel_area,
            rmse=rmse,
            cosine_similarity=cos_sim,
            coverage_68=cov68,
            coverage_95=cov95,
        )

    res_off = (float(resonance_pred_ev) - float(resonance_ref_ev)) if (resonance_pred_ev is not None and resonance_ref_ev is not None) else None
    pol_err = abs(float(pol_ratio_pred) - float(pol_ratio_ref)) if (pol_ratio_pred is not None and pol_ratio_ref is not None) else None
    return MultiWindowRIXSEvaluation(
        is_blind=bool(is_blind),
        windows=win_results,
        resonance_offset_ev=res_off,
        pol_ratio_error=pol_err,
        unsupported_channels=list(unsupported_channels),
        notes=notes,
    )


def run_ndnio2_transferability_blind_check(
    seed: int = 42,
    exposure_counts: float = 4000.0,
) -> dict[str, Any]:
    """Validate Mode A vs Mode C blind transferability on CHPC-parametrized NdNiO2 (`nio6_3d9_ct`).

    Mode A uses frozen CUHK CHPC QE + Wannier90 crystal field parameters (`1.8024, 1.5408, 1.5408,
    0.0, 1.4654` eV); Mode C constrains `ten_dq` and `delta_ct` exclusively via non-RIXS probes
    (XRD tetragonal strain, XAS ligand-satellite splitting, XPS core-line shift) without touching
    target RIXS, and evaluates against a held-out virtual CCD observation & frozen literature peaks.
    """
    chpc_cf = np.array([1.8024, 1.5408, 1.5408, 0.0, 1.4654], dtype=np.float64)
    lit_nd = DEFAULT_LITERATURE_ENTRIES["lu2021_ndnio2_l3"]
    om_grid = np.array([852.6, 853.0, 853.4], dtype=np.float64)
    eloss = np.linspace(0.10, 2.50, 97, dtype=np.float64)
    geom = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=150.0, theta_deg=20.0)
    eps_in = geom.polarization_in("sigma")
    eps_out = np.array([geom.polarization_out("pi"), geom.polarization_out("sigma")])

    def eval_nd_spectrum(ten_dq_ev: float, delta_ct_ev: float) -> tuple[np.ndarray, float]:
        cf = chpc_cf.copy()
        cf[1] = 1.5408 + (ten_dq_ev - 1.4654)
        cf[2] = 1.5408 + (ten_dq_ev - 1.4654)
        cf[4] = ten_dq_ev
        m = NiOClusterRIXSModel(
            model_type="nio6_3d9_ct",
            crystal_field_ev=cf,
            delta_ct_ev=float(delta_ct_ev),
            gamma_ev=0.30,
            edge_energy_ev=853.0,
        )
        xas = m.compute_xas(om_grid, eps_in, temperature_k=20.0)
        res_ev = float(om_grid[int(np.argmax(xas))])
        rixs = m.compute_rixs_2d([res_ev], eloss, eps_in, eps_out, intrinsic_fwhm_ev=0.05, temperature_k=20.0)[0]
        return rixs / max(float(trapezoid(rixs, eloss)), 1e-30), res_ev

    # Held-out blind ground truth + synthetic virtual CCD observation (distinct from CHPC Mode A point)
    true_tdq, true_dct = 1.58, 3.90
    truth_intrinsic, truth_res = eval_nd_spectrum(true_tdq, true_dct)
    det = VirtualDetectorModel(
        VirtualDetectorConfig(
            resolution_fwhm_mev=37.0,
            exposure_counts=float(exposure_counts),
            apply_self_absorption=True,
            theta_deg=20.0,
            two_theta_deg=150.0,
            seed=seed,
        )
    )
    virt_obs = det.forward(eloss, truth_intrinsic, already_instrument_broadened=False, draw_poisson=True, seed=seed)

    # Mode A: frozen CHPC ab-initio prediction (no sample probes, no target RIXS)
    mode_a_spec, mode_a_res = eval_nd_spectrum(1.4654, 4.20)
    mode_a_inst = det.forward(eloss, mode_a_spec, draw_poisson=False).instrument_spectrum
    mode_a_inst /= max(float(trapezoid(mode_a_inst, eloss)), 1e-30)
    ref_inst_norm = virt_obs.instrument_spectrum / max(float(trapezoid(virt_obs.instrument_spectrum, eloss)), 1e-30)

    # Mode C: independent auxiliary probes (XRD + XAS + XPS + oxygen stoichiometry), no RIXS
    prior = JointInversionPrior(
        parameter_names=("ten_dq_ev", "delta_ct_ev"),
        means=np.array([1.4654, 4.20], dtype=np.float64),
        stds=np.array([0.20, 0.50], dtype=np.float64),
        lower=np.array([0.90, 2.00], dtype=np.float64),
        upper=np.array([2.20, 6.50], dtype=np.float64),
    )
    probes = [
        AuxiliaryProbeMeasurement(
            name="xrd_t2g_split",
            probe="xrd",
            value=true_tdq + 0.005,
            sigma=0.025,
            forward_fn=lambda p: p["ten_dq_ev"],
            unit="eV",
        ),
        AuxiliaryProbeMeasurement(
            name="xas_ct_satellite",
            probe="xas",
            value=np.sqrt(true_dct ** 2 + 4.0 * 1.4 ** 2) - 0.01,
            sigma=0.10,
            forward_fn=lambda p: float(np.sqrt(p["delta_ct_ev"] ** 2 + 4.0 * 1.4 ** 2)),
            unit="eV",
        ),
        AuxiliaryProbeMeasurement(
            name="xps_ni2p_shift",
            probe="xps",
            value=0.35 * true_dct + 0.01,
            sigma=0.06,
            forward_fn=lambda p: 0.35 * p["delta_ct_ev"],
            unit="eV",
        ),
    ]
    inv_res = run_joint_inversion(prior, probes, sampler="importance_sampling", n_samples=250, seed=seed)

    rng = np.random.Generator(np.random.Philox(seed + 7))
    draw_idx = rng.choice(len(inv_res.samples), size=16, replace=True, p=inv_res.weights)
    mode_c_samples = []
    for i in draw_idx:
        tdq_i, dct_i = float(inv_res.samples[i, 0]), float(inv_res.samples[i, 1])
        sp_i, _ = eval_nd_spectrum(tdq_i, dct_i)
        inst_i = det.forward(eloss, sp_i, draw_poisson=False).instrument_spectrum
        mode_c_samples.append(inst_i / max(float(trapezoid(inst_i, eloss)), 1e-30))
    mode_c_arr = np.vstack(mode_c_samples)
    mode_c_mean = np.mean(mode_c_arr, axis=0)
    mode_c_std = np.std(mode_c_arr, axis=0, ddof=1)
    _, mode_c_res = eval_nd_spectrum(float(inv_res.posterior_mean[0]), float(inv_res.posterior_mean[1]))

    windows = {"dd_window": (1.00, 2.30), "full_spectrum": (float(eloss[0]), float(eloss[-1]))}
    eval_a = evaluate_multi_window_rixs(
        eloss, mode_a_inst, None, ref_inst_norm, windows=windows,
        resonance_pred_ev=mode_a_res, resonance_ref_ev=truth_res, is_blind=True,
        unsupported_channels=["nd_5d_itinerant_hybridization_continuum", "collective_magnon_channel_not_in_single_site"],
    )
    eval_c = evaluate_multi_window_rixs(
        eloss, mode_c_mean, mode_c_std, ref_inst_norm, windows=windows,
        resonance_pred_ev=mode_c_res, resonance_ref_ev=truth_res, is_blind=True,
        unsupported_channels=["nd_5d_itinerant_hybridization_continuum", "collective_magnon_channel_not_in_single_site"],
    )
    poisson_ll_a = poisson_ccd_log_likelihood(virt_obs.observed_counts, float(exposure_counts) * mode_a_inst + det.config.background_constant_counts)
    poisson_ll_c = poisson_ccd_log_likelihood(virt_obs.observed_counts, float(exposure_counts) * mode_c_mean + det.config.background_constant_counts)

    return {
        "material": "NdNiO2",
        "provenance": "synthetic_virtual_ccd_with_chpc_abinitio_params",
        "literature_reference_doi": lit_nd.doi,
        "literature_peaks_ev": list(lit_nd.reported_peaks_ev),
        "eloss_ev": eloss.tolist(),
        "truth_intrinsic": truth_intrinsic.tolist(),
        "truth_instrument": ref_inst_norm.tolist(),
        "observed_counts": virt_obs.observed_counts.tolist() if virt_obs.observed_counts is not None else [],
        "mode_a_instrument": mode_a_inst.tolist(),
        "mode_c_instrument_mean": mode_c_mean.tolist(),
        "mode_c_instrument_std": mode_c_std.tolist(),
        "mode_a_dd_rmse": eval_a.windows["dd_window"].rmse,
        "mode_c_dd_rmse": eval_c.windows["dd_window"].rmse,
        "mode_a_dd_peak_err_mev": eval_a.windows["dd_window"].peak_error_mev,
        "mode_c_dd_peak_err_mev": eval_c.windows["dd_window"].peak_error_mev,
        "mode_c_dd_coverage_95": eval_c.windows["dd_window"].coverage_95,
        "mode_a_poisson_log_lik": poisson_ll_a,
        "mode_c_poisson_log_lik": poisson_ll_c,
        "posterior_mean": inv_res.posterior_mean.tolist(),
        "posterior_std": inv_res.posterior_std.tolist(),
        "unsupported_channels": eval_c.unsupported_channels,
    }
