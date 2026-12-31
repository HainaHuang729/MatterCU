"""Fast beamline live QC, XAS pre-screening, incident-energy map analysis, and early-stopping triage.

Designed for ordinary single-polarization RIXS workflows without requiring paired
non-magnetic control spectra:
1. ``screen_xas_spots`` (in ``live_xas``): rapid XAS spot screening.
2. ``analyze_incident_energy_map`` (in ``live_emap``): incident-energy RIXS map
   Raman vs fluorescence classifier.
3. ``triage_live_frames`` (here) & ``render_live_report_html`` (in ``live_report``):
   single-polarization frame-by-frame QC, early stopping, and offline HTML dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from mattercu.constants import KB_MEV_PER_K
from ._live_common import (
    PHYSICAL_DISPERSION_CAVEAT,
    VALID_DECISIONS,
    VALID_EMAP_CLASSIFICATIONS,
    VALID_FRAME_MODES,
    VALID_XAS_MODES,
    VALID_XAS_STATUSES,
    _FWHM_FACTOR,
    _as_1d_float,
    _background_basis,
    _detect_flat_saturation,
    _elastic_voigt,
    _fit_elastic_center,
    _looks_like_poisson_counts,
    _moving_avg_3,
    _parabolic_peak,
    _second_diff_noise,
    _svd_covariance,
    _trace_hash,
)
from .live_emap import EMapAnalysis, EMapPointScore, EMapScanInput, analyze_incident_energy_map
from .live_report import render_live_report_html
from .live_xas import XASSpotInput, XASSpotScore, screen_xas_spots

__all__ = [
    "PHYSICAL_DISPERSION_CAVEAT",
    "VALID_DECISIONS",
    "VALID_EMAP_CLASSIFICATIONS",
    "VALID_FRAME_MODES",
    "VALID_XAS_MODES",
    "VALID_XAS_STATUSES",
    "XASSpotInput",
    "XASSpotScore",
    "screen_xas_spots",
    "EMapScanInput",
    "EMapPointScore",
    "EMapAnalysis",
    "analyze_incident_energy_map",
    "LiveFrameInput",
    "LiveFrameEstimate",
    "LiveTriageResult",
    "triage_live_frames",
    "render_live_report_html",
]


# ---------------------------------------------------------------------------
# 3. Single-Polarization Live Frame-by-Frame QC & Early Stopping (live)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveFrameInput:
    """One live acquisition frame (either incremental or cumulative)."""

    frame_id: str
    loss_mev: np.ndarray
    intensity: np.ndarray
    elapsed_s: float | None = None
    exposure_s: float | None = None
    i0: float | np.ndarray | None = None
    H: float | None = None
    K: float | None = None
    L: float | None = None
    sample: str | None = None
    polarization: str | None = None
    incident_ev: float | None = None
    two_theta_deg: float | None = None
    series_id: str | None = None


@dataclass(frozen=True)
class LiveFrameEstimate:
    """Diagnostics and single-spectrum fit metrics after ingesting one frame."""

    frame_index: int
    frame_id: str
    elapsed_s: float | None
    frame_exposure_s: float | None
    is_duplicate: bool
    duplicate_of: str | None
    excluded: bool
    i0_mean: float | None
    i0_ratio: float | None
    zero_shift_mev: float | None
    zero_shift_se_mev: float | None
    peak_mev: float | None
    peak_se_mev: float | None
    pole_mev: float | None
    gamma_mev: float | None
    magnetic_amplitude: float | None
    snr: float
    snr_per_sqrt_min: float | None
    elastic_to_target_ratio: float | None
    chi2_red: float | None
    delta_peak_mev: float | None
    fit_valid: bool
    flags: tuple[str, ...]
    cov_valid: bool = True
    zero_shift_status: str = "UNAVAILABLE"


@dataclass(frozen=True)
class LiveTriageResult:
    """End-to-end live QC summary, forecast, 4-way decision, and latest fit curves."""

    decision: str
    reasons: tuple[str, ...]
    detected_frame_mode: str
    requested_frame_mode: str
    n_frames_total: int
    n_frames_valid: int
    n_duplicates_skipped: int
    elapsed_s: float | None
    elapsed_min: float | None
    planned_minutes: float
    minutes_saved: float | None
    estimated_remaining_min: float | None
    sqrt_time_exponent: float | None
    latest_peak_mev: float | None
    latest_peak_se_mev: float | None
    latest_snr: float
    latest_snr_per_sqrt_min: float | None
    latest_elastic_to_target_ratio: float | None
    latest_chi2_red: float | None
    latest_delta_peak_mev: float | None
    latest_zero_shift_mev: float | None
    hygiene_flags: tuple[str, ...]
    physical_dispersion_caveat: str
    resolution_mev: float
    temperature_k: float
    target_window_mev: tuple[float, float]
    target_se_mev: float
    frames: tuple[LiveFrameEstimate, ...]
    loss_mev: np.ndarray
    cumulative_intensity: np.ndarray
    fit_total: np.ndarray
    fit_magnetic: np.ndarray
    fit_elastic: np.ndarray
    fit_background: np.ndarray
    fit_residual: np.ndarray
    has_timing: bool = True
    zero_shift_status: str = "UNAVAILABLE"
    latest_model_shift_mev: float | None = None
    cov_valid: bool = True


class _FastDHOConvolver:
    """Fast BLAS-free 1D resolution convolver for thermal DHO lineshapes."""

    def __init__(
        self,
        x_obs: np.ndarray,
        resolution_mev: float,
        temperature_k: float,
        target_window_mev: tuple[float, float],
    ) -> None:
        self.x_obs = x_obs
        self.resolution_mev = float(resolution_mev)
        self.temperature_k = float(temperature_k)
        self.sigma_res = self.resolution_mev / _FWHM_FACTOR

        pad = 4.2 * self.sigma_res
        lo = min(float(x_obs[0]) - pad, -pad)
        hi = float(x_obs[-1]) + pad
        span = hi - lo
        step = max(1.5, min(2.5, self.resolution_mev / 15.0))
        if span / step > 700:
            step = span / 700.0
        self.step = float(step)
        self.x_fine = np.arange(lo, hi + 0.5 * step, step, dtype=float)
        self.x_fine_sq = self.x_fine * self.x_fine

        # Compact normalized 1D Gaussian kernel on x_fine (pure C np.convolve, no BLAS threads).
        half_k = max(2, int(np.ceil(4.2 * self.sigma_res / step)))
        kx = np.arange(-half_k, half_k + 1, dtype=float) * step
        kern = np.exp(-0.5 * (kx / self.sigma_res) ** 2)
        self.kernel = kern / float(np.sum(kern))

        # Precompute linear interpolation indices from x_fine -> x_obs.
        u_obs = (x_obs - self.x_fine[0]) / step
        self.obs_idx = np.clip(u_obs.astype(int), 0, self.x_fine.size - 2)
        self.obs_frac = np.clip(u_obs - self.obs_idx, 0.0, 1.0)

        # Slice of x_fine covering the target window for smooth peak extraction.
        t_lo = max(0.0, float(target_window_mev[0]) - 0.5 * self.resolution_mev)
        t_hi = float(target_window_mev[1]) + 0.5 * self.resolution_mev
        i_lo = max(0, int(np.searchsorted(self.x_fine, t_lo, side="left")))
        i_hi = min(self.x_fine.size, int(np.searchsorted(self.x_fine, t_hi, side="right")) + 1)
        if i_hi - i_lo < 3:
            i_lo, i_hi = 0, self.x_fine.size
        self.pk_slice = slice(i_lo, i_hi)
        self.x_peak = self.x_fine[self.pk_slice]

        kbt = self.temperature_k * KB_MEV_PER_K
        xf = self.x_fine
        if kbt <= 0.0:
            self.b_fine = np.maximum(xf, 0.0)
        else:
            abs_x = np.abs(xf)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                b_pos = np.where(
                    abs_x > 1e-9,
                    abs_x / (-np.expm1(-np.minimum(abs_x / kbt, 700.0))),
                    kbt,
                )
                gain_atten = np.exp(np.maximum(np.minimum(xf, 0.0) / kbt, -700.0))
            self.b_fine = b_pos * gain_atten

    def _convolve_fine(self, w0: float, gamma: float) -> np.ndarray:
        denom = (self.x_fine_sq - w0 * w0) ** 2 + (2.0 * gamma * self.x_fine) ** 2
        raw = (2.0 * gamma * self.b_fine) / np.maximum(denom, 1e-18)
        return np.convolve(raw, self.kernel, mode="same")

    def convolved_unit(self, w0: float, gamma: float) -> tuple[np.ndarray, float]:
        conv = self._convolve_fine(w0, gamma)
        pk_curve = conv[self.pk_slice]
        idx = int(np.argmax(pk_curve))
        peak_e, peak_val = _parabolic_peak(self.x_peak, pk_curve, idx)
        norm = max(peak_val, float(np.max(pk_curve)), 1e-18)
        c0 = conv[self.obs_idx]
        obs_curve = (c0 + self.obs_frac * (conv[self.obs_idx + 1] - c0)) / norm
        return obs_curve, peak_e

    def peak_energy(self, w0: float, gamma: float) -> float:
        conv = self._convolve_fine(w0, gamma)
        pk_curve = conv[self.pk_slice]
        idx = int(np.argmax(pk_curve))
        peak_e, _ = _parabolic_peak(self.x_peak, pk_curve, idx)
        return peak_e

    def coarse_bank(
        self,
        w_vals: np.ndarray,
        g_vals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pairs_w = []
        pairs_g = []
        obs_list = []
        for w0 in w_vals:
            for g in g_vals:
                obs_curve, _ = self.convolved_unit(float(w0), float(g))
                obs_list.append(obs_curve)
                pairs_w.append(float(w0))
                pairs_g.append(float(g))
        return np.asarray(obs_list, dtype=float), np.asarray(pairs_w), np.asarray(pairs_g)


def _fit_single_spectrum_fast(
    x: np.ndarray,
    y: np.ndarray,
    *,
    convolver: _FastDHOConvolver,
    coarse_obs: np.ndarray,
    coarse_w: np.ndarray,
    coarse_g: np.ndarray,
    bg_basis: np.ndarray,
    resolution_mev: float,
    target_window_mev: tuple[float, float],
    sigma: np.ndarray,
    warm_start: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Fast resolution-convolved elastic + smooth background + DHO fit with scale-invariant SVD covariance."""
    t_lo, t_hi = float(target_window_mev[0]), float(target_window_mev[1])
    has_elastic = bool(x[0] <= 0.75 * resolution_mev and x[-1] >= -0.75 * resolution_mev)
    allow_delta0 = bool(has_elastic and x[0] <= -0.35 * resolution_mev)
    n_bg = bg_basis.shape[1]

    # Normalize linear intensity units so optimization and residuals are strictly scale-invariant.
    y_norm_scale = max(float(np.max(np.abs(y))), float(np.median(sigma)), 1e-30)
    y_s = y / y_norm_scale
    sigma_s = sigma / y_norm_scale
    inv_sig = 1.0 / np.maximum(sigma_s, 1e-30)
    yw = y_s * inv_sig
    el_nom = _elastic_voigt(x, resolution_mev, 0.0, 1.0, 0.05) if has_elastic else None

    # Vectorized coarse initialization via Schur-complement projection (avoids 50 LAPACK lstsq calls).
    base_cols = np.column_stack([el_nom, bg_basis]) if has_elastic else bg_basis
    bw = base_cols * inv_sig[:, None]
    btb = np.einsum("ij,ik->jk", bw, bw, optimize=False)
    btb[np.diag_indices_from(btb)] += 1e-12 * np.maximum(np.diag(btb), 1.0)
    bty = np.einsum("ij,i->j", bw, yw, optimize=False)
    base_coef0 = np.linalg.solve(btb, bty)
    y_perp = yw - np.einsum("ij,j->i", bw, base_coef0, optimize=False)
    rss_null = float(np.sum(y_perp * y_perp))

    mw = coarse_obs * inv_sig[None, :]  # (K, N)
    btm = np.einsum("ij,ki->jk", bw, mw, optimize=False)  # (p, K)
    proj_m = np.linalg.solve(btb, btm)  # (p, K)
    m_perp = mw - np.einsum("ij,jk->ki", bw, proj_m, optimize=False)  # (K, N)
    m_norm2 = np.maximum(np.sum(m_perp * m_perp, axis=1), 1e-30)
    m_dot_y = np.einsum("ki,i->k", m_perp, y_perp, optimize=False)
    amp_coarse = np.maximum(0.0, m_dot_y / m_norm2)
    rss_all = rss_null - amp_coarse * m_dot_y
    best_idx = int(np.argmin(rss_all))
    best_rss = float(rss_all[best_idx])
    w0_init = float(coarse_w[best_idx])
    g_init = float(coarse_g[best_idx])
    a_mag_init = float(amp_coarse[best_idx])
    base_init = base_coef0 - proj_m[:, best_idx] * a_mag_init

    if warm_start is not None:
        w_prev, g_prev = warm_start
        m_prev, _ = convolver.convolved_unit(w_prev, g_prev)
        mp_w = m_prev * inv_sig
        proj_p = np.linalg.solve(btb, np.einsum("ij,i->j", bw, mp_w, optimize=False))
        mp_perp = mp_w - np.einsum("ij,j->i", bw, proj_p, optimize=False)
        mp_n2 = max(float(np.sum(mp_perp * mp_perp)), 1e-30)
        mp_dy = float(np.sum(mp_perp * y_perp))
        amp_p = max(0.0, mp_dy / mp_n2)
        rss_p = rss_null - amp_p * mp_dy
        if rss_p <= best_rss * 1.02:
            w0_init, g_init = float(w_prev), float(g_prev)
            a_mag_init = float(amp_p)
            base_init = base_coef0 - proj_p * a_mag_init

    a_el_init = max(0.0, float(base_init[0])) if has_elastic else 0.0
    bg_init = base_init[1 : 1 + n_bg] if has_elastic else base_init[:n_bg]

    w0_lo = max(15.0, t_lo - 0.15 * resolution_mev)
    w0_hi = t_hi + 0.15 * resolution_mev
    g_lo = max(8.0, 0.15 * resolution_mev)
    g_hi = max(220.0, 0.90 * (t_hi - t_lo))
    w0_init = float(np.clip(w0_init, w0_lo + 1e-3, w0_hi - 1e-3))
    g_init = float(np.clip(g_init, g_lo + 1e-3, g_hi - 1e-3))

    # Build joint parameter vector.
    p0_list: list[float] = []
    lb_list: list[float] = []
    ub_list: list[float] = []
    el_shape_indices: list[int] = []
    if has_elastic:
        p0_list.append(a_el_init)
        lb_list.append(0.0)
        ub_list.append(np.inf)
        if allow_delta0:
            el_shape_indices.append(len(p0_list))
            p0_list.append(0.0)
            lb_list.append(-0.5 * resolution_mev)
            ub_list.append(0.5 * resolution_mev)
        el_shape_indices.extend([len(p0_list), len(p0_list) + 1])
        p0_list.extend([1.0, 0.05])
        lb_list.extend([0.85, 0.0])
        ub_list.extend([1.35, 0.45])
    p0_list.extend([float(v) for v in bg_init])
    lb_list.extend([-np.inf] * n_bg)
    ub_list.extend([np.inf] * n_bg)
    idx_amag = len(p0_list)
    idx_w0 = idx_amag + 1
    idx_g = idx_amag + 2
    p0_list.extend([a_mag_init, w0_init, g_init])
    lb_list.extend([0.0, w0_lo, g_lo])
    ub_list.extend([np.inf, w0_hi, g_hi])

    p0 = np.asarray(p0_list, dtype=float)
    lb = np.asarray(lb_list, dtype=float)
    ub = np.asarray(ub_list, dtype=float)

    # Small 1-entry caches avoid redundant Voigt / DHO evaluations during Jacobian steps.
    el_cache: list[Any] = [None, None]
    mag_cache: list[Any] = [None, None]

    def unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
        pos = 0
        if has_elastic:
            a_el = float(p[pos])
            pos += 1
            if allow_delta0:
                delta0 = float(p[pos])
                pos += 1
            else:
                delta0 = 0.0
            fwhm_scale = float(p[pos])
            eta = float(p[pos + 1])
            pos += 2
            el_key = (delta0, fwhm_scale, eta)
            if el_cache[0] != el_key:
                el_cache[0] = el_key
                el_cache[1] = _elastic_voigt(x, resolution_mev, delta0, fwhm_scale, eta)
            el_comp = a_el * el_cache[1]
        else:
            fwhm_scale, eta = 1.0, 0.0
            el_comp = np.zeros_like(x)
        bg_c = p[pos : pos + n_bg]
        pos += n_bg
        bg_comp = np.einsum("ij,j->i", bg_basis, bg_c, optimize=False)
        a_mag = float(p[pos])
        w0 = float(p[pos + 1])
        g = float(p[pos + 2])
        mag_key = (w0, g)
        if mag_cache[0] != mag_key:
            mag_cache[0] = mag_key
            mag_cache[1], _ = convolver.convolved_unit(w0, g)
        mag_comp = a_mag * mag_cache[1]
        return el_comp, bg_comp, mag_comp, fwhm_scale, eta, w0, g

    def residuals(p: np.ndarray) -> np.ndarray:
        el_comp, bg_comp, mag_comp, fwhm_scale, eta, _, _ = unpack(p)
        data_r = (el_comp + bg_comp + mag_comp - y_s) * inv_sig
        if has_elastic:
            priors = np.array([(fwhm_scale - 1.0) / 0.15, eta / 0.35], dtype=float)
            return np.concatenate([data_r, priors])
        return data_r

    fit = least_squares(
        residuals,
        p0,
        bounds=(lb, ub),
        method="trf",
        max_nfev=60,
        ftol=1e-5,
        xtol=1e-5,
        x_scale="jac",
    )

    el_comp_s, bg_comp_s, mag_comp_s, _, _, w0_hat, g_hat = unpack(fit.x)
    total_comp_s = el_comp_s + bg_comp_s + mag_comp_s
    data_resid_s = y_s - total_comp_s
    n_obs = x.size
    n_params = fit.x.size
    dof = max(1, n_obs - n_params)
    rss_w = float(np.sum((data_resid_s * inv_sig) ** 2))
    chi2_red = float(rss_w / dof)
    a_mag_hat_s = float(fit.x[idx_amag])
    a_el_hat_s = float(fit.x[0]) if has_elastic else 0.0
    peak_mev = float(convolver.peak_energy(w0_hat, g_hat))

    # Elastic-to-target ratio: elastic peak height vs fitted magnetic peak height.
    if has_elastic:
        el_peak_h_s = float(np.max(el_comp_s))
        if el_peak_h_s <= 0.0:
            el_mask = np.abs(x) <= 0.5 * resolution_mev
            el_peak_h_s = max(0.0, float(np.max(y_s[el_mask] - bg_comp_s[el_mask]))) if np.any(el_mask) else 0.0
        target_ref_s = max(a_mag_hat_s, float(np.median(sigma_s)) * 0.25, 1e-30)
        elastic_to_target = float(el_peak_h_s / target_ref_s)
    else:
        elastic_to_target = None

    # Joint Gauss-Newton covariance via column-scaled SVD with explicit rank-deficiency detection.
    y_scale_s = max(float(np.ptp(y_s)), float(np.median(sigma_s)), 1e-30)
    peak_se_mev: float | None = None
    snr = 0.0
    cov_valid = False
    fit_valid = False

    if a_mag_hat_s > 1e-6 * y_scale_s:
        jac = np.asarray(fit.jac, dtype=float)
        # If elastic amplitude hit 0 boundary (e.g. pre-subtracted spectrum), exclude inactive
        # elastic-shape nuisance parameters whose Jacobian columns are identically zero.
        if has_elastic and a_el_hat_s <= 1e-8 * y_scale_s:
            active_cols = [i for i in range(n_params) if i not in el_shape_indices]
        else:
            active_cols = list(range(n_params))
        pos_map = {orig_i: new_i for new_i, orig_i in enumerate(active_cols)}
        jac_act = jac[:, active_cols]
        sigma2 = max(1.0, chi2_red)
        cov, cov_ok = _svd_covariance(jac_act, sigma2=sigma2, s_rel_tol=1e-7, max_cond=1e8)

        if cov_ok and cov is not None:
            i_a = pos_map[idx_amag]
            i_w = pos_map[idx_w0]
            i_g = pos_map[idx_g]
            var_a = float(cov[i_a, i_a])
            if np.isfinite(var_a) and var_a > 0.0:
                se_a_s = float(np.sqrt(var_a))
                snr = float(a_mag_hat_s / se_a_s)

                eps_w = 0.5
                eps_g = 0.5
                dp_dw = (
                    convolver.peak_energy(w0_hat + eps_w, g_hat)
                    - convolver.peak_energy(max(5.0, w0_hat - eps_w), g_hat)
                ) / (w0_hat + eps_w - max(5.0, w0_hat - eps_w))
                dp_dg = (
                    convolver.peak_energy(w0_hat, g_hat + eps_g)
                    - convolver.peak_energy(w0_hat, max(2.0, g_hat - eps_g))
                ) / (g_hat + eps_g - max(2.0, g_hat - eps_g))
                grad = np.array([dp_dw, dp_dg], dtype=float)
                cov_wg = cov[np.ix_([i_w, i_g], [i_w, i_g])]
                var_pk = float(grad @ cov_wg @ grad)
                if np.isfinite(var_pk) and var_pk > 0.0:
                    peak_se_mev = float(np.sqrt(var_pk))
                    cov_valid = True

        in_window = (t_lo - 5.0) <= peak_mev <= (t_hi + 5.0)
        fit_valid = bool(
            fit.success
            and cov_valid
            and peak_se_mev is not None
            and np.isfinite(peak_se_mev)
            and peak_se_mev > 0.0
            and snr >= 2.0
            and in_window
        )

    el_comp = el_comp_s * y_norm_scale
    bg_comp = bg_comp_s * y_norm_scale
    mag_comp = mag_comp_s * y_norm_scale
    total_comp = total_comp_s * y_norm_scale
    data_resid = data_resid_s * y_norm_scale
    a_mag_hat = a_mag_hat_s * y_norm_scale

    return dict(
        peak_mev=peak_mev if a_mag_hat_s > 1e-6 * y_scale_s else None,
        peak_se_mev=peak_se_mev,
        pole_mev=w0_hat if a_mag_hat_s > 1e-6 * y_scale_s else None,
        gamma_mev=g_hat if a_mag_hat_s > 1e-6 * y_scale_s else None,
        magnetic_amplitude=a_mag_hat,
        snr=float(snr),
        elastic_to_target_ratio=elastic_to_target,
        chi2_red=float(chi2_red),
        rss_w=float(rss_w),
        cov_valid=bool(cov_valid),
        fit_valid=bool(fit_valid),
        total=total_comp,
        magnetic=mag_comp,
        elastic=el_comp,
        background=bg_comp,
        residual=data_resid,
    )


def _fit_competing_phonon_model(
    x: np.ndarray,
    y: np.ndarray,
    *,
    convolver: _FastDHOConvolver,
    coarse_obs: np.ndarray,
    coarse_w: np.ndarray,
    coarse_g: np.ndarray,
    bg_basis: np.ndarray,
    resolution_mev: float,
    target_window_mev: tuple[float, float],
    sigma: np.ndarray,
    single_fit: Mapping[str, Any],
) -> dict[str, Any]:
    """Run a fast competing elastic + background + [40,95] meV phonon/shoulder + DHO check.

    Detects when an unmodeled low-energy phonon/shoulder biases the single-DHO peak or
    masquerades as a converged magnetic peak before permitting ``STOP_ENOUGH``.
    """
    peak_no_ph = single_fit.get("peak_mev")
    peak_se_no_ph = single_fit.get("peak_se_mev")
    rss_w_no_ph = float(single_fit.get("rss_w", np.inf))
    chi2_no_ph = float(single_fit.get("chi2_red", 1.0))
    if peak_no_ph is None or peak_se_no_ph is None or not np.isfinite(rss_w_no_ph):
        return dict(phonon_ambiguous=False, model_shift_mev=None, peak_with_ph=None)

    t_lo, t_hi = float(target_window_mev[0]), float(target_window_mev[1])
    if t_hi < 90.0:
        return dict(phonon_ambiguous=False, model_shift_mev=None, peak_with_ph=None)

    has_elastic = bool(x[0] <= 0.75 * resolution_mev and x[-1] >= -0.75 * resolution_mev)
    allow_delta0 = bool(has_elastic and x[0] <= -0.35 * resolution_mev)
    n_bg = bg_basis.shape[1]

    y_norm_scale = max(float(np.max(np.abs(y))), float(np.median(sigma)), 1e-30)
    y_s = y / y_norm_scale
    sigma_s = sigma / y_norm_scale
    inv_sig = 1.0 / np.maximum(sigma_s, 1e-30)
    yw = y_s * inv_sig

    sigma_res = resolution_mev / _FWHM_FACTOR
    ph_lo, ph_hi = 40.0, 95.0
    sig_ph_lo = max(0.5 * sigma_res, 10.0)
    sig_ph_hi = max(1.6 * sigma_res, 38.0)

    w0_lo_full = max(15.0, t_lo - 0.15 * resolution_mev)
    w0_hi = t_hi + 0.15 * resolution_mev
    g_lo = max(8.0, 0.15 * resolution_mev)
    g_hi = max(220.0, 0.90 * (t_hi - t_lo))

    el_nom = _elastic_voigt(x, resolution_mev, 0.0, 1.0, 0.05) if has_elastic else None
    coarse_pk = np.array(
        [convolver.peak_energy(float(w), float(g)) for w, g in zip(coarse_w, coarse_g)],
        dtype=float,
    )

    def _run_branch(
        w0_min_bound: float,
        c_ph_list: Sequence[float],
        sig_ph_list: Sequence[float],
        *,
        min_peak_bound: float | None = None,
        max_g_over_w0: float | None = None,
    ) -> dict[str, Any] | None:
        if w0_min_bound >= w0_hi - 2.0:
            return None
        sub_mask = coarse_w >= w0_min_bound
        if min_peak_bound is not None:
            sub_mask = sub_mask & (coarse_pk >= min_peak_bound)
        if not np.any(sub_mask):
            sub_mask = coarse_w >= w0_min_bound
        if not np.any(sub_mask):
            sub_mask = np.ones(coarse_w.size, dtype=bool)
        sub_obs = coarse_obs[sub_mask]
        sub_w = coarse_w[sub_mask]
        sub_g = coarse_g[sub_mask]
        mw = sub_obs * inv_sig[None, :]

        best_init: tuple[float, ...] | None = None
        best_init_rss = np.inf
        for c_try in c_ph_list:
            for s_try in sig_ph_list:
                ph_u = np.exp(-0.5 * ((x - c_try) / s_try) ** 2)
                base_cols = (
                    np.column_stack([el_nom, bg_basis, ph_u])
                    if has_elastic
                    else np.column_stack([bg_basis, ph_u])
                )
                bw = base_cols * inv_sig[:, None]
                btb = np.einsum("ij,ik->jk", bw, bw, optimize=False)
                btb[np.diag_indices_from(btb)] += 1e-12 * np.maximum(np.diag(btb), 1.0)
                bty = np.einsum("ij,i->j", bw, yw, optimize=False)
                base_c0 = np.linalg.solve(btb, bty)
                y_perp = yw - np.einsum("ij,j->i", bw, base_c0, optimize=False)
                rss0 = float(np.sum(y_perp * y_perp))

                btm = np.einsum("ij,ki->jk", bw, mw, optimize=False)
                proj_m = np.linalg.solve(btb, btm)
                m_perp = mw - np.einsum("ij,jk->ki", bw, proj_m, optimize=False)
                m_n2 = np.maximum(np.sum(m_perp * m_perp, axis=1), 1e-30)
                m_dy = np.einsum("ki,i->k", m_perp, y_perp, optimize=False)
                amp_c = np.maximum(0.0, m_dy / m_n2)
                rss_c = rss0 - amp_c * m_dy
                idx_b = int(np.argmin(rss_c))
                if float(rss_c[idx_b]) < best_init_rss:
                    best_init_rss = float(rss_c[idx_b])
                    a_m0 = float(amp_c[idx_b])
                    b_init = base_c0 - proj_m[:, idx_b] * a_m0
                    a_el0 = max(0.0, float(b_init[0])) if has_elastic else 0.0
                    bg0 = b_init[1 : 1 + n_bg] if has_elastic else b_init[:n_bg]
                    a_ph0 = max(0.0, float(b_init[-1]))
                    best_init = (
                        a_el0,
                        tuple(float(v) for v in bg0),
                        a_ph0,
                        float(c_try),
                        float(s_try),
                        a_m0,
                        float(sub_w[idx_b]),
                        float(sub_g[idx_b]),
                    )

        if best_init is None:
            return None
        a_el0, bg0_tup, a_ph0, c_ph0, s_ph0, a_m0, w0_0, g_0 = best_init
        w0_0 = float(np.clip(w0_0, w0_min_bound + 1e-3, w0_hi - 1e-3))
        c_ph0 = float(np.clip(c_ph0, ph_lo + 1e-3, ph_hi - 1e-3))
        s_ph0 = float(np.clip(s_ph0, sig_ph_lo + 1e-3, sig_ph_hi - 1e-3))
        use_ratio = max_g_over_w0 is not None
        if use_ratio:
            gr_lo = max(0.08, g_lo / max(w0_hi, 1.0))
            gr_hi = float(max_g_over_w0)
            g_param0 = float(np.clip(g_0 / max(w0_0, 1.0), gr_lo + 1e-3, gr_hi - 1e-3))
            g_param_lo, g_param_hi = gr_lo, gr_hi
        else:
            g_param0 = float(np.clip(g_0, g_lo + 1e-3, g_hi - 1e-3))
            g_param_lo, g_param_hi = g_lo, g_hi

        p0_list: list[float] = []
        lb_list: list[float] = []
        ub_list: list[float] = []
        if has_elastic:
            p0_list.append(a_el0)
            lb_list.append(0.0)
            ub_list.append(np.inf)
            if allow_delta0:
                p0_list.append(0.0)
                lb_list.append(-0.5 * resolution_mev)
                ub_list.append(0.5 * resolution_mev)
            p0_list.extend([1.0, 0.05])
            lb_list.extend([0.85, 0.0])
            ub_list.extend([1.35, 0.45])
        p0_list.extend(bg0_tup)
        lb_list.extend([-np.inf] * n_bg)
        ub_list.extend([np.inf] * n_bg)
        idx_aph = len(p0_list)
        p0_list.extend([a_ph0, c_ph0, s_ph0])
        lb_list.extend([0.0, ph_lo, sig_ph_lo])
        ub_list.extend([np.inf, ph_hi, sig_ph_hi])
        idx_amag = len(p0_list)
        p0_list.extend([a_m0, w0_0, g_param0])
        lb_list.extend([0.0, w0_min_bound, g_param_lo])
        ub_list.extend([np.inf, w0_hi, g_param_hi])

        el_cache: list[Any] = [None, None]
        mag_cache: list[Any] = [None, None]

        def unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
            pos = 0
            if has_elastic:
                a_el = float(p[pos])
                pos += 1
                delta0 = float(p[pos]) if allow_delta0 else 0.0
                if allow_delta0:
                    pos += 1
                fscale = float(p[pos])
                eta = float(p[pos + 1])
                pos += 2
                ek = (delta0, fscale, eta)
                if el_cache[0] != ek:
                    el_cache[0] = ek
                    el_cache[1] = _elastic_voigt(x, resolution_mev, delta0, fscale, eta)
                el_u = el_cache[1]
                el_c = a_el * el_u
            else:
                fscale, eta = 1.0, 0.0
                el_u = np.zeros_like(x)
                el_c = np.zeros_like(x)
            bg_c = np.einsum("ij,j->i", bg_basis, p[pos : pos + n_bg], optimize=False)
            pos += n_bg
            a_ph, c_ph, s_ph = float(p[pos]), float(p[pos + 1]), float(p[pos + 2])
            ph_u = np.exp(-0.5 * ((x - c_ph) / s_ph) ** 2)
            ph_c = a_ph * ph_u
            pos += 3
            a_mag, w0 = float(p[pos]), float(p[pos + 1])
            g = float(p[pos + 2] * w0) if use_ratio else float(p[pos + 2])
            mk = (w0, g)
            if mag_cache[0] != mk:
                mag_cache[0] = mk
                mag_cache[1], _ = convolver.convolved_unit(w0, g)
            mag_c = a_mag * mag_cache[1]
            return el_c, bg_c, ph_c, mag_c, el_u, fscale, eta, w0, g

        def res_fn(p: np.ndarray) -> np.ndarray:
            el_c, bg_c, ph_c, mag_c, _, fscale, eta, _, _ = unpack(p)
            dr = (el_c + bg_c + ph_c + mag_c - y_s) * inv_sig
            if has_elastic:
                return np.concatenate([dr, np.array([(fscale - 1.0) / 0.15, eta / 0.35], dtype=float)])
            return dr

        fit2 = least_squares(
            res_fn,
            np.asarray(p0_list, dtype=float),
            bounds=(np.asarray(lb_list, dtype=float), np.asarray(ub_list, dtype=float)),
            method="trf",
            max_nfev=65,
            ftol=1e-5,
            xtol=1e-5,
            x_scale="jac",
        )
        el_c, bg_c, ph_c, mag_c, el_u, _, _, w0_2, g_2 = unpack(fit2.x)
        tot_c = el_c + bg_c + ph_c + mag_c
        rss_w_2 = float(np.sum(((y_s - tot_c) * inv_sig) ** 2))
        dof_2 = max(1, x.size - fit2.x.size)
        chi2_2 = float(rss_w_2 / dof_2)
        a_ph_2 = float(fit2.x[idx_aph])
        c_ph_2 = float(fit2.x[idx_aph + 1])
        s_ph_2 = float(fit2.x[idx_aph + 2])
        a_mag_2 = float(fit2.x[idx_amag])
        peak_2 = float(convolver.peak_energy(w0_2, g_2))

        # Measure significance of the magnetic component above elastic + bg + phonon alone.
        ph_u_2 = np.exp(-0.5 * ((x - c_ph_2) / s_ph_2) ** 2)
        null2_cols = (
            np.column_stack([el_u, bg_basis, ph_u_2])
            if has_elastic
            else np.column_stack([bg_basis, ph_u_2])
        )
        nw = null2_cols * inv_sig[:, None]
        ntn = np.einsum("ij,ik->jk", nw, nw, optimize=False)
        ntn[np.diag_indices_from(ntn)] += 1e-12 * np.maximum(np.diag(ntn), 1.0)
        c_null2 = np.linalg.solve(ntn, np.einsum("ij,i->j", nw, yw, optimize=False))
        # Clamp nonnegative amplitudes (a_el and a_ph) in null2 check.
        if has_elastic and c_null2[0] < 0.0:
            c_null2[0] = 0.0
        if c_null2[-1] < 0.0:
            c_null2[-1] = 0.0
        y_null2_w = np.einsum("ij,j->i", nw, c_null2, optimize=False)
        rss_ph_only = float(np.sum((yw - y_null2_w) ** 2))
        mag_2_z = float(np.sqrt(max(0.0, rss_ph_only - rss_w_2) / max(1.0, chi2_2)))

        return dict(
            rss_w=rss_w_2,
            chi2_red=chi2_2,
            peak_with_ph=peak_2,
            a_ph=a_ph_2,
            c_ph=c_ph_2,
            a_mag=a_mag_2,
            mag_z=mag_2_z,
        )

    c_ph_grid = [50.0, 65.0, 80.0]
    if 42.0 <= float(peak_no_ph) <= 92.0:
        c_ph_grid.append(float(peak_no_ph))
    sig_ph_grid = [
        float(np.clip(0.85 * sigma_res, sig_ph_lo, sig_ph_hi)),
        float(np.clip(1.20 * sigma_res, sig_ph_lo, sig_ph_hi)),
    ]

    branches: list[dict[str, Any]] = []
    # Branch 1: high-energy magnetic split (bound g/w0 <= 0.58 and w0 >= 100 so DHO cannot collapse
    # back onto the 40-85 meV phonon via heavy damping).
    b1 = _run_branch(
        max(100.0, t_lo),
        c_ph_grid,
        sig_ph_grid,
        min_peak_bound=90.0,
        max_g_over_w0=0.58,
    )
    if b1 is not None:
        branches.append(b1)
    # Branch 2: unrestricted pull-correction branch (discovers shoulder pulling an existing magnetic peak).
    if float(peak_no_ph) >= 85.0:
        b2 = _run_branch(w0_lo_full, c_ph_grid, sig_ph_grid)
        if b2 is not None:
            branches.append(b2)

    if not branches:
        return dict(phonon_ambiguous=False, model_shift_mev=0.0, peak_with_ph=float(peak_no_ph))

    shift_thresh = max(8.0, 2.0 * float(peak_se_no_ph))
    y_scale_s = max(float(np.ptp(y_s)), float(np.median(sigma_s)), 1e-30)

    best_overall = min(branches, key=lambda b: b["rss_w"])
    triggered_candidates: list[dict[str, Any]] = []
    for br in branches:
        rss_2 = float(br["rss_w"])
        chi2_2 = float(br["chi2_red"])
        peak_2 = float(br["peak_with_ph"])
        a_ph_2 = float(br["a_ph"])
        a_mag_2 = float(br["a_mag"])
        mag_z = float(br["mag_z"])

        delta_rss = max(0.0, rss_w_no_ph - rss_2)
        delta_rss_frac = float(delta_rss / max(rss_w_no_ph, 1e-12))
        delta_chi2 = float(delta_rss / max(1.0, min(chi2_no_ph, chi2_2)))
        model_shift = float(abs(peak_2 - float(peak_no_ph)))

        has_both_components = (
            a_ph_2 > 1e-5 * y_scale_s
            and a_mag_2 > 1e-5 * y_scale_s
            and mag_z >= 2.0
        )
        # Condition (a): adding phonon/shoulder materially improves fit AND shifts magnetic peak.
        cond_a = (
            has_both_components
            and (delta_rss_frac > 0.08 or delta_chi2 > 4.0)
            and model_shift > shift_thresh
        )
        # Condition (b): single-DHO sits in phonon overlap zone (<85 meV) AND competing two-component
        # fit finds a distinct higher-energy magnetic peak with comparable or better fit quality.
        cond_b = (
            float(peak_no_ph) < 85.0
            and has_both_components
            and peak_2 >= 80.0
            and (peak_2 - float(peak_no_ph)) > shift_thresh
            and rss_2 <= rss_w_no_ph + 2.0 * max(1.0, chi2_no_ph)
        )
        if cond_a or cond_b:
            triggered_candidates.append(
                dict(
                    br,
                    delta_rss_frac=delta_rss_frac,
                    delta_chi2=delta_chi2,
                    model_shift_mev=model_shift,
                )
            )

    if triggered_candidates:
        chosen = min(triggered_candidates, key=lambda b: b["rss_w"])
        return dict(
            phonon_ambiguous=True,
            model_shift_mev=float(chosen["model_shift_mev"]),
            peak_with_ph=float(chosen["peak_with_ph"]),
            delta_chi2=float(chosen["delta_chi2"]),
            delta_rss_frac=float(chosen["delta_rss_frac"]),
            phonon_center_mev=float(chosen["c_ph"]),
        )

    shift_best = (
        float(abs(float(best_overall["peak_with_ph"]) - float(peak_no_ph)))
        if float(best_overall["a_mag"]) > 1e-5 * y_scale_s
        else 0.0
    )
    return dict(
        phonon_ambiguous=False,
        model_shift_mev=shift_best,
        peak_with_ph=float(best_overall["peak_with_ph"]),
    )


def _opt_float(val: Any, name: str) -> float | None:
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite.")
    return f


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _coerce_live_frame(item: LiveFrameInput | Mapping[str, Any], index: int) -> LiveFrameInput:
    if isinstance(item, LiveFrameInput):
        frame = item
    elif isinstance(item, Mapping):
        elapsed_raw = item.get("elapsed_s") if item.get("elapsed_s") is not None else item.get("time_s")
        exposure_raw = item.get("exposure_s") if item.get("exposure_s") is not None else item.get("live_s")
        h_raw = item.get("H") if item.get("H") is not None else item.get("h")
        k_raw = item.get("K") if item.get("K") is not None else item.get("k")
        l_raw = item.get("L") if item.get("L") is not None else item.get("l")
        ei_raw = item.get("incident_ev") if item.get("incident_ev") is not None else item.get("incident_energy_ev")
        tt_raw = item.get("two_theta_deg") if item.get("two_theta_deg") is not None else item.get("scattering_angle_deg")
        frame = LiveFrameInput(
            frame_id=str(item.get("frame_id", f"frame_{index + 1:03d}")),
            loss_mev=np.asarray(item["loss_mev"], dtype=float),
            intensity=np.asarray(item["intensity"], dtype=float),
            elapsed_s=_opt_float(elapsed_raw, "elapsed_s"),
            exposure_s=_opt_float(exposure_raw, "exposure_s"),
            i0=item.get("i0"),
            H=_opt_float(h_raw, "H"),
            K=_opt_float(k_raw, "K"),
            L=_opt_float(l_raw, "L"),
            sample=_opt_str(item.get("sample")),
            polarization=_opt_str(item.get("polarization")),
            incident_ev=_opt_float(ei_raw, "incident_ev"),
            two_theta_deg=_opt_float(tt_raw, "two_theta_deg"),
            series_id=_opt_str(item.get("series_id")),
        )
    else:
        raise TypeError("Each frame must be a LiveFrameInput or mapping.")
    frame_id = frame.frame_id.strip()
    if not frame_id:
        raise ValueError("frame_id must be non-empty.")
    loss = _as_1d_float(frame.loss_mev, f"{frame_id}.loss_mev")
    inten = _as_1d_float(frame.intensity, f"{frame_id}.intensity")
    if loss.shape != inten.shape or loss.size < 12:
        raise ValueError(f"{frame_id}: need at least 12 matching loss_mev and intensity bins.")
    if frame.elapsed_s is not None and (not np.isfinite(frame.elapsed_s) or frame.elapsed_s <= 0.0):
        raise ValueError(f"{frame_id}: elapsed_s must be finite and positive.")
    if frame.exposure_s is not None and (not np.isfinite(frame.exposure_s) or frame.exposure_s <= 0.0):
        raise ValueError(f"{frame_id}: exposure_s must be finite and positive.")
    i0_val = frame.i0
    if i0_val is not None:
        if np.ndim(i0_val) == 0:
            i0_val = float(i0_val)
        else:
            i0_val = _as_1d_float(i0_val, f"{frame_id}.i0")
            if i0_val.shape != loss.shape:
                raise ValueError(f"{frame_id}: array i0 must match loss_mev length.")
    return LiveFrameInput(
        frame_id=frame_id,
        loss_mev=loss,
        intensity=inten,
        elapsed_s=frame.elapsed_s,
        exposure_s=frame.exposure_s,
        i0=i0_val,
        H=_opt_float(frame.H, f"{frame_id}.H"),
        K=_opt_float(frame.K, f"{frame_id}.K"),
        L=_opt_float(frame.L, f"{frame_id}.L"),
        sample=_opt_str(frame.sample),
        polarization=_opt_str(frame.polarization),
        incident_ev=_opt_float(frame.incident_ev, f"{frame_id}.incident_ev"),
        two_theta_deg=_opt_float(frame.two_theta_deg, f"{frame_id}.two_theta_deg"),
        series_id=_opt_str(frame.series_id),
    )


def _validate_live_metadata(frames: Sequence[LiveFrameInput]) -> None:
    """Refuse to merge frames acquired at distinct momenta or instrument settings."""
    if len(frames) <= 1:
        return

    # Momentum (H, K, L) check with 1e-4 r.l.u. tolerance.
    q_mismatches: list[str] = []
    for axis in ("H", "K", "L"):
        vals = [getattr(f, axis) for f in frames if getattr(f, axis) is not None]
        if vals:
            if len(vals) != len(frames):
                q_mismatches.append(f"{axis} missing on some frames")
            elif (max(vals) - min(vals)) > 1e-4:
                q_mismatches.append(f"{axis} spans [{min(vals):.5g}, {max(vals):.5g}]")
    if q_mismatches:
        raise ValueError(
            "Refusing to merge frames with mismatched momentum (H, K, L) as one live spot: "
            + "; ".join(q_mismatches)
            + ". Run live triage separately for each momentum point."
        )

    for field, tol in (("incident_ev", 1e-3), ("two_theta_deg", 1e-3)):
        vals = [getattr(f, field) for f in frames if getattr(f, field) is not None]
        if vals:
            if len(vals) != len(frames) or (max(vals) - min(vals)) > tol:
                raise ValueError(
                    f"Refusing to merge frames with mismatched {field} as one live spot "
                    f"(values span [{min(vals):.5g}, {max(vals):.5g}])."
                )

    for field, case_fold in (("sample", False), ("polarization", True), ("series_id", False)):
        raw_vals = [getattr(f, field) for f in frames if getattr(f, field) is not None]
        if raw_vals:
            norm_vals = {v.lower() if case_fold else v for v in raw_vals}
            if len(raw_vals) != len(frames) or len(norm_vals) > 1:
                raise ValueError(
                    f"Refusing to merge frames with mismatched {field} as one live spot: "
                    f"{sorted(set(raw_vals))}."
                )


def _is_nonneg_integer_array(y: np.ndarray) -> bool:
    return bool(
        y.size > 0
        and np.isfinite(y).all()
        and float(np.min(y)) >= 0.0
        and np.allclose(y, np.round(y), atol=1e-6, rtol=0.0)
    )


def _detect_frame_mode(unique_frames: Sequence[LiveFrameInput]) -> tuple[str, bool, str]:
    """Auto-detect whether unique valid frames are cumulative sums, incremental, or ambiguous.

    Returns ``(mode, is_ambiguous, detail)`` where ``mode`` is ``"cumulative"`` or
    ``"incremental"``. When ``is_ambiguous`` is True, callers must avoid double-counting
    and forbid ``STOP_ENOUGH``.
    """
    if len(unique_frames) <= 1:
        return "cumulative", False, ""
    ys = [f.intensity for f in unique_frames]
    totals = np.array([float(np.sum(np.maximum(y, 0.0))) for y in ys], dtype=float)
    if float(np.max(totals)) <= 0.0:
        return "cumulative", True, "All frames have zero positive intensity."

    is_int_counts = all(_is_nonneg_integer_array(y) for y in ys)

    # Evaluate bin-wise non-decreasing consistency on ACTIVE/POSITIVE bins only,
    # avoiding false 95% monotonicity from shared zero bins in sparse Poisson frames.
    nondec_active_list: list[float] = []
    n_prev_pos_list: list[int] = []
    n_changed_list: list[int] = []
    any_int_decrease = False
    for y_prev, y_curr in zip(ys[:-1], ys[1:]):
        pair_scale = max(
            float(np.max(np.abs(y_prev))),
            float(np.max(np.abs(y_curr))),
            1e-30,
        )
        tol = 1e-6 * pair_scale
        active = (y_prev > tol) | (y_curr > tol)
        prev_pos = y_prev > tol
        changed = np.abs(y_curr - y_prev) > tol
        n_prev_pos_list.append(int(np.sum(prev_pos)))
        n_changed_list.append(int(np.sum(changed)))
        if np.any(active):
            nondec_active_list.append(float(np.mean(y_curr[active] >= y_prev[active] - tol)))
        else:
            nondec_active_list.append(0.5)
        if is_int_counts and np.any(y_curr < y_prev - 1e-6):
            any_int_decrease = True

    min_nondec = min(nondec_active_list)
    mean_nondec = float(np.mean(nondec_active_list))
    max_nondec = max(nondec_active_list)
    total_prev_pos = sum(n_prev_pos_list)
    total_changed = sum(n_changed_list)

    if is_int_counts:
        totals_monotone = bool(np.all(np.diff(totals) >= 0.0))
    else:
        totals_monotone = bool(np.all(np.diff(totals) >= -0.01 * np.maximum(totals[:-1], 1e-30)))
    totals_any_drop = bool(np.any(np.diff(totals) < -0.02 * np.maximum(totals[:-1], 1e-30)))

    # Timing evidence (gated by Poisson relative noise so tiny-count CVs aren't over-interpreted).
    timing_favors_cum = False
    timing_favors_inc = False
    has_elapsed = all(f.elapsed_s is not None for f in unique_frames)
    has_exposure = all(f.exposure_s is not None for f in unique_frames)
    count_cv_ok = (not is_int_counts) or (float(np.min(totals)) >= 25.0)
    if has_elapsed and count_cv_ok:
        el = np.array([float(f.elapsed_s) for f in unique_frames], dtype=float)
        if np.all(np.diff(el) > 0.0) and float(el[-1] / max(el[0], 1e-12)) >= 1.05:
            dt = np.diff(el, prepend=0.0)
            rate_cum = totals / el
            rate_inc = totals / dt
            cv_cum = float(np.std(rate_cum) / max(np.mean(rate_cum), 1e-30))
            cv_inc = float(np.std(rate_inc) / max(np.mean(rate_inc), 1e-30))
            if cv_cum < 0.75 * cv_inc and cv_cum <= 0.25:
                timing_favors_cum = True
            elif cv_inc < 0.75 * cv_cum and cv_inc <= 0.25:
                timing_favors_inc = True
    elif has_exposure and count_cv_ok:
        exp = np.array([float(f.exposure_s) for f in unique_frames], dtype=float)
        cum_exp = np.cumsum(exp)
        rate_cum = totals / cum_exp
        rate_inc = totals / exp
        cv_cum = float(np.std(rate_cum) / max(np.mean(rate_cum), 1e-30))
        cv_inc = float(np.std(rate_inc) / max(np.mean(rate_inc), 1e-30))
        if cv_cum < 0.75 * cv_inc and cv_cum <= 0.25:
            timing_favors_cum = True
        elif cv_inc < 0.75 * cv_cum and cv_inc <= 0.25:
            timing_favors_inc = True

    # 1. Clear cumulative: monotonically non-decreasing totals AND >= 90% active bins non-decreasing
    # (no artificial 30-35% total jump required!).
    if totals_monotone and min_nondec >= 0.90:
        if timing_favors_inc and not timing_favors_cum:
            # Growing-exposure incremental frames can have rising totals; real Poisson increments
            # still show bin decreases, whereas strictly non-decreasing bins contradict timing.
            if any_int_decrease or min_nondec < 0.995:
                return "incremental", False, ""
            return (
                "cumulative",
                True,
                "Bins are >=99.5% non-decreasing while frame totals track per-frame exposure; specify --frame-mode.",
            )
        enough_evidence = (total_prev_pos >= 8 and total_changed >= 4) or timing_favors_cum
        if enough_evidence:
            return "cumulative", False, ""
        return (
            "cumulative",
            True,
            "Ultra-low-count frames lack enough active/changing bins to separate cumulative vs incremental.",
        )

    # 2. Clear incremental: active bins both rise and fall substantially.
    if max_nondec <= 0.78 or mean_nondec <= 0.72 or (totals_any_drop and min_nondec < 0.85):
        if timing_favors_cum and not timing_favors_inc and totals_monotone:
            return (
                "cumulative",
                True,
                "Totals track elapsed_s like cumulative frames, but active bins fluctuate up and down; specify --frame-mode.",
            )
        # Without timing, monotonically rising totals > 1.25x with mostly rising bins (>0.65) is ambiguous.
        if (
            not has_elapsed
            and not has_exposure
            and totals_monotone
            and float(totals[-1] / max(totals[0], 1e-30)) > 1.25
            and min_nondec > 0.65
        ):
            return (
                "cumulative",
                True,
                "Totals rise >25% without timing while active bins mix rises and drops; specify --frame-mode.",
            )
        return "incremental", False, ""

    # 3. Gray zone (e.g., 0.72 < min_nondec < 0.90 or inconclusive oscillation): flag ambiguous,
    # and default to cumulative (latest frame) so counts are NEVER double/triple-counted.
    return (
        "cumulative",
        True,
        f"Inconclusive frame progression (min active non-decreasing fraction={min_nondec:.2f}); specify --frame-mode.",
    )


def _estimate_sqrt_time_exponent(
    times_min: Sequence[float],
    peak_ses: Sequence[float],
) -> float | None:
    """Fit alpha in peak_se(t) ~ c * t^(-alpha); ideal counting statistics give alpha ~ 0.5."""
    pts = [(t, s) for t, s in zip(times_min, peak_ses) if t > 0.0 and s > 0.0 and np.isfinite(s)]
    if len(pts) < 3:
        return None
    lx = np.log(np.array([p[0] for p in pts], dtype=float))
    ly = np.log(np.array([p[1] for p in pts], dtype=float))
    if float(np.ptp(lx)) < 1e-6:
        return None
    slope, _ = np.polyfit(lx, ly, 1)
    return float(-slope)


def triage_live_frames(
    frames: Sequence[LiveFrameInput | Mapping[str, Any]],
    *,
    resolution_mev: float,
    temperature_k: float,
    target_window_mev: tuple[float, float] = (45.0, 240.0),
    frame_mode: str = "auto",
    frame_exposure_s: float | None = None,
    target_se_mev: float = 4.0,
    min_snr: float = 5.0,
    stability_mev: float = 2.5,
    planned_minutes: float = 30.0,
    min_triage_s: float = 180.0,
    max_budget_min: float = 60.0,
    max_elastic_ratio: float = 40.0,
    max_zero_drift_mev: float = 3.0,
    max_flux_drop_frac: float = 0.20,
    background_order: int = 1,
    reference_snr_per_sqrt_min: float | None = None,
    min_reference_snr_ratio: float = 0.35,
    different_q: bool = False,
) -> LiveTriageResult:
    """Perform fast single-polarization frame-by-frame live QC and 4-way operator triage."""
    if not frames:
        raise ValueError("Provide at least one acquisition frame.")
    if frame_mode not in VALID_FRAME_MODES:
        raise ValueError(f"frame_mode must be one of {VALID_FRAME_MODES}, got {frame_mode!r}.")
    if frame_exposure_s is not None and (not np.isfinite(frame_exposure_s) or frame_exposure_s <= 0.0):
        raise ValueError("frame_exposure_s must be finite and positive when provided.")
    if not np.isfinite(resolution_mev) or resolution_mev <= 0.0:
        raise ValueError("resolution_mev must be finite and positive.")
    if not np.isfinite(temperature_k) or temperature_k < 0.0:
        raise ValueError("temperature_k must be finite and non-negative.")
    if (
        len(target_window_mev) != 2
        or not np.isfinite(target_window_mev).all()
        or target_window_mev[1] <= target_window_mev[0]
    ):
        raise ValueError("target_window_mev must be (lo, hi) with lo < hi.")
    if background_order not in (1, 2):
        raise ValueError("background_order must be 1 or 2.")
    for val, name in (
        (target_se_mev, "target_se_mev"),
        (min_snr, "min_snr"),
        (stability_mev, "stability_mev"),
        (planned_minutes, "planned_minutes"),
        (min_triage_s, "min_triage_s"),
        (max_budget_min, "max_budget_min"),
        (max_elastic_ratio, "max_elastic_ratio"),
        (max_zero_drift_mev, "max_zero_drift_mev"),
    ):
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if not np.isfinite(max_flux_drop_frac) or not (0.0 < max_flux_drop_frac < 1.0):
        raise ValueError("max_flux_drop_frac must be in (0, 1).")
    if reference_snr_per_sqrt_min is not None and (
        not np.isfinite(reference_snr_per_sqrt_min) or reference_snr_per_sqrt_min <= 0.0
    ):
        raise ValueError("reference_snr_per_sqrt_min must be finite and positive.")

    coerced = [_coerce_live_frame(f, i) for i, f in enumerate(frames)]
    if len({f.frame_id for f in coerced}) != len(coerced):
        raise ValueError("frame_id values must be unique.")

    # B2: Refuse to merge distinct momenta/instrument settings as a single live spot.
    _validate_live_metadata(coerced)

    # Apply explicit user-supplied frame_exposure_s if frames lack timing.
    if frame_exposure_s is not None:
        coerced = [
            LiveFrameInput(
                frame_id=f.frame_id,
                loss_mev=f.loss_mev,
                intensity=f.intensity,
                elapsed_s=f.elapsed_s,
                exposure_s=float(frame_exposure_s) if (f.elapsed_s is None and f.exposure_s is None) else f.exposure_s,
                i0=f.i0,
                H=f.H,
                K=f.K,
                L=f.L,
                sample=f.sample,
                polarization=f.polarization,
                incident_ev=f.incident_ev,
                two_theta_deg=f.two_theta_deg,
                series_id=f.series_id,
            )
            for f in coerced
        ]

    # Validate common energy grid using the first finite frame.
    ref_grid: np.ndarray | None = None
    for f in coerced:
        if np.isfinite(f.loss_mev).all() and np.all(np.diff(f.loss_mev) > 0.0):
            ref_grid = f.loss_mev
            break
    if ref_grid is None:
        raise ValueError("No frame has a finite, strictly ascending loss_mev grid.")

    # Pass 1: Detect exact duplicates, non-finite/grid-mismatch frames, and timestamp monotonicity.
    seen_hashes: dict[str, str] = {}
    meta_records: list[dict[str, Any]] = []
    unique_valid_frames: list[LiveFrameInput] = []
    prev_any_elapsed: float | None = None
    prev_valid_elapsed_check: float | None = None
    non_monotonic_timestamps = False

    for f in coerced:
        flags: list[str] = []
        nonfinite = (
            not np.isfinite(f.loss_mev).all()
            or not np.isfinite(f.intensity).all()
            or (f.i0 is not None and not np.isfinite(np.asarray(f.i0, dtype=float)).all())
        )
        grid_ok = (
            not nonfinite
            and f.loss_mev.shape == ref_grid.shape
            and bool(np.allclose(f.loss_mev, ref_grid, atol=1e-6, rtol=0.0))
        )
        is_dup = False
        dup_of: str | None = None
        if not nonfinite:
            sig_hash = _trace_hash(f.loss_mev, f.intensity)
            if sig_hash in seen_hashes:
                is_dup = True
                dup_of = seen_hashes[sig_hash]
                flags.append("DUPLICATE_FRAME")
            else:
                seen_hashes[sig_hash] = f.frame_id
        else:
            flags.append("NONFINITE_DATA")

        if not nonfinite and not grid_ok:
            flags.append("GRID_MISMATCH")

        saturated = (not nonfinite) and _detect_flat_saturation(f.intensity)
        if saturated:
            flags.append("SATURATED")

        if f.elapsed_s is not None:
            if prev_any_elapsed is not None and f.elapsed_s < prev_any_elapsed:
                flags.append("NON_MONOTONIC_TIMESTAMPS")
                non_monotonic_timestamps = True
            prev_any_elapsed = float(f.elapsed_s)

        excluded = bool(is_dup or nonfinite or not grid_ok)
        if not excluded:
            if f.elapsed_s is not None:
                if prev_valid_elapsed_check is not None and f.elapsed_s <= prev_valid_elapsed_check:
                    if "NON_MONOTONIC_TIMESTAMPS" not in flags:
                        flags.append("NON_MONOTONIC_TIMESTAMPS")
                    non_monotonic_timestamps = True
                prev_valid_elapsed_check = float(f.elapsed_s)
            unique_valid_frames.append(f)

        meta_records.append(
            dict(
                frame=f,
                is_dup=is_dup,
                dup_of=dup_of,
                nonfinite=nonfinite,
                saturated=saturated,
                excluded=excluded,
                flags=flags,
            )
        )

    # B2: Never fabricate timing when no timing columns and no explicit --frame-exposure-s exist.
    has_timing = bool(
        unique_valid_frames
        and all((f.elapsed_s is not None or f.exposure_s is not None) for f in unique_valid_frames)
    )

    # B3: Explicit frame_mode always takes absolute priority; auto mode detects ambiguity safely.
    ambiguous_mode_detail = ""
    if frame_mode == "auto":
        accum_mode, is_ambiguous_mode, ambiguous_mode_detail = _detect_frame_mode(unique_valid_frames)
        detected_mode = "ambiguous" if is_ambiguous_mode else accum_mode
    else:
        accum_mode = frame_mode
        is_ambiguous_mode = False
        detected_mode = frame_mode

    # Determine whether logged i0 values are cumulative monitor sums or per-frame rates.
    i0_vals_valid = [
        float(np.mean(f.i0))
        for f in unique_valid_frames
        if f.i0 is not None and np.isfinite(np.asarray(f.i0, dtype=float)).all()
    ]
    i0_is_cumulative = False
    if accum_mode == "cumulative" and len(i0_vals_valid) >= 2 and min(i0_vals_valid) > 0.0:
        arr_i0 = np.asarray(i0_vals_valid, dtype=float)
        if np.all(np.diff(arr_i0) >= -0.02 * arr_i0[:-1]) and arr_i0[-1] >= 1.15 * arr_i0[0]:
            t_proxy = np.array(
                [
                    float(f.elapsed_s)
                    if f.elapsed_s is not None
                    else float(idx + 1)
                    for idx, f in enumerate(unique_valid_frames)
                    if f.i0 is not None and np.isfinite(np.asarray(f.i0, dtype=float)).all()
                ],
                dtype=float,
            )
            cv_raw = float(np.std(arr_i0) / max(np.mean(arr_i0), 1e-12))
            rate = arr_i0 / np.maximum(t_proxy, 1e-9)
            cv_rate = float(np.std(rate) / max(np.mean(rate), 1e-12))
            if cv_rate < 0.65 * cv_raw:
                i0_is_cumulative = True

    # Precompute fast DHO convolver and coarse template bank ONCE for all frames.
    t_lo, t_hi = float(target_window_mev[0]), float(target_window_mev[1])
    convolver = _FastDHOConvolver(ref_grid, resolution_mev, temperature_k, (t_lo, t_hi))
    w_grid = np.linspace(max(20.0, t_lo), t_hi, 10)
    g_grid = np.linspace(
        max(12.0, 0.25 * resolution_mev),
        min(200.0, max(60.0, 0.75 * (t_hi - t_lo))),
        5,
    )
    coarse_obs, coarse_w, coarse_g = convolver.coarse_bank(w_grid, g_grid)
    bg_basis = _background_basis(ref_grid, resolution_mev, background_order)

    # Pass 2: Accumulate valid frames, monitor flux/drift, and run fast prefix fits.
    frame_estimates: list[LiveFrameEstimate] = []
    cum_y = np.zeros_like(ref_grid, dtype=float)
    cum_elapsed_s: float = 0.0
    prev_valid_raw_y: np.ndarray | None = None
    prev_valid_elapsed_raw: float | None = None
    prev_valid_i0_cum: float | None = None
    i0_baseline: float | None = None
    count_rate_baseline: float | None = None
    prev_valid_peak: float | None = None
    warm_start: tuple[float, float] | None = None
    latest_fit: dict[str, Any] | None = None
    latest_sigma: np.ndarray | None = None
    all_hygiene_flags: list[str] = []
    if is_ambiguous_mode:
        all_hygiene_flags.append("AMBIGUOUS_FRAME_MODE")
    if non_monotonic_timestamps:
        all_hygiene_flags.append("NON_MONOTONIC_TIMESTAMPS")
    any_raw_counts = all(
        _looks_like_poisson_counts(f.intensity) for f in unique_valid_frames
    ) if unique_valid_frames else False

    for idx_0, rec in enumerate(meta_records):
        f: LiveFrameInput = rec["frame"]
        flags = list(rec["flags"])
        i0_mean: float | None = None
        i0_ratio: float | None = None

        if rec["excluded"]:
            for fl in flags:
                all_hygiene_flags.append(fl)
            prev_est = frame_estimates[-1] if frame_estimates else None
            frame_estimates.append(
                LiveFrameEstimate(
                    frame_index=idx_0 + 1,
                    frame_id=f.frame_id,
                    elapsed_s=float(cum_elapsed_s) if has_timing else None,
                    frame_exposure_s=0.0 if has_timing else None,
                    is_duplicate=bool(rec["is_dup"]),
                    duplicate_of=rec["dup_of"],
                    excluded=True,
                    i0_mean=None,
                    i0_ratio=None,
                    zero_shift_mev=prev_est.zero_shift_mev if prev_est else None,
                    zero_shift_se_mev=prev_est.zero_shift_se_mev if prev_est else None,
                    peak_mev=prev_est.peak_mev if prev_est else None,
                    peak_se_mev=prev_est.peak_se_mev if prev_est else None,
                    pole_mev=prev_est.pole_mev if prev_est else None,
                    gamma_mev=prev_est.gamma_mev if prev_est else None,
                    magnetic_amplitude=prev_est.magnetic_amplitude if prev_est else None,
                    snr=prev_est.snr if prev_est else 0.0,
                    snr_per_sqrt_min=prev_est.snr_per_sqrt_min if prev_est else (0.0 if has_timing else None),
                    elastic_to_target_ratio=prev_est.elastic_to_target_ratio if prev_est else None,
                    chi2_red=prev_est.chi2_red if prev_est else None,
                    delta_peak_mev=None,
                    fit_valid=False,
                    flags=tuple(dict.fromkeys(flags)),
                    cov_valid=False,
                    zero_shift_status=prev_est.zero_shift_status if prev_est else "UNAVAILABLE",
                )
            )
            continue

        # Compute incremental spectrum and exposure step (without fabricating timing!).
        dt_s: float | None = None
        if accum_mode == "cumulative":
            inc_y = f.intensity if prev_valid_raw_y is None else (f.intensity - prev_valid_raw_y)
            cum_y = f.intensity.copy()
            if has_timing:
                if f.elapsed_s is not None:
                    dt_s = (
                        float(f.elapsed_s)
                        if prev_valid_elapsed_raw is None
                        else max(float(f.elapsed_s) - prev_valid_elapsed_raw, 1e-3)
                    )
                    cum_elapsed_s = float(f.elapsed_s)
                    prev_valid_elapsed_raw = float(f.elapsed_s)
                elif f.exposure_s is not None:
                    dt_s = float(f.exposure_s)
                    cum_elapsed_s += dt_s
            prev_valid_raw_y = f.intensity.copy()
        else:
            inc_y = f.intensity
            cum_y = cum_y + f.intensity
            if has_timing:
                if f.exposure_s is not None:
                    dt_s = float(f.exposure_s)
                    cum_elapsed_s += dt_s
                elif f.elapsed_s is not None:
                    dt_s = (
                        float(f.elapsed_s)
                        if prev_valid_elapsed_raw is None
                        else max(float(f.elapsed_s) - prev_valid_elapsed_raw, 1e-3)
                    )
                    cum_elapsed_s += dt_s
                    prev_valid_elapsed_raw = float(f.elapsed_s)

        # Flux (i0) monitoring.
        if f.i0 is not None:
            i0_raw_mean = float(np.mean(np.asarray(f.i0, dtype=float)))
            if i0_is_cumulative:
                inc_i0 = i0_raw_mean if prev_valid_i0_cum is None else (i0_raw_mean - prev_valid_i0_cum)
                prev_valid_i0_cum = i0_raw_mean
                denom_dt = dt_s if (dt_s is not None and dt_s > 0.0) else 1.0
                i0_mean = float(inc_i0 / max(denom_dt, 1e-6))
            else:
                i0_mean = i0_raw_mean
            if i0_mean <= 0.0 or not np.isfinite(i0_mean):
                flags.append("FLUX_DROP")
                i0_ratio = 0.0
            else:
                if i0_baseline is None:
                    i0_baseline = i0_mean
                i0_ratio = float(i0_mean / max(i0_baseline, 1e-18))
                if i0_ratio < (1.0 - max_flux_drop_frac):
                    flags.append("FLUX_DROP")
        elif has_timing and dt_s is not None and not is_ambiguous_mode and not non_monotonic_timestamps:
            # Conservative total-count-rate drop fallback only when timing is reliable.
            inc_total = float(np.sum(np.maximum(inc_y, 0.0)))
            rate = inc_total / max(dt_s, 1e-6)
            if count_rate_baseline is None and rate > 0.0:
                count_rate_baseline = rate
            elif count_rate_baseline is not None and count_rate_baseline > 0.0:
                expected_counts = count_rate_baseline * dt_s
                drop_frac = 1.0 - rate / count_rate_baseline
                if drop_frac > 0.45 and (expected_counts - inc_total) > 5.0 * np.sqrt(max(expected_counts, 1.0)):
                    flags.append("FLUX_DROP")

        # Elastic zero-shift drift check on incremental frame AND cumulative spectrum.
        inc_is_counts = _looks_like_poisson_counts(inc_y)
        inc_shift, inc_shift_se, inc_el_snr = _fit_elastic_center(
            ref_grid, inc_y, resolution_mev, is_counts=inc_is_counts
        )
        cum_shift, cum_shift_se, _ = _fit_elastic_center(
            ref_grid, cum_y, resolution_mev, is_counts=any_raw_counts
        )

        # Report incremental shift when well-constrained, else cumulative shift.
        if inc_shift is not None and inc_shift_se is not None and inc_el_snr >= 4.0:
            zero_shift_mev, zero_shift_se_mev = inc_shift, inc_shift_se
        else:
            zero_shift_mev, zero_shift_se_mev = cum_shift, cum_shift_se

        zero_drift_hit = False
        if (
            inc_shift is not None
            and inc_shift_se is not None
            and abs(inc_shift) > max_zero_drift_mev
            and abs(inc_shift) > 3.0 * inc_shift_se
        ):
            zero_drift_hit = True
        elif (
            cum_shift is not None
            and cum_shift_se is not None
            and abs(cum_shift) > max_zero_drift_mev
            and abs(cum_shift) > 3.0 * cum_shift_se
        ):
            zero_drift_hit = True

        if zero_drift_hit:
            flags.append("ZERO_DRIFT")
            zero_shift_status = "DRIFT"
        elif zero_shift_mev is None:
            zero_shift_status = "UNAVAILABLE"
        else:
            zero_shift_status = "OK"

        # Per-bin uncertainty model for cumulative spectrum (strictly scale-invariant for float intensities).
        if any_raw_counts:
            y_sm = _moving_avg_3(np.maximum(cum_y, 0.0))
            sigma = np.sqrt(np.maximum(1.0, y_sm))
        else:
            inelastic_mask = ref_grid >= max(t_lo, 0.8 * resolution_mev)
            sig_tail = (
                _second_diff_noise(cum_y[inelastic_mask])
                if int(np.sum(inelastic_mask)) >= 6
                else _second_diff_noise(cum_y)
            )
            y_span = float(np.ptp(cum_y))
            y_abs_max = float(np.max(np.abs(cum_y))) if cum_y.size else 0.0
            sig_floor = 1e-6 * y_span if y_span > 0.0 else (1e-6 * y_abs_max if y_abs_max > 0.0 else 1e-30)
            sig_tail = max(sig_tail, sig_floor)
            sigma = np.hypot(sig_tail, 1e-4 * np.maximum(cum_y, 0.0))

        fit = _fit_single_spectrum_fast(
            ref_grid,
            cum_y,
            convolver=convolver,
            coarse_obs=coarse_obs,
            coarse_w=coarse_w,
            coarse_g=coarse_g,
            bg_basis=bg_basis,
            resolution_mev=resolution_mev,
            target_window_mev=(t_lo, t_hi),
            sigma=sigma,
            warm_start=warm_start,
        )
        latest_fit = fit
        latest_sigma = sigma
        if fit["fit_valid"] and fit["pole_mev"] is not None and fit["gamma_mev"] is not None:
            warm_start = (float(fit["pole_mev"]), float(fit["gamma_mev"]))

        delta_peak: float | None = None
        if fit["peak_mev"] is not None and prev_valid_peak is not None:
            delta_peak = float(fit["peak_mev"] - prev_valid_peak)
        if fit["peak_mev"] is not None and fit["fit_valid"]:
            prev_valid_peak = float(fit["peak_mev"])

        if has_timing:
            elapsed_min_frame = max(cum_elapsed_s / 60.0, 1e-6)
            snr_per_sqrt_min_frame: float | None = float(fit["snr"] / np.sqrt(elapsed_min_frame))
        else:
            snr_per_sqrt_min_frame = None

        for fl in flags:
            all_hygiene_flags.append(fl)

        frame_estimates.append(
            LiveFrameEstimate(
                frame_index=idx_0 + 1,
                frame_id=f.frame_id,
                elapsed_s=float(cum_elapsed_s) if has_timing else None,
                frame_exposure_s=float(dt_s) if (has_timing and dt_s is not None) else None,
                is_duplicate=False,
                duplicate_of=None,
                excluded=False,
                i0_mean=i0_mean,
                i0_ratio=i0_ratio,
                zero_shift_mev=zero_shift_mev,
                zero_shift_se_mev=zero_shift_se_mev,
                peak_mev=fit["peak_mev"],
                peak_se_mev=fit["peak_se_mev"],
                pole_mev=fit["pole_mev"],
                gamma_mev=fit["gamma_mev"],
                magnetic_amplitude=fit["magnetic_amplitude"],
                snr=float(fit["snr"]),
                snr_per_sqrt_min=snr_per_sqrt_min_frame,
                elastic_to_target_ratio=fit["elastic_to_target_ratio"],
                chi2_red=fit["chi2_red"],
                delta_peak_mev=delta_peak,
                fit_valid=bool(fit["fit_valid"]),
                flags=tuple(dict.fromkeys(flags)),
                cov_valid=bool(fit["cov_valid"]),
                zero_shift_status=zero_shift_status,
            )
        )

    valid_frames = [fe for fe in frame_estimates if not fe.excluded]
    n_duplicates = sum(1 for fe in frame_estimates if fe.is_duplicate)

    if not valid_frames or latest_fit is None:
        hygiene_flags = tuple(dict.fromkeys(all_hygiene_flags))
        zeros = np.zeros_like(ref_grid, dtype=float)
        return LiveTriageResult(
            decision="CHECK_INSTRUMENT",
            reasons=("No usable valid frames available after hygiene filtering.",),
            detected_frame_mode=detected_mode,
            requested_frame_mode=frame_mode,
            n_frames_total=len(frame_estimates),
            n_frames_valid=0,
            n_duplicates_skipped=n_duplicates,
            elapsed_s=0.0 if has_timing else None,
            elapsed_min=0.0 if has_timing else None,
            planned_minutes=float(planned_minutes),
            minutes_saved=0.0 if has_timing else None,
            estimated_remaining_min=None,
            sqrt_time_exponent=None,
            latest_peak_mev=None,
            latest_peak_se_mev=None,
            latest_snr=0.0,
            latest_snr_per_sqrt_min=0.0 if has_timing else None,
            latest_elastic_to_target_ratio=None,
            latest_chi2_red=None,
            latest_delta_peak_mev=None,
            latest_zero_shift_mev=None,
            hygiene_flags=hygiene_flags,
            physical_dispersion_caveat=PHYSICAL_DISPERSION_CAVEAT
            if (different_q or reference_snr_per_sqrt_min is None)
            else "",
            resolution_mev=float(resolution_mev),
            temperature_k=float(temperature_k),
            target_window_mev=(t_lo, t_hi),
            target_se_mev=float(target_se_mev),
            frames=tuple(frame_estimates),
            loss_mev=ref_grid,
            cumulative_intensity=zeros,
            fit_total=zeros,
            fit_magnetic=zeros,
            fit_elastic=zeros,
            fit_background=zeros,
            fit_residual=zeros,
            has_timing=has_timing,
            zero_shift_status="UNAVAILABLE",
            latest_model_shift_mev=None,
            cov_valid=False,
        )

    latest = valid_frames[-1]
    elapsed_s_out: float | None = float(latest.elapsed_s) if (has_timing and latest.elapsed_s is not None) else None
    elapsed_min: float | None = (elapsed_s_out / 60.0) if elapsed_s_out is not None else None

    # Inverse-sqrt-time scaling forecast: sigma(t) ~ c / sqrt(t), SNR(t) ~ r * sqrt(t).
    sqrt_exp: float | None = None
    estimated_remaining_min: float | None = None
    if has_timing and elapsed_min is not None:
        fit_times = [
            float(fe.elapsed_s) / 60.0
            for fe in valid_frames
            if fe.fit_valid and fe.peak_se_mev is not None and fe.elapsed_s is not None
        ]
        fit_ses = [
            float(fe.peak_se_mev)
            for fe in valid_frames
            if fe.fit_valid and fe.peak_se_mev is not None and fe.elapsed_s is not None
        ]
        sqrt_exp = _estimate_sqrt_time_exponent(fit_times, fit_ses)

        if latest.cov_valid and latest.peak_se_mev is not None and np.isfinite(latest.peak_se_mev) and latest.snr > 0.25:
            t_req_se = (
                elapsed_min * (latest.peak_se_mev / target_se_mev) ** 2
                if latest.peak_se_mev > target_se_mev
                else elapsed_min
            )
            t_req_snr = (
                elapsed_min * (min_snr / max(latest.snr, 1e-6)) ** 2
                if latest.snr < min_snr
                else elapsed_min
            )
            t_req = max(t_req_se, t_req_snr)
            estimated_remaining_min = float(max(0.0, t_req - elapsed_min))

    needs_caveat = bool(different_q or reference_snr_per_sqrt_min is None)
    caveat = PHYSICAL_DISPERSION_CAVEAT if needs_caveat else ""

    # 4-way Operator Decision.
    instrument_triggers = {
        "FLUX_DROP",
        "ZERO_DRIFT",
        "DUPLICATE_FRAME",
        "NONFINITE_DATA",
        "SATURATED",
        "GRID_MISMATCH",
        "NON_MONOTONIC_TIMESTAMPS",
        "AMBIGUOUS_FRAME_MODE",
    }
    triggered_inst = [fl for fl in dict.fromkeys(all_hygiene_flags) if fl in instrument_triggers]
    reasons: list[str] = []
    minutes_saved: float | None = 0.0 if has_timing else None
    latest_model_shift_mev: float | None = None

    last_two_valid = (
        len(frame_estimates) >= 2
        and (not frame_estimates[-1].excluded)
        and (not frame_estimates[-2].excluded)
        and frame_estimates[-1].fit_valid
        and frame_estimates[-2].fit_valid
        and frame_estimates[-1].cov_valid
        and frame_estimates[-2].cov_valid
    )

    would_stop_enough = bool(
        not triggered_inst
        and last_two_valid
        and latest.cov_valid
        and latest.peak_se_mev is not None
        and latest.peak_se_mev <= target_se_mev
        and latest.snr >= min_snr
        and latest.delta_peak_mev is not None
        and abs(latest.delta_peak_mev) <= stability_mev
    )

    # B4: Before permitting STOP_ENOUGH, run competing phonon/shoulder model check.
    phonon_check: dict[str, Any] | None = None
    if would_stop_enough and latest_sigma is not None:
        phonon_check = _fit_competing_phonon_model(
            ref_grid,
            cum_y,
            convolver=convolver,
            coarse_obs=coarse_obs,
            coarse_w=coarse_w,
            coarse_g=coarse_g,
            bg_basis=bg_basis,
            resolution_mev=resolution_mev,
            target_window_mev=(t_lo, t_hi),
            sigma=latest_sigma,
            single_fit=latest_fit,
        )
        latest_model_shift_mev = phonon_check.get("model_shift_mev")
        if phonon_check.get("phonon_ambiguous"):
            all_hygiene_flags.append("PHONON_AMBIGUITY")

    hygiene_flags = tuple(dict.fromkeys(all_hygiene_flags))

    if triggered_inst:
        decision = "CHECK_INSTRUMENT"
        if "AMBIGUOUS_FRAME_MODE" in triggered_inst:
            reasons.append(
                f"Ambiguous cumulative vs incremental frame mode ({ambiguous_mode_detail or 'inconclusive progression'}); "
                "stopped short of STOP_ENOUGH and avoided double-counting—re-run with explicit --frame-mode cumulative or --frame-mode incremental."
            )
        if "NON_MONOTONIC_TIMESTAMPS" in triggered_inst:
            reasons.append(
                "Non-monotonic elapsed_s timestamps detected across frames; inspect DAQ timestamps/file ordering."
            )
        if "FLUX_DROP" in triggered_inst:
            reasons.append(
                f"Incident flux dropped beyond {int(round(100 * max_flux_drop_frac))}% threshold; "
                "check storage ring, beamline shutter, or mesh monitor."
            )
        if "ZERO_DRIFT" in triggered_inst:
            shift_str = (
                f"{latest.zero_shift_mev:+.2f} meV"
                if latest.zero_shift_mev is not None
                else f">{max_zero_drift_mev:.1f} meV"
            )
            reasons.append(
                f"Elastic energy zero drifted ({shift_str}, threshold +/-{max_zero_drift_mev:.1f} meV); "
                "re-check monochromator/carbon-tape zero reference."
            )
        if "DUPLICATE_FRAME" in triggered_inst:
            reasons.append(
                f"Detected and excluded {n_duplicates} exact duplicate frame(s) to prevent double-counting; "
                "check DAQ readout/file writer."
            )
        if "NONFINITE_DATA" in triggered_inst:
            reasons.append("Non-finite (NaN/Inf) counts encountered and excluded; inspect detector readout.")
        if "SATURATED" in triggered_inst:
            reasons.append("Flat clipped ceiling indicates detector saturation; attenuate or reduce exposure.")
        if "GRID_MISMATCH" in triggered_inst:
            reasons.append("Energy-loss grid changed mid-acquisition; verify spectrometer calibration.")
    elif "PHONON_AMBIGUITY" in hygiene_flags and phonon_check is not None:
        decision = "CHECK_INSTRUMENT"
        peak_2 = phonon_check.get("peak_with_ph")
        ph_c = phonon_check.get("phonon_center_mev")
        reasons.append(
            f"Phonon/shoulder model ambiguity detected before stopping: single-DHO peak is "
            f"{latest.peak_mev:.1f} +/- {latest.peak_se_mev:.2f} meV (statistical), whereas adding a "
            f"{'40-95' if ph_c is None else f'{ph_c:.1f}'} meV phonon/shoulder shifts the magnetic peak to "
            f"{'N/A' if peak_2 is None else f'{peak_2:.1f}'} meV "
            f"(model shift = {latest_model_shift_mev:.1f} meV)."
        )
        reasons.append(
            "STOP_ENOUGH blocked: review spectrum with operator or acquire polarization/phonon constraint "
            "before stopping."
        )
    elif would_stop_enough:
        decision = "STOP_ENOUGH"
        if has_timing and elapsed_min is not None:
            minutes_saved = float(max(0.0, planned_minutes - elapsed_min))
            estimated_remaining_min = 0.0
        else:
            minutes_saved = None
            estimated_remaining_min = None
        reasons.append(
            f"Peak converged at {latest.peak_mev:.1f} +/- {latest.peak_se_mev:.2f} meV "
            f"(target <= {target_se_mev:.1f} meV), SNR = {latest.snr:.1f} (>= {min_snr:.1f}), "
            f"last frame shift = {latest.delta_peak_mev:+.2f} meV."
        )
        if has_timing and minutes_saved is not None:
            reasons.append(
                f"Stopping now saves {minutes_saved:.1f} min relative to {planned_minutes:.1f} min planned exposure."
            )
        else:
            reasons.append(
                "Timing metadata unavailable (no elapsed_s/exposure_s column or --frame-exposure-s); "
                "minutes_saved not computed."
            )
    else:
        switch_reasons: list[str] = []
        peak_already_resolved = bool(
            latest.fit_valid
            and latest.cov_valid
            and latest.peak_se_mev is not None
            and latest.peak_se_mev <= target_se_mev
            and latest.snr >= min_snr
        )
        if has_timing and elapsed_s_out is not None and elapsed_s_out >= min_triage_s:
            # I5: Never trigger SWITCH_SPOT_OR_ENERGY solely from elastic_to_target_ratio
            # when the magnetic peak already meets target SE and SNR.
            if (
                latest.elastic_to_target_ratio is not None
                and latest.elastic_to_target_ratio > max_elastic_ratio
                and not peak_already_resolved
            ):
                switch_reasons.append(
                    f"Elastic peak swamps target signal (elastic/target ratio {latest.elastic_to_target_ratio:.1f} "
                    f"> {max_elastic_ratio:.1f}); adjust spot, grazing angle, or polarization."
                )
            if estimated_remaining_min is None or estimated_remaining_min > max_budget_min:
                rem_txt = (
                    "unresolved (unbounded)"
                    if estimated_remaining_min is None
                    else f"{estimated_remaining_min:.1f} min > {max_budget_min:.1f} min budget"
                )
                switch_reasons.append(
                    f"Forecast remaining time to reach +/-{target_se_mev:.1f} meV is {rem_txt}; "
                    "signal rate is too weak for current budget."
                )
            if (
                reference_snr_per_sqrt_min is not None
                and not different_q
                and latest.snr_per_sqrt_min is not None
                and latest.snr_per_sqrt_min < min_reference_snr_ratio * reference_snr_per_sqrt_min
            ):
                switch_reasons.append(
                    f"SNR/sqrt(min) ({latest.snr_per_sqrt_min:.2f}) is far below same-geometry reference "
                    f"({reference_snr_per_sqrt_min:.2f}, ratio {latest.snr_per_sqrt_min / reference_snr_per_sqrt_min:.2f})."
                )

        if switch_reasons:
            decision = "SWITCH_SPOT_OR_ENERGY"
            reasons.extend(switch_reasons)
            if caveat:
                reasons.append(caveat)
        else:
            decision = "CONTINUE"
            if not latest.cov_valid:
                reasons.append(
                    "Peak covariance is rank-deficient or ill-conditioned in current frames; "
                    "continue accumulating before evaluating convergence."
                )
            elif estimated_remaining_min is not None:
                reasons.append(
                    f"Signal improving normally (peak "
                    f"{'N/A' if latest.peak_mev is None else f'{latest.peak_mev:.1f}'} +/- "
                    f"{'N/A' if latest.peak_se_mev is None else f'{latest.peak_se_mev:.2f}'} meV, "
                    f"SNR = {latest.snr:.1f}); estimated {estimated_remaining_min:.1f} min remaining."
                )
            elif not has_timing:
                reasons.append(
                    f"Timing unavailable (spectral QC only: peak "
                    f"{'N/A' if latest.peak_mev is None else f'{latest.peak_mev:.1f}'} +/- "
                    f"{'N/A' if latest.peak_se_mev is None else f'{latest.peak_se_mev:.2f}'} meV, "
                    f"SNR = {latest.snr:.1f}); pass --frame-exposure-s or timing columns for time forecasts."
                )
            else:
                reasons.append(
                    f"Early acquisition ({elapsed_s_out:.0f} s < {min_triage_s:.0f} s triage threshold); "
                    "continue accumulating frames."
                )
            if len(valid_frames) < 2:
                reasons.append("Need at least 2 valid frames to verify frame-to-frame peak stability.")

    return LiveTriageResult(
        decision=decision,
        reasons=tuple(reasons),
        detected_frame_mode=detected_mode,
        requested_frame_mode=frame_mode,
        n_frames_total=len(frame_estimates),
        n_frames_valid=len(valid_frames),
        n_duplicates_skipped=n_duplicates,
        elapsed_s=elapsed_s_out,
        elapsed_min=elapsed_min,
        planned_minutes=float(planned_minutes),
        minutes_saved=minutes_saved,
        estimated_remaining_min=estimated_remaining_min,
        sqrt_time_exponent=sqrt_exp,
        latest_peak_mev=latest.peak_mev,
        latest_peak_se_mev=latest.peak_se_mev,
        latest_snr=float(latest.snr),
        latest_snr_per_sqrt_min=latest.snr_per_sqrt_min,
        latest_elastic_to_target_ratio=latest.elastic_to_target_ratio,
        latest_chi2_red=latest.chi2_red,
        latest_delta_peak_mev=latest.delta_peak_mev,
        latest_zero_shift_mev=latest.zero_shift_mev,
        hygiene_flags=hygiene_flags,
        physical_dispersion_caveat=caveat,
        resolution_mev=float(resolution_mev),
        temperature_k=float(temperature_k),
        target_window_mev=(t_lo, t_hi),
        target_se_mev=float(target_se_mev),
        frames=tuple(frame_estimates),
        loss_mev=ref_grid,
        cumulative_intensity=cum_y,
        fit_total=latest_fit["total"],
        fit_magnetic=latest_fit["magnetic"],
        fit_elastic=latest_fit["elastic"],
        fit_background=latest_fit["background"],
        fit_residual=latest_fit["residual"],
        has_timing=has_timing,
        zero_shift_status=latest.zero_shift_status,
        latest_model_shift_mev=latest_model_shift_mev,
        cov_valid=bool(latest.cov_valid),
    )


# ---------------------------------------------------------------------------
# Offline Zero-CDN HTML Dashboard (live_report.html)
# ---------------------------------------------------------------------------


