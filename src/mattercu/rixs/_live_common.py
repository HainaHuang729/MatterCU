"""Shared numeric, signal-hygiene, and elastic-peak helpers for live RIXS QC."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, voigt_profile

_FWHM_FACTOR = float(np.sqrt(8.0 * np.log(2.0)))
_TRAPZ = getattr(np, "trapezoid", np.trapz)

VALID_XAS_MODES = ("tey", "tfy")
VALID_XAS_STATUSES = ("PASS", "MARGINAL", "INCOMPLETE", "REJECT")
VALID_EMAP_CLASSIFICATIONS = (
    "RAMAN_LIKE",
    "FLUORESCENCE_LIKE",
    "MIXED_OR_UNCERTAIN",
    "NO_INELASTIC_SIGNAL",
)
VALID_FRAME_MODES = ("auto", "cumulative", "incremental")
VALID_DECISIONS = (
    "STOP_ENOUGH",
    "CONTINUE",
    "CHECK_INSTRUMENT",
    "SWITCH_SPOT_OR_ENERGY",
)

PHYSICAL_DISPERSION_CAVEAT = (
    "Physical-dispersion caution: weak or slow-converging intensity without a "
    "same-geometry reference (or at a different momentum transfer q) may reflect "
    "a genuinely weak magnetic form factor / dispersion branch rather than a bad "
    "sample spot; verify geometry and reference before discarding the spot."
)


# ---------------------------------------------------------------------------
# Shared numeric & signal-hygiene helpers
# ---------------------------------------------------------------------------


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D numeric sequence.")
    return arr


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - med)))


def _second_diff_noise(y: np.ndarray) -> float:
    if y.size < 4:
        return float(np.std(y, ddof=1)) if y.size >= 2 else 0.0
    d2 = np.diff(y, n=2)
    est = _mad(d2) / float(np.sqrt(6.0))
    if est <= 0.0:
        std_est = float(np.std(d2, ddof=1) / np.sqrt(6.0)) if d2.size >= 2 else 0.0
        return std_est
    return est


def _median_smooth_3(y: np.ndarray) -> np.ndarray:
    if y.size < 3:
        return y.copy()
    padded = np.pad(y, 1, mode="edge")
    return np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)


def _moving_avg_3(y: np.ndarray) -> np.ndarray:
    if y.size < 3:
        return y.copy()
    padded = np.pad(y, 1, mode="edge")
    return 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]


def _detect_flat_saturation(y: np.ndarray, *, min_run: int = 3) -> bool:
    """Detect a flat clipped ceiling at the spectrum maximum."""
    if y.size < min_run or not np.isfinite(y).all():
        return False
    ymax = float(np.max(y))
    ymin = float(np.min(y))
    span = ymax - ymin
    if span <= 1e-30:
        return False
    tol = max(1e-5 * span, 1e-30)
    at_top = np.abs(y - ymax) <= tol
    run = 0
    for flag in at_top:
        if flag:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 0
    return False


def _detect_spikes(y: np.ndarray, *, z_threshold: float = 8.0) -> list[int]:
    """Return indices of sharp single-bin outlier spikes without flagging smooth peaks."""
    if y.size < 6 or not np.isfinite(y).all():
        return []
    span = float(np.max(y) - np.min(y))
    if span <= 1e-30:
        return []
    d1 = np.abs(np.diff(y))
    step_scale = max(_mad(d1), _second_diff_noise(y), 1e-9 * span)
    spikes: list[int] = []
    for i in range(1, y.size - 1):
        dl = float(y[i] - y[i - 1])
        dr = float(y[i] - y[i + 1])
        if dl * dr <= 0.0:
            continue
        prominence = min(abs(dl), abs(dr))
        if prominence > max(z_threshold * step_scale, 0.18 * span):
            spikes.append(i)
    return spikes


def _parabolic_peak(x: np.ndarray, y: np.ndarray, idx: int) -> tuple[float, float]:
    """Sub-grid parabolic refinement around discrete peak index ``idx``."""
    if idx <= 0 or idx >= x.size - 1:
        return float(x[idx]), float(y[idx])
    x0, x1, x2 = float(x[idx - 1]), float(x[idx]), float(x[idx + 1])
    y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
    # Fit quadratic through three points (handles non-uniform spacing).
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) < 1e-18:
        return x1, y1
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a >= -1e-18:
        return x1, y1
    xv = -b / (2.0 * a)
    if not (x0 <= xv <= x2):
        return x1, y1
    c = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1 + x0 * x1 * (x0 - x1) * y2) / denom
    yv = a * xv * xv + b * xv + c
    return float(xv), float(yv)


def _trace_hash(x: np.ndarray, y: np.ndarray) -> str:
    raw = np.stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    raw = np.where(raw == 0.0, 0.0, raw)
    return hashlib.sha256(raw.tobytes()).hexdigest()


def _looks_like_poisson_counts(y: np.ndarray) -> bool:
    if y.size == 0 or not np.isfinite(y).all():
        return False
    if float(np.min(y)) < 0.0 or float(np.max(y)) < 5.0:
        return False
    return bool(np.allclose(y, np.round(y), atol=1e-6, rtol=0.0))


def _svd_covariance(
    jac: np.ndarray,
    *,
    sigma2: float,
    s_rel_tol: float = 1e-7,
    max_cond: float = 1e8,
) -> tuple[np.ndarray | None, bool]:
    """Scale-invariant Gauss-Newton covariance via column-scaled SVD with rank check."""
    j_mat = np.asarray(jac, dtype=float)
    if j_mat.ndim != 2 or j_mat.shape[0] == 0 or j_mat.shape[1] == 0:
        return None, False
    if not np.isfinite(j_mat).all() or not np.isfinite(sigma2) or sigma2 <= 0.0:
        return None, False
    d = np.maximum(np.linalg.norm(j_mat, axis=0), 1e-30)
    j_scaled = j_mat / d[None, :]
    try:
        _, s, vt = np.linalg.svd(j_scaled, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, False
    if s.size == 0 or not np.isfinite(s).all() or float(s[0]) <= 0.0:
        return None, False
    s0 = float(s[0])
    s_tol = s_rel_tol * s0
    if bool(np.any(s <= s_tol)) or (s0 / max(float(s[-1]), 1e-30) > max_cond):
        return None, False
    inv_s2 = 1.0 / (s * s)
    cov_scaled = (vt.T * inv_s2[None, :]) @ vt
    cov = (cov_scaled / d[:, None]) / d[None, :] * float(sigma2)
    if not np.isfinite(cov).all():
        return None, False
    return cov, True


def _fit_elastic_center(
    x: np.ndarray,
    y: np.ndarray,
    resolution_mev: float,
    *,
    is_counts: bool = False,
) -> tuple[float | None, float | None, float]:
    """Fast local Gaussian + linear baseline fit to measure elastic peak center.

    Returns ``(None, None, 0.0)`` when no distinct positive elastic peak exists
    near 0 meV (e.g., pre-subtracted spectra or intruding low-energy inelastic
    peaks) or when the fitted shift hits the search boundary.
    """
    half_win = max(1.6 * resolution_mev, 45.0)
    mask = np.abs(x) <= half_win
    if int(np.sum(mask)) < 7:
        return None, None, 0.0
    xw = x[mask]
    yw = y[mask]
    if xw[0] > -0.45 * resolution_mev or xw[-1] < 0.45 * resolution_mev:
        return None, None, 0.0
    if not np.isfinite(yw).all():
        return None, None, 0.0

    # Scale-invariant working units so arbitrary intensity scalings behave identically.
    y_norm_scale = max(float(np.max(np.abs(yw))), 1e-30)
    yw_s = yw / y_norm_scale
    yw_sm = _moving_avg_3(yw_s)

    # Estimate local linear floor from edges of elastic window.
    n_edge = max(2, xw.size // 5)
    left_x, right_x = float(np.median(xw[:n_edge])), float(np.median(xw[-n_edge:]))
    left_y, right_y = float(np.median(yw_s[:n_edge])), float(np.median(yw_s[-n_edge:]))
    slope0 = (right_y - left_y) / max(right_x - left_x, 1e-6)
    base0 = left_y - slope0 * left_x
    z = yw_s - (base0 + slope0 * xw)

    max_shift = min(0.65 * half_win, max(0.55 * resolution_mev, 22.0))
    core_mask = np.abs(xw) <= max_shift
    if not np.any(core_mask):
        return None, None, 0.0
    core_indices = np.flatnonzero(core_mask)
    idx_rel = int(np.argmax(z[core_indices]))
    i0 = int(core_indices[idx_rel])
    amp0 = float(z[i0])
    if amp0 <= 0.0:
        return None, None, 0.0
    center0 = float(xw[i0])

    if is_counts:
        ys_raw = _moving_avg_3(np.maximum(yw, 0.0))
        sig_s = np.sqrt(np.maximum(1.0, ys_raw)) / y_norm_scale
    else:
        y_span = float(np.ptp(yw_s))
        noise_floor = 1e-6 * y_span if y_span > 0.0 else 1e-6
        noise = max(_second_diff_noise(yw_s), noise_floor)
        sig_s = np.full_like(yw_s, noise)

    rough_snr = amp0 / max(float(np.median(sig_s)), 1e-30)
    if rough_snr < 3.5:
        return None, None, 0.0

    center0 = float(np.clip(center0, -max_shift * 0.85, max_shift * 0.85))

    def resid(p: np.ndarray) -> np.ndarray:
        amp, cen, fwhm, c0, c1 = p
        u = (xw - cen) * _FWHM_FACTOR / fwhm
        model = amp * np.exp(-0.5 * u * u) + c0 + c1 * (xw / resolution_mev)
        return (model - yw_s) / sig_s

    p0 = np.array([amp0, center0, resolution_mev, base0, slope0 * resolution_mev], dtype=float)
    lb = np.array([0.0, -max_shift, 0.45 * resolution_mev, -np.inf, -np.inf], dtype=float)
    ub = np.array([np.inf, max_shift, 2.0 * resolution_mev, np.inf, np.inf], dtype=float)
    fit = least_squares(resid, p0, bounds=(lb, ub), method="trf", max_nfev=60, x_scale="jac")
    if not fit.success:
        return None, None, 0.0
    amp, cen, fwhm = float(fit.x[0]), float(fit.x[1]), float(fit.x[2])

    # Guard 1: reject boundary-pinned shifts (classic symptom of missing elastic peak / intruding magnon).
    if amp <= 0.0 or abs(cen) >= 0.9 * max_shift:
        return None, None, 0.0

    # Guard 2: require a genuine two-sided local elastic peak (signal must drop on BOTH flanks).
    near_cen = np.abs(xw - cen) <= max(0.35 * fwhm, 1.5 * float(np.median(np.diff(xw))))
    left_flank = (xw >= cen - 1.5 * fwhm) & (xw <= cen - 0.55 * fwhm)
    right_flank = (xw >= cen + 0.55 * fwhm) & (xw <= cen + 1.5 * fwhm)
    if not (np.any(near_cen) and np.any(left_flank) and np.any(right_flank)):
        return None, None, 0.0
    y_cen = float(np.max(yw_sm[near_cen]))
    y_left_min = float(np.min(yw_sm[left_flank]))
    y_right_min = float(np.min(yw_sm[right_flank]))
    med_sig = float(np.median(sig_s))
    min_drop = max(0.20 * amp, 2.5 * med_sig)
    if (y_cen - y_left_min) < min_drop or (y_cen - y_right_min) < min_drop:
        return None, None, 0.0

    dof = max(1, xw.size - 5)
    chi2_red = float(np.sum(fit.fun**2) / dof)
    cov, cov_ok = _svd_covariance(fit.jac, sigma2=max(1.0, chi2_red))
    if not cov_ok or cov is None:
        return None, None, 0.0
    se_cen = float(np.sqrt(max(cov[1, 1], 0.0)))
    se_amp = float(np.sqrt(max(cov[0, 0], 0.0)))
    if not np.isfinite(se_cen) or se_cen <= 0.0 or not np.isfinite(se_amp) or se_amp <= 0.0:
        return None, None, 0.0
    snr = float(amp / se_amp)
    if snr < 3.5:
        return None, None, 0.0
    return cen, se_cen, snr




def _elastic_voigt(
    x: np.ndarray,
    resolution_mev: float,
    delta0: float,
    fwhm_scale: float,
    eta: float,
) -> np.ndarray:
    fwhm = resolution_mev * fwhm_scale
    gam = 0.5 * eta * fwhm
    gauss_term = max((1.0 - 0.5346 * eta) ** 2 - 0.2166 * eta * eta, 0.04)
    sig = fwhm * float(np.sqrt(gauss_term)) / _FWHM_FACTOR
    e = voigt_profile(x - delta0, sig, gam)
    peak = float(voigt_profile(0.0, sig, gam))
    return e / max(peak, 1e-18)


def _background_basis(x: np.ndarray, resolution_mev: float, order: int) -> np.ndarray:
    sig = resolution_mev / _FWHM_FACTOR
    if x[0] < -0.35 * resolution_mev:
        scale = max(float(x[-1]), 300.0)
        u = (x * ndtr(x / sig) + sig * np.exp(-0.5 * (x / sig) ** 2) / np.sqrt(2.0 * np.pi)) / scale
    else:
        u = (x - x[0]) / max(float(x[-1] - x[0]), 1.0)
    cols = [np.ones_like(x), u]
    if order >= 2:
        cols.append(u * u)
    return np.column_stack(cols)


