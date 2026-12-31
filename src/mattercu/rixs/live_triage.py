"""Fast beamline live QC, XAS pre-screening, incident-energy map analysis, and early-stopping triage.

Designed for ordinary single-polarization RIXS workflows without requiring paired
non-magnetic control spectra:
1. ``screen_xas_spots``: rapid XAS spot screening (flux normalization, pre-edge
   removal, edge jump SNR, FWHM, high-energy shoulder ratio, saturation/spike
   detection, optional reference comparison).
2. ``analyze_incident_energy_map``: fast incident-energy RIXS map classifier
   separating fixed-energy-loss Raman features (slope ~ 0) from shifting
   fluorescence background (slope ~ 1) and recommending optimal ``incident_ev``.
3. ``triage_live_frames``: single-polarization frame-by-frame QC and early
   stopping (duplicate detection, cumulative/incremental auto-detection, flux
   and zero-drift checks, fast convolved DHO + elastic + background estimation,
   inverse-sqrt-time remaining forecast, honest 4-way operator decision, and
   offline zero-CDN HTML dashboard).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, voigt_profile

from mattercu.constants import KB_MEV_PER_K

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


# ---------------------------------------------------------------------------
# 1. XAS Pre-Screen Scorer (xas-qc)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class XASSpotInput:
    """Single XAS spectrum to screen before committing RIXS beamtime."""

    spot_id: str
    energy_ev: np.ndarray
    intensity: np.ndarray
    i0: np.ndarray | None = None
    mode: str = "tey"


@dataclass(frozen=True)
class XASSpotScore:
    """Ranked quality report for one XAS sample spot."""

    rank: int
    spot_id: str
    mode: str
    status: str
    quality_score: float
    edge_jump_ratio: float
    peak_ev: float | None
    fwhm_ev: float | None
    shoulder_ratio: float | None
    pre_edge_noise: float | None
    peak_height: float | None
    i0_min_ratio: float | None
    reference_cosine_similarity: float | None
    reference_l2_distance: float | None
    peak_shift_ev: float | None
    shoulder_delta: float | None
    anomalies: tuple[str, ...]
    reasons: tuple[str, ...]


def _coerce_xas_spot(item: XASSpotInput | Mapping[str, Any]) -> XASSpotInput:
    if isinstance(item, XASSpotInput):
        spot = item
    elif isinstance(item, Mapping):
        spot = XASSpotInput(
            spot_id=str(item["spot_id"]),
            energy_ev=np.asarray(item["energy_ev"], dtype=float),
            intensity=np.asarray(item["intensity"], dtype=float),
            i0=None if item.get("i0") is None else np.asarray(item["i0"], dtype=float),
            mode=str(item.get("mode", "tey")),
        )
    else:
        raise TypeError("Each spot must be an XASSpotInput or mapping.")
    spot_id = spot.spot_id.strip()
    if not spot_id:
        raise ValueError("spot_id must be a non-empty string.")
    mode = spot.mode.strip().lower()
    if mode not in VALID_XAS_MODES:
        raise ValueError(f"{spot_id}: mode must be one of {VALID_XAS_MODES}, got {spot.mode!r}.")
    energy = _as_1d_float(spot.energy_ev, f"{spot_id}.energy_ev")
    intensity = _as_1d_float(spot.intensity, f"{spot_id}.intensity")
    if energy.shape != intensity.shape or energy.size < 8:
        raise ValueError(f"{spot_id}: need at least 8 matching energy_ev and intensity points.")
    if not np.isfinite(energy).all() or np.any(np.diff(energy) <= 0.0):
        raise ValueError(f"{spot_id}: energy_ev must be finite and strictly ascending.")
    i0_arr = None
    if spot.i0 is not None:
        i0_arr = _as_1d_float(spot.i0, f"{spot_id}.i0")
        if i0_arr.shape != energy.shape:
            raise ValueError(f"{spot_id}: i0 must match energy_ev length.")
    return XASSpotInput(spot_id=spot_id, energy_ev=energy, intensity=intensity, i0=i0_arr, mode=mode)


def _preprocess_xas_curve(
    energy: np.ndarray,
    intensity: np.ndarray,
    i0: np.ndarray | None,
    *,
    pre_offset_ev: float,
    shoulder_window_ev: tuple[float, float],
    saturation_flat_run: int,
    spike_z_threshold: float,
) -> dict[str, Any]:
    anomalies: list[str] = []
    i0_min_ratio: float | None = None

    if not np.isfinite(intensity).all():
        anomalies.append("nonfinite_values")
    if i0 is not None:
        if not np.isfinite(i0).all():
            anomalies.append("i0_nonfinite")
        elif np.any(i0 <= 0.0):
            anomalies.append("i0_nonpositive")
        else:
            med_i0 = float(np.median(i0))
            i0_min_ratio = float(np.min(i0) / max(med_i0, 1e-18))
            if i0_min_ratio < 0.25:
                anomalies.append("i0_collapsed")

    if any(a in anomalies for a in ("nonfinite_values", "i0_nonfinite", "i0_nonpositive")):
        return {
            "usable": False,
            "anomalies": anomalies,
            "i0_min_ratio": i0_min_ratio,
        }

    if _detect_flat_saturation(intensity, min_run=saturation_flat_run):
        anomalies.append("saturated")

    y = intensity / i0 if i0 is not None else intensity.copy()
    if i0 is not None and "saturated" not in anomalies and _detect_flat_saturation(y, min_run=saturation_flat_run):
        anomalies.append("saturated")

    spikes = _detect_spikes(y, z_threshold=spike_z_threshold)
    if spikes:
        anomalies.append("spike_outlier")

    y_smooth = _median_smooth_3(y)

    # Initial pre-edge estimate from first 15% of points to avoid tilted background hiding peak.
    n_init = max(3, min(y.size // 5, 12))
    init_slope, init_intercept = np.polyfit(energy[:n_init], y_smooth[:n_init], 1)
    y_detrend_init = y_smooth - (init_intercept + init_slope * energy)
    i_peak_rough = int(np.argmax(y_detrend_init))
    e_peak_rough = float(energy[i_peak_rough])

    pre_mask = energy <= (e_peak_rough - pre_offset_ev)
    if int(np.sum(pre_mask)) < 3:
        n_fallback = max(3, min(y.size // 6, max(3, i_peak_rough)))
        pre_mask = np.zeros(y.size, dtype=bool)
        pre_mask[:n_fallback] = True

    e_ref = float(np.mean(energy[pre_mask]))
    pre_slope, pre_intercept = np.polyfit(energy[pre_mask] - e_ref, y[pre_mask], 1)
    baseline = pre_intercept + pre_slope * (energy - e_ref)
    y_corr = y - baseline
    y_corr_smooth = _median_smooth_3(y_corr)

    pre_resid = y_corr[pre_mask]
    pre_noise = _mad(pre_resid)
    if pre_noise <= 0.0 and pre_resid.size >= 3:
        pre_noise = float(np.std(pre_resid, ddof=1))

    i_peak = int(np.argmax(y_corr_smooth))
    peak_ev, peak_height_parab = _parabolic_peak(energy, y_corr_smooth, i_peak)
    peak_height = max(float(y_corr_smooth[i_peak]), peak_height_parab)
    edge_jump_ratio = float(peak_height / max(pre_noise, 1e-12)) if peak_height > 0.0 else 0.0

    if peak_height <= 1e-12 or float(np.ptp(y)) <= 1e-12:
        anomalies.append("collapsed_edge")

    # FWHM via linear half-maximum crossings around peak.
    fwhm_ev: float | None = None
    e_left: float | None = None
    e_right: float | None = None
    if peak_height > 1e-12:
        hm = 0.5 * peak_height
        for j in range(i_peak, 0, -1):
            if y_corr_smooth[j - 1] <= hm <= y_corr_smooth[j]:
                frac = (hm - y_corr_smooth[j - 1]) / max(y_corr_smooth[j] - y_corr_smooth[j - 1], 1e-18)
                e_left = float(energy[j - 1] + frac * (energy[j] - energy[j - 1]))
                break
        for j in range(i_peak, energy.size - 1):
            if y_corr_smooth[j + 1] <= hm <= y_corr_smooth[j]:
                frac = (hm - y_corr_smooth[j + 1]) / max(y_corr_smooth[j] - y_corr_smooth[j + 1], 1e-18)
                e_right = float(energy[j + 1] - frac * (energy[j + 1] - energy[j]))
                break
        if e_left is not None and e_right is not None and e_right > e_left:
            fwhm_ev = float(e_right - e_left)
        elif e_left is not None:
            fwhm_ev = float(max(energy[-1] - e_left, 2.0 * (peak_ev - e_left)))
        elif e_right is not None:
            fwhm_ev = float(max(e_right - energy[0], 2.0 * (e_right - peak_ev)))
        else:
            fwhm_ev = float(energy[-1] - energy[0])

        # Peak interiority guard: peak must not be at scan boundary and both half-max sides must exist.
        peak_at_boundary = (i_peak < 2) or (i_peak > energy.size - 3)
        missing_half_max = (e_left is None) or (e_right is None)
        if peak_at_boundary or missing_half_max:
            anomalies.append("TRUNCATED_SCAN")

    # High-energy shoulder weight in [peak_ev + lo, peak_ev + hi] with >= 50% coverage guard.
    sh_lo, sh_hi = float(shoulder_window_ev[0]), float(shoulder_window_ev[1])
    w_lo, w_hi = peak_ev + sh_lo, peak_ev + sh_hi
    w_span = max(w_hi - w_lo, 1e-12)
    sh_mask = (energy >= w_lo) & (energy <= w_hi)
    shoulder_ratio: float | None = None
    if peak_height > 1e-12:
        step_med = float(np.median(np.diff(energy)))
        if np.any(sh_mask):
            e_sh = energy[sh_mask]
            cov_lo = max(w_lo, float(e_sh[0]) - 0.5 * step_med)
            cov_hi = min(w_hi, float(e_sh[-1]) + 0.5 * step_med)
            coverage_frac = max(0.0, cov_hi - cov_lo) / w_span
            range_overlap = max(0.0, min(float(energy[-1]), w_hi) - max(float(energy[0]), w_lo)) / w_span
        else:
            e_sh = energy[sh_mask]
            coverage_frac = 0.0
            range_overlap = 0.0

        if int(np.sum(sh_mask)) < 2 or coverage_frac < 0.50 or range_overlap < 0.50:
            anomalies.append("MISSING_SHOULDER_COVERAGE")
            shoulder_ratio = None
        else:
            y_sh = np.maximum(y_corr_smooth[sh_mask], 0.0)
            if e_sh[-1] > e_sh[0]:
                shoulder_ratio = float(_TRAPZ(y_sh, e_sh) / (peak_height * (e_sh[-1] - e_sh[0])))
            else:
                shoulder_ratio = float(np.mean(y_sh) / peak_height)

    return {
        "usable": True,
        "anomalies": anomalies,
        "i0_min_ratio": i0_min_ratio,
        "energy": energy,
        "y_corr": y_corr_smooth,
        "pre_noise": float(pre_noise),
        "peak_ev": float(peak_ev),
        "peak_height": float(peak_height),
        "edge_jump_ratio": float(edge_jump_ratio),
        "fwhm_ev": fwhm_ev,
        "shoulder_ratio": shoulder_ratio,
    }


def screen_xas_spots(
    spots: Sequence[XASSpotInput | Mapping[str, Any]],
    *,
    pre_offset_ev: float = 2.5,
    shoulder_window_ev: tuple[float, float] = (0.8, 2.5),
    reference_energy_ev: Sequence[float] | None = None,
    reference_intensity: Sequence[float] | None = None,
    reference_i0: Sequence[float] | None = None,
    min_edge_jump_pass: float = 15.0,
    min_edge_jump_marginal: float = 6.0,
    max_shoulder_ratio_pass: float = 0.50,
    max_shoulder_ratio_reject: float = 0.78,
    max_fwhm_ev_pass: float = 2.8,
    max_fwhm_ev_reject: float = 4.5,
    min_ref_similarity_pass: float = 0.94,
    min_ref_similarity_reject: float = 0.80,
    max_peak_shift_ev_pass: float = 0.35,
    max_peak_shift_ev_reject: float = 0.90,
    max_shoulder_delta_pass: float = 0.15,
    max_shoulder_delta_reject: float = 0.30,
    saturation_flat_run: int = 3,
    spike_z_threshold: float = 8.0,
) -> list[XASSpotScore]:
    """Screen and rank candidate sample spots from fast XAS scans before RIXS."""
    if not spots:
        raise ValueError("Provide at least one XAS spot to screen.")
    if pre_offset_ev <= 0.0 or not np.isfinite(pre_offset_ev):
        raise ValueError("pre_offset_ev must be finite and positive.")
    if (
        len(shoulder_window_ev) != 2
        or not np.isfinite(shoulder_window_ev).all()
        or shoulder_window_ev[0] <= 0.0
        or shoulder_window_ev[1] <= shoulder_window_ev[0]
    ):
        raise ValueError("shoulder_window_ev must be (lo, hi) with 0 < lo < hi.")
    if (reference_energy_ev is None) != (reference_intensity is None):
        raise ValueError("Provide both reference_energy_ev and reference_intensity together.")

    coerced = [_coerce_xas_spot(s) for s in spots]
    if len({s.spot_id for s in coerced}) != len(coerced):
        raise ValueError("spot_id values must be unique.")

    ref_info: dict[str, Any] | None = None
    if reference_energy_ev is not None and reference_intensity is not None:
        ref_spot = _coerce_xas_spot(
            XASSpotInput(
                spot_id="__reference__",
                energy_ev=np.asarray(reference_energy_ev, dtype=float),
                intensity=np.asarray(reference_intensity, dtype=float),
                i0=None if reference_i0 is None else np.asarray(reference_i0, dtype=float),
            )
        )
        ref_info = _preprocess_xas_curve(
            ref_spot.energy_ev,
            ref_spot.intensity,
            ref_spot.i0,
            pre_offset_ev=pre_offset_ev,
            shoulder_window_ev=shoulder_window_ev,
            saturation_flat_run=saturation_flat_run,
            spike_z_threshold=spike_z_threshold,
        )
        if not ref_info["usable"] or ref_info["peak_height"] <= 1e-12:
            raise ValueError("Reference XAS spectrum is unusable or collapsed.")

    unranked: list[XASSpotScore] = []
    fatal_anomalies = {
        "nonfinite_values",
        "i0_nonfinite",
        "i0_nonpositive",
        "i0_collapsed",
        "saturated",
        "collapsed_edge",
    }

    for spot in coerced:
        info = _preprocess_xas_curve(
            spot.energy_ev,
            spot.intensity,
            spot.i0,
            pre_offset_ev=pre_offset_ev,
            shoulder_window_ev=shoulder_window_ev,
            saturation_flat_run=saturation_flat_run,
            spike_z_threshold=spike_z_threshold,
        )
        anomalies = list(info["anomalies"])
        reasons: list[str] = []

        if not info["usable"]:
            if "nonfinite_values" in anomalies:
                reasons.append("Non-finite intensity values (NaN/Inf) detected.")
            if "i0_nonfinite" in anomalies:
                reasons.append("Non-finite I0 flux monitor values detected.")
            if "i0_nonpositive" in anomalies:
                reasons.append("Zero or negative I0 flux monitor detected; check beam/mesh.")
            unranked.append(
                XASSpotScore(
                    rank=0,
                    spot_id=spot.spot_id,
                    mode=spot.mode,
                    status="REJECT",
                    quality_score=0.0,
                    edge_jump_ratio=0.0,
                    peak_ev=None,
                    fwhm_ev=None,
                    shoulder_ratio=None,
                    pre_edge_noise=None,
                    peak_height=None,
                    i0_min_ratio=info["i0_min_ratio"],
                    reference_cosine_similarity=None,
                    reference_l2_distance=None,
                    peak_shift_ev=None,
                    shoulder_delta=None,
                    anomalies=tuple(dict.fromkeys(anomalies)),
                    reasons=tuple(reasons),
                )
            )
            continue

        edge_jump = float(info["edge_jump_ratio"])
        peak_ev = float(info["peak_ev"])
        fwhm_ev = info["fwhm_ev"]
        shoulder_ratio = info["shoulder_ratio"]

        if edge_jump < min_edge_jump_marginal and "collapsed_edge" not in anomalies:
            anomalies.append("collapsed_edge")

        ref_cos: float | None = None
        ref_l2: float | None = None
        peak_shift: float | None = None
        shoulder_delta: float | None = None
        if ref_info is not None and info["peak_height"] > 1e-12:
            peak_shift = float(peak_ev - ref_info["peak_ev"])
            if shoulder_ratio is not None and ref_info["shoulder_ratio"] is not None:
                shoulder_delta = float(shoulder_ratio - ref_info["shoulder_ratio"])
            e_lo = max(float(spot.energy_ev[0]), float(ref_info["energy"][0]))
            e_hi = min(float(spot.energy_ev[-1]), float(ref_info["energy"][-1]))
            if e_hi > e_lo:
                n_grid = max(32, min(256, spot.energy_ev.size))
                grid = np.linspace(e_lo, e_hi, n_grid)
                u = np.interp(grid, spot.energy_ev, info["y_corr"] / info["peak_height"])
                v = np.interp(grid, ref_info["energy"], ref_info["y_corr"] / ref_info["peak_height"])
                u = np.maximum(u, 0.0)
                v = np.maximum(v, 0.0)
                denom = float(np.linalg.norm(u) * np.linalg.norm(v))
                ref_cos = float(np.dot(u, v) / denom) if denom > 1e-18 else 0.0
                ref_l2 = float(np.sqrt(np.mean((u - v) ** 2)))

        # Classify status and generate clear operator-facing reasons.
        reject_hits: list[str] = []
        incomplete_hits: list[str] = []
        marginal_hits: list[str] = []

        if "saturated" in anomalies:
            reject_hits.append("Flat clipped peak top indicates detector saturation.")
        if "i0_collapsed" in anomalies:
            reject_hits.append(
                f"I0 flux monitor collapsed to {info['i0_min_ratio']:.2f}x median during scan."
            )
        if "collapsed_edge" in anomalies:
            reject_hits.append(
                f"Collapsed or missing absorption edge (edge jump SNR {edge_jump:.1f} < {min_edge_jump_marginal:.1f})."
            )
        elif edge_jump < min_edge_jump_pass:
            marginal_hits.append(
                f"Moderate edge jump SNR ({edge_jump:.1f} < {min_edge_jump_pass:.1f}); count rate may be weak."
            )

        if "TRUNCATED_SCAN" in anomalies:
            incomplete_hits.append(
                "Absorption peak lies at scan boundary or lacks both left/right half-maximum crossings; extend scan energy range."
            )
        if "MISSING_SHOULDER_COVERAGE" in anomalies:
            incomplete_hits.append(
                "High-energy shoulder window has <50% measured coverage; extend scan to higher photon energy before passing."
            )

        if shoulder_ratio is not None:
            if shoulder_ratio > max_shoulder_ratio_reject:
                reject_hits.append(
                    f"Strong high-energy shoulder ({shoulder_ratio:.2f} > {max_shoulder_ratio_reject:.2f}) "
                    "indicates under-reduced or impurity phase."
                )
            elif shoulder_ratio > max_shoulder_ratio_pass:
                marginal_hits.append(
                    f"Elevated high-energy shoulder ({shoulder_ratio:.2f} > {max_shoulder_ratio_pass:.2f}) "
                    "suggests partial under-reduction or hole-doped shoulder."
                )

        if fwhm_ev is not None:
            if fwhm_ev > max_fwhm_ev_reject:
                reject_hits.append(
                    f"Very broad absorption peak (FWHM {fwhm_ev:.2f} eV > {max_fwhm_ev_reject:.2f} eV)."
                )
            elif fwhm_ev > max_fwhm_ev_pass:
                marginal_hits.append(
                    f"Broadened absorption peak (FWHM {fwhm_ev:.2f} eV > {max_fwhm_ev_pass:.2f} eV)."
                )

        if "spike_outlier" in anomalies:
            marginal_hits.append("Single-bin readout/cosmic-ray spike detected in XAS trace.")

        if ref_cos is not None:
            if ref_cos < min_ref_similarity_reject:
                reject_hits.append(
                    f"Low similarity to known-good reference (cosine {ref_cos:.3f} < {min_ref_similarity_reject:.2f})."
                )
            elif ref_cos < min_ref_similarity_pass:
                marginal_hits.append(
                    f"Moderate deviation from reference lineshape (cosine {ref_cos:.3f} < {min_ref_similarity_pass:.2f})."
                )
        if peak_shift is not None:
            if abs(peak_shift) > max_peak_shift_ev_reject:
                reject_hits.append(
                    f"Large peak shift relative to reference ({peak_shift:+.2f} eV) suggests wrong valence/edge."
                )
            elif abs(peak_shift) > max_peak_shift_ev_pass:
                marginal_hits.append(
                    f"Noticeable peak shift relative to reference ({peak_shift:+.2f} eV)."
                )
        if shoulder_delta is not None:
            if shoulder_delta > max_shoulder_delta_reject:
                reject_hits.append(
                    f"High-energy shoulder exceeds reference by {shoulder_delta:+.2f} (under-reduced/oxidized spot)."
                )
            elif shoulder_delta > max_shoulder_delta_pass:
                marginal_hits.append(
                    f"High-energy shoulder elevated by {shoulder_delta:+.2f} relative to reference."
                )

        if reject_hits or any(a in fatal_anomalies for a in anomalies):
            status = "REJECT"
            reasons = reject_hits + incomplete_hits + marginal_hits
        elif incomplete_hits:
            status = "INCOMPLETE"
            reasons = incomplete_hits + marginal_hits
        elif marginal_hits:
            status = "MARGINAL"
            reasons = marginal_hits
        else:
            status = "PASS"
            sh_msg = f", shoulder {shoulder_ratio:.2f}" if shoulder_ratio is not None else ""
            ref_msg = f", ref cosine {ref_cos:.3f}" if ref_cos is not None else ""
            reasons = [f"Clean absorption edge (SNR {edge_jump:.1f}{sh_msg}{ref_msg}); ready for RIXS."]

        # Composite ranking score in [0, 100] (higher is better).
        # Never award bonus points for missing shoulder coverage or truncated FWHM.
        edge_score = 35.0 * min(1.0, np.log1p(max(edge_jump, 0.0)) / np.log1p(45.0))
        if shoulder_ratio is None:
            shoulder_score = 0.0
        else:
            shoulder_score = 30.0 * max(0.0, 1.0 - max(0.0, shoulder_ratio - 0.15) / 0.70)
        if fwhm_ev is None or "TRUNCATED_SCAN" in anomalies:
            fwhm_score = 0.0
        else:
            fwhm_score = 15.0 * max(0.0, 1.0 - max(0.0, fwhm_ev - 1.2) / 3.5)
        if ref_cos is not None:
            shift_pen = min(1.0, abs(peak_shift or 0.0) / 1.0)
            ref_score = 20.0 * max(0.0, (ref_cos - 0.70) / 0.30) * (1.0 - 0.5 * shift_pen)
        else:
            ref_score = 20.0 * (edge_score / 35.0)
        score = edge_score + shoulder_score + fwhm_score + ref_score
        if "spike_outlier" in anomalies:
            score -= 8.0
        if status == "REJECT":
            score = min(score * 0.35, 34.0)
        elif status == "INCOMPLETE":
            score = min(score * 0.45, 40.0)
        elif status == "MARGINAL":
            score = min(score, 74.0)
        score = float(np.clip(score, 0.0, 100.0))

        unranked.append(
            XASSpotScore(
                rank=0,
                spot_id=spot.spot_id,
                mode=spot.mode,
                status=status,
                quality_score=score,
                edge_jump_ratio=edge_jump,
                peak_ev=peak_ev,
                fwhm_ev=fwhm_ev,
                shoulder_ratio=shoulder_ratio,
                pre_edge_noise=float(info["pre_noise"]),
                peak_height=float(info["peak_height"]),
                i0_min_ratio=info["i0_min_ratio"],
                reference_cosine_similarity=ref_cos,
                reference_l2_distance=ref_l2,
                peak_shift_ev=peak_shift,
                shoulder_delta=shoulder_delta,
                anomalies=tuple(dict.fromkeys(anomalies)),
                reasons=tuple(reasons),
            )
        )

    priority = {"PASS": 0, "MARGINAL": 1, "INCOMPLETE": 2, "REJECT": 3}
    unranked.sort(key=lambda r: (priority[r.status], -r.quality_score, r.spot_id))
    return [
        XASSpotScore(
            rank=idx,
            spot_id=r.spot_id,
            mode=r.mode,
            status=r.status,
            quality_score=r.quality_score,
            edge_jump_ratio=r.edge_jump_ratio,
            peak_ev=r.peak_ev,
            fwhm_ev=r.fwhm_ev,
            shoulder_ratio=r.shoulder_ratio,
            pre_edge_noise=r.pre_edge_noise,
            peak_height=r.peak_height,
            i0_min_ratio=r.i0_min_ratio,
            reference_cosine_similarity=r.reference_cosine_similarity,
            reference_l2_distance=r.reference_l2_distance,
            peak_shift_ev=r.peak_shift_ev,
            shoulder_delta=r.shoulder_delta,
            anomalies=r.anomalies,
            reasons=r.reasons,
        )
        for idx, r in enumerate(unranked, 1)
    ]


# ---------------------------------------------------------------------------
# 2. Incident-Energy RIXS Map Fast Analyzer (emap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EMapScanInput:
    """One short RIXS spectrum acquired at a specific incident photon energy."""

    scan_id: str
    incident_ev: float
    loss_mev: np.ndarray
    intensity: np.ndarray
    exposure_s: float = 60.0
    i0: float | np.ndarray | None = None


@dataclass(frozen=True)
class EMapPointScore:
    """Per-incident-energy diagnostics and figure of merit."""

    rank: int
    scan_id: str
    incident_ev: float
    exposure_s: float
    peak_loss_mev: float | None
    target_signal: float
    noise_est: float
    snr: float
    snr_per_sqrt_min: float
    elastic_wing_ratio: float | None
    raman_consistent: bool
    saturated: bool
    anomalies: tuple[str, ...]
    inelastic_z: float = 0.0
    delta_rss_frac: float = 0.0


@dataclass(frozen=True)
class EMapAnalysis:
    """Incident-energy map Raman vs fluorescence diagnosis and optimal Ei pick."""

    classification: str
    slope: float | None
    slope_se: float | None
    correlation_r: float | None
    r_squared: float | None
    median_peak_loss_mev: float | None
    peak_scatter_mev: float | None
    target_window_mev: tuple[float, float]
    resolution_mev: float
    best_incident_ev: float | None
    best_scan_id: str | None
    best_snr_per_sqrt_min: float | None
    recommendation: str
    points: tuple[EMapPointScore, ...]
    common_loss_mev: np.ndarray
    interpolated_intensities: np.ndarray


def _coerce_emap_scan(item: EMapScanInput | Mapping[str, Any]) -> EMapScanInput:
    if isinstance(item, EMapScanInput):
        scan = item
    elif isinstance(item, Mapping):
        scan = EMapScanInput(
            scan_id=str(item["scan_id"]),
            incident_ev=float(item["incident_ev"]),
            loss_mev=np.asarray(item["loss_mev"], dtype=float),
            intensity=np.asarray(item["intensity"], dtype=float),
            exposure_s=float(item.get("exposure_s", 60.0)),
            i0=item.get("i0"),
        )
    else:
        raise TypeError("Each scan must be an EMapScanInput or mapping.")
    scan_id = scan.scan_id.strip()
    if not scan_id:
        raise ValueError("scan_id must be non-empty.")
    ei = float(scan.incident_ev)
    exp = float(scan.exposure_s)
    if not np.isfinite(ei) or ei <= 0.0:
        raise ValueError(f"{scan_id}: incident_ev must be finite and positive.")
    if not np.isfinite(exp) or exp <= 0.0:
        raise ValueError(f"{scan_id}: exposure_s must be finite and positive.")
    loss = _as_1d_float(scan.loss_mev, f"{scan_id}.loss_mev")
    inten = _as_1d_float(scan.intensity, f"{scan_id}.intensity")
    if loss.shape != inten.shape or loss.size < 8:
        raise ValueError(f"{scan_id}: need at least 8 matching loss_mev and intensity bins.")
    if not np.isfinite(loss).all() or np.any(np.diff(loss) <= 0.0):
        raise ValueError(f"{scan_id}: loss_mev must be finite and strictly ascending.")
    i0_val = scan.i0
    if i0_val is not None:
        if np.ndim(i0_val) == 0:
            i0_val = float(i0_val)
        else:
            i0_val = _as_1d_float(i0_val, f"{scan_id}.i0")
            if i0_val.shape != loss.shape:
                raise ValueError(f"{scan_id}: array i0 must match loss_mev length.")
    return EMapScanInput(
        scan_id=scan_id,
        incident_ev=ei,
        loss_mev=loss,
        intensity=inten,
        exposure_s=exp,
        i0=i0_val,
    )


def _fit_emap_null_and_inelastic(
    loss: np.ndarray,
    y_norm: np.ndarray,
    raw_y: np.ndarray,
    i0_arr: np.ndarray,
    *,
    is_counts: bool,
    resolution_mev: float,
    ov_lo: float,
    ov_hi: float,
    lo_req: float,
    hi_req: float,
) -> dict[str, Any]:
    """Fit elastic-only null model vs null + inelastic peak model for one E-map scan."""
    # Restrict fitting to the relevant local region (elastic + target window + local flank)
    # so far-off high-energy dd excitations do not distort the local linear baseline.
    has_el_nearby = bool(
        loss[0] <= 1.5 * resolution_mev
        and loss[-1] >= -1.5 * resolution_mev
        and lo_req <= max(5.0 * resolution_mev, 260.0)
    )
    if has_el_nearby:
        fit_hi = hi_req + max(2.0 * resolution_mev, 0.35 * (hi_req - lo_req))
        fit_mask = loss <= fit_hi
        if int(np.sum(fit_mask)) < 12:
            fit_mask = np.ones(loss.size, dtype=bool)
    else:
        pad = max(2.0 * resolution_mev, 0.25 * (hi_req - lo_req))
        fit_mask = (loss >= lo_req - pad) & (loss <= hi_req + pad)
        if int(np.sum(fit_mask)) < 12:
            fit_mask = np.ones(loss.size, dtype=bool)
        has_el_nearby = bool(
            loss[fit_mask][0] <= 1.5 * resolution_mev
            and loss[fit_mask][-1] >= -1.5 * resolution_mev
        )

    x_fit = loss[fit_mask]
    y_fit = y_norm[fit_mask]
    raw_fit = raw_y[fit_mask]
    i0_fit = i0_arr[fit_mask]
    step = max(float(np.median(np.diff(x_fit))), 0.5)

    y_scale = max(float(np.max(np.abs(y_fit))), 1e-30)
    y_s = y_fit / y_scale
    x_mid = 0.5 * (float(x_fit[0]) + float(x_fit[-1]))
    x_span = max(float(x_fit[-1] - x_fit[0]), 1.0)
    u_fit = (x_fit - x_mid) / x_span

    allow_delta0 = bool(has_el_nearby and x_fit[0] <= -0.35 * resolution_mev)

    if is_counts:
        raw_sm = _moving_avg_3(np.maximum(raw_fit, 0.0))
        sigma_s = np.sqrt(np.maximum(raw_fit, 1.0)) / (i0_fit * y_scale)
    else:
        # Use full high-loss tail (second-difference MAD annihilates smooth dd/bg curves
        # while avoiding high variance from tiny 10-bin cropped tails).
        full_tail_hi = loss >= hi_req
        tail_lo = x_fit <= -1.5 * resolution_mev
        if int(np.sum(full_tail_hi)) >= 8:
            sig_bg = _second_diff_noise(y_norm[full_tail_hi] / y_scale)
        elif int(np.sum(tail_lo)) >= 8:
            sig_bg = _second_diff_noise(y_s[tail_lo])
        else:
            win_sub = (x_fit >= ov_lo) & (x_fit <= ov_hi)
            sig_bg = _second_diff_noise(y_s[win_sub]) if int(np.sum(win_sub)) >= 6 else _second_diff_noise(y_s)
        y_span_s = float(np.ptp(y_s))
        sig_floor = 1e-6 * y_span_s if y_span_s > 0.0 else 1e-6
        sig_bg = max(sig_bg, sig_floor)
        sigma_s = np.hypot(sig_bg, 1e-4 * np.maximum(y_s, 0.0))

    # --- 1. Elastic-only null model (free center, amplitude, Voigt FWHM & eta + linear bg) ---
    def _fit_null(sig_vec: np.ndarray, p_start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        inv_s = 1.0 / np.maximum(sig_vec, 1e-30)
        if not has_el_nearby:
            design = np.column_stack([np.ones_like(u_fit), u_fit])
            dw = design * inv_s[:, None]
            dtd = dw.T @ dw
            dtd[np.diag_indices_from(dtd)] += 1e-12 * np.maximum(np.diag(dtd), 1.0)
            coef = np.linalg.solve(dtd, dw.T @ (y_s * inv_s))
            y_pred = design @ coef
            return coef, y_pred, np.zeros_like(y_pred)

        if p_start is None:
            non_el = np.abs(x_fit) > 1.5 * resolution_mev
            c0_0 = float(np.percentile(y_s[non_el], 20)) if np.any(non_el) else float(np.min(y_s))
            c1_0 = 0.0
            el_win = np.abs(x_fit) <= max(resolution_mev, 25.0)
            a_el_0 = max(0.0, float(np.max(y_s[el_win])) - c0_0) if np.any(el_win) else 0.0
            if allow_delta0:
                p0 = np.array([a_el_0, 0.0, 1.0, 0.05, c0_0, c1_0], dtype=float)
            else:
                p0 = np.array([a_el_0, 1.0, 0.05, c0_0, c1_0], dtype=float)
        else:
            p0 = p_start.copy()

        if allow_delta0:
            lb = np.array([0.0, -0.75 * resolution_mev, 0.35, 0.0, -np.inf, -np.inf], dtype=float)
            ub = np.array([np.inf, 0.75 * resolution_mev, 3.0, 0.60, np.inf, np.inf], dtype=float)
        else:
            lb = np.array([0.0, 0.35, 0.0, -np.inf, -np.inf], dtype=float)
            ub = np.array([np.inf, 3.0, 0.60, np.inf, np.inf], dtype=float)
        p0 = np.clip(p0, lb + 1e-9, ub - 1e-9)

        def _eval_null(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if allow_delta0:
                a_el, d0, fscale, eta, c0, c1 = p
            else:
                a_el, fscale, eta, c0, c1 = p
                d0 = 0.0
            el_c = float(a_el) * _elastic_voigt(x_fit, resolution_mev, float(d0), float(fscale), float(eta))
            bg_c = float(c0) + float(c1) * u_fit
            return el_c + bg_c, el_c

        def _res_null(p: np.ndarray) -> np.ndarray:
            pred, _ = _eval_null(p)
            return (pred - y_s) * inv_s

        fit_n = least_squares(_res_null, p0, bounds=(lb, ub), method="trf", max_nfev=70, x_scale="jac")
        y_pred, el_pred = _eval_null(fit_n.x)
        return fit_n.x, y_pred, el_pred

    p_null, y_null_s, y_el_null_s = _fit_null(sigma_s)
    if is_counts:
        # Stage 2: model-based Poisson variance avoids Neyman chi-squared bias across steep elastic peaks.
        mu_null_raw = np.maximum(y_null_s * y_scale * i0_fit, 1.0)
        sigma_s = np.sqrt(np.maximum(mu_null_raw, raw_sm)) / (i0_fit * y_scale)
        p_null, y_null_s, y_el_null_s = _fit_null(sigma_s, p_start=p_null)

    inv_sig = 1.0 / np.maximum(sigma_s, 1e-30)
    rss_null_w = float(np.sum(((y_s - y_null_s) * inv_sig) ** 2))

    # --- 2. Alternative model: null + nonnegative resolution-bounded inelastic peak in [ov_lo, ov_hi] ---
    win_mask = (x_fit >= ov_lo) & (x_fit <= ov_hi)
    sig_in_lo = max(0.25 * resolution_mev, 1.2 * step)
    sig_in_hi = max(0.60 * (ov_hi - ov_lo), 2.5 * resolution_mev)
    if sig_in_hi <= sig_in_lo:
        sig_in_hi = sig_in_lo * 2.0

    resid_null = y_s - y_null_s
    x_win = x_fit[win_mask]
    r_win_sm = _moving_avg_3(resid_null[win_mask]) if np.any(win_mask) else np.zeros(1)
    c_candidates = list(np.linspace(ov_lo, ov_hi, 15))
    if x_win.size > 0:
        c_candidates.append(float(x_win[int(np.argmax(r_win_sm))]))
    sig_candidates = sorted(
        {
            float(np.clip(0.45 * resolution_mev, sig_in_lo, sig_in_hi)),
            float(np.clip(0.90 * resolution_mev, sig_in_lo, sig_in_hi)),
            float(np.clip(0.22 * (ov_hi - ov_lo), sig_in_lo, sig_in_hi)),
        }
    )

    best_score = -1.0
    c_in_0 = 0.5 * (ov_lo + ov_hi)
    sig_in_0 = sig_candidates[0]
    a_in_0 = 0.0
    rw = resid_null * inv_sig
    for c_try in c_candidates:
        for s_try in sig_candidates:
            g_try = np.exp(-0.5 * ((x_fit - c_try) / s_try) ** 2)
            gw = g_try * inv_sig
            gn2 = float(np.sum(gw * gw))
            if gn2 <= 1e-18:
                continue
            dot = float(np.sum(gw * rw))
            if dot <= 0.0:
                continue
            amp_try = dot / gn2
            gain = amp_try * dot
            if gain > best_score:
                best_score = gain
                c_in_0 = float(c_try)
                sig_in_0 = float(s_try)
                a_in_0 = float(amp_try)

    if has_el_nearby:
        if allow_delta0:
            lb_n = np.array([0.0, -0.75 * resolution_mev, 0.35, 0.0, -np.inf, -np.inf], dtype=float)
            ub_n = np.array([np.inf, 0.75 * resolution_mev, 3.0, 0.60, np.inf, np.inf], dtype=float)
        else:
            lb_n = np.array([0.0, 0.35, 0.0, -np.inf, -np.inf], dtype=float)
            ub_n = np.array([np.inf, 3.0, 0.60, np.inf, np.inf], dtype=float)
    else:
        lb_n = np.array([-np.inf, -np.inf], dtype=float)
        ub_n = np.array([np.inf, np.inf], dtype=float)

    lb_alt = np.concatenate([lb_n, np.array([0.0, ov_lo, sig_in_lo], dtype=float)])
    ub_alt = np.concatenate([ub_n, np.array([np.inf, ov_hi, sig_in_hi], dtype=float)])
    p0_alt = np.concatenate([p_null, np.array([max(a_in_0, 0.0), c_in_0, sig_in_0], dtype=float)])
    p0_alt = np.clip(p0_alt, lb_alt + 1e-9, ub_alt - 1e-9)

    def _eval_alt(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if has_el_nearby:
            if allow_delta0:
                a_el, d0, fscale, eta, c0, c1, a_in, c_in, s_in = p
            else:
                a_el, fscale, eta, c0, c1, a_in, c_in, s_in = p
                d0 = 0.0
            el_c = float(a_el) * _elastic_voigt(x_fit, resolution_mev, float(d0), float(fscale), float(eta))
            bg_c = float(c0) + float(c1) * u_fit
        else:
            c0, c1, a_in, c_in, s_in = p
            el_c = np.zeros_like(x_fit)
            bg_c = float(c0) + float(c1) * u_fit
        in_c = float(a_in) * np.exp(-0.5 * ((x_fit - float(c_in)) / float(s_in)) ** 2)
        return el_c + bg_c + in_c, el_c, bg_c

    def _res_alt(p: np.ndarray) -> np.ndarray:
        pred, _, _ = _eval_alt(p)
        return (pred - y_s) * inv_sig

    fit_a = least_squares(_res_alt, p0_alt, bounds=(lb_alt, ub_alt), method="trf", max_nfev=80, x_scale="jac")
    y_alt_s, y_el_alt_s, y_bg_alt_s = _eval_alt(fit_a.x)
    rss_alt_w = float(np.sum(((y_s - y_alt_s) * inv_sig) ** 2))
    if rss_alt_w > rss_null_w:
        rss_alt_w = rss_null_w
        a_in_s = 0.0
        c_in_hat = float(c_in_0)
        y_el_use_p = p_null
    else:
        a_in_s = float(fit_a.x[-3])
        c_in_hat = float(fit_a.x[-2])
        y_el_use_p = fit_a.x[:-3]

    dof_alt = max(1, x_fit.size - fit_a.x.size)
    chi2_red_alt = float(rss_alt_w / dof_alt)
    delta_chi2 = max(0.0, rss_null_w - rss_alt_w)
    delta_chi2_adj = delta_chi2 / max(1.0, chi2_red_alt)
    inelastic_z = float(np.sqrt(delta_chi2_adj))
    delta_rss_frac = float(delta_chi2 / max(rss_null_w, 1e-12))

    # Evaluate elastic profile across full loss grid for output interpolation.
    if has_el_nearby:
        if allow_delta0:
            a_el_u, d0_u, fscale_u, eta_u = y_el_use_p[0], y_el_use_p[1], y_el_use_p[2], y_el_use_p[3]
        else:
            a_el_u, fscale_u, eta_u = y_el_use_p[0], y_el_use_p[1], y_el_use_p[2]
            d0_u = 0.0
        el_full = float(a_el_u * y_scale) * _elastic_voigt(
            loss, resolution_mev, float(d0_u), float(fscale_u), float(eta_u)
        )
        el_peak_h = float(a_el_u * y_scale)
    else:
        el_full = np.zeros_like(loss)
        el_peak_h = None

    a_in_hat = float(a_in_s * y_scale)
    near_pk = np.abs(x_fit - c_in_hat) <= max(0.5 * resolution_mev, step)
    noise_est = (
        float(np.median(sigma_s[near_pk]) * y_scale)
        if np.any(near_pk)
        else float(np.median(sigma_s) * y_scale)
    )
    noise_est = max(noise_est, 1e-30)
    peak_snr = float(a_in_hat / noise_est)

    elastic_wing_ratio: float | None = None
    if el_peak_h is not None:
        elastic_wing_ratio = float(el_peak_h / max(a_in_hat, noise_est, 1e-30))

    return dict(
        y_no_el=y_norm - el_full,
        peak_loss=c_in_hat,
        target_signal=a_in_hat,
        noise_est=noise_est,
        peak_snr=peak_snr,
        inelastic_z=inelastic_z,
        delta_rss_frac=delta_rss_frac,
        elastic_wing_ratio=elastic_wing_ratio,
    )


def analyze_incident_energy_map(
    scans: Sequence[EMapScanInput | Mapping[str, Any]],
    *,
    target_window_mev: tuple[float, float] = (40.0, 260.0),
    resolution_mev: float = 50.0,
    elastic_half_window_mev: float | None = None,
    raman_slope_tol: float = 0.30,
    fluorescence_slope_tol: float = 0.35,
    min_feature_snr: float = 3.0,
) -> EMapAnalysis:
    """Analyze a short incident-energy RIXS map to separate Raman vs fluorescence and pick optimal Ei."""
    if len(scans) < 3:
        raise ValueError("Incident-energy map analysis requires at least 3 spectra at different incident_ev.")
    if not np.isfinite(resolution_mev) or resolution_mev <= 0.0:
        raise ValueError("resolution_mev must be finite and positive.")
    if (
        len(target_window_mev) != 2
        or not np.isfinite(target_window_mev).all()
        or target_window_mev[1] <= target_window_mev[0]
    ):
        raise ValueError("target_window_mev must be (lo, hi) with lo < hi.")
    el_half = 0.5 * resolution_mev if elastic_half_window_mev is None else float(elastic_half_window_mev)
    if not np.isfinite(el_half) or el_half <= 0.0:
        raise ValueError("elastic_half_window_mev must be finite and positive.")

    coerced = [_coerce_emap_scan(s) for s in scans]
    if len({s.scan_id for s in coerced}) != len(coerced):
        raise ValueError("scan_id values must be unique.")
    if len({round(s.incident_ev, 6) for s in coerced}) < 3:
        raise ValueError("Need at least 3 distinct incident_ev values to classify Raman vs fluorescence.")

    coerced.sort(key=lambda s: (s.incident_ev, s.scan_id))

    lo_req, hi_req = float(target_window_mev[0]), float(target_window_mev[1])
    ov_lo = max(lo_req, max(float(s.loss_mev[0]) for s in coerced))
    ov_hi = min(hi_req, min(float(s.loss_mev[-1]) for s in coerced))
    if ov_hi <= ov_lo:
        raise ValueError(
            f"Scans do not overlap inside target_window_mev={target_window_mev}."
        )
    step = float(np.median([float(np.median(np.diff(s.loss_mev))) for s in coerced]))
    n_grid = int(np.clip(round((ov_hi - ov_lo) / max(step, 0.5)) + 1, 24, 512))
    common_loss = np.linspace(ov_lo, ov_hi, n_grid)

    interp_rows: list[np.ndarray] = []
    raw_records: list[dict[str, Any]] = []
    z_gate = max(4.5, float(min_feature_snr))

    for scan in coerced:
        anomalies: list[str] = []
        raw_y = scan.intensity
        if not np.isfinite(raw_y).all():
            anomalies.append("nonfinite_intensity")
        saturated = _detect_flat_saturation(raw_y) if "nonfinite_intensity" not in anomalies else False
        if saturated:
            anomalies.append("saturated")

        i0_arr = np.ones_like(raw_y, dtype=float)
        bad_i0 = False
        if scan.i0 is not None:
            i0_in = np.asarray(scan.i0, dtype=float)
            if not np.isfinite(i0_in).all() or np.any(i0_in <= 0.0):
                anomalies.append("i0_invalid")
                bad_i0 = True
            else:
                i0_arr = np.broadcast_to(i0_in, raw_y.shape).astype(float)

        if "nonfinite_intensity" in anomalies or bad_i0:
            interp_rows.append(np.zeros_like(common_loss))
            raw_records.append(
                dict(
                    scan=scan,
                    peak_loss=None,
                    target_signal=0.0,
                    noise_est=0.0,
                    snr=0.0,
                    snr_per_sqrt_min=0.0,
                    elastic_wing_ratio=None,
                    inelastic_z=0.0,
                    delta_rss_frac=0.0,
                    significant=False,
                    saturated=saturated,
                    anomalies=tuple(anomalies),
                )
            )
            continue

        is_counts = _looks_like_poisson_counts(raw_y)
        y_norm = raw_y / i0_arr if scan.i0 is not None else raw_y.copy()

        fit_res = _fit_emap_null_and_inelastic(
            scan.loss_mev,
            y_norm,
            raw_y,
            i0_arr,
            is_counts=is_counts,
            resolution_mev=resolution_mev,
            ov_lo=ov_lo,
            ov_hi=ov_hi,
            lo_req=lo_req,
            hi_req=hi_req,
        )
        y_win = np.interp(common_loss, scan.loss_mev, fit_res["y_no_el"])
        interp_rows.append(y_win)

        inelastic_z = float(fit_res["inelastic_z"])
        delta_rss_frac = float(fit_res["delta_rss_frac"])
        peak_snr = float(fit_res["peak_snr"])
        significant = bool(
            fit_res["target_signal"] > 0.0
            and inelastic_z >= z_gate
            and delta_rss_frac >= 0.05
            and peak_snr >= 1.5
        )

        snr = peak_snr if significant else min(peak_snr, inelastic_z)
        exposure_min = scan.exposure_s / 60.0
        snr_per_sqrt_min = float(snr / np.sqrt(exposure_min))

        raw_records.append(
            dict(
                scan=scan,
                peak_loss=float(fit_res["peak_loss"]) if significant else None,
                target_signal=float(fit_res["target_signal"]) if significant else 0.0,
                noise_est=float(fit_res["noise_est"]),
                snr=float(snr),
                snr_per_sqrt_min=snr_per_sqrt_min,
                elastic_wing_ratio=fit_res["elastic_wing_ratio"],
                inelastic_z=inelastic_z,
                delta_rss_frac=delta_rss_frac,
                significant=significant,
                saturated=saturated,
                anomalies=tuple(anomalies),
            )
        )

    # Track peak centroid vs incident_ev across usable points with statistically significant inelastic excess.
    track = [
        r
        for r in raw_records
        if not r["saturated"]
        and not r["anomalies"]
        and r["significant"]
        and r["peak_loss"] is not None
        and r["snr"] >= min_feature_snr
    ]

    slope: float | None = None
    slope_se: float | None = None
    corr_r: float | None = None
    r_squared: float | None = None
    median_peak: float | None = None
    peak_scatter: float | None = None

    if len(track) < 3:
        classification = "NO_INELASTIC_SIGNAL"
    else:
        classification = "MIXED_OR_UNCERTAIN"
        ei_mev = np.array([r["scan"].incident_ev * 1000.0 for r in track], dtype=float)
        pk_mev = np.array([r["peak_loss"] for r in track], dtype=float)
        weights = np.array([max(r["snr"], 1.0) ** 2 for r in track], dtype=float)

        w_sum = float(np.sum(weights))
        x_bar = float(np.sum(weights * ei_mev) / w_sum)
        y_bar = float(np.sum(weights * pk_mev) / w_sum)
        dx = ei_mev - x_bar
        dy = pk_mev - y_bar
        sxx = float(np.sum(weights * dx * dx))
        syy = float(np.sum(weights * dy * dy))
        sxy = float(np.sum(weights * dx * dy))

        if sxx > 1e-12:
            slope = float(sxy / sxx)
            pred = y_bar + slope * dx
            resid = pk_mev - pred
            dof = max(1, len(track) - 2)
            rss_w = float(np.sum(weights * resid * resid))
            rms_resid = float(np.sqrt(np.mean(resid * resid)))
            slope_se = float(np.sqrt(max(rss_w / dof, 0.0) / sxx))
            if syy > 1e-12:
                corr_r = float(np.clip(sxy / np.sqrt(sxx * syy), -1.0, 1.0))
                r_squared = float(corr_r * corr_r)
            else:
                corr_r = 0.0
                r_squared = 0.0
            median_peak = float(np.median(pk_mev))
            peak_scatter = float(np.sqrt(np.mean((pk_mev - median_peak) ** 2)))

            raman_scatter_tol = max(0.55 * resolution_mev, 0.16 * (ov_hi - ov_lo))
            if abs(slope) <= raman_slope_tol and rms_resid <= raman_scatter_tol and slope_se <= 0.40:
                classification = "RAMAN_LIKE"
            elif (
                abs(slope - 1.0) <= fluorescence_slope_tol
                and corr_r >= 0.75
                and slope_se <= 0.45
            ):
                classification = "FLUORESCENCE_LIKE"
            else:
                classification = "MIXED_OR_UNCERTAIN"

    raman_tol = max(0.75 * resolution_mev, 25.0)
    scored: list[EMapPointScore] = []
    for r in raw_records:
        raman_ok = (
            classification == "RAMAN_LIKE"
            and not r["saturated"]
            and not r["anomalies"]
            and r["significant"]
            and r["peak_loss"] is not None
            and median_peak is not None
            and abs(r["peak_loss"] - median_peak) <= raman_tol
            and r["snr"] >= min_feature_snr
        )
        scored.append(
            EMapPointScore(
                rank=0,
                scan_id=r["scan"].scan_id,
                incident_ev=float(r["scan"].incident_ev),
                exposure_s=float(r["scan"].exposure_s),
                peak_loss_mev=r["peak_loss"],
                target_signal=float(r["target_signal"]),
                noise_est=float(r["noise_est"]),
                snr=float(r["snr"]),
                snr_per_sqrt_min=float(r["snr_per_sqrt_min"]),
                elastic_wing_ratio=r["elastic_wing_ratio"],
                raman_consistent=bool(raman_ok),
                saturated=bool(r["saturated"]),
                anomalies=r["anomalies"],
                inelastic_z=float(r["inelastic_z"]),
                delta_rss_frac=float(r["delta_rss_frac"]),
            )
        )

    # Rank: non-saturated Raman-consistent first, then highest snr_per_sqrt_min, lower elastic ratio.
    def _sort_key(p: EMapPointScore) -> tuple[Any, ...]:
        usable = not p.saturated and not p.anomalies
        el_tie = 0.0 if p.elastic_wing_ratio is None else p.elastic_wing_ratio
        return (
            0 if p.raman_consistent else 1,
            0 if usable else 1,
            -p.snr_per_sqrt_min,
            el_tie,
            p.scan_id,
        )

    scored.sort(key=_sort_key)
    ranked_points = tuple(
        EMapPointScore(
            rank=idx,
            scan_id=p.scan_id,
            incident_ev=p.incident_ev,
            exposure_s=p.exposure_s,
            peak_loss_mev=p.peak_loss_mev,
            target_signal=p.target_signal,
            noise_est=p.noise_est,
            snr=p.snr,
            snr_per_sqrt_min=p.snr_per_sqrt_min,
            elastic_wing_ratio=p.elastic_wing_ratio,
            raman_consistent=p.raman_consistent,
            saturated=p.saturated,
            anomalies=p.anomalies,
            inelastic_z=p.inelastic_z,
            delta_rss_frac=p.delta_rss_frac,
        )
        for idx, p in enumerate(scored, 1)
    )

    raman_candidates = [p for p in ranked_points if p.raman_consistent]
    best_incident_ev: float | None = None
    best_scan_id: str | None = None
    best_snr_rate: float | None = None

    if raman_candidates:
        top = raman_candidates[0]
        best_incident_ev = top.incident_ev
        best_scan_id = top.scan_id
        best_snr_rate = top.snr_per_sqrt_min
        recommendation = (
            f"RAMAN_LIKE feature near {median_peak:.1f} meV (slope {slope:+.2f}); "
            f"acquire at incident_ev = {top.incident_ev:.3f} eV ({top.scan_id}, "
            f"SNR/sqrt(min) = {top.snr_per_sqrt_min:.2f})."
        )
    elif classification == "NO_INELASTIC_SIGNAL":
        recommendation = (
            "No statistically significant inelastic excitation detected above elastic-only null model; "
            "verify sample resonance, exposure time, or target_window_mev before committing long scans."
        )
    elif classification == "FLUORESCENCE_LIKE":
        recommendation = (
            f"FLUORESCENCE_LIKE shifting feature detected (slope {slope:+.2f}, r = {corr_r:.2f}); "
            "do not lock onto this emission-line background—adjust target_window_mev or tune incident_ev."
        )
    else:
        recommendation = (
            "MIXED_OR_UNCERTAIN dispersion across incident energies "
            f"(slope = {'N/A' if slope is None else f'{slope:+.2f}'}); "
            "verify SNR, incident-energy step, or overlapping fluorescence before committing long scans."
        )

    return EMapAnalysis(
        classification=classification,
        slope=slope,
        slope_se=slope_se,
        correlation_r=corr_r,
        r_squared=r_squared,
        median_peak_loss_mev=median_peak,
        peak_scatter_mev=peak_scatter,
        target_window_mev=(lo_req, hi_req),
        resolution_mev=float(resolution_mev),
        best_incident_ev=best_incident_ev,
        best_scan_id=best_scan_id,
        best_snr_per_sqrt_min=best_snr_rate,
        recommendation=recommendation,
        points=ranked_points,
        common_loss_mev=common_loss,
        interpolated_intensities=np.vstack(interp_rows),
    )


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


def _svg_polyline(xs: np.ndarray, ys: np.ndarray, x0: float, x1: float, y0: float, y1: float, pad_l: float, pad_t: float, plot_w: float, plot_h: float) -> str:
    dx = max(x1 - x0, 1e-12)
    dy = max(y1 - y0, 1e-12)
    pts = []
    for xv, yv in zip(xs, ys):
        if not (np.isfinite(xv) and np.isfinite(yv)):
            continue
        px = pad_l + (float(xv) - x0) / dx * plot_w
        py = pad_t + plot_h - (float(yv) - y0) / dy * plot_h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_spectrum_svg(result: LiveTriageResult) -> str:
    w, h = 640, 320
    pad_l, pad_r, pad_t, pad_b = 58, 20, 26, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    x = result.loss_mev
    if x.size < 2:
        return "<svg width='640' height='120'><text x='20' y='60'>No spectrum data</text></svg>"

    x0, x1 = float(x[0]), float(x[-1])
    y_all = np.concatenate([result.cumulative_intensity, result.fit_total, result.fit_magnetic, result.fit_background])
    y0 = float(min(0.0, np.min(y_all)))
    y1 = float(np.max(y_all))
    if y1 <= y0:
        y1 = y0 + 1.0
    y1 = y0 + 1.08 * (y1 - y0)

    def sx(v: float) -> float:
        return pad_l + (v - x0) / max(x1 - x0, 1e-12) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (v - y0) / max(y1 - y0, 1e-12) * ph

    t_lo, t_hi = result.target_window_mev
    sh_x0 = sx(max(x0, t_lo))
    sh_x1 = sx(min(x1, t_hi))
    shade = (
        f'<rect x="{sh_x0:.1f}" y="{pad_t}" width="{max(0.0, sh_x1 - sh_x0):.1f}" '
        f'height="{ph}" fill="#e0f2fe" opacity="0.55"/>'
        if sh_x1 > sh_x0
        else ""
    )

    obs_pts = _svg_polyline(x, result.cumulative_intensity, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    tot_pts = _svg_polyline(x, result.fit_total, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    mag_pts = _svg_polyline(x, result.fit_magnetic, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    el_pts = _svg_polyline(x, result.fit_elastic, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    bg_pts = _svg_polyline(x, result.fit_background, x0, x1, y0, y1, pad_l, pad_t, pw, ph)

    # Filled polygon for magnetic peak component.
    base_y = sy(max(0.0, y0))
    mag_fill = (
        f'<polygon points="{sx(x0):.1f},{base_y:.1f} {mag_pts} {sx(x1):.1f},{base_y:.1f}" '
        'fill="#2563eb" opacity="0.18"/>'
        if mag_pts
        else ""
    )

    peak_marker = ""
    if result.latest_peak_mev is not None and x0 <= result.latest_peak_mev <= x1:
        px = sx(result.latest_peak_mev)
        peak_marker = (
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" '
            'stroke="#1d4ed8" stroke-dasharray="4,3" stroke-width="1.3"/>'
            f'<text x="{min(px + 4, w - 95):.1f}" y="{pad_t + 14}" font-size="11" fill="#1d4ed8">'
            f'Peak {result.latest_peak_mev:.1f} meV</text>'
        )

    xticks = np.linspace(x0, x1, 6)
    yticks = np.linspace(y0, y1, 5)
    grid_lines = []
    for xv in xticks:
        px = sx(float(xv))
        grid_lines.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{px:.1f}" y="{pad_t + ph + 16}" font-size="10" text-anchor="middle" fill="#475569">{xv:.0f}</text>'
        )
    for yv in yticks:
        py = sy(float(yv))
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{py + 3:.1f}" font-size="10" text-anchor="end" fill="#475569">{yv:.3g}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Latest cumulative RIXS spectrum and fit">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>'
        f'{shade}'
        f'{"".join(grid_lines)}'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>'
        f'{mag_fill}'
        f'<polyline points="{bg_pts}" fill="none" stroke="#64748b" stroke-width="1.3" stroke-dasharray="5,3"/>'
        f'<polyline points="{el_pts}" fill="none" stroke="#d97706" stroke-width="1.3" stroke-dasharray="3,2"/>'
        f'<polyline points="{mag_pts}" fill="none" stroke="#2563eb" stroke-width="2.0"/>'
        f'<polyline points="{obs_pts}" fill="none" stroke="#0f172a" stroke-width="1.4" opacity="0.72"/>'
        f'<polyline points="{tot_pts}" fill="none" stroke="#dc2626" stroke-width="1.8"/>'
        f'{peak_marker}'
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 8}" font-size="11" text-anchor="middle" fill="#334155">Energy Loss (meV)</text>'
        f'<text x="16" y="{pad_t + ph / 2:.1f}" font-size="11" text-anchor="middle" fill="#334155" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})">Cumulative Intensity</text>'
        f'<g font-size="10" fill="#334155">'
        f'<line x1="{pad_l + 6}" y1="13" x2="{pad_l + 20}" y2="13" stroke="#0f172a" stroke-width="1.6"/>'
        f'<text x="{pad_l + 24}" y="16">Observed</text>'
        f'<line x1="{pad_l + 85}" y1="13" x2="{pad_l + 99}" y2="13" stroke="#dc2626" stroke-width="1.8"/>'
        f'<text x="{pad_l + 103}" y="16">Total Fit</text>'
        f'<line x1="{pad_l + 158}" y1="13" x2="{pad_l + 172}" y2="13" stroke="#2563eb" stroke-width="2.0"/>'
        f'<text x="{pad_l + 176}" y="16">Magnetic</text>'
        f'<line x1="{pad_l + 234}" y1="13" x2="{pad_l + 248}" y2="13" stroke="#d97706" stroke-width="1.5" stroke-dasharray="3,2"/>'
        f'<text x="{pad_l + 252}" y="16">Elastic</text>'
        f'<line x1="{pad_l + 298}" y1="13" x2="{pad_l + 312}" y2="13" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,3"/>'
        f'<text x="{pad_l + 316}" y="16">Background</text>'
        f'</g></svg>'
    )


def _render_convergence_svg(result: LiveTriageResult) -> str:
    w, h = 540, 320
    pad_l, pad_r, pad_t, pad_b = 54, 22, 26, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    if not result.has_timing:
        pts = [
            (float(fe.frame_index), fe.peak_se_mev)
            for fe in result.frames
            if not fe.excluded and fe.peak_se_mev is not None and np.isfinite(fe.peak_se_mev)
        ]
    else:
        pts = [
            (float(fe.elapsed_s) / 60.0, fe.peak_se_mev)
            for fe in result.frames
            if not fe.excluded
            and fe.elapsed_s is not None
            and fe.peak_se_mev is not None
            and np.isfinite(fe.peak_se_mev)
        ]
    if not pts:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Uncertainty convergence">'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>'
            f'<text x="{w / 2:.0f}" y="{h / 2:.0f}" font-size="13" text-anchor="middle" fill="#64748b">'
            'Peak uncertainty unresolved in current frames</text></svg>'
        )

    ts = np.array([p[0] for p in pts], dtype=float)
    ses = np.array([p[1] for p in pts], dtype=float)
    x0 = 0.0
    t_forecast_end = ts[-1]
    if result.has_timing and result.estimated_remaining_min is not None and result.estimated_remaining_min > 0.0:
        t_forecast_end = min(ts[-1] + result.estimated_remaining_min, max(ts[-1] * 2.5, result.planned_minutes))
    x1 = max(float(t_forecast_end) * 1.08, float(ts[-1]) * 1.25, 1.0)
    y0 = 0.0
    y1 = max(float(np.max(ses)) * 1.18, result.target_se_mev * 1.6, 1.0)

    def sx(v: float) -> float:
        return pad_l + (v - x0) / max(x1 - x0, 1e-12) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (v - y0) / max(y1 - y0, 1e-12) * ph

    grid_lines = []
    for xv in np.linspace(x0, x1, 6):
        px = sx(float(xv))
        grid_lines.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{px:.1f}" y="{pad_t + ph + 16}" font-size="10" text-anchor="middle" fill="#475569">{xv:.1f}</text>'
        )
    for yv in np.linspace(y0, y1, 5):
        py = sy(float(yv))
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{py + 3:.1f}" font-size="10" text-anchor="end" fill="#475569">{yv:.1f}</text>'
        )

    target_y = sy(result.target_se_mev)
    se_line = _svg_polyline(ts, ses, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
    circles = "".join(
        f'<circle cx="{sx(float(t)):.1f}" cy="{sy(float(s)):.1f}" r="4" fill="#2563eb"/>'
        for t, s in zip(ts, ses)
    )

    forecast_poly = ""
    if result.has_timing and ts[-1] > 0.0:
        c_est = float(ses[-1] * np.sqrt(ts[-1]))
        tf = np.linspace(max(float(ts[0]) * 0.8, 0.05), x1, 40)
        sf = np.minimum(c_est / np.sqrt(tf), y1)
        forecast_pts = _svg_polyline(tf, sf, x0, x1, y0, y1, pad_l, pad_t, pw, ph)
        forecast_poly = f'<polyline points="{forecast_pts}" fill="none" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.4"/>'

    x_label = "Elapsed Exposure (min)" if result.has_timing else "Frame Index (timing unavailable)"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Peak SE convergence">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>'
        f'{"".join(grid_lines)}'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{target_y:.1f}" x2="{pad_l + pw}" y2="{target_y:.1f}" '
        'stroke="#16a34a" stroke-dasharray="6,3" stroke-width="1.5"/>'
        f'<text x="{pad_l + pw - 4}" y="{max(pad_t + 12, target_y - 5):.1f}" font-size="10" text-anchor="end" fill="#15803d">'
        f'Target SE {result.target_se_mev:.1f} meV</text>'
        f'{forecast_poly}'
        f'<polyline points="{se_line}" fill="none" stroke="#2563eb" stroke-width="2.2"/>'
        f'{circles}'
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 8}" font-size="11" text-anchor="middle" fill="#334155">{x_label}</text>'
        f'<text x="16" y="{pad_t + ph / 2:.1f}" font-size="11" text-anchor="middle" fill="#334155" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})">Peak Uncertainty SE (meV)</text>'
        f'<g font-size="10" fill="#334155">'
        f'<line x1="{pad_l + 6}" y1="13" x2="{pad_l + 20}" y2="13" stroke="#2563eb" stroke-width="2.2"/>'
        f'<text x="{pad_l + 24}" y="16">Measured Peak SE</text>'
        f'<line x1="{pad_l + 128}" y1="13" x2="{pad_l + 142}" y2="13" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.5"/>'
        f'<text x="{pad_l + 146}" y="16">1/sqrt(t) Forecast</text>'
        f'</g></svg>'
    )


def render_live_report_html(result: LiveTriageResult) -> str:
    """Render a self-contained zero-CDN offline HTML live QC dashboard."""
    palette = {
        "STOP_ENOUGH": ("#15803d", "#dcfce7", "#86efac"),
        "CONTINUE": ("#1d4ed8", "#dbeafe", "#93c5fd"),
        "CHECK_INSTRUMENT": ("#b45309", "#fef3c7", "#fcd34d"),
        "SWITCH_SPOT_OR_ENERGY": ("#b91c1c", "#fee2e2", "#fca5a5"),
    }
    fg, bg, border = palette.get(result.decision, ("#334155", "#f1f5f9", "#cbd5e1"))

    def fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
        if val is None or not np.isfinite(val):
            return "—"
        return f"{val:{spec}}{suffix}"

    if result.decision == "STOP_ENOUGH":
        headline_metric = (
            f"Estimated {result.minutes_saved:.1f} min saved (vs {result.planned_minutes:.1f} min plan)"
            if result.minutes_saved is not None
            else "Peak converged (timing unavailable; minutes saved not computed)"
        )
    elif result.decision == "CONTINUE":
        headline_metric = f"Estimated remaining: {fmt(result.estimated_remaining_min, '.1f', ' min')}"
    elif result.decision == "CHECK_INSTRUMENT":
        headline_metric = f"Hygiene alerts: {', '.join(result.hygiene_flags) or 'Review required'}"
    else:
        headline_metric = (
            f"Elapsed {fmt(result.elapsed_min, '.1f', ' min')} — consider switching spot or incident energy"
        )

    reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in result.reasons)
    caveat_box = (
        f'<div class="caveat"><strong>Physical-Dispersion Guard:</strong> '
        f"{html.escape(result.physical_dispersion_caveat)}</div>"
        if result.physical_dispersion_caveat
        else ""
    )

    rows_html = []
    for fe in result.frames:
        row_cls = ' class="excluded"' if fe.excluded else ""
        flags_txt = ", ".join(fe.flags) if fe.flags else ("OK" if fe.fit_valid else "LOW_SNR")
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td>{fe.frame_index}</td>"
            f"<td>{html.escape(fe.frame_id)}</td>"
            f"<td>{fmt(fe.elapsed_s, '.0f')}</td>"
            f"<td>{fmt(fe.i0_ratio, '.2f', 'x')}</td>"
            f"<td>{fmt(fe.zero_shift_mev, '+.2f')}</td>"
            f"<td>{fmt(fe.peak_mev, '.1f')}</td>"
            f"<td>{fmt(fe.peak_se_mev, '.2f')}</td>"
            f"<td>{fe.snr:.1f}</td>"
            f"<td>{fmt(fe.chi2_red, '.2f')}</td>"
            f"<td>{html.escape(flags_txt)}</td>"
            "</tr>"
        )

    spec_svg = _render_spectrum_svg(result)
    conv_svg = _render_convergence_svg(result)
    snr_rate_txt = (
        f" ({result.latest_snr_per_sqrt_min:.1f}/&radic;min)"
        if result.latest_snr_per_sqrt_min is not None
        else ""
    )
    saved_or_rem_txt = (
        (f"{result.minutes_saved:.1f}m saved" if result.minutes_saved is not None else "N/A (no timing)")
        if result.decision == "STOP_ENOUGH"
        else fmt(result.estimated_remaining_min, ".1f", " min")
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MatterCU Live RIXS Triage — {html.escape(result.decision)}</title>
<style>
  :root {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; }}
  body {{ margin: 0; padding: 20px; max-width: 1240px; margin-inline: auto; }}
  .banner {{ background: {bg}; border: 2px solid {border}; color: {fg}; border-radius: 12px; padding: 18px 22px; margin-bottom: 18px; }}
  .banner-top {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; }}
  .decision {{ font-size: 28px; font-weight: 800; letter-spacing: 0.03em; margin: 0; }}
  .sub {{ font-size: 15px; font-weight: 600; }}
  .banner ul {{ margin: 10px 0 0 18px; padding: 0; font-size: 14px; color: #1e293b; }}
  .caveat {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 10px 14px; border-radius: 6px; margin-bottom: 16px; font-size: 13px; color: #78350f; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .charts {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; margin-bottom: 18px; }}
  @media (max-width: 900px) {{ .charts {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .card h2 {{ font-size: 14px; margin: 0 0 10px 0; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  tr.excluded {{ background: #fef2f2; color: #991b1b; }}
  footer {{ margin-top: 16px; font-size: 12px; color: #64748b; }}
</style>
</head>
<body>
  <section class="banner">
    <div class="banner-top">
      <h1 class="decision">{html.escape(result.decision)}</h1>
      <div class="sub">{html.escape(headline_metric)}</div>
    </div>
    <ul>{reason_items}</ul>
  </section>
  {caveat_box}
  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Elapsed Time</div><div class="kpi-val">{fmt(result.elapsed_min, '.2f', ' min')}</div></div>
    <div class="kpi"><div class="kpi-label">Magnetic Peak</div><div class="kpi-val">{fmt(result.latest_peak_mev, '.1f')} &plusmn; {fmt(result.latest_peak_se_mev, '.2f')} meV</div></div>
    <div class="kpi"><div class="kpi-label">Magnetic SNR</div><div class="kpi-val">{result.latest_snr:.1f}{snr_rate_txt}</div></div>
    <div class="kpi"><div class="kpi-label">Elastic / Target</div><div class="kpi-val">{fmt(result.latest_elastic_to_target_ratio, '.1f', 'x')}</div></div>
    <div class="kpi"><div class="kpi-label">Frames (Mode)</div><div class="kpi-val">{result.n_frames_valid}/{result.n_frames_total} ({html.escape(result.detected_frame_mode)})</div></div>
    <div class="kpi"><div class="kpi-label">Remaining / Saved</div><div class="kpi-val">{saved_or_rem_txt}</div></div>
  </section>
  <section class="charts">
    <div class="card">
      <h2>Latest Cumulative Spectrum &amp; Single-Polarization Fit Decomposition</h2>
      {spec_svg}
    </div>
    <div class="card">
      <h2>Peak Uncertainty Convergence &amp; 1/&radic;t Forecast</h2>
      {conv_svg}
    </div>
  </section>
  <section class="card">
    <h2>Frame-by-Frame Live QC Log</h2>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Frame ID</th><th>Elapsed (s)</th><th>I0 Ratio</th>
          <th>Zero Shift (meV)</th><th>Peak (meV)</th><th>Peak SE (meV)</th>
          <th>SNR</th><th>&chi;&sup2;<sub>red</sub></th><th>Status / Flags</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </section>
  <footer>
    MatterCU Fast Measurement Live QC &bull; Resolution {result.resolution_mev:.1f} meV FWHM &bull;
    T = {result.temperature_k:.1f} K &bull; Target window [{result.target_window_mev[0]:.0f}, {result.target_window_mev[1]:.0f}] meV &bull;
    Duplicates skipped: {result.n_duplicates_skipped} &bull; Offline self-contained report (no external assets)
  </footer>
</body>
</html>
"""
