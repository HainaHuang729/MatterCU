"""Multi-peak pseudo-Voigt deconvolution and Scherrer / Williamson–Hall analysis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.optimize import least_squares

from .indexing import DetectedPeak, detect_peaks
from .profile import PowderPattern
from .refinement import _uncertainty

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_FWHM_PER_SIGMA = math.sqrt(8.0 * math.log(2.0))


@dataclass(frozen=True)
class FittedPeak:
    """One deconvolved pseudo-Voigt component with local uncertainty estimates."""

    position_deg: float
    position_sd_deg: float | None
    fwhm_deg: float
    fwhm_sd_deg: float | None
    eta: float
    integrated_intensity: float
    amplitude: float
    unresolved: bool
    cluster_id: int


@dataclass(frozen=True)
class PeakDeconvolutionResult:
    """Fitted peak table and whole-pattern reconstruction on the input 2θ grid."""

    peaks: tuple[FittedPeak, ...]
    calculated: np.ndarray
    background: np.ndarray
    residual: np.ndarray
    nrmse: float
    rwp_percent: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class BroadeningPeak:
    """Per-peak broadening decomposition used for Scherrer / Williamson–Hall."""

    position_deg: float
    observed_fwhm_deg: float
    instrument_fwhm_deg: float
    sample_fwhm_deg: float
    scherrer_size_nm: float | None
    included_in_wh: bool


@dataclass(frozen=True)
class BroadeningResult:
    """Apparent crystallite size (nm) and microstrain with identifiability warnings."""

    wavelength_angstrom: float
    model: str
    crystallite_size_nm: float | None
    crystallite_size_sd_nm: float | None
    microstrain: float | None
    microstrain_sd: float | None
    scherrer_size_nm: float | None
    scherrer_size_sd_nm: float | None
    n_peaks_used: int
    r_squared: float | None
    peak_table: tuple[BroadeningPeak, ...]
    warnings: tuple[str, ...]


def _unit_pv(x: np.ndarray, center: float, fwhm: float, eta: float) -> np.ndarray:
    """Unit-area pseudo-Voigt profile."""
    sigma = fwhm / _FWHM_PER_SIGMA
    gamma = 0.5 * fwhm
    gauss = np.exp(-0.5 * ((x - center) / sigma) ** 2) / (_SQRT_2PI * sigma)
    lorentz = (gamma / math.pi) / ((x - center) ** 2 + gamma**2)
    return (1.0 - eta) * gauss + eta * lorentz


def _estimate_baseline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth lower-envelope baseline avoiding peak tops."""
    step = float(np.median(np.diff(x)))
    win = max(9, min(len(x) // 4, int(round(3.0 / max(step, 1e-4)))))
    if win % 2 == 0:
        win += 1
    low = minimum_filter1d(y, size=win, mode="nearest")
    return uniform_filter1d(low, size=max(5, win // 2), mode="nearest")


def _doublet_center(pos_deg: float, lam1: float, lam2: float) -> float | None:
    arg = (lam2 / lam1) * math.sin(math.radians(pos_deg / 2.0))
    if not 0.0 < arg < 1.0:
        return None
    return 2.0 * math.degrees(math.asin(arg))


def _deduplicate_doublet_seeds(
    peaks: Sequence[DetectedPeak],
    lam1: float,
    lam2: float,
    secondary_ratio: float,
) -> tuple[DetectedPeak, ...]:
    """Suppress detected Kα₂ companion maxima when fitting a joint Kα₁/Kα₂ doublet."""
    ordered = sorted(peaks, key=lambda p: p.two_theta)
    suppressed: set[int] = set()
    for i, p1 in enumerate(ordered):
        if i in suppressed:
            continue
        c2 = _doublet_center(p1.two_theta, lam1, lam2)
        if c2 is None:
            continue
        for j in range(i + 1, len(ordered)):
            if j in suppressed:
                continue
            p2 = ordered[j]
            tol = max(0.06, 0.75 * max(p1.fwhm_deg, p2.fwhm_deg))
            if p2.two_theta - c2 > tol:
                break
            if (
                abs(p2.two_theta - c2) <= tol
                and p2.prominence <= (secondary_ratio * 1.45) * p1.prominence
            ):
                suppressed.add(j)
                break
    return tuple(p for i, p in enumerate(ordered) if i not in suppressed)


def _eval_peak_profile(
    x: np.ndarray,
    pos: float,
    fwhm: float,
    eta: float,
    area: float,
    wavelength: float | None,
    secondary_wavelength: float | None,
    secondary_ratio: float,
) -> np.ndarray:
    """Evaluate single pseudo-Voigt or resolved Kα₁/Kα₂ doublet on grid x."""
    if wavelength is not None and secondary_wavelength is not None:
        c2 = _doublet_center(pos, wavelength, secondary_wavelength)
        if c2 is not None:
            f1 = 1.0 / (1.0 + secondary_ratio)
            return area * (
                f1 * _unit_pv(x, pos, fwhm, eta)
                + (1.0 - f1) * _unit_pv(x, c2, fwhm, eta)
            )
    return area * _unit_pv(x, pos, fwhm, eta)


def fit_peaks(
    pattern: PowderPattern,
    *,
    peaks: Sequence[DetectedPeak] | None = None,
    wavelength: float | None = None,
    secondary_wavelength: float | None = None,
    secondary_ratio: float = 0.5,
    min_prominence: float | None = None,
    min_separation_deg: float = 0.1,
    max_peaks: int = 64,
) -> PeakDeconvolutionResult:
    """Deconvolve overlapping powder peaks into cluster-fitted pseudo-Voigt profiles.

    When `peaks` is omitted, detects significant maxima above a robust noise floor
    (capped at `max_peaks` strongest peaks to suppress noise floods on long scans).
    Optional `wavelength` + `secondary_wavelength` models a resolved Kα₁/Kα₂ doublet
    per fitted peak (deduplicating Kα₂ companion seeds and reconstructing both centers).
    """
    x, y = pattern.two_theta, pattern.intensity
    if len(x) < 8 or np.ptp(y) == 0:
        raise ValueError("Need at least eight points and nonconstant intensity")
    if isinstance(max_peaks, bool) or not isinstance(max_peaks, int) or max_peaks < 1:
        raise ValueError("max_peaks must be a positive integer")
    if secondary_wavelength is not None:
        if wavelength is None or not (wavelength < secondary_wavelength <= 1.05 * wavelength):
            raise ValueError("secondary_wavelength requires a shorter primary wavelength")
        if not 0.0 < secondary_ratio <= 1.0:
            raise ValueError("secondary_ratio must be in (0, 1]")

    sigma = pattern.sigma
    if sigma is None:
        d2 = np.diff(y, n=2)
        noise_est = max(
            float(np.median(np.abs(d2 - np.median(d2))) / (0.67449 * math.sqrt(6.0))),
            1e-6,
        )
        sigma_arr = np.full_like(y, noise_est)
        abs_errors = False
    else:
        sigma_arr = np.asarray(sigma, dtype=float)
        abs_errors = True

    use_doublet = wavelength is not None and secondary_wavelength is not None
    baseline = _estimate_baseline(x, y)
    if peaks is None:
        if min_prominence is None:
            d2 = np.diff(y, n=2)
            emp_noise = float(
                np.median(np.abs(d2 - np.median(d2))) / (0.67449 * math.sqrt(6.0))
            )
            floor_sigma = np.maximum(sigma_arr, emp_noise)
            prom_threshold = np.maximum(0.005 * np.ptp(y - baseline), 7.0 * floor_sigma)
            raw_peaks = detect_peaks(
                pattern,
                min_prominence=float(np.median(prom_threshold)),
                min_separation_deg=min_separation_deg,
            )
        else:
            raw_peaks = detect_peaks(
                pattern, min_prominence=min_prominence, min_separation_deg=min_separation_deg
            )
        if use_doublet:
            raw_peaks = _deduplicate_doublet_seeds(
                raw_peaks, float(wavelength), float(secondary_wavelength), secondary_ratio
            )
        if len(raw_peaks) > max_peaks:
            ranked = sorted(raw_peaks, key=lambda p: -p.prominence)[:max_peaks]
            seed_peaks = tuple(sorted(ranked, key=lambda p: p.two_theta))
        else:
            seed_peaks = tuple(raw_peaks)
    else:
        seed_peaks = tuple(sorted(peaks, key=lambda p: p.two_theta))
        for pk in seed_peaks:
            if not (float(x[0]) <= pk.two_theta <= float(x[-1])):
                raise ValueError(
                    f"Seed peak at {pk.two_theta:.4f}° lies outside scan [{x[0]:.4f}, {x[-1]:.4f}]"
                )

    if not seed_peaks:
        calc = baseline.copy()
        res = y - calc
        span = float(np.ptp(y))
        nrmse = float(np.sqrt(np.mean(res**2)) / span) if span > 0 else 0.0
        w = 1.0 / sigma_arr**2
        rwp = 100.0 * math.sqrt(float(np.sum(w * res**2)) / max(float(np.sum(w * y**2)), 1e-12))
        return PeakDeconvolutionResult((), calc, baseline, res, nrmse, rwp, ("no_peaks_detected",))

    step = float(np.median(np.diff(x)))
    min_fwhm = max(1.5 * step, 1e-4)
    max_fwhm = min(4.0, 0.25 * float(np.ptp(x)))

    def _seed_span(pk: DetectedPeak) -> tuple[float, float]:
        w_eff = max(float(pk.fwhm_deg), 0.05)
        pad_pk = float(np.clip(max(20.0 * step, 5.0 * w_eff), 0.12, 2.5))
        lo_p = pk.two_theta - pad_pk
        hi_p = pk.two_theta + pad_pk
        if use_doublet:
            c2 = _doublet_center(pk.two_theta, float(wavelength), float(secondary_wavelength))
            if c2 is not None:
                hi_p = max(hi_p, c2 + pad_pk)
        return lo_p, hi_p

    # Group seeds into clusters whenever their fitting windows intersect so adjacent
    # peaks never contaminate one another's local background estimate.
    clusters: list[list[DetectedPeak]] = []
    cluster_bounds: list[list[float]] = []
    for pk in seed_peaks:
        lo_p, hi_p = _seed_span(pk)
        if not clusters:
            clusters.append([pk])
            cluster_bounds.append([lo_p, hi_p])
            continue
        if lo_p <= cluster_bounds[-1][1] and len(clusters[-1]) < 16:
            clusters[-1].append(pk)
            cluster_bounds[-1][1] = max(cluster_bounds[-1][1], hi_p)
        else:
            clusters.append([pk])
            cluster_bounds.append([lo_p, hi_p])

    # Enforce strictly disjoint windows if any large cluster was split at the 16-peak cap.
    for idx in range(len(cluster_bounds) - 1):
        if cluster_bounds[idx][1] > cluster_bounds[idx + 1][0]:
            mid = 0.5 * (clusters[idx][-1].two_theta + clusters[idx + 1][0].two_theta)
            cluster_bounds[idx][1] = mid
            cluster_bounds[idx + 1][0] = mid

    fitted_peaks: list[FittedPeak] = []
    peak_signal = np.zeros_like(y)
    bg_full = baseline.copy()
    warnings: list[str] = []

    for cid, (grp, (lo_raw, hi_raw)) in enumerate(zip(clusters, cluster_bounds)):
        m = len(grp)
        lo_x = max(float(x[0]), lo_raw)
        hi_x = min(float(x[-1]), hi_raw)
        lo_i = int(np.searchsorted(x, lo_x, side="left"))
        hi_i = int(np.searchsorted(x, hi_x, side="right"))

        xc = x[lo_i:hi_i]
        yc = y[lo_i:hi_i]
        sc = sigma_arr[lo_i:hi_i]
        n_params = 2 + 4 * m
        underdetermined = len(xc) <= n_params
        if underdetermined:
            warnings.append("underdetermined_cluster")
            if len(xc) < 3:
                continue
        x_mid = 0.5 * (xc[0] + xc[-1])
        x_half = max(0.5 * (xc[-1] - xc[0]), 1e-6)
        u = (xc - x_mid) / x_half

        bg0 = float(np.median(baseline[lo_i:hi_i]))
        p0: list[float] = [bg0, 0.0]
        lo_b: list[float] = [-np.inf, -np.inf]
        hi_b: list[float] = [np.inf, np.inf]

        for pk in grp:
            w0 = float(np.clip(pk.fwhm_deg, min_fwhm * 1.1, max_fwhm * 0.9))
            hi_w = min(max_fwhm, max(4.0 * w0, 1.0))
            area0 = max(float(pk.prominence * w0 * 1.1), 1e-6)
            shift_lim = max(0.15, 1.5 * w0)
            p0.extend([pk.two_theta, w0, 0.35, area0])
            lo_b.extend([max(float(xc[0]), pk.two_theta - shift_lim), min_fwhm, 0.0, 0.0])
            hi_b.extend([min(float(xc[-1]), pk.two_theta + shift_lim), hi_w, 1.0, np.inf])

        def _eval_cluster(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            bg_local = params[0] + params[1] * u
            sig_local = np.zeros_like(xc)
            for j in range(m):
                pos, fwhm, eta, area = params[2 + 4 * j : 6 + 4 * j]
                sig_local += _eval_peak_profile(
                    xc,
                    float(pos),
                    float(fwhm),
                    float(eta),
                    float(area),
                    float(wavelength) if use_doublet else None,
                    float(secondary_wavelength) if use_doublet else None,
                    secondary_ratio,
                )
            return bg_local, sig_local

        def _resid(params: np.ndarray) -> np.ndarray:
            bg_local, sig_local = _eval_cluster(params)
            return (bg_local + sig_local - yc) / sc

        res_opt = least_squares(
            _resid,
            np.asarray(p0, dtype=float),
            bounds=(np.asarray(lo_b, dtype=float), np.asarray(hi_b, dtype=float)),
            max_nfev=80,
            x_scale="jac",
            ftol=1e-7,
        )
        popt = res_opt.x
        fit_failed = not res_opt.success
        if fit_failed:
            warnings.append("cluster_fit_failed")
        if not underdetermined and not fit_failed:
            dof = len(xc) - len(popt)
            var = 1.0 if abs_errors else float(np.dot(res_opt.fun, res_opt.fun) / dof)
            cov, _ = _uncertainty(res_opt.jac, var)
        else:
            cov = None

        bg_local, _ = _eval_cluster(popt)
        for j in range(m):
            pos, fwhm, eta, area = map(float, popt[2 + 4 * j : 6 + 4 * j])
            rad = 10.0 * fwhm
            lo_rec = pos - rad
            hi_rec = pos + rad
            if use_doublet:
                c2 = _doublet_center(pos, float(wavelength), float(secondary_wavelength))
                if c2 is not None:
                    lo_rec = min(lo_rec, c2 - rad)
                    hi_rec = max(hi_rec, c2 + rad)
            s_i, e_i = int(np.searchsorted(x, lo_rec)), int(np.searchsorted(x, hi_rec))
            peak_signal[s_i:e_i] += _eval_peak_profile(
                x[s_i:e_i],
                pos,
                fwhm,
                eta,
                area,
                float(wavelength) if use_doublet else None,
                float(secondary_wavelength) if use_doublet else None,
                secondary_ratio,
            )

            pos_sd = (
                float(math.sqrt(cov[2 + 4 * j, 2 + 4 * j]))
                if (cov is not None and cov[2 + 4 * j, 2 + 4 * j] >= 0)
                else None
            )
            fwhm_sd = (
                float(math.sqrt(cov[3 + 4 * j, 3 + 4 * j]))
                if (cov is not None and cov[3 + 4 * j, 3 + 4 * j] >= 0)
                else None
            )
            amp = float(
                _eval_peak_profile(
                    np.array([pos], dtype=float),
                    pos,
                    fwhm,
                    eta,
                    area,
                    float(wavelength) if use_doublet else None,
                    float(secondary_wavelength) if use_doublet else None,
                    secondary_ratio,
                )[0]
            )
            is_unres = m > 1 or grp[j].unresolved or fit_failed or underdetermined
            fitted_peaks.append(
                FittedPeak(
                    position_deg=pos,
                    position_sd_deg=pos_sd,
                    fwhm_deg=fwhm,
                    fwhm_sd_deg=fwhm_sd,
                    eta=eta,
                    integrated_intensity=area,
                    amplitude=amp,
                    unresolved=bool(is_unres),
                    cluster_id=cid,
                )
            )
        bg_full[lo_i:hi_i] = bg_local

    calculated = bg_full + peak_signal
    residual = y - calculated
    span = float(np.ptp(y))
    nrmse = float(np.sqrt(np.mean(residual**2)) / span) if span > 0 else 0.0
    w = 1.0 / sigma_arr**2
    rwp = 100.0 * math.sqrt(float(np.sum(w * residual**2)) / max(float(np.sum(w * y**2)), 1e-12))
    fitted_peaks.sort(key=lambda p: p.position_deg)
    if nrmse > 0.08:
        warnings.append("high_fit_nrmse")
    return PeakDeconvolutionResult(
        peaks=tuple(fitted_peaks),
        calculated=calculated,
        background=bg_full,
        residual=residual,
        nrmse=nrmse,
        rwp_percent=rwp,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def analyze_broadening(
    peaks: Sequence[FittedPeak | DetectedPeak],
    *,
    wavelength: float = 1.5406,
    instrument_fwhm_deg: float | Callable[[float], float] | None = None,
    caglioti_uvw: tuple[float, float, float] | None = None,
    shape_factor: float = 0.9,
) -> BroadeningResult:
    """Estimate apparent crystallite size (nm) and microstrain via Scherrer & Williamson–Hall.

    Instrumental FWHM (in degrees) is computed from `caglioti_uvw` (U, V, W in deg²
    such that FWHM² = U tan²θ + V tanθ + W), or `instrument_fwhm_deg` (constant or
    callable(two_theta_deg)). Instrumental broadening is subtracted in quadrature
    (Gaussian-limit approximation: β_sample = sqrt(max(β_obs² - β_inst², 0))).
    When per-peak `fwhm_sd_deg` uncertainties are supplied on `FittedPeak` inputs,
    they are propagated through quadrature subtraction into weighted Williamson–Hall
    least squares and parameter standard errors.
    """
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be positive and finite")
    if not np.isfinite(shape_factor) or shape_factor <= 0:
        raise ValueError("shape_factor must be positive and finite")
    if instrument_fwhm_deg is not None and caglioti_uvw is not None:
        raise ValueError("Specify at most one of instrument_fwhm_deg and caglioti_uvw")
    if caglioti_uvw is not None:
        if len(caglioti_uvw) != 3 or not all(np.isfinite(v) for v in caglioti_uvw):
            raise ValueError("caglioti_uvw must be a 3-tuple of finite floats")
    if instrument_fwhm_deg is not None and not callable(instrument_fwhm_deg):
        if not np.isfinite(instrument_fwhm_deg) or float(instrument_fwhm_deg) < 0:
            raise ValueError("instrument_fwhm_deg must be finite and non-negative")

    if not peaks:
        return BroadeningResult(
            wavelength_angstrom=float(wavelength),
            model="williamson_hall_quadrature",
            crystallite_size_nm=None,
            crystallite_size_sd_nm=None,
            microstrain=None,
            microstrain_sd=None,
            scherrer_size_nm=None,
            scherrer_size_sd_nm=None,
            n_peaks_used=0,
            r_squared=None,
            peak_table=(),
            warnings=("no_peaks",),
        )

    def _inst_fwhm(tt_deg: float) -> float:
        if caglioti_uvw is not None:
            u, v, w = map(float, caglioti_uvw)
            t = math.tan(math.radians(tt_deg / 2.0))
            val = u * t * t + v * t + w
            if val < -1e-10:
                raise ValueError(
                    f"Caglioti instrumental FWHM² is negative ({val:.6g}) at 2θ={tt_deg:.3f}°"
                )
            return math.sqrt(max(val, 0.0))
        if callable(instrument_fwhm_deg):
            val = float(instrument_fwhm_deg(tt_deg))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"instrument_fwhm_deg({tt_deg:.3f}) returned invalid value {val!r}"
                )
            return val
        if instrument_fwhm_deg is not None:
            return float(instrument_fwhm_deg)
        return 0.0

    rows: list[BroadeningPeak] = []
    xs: list[float] = []
    ys: list[float] = []
    y_sds: list[float | None] = []
    scherrer_vals: list[float] = []
    scherrer_sds: list[float | None] = []
    inst_limited = 0

    for pk in peaks:
        pos = float(pk.position_deg if isinstance(pk, FittedPeak) else pk.two_theta)
        obs_w = float(pk.fwhm_deg)
        if not (math.isfinite(pos) and 0.0 < pos < 180.0):
            raise ValueError(f"Peak position must be finite in (0, 180) deg, got {pos!r}")
        if not (math.isfinite(obs_w) and obs_w > 0.0):
            raise ValueError(f"Observed FWHM must be positive and finite, got {obs_w!r}")

        inst_w = _inst_fwhm(pos)
        diff_sq = obs_w * obs_w - inst_w * inst_w
        if diff_sq <= 1e-10:
            inst_limited += 1
            rows.append(BroadeningPeak(pos, obs_w, inst_w, 0.0, None, False))
            continue
        samp_w = math.sqrt(diff_sq)
        th = math.radians(pos / 2.0)
        beta_rad = math.radians(samp_w)
        # Scherrer: D (Å) = K * λ / (β_rad * cos θ) -> divide by 10 for nm
        d_nm = (shape_factor * wavelength) / (beta_rad * math.cos(th)) / 10.0
        scherrer_vals.append(d_nm)
        xs.append(4.0 * math.sin(th))
        ys.append(beta_rad * math.cos(th))

        fwhm_sd = pk.fwhm_sd_deg if isinstance(pk, FittedPeak) else None
        pos_sd = pk.position_sd_deg if isinstance(pk, FittedPeak) else None
        if fwhm_sd is not None and math.isfinite(fwhm_sd) and fwhm_sd > 0.0:
            # Propagate σ(β_obs) through β_samp = sqrt(β_obs² - β_inst²).
            samp_sd_rad = math.radians((obs_w / samp_w) * float(fwhm_sd))
            th_sd_rad = (
                math.radians(0.5 * float(pos_sd))
                if (pos_sd is not None and math.isfinite(pos_sd) and pos_sd > 0.0)
                else 0.0
            )
            y_sd = math.hypot(math.cos(th) * samp_sd_rad, beta_rad * math.sin(th) * th_sd_rad)
            y_sds.append(y_sd)
            d_sd = d_nm * math.hypot(samp_sd_rad / beta_rad, math.tan(th) * th_sd_rad)
            scherrer_sds.append(d_sd)
        else:
            y_sds.append(None)
            scherrer_sds.append(None)
        rows.append(BroadeningPeak(pos, obs_w, inst_w, samp_w, d_nm, True))

    warnings: list[str] = []
    if inst_limited == len(peaks) or not xs:
        warnings.append("instrument_limited")
        return BroadeningResult(
            wavelength_angstrom=float(wavelength),
            model="williamson_hall_quadrature",
            crystallite_size_nm=None,
            crystallite_size_sd_nm=None,
            microstrain=None,
            microstrain_sd=None,
            scherrer_size_nm=None,
            scherrer_size_sd_nm=None,
            n_peaks_used=0,
            r_squared=None,
            peak_table=tuple(rows),
            warnings=tuple(warnings),
        )
    if inst_limited > 0:
        warnings.append("partial_instrument_limited_peaks")

    n_used = len(xs)
    sch_med = float(np.median(scherrer_vals))
    # Combine standard error of the median across peaks with propagated per-peak measurement SD.
    scatter_se = (
        1.2533 * float(np.std(scherrer_vals, ddof=1)) / math.sqrt(n_used)
        if n_used >= 2
        else 0.0
    )
    prop_sds = [s for s in scherrer_sds if s is not None]
    meas_se = (
        float(math.sqrt(sum(s * s for s in prop_sds))) / len(prop_sds)
        if prop_sds
        else 0.0
    )
    sch_sd = math.hypot(scatter_se, meas_se) if (scatter_se > 0.0 or meas_se > 0.0) else None

    if n_used < 3:
        warnings.append("few_peaks_for_wh")
        rows_no_wh = tuple(
            BroadeningPeak(
                r.position_deg,
                r.observed_fwhm_deg,
                r.instrument_fwhm_deg,
                r.sample_fwhm_deg,
                r.scherrer_size_nm,
                False,
            )
            for r in rows
        )
        return BroadeningResult(
            wavelength_angstrom=float(wavelength),
            model="scherrer_only",
            crystallite_size_nm=sch_med,
            crystallite_size_sd_nm=sch_sd,
            microstrain=None,
            microstrain_sd=None,
            scherrer_size_nm=sch_med,
            scherrer_size_sd_nm=sch_sd,
            n_peaks_used=n_used,
            r_squared=None,
            peak_table=rows_no_wh,
            warnings=tuple(warnings),
        )

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    design = np.column_stack((np.ones_like(x_arr), x_arr))

    # Guard against rank-deficient / identical-angle inputs.
    if float(np.ptp(x_arr)) <= 1e-6 or float(np.linalg.cond(design)) > 1e8:
        warnings.append("collinear_angles")
        rows_no_wh = tuple(
            BroadeningPeak(
                r.position_deg,
                r.observed_fwhm_deg,
                r.instrument_fwhm_deg,
                r.sample_fwhm_deg,
                r.scherrer_size_nm,
                False,
            )
            for r in rows
        )
        return BroadeningResult(
            wavelength_angstrom=float(wavelength),
            model="scherrer_only",
            crystallite_size_nm=sch_med,
            crystallite_size_sd_nm=sch_sd,
            microstrain=None,
            microstrain_sd=None,
            scherrer_size_nm=sch_med,
            scherrer_size_sd_nm=sch_sd,
            n_peaks_used=n_used,
            r_squared=None,
            peak_table=rows_no_wh,
            warnings=tuple(warnings),
        )

    has_all_sds = all(s is not None and s > 0.0 for s in y_sds)
    if has_all_sds:
        sig = np.asarray([float(s) for s in y_sds], dtype=float)
        w_vec = 1.0 / (sig * sig)
        xtw = design.T * w_vec
        xtwx = xtw @ design
        coef = np.linalg.solve(xtwx, xtw @ y_arr)
        y_hat = design @ coef
        chi2 = float(np.sum(w_vec * (y_arr - y_hat) ** 2))
        red_chi2 = chi2 / max(n_used - 2, 1)
        # Preserve propagated measurement variance while inflating for model overdispersion.
        cov = np.linalg.inv(xtwx) * max(1.0, red_chi2)
        y_bar = float(np.sum(w_vec * y_arr) / np.sum(w_vec))
        ss_tot = float(np.sum(w_vec * (y_arr - y_bar) ** 2))
        r2 = float(1.0 - chi2 / ss_tot) if ss_tot > 0 else None
    else:
        coef, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
        y_hat = design @ coef
        ss_res = float(np.sum((y_arr - y_hat) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
        s2 = ss_res / max(n_used - 2, 1)
        try:
            cov = s2 * np.linalg.inv(design.T @ design)
        except np.linalg.LinAlgError:
            cov = None

    intercept, slope = float(coef[0]), float(coef[1])
    int_sd = float(math.sqrt(cov[0, 0])) if (cov is not None and cov[0, 0] >= 0) else None
    slope_sd = float(math.sqrt(cov[1, 1])) if (cov is not None and cov[1, 1] >= 0) else None

    if slope < 0:
        warnings.append("negative_wh_slope")
    if intercept <= 0:
        warnings.append("negative_wh_intercept")
        d_wh = None
        d_wh_sd = None
    else:
        d_wh = (shape_factor * wavelength) / intercept / 10.0
        d_wh_sd = (d_wh * (int_sd / intercept)) if int_sd is not None else None
    if r2 is not None and r2 < 0.5:
        warnings.append("low_r_squared")

    return BroadeningResult(
        wavelength_angstrom=float(wavelength),
        model="williamson_hall_quadrature",
        crystallite_size_nm=d_wh,
        crystallite_size_sd_nm=d_wh_sd,
        microstrain=slope,
        microstrain_sd=slope_sd,
        scherrer_size_nm=sch_med,
        scherrer_size_sd_nm=sch_sd,
        n_peaks_used=n_used,
        r_squared=r2,
        peak_table=tuple(rows),
        warnings=tuple(warnings),
    )
