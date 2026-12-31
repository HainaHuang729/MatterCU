"""Fast incident-energy RIXS map analyzer (`mattercu rixs-scan emap`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from ._live_common import (
    _as_1d_float,
    _detect_flat_saturation,
    _elastic_voigt,
    _looks_like_poisson_counts,
    _moving_avg_3,
    _second_diff_noise,
)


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


