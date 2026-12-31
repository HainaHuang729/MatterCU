"""Rapid XAS pre-screen scorer (`mattercu rixs-scan xas-qc`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ._live_common import (
    VALID_XAS_MODES,
    _TRAPZ,
    _as_1d_float,
    _detect_flat_saturation,
    _detect_spikes,
    _mad,
    _median_smooth_3,
    _parabolic_peak,
)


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


