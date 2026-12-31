"""Explicit physical XRD feature selection, phase pre-screening, and profile initialization.

This module implements zero-deep-learning, closed-form heuristic models for powder XRD:
1. Scale-invariant physical/geometric spectral features (<= 16 candidate features) covering
   multi-scale peak positions/intensity/d-spacing ratios, low/mid/high-2theta FWHM and
   Caglioti quadrature slope vs tan(theta), peak left/right asymmetry (skew proxy),
   tail-width / wing-to-core kurtosis (Lorentzian mixing proxy), detrended background energy
   & SNR, and fast frequency-domain multi-lag template cross-correlation (separating
   ``zero_deg`` from ``displacement_deg * cos(theta)``).
2. Grouped K-fold forward feature selection + 1-SE pruning (<= 6 features per target) via
   ``mattercu.inference.heuristic_selector`` with strict structure-family holdout guards.
3. Fast phase candidate pre-screening (``prescreen_phase_candidates``) and < 5 ms profile
   inversion initialization (``estimate_xrd_initial_params``), always verified downstream by
   deterministic physics refinement.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.signal import find_peaks

from mattercu.constants import validate_data_category
from mattercu.inference.heuristic_selector import (
    ClosedFormRidge,
    ExplicitDecisionTree,
    FeatureScreeningResult,
    assert_group_disjoint,
    forward_select_and_prune,
)

from .forward import Reflection, powder_reflections
from .profile import PowderPattern
from .structure import PowderStructure

__all__ = [
    "PhaseCandidateScore",
    "PhasePrescreenResult",
    "XRDHeuristicModels",
    "XRDInitialParams",
    "XRD_HOLDOUT_FAMILIES",
    "XRD_PRESCREEN_FEATURE_NAMES",
    "XRD_PROFILE_FEATURE_NAMES",
    "XRD_PROFILE_TARGETS",
    "XRD_STRUCTURE_FAMILIES",
    "XRD_TRAIN_FAMILIES",
    "default_xrd_heuristic_models",
    "estimate_xrd_initial_params",
    "extract_phase_prescreen_features",
    "extract_xrd_profile_features",
    "generate_synthetic_xrd_pattern",
    "prescreen_phase_candidates",
    "project_bragg_brentano_shift",
    "train_xrd_heuristic_models",
]

# Candidate pool of 16 strictly scale-invariant physical/geometric features (<= 16).
XRD_PROFILE_FEATURE_NAMES: tuple[str, ...] = (
    "peak_fwhm_median",
    "peak_fwhm_low",
    "peak_fwhm_high",
    "caglioti_tan_slope",
    "peak_asym_half",
    "peak_asym_quarter",
    "peak_fw20_ratio",
    "peak_wing_core_ratio",
    "top_peak_d_ratio",
    "top_peak_intensity_ratio",
    "detrended_bg_energy_frac",
    "log_snr_proxy",
    "xcorr_best_lag",
    "xcorr_zero_proxy",
    "xcorr_disp_proxy",
    "xcorr_peak_corr",
)

# Candidate pool of 12 explicit structure-agnostic phase pre-screening features (<= 16).
XRD_PRESCREEN_FEATURE_NAMES: tuple[str, ...] = (
    "xcorr_max",
    "xcorr_zscore",
    "xcorr_at_consensus",
    "xcorr_lag_consistency",
    "matched_nnls_score",
    "peak_recall_top8",
    "strong_line_absence_penalty",
    "obs_peak_explained_frac",
    "nnls_rel_weight",
    "omission_r2_drop",
    "low_angle_corr",
    "high_angle_corr",
)

XRD_PROFILE_TARGETS: tuple[str, ...] = (
    "zero_deg",
    "displacement_deg",
    "fwhm_deg",
    "slope_deg",
    "lorentz_fraction",
    "skew",
)

# Strict structure-family taxonomy for the 11 checked-in CIFs in data/structures/*.cif.
# Train and holdout share zero CIFs, zero chemical families, and zero structure prototypes.
XRD_STRUCTURE_FAMILIES: dict[str, str] = {
    "NdNiO2": "infinite_layer_nickelate",
    "PrNiO2": "infinite_layer_nickelate",
    "SmNiO2": "infinite_layer_nickelate",
    "SrCuO2": "infinite_layer_cuprate",
    "SLCO": "infinite_layer_cuprate",
    "La2CuO4": "t_cuprate",
    "alpha_Fe2O3": "corundum_oxide",
    "La3Ni2O7": "rp_nickelate",
    "La3Ni2O7_I4mmm_prim": "rp_nickelate",
    "La4Ni3O10": "rp_nickelate",
    "EuAl4": "baal4_intermetallic",
}

XRD_TRAIN_FAMILIES: tuple[str, ...] = (
    "corundum_oxide",
    "infinite_layer_cuprate",
    "infinite_layer_nickelate",
    "t_cuprate",
)

XRD_HOLDOUT_FAMILIES: tuple[str, ...] = (
    "baal4_intermetallic",
    "rp_nickelate",
)

_REFLECTION_CACHE_MAX = 256
_REFLECTION_HASH_CACHE: OrderedDict[
    tuple[str, float, float, float, bool, float], tuple[np.ndarray, np.ndarray]
] = OrderedDict()


@dataclass(frozen=True)
class XRDInitialParams:
    """Fast heuristic profile initialization estimate (unverified until refined by physics)."""

    zero_deg: float
    fwhm_deg: float
    lorentz_fraction: float
    displacement_deg: float
    slope_deg: float
    skew: float
    effective_zero_deg: float
    features: dict[str, float]
    selected_features: dict[str, tuple[str, ...]]
    elapsed_ms: float
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)


@dataclass(frozen=True)
class PhaseCandidateScore:
    """Explicit physical pre-screening score for a single candidate phase."""

    name: str
    score: float
    predicted_present: bool
    lag_deg: float
    xcorr_max: float
    peak_recall: float
    nnls_weight: float
    features: dict[str, float]


@dataclass(frozen=True)
class PhasePrescreenResult:
    """Ranked multi-CIF pre-screening shortlist prior to nonlinear profile refinement."""

    ranked: tuple[PhaseCandidateScore, ...]
    shortlist: tuple[str, ...]
    consensus_lag_deg: float
    estimated_fwhm_deg: float
    selected_features: tuple[str, ...]
    tree_rules: tuple[str, ...]
    elapsed_ms: float
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)


@dataclass(frozen=True)
class XRDHeuristicModels:
    """Auditable, JSON-serializable bundle of pruned closed-form XRD heuristic models."""

    profile_models: dict[str, ClosedFormRidge]
    profile_screenings: dict[str, FeatureScreeningResult]
    prescreen_model: ClosedFormRidge
    prescreen_screening: FeatureScreeningResult
    prescreen_tree: ExplicitDecisionTree
    train_families: tuple[str, ...]
    train_structures: tuple[str, ...]
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_models": {k: v.to_dict() for k, v in self.profile_models.items()},
            "profile_screenings": {k: v.to_dict() for k, v in self.profile_screenings.items()},
            "prescreen_model": self.prescreen_model.to_dict(),
            "prescreen_screening": self.prescreen_screening.to_dict(),
            "prescreen_tree": self.prescreen_tree.to_dict(),
            "train_families": list(self.train_families),
            "train_structures": list(self.train_structures),
            "data_category": self.data_category,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> XRDHeuristicModels:
        def _screen_from_dict(d: dict[str, Any]) -> FeatureScreeningResult:
            return FeatureScreeningResult(
                target_name=str(d["target_name"]),
                candidate_features=tuple(d["candidate_features"]),
                selected_features=tuple(d["selected_features"]),
                selected_indices=tuple(int(i) for i in d["selected_indices"]),
                max_features=int(d["max_features"]),
                pruning_rule=d["pruning_rule"],
                cv_rmse=float(d["cv_rmse"]),
                cv_rmse_se=float(d["cv_rmse_se"]),
                best_alpha=float(d["best_alpha"]),
                cv_trace=tuple(dict(row) for row in d["cv_trace"]),
                model_kind=str(d["model_kind"]),
                model_payload=dict(d["model_payload"]),
                data_category=str(d.get("data_category", "unverified_prediction")),
            )

        return cls(
            profile_models={
                k: ClosedFormRidge.from_dict(v) for k, v in payload["profile_models"].items()
            },
            profile_screenings={
                k: _screen_from_dict(v) for k, v in payload["profile_screenings"].items()
            },
            prescreen_model=ClosedFormRidge.from_dict(payload["prescreen_model"]),
            prescreen_screening=_screen_from_dict(payload["prescreen_screening"]),
            prescreen_tree=ExplicitDecisionTree.from_dict(payload["prescreen_tree"]),
            train_families=tuple(payload["train_families"]),
            train_structures=tuple(payload["train_structures"]),
            data_category=str(payload.get("data_category", "unverified_prediction")),
        )


def _structure_fingerprint(structure: PowderStructure) -> str:
    h = sha256()
    h.update(repr(structure.species).encode("utf-8"))
    for arr in (structure.lattice, structure.frac_coords, structure.occupancies, structure.b_iso):
        h.update(np.asarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def _cached_reflection_arrays(
    structure: PowderStructure,
    *,
    wavelength: float,
    lo_deg: float,
    hi_deg: float,
    anomalous: bool = False,
    monochromator_two_theta_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (two_theta_deg, intensity) reflection arrays for fast template building."""
    lo_q = max(0.0, math.floor(float(lo_deg) * 2.0) / 2.0)
    hi_q = min(179.5, math.ceil(float(hi_deg) * 2.0) / 2.0)
    fp = _structure_fingerprint(structure)
    key = (
        fp,
        round(float(wavelength), 6),
        lo_q,
        hi_q,
        bool(anomalous),
        round(float(monochromator_two_theta_deg), 4),
    )
    cached = _REFLECTION_HASH_CACHE.get(key)
    if cached is not None:
        _REFLECTION_HASH_CACHE.move_to_end(key)
        return cached

    lines: list[Reflection] = powder_reflections(
        structure,
        wavelength=float(wavelength),
        two_theta_range=(lo_q, hi_q),
        anomalous=anomalous,
        monochromator_two_theta_deg=monochromator_two_theta_deg,
    )
    if not lines:
        result = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
    else:
        angles = np.array([line.two_theta for line in lines], dtype=np.float64)
        intensities = np.array([line.intensity for line in lines], dtype=np.float64)
        result = (angles, intensities)

    _REFLECTION_HASH_CACHE[key] = result
    if len(_REFLECTION_HASH_CACHE) > _REFLECTION_CACHE_MAX:
        _REFLECTION_HASH_CACHE.popitem(last=False)
    return result


def _gaussian_smooth_1d(y: np.ndarray, sigma_ch: float) -> np.ndarray:
    """Fast edge-padded 1D Gaussian smooth in pure NumPy."""
    if sigma_ch <= 0.35 or len(y) < 5:
        return y
    radius = max(1, min(len(y) // 2 - 1, int(math.ceil(2.8 * sigma_ch))))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma_ch) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(y, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _detrend_pattern(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Vectorized scale- and offset-invariant two-pass lower-envelope background removal.

    Runs in ~0.15 ms on 3000-point scans while tracking polynomial + 1/x background beneath
    broad 0.55 deg Lorentzian peaks.
    """
    n = len(x)
    span = float(x[-1] - x[0])
    if sigma is not None:
        sigma_est = float(np.median(sigma))
    elif n >= 4:
        d2 = np.diff(y, n=2)
        sigma_est = float(np.median(np.abs(d2 - np.median(d2))) / (0.67449 * math.sqrt(6.0)))
    else:
        sigma_est = 0.0
    y_ptp = float(np.max(y) - np.min(y))
    sigma_est = max(sigma_est, 1e-12 * max(y_ptp, 1.0))

    n_blocks = int(np.clip(round(span / 2.8), 10, 30))
    block_len = max(4, n // n_blocks)
    n_blocks = max(2, n // block_len)
    used = n_blocks * block_len

    # Vectorized block lower-envelope via single np.partition call (zero Python quantile loop).
    blocks_y = y[:used].reshape(n_blocks, block_len)
    blocks_x = x[:used].reshape(n_blocks, block_len)
    k_q12 = max(0, min(block_len - 1, int(round(0.12 * (block_len - 1)))))
    q12 = np.partition(blocks_y, k_q12, axis=1)[:, k_q12]

    # Pass 2: masked mean of points within 2.2 sigma of q12 removes downward noise-trough bias.
    low_mask = blocks_y <= (q12[:, None] + 2.2 * sigma_est)
    counts = np.sum(low_mask, axis=1)
    sums = np.sum(np.where(low_mask, blocks_y, 0.0), axis=1)
    mid_y = np.where(counts >= 3, sums / np.maximum(counts, 1), q12)
    mid_x = 0.5 * (blocks_x[:, 0] + blocks_x[:, -1])

    # Anchor scan endpoints cleanly (essential for steep 1/x low-angle background).
    step = max(span / max(n - 1, 1), 1e-5)
    end_w = max(5, min(n // 8, int(round(1.2 / step))))
    first_seg = y[:end_w]
    last_seg = y[-end_w:]
    kf = max(0, min(end_w - 1, int(round(0.15 * (end_w - 1)))))
    qf = float(np.partition(first_seg, kf)[kf])
    ql = float(np.partition(last_seg, kf)[kf])
    lf = first_seg[first_seg <= qf + 2.2 * sigma_est]
    ll = last_seg[last_seg <= ql + 2.2 * sigma_est]
    y_start = float(np.mean(lf)) if len(lf) >= 3 else qf
    y_end = float(np.mean(ll)) if len(ll) >= 3 else ql

    knot_x = np.concatenate(([float(x[0])], mid_x, [float(x[-1])]))
    knot_y = np.concatenate(([y_start], mid_y, [y_end]))
    bg = np.interp(x, knot_x, knot_y)

    y_det = np.maximum(y - bg, 0.0)
    y_min = float(np.min(y))
    y_shift = y - y_min
    bg_shift = np.maximum(bg - y_min, 0.0)
    bg_energy_frac = float(
        np.clip(np.linalg.norm(bg_shift) / (float(np.linalg.norm(y_shift)) + 1e-12), 0.0, 1.0)
    )
    return y_det, bg, sigma_est, bg_energy_frac


def _clamp(val: float, lo: float, hi: float) -> float:
    """Fast scalar clamp (~100x faster than np.clip on Python floats)."""
    return lo if val < lo else (hi if val > hi else val)


def _fast_quantile(arr: np.ndarray, q: float) -> float:
    """Fast order-statistic quantile avoiding NumPy's multi-axis dispatch overhead."""
    n = len(arr)
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    s = np.sort(arr)
    pos = _clamp(q, 0.0, 1.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def _measure_side_levels(
    x_seg: np.ndarray,
    y_seg: np.ndarray,
    x0: float,
    h_p: float,
) -> tuple[float, float, float, bool, bool]:
    """Single-pass crossing distances at 50%, 25%, and 20% height along one flank."""
    m = len(y_seg)
    if m <= 1:
        return 0.0, 0.0, 0.0, True, True
    run_min = np.minimum.accumulate(y_seg)
    rise_mask = (y_seg - run_min) > (0.08 * h_p)
    first_rise = int(rise_mask.argmax()) if rise_mask.any() else m
    stop_dist = abs(float(x_seg[first_rise if first_rise < m else m - 1]) - x0)

    out_d = [stop_dist, stop_dist, stop_dist]
    out_c = [True, True, True]
    y_valid = y_seg[: first_rise + 1] if first_rise < m else y_seg
    for k, frac_lvl in enumerate((0.50, 0.25, 0.20)):
        lvl = frac_lvl * h_p
        bmask = y_valid <= lvl
        if bmask.any():
            j = int(bmask.argmax())
            if j == 0:
                out_d[k] = 0.0
                out_c[k] = False
            else:
                prev_y = float(y_seg[j - 1])
                cur_y = float(y_seg[j])
                dy = prev_y - cur_y
                frac = _clamp((prev_y - lvl) / dy, 0.0, 1.0) if abs(dy) > 1e-12 else 0.5
                xc = float(x_seg[j - 1]) + frac * float(x_seg[j] - x_seg[j - 1])
                out_d[k] = abs(xc - x0)
                out_c[k] = False
    return out_d[0], out_d[1], out_d[2], out_c[0], (out_c[1] or out_c[2])


def _detect_and_measure_peaks(
    x: np.ndarray,
    y_det: np.ndarray,
    sigma_est: float,
    wavelength: float,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Extract stratified multi-scale peak widths, Caglioti quadrature slope, skew, and tails."""
    peak_max = float(np.max(y_det))
    n = len(x)
    step = max(float(x[-1] - x[0]) / max(n - 1, 1), 1e-5)
    snr_raw = peak_max / max(sigma_est, 1e-12 * max(peak_max, 1.0))
    log_snr = float(math.log1p(max(snr_raw, 0.0)))

    defaults: dict[str, float] = {
        "peak_fwhm_median": 0.15,
        "peak_fwhm_low": 0.15,
        "peak_fwhm_high": 0.15,
        "caglioti_tan_slope": 0.08,
        "peak_asym_half": 0.0,
        "peak_asym_quarter": 0.0,
        "peak_fw20_ratio": 1.72,
        "peak_wing_core_ratio": 0.22,
        "top_peak_d_ratio": 1.0,
        "top_peak_intensity_ratio": 0.5,
        "log_snr_proxy": log_snr,
    }
    if peak_max <= 1e-12:
        return defaults, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    y_norm = y_det / peak_max
    sigma_norm = sigma_est / peak_max

    loc_sigma_ch = max(0.7, min(3.0, 0.025 / step))
    y_loc = _gaussian_smooth_1d(y_norm, loc_sigma_ch)
    prom_thr = max(0.025, min(0.20, 4.5 * sigma_norm))
    min_dist = max(2, int(round(0.10 / step)))
    pidx, props = find_peaks(y_loc, prominence=prom_thr, distance=min_dist)
    if len(pidx) < 4:
        pidx, props = find_peaks(
            y_loc, prominence=max(0.010, 2.8 * sigma_norm), distance=min_dist
        )
    if len(pidx) == 0:
        idx_max = int(np.argmax(y_loc))
        return defaults, np.array([float(x[idx_max])]), np.array([1.0])

    # Estimate rough width from top-3 peaks quickly (avoids full width scan on all peaks).
    proms = np.asarray(props["prominences"], dtype=np.float64)
    order = np.argsort(-proms, kind="stable")
    probe_widths: list[float] = []
    probe_ch = max(4, int(round(1.5 / step)))
    for pos in order[: min(4, len(order))]:
        idx0 = int(pidx[pos])
        h0 = float(y_loc[idx0])
        if h0 <= 1e-6:
            continue
        l_seg = y_loc[idx0 : max(0, idx0 - probe_ch) : -1]
        r_seg = y_loc[idx0 : min(n, idx0 + probe_ch)]
        lb = np.flatnonzero(l_seg <= 0.5 * h0)
        rb = np.flatnonzero(r_seg <= 0.5 * h0)
        wl = int(lb[0]) if len(lb) else len(l_seg)
        wr = int(rb[0]) if len(rb) else len(r_seg)
        probe_widths.append((wl + wr) * step)
    rough_fwhm_deg = float(np.median(probe_widths)) if probe_widths else 0.15

    if rough_fwhm_deg > 0.22:
        y_loc2 = _gaussian_smooth_1d(y_norm, min(9.0, 0.16 * rough_fwhm_deg / step))
        pidx2, props2 = find_peaks(
            y_loc2,
            prominence=max(0.02, 4.0 * sigma_norm),
            distance=max(min_dist, int(round(0.45 * rough_fwhm_deg / step))),
        )
        if len(pidx2) >= 2:
            pidx, props = pidx2, props2
            proms = np.asarray(props["prominences"], dtype=np.float64)
            order = np.argsort(-proms, kind="stable")

    shape_sigma_ch = min(2.2, max(0.0, 0.07 * rough_fwhm_deg / step)) if sigma_norm > 0.008 else 0.0
    y_shape = _gaussian_smooth_1d(y_norm, shape_sigma_ch) if shape_sigma_ch > 0.45 else y_norm
    all_angles = x[pidx]

    # Top-2 peak geometric ratios (d-spacing ratio and intensity ratio).
    top_angles = all_angles[order]
    top_proms = proms[order]
    if len(top_angles) >= 2:
        sin1 = max(math.sin(math.radians(float(top_angles[0]) / 2.0)), 1e-6)
        sin2 = max(math.sin(math.radians(float(top_angles[1]) / 2.0)), 1e-6)
        d1 = wavelength / (2.0 * sin1)
        d2 = wavelength / (2.0 * sin2)
        d_ratio = _clamp(d1 / max(d2, 1e-6), 0.25, 4.0)
        i_ratio = _clamp(float(top_proms[1]) / max(float(top_proms[0]), 1e-12), 0.0, 1.0)
    else:
        d_ratio = 1.0
        i_ratio = 0.0

    # Stratify peak selection across 3 angular bands (low / mid / high 2theta) so high-angle
    # reflections are always sampled for Caglioti slope_deg and high-angle asymmetry!
    b1 = float(x[0]) + (float(x[-1] - x[0]) / 3.0)
    b2 = float(x[0]) + (2.0 * float(x[-1] - x[0]) / 3.0)
    chosen_pos: list[int] = []
    seen: set[int] = set()
    for lo_b, hi_b in ((float(x[0]) - 1.0, b1), (b1, b2), (b2, float(x[-1]) + 1.0)):
        band_pos = [int(p) for p in order if lo_b <= float(all_angles[p]) < hi_b]
        for p in band_pos[:4]:
            if p not in seen:
                chosen_pos.append(p)
                seen.add(p)
    if len(chosen_pos) < 6:
        for p in order[:9]:
            pi = int(p)
            if pi not in seen:
                chosen_pos.append(pi)
                seen.add(pi)

    max_scan = max(0.55, min(2.2, 3.8 * max(rough_fwhm_deg, 0.10)))
    max_ch = max(4, int(math.ceil(max_scan / step)))

    t_list: list[float] = []
    fwhm_list: list[float] = []
    asym50_list: list[float] = []
    asym25_list: list[float] = []
    fw20_ratio_list: list[float] = []
    wing_core_list: list[float] = []
    isolation_list: list[float] = []

    for pos in chosen_pos:
        idx = int(pidx[pos])
        lo_v = max(1, idx - 2)
        hi_v = min(n - 1, idx + 3)
        idx = lo_v + int(np.argmax(y_shape[lo_v:hi_v]))
        h = float(y_shape[idx])
        if h <= max(0.015, 2.8 * sigma_norm):
            continue
        yl, y0, yr = float(y_shape[idx - 1]), h, float(y_shape[idx + 1])
        denom = yl - 2.0 * y0 + yr
        sub = _clamp(0.5 * (yl - yr) / denom, -0.5, 0.5) if denom < -1e-12 else 0.0
        t_p = float(x[idx]) + sub * step
        h_p = y0 - 0.25 * (yl - yr) * sub if denom < -1e-12 else y0

        l_lo = max(0, idx - max_ch)
        r_hi = min(n, idx + max_ch + 1)
        x_left = x[idx:l_lo:-1] if l_lo > 0 else x[idx::-1]
        y_left = y_shape[idx:l_lo:-1] if l_lo > 0 else y_shape[idx::-1]
        x_right = x[idx:r_hi]
        y_right = y_shape[idx:r_hi]

        hw_l, qw_l, w20_l, clip_l50, clip_lt = _measure_side_levels(
            x_left, y_left, float(x[idx]), h_p
        )
        hw_r, qw_r, w20_r, clip_r50, clip_rt = _measure_side_levels(
            x_right, y_right, float(x[idx]), h_p
        )
        hw_l = max(0.25 * step, hw_l + sub * step)
        hw_r = max(0.25 * step, hw_r - sub * step)
        fwhm_p = hw_l + hw_r
        if not (0.015 <= fwhm_p <= 1.8):
            continue

        qw_l = max(hw_l, qw_l + sub * step)
        qw_r = max(hw_r, qw_r - sub * step)
        fw20_p = max(fwhm_p, (w20_l + sub * step) + (w20_r - sub * step))

        if len(all_angles) > 1:
            dists = np.abs(all_angles - t_p)
            dists[pos] = np.inf
            nn_gap = float(dists.min())
        else:
            nn_gap = 10.0
        iso = nn_gap / max(fwhm_p, 1e-4)

        asym50 = _clamp((hw_l - hw_r) / max(hw_l + hw_r, 1e-6), -0.5, 0.5)
        asym25 = _clamp((qw_l - qw_r) / max(qw_l + qw_r, 1e-6), -0.5, 0.5)
        fw20_ratio = _clamp(fw20_p / max(fwhm_p, 1e-6), 1.25, 2.8)

        half_ch = max(1, int(round(0.50 * fwhm_p / step)))
        w_in = max(half_ch + 1, int(round(0.75 * fwhm_p / step)))
        w_out = max(w_in + 1, int(round(1.75 * fwhm_p / step)))
        c_lo, c_hi = max(0, idx - half_ch), min(n, idx + half_ch + 1)
        wl0, wl1 = max(0, idx - w_out), max(0, idx - w_in)
        wr0, wr1 = min(n, idx + w_in), min(n, idx + w_out)
        core_sum = float(y_norm[c_lo:c_hi].sum())
        wing_sum = float(y_norm[wl0:wl1].sum()) + float(y_norm[wr0:wr1].sum())
        wing_core = _clamp(wing_sum / max(core_sum, 1e-12), 0.0, 1.5)

        if clip_l50 or clip_r50:
            iso *= 0.25
        elif clip_lt or clip_rt:
            iso *= 0.6

        t_list.append(t_p)
        fwhm_list.append(fwhm_p)
        asym50_list.append(asym50)
        asym25_list.append(asym25)
        fw20_ratio_list.append(fw20_ratio)
        wing_core_list.append(wing_core)
        isolation_list.append(iso)

    if not t_list:
        return defaults, all_angles, proms

    t_arr = np.asarray(t_list, dtype=np.float64)
    w_arr = np.asarray(fwhm_list, dtype=np.float64)
    a50_arr = np.asarray(asym50_list, dtype=np.float64)
    a25_arr = np.asarray(asym25_list, dtype=np.float64)
    fw20_arr = np.asarray(fw20_ratio_list, dtype=np.float64)
    wc_arr = np.asarray(wing_core_list, dtype=np.float64)
    iso_arr = np.asarray(isolation_list, dtype=np.float64)

    iso_mask = iso_arr >= 2.0
    if int(np.sum(iso_mask)) >= 3:
        sel = iso_mask
    else:
        top_iso = np.argsort(-iso_arr)[: max(3, min(10, len(iso_arr)))]
        sel = np.zeros(len(iso_arr), dtype=bool)
        sel[top_iso] = True

    t_sel = t_arr[sel]
    w_sel = w_arr[sel]
    fwhm_med = _fast_quantile(w_sel, 0.35)
    t_mid = float(0.5 * (float(x[0]) + float(x[-1])))
    low_m = t_sel <= t_mid
    high_m = t_sel > t_mid
    fwhm_low = _fast_quantile(w_sel[low_m], 0.35) if np.any(low_m) else fwhm_med
    fwhm_high = _fast_quantile(w_sel[high_m], 0.35) if np.any(high_m) else fwhm_med

    # Exact Caglioti quadrature slope: FWHM^2 ≈ slope^2 * tan^2(theta) + floor^2.
    tan_sel = np.tan(np.deg2rad(t_sel / 2.0))
    tan2_sel = tan_sel * tan_sel
    w2_sel = w_sel * w_sel
    quad_slopes: list[float] = []
    if len(tan2_sel) >= 2:
        for i in range(len(tan2_sel)):
            for j in range(i + 1, len(tan2_sel)):
                dt2 = float(tan2_sel[j] - tan2_sel[i])
                if abs(dt2) > 0.08:
                    quad_slopes.append(float((w2_sel[j] - w2_sel[i]) / dt2))
    if quad_slopes:
        s2_med = _fast_quantile(np.asarray(quad_slopes, dtype=np.float64), 0.50)
        caglioti_slope = _clamp(math.copysign(math.sqrt(abs(s2_med)), s2_med), -0.25, 0.75)
    else:
        tan_lo = math.tan(math.radians(0.5 * (float(x[0]) + 0.25 * float(x[-1] - x[0]))))
        tan_hi = math.tan(math.radians(0.5 * (float(x[0]) + 0.75 * float(x[-1] - x[0]))))
        s2 = (fwhm_high**2 - fwhm_low**2) / max(tan_hi**2 - tan_lo**2, 0.05)
        caglioti_slope = _clamp(math.copysign(math.sqrt(abs(s2)), s2), -0.25, 0.75)

    asym_half = _fast_quantile(a50_arr[sel], 0.50)
    asym_quarter = _fast_quantile(a25_arr[sel], 0.50)
    fw20_med = _fast_quantile(fw20_arr[sel], 0.35)
    wing_core_med = _fast_quantile(wc_arr[sel], 0.35)

    feats = {
        "peak_fwhm_median": fwhm_med,
        "peak_fwhm_low": fwhm_low,
        "peak_fwhm_high": fwhm_high,
        "caglioti_tan_slope": caglioti_slope,
        "peak_asym_half": asym_half,
        "peak_asym_quarter": asym_quarter,
        "peak_fw20_ratio": fw20_med,
        "peak_wing_core_ratio": wing_core_med,
        "top_peak_d_ratio": d_ratio,
        "top_peak_intensity_ratio": i_ratio,
        "log_snr_proxy": log_snr,
    }
    return feats, all_angles, proms


def _uniform_grid(
    x: np.ndarray, y: np.ndarray, target_step: float = 0.036
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a compact uniform 2theta grid keeping FFT length <= 2048 for sub-ms xcorr."""
    n = len(x)
    span = float(x[-1] - x[0])
    step = span / max(n - 1, 1)
    if n <= 1900 and abs(float(x[1] - x[0]) - step) <= 1e-4 * step:
        diffs = np.diff(x)
        if np.max(np.abs(diffs - step)) <= 1e-3 * step:
            return x, y, step
    dx = max(step, target_step) if step < target_step else min(step, target_step)
    n_u = int(np.clip(round(span / dx) + 1, 256, 1900))
    x_u = np.linspace(float(x[0]), float(x[-1]), n_u)
    y_u = np.interp(x_u, x, y)
    return x_u, y_u, float(x_u[1] - x_u[0])


def _sticks_on_uniform_grid(
    angles: np.ndarray,
    intensities: np.ndarray,
    x0: float,
    dx: float,
    n: int,
) -> np.ndarray:
    """Linearly bin Bragg stick intensities onto uniform grid [x0, x0 + (n-1)*dx]."""
    sticks = np.zeros(n, dtype=np.float64)
    if len(angles) == 0:
        return sticks
    pos = (angles - x0) / dx
    valid = (pos >= 0.0) & (pos < n - 1.0)
    if not np.any(valid):
        return sticks
    pos_v = pos[valid]
    inten_v = intensities[valid]
    i0 = np.floor(pos_v).astype(np.intp)
    frac = pos_v - i0
    np.add.at(sticks, i0, inten_v * (1.0 - frac))
    np.add.at(sticks, i0 + 1, inten_v * frac)
    return sticks


def _gaussian_freq_kernel(n_fft: int, dx: float, fwhm_deg: float) -> np.ndarray:
    """Analytic real-FFT frequency response of a unit-area Gaussian with given FWHM."""
    sigma_ch = max(0.75, (fwhm_deg / 2.3548200450309493) / dx)
    freqs = np.fft.rfftfreq(n_fft)
    return np.exp(-2.0 * (math.pi * sigma_ch * freqs) ** 2)


def _fft_corr_from_spectrum(
    y_fft: np.ndarray,
    y_norm: float,
    t_fft: np.ndarray,
    n_fft: int,
    lags_idx: np.ndarray,
) -> np.ndarray:
    """Compute normalized cross-correlation at lags_idx directly from spectra (zero spatial conv)."""
    # Parseval norm of broadened template: ||t||^2 = (1/n_fft) * (|T0|^2 + 2*sum|Tk|^2 + |Tn/2|^2).
    power = (t_fft.real * t_fft.real + t_fft.imag * t_fft.imag)
    t_energy = (float(power[0]) + 2.0 * float(np.sum(power[1:-1])) + float(power[-1])) / float(n_fft)
    if t_energy <= 1e-18 or y_norm <= 1e-12:
        return np.zeros(len(lags_idx), dtype=np.float64)
    raw = np.fft.irfft(y_fft * np.conj(t_fft), n=n_fft)
    return raw[lags_idx % n_fft] / (y_norm * math.sqrt(t_energy))


def _refine_cc_peak(
    lags_deg: np.ndarray, cc: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, float]:
    """Return sub-bin parabolic (best_lag_deg, best_corr) within optional boolean mask."""
    if len(cc) == 0:
        return 0.0, 0.0
    if mask is not None and np.any(mask):
        idx_candidates = np.flatnonzero(mask)
        best_pos = int(idx_candidates[int(np.argmax(cc[idx_candidates]))])
    else:
        best_pos = int(np.argmax(cc))
    val = float(cc[best_pos])
    if 0 < best_pos < len(cc) - 1:
        ym, y0, yp = float(cc[best_pos - 1]), val, float(cc[best_pos + 1])
        denom = ym - 2.0 * y0 + yp
        if denom < -1e-12:
            delta = _clamp(0.5 * (ym - yp) / denom, -0.5, 0.5)
            step = float(lags_deg[1] - lags_deg[0])
            return float(lags_deg[best_pos] + delta * step), float(y0 - 0.25 * (ym - yp) * delta)
    return float(lags_deg[best_pos]), val


def _extract_xcorr_shift_features(
    x: np.ndarray,
    y_det: np.ndarray,
    fwhm_est: float,
    candidates: Mapping[str, PowderStructure],
    wavelength: float,
) -> dict[str, float]:
    """Sub-ms frequency-domain multi-lag correlation separating zero_deg and displacement_deg."""
    if not candidates or float(np.max(y_det)) <= 1e-12:
        return {
            "xcorr_best_lag": 0.0,
            "xcorr_zero_proxy": 0.0,
            "xcorr_disp_proxy": 0.0,
            "xcorr_peak_corr": 0.0,
        }

    x_u, y_u, dx = _uniform_grid(x, y_det, target_step=0.036)
    y_u = np.maximum(y_u, 0.0)
    y_norm = float(np.linalg.norm(y_u))
    w_tmpl = _clamp(fwhm_est, 0.055, 0.45)
    n = len(x_u)
    x0 = float(x_u[0])
    max_lag_deg = 0.55
    max_bins = max(1, min(n // 4, int(math.ceil(max_lag_deg / dx))))
    n_fft = 1 << int(math.ceil(math.log2(n + 2 * max_bins + 1)))
    lags_idx = np.arange(-max_bins, max_bins + 1, dtype=np.intp)
    lags_deg = lags_idx.astype(np.float64) * dx
    g_freq = _gaussian_freq_kernel(n_fft, dx, w_tmpl)
    y_fft = np.fft.rfft(y_u, n=n_fft)

    sticks_list: list[np.ndarray] = []
    cc_list: list[np.ndarray] = []
    for cell in candidates.values():
        ang, inten = _cached_reflection_arrays(
            cell,
            wavelength=wavelength,
            lo_deg=max(0.0, x0 - 0.8),
            hi_deg=min(179.5, float(x_u[-1]) + 0.8),
        )
        sticks = _sticks_on_uniform_grid(ang, inten, x0, dx, n)
        if float(np.sum(sticks)) <= 1e-12:
            continue
        t_fft = np.fft.rfft(sticks, n=n_fft) * g_freq
        cc = _fft_corr_from_spectrum(y_fft, y_norm, t_fft, n_fft, lags_idx)
        sticks_list.append(sticks)
        cc_list.append(cc)

    if not sticks_list:
        return {
            "xcorr_best_lag": 0.0,
            "xcorr_zero_proxy": 0.0,
            "xcorr_disp_proxy": 0.0,
            "xcorr_peak_corr": 0.0,
        }

    if len(sticks_list) == 1:
        best_lag, best_corr = _refine_cc_peak(lags_deg, cc_list[0])
        comp_sticks = sticks_list[0]
    else:
        cc_stack = np.maximum(np.vstack(cc_list), 0.0)
        consensus_curve = np.sum(cc_stack * cc_stack, axis=0)
        best_lag, _ = _refine_cc_peak(lags_deg, consensus_curve)
        lag_i = int(np.argmin(np.abs(lags_deg - best_lag)))
        weights = np.maximum(cc_stack[:, lag_i], 0.0) ** 2
        if float(np.sum(weights)) <= 1e-12:
            weights = np.ones(len(sticks_list), dtype=np.float64)
        comp_sticks = np.zeros(n, dtype=np.float64)
        for w, st in zip(weights, sticks_list):
            comp_sticks += w * (st / max(float(np.linalg.norm(st)), 1e-12))
        t_comp_fft = np.fft.rfft(comp_sticks, n=n_fft) * g_freq
        cc_comp = _fft_corr_from_spectrum(y_fft, y_norm, t_comp_fft, n_fft, lags_idx)
        best_lag, best_corr = _refine_cc_peak(lags_deg, cc_comp)

    # Angular-separated low-2theta (lower 42% of span) vs high-2theta (upper 45% of span) bands
    # maximize the cos(theta) lever arm (dcos ~ 0.14-0.20) to cleanly separate displacement_deg!
    lo_cut = int(round(0.42 * n))
    hi_cut = int(round(0.55 * n))
    st_low = np.zeros(n, dtype=np.float64)
    st_high = np.zeros(n, dtype=np.float64)
    st_low[:lo_cut] = comp_sticks[:lo_cut]
    st_high[hi_cut:] = comp_sticks[hi_cut:]

    # Fallback to 50/50 angular split if one outer band has no reflections.
    if float(np.sum(st_low)) <= 1e-12 or float(np.sum(st_high)) <= 1e-12:
        mid = n // 2
        st_low[:] = 0.0
        st_high[:] = 0.0
        st_low[:mid] = comp_sticks[:mid]
        st_high[mid:] = comp_sticks[mid:]
        lo_cut = mid
        hi_cut = mid

    cos_x = np.cos(np.deg2rad(x_u / 2.0))
    tot_w = float(np.sum(comp_sticks))
    cos_mean = float(np.sum(cos_x * comp_sticks) / max(tot_w, 1e-12))
    band_mask = np.abs(lags_deg - best_lag) <= 0.11

    if float(np.sum(st_low)) > 1e-12 and float(np.sum(st_high)) > 1e-12:
        cos_low = float(np.sum(cos_x * st_low) / float(np.sum(st_low)))
        cos_high = float(np.sum(cos_x * st_high) / float(np.sum(st_high)))
        # Window y_u to each band (+/- 1 deg margin) so bright low-angle lines never pollute
        # the high-angle band correlation!
        margin = max(2, int(round(1.0 / dx)))
        y_low = np.zeros(n, dtype=np.float64)
        y_high = np.zeros(n, dtype=np.float64)
        y_low[: min(n, lo_cut + margin)] = y_u[: min(n, lo_cut + margin)]
        y_high[max(0, hi_cut - margin) :] = y_u[max(0, hi_cut - margin) :]

        batch_fft = np.fft.rfft(
            np.vstack((y_low, y_high, st_low, st_high)), n=n_fft, axis=1
        )
        cc_low = _fft_corr_from_spectrum(
            batch_fft[0],
            float(np.linalg.norm(y_low)),
            batch_fft[2] * g_freq,
            n_fft,
            lags_idx,
        )
        cc_high = _fft_corr_from_spectrum(
            batch_fft[1],
            float(np.linalg.norm(y_high)),
            batch_fft[3] * g_freq,
            n_fft,
            lags_idx,
        )
        lag_low, _ = _refine_cc_peak(lags_deg, cc_low, mask=band_mask)
        lag_high, _ = _refine_cc_peak(lags_deg, cc_high, mask=band_mask)
        dcos = cos_low - cos_high
        if dcos > 0.04:
            disp_proxy = _clamp((lag_low - lag_high) * dcos / (dcos * dcos + 0.0004), -0.35, 0.35)
        else:
            disp_proxy = 0.0
    else:
        disp_proxy = 0.0

    zero_proxy = _clamp(best_lag - cos_mean * disp_proxy, -0.55, 0.55)
    return {
        "xcorr_best_lag": _clamp(best_lag, -0.55, 0.55),
        "xcorr_zero_proxy": zero_proxy,
        "xcorr_disp_proxy": disp_proxy,
        "xcorr_peak_corr": _clamp(best_corr, 0.0, 1.0),
    }


def extract_xrd_profile_features(
    observed: PowderPattern,
    *,
    candidates: Mapping[str, PowderStructure] | None = None,
    wavelength: float = 1.5406,
) -> dict[str, float]:
    """Extract the 16 explicit, scale-invariant XRD profile features in ~1-3 ms."""
    x, y = observed.two_theta, observed.intensity
    y_det, _, sigma_est, bg_energy_frac = _detrend_pattern(x, y, observed.sigma)
    peak_feats, _, _ = _detect_and_measure_peaks(x, y_det, sigma_est, wavelength)
    shift_feats = _extract_xcorr_shift_features(
        x, y_det, peak_feats["peak_fwhm_median"], candidates or {}, wavelength
    )
    features = {
        **peak_feats,
        "detrended_bg_energy_frac": bg_energy_frac,
        **shift_feats,
    }
    return {name: float(features[name]) for name in XRD_PROFILE_FEATURE_NAMES}


def extract_phase_prescreen_features(
    observed: PowderPattern,
    library: Mapping[str, PowderStructure],
    *,
    wavelength: float = 1.5406,
) -> tuple[dict[str, dict[str, float]], float, float]:
    """Extract the 12 explicit phase-matching features for every candidate in a CIF library.

    Returns ``(features_by_name, consensus_lag_deg, estimated_fwhm_deg)``.
    """
    if not library:
        raise ValueError("Supply at least one candidate structure in library.")
    x, y = observed.two_theta, observed.intensity
    y_det, _, sigma_est, _ = _detrend_pattern(x, y, observed.sigma)
    peak_feats, obs_angles, obs_proms = _detect_and_measure_peaks(x, y_det, sigma_est, wavelength)
    w_est = float(np.clip(peak_feats["peak_fwhm_median"], 0.055, 0.45))

    x_u, y_u, dx = _uniform_grid(x, y_det, target_step=0.04)
    y_u = np.maximum(y_u, 0.0)
    y_u_norm = float(np.linalg.norm(y_u))
    peak_max = max(float(np.max(y_det)), 1e-12)
    n = len(x_u)
    x0 = float(x_u[0])
    max_lag_deg = 0.55
    max_bins = max(1, min(n // 4, int(math.ceil(max_lag_deg / dx))))
    n_fft = 1 << int(math.ceil(math.log2(n + 2 * max_bins + 1)))
    lags_idx = np.arange(-max_bins, max_bins + 1, dtype=np.intp)
    lags_deg = lags_idx.astype(np.float64) * dx
    g_freq = _gaussian_freq_kernel(n_fft, dx, w_est)
    y_fft = np.fft.rfft(y_u, n=n_fft)

    names = tuple(library)
    ref_tables: list[tuple[np.ndarray, np.ndarray]] = []
    t_ffts: list[np.ndarray] = []
    lags_list: list[float] = []
    cc_max_list: list[float] = []
    cc_z_list: list[float] = []
    cc_curves: list[np.ndarray] = []

    for name in names:
        ang, inten = _cached_reflection_arrays(
            library[name],
            wavelength=wavelength,
            lo_deg=max(0.0, x0 - 0.8),
            hi_deg=min(179.5, float(x_u[-1]) + 0.8),
        )
        ref_tables.append((ang, inten))
        sticks = _sticks_on_uniform_grid(ang, inten, x0, dx, n)
        t_fft = np.fft.rfft(sticks, n=n_fft) * g_freq
        t_ffts.append(t_fft)
        cc = _fft_corr_from_spectrum(y_fft, y_u_norm, t_fft, n_fft, lags_idx)
        lag_c, cmax = _refine_cc_peak(lags_deg, cc)
        med = float(np.median(cc))
        mad = float(np.median(np.abs(cc - med)))
        zscore = float(np.clip((cmax - med) / max(1.4826 * mad, 0.01), 0.0, 40.0))
        lags_list.append(lag_c)
        cc_max_list.append(float(np.clip(cmax, 0.0, 1.0)))
        cc_z_list.append(zscore)
        cc_curves.append(cc)

    anchor_scores = np.array(
        [c * math.log1p(z) for c, z in zip(cc_max_list, cc_z_list)], dtype=np.float64
    )
    anchor_idx = int(np.argmax(anchor_scores))
    consensus_lag = float(lags_list[anchor_idx])
    cons_bin = int(np.argmin(np.abs(lags_deg - consensus_lag)))

    # Shift all templates simultaneously in frequency domain by +consensus_lag and solve compact NNLS.
    freqs = np.fft.rfftfreq(n_fft)
    shift_phase = np.exp(-2j * math.pi * freqs * (consensus_lag / dx))
    stride = max(1, n // 500)
    y_ds = y_u[::stride]
    y_ds_norm = max(float(np.linalg.norm(y_ds)), 1e-12)
    y_ds_unit = y_ds / y_ds_norm
    m = len(names)
    design = np.zeros((len(y_ds), m), dtype=np.float64)
    shifted_full: list[np.ndarray] = []
    for j, t_fft in enumerate(t_ffts):
        t_sh = np.maximum(np.fft.irfft(t_fft * shift_phase, n=n_fft)[:n], 0.0)
        shifted_full.append(t_sh)
        col = t_sh[::stride]
        cnorm = float(np.linalg.norm(col))
        if cnorm > 1e-12:
            design[:, j] = col / cnorm

    scales = nnls(design, y_ds_unit)[0]
    full_resid = y_ds_unit - design @ scales
    full_r2 = max(0.0, 1.0 - float(full_resid @ full_resid))
    max_scale = max(float(np.max(scales)), 1e-12)

    omission_drop = np.zeros(m, dtype=np.float64)
    for j in np.flatnonzero(scales > 1e-4):
        if m == 1:
            omission_drop[j] = full_r2
        else:
            other = np.delete(design, j, axis=1)
            s_other = nnls(other, y_ds_unit)[0]
            res_other = y_ds_unit - other @ s_other
            r2_other = max(0.0, 1.0 - float(res_other @ res_other))
            omission_drop[j] = max(0.0, full_r2 - r2_other)

    mid_idx = n // 2
    y_lo = y_u[:mid_idx]
    y_hi = y_u[mid_idx:]
    y_lo_norm = max(float(np.linalg.norm(y_lo)), 1e-12)
    y_hi_norm = max(float(np.linalg.norm(y_hi)), 1e-12)
    tol_deg = max(0.11, 1.15 * w_est)
    obs_top = (
        obs_angles[np.argsort(-obs_proms)[: min(12, len(obs_angles))]]
        if len(obs_angles)
        else obs_angles
    )
    absence_thr = max(2.5 * sigma_est, 0.015 * peak_max)

    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        ang, inten = ref_tables[j]
        lag_c = lags_list[j]
        abs_ld = abs(lag_c - consensus_lag)
        lag_cons = float(math.exp(-((abs_ld / 0.12) ** 2)))
        c_at_cons = float(np.clip(cc_curves[j][cons_bin], 0.0, 1.0))

        in_win = (ang + consensus_lag >= float(x[0]) + 0.2) & (
            ang + consensus_lag <= float(x[-1]) - 0.2
        )
        ang_w = ang[in_win] + consensus_lag
        inten_w = inten[in_win]

        if len(ang_w) > 0:
            top_k_idx = np.argsort(-inten_w)[: min(8, len(inten_w))]
            top_ref_ang = ang_w[top_k_idx]
            top_ref_w = inten_w[top_k_idx]
            top_ref_w = top_ref_w / max(float(np.sum(top_ref_w)), 1e-12)

            if len(obs_angles) > 0:
                min_d = np.min(np.abs(top_ref_ang[:, None] - obs_angles[None, :]), axis=1)
                peak_recall = float(np.sum(top_ref_w[min_d <= tol_deg]))
            else:
                peak_recall = 0.0

            top10 = np.argsort(-inten_w)[: min(10, len(inten_w))]
            r_ang10 = ang_w[top10]
            r_w10 = inten_w[top10]
            r_w10 = r_w10 / max(float(np.sum(r_w10)), 1e-12)
            lo_arr = x.searchsorted(r_ang10 - tol_deg)
            hi_arr = x.searchsorted(r_ang10 + tol_deg)
            missing_w = 0.0
            for lo_i, hi_i, rw in zip(lo_arr, hi_arr, r_w10):
                if lo_i < len(y_det):
                    local_max = float(np.max(y_det[lo_i : max(hi_i, lo_i + 1)]))
                else:
                    local_max = 0.0
                if local_max < absence_thr:
                    missing_w += float(rw)
            absence_pen = float(np.clip(missing_w, 0.0, 1.0))

            if len(obs_top) > 0:
                min_obs_d = np.min(np.abs(obs_top[:, None] - ang_w[None, :]), axis=1)
                obs_explained = float(np.mean(min_obs_d <= tol_deg))
            else:
                obs_explained = 0.0
        else:
            peak_recall = 0.0
            absence_pen = 1.0
            obs_explained = 0.0

        t_sh = shifted_full[j]
        t_lo = t_sh[:mid_idx]
        t_hi = t_sh[mid_idx:]
        t_lo_n = float(np.linalg.norm(t_lo))
        t_hi_n = float(np.linalg.norm(t_hi))
        lo_corr = (
            float(np.clip(float(y_lo @ t_lo) / (y_lo_norm * t_lo_n), 0.0, 1.0))
            if t_lo_n > 1e-12 and y_u_norm > 1e-12
            else 0.0
        )
        hi_corr = (
            float(np.clip(float(y_hi @ t_hi) / (y_hi_norm * t_hi_n), 0.0, 1.0))
            if t_hi_n > 1e-12 and y_u_norm > 1e-12
            else 0.0
        )

        nnls_rel = float(np.clip(scales[j] / max_scale, 0.0, 1.0))
        feats = {
            "xcorr_max": cc_max_list[j],
            "xcorr_zscore": cc_z_list[j],
            "xcorr_at_consensus": c_at_cons,
            "xcorr_lag_consistency": lag_cons,
            "matched_nnls_score": float(math.sqrt(max(nnls_rel * peak_recall, 0.0))),
            "peak_recall_top8": peak_recall,
            "strong_line_absence_penalty": absence_pen,
            "obs_peak_explained_frac": obs_explained,
            "nnls_rel_weight": nnls_rel,
            "omission_r2_drop": float(np.clip(omission_drop[j], 0.0, 1.0)),
            "low_angle_corr": lo_corr,
            "high_angle_corr": hi_corr,
        }
        out[name] = {k: float(feats[k]) for k in XRD_PRESCREEN_FEATURE_NAMES}

    return out, consensus_lag, w_est


def generate_synthetic_xrd_pattern(
    structures: Mapping[str, PowderStructure],
    two_theta: np.ndarray,
    *,
    wavelength: float = 1.5406,
    zero_deg: float = 0.0,
    displacement_deg: float = 0.0,
    fwhm_deg: float = 0.15,
    slope_deg: float = 0.0,
    intercept_deg: float = 0.0,
    lorentz_fraction: float = 0.3,
    lorentz_logit_slope: float = 0.0,
    skew: float = 0.0,
    skew_cot: float = 0.0,
    phase_peak_heights: Sequence[float] | None = None,
    bg_level: float = 80.0,
    bg_linear: float = 20.0,
    bg_quad: float = -10.0,
    bg_inv_x: float = 250.0,
    noise_scale: float = 1.0,
    anomalous: bool = False,
    monochromator_two_theta_deg: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[PowderPattern, dict[str, float]]:
    """Generate a realistic synthetic single- or multi-phase powder pattern.

    Uses the exact Bragg-Brentano split pseudo-Voigt profile physics (which reduces to the
    symmetric constant-FWHM pseudo-Voigt model when ``displacement_deg=slope_deg=skew=0``).
    Returns ``(PowderPattern(data_category='synthetic'), scales_by_phase)``.
    """
    x = np.asarray(two_theta, dtype=np.float64)
    u = 2.0 * (x - x[0]) / float(np.ptp(x)) - 1.0
    bg = bg_level + bg_linear * u + bg_quad * (2.0 * u * u - 1.0) + bg_inv_x / x

    names = tuple(structures)
    if phase_peak_heights is None:
        phase_peak_heights = [250.0] * len(names)
    if len(phase_peak_heights) != len(names):
        raise ValueError("phase_peak_heights must match number of structures.")

    pad = 4.0
    limits = (max(0.0, float(x[0]) - pad), min(179.5, float(x[-1]) + pad))
    y_signal = np.zeros_like(x)
    scales: dict[str, float] = {}
    for name, target_h in zip(names, phase_peak_heights):
        angles, areas = _cached_reflection_arrays(
            structures[name],
            wavelength=wavelength,
            lo_deg=limits[0],
            hi_deg=limits[1],
            anomalous=anomalous,
            monochromator_two_theta_deg=monochromator_two_theta_deg,
        )
        if len(angles) == 0:
            scales[name] = 0.0
            continue
        theta = np.deg2rad(angles / 2.0)
        tangent = np.tan(theta)
        sine = np.sin(theta)
        centers = zero_deg + displacement_deg * np.cos(theta) + angles
        widths = np.hypot(slope_deg * tangent - intercept_deg, fwhm_deg)
        skew_ang = np.clip(skew + skew_cot / np.maximum(tangent, 1e-3), -0.5, 0.5)
        eta_c = float(np.clip(lorentz_fraction, 0.0, 1.0))
        if abs(lorentz_logit_slope) > 1e-12 and 0.0 < eta_c < 1.0:
            mix = eta_c / (eta_c + (1.0 - eta_c) * np.exp(-lorentz_logit_slope * (sine - 0.5)))
        else:
            mix = np.full_like(angles, eta_c)

        lo_i = x.searchsorted(centers - pad)
        hi_i = x.searchsorted(centers + pad)
        sizes = hi_i - lo_i
        total_pts = int(np.sum(sizes))
        prof = np.zeros_like(x)
        if total_pts > 0:
            k = np.repeat(np.arange(len(angles)), sizes)
            grid = np.arange(total_pts) + (lo_i - (np.cumsum(sizes) - sizes))[k]
            offset = x[grid] - centers[k]
            u_val = (offset / widths[k] / (1.0 - np.sign(offset) * skew_ang[k])) ** 2
            gauss = areas / widths * (1.0 - mix) * math.sqrt(4.0 * math.log(2.0) / math.pi)
            lorentz = areas / widths * mix * (2.0 / math.pi)
            vals = gauss[k] * np.exp(-4.0 * math.log(2.0) * u_val) + lorentz[k] / (
                1.0 + 4.0 * u_val
            )
            prof = np.bincount(grid, weights=vals, minlength=len(x))
        pmax = float(np.max(prof))
        sc = float(target_h) / pmax if pmax > 1e-12 else 0.0
        scales[name] = sc
        y_signal += sc * prof

    y_clean = bg + y_signal
    sigma = np.maximum(np.sqrt(np.maximum(y_clean, 1.0)) * float(noise_scale), 1e-3)
    if rng is not None and noise_scale > 0.0:
        y_obs = y_clean + rng.normal(0.0, sigma)
    else:
        y_obs = y_clean
    pattern = PowderPattern(x, y_obs, sigma, data_category="synthetic")
    return pattern, scales


def train_xrd_heuristic_models(
    train_structures: Mapping[str, PowderStructure],
    structure_families: Mapping[str, str],
    *,
    holdout_families: Sequence[str] | None = None,
    wavelength: float = 1.5406,
    samples_per_family: int = 28,
    max_features: int = 6,
    seed: int = 20260401,
) -> XRDHeuristicModels:
    """Fit pruned closed-form profile initializer and phase pre-screener on Training Families ONLY.

    Enforces strict anti-leakage group disjointness via ``assert_group_disjoint`` whenever
    ``holdout_families`` is provided, and uses family-grouped K-fold CV + 1-SE pruning.
    """
    if not train_structures:
        raise ValueError("train_structures must be non-empty.")
    train_names = tuple(sorted(train_structures))
    train_fams_per_struct = {n: str(structure_families[n]) for n in train_names}
    unique_train_fams = tuple(sorted(set(train_fams_per_struct.values())))
    if holdout_families is not None:
        assert_group_disjoint(
            unique_train_fams, list(holdout_families), label="structure_families"
        )

    by_family: dict[str, list[str]] = {fam: [] for fam in unique_train_fams}
    for n in train_names:
        by_family[train_fams_per_struct[n]].append(n)

    rng = np.random.default_rng(seed)
    x_grid = np.linspace(15.0, 80.0, 2601)

    prof_x_rows: list[list[float]] = []
    prof_groups: list[str] = []
    prof_targets: dict[str, list[float]] = {t: [] for t in XRD_PROFILE_TARGETS}

    pre_x_rows: list[list[float]] = []
    pre_y_reg: list[float] = []
    pre_y_cls: list[str] = []
    pre_groups: list[str] = []

    for fam in unique_train_fams:
        members = by_family[fam]
        for s_idx in range(samples_per_family):
            if len(members) >= 2 and (s_idx // 2) % 2 == 1:
                chosen = tuple(rng.choice(members, size=2, replace=False).tolist())
            else:
                chosen = (members[s_idx % len(members)],)
            sub_cells = {n: train_structures[n] for n in chosen}

            bb_mode = (s_idx % 2 == 1)
            if bb_mode:
                zero_true = float(rng.uniform(-0.24, 0.24))
                disp_true = float(rng.uniform(-0.25, 0.25))
                fwhm_true = float(rng.uniform(0.045, 0.42))
                slope_true = float(rng.uniform(0.01, 0.42))
                intercept_true = float(rng.uniform(-0.02, 0.06))
                skew_true = float(rng.uniform(-0.17, 0.17))
                skew_cot_true = float(rng.uniform(-0.015, 0.025))
                eta_true = float(rng.uniform(0.05, 0.95))
            else:
                zero_true = float(rng.uniform(-0.42, 0.42))
                disp_true = 0.0
                fwhm_true = float(rng.uniform(0.042, 0.55))
                slope_true = 0.0
                intercept_true = 0.0
                skew_true = 0.0
                skew_cot_true = 0.0
                eta_true = float(rng.uniform(0.05, 0.95))

            peak_heights = [float(rng.uniform(120.0, 420.0)) for _ in chosen]
            if len(peak_heights) == 2:
                peak_heights[1] = peak_heights[0] * float(rng.uniform(0.25, 0.90))

            pattern, _ = generate_synthetic_xrd_pattern(
                sub_cells,
                x_grid,
                wavelength=wavelength,
                zero_deg=zero_true,
                displacement_deg=disp_true,
                fwhm_deg=fwhm_true,
                slope_deg=slope_true,
                intercept_deg=intercept_true,
                lorentz_fraction=eta_true,
                skew=skew_true,
                skew_cot=skew_cot_true,
                phase_peak_heights=peak_heights,
                bg_level=float(rng.uniform(40.0, 160.0)),
                bg_linear=float(rng.uniform(-30.0, 40.0)),
                bg_quad=float(rng.uniform(-20.0, 20.0)),
                bg_inv_x=float(rng.uniform(50.0, 450.0)),
                noise_scale=float(rng.uniform(0.25, 1.0)),
                rng=rng,
            )

            feats = extract_xrd_profile_features(
                pattern, candidates=sub_cells, wavelength=wavelength
            )
            prof_x_rows.append([feats[k] for k in XRD_PROFILE_FEATURE_NAMES])
            prof_groups.append(fam)
            prof_targets["zero_deg"].append(zero_true)
            prof_targets["displacement_deg"].append(disp_true)
            prof_targets["fwhm_deg"].append(fwhm_true)
            prof_targets["slope_deg"].append(slope_true)
            prof_targets["lorentz_fraction"].append(eta_true)
            prof_targets["skew"].append(skew_true)

            if s_idx % 2 == 0 or len(chosen) == 2:
                pre_feats_map, _, _ = extract_phase_prescreen_features(
                    pattern, train_structures, wavelength=wavelength
                )
                present_set = set(chosen)
                for cand_name in train_names:
                    is_pres = cand_name in present_set
                    pre_x_rows.append(
                        [pre_feats_map[cand_name][k] for k in XRD_PRESCREEN_FEATURE_NAMES]
                    )
                    pre_y_reg.append(1.0 if is_pres else 0.0)
                    pre_y_cls.append("present" if is_pres else "absent")
                    pre_groups.append(fam)

    x_prof = np.asarray(prof_x_rows, dtype=np.float64)
    n_splits = min(5, len(unique_train_fams))
    profile_screenings: dict[str, FeatureScreeningResult] = {}
    profile_models: dict[str, ClosedFormRidge] = {}
    for target in XRD_PROFILE_TARGETS:
        y_t = np.asarray(prof_targets[target], dtype=np.float64)
        scr, mdl = forward_select_and_prune(
            x_prof,
            y_t,
            feature_names=XRD_PROFILE_FEATURE_NAMES,
            groups=prof_groups,
            max_features=max_features,
            n_splits=n_splits,
            pruning_rule="1se",
            target_name=target,
            data_category="unverified_prediction",
        )
        profile_screenings[target] = scr
        profile_models[target] = mdl

    x_pre = np.asarray(pre_x_rows, dtype=np.float64)
    y_pre_reg = np.asarray(pre_y_reg, dtype=np.float64)
    pre_scr, pre_mdl = forward_select_and_prune(
        x_pre,
        y_pre_reg,
        feature_names=XRD_PRESCREEN_FEATURE_NAMES,
        groups=pre_groups,
        max_features=max_features,
        n_splits=n_splits,
        pruning_rule="1se",
        target_name="phase_presence_score",
        data_category="unverified_prediction",
    )
    sel_idx = list(pre_scr.selected_indices)
    pre_tree = ExplicitDecisionTree.fit(
        x_pre[:, sel_idx],
        pre_y_cls,
        feature_names=pre_scr.selected_features,
        mode="classification",
        max_depth=2,
        min_samples_leaf=12,
        target_name="phase_present",
        data_category="unverified_prediction",
    )

    return XRDHeuristicModels(
        profile_models=profile_models,
        profile_screenings=profile_screenings,
        prescreen_model=pre_mdl,
        prescreen_screening=pre_scr,
        prescreen_tree=pre_tree,
        train_families=unique_train_fams,
        train_structures=train_names,
        data_category="unverified_prediction",
    )


def estimate_xrd_initial_params(
    observed: PowderPattern,
    *,
    candidates: Mapping[str, PowderStructure] | None = None,
    wavelength: float = 1.5406,
    models: XRDHeuristicModels | None = None,
) -> XRDInitialParams:
    """Predict XRD profile initial parameters in < 5 ms using pruned closed-form models."""
    t0 = time.perf_counter()
    bundle = models if models is not None else default_xrd_heuristic_models()
    features = extract_xrd_profile_features(
        observed, candidates=candidates, wavelength=wavelength
    )

    raw_pred = {
        target: float(bundle.profile_models[target].predict_mapping(features))
        for target in XRD_PROFILE_TARGETS
    }

    zero_hat = _clamp(raw_pred["zero_deg"], -0.49, 0.49)
    disp_hat = _clamp(raw_pred["displacement_deg"], -0.29, 0.29)
    fwhm_hat = _clamp(raw_pred["fwhm_deg"], 0.025, 1.5)
    slope_hat = _clamp(raw_pred["slope_deg"], 0.005, 0.48)
    eta_hat = _clamp(raw_pred["lorentz_fraction"], 0.02, 0.98)
    skew_hat = _clamp(raw_pred["skew"], -0.19, 0.19)

    if candidates:
        effective_zero = _clamp(features["xcorr_best_lag"], -0.49, 0.49)
    else:
        cos_mid = float(
            math.cos(
                math.radians(0.25 * (float(observed.two_theta[0]) + float(observed.two_theta[-1])))
            )
        )
        effective_zero = _clamp(zero_hat + cos_mid * disp_hat, -0.49, 0.49)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return XRDInitialParams(
        zero_deg=zero_hat,
        fwhm_deg=fwhm_hat,
        lorentz_fraction=eta_hat,
        displacement_deg=disp_hat,
        slope_deg=slope_hat,
        skew=skew_hat,
        effective_zero_deg=effective_zero,
        features=features,
        selected_features={
            k: bundle.profile_models[k].feature_names for k in XRD_PROFILE_TARGETS
        },
        elapsed_ms=elapsed_ms,
        data_category="unverified_prediction",
    )


def prescreen_phase_candidates(
    observed: PowderPattern,
    library: Mapping[str, PowderStructure],
    *,
    wavelength: float = 1.5406,
    top_k: int = 4,
    min_score: float | None = None,
    models: XRDHeuristicModels | None = None,
) -> PhasePrescreenResult:
    """Rank and shortlist candidate phases from a multi-CIF library before nonlinear fitting."""
    if not library:
        raise ValueError("Supply at least one candidate structure in library.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    t0 = time.perf_counter()
    bundle = models if models is not None else default_xrd_heuristic_models()
    feats_by_name, consensus_lag, w_est = extract_phase_prescreen_features(
        observed, library, wavelength=wavelength
    )

    tree_fnames = bundle.prescreen_tree.feature_names
    scored: list[PhaseCandidateScore] = []
    for name, fdict in feats_by_name.items():
        score = float(bundle.prescreen_model.predict_mapping(fdict))
        tree_vec = np.array([fdict[k] for k in tree_fnames], dtype=np.float64)
        pred_cls = str(bundle.prescreen_tree.predict(tree_vec))
        scored.append(
            PhaseCandidateScore(
                name=name,
                score=score,
                predicted_present=(pred_cls == "present"),
                lag_deg=consensus_lag,
                xcorr_max=fdict["xcorr_max"],
                peak_recall=fdict["peak_recall_top8"],
                nnls_weight=fdict["nnls_rel_weight"],
                features=fdict,
            )
        )

    scored.sort(key=lambda item: (-item.score, -item.xcorr_max, item.name))
    k_eff = min(int(top_k), len(scored))
    if min_score is None:
        shortlist = tuple(item.name for item in scored[:k_eff])
    else:
        filtered = [item.name for item in scored[:k_eff] if item.score >= float(min_score)]
        shortlist = tuple(filtered) if filtered else (scored[0].name,)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PhasePrescreenResult(
        ranked=tuple(scored),
        shortlist=shortlist,
        consensus_lag_deg=consensus_lag,
        estimated_fwhm_deg=w_est,
        selected_features=bundle.prescreen_model.feature_names,
        tree_rules=tuple(bundle.prescreen_tree.export_rules()),
        elapsed_ms=elapsed_ms,
        data_category="unverified_prediction",
    )


def project_bragg_brentano_shift(
    zero_hat: float,
    disp_hat: float,
    effective_zero: float,
    two_theta: np.ndarray,
    *,
    zero_bound: float = 0.24,
    disp_bound: float = 0.28,
) -> tuple[float, float]:
    """Project (zero_deg, displacement_deg) inside Bragg-Brentano bounds preserving total shift."""
    cos_mid = float(
        math.cos(math.radians(0.25 * (float(two_theta[0]) + float(two_theta[-1]))))
    )
    total = float(effective_zero)
    d = float(np.clip(disp_hat, -disp_bound, disp_bound))
    z = float(np.clip(total - cos_mid * d, -zero_bound, zero_bound))
    d = float(np.clip((total - z) / max(cos_mid, 0.2), -disp_bound, disp_bound))
    z = float(np.clip(total - cos_mid * d, -zero_bound, zero_bound))
    return z, d


# Exact closed-form weights fitted via train_xrd_heuristic_models() strictly on the 4
# Training Structure Families (7 CIFs: NdNiO2, PrNiO2, SmNiO2, SrCuO2, SLCO, La2CuO4,
# alpha_Fe2O3) with seed=20260401, samples_per_family=28, max_features=6, 1-SE pruning.
# Zero held-out structures (La3Ni2O7, La3Ni2O7_I4mmm_prim, La4Ni3O10, EuAl4) were used.
_DEFAULT_PROFILE_SPEC: dict[str, dict[str, Any]] = {
    "zero_deg": {
        "feature_names": ("xcorr_zero_proxy", "xcorr_best_lag"),
        "mean_": (-0.04377955846058766, -0.024728730997786937),
        "scale_": (0.19378185343893614, 0.20986042428519594),
        "coef_": (0.09586452966814167, 0.07890119879075387),
        "intercept_": -0.0301093459,
        "alpha": 10.0,
        "cv_rmse": 0.0701768563,
        "cv_rmse_se": 0.0038927428,
        "null_rmse": 0.1888787221,
        "null_se": 0.0109391411,
    },
    "displacement_deg": {
        "feature_names": ("xcorr_disp_proxy", "peak_fwhm_low"),
        "mean_": (0.020890986370805664, 0.2714094033232774),
        "scale_": (0.11864712611381452, 0.13751912966983615),
        "coef_": (0.06677282970892116, -0.01888237719521518),
        "intercept_": 0.0071636062,
        "alpha": 0.001,
        "cv_rmse": 0.0694119053,
        "cv_rmse_se": 0.0077504718,
        "null_rmse": 0.0975490243,
        "null_se": 0.0029743078,
    },
    "fwhm_deg": {
        "feature_names": ("peak_fwhm_low",),
        "mean_": (0.2714094033232774,),
        "scale_": (0.13751912966983615,),
        "coef_": (0.1303253816023701,),
        "intercept_": 0.2590302884,
        "alpha": 0.001,
        "cv_rmse": 0.035036668,
        "cv_rmse_se": 0.0052197771,
        "null_rmse": 0.1354380217,
        "null_se": 0.0073083397,
    },
    "slope_deg": {
        "feature_names": ("peak_wing_core_ratio", "caglioti_tan_slope"),
        "mean_": (0.24188951148909696, 0.029142988743485126),
        "scale_": (0.0814961147260861, 0.23802683803590496),
        "coef_": (0.04985189399302282, 0.05509521761222659),
        "intercept_": 0.1069741331,
        "alpha": 10.0,
        "cv_rmse": 0.114992033,
        "cv_rmse_se": 0.0083416528,
        "null_rmse": 0.1354486281,
        "null_se": 0.0089184242,
    },
    "lorentz_fraction": {
        "feature_names": ("peak_wing_core_ratio", "peak_fw20_ratio"),
        "mean_": (0.24188951148909696, 1.6255900803015995),
        "scale_": (0.0814961147260861, 0.1131349583673955),
        "coef_": (0.1098854788996537, 0.08690822793349508),
        "intercept_": 0.5304725412,
        "alpha": 10.0,
        "cv_rmse": 0.2141291544,
        "cv_rmse_se": 0.0184144084,
        "null_rmse": 0.2734447259,
        "null_se": 0.0082926821,
    },
    "skew": {
        "feature_names": ("peak_asym_quarter",),
        "mean_": (0.01006395832289,),
        "scale_": (0.09007074669476653,),
        "coef_": (0.041590536073125205,),
        "intercept_": 0.0045638915,
        "alpha": 1.0,
        "cv_rmse": 0.0572388806,
        "cv_rmse_se": 0.0032278098,
        "null_rmse": 0.0698716262,
        "null_se": 0.0044251929,
    },
}

_DEFAULT_PRESCREEN_SPEC: dict[str, Any] = {
    "feature_names": ("xcorr_max",),
    "mean_": (0.3697982004342614,),
    "scale_": (0.33737626822082584,),
    "coef_": (0.31575997378263343,),
    "intercept_": 0.2,
    "alpha": 0.001,
    "cv_rmse": 0.2224676029,
    "cv_rmse_se": 0.0599968351,
    "null_rmse": 0.3932616849,
    "null_se": 0.0208532149,
    "tree_root": {
        "leaf": False,
        "feature_index": 0,
        "feature": "xcorr_max",
        "threshold": 0.728738361,
        "n": 490,
        "left": {"leaf": True, "value": "absent", "n": 366, "support": {"absent": 360, "present": 6}},
        "right": {"leaf": True, "value": "present", "n": 124, "support": {"absent": 32, "present": 92}},
    },
}

_CACHED_DEFAULT_MODELS: XRDHeuristicModels | None = None


def _build_default_models() -> XRDHeuristicModels:
    profile_models: dict[str, ClosedFormRidge] = {}
    profile_screenings: dict[str, FeatureScreeningResult] = {}
    for target, spec in _DEFAULT_PROFILE_SPEC.items():
        fnames = tuple(spec["feature_names"])
        mdl = ClosedFormRidge(
            feature_names=fnames,
            mean_=tuple(spec["mean_"]),
            scale_=tuple(spec["scale_"]),
            coef_=tuple(spec["coef_"]),
            intercept_=float(spec["intercept_"]),
            alpha=float(spec["alpha"]),
            target_name=target,
            data_category="unverified_prediction",
        )
        sel_idx = tuple(XRD_PROFILE_FEATURE_NAMES.index(f) for f in fnames)
        scr = FeatureScreeningResult(
            target_name=target,
            candidate_features=XRD_PROFILE_FEATURE_NAMES,
            selected_features=fnames,
            selected_indices=sel_idx,
            max_features=6,
            pruning_rule="1se",
            cv_rmse=float(spec["cv_rmse"]),
            cv_rmse_se=float(spec["cv_rmse_se"]),
            best_alpha=float(spec["alpha"]),
            cv_trace=(
                {
                    "step": 0,
                    "added_feature": None,
                    "selected_features": [],
                    "cv_rmse": float(spec["null_rmse"]),
                    "cv_rmse_se": float(spec["null_se"]),
                    "alpha": 0.001,
                },
                {
                    "step": len(fnames),
                    "added_feature": fnames[-1],
                    "selected_features": list(fnames),
                    "cv_rmse": float(spec["cv_rmse"]),
                    "cv_rmse_se": float(spec["cv_rmse_se"]),
                    "alpha": float(spec["alpha"]),
                },
            ),
            model_kind="ridge",
            model_payload=mdl.to_dict(),
            data_category="unverified_prediction",
        )
        profile_models[target] = mdl
        profile_screenings[target] = scr

    pspec = _DEFAULT_PRESCREEN_SPEC
    pfnames = tuple(pspec["feature_names"])
    pre_mdl = ClosedFormRidge(
        feature_names=pfnames,
        mean_=tuple(pspec["mean_"]),
        scale_=tuple(pspec["scale_"]),
        coef_=tuple(pspec["coef_"]),
        intercept_=float(pspec["intercept_"]),
        alpha=float(pspec["alpha"]),
        target_name="phase_presence_score",
        data_category="unverified_prediction",
    )
    pre_scr = FeatureScreeningResult(
        target_name="phase_presence_score",
        candidate_features=XRD_PRESCREEN_FEATURE_NAMES,
        selected_features=pfnames,
        selected_indices=tuple(XRD_PRESCREEN_FEATURE_NAMES.index(f) for f in pfnames),
        max_features=6,
        pruning_rule="1se",
        cv_rmse=float(pspec["cv_rmse"]),
        cv_rmse_se=float(pspec["cv_rmse_se"]),
        best_alpha=float(pspec["alpha"]),
        cv_trace=(
            {
                "step": 0,
                "added_feature": None,
                "selected_features": [],
                "cv_rmse": float(pspec["null_rmse"]),
                "cv_rmse_se": float(pspec["null_se"]),
                "alpha": 0.001,
            },
            {
                "step": len(pfnames),
                "added_feature": pfnames[-1],
                "selected_features": list(pfnames),
                "cv_rmse": float(pspec["cv_rmse"]),
                "cv_rmse_se": float(pspec["cv_rmse_se"]),
                "alpha": float(pspec["alpha"]),
            },
        ),
        model_kind="ridge",
        model_payload=pre_mdl.to_dict(),
        data_category="unverified_prediction",
    )
    pre_tree = ExplicitDecisionTree(
        feature_names=pfnames,
        mode="classification",
        max_depth=2,
        min_samples_leaf=12,
        root=dict(pspec["tree_root"]),
        classes_=("absent", "present"),
        target_name="phase_present",
        data_category="unverified_prediction",
    )
    train_structs = tuple(
        sorted(k for k, fam in XRD_STRUCTURE_FAMILIES.items() if fam in XRD_TRAIN_FAMILIES)
    )
    return XRDHeuristicModels(
        profile_models=profile_models,
        profile_screenings=profile_screenings,
        prescreen_model=pre_mdl,
        prescreen_screening=pre_scr,
        prescreen_tree=pre_tree,
        train_families=XRD_TRAIN_FAMILIES,
        train_structures=train_structs,
        data_category="unverified_prediction",
    )


def default_xrd_heuristic_models() -> XRDHeuristicModels:
    """Return the frozen default XRD heuristic models trained strictly on XRD_TRAIN_FAMILIES."""
    global _CACHED_DEFAULT_MODELS
    if _CACHED_DEFAULT_MODELS is None:
        _CACHED_DEFAULT_MODELS = _build_default_models()
    return _CACHED_DEFAULT_MODELS
