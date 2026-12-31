"""Explicit feature selection and closed-form heuristic initializers for RIXS magnon fits.

This module implements a zero-deep-learning, zero-gradient-descent spectral initializer
built on top of :mod:`mattercu.inference.heuristic_selector`. It extracts a bounded
pool of scale-invariant physical spectroscopy features from 1D magnetic RIXS scans,
classifies the spectral regime via a shallow explicit CART tree (``max_depth <= 3``),
and predicts initial spin-Hamiltonian or free-mode parameters via 1-SE pruned closed-form
ridge models.

Scientific guardrail
--------------------
Heuristic outputs are strictly initial seeds tagged ``data_category="unverified_prediction"``
and NEVER replace deterministic physical fitting (:func:`mattercu.inference.magnon_fit.fit_magnon_spectra`
or :func:`mattercu.rixs.scan.audit_fit._fit_joint_model`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import voigt_profile

from mattercu.constants import KB_MEV_PER_K, VALID_DATA_CATEGORIES, validate_data_category
from mattercu.inference.heuristic_selector import (
    ClosedFormRidge,
    ExplicitDecisionTree,
    FeatureScreeningResult,
    forward_select_and_prune,
)
from mattercu.spectroscopy.square_magnon import square_magnons

if TYPE_CHECKING:
    from mattercu.inference.magnon_fit import MagnonScan

__all__ = [
    "DATASET_FEATURE_NAMES",
    "MagnonHeuristicArtifact",
    "MagnonInitialGuess",
    "REGIME_FEATURE_NAMES",
    "SINGLE_SCAN_FEATURE_NAMES",
    "VALID_SPECTRAL_REGIMES",
    "estimate_magnon_initial_params",
    "extract_magnon_dataset_features",
    "extract_single_scan_features",
    "fit_magnon_heuristic_artifact",
    "get_default_magnon_artifact",
    "infer_subtracted_flag",
]

_FWHM_FACTOR: float = math.sqrt(8.0 * math.log(2.0))

VALID_SPECTRAL_REGIMES: tuple[str, ...] = (
    "underdamped_clean",
    "overdamped_broad",
    "elastic_contaminated",
)

# 12 strictly scale-invariant per-scan spectroscopy features (<= 16 cap).
SINGLE_SCAN_FEATURE_NAMES: tuple[str, ...] = (
    "peak_over_mu1",
    "sigma2_over_mu1",
    "voigt_gamma_over_mu1",
    "skewness_kappa3",
    "multiscale_shift_over_mu1",
    "obs_fwhm_over_mu1",
    "signal_area_fraction",
    "log_snr_proxy",
    "fwhm_over_mu1",
    "kbt_over_mu1",
    "log_elastic_inelastic_ratio",
    "is_subtracted",
)

# 16 strictly scale-invariant dataset-level spectroscopy + dispersion features (<= 16 cap).
DATASET_FEATURE_NAMES: tuple[str, ...] = (
    "peak_over_mu1",
    "sigma2_over_mu1",
    "voigt_gamma_over_mu1",
    "skewness_kappa3",
    "multiscale_shift_over_mu1",
    "signal_area_fraction",
    "log_snr_proxy",
    "zb_h0_hh_ratio",
    "lswt_j2_basis_ratio",
    "lswt_slope_ratio",
    "lswt_intercept_over_mu1",
    "low_q_excess_ratio",
    "fwhm_over_mu1",
    "kbt_over_mu1",
    "log_elastic_inelastic_ratio",
    "is_subtracted",
)

# Physical regime features for the shallow ExplicitDecisionTree (max_depth <= 3).
REGIME_FEATURE_NAMES: tuple[str, ...] = (
    "is_subtracted",
    "log_elastic_inelastic_ratio",
    "voigt_gamma_over_mu1",
    "sigma2_over_mu1",
    "peak_over_mu1",
    "skewness_kappa3",
    "signal_area_fraction",
    "fwhm_over_mu1",
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MagnonInitialGuess:
    """Structured heuristic initial-parameter estimate (never a final physics fit)."""

    model: str
    j1_mev: float | None
    j2_mev: float | None
    j2_over_j1: float | None
    gamma_mev: float
    gamma_per_scan_mev: tuple[float, ...]
    omega0_mev: tuple[float, ...]
    regime: str
    selected_features: dict[str, tuple[str, ...]]
    features: dict[str, float]
    anchors_mev: dict[str, float]
    inference_time_ms: float
    t_mev: float | None = None
    u_over_t: float | None = None
    data_category: str = "unverified_prediction"
    is_heuristic_only: bool = True

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.regime not in VALID_SPECTRAL_REGIMES:
            raise ValueError(f"Invalid spectral regime {self.regime!r}; expected one of {VALID_SPECTRAL_REGIMES}.")
        if not self.is_heuristic_only:
            raise ValueError("MagnonInitialGuess must keep is_heuristic_only=True.")

    def as_audit_dict(self) -> dict[str, float]:
        """Return initial parameter dictionary for `_fit_joint_model`."""
        return {
            "j1_mev": float(self.j1_mev if self.j1_mev is not None else 60.0),
            "j2_mev": float(self.j2_mev if self.j2_mev is not None else 0.0),
            "gamma_mev": float(self.gamma_mev),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["selected_features"] = {k: list(v) for k, v in self.selected_features.items()}
        payload["omega0_mev"] = list(self.omega0_mev)
        payload["gamma_per_scan_mev"] = list(self.gamma_per_scan_mev)
        return payload


@dataclass(frozen=True)
class MagnonHeuristicArtifact:
    """Frozen explicit ridge coefficients, pruned feature subsets, and shallow regime tree."""

    j1_model: ClosedFormRidge
    j2_ratio_model: ClosedFormRidge
    gamma_model: ClosedFormRidge
    free_omega0_model: ClosedFormRidge
    free_gamma_model: ClosedFormRidge
    regime_tree: ExplicitDecisionTree
    screening_summary: dict[str, dict[str, Any]]
    training_provenance: dict[str, Any]
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.regime_tree.max_depth > 3:
            raise ValueError("Regime tree max_depth must be <= 3.")
        for mod in (
            self.j1_model,
            self.j2_ratio_model,
            self.gamma_model,
            self.free_omega0_model,
            self.free_gamma_model,
        ):
            if len(mod.feature_names) > 6:
                raise ValueError(f"Pruned model {mod.target_name} exceeds 6-feature limit.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "j1_model": self.j1_model.to_dict(),
            "j2_ratio_model": self.j2_ratio_model.to_dict(),
            "gamma_model": self.gamma_model.to_dict(),
            "free_omega0_model": self.free_omega0_model.to_dict(),
            "free_gamma_model": self.free_gamma_model.to_dict(),
            "regime_tree": self.regime_tree.to_dict(),
            "regime_rules": self.regime_tree.export_rules(),
            "screening_summary": self.screening_summary,
            "training_provenance": self.training_provenance,
            "data_category": self.data_category,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MagnonHeuristicArtifact:
        return cls(
            j1_model=ClosedFormRidge.from_dict(dict(payload["j1_model"])),
            j2_ratio_model=ClosedFormRidge.from_dict(dict(payload["j2_ratio_model"])),
            gamma_model=ClosedFormRidge.from_dict(dict(payload["gamma_model"])),
            free_omega0_model=ClosedFormRidge.from_dict(dict(payload["free_omega0_model"])),
            free_gamma_model=ClosedFormRidge.from_dict(dict(payload["free_gamma_model"])),
            regime_tree=ExplicitDecisionTree.from_dict(dict(payload["regime_tree"])),
            screening_summary=dict(payload.get("screening_summary", {})),
            training_provenance=dict(payload.get("training_provenance", {})),
            data_category=str(payload.get("data_category", "unverified_prediction")),
        )


# ---------------------------------------------------------------------------
# Fast scale-invariant spectroscopy feature extraction (< 5 ms per dataset)
# ---------------------------------------------------------------------------


def _unwrap_scan(item: Any) -> MagnonScan:
    """Accept either a MagnonScan or a wrapper exposing `.scan` (e.g. LoadedSpectrum)."""
    return item.scan if hasattr(item, "scan") else item


def _fast_quantile(arr: np.ndarray, q: float) -> float:
    n = arr.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    pos = q * (n - 1)
    lo = int(pos)
    hi = lo + 1 if lo + 1 < n else lo
    if n <= 96:
        vals = sorted(arr.tolist())
        return float(vals[lo] + (pos - lo) * (vals[hi] - vals[lo]))
    if lo == hi:
        return float(np.partition(arr, lo)[lo])
    part = np.partition(arr, (lo, hi))
    return float(part[lo] + (pos - lo) * (part[hi] - part[lo]))


@lru_cache(maxsize=128)
def _gaussian_kernel(sigma_q: float) -> tuple[int, np.ndarray]:
    radius = max(1, int(math.ceil(3.0 * sigma_q)))
    t = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (t / sigma_q) ** 2)
    kernel /= float(kernel.sum())
    return radius, kernel


def _fast_gaussian_smooth(y: np.ndarray, sigma_bins: float) -> np.ndarray:
    n = y.size
    if sigma_bins <= 0.25 or n < 3:
        return y.copy()
    radius, kernel = _gaussian_kernel(round(sigma_bins, 2))
    padded = np.empty(n + 2 * radius, dtype=float)
    padded[:radius] = y[0]
    padded[radius : radius + n] = y
    padded[radius + n :] = y[-1]
    return np.correlate(padded, kernel, mode="valid")


def _infer_scan_subtracted(x: np.ndarray, yn: np.ndarray, res: float, dx_avg: float) -> tuple[bool, float]:
    ymax = float(yn.max())
    if ymax <= 1e-12:
        return True, 0.0
    p10 = _fast_quantile(yn, 0.10)
    floor_ratio = p10 / ymax
    near_zero = np.abs(x) <= max(0.35 * res, dx_avg)
    dip_zone = (x >= 0.40 * res) & (x <= 1.05 * res)
    zero_vote = False
    if near_zero.any():
        y0 = float(yn[near_zero].max())
        if dip_zone.any() and y0 > 0.35 * ymax and y0 > 1.25 * float(yn[dip_zone].min()):
            zero_vote = True
        elif x[0] >= -5.0 and yn[0] > 0.75 * ymax:
            zero_vote = True
    return (not (zero_vote or floor_ratio > 0.12)), floor_ratio


def infer_subtracted_flag(scans: Sequence[Any]) -> bool:
    """Scale-invariantly distinguish background/elastic-subtracted vs unsubtracted scans."""
    if not scans:
        return True
    votes = 0
    floors = np.empty(len(scans), dtype=float)
    for i, raw in enumerate(scans):
        s = _unwrap_scan(raw)
        x = np.asarray(s.loss_mev, dtype=float)
        y = np.asarray(s.intensity, dtype=float)
        scale = max(float(np.abs(y).max()), 1e-30)
        yn = y / scale
        res = max(float(s.resolution_fwhm_mev), 10.0)
        dx_avg = float(x[-1] - x[0]) / max(x.size - 1, 1) if x.size > 1 else 1.0
        is_sub, fr = _infer_scan_subtracted(x, yn, res, dx_avg)
        floors[i] = fr
        if not is_sub:
            votes += 1
    return not ((votes / len(scans)) >= 0.40 or _fast_quantile(floors, 0.5) > 0.12)


def _solve_small_nnls(
    design: np.ndarray,
    target: np.ndarray,
    n_nonneg: int,
    *,
    ridge_idx: int = -1,
    ridge_val: float = 0.0,
) -> np.ndarray:
    """Fast active-set NNLS for up to 3 nonnegative basis columns + unconstrained background."""
    p = design.shape[1]
    gram_full = design.T @ design
    rhs_full = design.T @ target
    if ridge_idx >= 0 and ridge_val > 0.0:
        gram_full[ridge_idx, ridge_idx] += ridge_val
    for d in range(p):
        gram_full[d, d] += 1e-10

    # Fast path 1: unconstrained solve (succeeds immediately when all constrained weights >= 0).
    try:
        c0 = np.linalg.solve(gram_full, rhs_full)
        if all(c0[i] >= 0.0 for i in range(n_nonneg)):
            return c0
        # Fast path 2: project out negative nonnegative entries and re-solve once.
        active = [i for i in range(n_nonneg) if c0[i] > 0.0] + list(range(n_nonneg, p))
        if active:
            c1 = np.linalg.solve(gram_full[active][:, active], rhs_full[active])
            n_act_nn = len(active) - (p - n_nonneg)
            if all(c1[i] >= -1e-10 for i in range(n_act_nn)):
                coef = np.zeros(p, dtype=float)
                for k, col in enumerate(active):
                    coef[col] = max(0.0, float(c1[k])) if k < n_act_nn else float(c1[k])
                # Verify KKT dual gradient on dropped columns: (A^T (y - A c))_j <= 0.
                grad = rhs_full - gram_full @ coef
                if all(grad[i] <= 1e-9 for i in range(n_nonneg) if coef[i] == 0.0):
                    return coef
    except np.linalg.LinAlgError:
        pass

    # Exact fallback across all 2^n_nonneg active sets (n_nonneg <= 3 => at most 8 tiny solves).
    best_coef = np.zeros(p, dtype=float)
    best_rss = float("inf")
    uncon = list(range(n_nonneg, p))
    for mask in range(1 << n_nonneg):
        nn_cols = [i for i in range(n_nonneg) if (mask >> i) & 1]
        cols = nn_cols + uncon
        if not cols:
            rss = float(np.dot(target, target))
            if rss < best_rss:
                best_rss = rss
                best_coef = np.zeros(p, dtype=float)
            continue
        try:
            c_sub = np.linalg.solve(gram_full[cols][:, cols], rhs_full[cols])
        except np.linalg.LinAlgError:
            continue
        if any(c_sub[i] < -1e-10 for i in range(len(nn_cols))):
            continue
        for i in range(len(nn_cols)):
            if c_sub[i] < 0.0:
                c_sub[i] = 0.0
        res = target - design[:, cols] @ c_sub
        rss = float(np.dot(res, res))
        if rss < best_rss:
            best_rss = rss
            coef = np.zeros(p, dtype=float)
            coef[cols] = c_sub
            best_coef = coef
    return best_coef


def _subbin_peak(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    idx = int(y.argmax())
    if 0 < idx < x.size - 1:
        x0, x1, x2 = float(x[idx - 1]), float(x[idx]), float(x[idx + 1])
        y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if abs(denom) > 1e-12:
            a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
            if a < -1e-15:
                xv = -b / (2.0 * a)
                if x0 <= xv <= x2:
                    return float(xv), idx
    return float(x[idx]), idx


def _obs_fwhm(x: np.ndarray, y: np.ndarray, pk_idx: int) -> float:
    xl = x.tolist()
    yl = y.tolist()
    n = len(xl)
    ymax = yl[pk_idx]
    if ymax <= 1e-12:
        return max((xl[-1] - xl[0]) * 0.25, 10.0)
    half = 0.5 * ymax
    x_l = xl[0]
    for j in range(pk_idx - 1, -1, -1):
        if yl[j] < half:
            dy = yl[j + 1] - yl[j]
            frac = (half - yl[j]) / dy if dy > 1e-15 else 0.5
            x_l = xl[j] + frac * (xl[j + 1] - xl[j])
            break
    x_r = xl[-1]
    for k in range(pk_idx + 1, n):
        if yl[k] < half:
            dy = yl[k - 1] - yl[k]
            frac = (yl[k - 1] - half) / dy if dy > 1e-15 else 0.5
            x_r = xl[k - 1] + frac * (xl[k] - xl[k - 1])
            break
    return max(x_r - x_l, (xl[1] - xl[0]) if n > 1 else 1.0)


def extract_single_scan_features(
    scan: Any,
    *,
    subtracted: bool | None = None,
    _precomputed: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract 12 strictly scale-invariant physical features and energy anchors from one RIXS scan."""
    s = _unwrap_scan(scan)
    if _precomputed is not None:
        x, yn, dx_avg = _precomputed
        n = x.size
    else:
        x = np.asarray(s.loss_mev, dtype=float)
        y = np.asarray(s.intensity, dtype=float)
        n = x.size
        if n < 3 or y.size != n or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Each scan requires >= 3 finite aligned energy/intensity points.")
        scale = max(float(np.abs(y).max()), 1e-30)
        yn = y / scale
        dx_avg = max(float(x[-1] - x[0]) / max(n - 1, 1), 1e-3)
    res_raw = max(float(s.resolution_fwhm_mev), 0.0)
    res = max(res_raw, 10.0)
    sigma_r = res_raw / _FWHM_FACTOR
    kbt = KB_MEV_PER_K * max(float(s.temperature_k), 0.0)

    if subtracted is None:
        is_sub, _ = _infer_scan_subtracted(x, yn, res, dx_avg)
    else:
        is_sub = bool(subtracted)

    # Degenerate flat/zero spectrum guard
    if float(yn.max() - yn.min()) <= 1e-12:
        mu1_fb = max(float(x[x > 0].mean()) if (x > 0).any() else 80.0, 20.0)
        feats_fb = {
            "peak_over_mu1": 1.0,
            "sigma2_over_mu1": 0.35,
            "voigt_gamma_over_mu1": 0.25,
            "skewness_kappa3": 0.0,
            "multiscale_shift_over_mu1": 0.0,
            "obs_fwhm_over_mu1": 0.70,
            "signal_area_fraction": 0.0,
            "log_snr_proxy": 0.0,
            "fwhm_over_mu1": min(res_raw / mu1_fb, 3.0),
            "kbt_over_mu1": min(kbt / mu1_fb, 1.5),
            "log_elastic_inelastic_ratio": 0.0,
            "is_subtracted": 1.0 if is_sub else 0.0,
        }
        return feats_fb, {"mu1_mev": mu1_fb, "peak_mev": mu1_fb, "sigma2_mev": 0.35 * mu1_fb, "signal_weight": 0.05}

    el_peak_proxy = 0.0
    if is_sub:
        y_strip = yn
        near_zero = np.abs(x) <= max(0.30 * res, dx_avg)
        dip_zone = (x >= 0.40 * res) & (x <= 1.05 * res)
        if near_zero.any() and dip_zone.any():
            el_peak_proxy = max(0.0, float(yn[near_zero].max()) - float(yn[dip_zone].min()))
        x_lo = max(8.0, 0.15 * res)
    else:
        x_span = max(float(x[-1] - x[0]), 1.0)
        xs = (x - float(x[0])) / x_span
        xs2 = xs * xs  # nonnegative convex quadratic basis -> never arches over magnon
        has_neg = int((x <= -0.15 * res).sum()) >= 4
        if sigma_r > 0.0:
            inv_sr = 1.0 / sigma_r
            v0 = np.exp(-0.5 * (x * inv_sr) ** 2)
            g_wing = max(4.0, 0.10 * res)
            v1 = voigt_profile(x, sigma_r, g_wing)
            v1 /= max(float(voigt_profile(0.0, sigma_r, g_wing)), 1e-30)
        else:
            v0 = np.exp(-0.5 * (x / max(dx_avg, 1.0)) ** 2)
            v1 = v0

        n_right = max(3, int(round(0.15 * n)))
        right_slice = np.arange(n - n_right, n)
        right_thr = _fast_quantile(yn[right_slice], 0.50)
        right_anchor = right_slice[yn[right_slice] <= right_thr + 1e-12]

        if has_neg:
            left_anchor = np.flatnonzero(x <= 0.05 * res)
            idx_anc = np.concatenate((left_anchor, right_anchor))
            w_anc = np.where(x[idx_anc] <= 0.05 * res, 1.0, 0.85)
            des_full = np.empty((n, 5), dtype=float)
            des_full[:, 0] = v0
            des_full[:, 1] = v1
            des_full[:, 2] = xs2
            des_full[:, 3] = 1.0
            des_full[:, 4] = xs
            coef = _solve_small_nnls(
                des_full[idx_anc] * w_anc[:, None],
                yn[idx_anc] * w_anc,
                n_nonneg=3,
                ridge_idx=2,
                ridge_val=1e-4,
            )
            bg_el = des_full @ coef
            el_peak_proxy = max(0.0, float(coef[0] + coef[1]))
            y_strip = yn - bg_el
        else:
            left_anchor = np.flatnonzero(x <= 0.45 * res)
            if left_anchor.size < 3:
                left_anchor = np.arange(min(4, n))
            idx_anc = np.concatenate((left_anchor, right_anchor))
            w_anc = np.where(x[idx_anc] <= 0.45 * res, 1.0, 0.85)
            des_full = np.empty((n, 5), dtype=float)
            des_full[:, 0] = v0
            des_full[:, 1] = v1
            des_full[:, 2] = xs2
            des_full[:, 3] = 1.0
            des_full[:, 4] = xs
            coef = _solve_small_nnls(
                des_full[idx_anc] * w_anc[:, None],
                yn[idx_anc] * w_anc,
                n_nonneg=3,
                ridge_idx=2,
                ridge_val=2e-3,
            )
            bg_el = des_full @ coef
            el_peak_proxy = max(0.0, float(coef[0] + coef[1]))
            y_strip = yn - bg_el

        x_lo = max(12.0, 0.45 * res)

    win = x >= x_lo
    if int(win.sum()) < 5:
        win = x > 0.0
    if int(win.sum()) < 5:
        win = np.ones(n, dtype=bool)
    xw = x[win]
    yw = y_strip[win]
    ynw = yn[win]

    nw = xw.size
    k_edge = max(2, nw // 8)
    xl = 0.5 * (float(xw[0]) + float(xw[k_edge - 1]))
    xr = 0.5 * (float(xw[-k_edge]) + float(xw[-1]))
    yl = _fast_quantile(yw[:k_edge], 0.20)
    yr = _fast_quantile(yw[-k_edge:], 0.20)
    if xr > xl:
        y_lin = yl + (yr - yl) * (xw - xl) / (xr - xl)
    else:
        y_lin = np.full(nw, min(yl, yr), dtype=float)
    y_detrend = np.maximum(yw - y_lin, 0.0)

    if is_sub:
        y_pos = np.maximum(yw, 0.0)
    else:
        max_yw = float(yw.max())
        if yr > max(0.0, yl) + 0.15 * max(max_yw, 1e-6):
            y_pos = y_detrend
        else:
            floor_est = max(0.0, min(yl, yr))
            if max_yw > 1e-12:
                floor_est = min(floor_est, 0.20 * max_yw)
            y_pos = np.maximum(yw - floor_est, 0.0)
        if float(y_pos.max()) <= 1e-10:
            y_pos = np.maximum(ynw - float(ynw.min()), 0.0)

    dxw = xw[1:] - xw[:-1]
    dx_w = max(float(xw[-1] - xw[0]) / max(nw - 1, 1), 1e-3)
    sig_fine = max(0.6, min(0.20 * res / dx_w, 3.2))
    sig_coarse = max(1.8, min(0.75 * res / dx_w, 10.0))
    y_fine = _fast_gaussian_smooth(y_pos, sig_fine)
    y_coarse = _fast_gaussian_smooth(y_pos, sig_coarse)

    # Guard against residual elastic wing spike near x_lo when strongly elastic
    if not is_sub and nw >= 8:
        pk_try, i_try = _subbin_peak(xw, y_fine)
        if (i_try <= 2 or pk_try <= 0.65 * res) and el_peak_proxy > 1.2 * max(float(y_fine.max()), 1e-9):
            win2 = x >= max(20.0, 0.78 * res)
            if int(win2.sum()) >= 5:
                xw = x[win2]
                yw = y_strip[win2]
                ynw = yn[win2]
                nw = xw.size
                dxw = xw[1:] - xw[:-1]
                k_edge = max(2, nw // 8)
                xl = 0.5 * (float(xw[0]) + float(xw[k_edge - 1]))
                xr = 0.5 * (float(xw[-k_edge]) + float(xw[-1]))
                yl = _fast_quantile(yw[:k_edge], 0.20)
                yr = _fast_quantile(yw[-k_edge:], 0.20)
                y_lin = yl + (yr - yl) * (xw - xl) / max(xr - xl, 1e-6)
                y_detrend = np.maximum(yw - y_lin, 0.0)
                max_yw = float(yw.max())
                if yr > max(0.0, yl) + 0.15 * max(max_yw, 1e-6):
                    y_pos = y_detrend
                else:
                    floor_est = min(max(0.0, min(yl, yr)), 0.20 * max(max_yw, 1e-12))
                    y_pos = np.maximum(yw - floor_est, 0.0)
                if float(y_pos.max()) <= 1e-10:
                    y_pos = np.maximum(ynw - float(ynw.min()), 0.0)
                y_fine = _fast_gaussian_smooth(y_pos, sig_fine)
                y_coarse = _fast_gaussian_smooth(y_pos, sig_coarse)

    peak_mev, pk_idx = _subbin_peak(xw, y_fine)
    coarse_peak_mev, _ = _subbin_peak(xw, y_coarse)
    peak_mev = max(peak_mev, 5.0)
    delta_ms = coarse_peak_mev - peak_mev
    fwhm_obs = _obs_fwhm(xw, y_fine, pk_idx)
    # Exact Olivero-Longbothum Voigt Lorentzian HWHM deconvolution proxy
    voigt_gamma = 0.5 * max(fwhm_obs - (res_raw * res_raw) / max(fwhm_obs, 1.0), 0.0)

    # Trapezoidal integration weights on possibly irregular energy grids
    bins = dxw * 0.5
    dw = np.empty(nw, dtype=float)
    dw[0] = bins[0]
    dw[-1] = bins[-1]
    if nw > 2:
        dw[1:-1] = bins[:-1] + bins[1:]

    yf_max = float(y_fine.max())
    hi_cut = peak_mev + max(3.5 * res, 2.8 * max(peak_mev, 30.0))
    act = (y_fine >= 0.08 * yf_max) & (xw <= hi_cut)
    if int(act.sum()) < 3:
        lo_i = max(0, pk_idx - 2)
        hi_i = min(nw, pk_idx + 3)
        act = np.zeros(nw, dtype=bool)
        act[lo_i:hi_i] = True
    wt = np.maximum(y_pos[act], 0.0) * dw[act]
    w_tot = float(wt.sum())
    if w_tot <= 1e-15:
        wt = np.maximum(y_fine[act], 0.0) * dw[act]
        w_tot = float(wt.sum())
    if w_tot <= 1e-15:
        wt = np.ones(int(act.sum()), dtype=float)
        w_tot = float(wt.size)
    p = wt / w_tot
    xa = xw[act]
    mu1 = max(float(np.dot(p, xa)), 5.0)
    diff = xa - mu1
    d2_mom = diff * diff
    var2 = max(float(np.dot(p, d2_mom)), 1.0)
    sigma2 = math.sqrt(var2)
    m3 = float(np.dot(p, d2_mom * diff))
    kappa3 = min(max(m3 / max(sigma2 * var2, 1e-6), -4.0), 4.0)

    raw_win = np.maximum(ynw - float(ynw.min()), 0.0)
    sig_area = float(np.dot(y_detrend, dw))
    raw_area = float(np.dot(raw_win, dw))
    sig_frac = min(max(sig_area / max(raw_area, 1e-12), 0.0), 1.0)

    if nw >= 5:
        d2 = ynw[2:] - 2.0 * ynw[1:-1] + ynw[:-2]
        med_d2 = _fast_quantile(d2, 0.5)
        mad = _fast_quantile(np.abs(d2 - med_d2), 0.5)
        noise_est = mad / (0.67448975 * math.sqrt(6.0))
    else:
        noise_est = 0.01 * max(yf_max, 1e-6)
    mag_h = max(yf_max, 1e-9)
    snr = min(mag_h / max(noise_est, 1e-3 * mag_h), 500.0)
    log_snr = math.log1p(snr)
    log_el_ratio = math.log1p(min(el_peak_proxy / max(mag_h, 1e-6), 200.0))

    inv_mu1 = 1.0 / mu1
    feats = {
        "peak_over_mu1": min(max(peak_mev * inv_mu1, 0.15), 1.6),
        "sigma2_over_mu1": min(max(sigma2 * inv_mu1, 0.02), 2.5),
        "voigt_gamma_over_mu1": min(max(voigt_gamma * inv_mu1, 0.0), 2.5),
        "skewness_kappa3": kappa3,
        "multiscale_shift_over_mu1": min(max(delta_ms * inv_mu1, -0.8), 1.2),
        "obs_fwhm_over_mu1": min(max(fwhm_obs * inv_mu1, 0.05), 4.0),
        "signal_area_fraction": sig_frac,
        "log_snr_proxy": log_snr,
        "fwhm_over_mu1": min(max(res_raw * inv_mu1, 0.0), 3.0),
        "kbt_over_mu1": min(max(kbt * inv_mu1, 0.0), 1.5),
        "log_elastic_inelastic_ratio": log_el_ratio,
        "is_subtracted": 1.0 if is_sub else 0.0,
    }
    anchors = {
        "mu1_mev": mu1,
        "peak_mev": peak_mev,
        "sigma2_mev": sigma2,
        "signal_weight": max(0.05, sig_frac * min(log_snr * 0.2, 1.0)),
    }
    return feats, anchors


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    n = values.size
    if n == 1:
        return float(values[0])
    if n <= 64:
        pairs = sorted(zip(values.tolist(), weights.tolist()), key=lambda pair: pair[0])
        total = 0.0
        for _, w in pairs:
            total += w if w > 1e-12 else 1e-12
        half = 0.5 * total
        acc = 0.0
        for v, w in pairs:
            acc += w if w > 1e-12 else 1e-12
            if acc >= half:
                return float(v)
        return float(pairs[-1][0])
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 1e-12)
    cdf = np.cumsum(w)
    return float(v[int(np.searchsorted(cdf, 0.5 * float(cdf[-1])))])


def extract_magnon_dataset_features(
    scans: Sequence[Any],
    *,
    zc: float = 1.0,
    subtracted: bool | None = None,
) -> tuple[dict[str, float], dict[str, float], list[tuple[dict[str, float], dict[str, float]]]]:
    """Extract 16 scale-invariant dataset features, physical energy anchors, and per-scan features."""
    if not scans:
        raise ValueError("Need at least one MagnonScan to extract spectroscopy features.")
    unwrapped = [_unwrap_scan(s) for s in scans]
    # Single-pass normalization shared by subtracted auto-detection and per-scan extraction.
    precomputed: list[tuple[np.ndarray, np.ndarray, float]] = []
    votes = 0
    floors = np.empty(len(unwrapped), dtype=float)
    for i, s in enumerate(unwrapped):
        x = np.asarray(s.loss_mev, dtype=float)
        y = np.asarray(s.intensity, dtype=float)
        n = x.size
        if n < 3 or y.size != n or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Each scan requires >= 3 finite aligned energy/intensity points.")
        scale = max(float(np.abs(y).max()), 1e-30)
        yn = y / scale
        dx_avg = max(float(x[-1] - x[0]) / max(n - 1, 1), 1e-3)
        precomputed.append((x, yn, dx_avg))
        if subtracted is None:
            is_s, fr = _infer_scan_subtracted(x, yn, max(float(s.resolution_fwhm_mev), 10.0), dx_avg)
            floors[i] = fr
            if not is_s:
                votes += 1
    if subtracted is None:
        is_sub = not ((votes / len(unwrapped)) >= 0.40 or _fast_quantile(floors, 0.5) > 0.12)
    else:
        is_sub = bool(subtracted)
    per_scan = [
        extract_single_scan_features(s, subtracted=is_sub, _precomputed=pc)
        for s, pc in zip(unwrapped, precomputed)
    ]

    q_hk = np.asarray([s.q_rlu[:2] for s in unwrapped], dtype=float)
    cx = np.cos((2.0 * math.pi) * q_hk[:, 0])
    cy = np.cos((2.0 * math.pi) * q_hk[:, 1])
    v1 = 0.5 * (cx + cy)
    v2 = cx * cy
    sin2 = np.maximum(1.0 - v1 * v1, 1e-6)
    u0 = (2.0 * float(zc)) * np.sqrt(sin2)
    g2 = (1.0 - v2) / sin2  # ~2 along (H,0), ~1 along (H,H)
    u2 = u0 * g2

    n_scans = len(per_scan)
    mu1_arr = np.fromiter((a["mu1_mev"] for _, a in per_scan), dtype=float, count=n_scans)
    pk_arr = np.fromiter((a["peak_mev"] for _, a in per_scan), dtype=float, count=n_scans)
    w_arr = np.fromiter((a["signal_weight"] for _, a in per_scan), dtype=float, count=n_scans)
    disp_w = w_arr * np.clip(u0 / max(float(u0.max()), 1e-6), 0.15, 1.0)

    denom_u0 = max(float(np.dot(disp_w * u0, u0)), 1e-9)
    slope_mu1 = max(float(np.dot(disp_w * u0, mu1_arr) / denom_u0), 5.0)
    med_mu1 = max(_weighted_median(mu1_arr, w_arr), 5.0)

    # Free-intercept weighted regression mu1 ~ alpha0 + alpha1 * u0
    w_sum = float(disp_w.sum())
    u0_bar = float(np.dot(disp_w, u0) / w_sum)
    m_bar = float(np.dot(disp_w, mu1_arr) / w_sum)
    du0 = u0 - u0_bar
    var_u0 = float(np.dot(disp_w * du0, du0))
    if var_u0 > 1e-6 * denom_u0:
        alpha1 = float(np.dot(disp_w * du0, mu1_arr - m_bar) / var_u0)
        alpha0 = m_bar - alpha1 * u0_bar
    else:
        alpha1 = slope_mu1
        alpha0 = 0.0
    lswt_slope_ratio = min(max(alpha1 / slope_mu1, -0.5), 2.5)
    lswt_intercept_over_mu1 = min(max(alpha0 / med_mu1, -1.5), 1.5)

    # Closed-form 2-basis LSWT regression [u0, -u2] @ [J1_lin, J2_lin] ~ mu1
    g00 = float(np.dot(disp_w * u0, u0))
    g01 = -float(np.dot(disp_w * u0, u2))
    g11 = float(np.dot(disp_w * u2, u2)) + max(0.02 * g00, 1e-6)
    r0 = float(np.dot(disp_w * u0, mu1_arr))
    r1 = -float(np.dot(disp_w * u2, mu1_arr))
    det = g00 * g11 - g01 * g01
    if abs(det) > 1e-12:
        j1_lin = (g11 * r0 - g01 * r1) / det
        j2_lin = (-g01 * r0 + g00 * r1) / det
    else:
        j1_lin, j2_lin = slope_mu1, 0.0
    j1_lin_safe = min(max(j1_lin, 0.35 * slope_mu1), 2.5 * slope_mu1)
    lswt_j2_basis_ratio = min(max(j2_lin / max(abs(j1_lin), 5.0), -0.75), 0.45)

    # (H,0) vs (H,H) zone-boundary proxy ratio
    h0_mask = g2 > 1.5
    hh_mask = ~h0_mask
    if h0_mask.any() and hh_mask.any():
        j1_h0 = _weighted_median(mu1_arr[h0_mask] / np.maximum(u0[h0_mask], 0.1), disp_w[h0_mask] * u0[h0_mask])
        j1_hh = _weighted_median(mu1_arr[hh_mask] / np.maximum(u0[hh_mask], 0.1), disp_w[hh_mask] * u0[hh_mask])
        zb_ratio = min(max(j1_h0 / max(j1_hh, 1.0), 0.35), 1.85)
    else:
        zb_ratio = 1.0

    # Low-q excess proxy
    low_mask = u0 < 0.72 * float(u0.max())
    if low_mask.any():
        excess = (mu1_arr[low_mask] - slope_mu1 * u0[low_mask]) / med_mu1
        low_q_excess = min(max(_weighted_median(excess, w_arr[low_mask]), -1.0), 1.5)
    else:
        low_q_excess = 0.0

    def _agg(key: str) -> float:
        vals = np.fromiter((f[key] for f, _ in per_scan), dtype=float, count=n_scans)
        return _weighted_median(vals, w_arr)

    feats = {
        "peak_over_mu1": _agg("peak_over_mu1"),
        "sigma2_over_mu1": _agg("sigma2_over_mu1"),
        "voigt_gamma_over_mu1": _agg("voigt_gamma_over_mu1"),
        "skewness_kappa3": _agg("skewness_kappa3"),
        "multiscale_shift_over_mu1": _agg("multiscale_shift_over_mu1"),
        "signal_area_fraction": _agg("signal_area_fraction"),
        "log_snr_proxy": _agg("log_snr_proxy"),
        "zb_h0_hh_ratio": zb_ratio,
        "lswt_j2_basis_ratio": lswt_j2_basis_ratio,
        "lswt_slope_ratio": lswt_slope_ratio,
        "lswt_intercept_over_mu1": lswt_intercept_over_mu1,
        "low_q_excess_ratio": low_q_excess,
        "fwhm_over_mu1": _agg("fwhm_over_mu1"),
        "kbt_over_mu1": _agg("kbt_over_mu1"),
        "log_elastic_inelastic_ratio": _agg("log_elastic_inelastic_ratio"),
        "is_subtracted": 1.0 if is_sub else 0.0,
    }
    anchors = {
        "lswt_template_slope_mev": slope_mu1,
        "lswt_j1_2basis_mev": j1_lin_safe,
        "median_mu1_mev": med_mu1,
        "median_peak_mev": _weighted_median(pk_arr, w_arr),
    }
    return feats, anchors, per_scan


# ---------------------------------------------------------------------------
# Grouped K-fold forward selection + 1-SE pruning + explicit CART training
# ---------------------------------------------------------------------------


def fit_magnon_heuristic_artifact(
    train_datasets: Sequence[Mapping[str, Any]],
    *,
    max_features: int = 6,
    n_splits: int = 5,
    pruning_rule: str = "1se",
    training_provenance: Mapping[str, Any] | None = None,
) -> tuple[MagnonHeuristicArtifact, dict[str, FeatureScreeningResult]]:
    """Fit all 5 pruned ridge initializers and the shallow regime tree strictly on training data.

    Each item in ``train_datasets`` must provide ``group``, ``scans``, ``zc``, ``subtracted``,
    ``j1_mev``, ``j2_over_j1``, ``gamma_mev``, ``poles_mev``, and ``regime``.
    """
    if len(train_datasets) < 10:
        raise ValueError("Need at least 10 synthetic training datasets for grouped CV selection.")

    x_ds: list[list[float]] = []
    y_j1: list[float] = []
    y_j2r: list[float] = []
    y_gam: list[float] = []
    y_reg: list[str] = []
    grp_ds: list[str] = []

    x_sc: list[list[float]] = []
    y_fw0: list[float] = []
    y_fg: list[float] = []
    grp_sc: list[str] = []

    for row in train_datasets:
        feats, anchors, per_scan = extract_magnon_dataset_features(
            row["scans"],
            zc=float(row["zc"]),
            subtracted=bool(row["subtracted"]),
        )
        gid = str(row["group"])
        x_ds.append([feats[k] for k in DATASET_FEATURE_NAMES])
        y_j1.append(math.log(float(row["j1_mev"]) / anchors["lswt_j1_2basis_mev"]))
        y_j2r.append(float(row["j2_over_j1"]))
        y_gam.append(math.log(float(row["gamma_mev"]) / anchors["median_mu1_mev"]))
        y_reg.append(str(row["regime"]))
        grp_ds.append(gid)

        for (sf, sa), w0 in zip(per_scan, row["poles_mev"]):
            x_sc.append([sf[k] for k in SINGLE_SCAN_FEATURE_NAMES])
            y_fw0.append(math.log(float(w0) / sa["mu1_mev"]))
            y_fg.append(math.log(float(row["gamma_mev"]) / sa["mu1_mev"]))
            grp_sc.append(gid)

    x_ds_arr = np.asarray(x_ds, dtype=float)
    x_sc_arr = np.asarray(x_sc, dtype=float)

    rule = "1se" if pruning_rule == "1se" else "min_cv"
    sc_j1, mod_j1 = forward_select_and_prune(
        x_ds_arr,
        np.asarray(y_j1, dtype=float),
        feature_names=DATASET_FEATURE_NAMES,
        groups=grp_ds,
        max_features=max_features,
        n_splits=n_splits,
        pruning_rule=rule,
        target_name="j1_mev",
        data_category="unverified_prediction",
    )
    sc_j2, mod_j2 = forward_select_and_prune(
        x_ds_arr,
        np.asarray(y_j2r, dtype=float),
        feature_names=DATASET_FEATURE_NAMES,
        groups=grp_ds,
        max_features=max_features,
        n_splits=n_splits,
        pruning_rule=rule,
        target_name="j2_over_j1",
        data_category="unverified_prediction",
    )
    sc_gam, mod_gam = forward_select_and_prune(
        x_ds_arr,
        np.asarray(y_gam, dtype=float),
        feature_names=DATASET_FEATURE_NAMES,
        groups=grp_ds,
        max_features=max_features,
        n_splits=n_splits,
        pruning_rule=rule,
        target_name="gamma_mev",
        data_category="unverified_prediction",
    )
    sc_fw0, mod_fw0 = forward_select_and_prune(
        x_sc_arr,
        np.asarray(y_fw0, dtype=float),
        feature_names=SINGLE_SCAN_FEATURE_NAMES,
        groups=grp_sc,
        max_features=max_features,
        n_splits=n_splits,
        pruning_rule=rule,
        target_name="free_omega0_mev",
        data_category="unverified_prediction",
    )
    sc_fg, mod_fg = forward_select_and_prune(
        x_sc_arr,
        np.asarray(y_fg, dtype=float),
        feature_names=SINGLE_SCAN_FEATURE_NAMES,
        groups=grp_sc,
        max_features=max_features,
        n_splits=n_splits,
        pruning_rule=rule,
        target_name="free_gamma_mev",
        data_category="unverified_prediction",
    )

    reg_idx = [DATASET_FEATURE_NAMES.index(k) for k in REGIME_FEATURE_NAMES]
    regime_tree = ExplicitDecisionTree.fit(
        x_ds_arr[:, reg_idx],
        y_reg,
        feature_names=REGIME_FEATURE_NAMES,
        mode="classification",
        max_depth=3,
        min_samples_leaf=4,
        target_name="regime",
        data_category="unverified_prediction",
    )

    screenings = {
        "j1_mev": sc_j1,
        "j2_over_j1": sc_j2,
        "gamma_mev": sc_gam,
        "free_omega0_mev": sc_fw0,
        "free_gamma_mev": sc_fg,
    }
    screening_summary = {
        key: {
            "candidate_count": len(res.candidate_features),
            "selected_features": list(res.selected_features),
            "pruning_rule": res.pruning_rule,
            "cv_rmse": round(res.cv_rmse, 6),
            "cv_rmse_se": round(res.cv_rmse_se, 6),
            "best_alpha": res.best_alpha,
        }
        for key, res in screenings.items()
    }
    prov = dict(training_provenance or {})
    prov.setdefault("data_category", "synthetic")
    validate_data_category(str(prov["data_category"]))
    prov["n_train_datasets"] = len(train_datasets)
    prov["n_train_scans"] = len(x_sc)
    prov["n_train_groups"] = len(set(grp_ds))

    artifact = MagnonHeuristicArtifact(
        j1_model=mod_j1,
        j2_ratio_model=mod_j2,
        gamma_model=mod_gam,
        free_omega0_model=mod_fw0,
        free_gamma_model=mod_fg,
        regime_tree=regime_tree,
        screening_summary=screening_summary,
        training_provenance=prov,
        data_category="unverified_prediction",
    )
    return artifact, screenings


# ---------------------------------------------------------------------------
# Frozen deterministic heuristic artifact (trained strictly on synthetic Group A)
# ---------------------------------------------------------------------------

_FROZEN_ARTIFACT_PAYLOAD: dict[str, Any] = {
    "j1_model": {
        "feature_names": ["lswt_intercept_over_mu1"],
        "mean_": [0.09567269962429334],
        "scale_": [0.4695451922452877],
        "coef_": [-0.11326492464583376],
        "intercept_": -0.02795263644296472,
        "alpha": 10.0,
        "target_name": "j1_mev",
        "data_category": "unverified_prediction",
    },
    "j2_ratio_model": {
        "feature_names": ["zb_h0_hh_ratio"],
        "mean_": [1.076832205201563],
        "scale_": [0.16736602062232078],
        "coef_": [-0.1563212432565364],
        "intercept_": -0.1235859714564517,
        "alpha": 0.001,
        "target_name": "j2_over_j1",
        "data_category": "unverified_prediction",
    },
    "gamma_model": {
        "feature_names": [
            "peak_over_mu1",
            "voigt_gamma_over_mu1",
            "log_elastic_inelastic_ratio",
            "lswt_intercept_over_mu1",
            "lswt_slope_ratio",
        ],
        "mean_": [
            0.8000378405804653,
            0.40885576463280826,
            0.9289173699862914,
            0.09567269962429334,
            0.9115294290687064,
        ],
        "scale_": [
            0.14250011573096438,
            0.18051949443672094,
            1.1299735113583584,
            0.4695451922452877,
            0.4440936236365404,
        ],
        "coef_": [
            -0.2440270008590666,
            0.4604263093790261,
            0.20169424551027157,
            1.34242474881734,
            1.1849070754987425,
        ],
        "intercept_": -0.5271450701222674,
        "alpha": 0.01,
        "target_name": "gamma_mev",
        "data_category": "unverified_prediction",
    },
    "free_omega0_model": {
        "feature_names": ["voigt_gamma_over_mu1"],
        "mean_": [0.386987137835082],
        "scale_": [0.19246591366361557],
        "coef_": [0.14808860949595481],
        "intercept_": -0.054489127183509845,
        "alpha": 100.0,
        "target_name": "free_omega0_mev",
        "data_category": "unverified_prediction",
    },
    "free_gamma_model": {
        "feature_names": [
            "peak_over_mu1",
            "voigt_gamma_over_mu1",
            "log_elastic_inelastic_ratio",
        ],
        "mean_": [0.7732014669809396, 0.386987137835082, 0.985701071120909],
        "scale_": [0.19195402306358575, 0.19246591366361557, 1.2258268569647754],
        "coef_": [-0.39383376161508576, 0.33227004226375595, 0.22143064509180438],
        "intercept_": -0.4704051813243368,
        "alpha": 1.0,
        "target_name": "free_gamma_mev",
        "data_category": "unverified_prediction",
    },
    "regime_tree": {
        "feature_names": [
            "is_subtracted",
            "log_elastic_inelastic_ratio",
            "voigt_gamma_over_mu1",
            "sigma2_over_mu1",
            "peak_over_mu1",
            "skewness_kappa3",
            "signal_area_fraction",
            "fwhm_over_mu1",
        ],
        "mode": "classification",
        "max_depth": 3,
        "min_samples_leaf": 4,
        "root": {
            "leaf": False,
            "feature_index": 1,
            "feature": "log_elastic_inelastic_ratio",
            "threshold": 1.2597323247523198,
            "n": 90,
            "left": {
                "leaf": False,
                "feature_index": 4,
                "feature": "peak_over_mu1",
                "threshold": 0.8146769805583188,
                "n": 59,
                "left": {
                    "leaf": True,
                    "value": "overdamped_broad",
                    "n": 32,
                    "support": {"overdamped_broad": 31, "underdamped_clean": 1},
                },
                "right": {
                    "leaf": False,
                    "feature_index": 2,
                    "feature": "voigt_gamma_over_mu1",
                    "threshold": 0.4481128216965597,
                    "n": 27,
                    "left": {
                        "leaf": True,
                        "value": "underdamped_clean",
                        "n": 23,
                        "support": {"underdamped_clean": 23},
                    },
                    "right": {
                        "leaf": True,
                        "value": "overdamped_broad",
                        "n": 4,
                        "support": {"overdamped_broad": 3, "underdamped_clean": 1},
                    },
                },
            },
            "right": {
                "leaf": True,
                "value": "elastic_contaminated",
                "n": 31,
                "support": {"elastic_contaminated": 31},
            },
        },
        "classes_": ["elastic_contaminated", "overdamped_broad", "underdamped_clean"],
        "target_name": "regime",
        "data_category": "unverified_prediction",
    },
    "screening_summary": {
        "j1_mev": {
            "candidate_count": 16,
            "selected_features": ["lswt_intercept_over_mu1"],
            "pruning_rule": "1se",
            "cv_rmse": 0.163685,
            "cv_rmse_se": 0.01781,
            "best_alpha": 10.0,
        },
        "j2_over_j1": {
            "candidate_count": 16,
            "selected_features": ["zb_h0_hh_ratio"],
            "pruning_rule": "1se",
            "cv_rmse": 0.166401,
            "cv_rmse_se": 0.050004,
            "best_alpha": 0.001,
        },
        "gamma_mev": {
            "candidate_count": 16,
            "selected_features": [
                "peak_over_mu1",
                "voigt_gamma_over_mu1",
                "log_elastic_inelastic_ratio",
                "lswt_intercept_over_mu1",
                "lswt_slope_ratio",
            ],
            "pruning_rule": "1se",
            "cv_rmse": 0.239574,
            "cv_rmse_se": 0.028984,
            "best_alpha": 0.01,
        },
        "free_omega0_mev": {
            "candidate_count": 12,
            "selected_features": ["voigt_gamma_over_mu1"],
            "pruning_rule": "1se",
            "cv_rmse": 0.253372,
            "cv_rmse_se": 0.067911,
            "best_alpha": 100.0,
        },
        "free_gamma_mev": {
            "candidate_count": 12,
            "selected_features": [
                "peak_over_mu1",
                "voigt_gamma_over_mu1",
                "log_elastic_inelastic_ratio",
            ],
            "pruning_rule": "1se",
            "cv_rmse": 0.34519,
            "cv_rmse_se": 0.058532,
            "best_alpha": 1.0,
        },
    },
    "training_provenance": {
        "data_category": "synthetic",
        "seed_group": "A",
        "seed": 20260101,
        "j1_range_mev": [25.0, 160.0],
        "j2_over_j1_range": [-0.55, 0.35],
        "gamma_over_omega0_range": [0.15, 1.3],
        "n_train_datasets": 90,
        "n_train_scans": 625,
        "n_train_groups": 15,
    },
    "data_category": "unverified_prediction",
}


@lru_cache(maxsize=1)
def get_default_magnon_artifact() -> MagnonHeuristicArtifact:
    """Return the frozen, deterministic Track A1 magnon heuristic artifact."""
    if not _FROZEN_ARTIFACT_PAYLOAD:
        raise RuntimeError("Frozen magnon heuristic artifact payload has not been populated.")
    return MagnonHeuristicArtifact.from_dict(_FROZEN_ARTIFACT_PAYLOAD)


# ---------------------------------------------------------------------------
# Public inference entry point (< 5 ms per dataset)
# ---------------------------------------------------------------------------


def _map_j1j2_to_hubbard(
    j1_mev: float,
    j2_mev: float,
    hopping_ratios: tuple[float, float],
) -> tuple[float, float]:
    """Map rough (J1, J2) seed into a valid Néel-stable Hubbard (t_mev, U/t) seed."""
    tp, tpp = float(hopping_ratios[0]), float(hopping_ratios[1])
    stiffness = 1.0 - 2.0 * tp * tp - 4.0 * tpp * tpp
    min_u_over_t = max(5.5, math.sqrt(12.0 / max(stiffness, 1e-6)) * 1.08)
    # Typical cuprate/nickelate moderate-strong coupling prior U/t ~ 8.0, gently adjusted by J2/J1.
    ratio = j2_mev / max(j1_mev, 1.0)
    u_over_t = min(max(8.0 + 3.0 * ratio, min_u_over_t), 14.0)
    # J1 ~ 4 t / (U/t) -> t ~ J1 * (U/t) / 4
    t_mev = min(max(0.25 * j1_mev * u_over_t, 50.0), 600.0)
    return float(t_mev), float(u_over_t)


def estimate_magnon_initial_params(
    scans: Sequence[Any],
    *,
    model: str = "j1j2",
    zc: float | None = None,
    subtracted: bool | None = None,
    hopping_ratios: tuple[float, float] = (-0.4, 0.2),
    artifact: MagnonHeuristicArtifact | None = None,
) -> MagnonInitialGuess:
    """Estimate initial RIXS magnon fit parameters in < 5 ms using frozen closed-form rules.

    Parameters
    ----------
    scans:
        Sequence of :class:`~mattercu.inference.magnon_fit.MagnonScan` (or wrappers with `.scan`).
    model:
        Target fit family: ``"j1j2"``, ``"free"``, or ``"hubbard"``.
    zc:
        Quantum renormalization factor for ``"j1j2"`` (defaults to ``1.0`` when ``None``).
    subtracted:
        Explicit flag for background/elastic-subtracted spectra; auto-inferred when ``None``.
    hopping_ratios:
        ``(t'/t, t''/t)`` ratios used only to derive a valid initial ``(t, U/t)`` for ``"hubbard"``.
    artifact:
        Optional custom :class:`MagnonHeuristicArtifact`; defaults to the frozen embedded artifact.

    Returns
    -------
    MagnonInitialGuess
        Structured heuristic seed tagged ``data_category="unverified_prediction"``.
        Always refine with deterministic fitting (:func:`fit_magnon_spectra` or
        :func:`_fit_joint_model`) to obtain final physics parameters.
    """
    if model not in ("j1j2", "free", "hubbard"):
        raise ValueError(f"Unsupported model {model!r}; expected 'j1j2', 'free', or 'hubbard'.")
    if not scans:
        raise ValueError("Need at least one scan to estimate initial magnon parameters.")
    if zc is not None and (not math.isfinite(zc) or zc <= 0.0):
        raise ValueError("zc must be finite and positive when provided.")

    t0 = time.perf_counter()
    art = get_default_magnon_artifact() if artifact is None else artifact
    eff_zc = 1.0 if zc is None else float(zc)

    unwrapped = [_unwrap_scan(s) for s in scans]
    feats, anchors, per_scan = extract_magnon_dataset_features(
        unwrapped,
        zc=eff_zc,
        subtracted=subtracted,
    )

    # Regime classification via shallow explicit decision tree (max_depth <= 3)
    reg_vec = np.fromiter((feats[k] for k in art.regime_tree.feature_names), dtype=float, count=len(art.regime_tree.feature_names))
    regime = str(art.regime_tree.predict(reg_vec))

    # Per-scan free-mode predictions (single batched ClosedFormRidge matrix multiply)
    n_scans = len(per_scan)
    fw_cols = art.free_omega0_model.feature_names
    fg_cols = art.free_gamma_model.feature_names
    x_fw = np.array([[sf[k] for k in fw_cols] for sf, _ in per_scan], dtype=float)
    x_fg = np.array([[sf[k] for k in fg_cols] for sf, _ in per_scan], dtype=float)
    log_w0_arr = np.clip(np.asarray(art.free_omega0_model.predict(x_fw), dtype=float), -1.6, 1.6)
    log_fg_arr = np.clip(np.asarray(art.free_gamma_model.predict(x_fg), dtype=float), -2.5, 1.8)
    mu1_vec = np.fromiter((sa["mu1_mev"] for _, sa in per_scan), dtype=float, count=n_scans)
    free_omega0 = np.clip(mu1_vec * np.exp(log_w0_arr), 8.0, 450.0).tolist()
    free_gamma = np.clip(mu1_vec * np.exp(log_fg_arr), 3.0, 260.0).tolist()

    # Dataset-level exchange predictions
    q_hk = np.asarray([s.q_rlu[:2] for s in unwrapped], dtype=float)
    n_unique_q = len({(round(float(r[0]), 6), round(float(r[1]), 6)) for r in q_hk})

    j1_hat: float | None = None
    j2_hat: float | None = None
    r_hat: float | None = None
    t_hat: float | None = None
    u_over_t_hat: float | None = None

    if model in ("j1j2", "hubbard") or n_unique_q >= 2:
        log_j1_corr = float(art.j1_model.predict_mapping(feats))
        j1_hat = float(min(max(anchors["lswt_j1_2basis_mev"] * math.exp(min(max(log_j1_corr, -1.4), 1.4)), 5.0), 450.0))
        r_raw = float(art.j2_ratio_model.predict_mapping(feats))
        r_hat = float(min(max(r_raw, -0.80), 0.44))
        j2_hat = float(j1_hat * r_hat)

    log_g_corr = float(art.gamma_model.predict_mapping(feats))
    gamma_ds = float(min(max(anchors["median_mu1_mev"] * math.exp(min(max(log_g_corr, -2.5), 1.8)), 3.0), 260.0))

    if model == "free":
        omega0_out = tuple(free_omega0)
        gamma_out = float(np.median(free_gamma))
        selected_feats = {
            "omega0_mev": art.free_omega0_model.feature_names,
            "gamma_mev": art.free_gamma_model.feature_names,
            "regime": art.regime_tree.feature_names,
        }
    elif model == "j1j2":
        assert j1_hat is not None and j2_hat is not None
        poles = square_magnons(q_hk, j1_hat, j2_hat, zc=eff_zc).omega0_mev
        omega0_out = tuple(float(max(v, 5.0)) for v in poles)
        gamma_out = gamma_ds
        selected_feats = {
            "j1_mev": art.j1_model.feature_names,
            "j2_over_j1": art.j2_ratio_model.feature_names,
            "gamma_mev": art.gamma_model.feature_names,
            "regime": art.regime_tree.feature_names,
        }
    else:
        assert j1_hat is not None and j2_hat is not None
        t_hat, u_over_t_hat = _map_j1j2_to_hubbard(j1_hat, j2_hat, hopping_ratios)
        poles = square_magnons(q_hk, j1_hat, j2_hat, zc=eff_zc).omega0_mev
        omega0_out = tuple(float(max(v, 5.0)) for v in poles)
        gamma_out = gamma_ds
        selected_feats = {
            "j1_mev": art.j1_model.feature_names,
            "j2_over_j1": art.j2_ratio_model.feature_names,
            "gamma_mev": art.gamma_model.feature_names,
            "regime": art.regime_tree.feature_names,
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert "unverified_prediction" in VALID_DATA_CATEGORIES
    return MagnonInitialGuess(
        model=model,
        j1_mev=j1_hat,
        j2_mev=j2_hat,
        j2_over_j1=r_hat,
        gamma_mev=gamma_out,
        gamma_per_scan_mev=tuple(free_gamma),
        omega0_mev=omega0_out,
        regime=regime,
        selected_features=selected_feats,
        features=feats,
        anchors_mev=anchors,
        inference_time_ms=elapsed_ms,
        t_mev=t_hat,
        u_over_t=u_over_t_hat,
        data_category="unverified_prediction",
        is_heuristic_only=True,
    )
