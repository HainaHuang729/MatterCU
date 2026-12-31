"""Offline precision estimates from equal-live-time signal and matched control frames.

This is a conditional counting model. The control must represent the same background
on the same exposure and monitor scale. Detector gain, elastic calibration, drift
and control mismatch cannot be inferred from one pair.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.signal import fftconvolve
from mattercu.constants import KB_MEV_PER_K

# Resolution-broadened DHO lookup grid. Poles, damping, energy and widths in meV.
_E = np.arange(0.0, 501.0)
_W = np.arange(40.0, 181.0, 5.0)
_G = np.arange(25.0, 206.0, 5.0)


@lru_cache(maxsize=3)
def _bank(resolution, temperature):
    if not np.isfinite([resolution, temperature]).all() or not (
        25 <= resolution <= 100 and 0 <= temperature <= 400
    ):
        raise ValueError("Require 25–100 meV FWHM and 0–400 K for the nickelate counting model.")
    x = np.arange(-400.0, 900.01, 0.5)
    sigma = resolution / np.sqrt(8 * np.log(2))
    n = int(np.ceil(8 * sigma / 0.5))
    kernel = np.exp(-0.5 * (np.arange(-n, n + 1) * 0.5 / sigma) ** 2)
    kernel /= kernel.sum()
    kbt = temperature * KB_MEV_PER_K
    b = np.maximum(x, 0.0)
    if kbt > 0:
        b = np.divide(np.abs(x), -np.expm1(-np.abs(x) / kbt), out=np.full_like(x, kbt), where=x != 0)
        b *= np.exp(np.minimum(x, 0.0) / kbt)
    g = _G[:, None]
    values = []
    for w in _W:
        s = 2 * g * b / ((x * x - w * w) ** 2 + (2 * g * x) ** 2)
        v = fftconvolve(s, kernel[None, :], mode="same", axes=1)[:, 800:1801:2]
        values.append(v / v.max(axis=1, keepdims=True))
    curves = np.asarray(values)
    mid = curves.argmax(axis=-1)

    def at(i):
        return np.take_along_axis(curves, i[..., None], axis=2)[..., 0]

    a, b, c = at(mid - 1), at(mid), at(mid + 1)
    peaks = mid + 0.5 * (a - c) / (a - 2 * b + c)
    curves.setflags(write=False)
    peaks.setflags(write=False)
    return curves, peaks


@dataclass(frozen=True)
class PairFit:
    """Arrays have a leading scan dimension. SEs are local counting errors."""

    pole_mev: np.ndarray
    gamma_mev: np.ndarray
    peak_mev: np.ndarray
    peak_se_mev: np.ndarray
    shape_se: np.ndarray
    reduced_chi2: np.ndarray
    valid: np.ndarray

    def shape(self, resolution_mev, temperature_k, loss_mev):
        """Predict the nonnegative magnetic DHO shape at specified energy loss."""
        return magnetic_shapes(self.pole_mev, self.gamma_mev, resolution_mev, temperature_k, loss_mev)


def _interp(values, w, g):
    # Bilinear interpolation and partial derivatives with respect to w and gamma.
    u = (w - _W[0]) / 5
    v = (g - _G[0]) / 5
    i = np.minimum(u.astype(int), _W.size - 2)
    j = np.minimum(v.astype(int), _G.size - 2)
    a, b, c, d = values[i, j], values[i + 1, j], values[i, j + 1], values[i + 1, j + 1]
    r, s = u - i, v - j
    if a.ndim == 2:
        r, s = r[:, None], s[:, None]
    lo, hi = a + r * (b - a), c + r * (d - c)
    return lo + s * (hi - lo), ((1 - s) * (b - a) + s * (d - c)) / 5, (hi - lo) / 5


def _on_axis(bank, x):
    x = np.asarray(x, float)
    if (
        x.ndim != 1
        or x.size < 2
        or not np.isfinite(x).all()
        or x[0] < 0
        or x[-1] > 500
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("Use ascending energy bins within 0–500 meV.")
    i = np.minimum(x.astype(int), len(_E) - 2)
    f = x - i
    return bank[..., i] * (1 - f) + bank[..., i + 1] * f


def magnetic_shapes(pole_mev, gamma_mev, resolution_mev, temperature_k, loss_mev):
    w, g = np.broadcast_arrays(np.atleast_1d(pole_mev).astype(float), np.atleast_1d(gamma_mev).astype(float))
    if w.ndim != 1 or not np.isfinite([w, g]).all() or np.any((w < 40) | (w > 180) | (g < 25) | (g > 205)):
        raise ValueError("Outside the calibrated DHO grid.")
    curves = _on_axis(_bank(float(resolution_mev), float(temperature_k))[0], loss_mev)
    value, _, _ = _interp(curves, w, g)
    return value / np.maximum(value.max(axis=1, keepdims=True), 1e-20)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def fit_count_pairs(loss_mev, counts, control_counts, *, resolution_mev, temperature_k):
    """Fit cumulative, independent Poisson pairs. Each bin is an integer count.

    Both channels must have the same live exposure, scale, bin width and detector
    response. Use raw counts on the same calibrated grid with no extra division.
    A batched fit uses profile amplitudes, followed by local Gauss-Newton updates.
    """
    x = np.asarray(loss_mev, float)
    a, b = np.atleast_2d(np.asarray(counts, float)), np.atleast_2d(np.asarray(control_counts, float))
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not len(a)
        or a.shape[1:] != x.shape
        or x.size < 16
        or not np.isfinite([a, b]).all()
        or np.any(a < 0)
        or np.any(b < 0)
        or np.any(a != np.floor(a))
        or np.any(b != np.floor(b))
        or max(a.max(), b.max()) > 2**52
    ):
        raise ValueError("Use aligned nonnegative integer foreground and matched control counts.")
    bank, peaks = _bank(float(resolution_mev), float(temperature_k))
    templates = _on_axis(bank, x)
    if x[0] > 25 or x[-1] < 280 or np.max(np.diff(x)) > 25:
        raise ValueError("Require a resolved spectrum starting near zero and extending beyond 280 meV.")
    y = a - b
    # Local smoothing of Poisson variance limits instability in sparse bins.
    v = a + b
    vs = np.pad(v, ((0, 0), (1, 1)), mode="edge")
    wt = 1.0 / np.maximum(1.0, 0.25 * (vs[:, :-2] + 2 * v + vs[:, 2:]))
    init = templates[::3, ::3].reshape(-1, len(x))
    score = ((y * wt) @ init.T) / np.sqrt(wt @ (init * init).T)
    im = score.argmax(axis=1)
    n = len(_G[::3])
    w, g = _W[::3][im // n], _G[::3][im % n]
    for step in range(6):
        s, dw, dg = _interp(templates, w, g)
        f = wt * s
        ss = _dot(f, s)
        amp = np.maximum(_dot(f, y) / ss, 1.0e-8)
        resid = y - amp[:, None] * s
        # Eliminate the amplitude direction before computing the 2x2 Fisher matrix.
        u = (dw - s * (_dot(f, dw) / ss)[:, None]) * amp[:, None]
        t = (dg - s * (_dot(f, dg) / ss)[:, None]) * amp[:, None]
        uu, ut, tt = _dot(u * wt, u), _dot(u * wt, t), _dot(t * wt, t)
        det = uu * tt - ut * ut
        inv = 1.0 / np.maximum(det, 1.0e-25)
        uw, tg = _dot(u * wt, resid), _dot(t * wt, resid)
        dx, dy = (tt * uw - ut * tg) * inv, (uu * tg - ut * uw) * inv
        if step != 5:
            w = np.clip(w + np.clip(dx, -12.0, 12.0), _W[0], _W[-1])
            g = np.clip(g + np.clip(dy, -20.0, 20.0), _G[0], _G[-1])
    chi = _dot(resid * wt, resid) / (len(x) - 3)
    scale = inv * np.maximum(1.0, chi)

    def variance(d1, d2, expand=False):
        v1, v2, v3 = tt * scale, ut * scale, uu * scale
        if expand:
            v1, v2, v3 = [v[:, None] for v in (v1, v2, v3)]
        return np.maximum(v1 * d1**2 + v3 * d2**2 - 2 * v2 * d1 * d2, 0.0)

    pk, pw, pg = _interp(peaks, w, g)
    peak_se = np.sqrt(variance(pw, pg))
    j = s.argmax(axis=1)
    ix = (np.arange(len(w)), j)
    mx = s[ix][:, None]
    ds1 = (dw - s / mx * dw[ix][:, None]) / mx
    ds2 = (dg - s / mx * dg[ix][:, None]) / mx
    shape_se = np.sqrt(np.mean(variance(ds1, ds2, True), axis=1))
    valid = (
        (w > 41)
        & (w < 179)
        & (g > 26)
        & (g < 204)
        & (det > 1.0e-21)
        & (amp * np.sqrt(ss) > 7)
        & (np.abs(dx) < 2.5)
        & (np.abs(dy) < 5.0)
        & (chi < 2.5)
        & (v.sum(axis=1) > 100)
        & (a.sum(axis=1) > 0)
        & (b.sum(axis=1) > 0)
        & np.isfinite(peak_se)
        & np.isfinite(shape_se)
    )
    return PairFit(w, g, pk, peak_se, shape_se, chi, valid)
