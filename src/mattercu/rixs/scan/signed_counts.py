"""Fast precision estimates on signed-energy integer counts with a calibrated line shape."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from ._thermal_bank import _signed_bank, _sample, _basis
from .counting import _W, _G, _interp, _dot


@dataclass(frozen=True)
class SignedCounts:
    peak_mev: np.ndarray
    peak_se_mev: np.ndarray
    shape_se: np.ndarray
    pole_mev: np.ndarray
    gamma_mev: np.ndarray
    reduced_chi2: np.ndarray
    valid: np.ndarray
    shape: np.ndarray
    predicted: np.ndarray
    magnetic: np.ndarray


@lru_cache(maxsize=12)
def _dictionary(x_tuple, res, temp, ph, factor):
    x = np.array(x_tuple)
    bank, peaks = _signed_bank(res, temp, "balance")
    template = _sample(bank, x)
    # For recalibrated, regularly spaced grids. Coarse matched filter only for initialization.
    b = np.column_stack([np.exp(-4 * np.log(2.0) * (x / (res * factor)) ** 2), _basis(x, res, temp, ph)])
    coarse = template[::3, ::3].reshape(-1, len(x))
    residual = coarse - (coarse @ b) @ np.linalg.pinv(b)
    residual /= np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), 1.0e-12)
    return template, peaks, residual


def _project(b, weights, vectors):
    transpose = b.swapaxes(1, 2) * weights[:, None, :]
    norm = transpose @ b
    norm += 1.0e-13 * np.eye(norm.shape[-1])
    return vectors - b @ np.linalg.solve(norm, transpose @ vectors)


def fit_signed_counts(
    loss_mev,
    counts,
    *,
    resolution_mev,
    temperature_k,
    axis_shift_mev=0.0,
    phonon_mev=None,
    elastic_factor=1.0,
    zero_prior_mev=0.30,
):
    """Profile linear nuisances then refine the pole and damping via Poisson Fisher scoring.

    Rows are independent spectra on a uniform calibrated grid. axis_shift_mev
    adds an optional per-row energy-axis correction. A prevalidated Gaussian
    elastic width and any shoulder energy must be determined independently.
    Amplitudes are local regression coefficients. The total model must stay
    physical. Inspect valid and residuals before interpreting a candidate.
    Reported SEs are local counting diagnostics and exclude model error.
    """
    x = np.asarray(loss_mev, float)
    a = np.atleast_2d(np.asarray(counts, float))
    if (
        a.ndim != 2
        or not len(a)
        or a.shape[1:] != x.shape
        or len(x) < 25
        or not np.isfinite(x).all()
        or x[0] > -75
        or x[-1] < 320
        or x[0] < -225
        or x[-1] > 475
        or not 1.0 <= x[1] - x[0] <= 17.0
        or not np.allclose(np.diff(x), x[1] - x[0], rtol=1.0e-7, atol=1.0e-7)
    ):
        raise ValueError("Use uniform signed bins covering at least -75 to 320 meV, steps 1–17 meV.")
    if not np.isfinite(a).all() or np.any(a != np.floor(a)) or a.min() < 0 or a.max() > 2**52:
        raise ValueError("Use nonnegative integer counts.")
    widths = np.broadcast_to(np.asarray(elastic_factor, float), (len(a),))
    centers = None if phonon_mev is None else np.broadcast_to(np.asarray(phonon_mev, float), (len(a),))
    if (
        not np.isfinite(widths).all()
        or widths.min() < 0.85
        or widths.max() > 1.5
        or (
            centers is not None
            and (not np.isfinite(centers).all() or centers.min() < 35 or centers.max() > 95)
        )
    ):
        raise ValueError("Invalid elastic width factor or shoulder.")
    delta = np.broadcast_to(np.asarray(axis_shift_mev, float), (len(a),))
    if not np.isfinite(delta).all() or np.any(abs(delta) > 20):
        raise ValueError("Check the energy zero before fitting.")
    res, temp = float(resolution_mev), float(temperature_k)
    # A fixed initialization for batches with different independent calibrations.
    init_center = None if centers is None else 65.0 if np.ndim(phonon_mev) else float(phonon_mev)
    init_width = 1.0 if np.ndim(elastic_factor) else float(elastic_factor)
    template, peaks, coarse = _dictionary(tuple(x), res, temp, init_center, init_width)
    elastic_factor = widths[:, None]
    xp = x + delta[:, None]
    b = _basis(xp.ravel(), res, temp, None if centers is None else np.repeat(centers, len(x))).reshape(
        len(a), len(x), -1
    )
    b = np.concatenate([np.exp(-4 * np.log(2.0) * (xp / (res * elastic_factor)) ** 2)[:, :, None], b], axis=2)
    if not 0 <= zero_prior_mev <= 1.0:
        raise ValueError("Use a residual-zero sensitivity in [0, 1] meV.")
    # First-order shift of the strong elastic peak. A pseudo-observation
    # constrains the nuisance amplitude, avoiding a freely moving zero.
    obs = a
    if zero_prior_mev:
        deriv = b[:, :, 0] * xp * (8 * np.log(2.0) / (res * elastic_factor) ** 2)
        b = np.concatenate([b, deriv[:, :, None]], axis=2)
        b = np.pad(b, ((0, 0), (0, 1), (0, 0)))
        strength = np.maximum(1.0, a[:, abs(x) < 25].max(axis=1) * 0.85)
        b[:, -1, -1] = 1.0 / (strength * zero_prior_mev)
        obs = np.pad(a, ((0, 0), (0, 1)))
    # Each grid node stores the broadened spectrum on an integer meV grid.
    bank = _signed_bank(res, temp, "balance")[0]
    coord = xp + 250
    idx = coord.astype(int)
    wgt = coord - idx
    kernel = coarse
    top = np.argmax(a @ kernel.T, axis=1)
    n = len(_G[::3])
    w, g = _W[::3][top // n].copy(), _G[::3][top % n].copy()
    smooth = np.pad(a, ((0, 0), (1, 1)), mode="edge")
    weights = 1.0 / np.maximum(2.0, 0.25 * (smooth[:, :-2] + 2 * a + smooth[:, 2:]))
    for step in range(6):
        # Bilinear pole/damping interpolation, sampled only at detector bins.
        u = (w - _W[0]) / 5.0
        v = (g - _G[0]) / 5.0
        i = np.minimum(u.astype(int), len(_W) - 2)
        j = np.minimum(v.astype(int), len(_G) - 2)

        def corner(di, dj):
            ax = (i + di)[:, None]
            ay = (j + dj)[:, None]
            left = bank[ax, ay, idx]
            return left + wgt * (bank[ax, ay, idx + 1] - left)

        l0, l1, h0, h1 = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
        r = (u - i)[:, None]
        t = (v - j)[:, None]
        lo = l0 + r * (l1 - l0)
        hi = h0 + r * (h1 - h0)
        s = lo + t * (hi - lo)
        dw = ((1.0 - t) * (l1 - l0) + t * (h1 - h0)) / 5.0
        dg = (hi - lo) / 5.0
        vectors = np.stack([a, s, dw, dg], axis=2)
        if zero_prior_mev:
            vectors = np.pad(vectors, ((0, 0), (0, 1), (0, 0)))
            weights = np.pad(weights, ((0, 0), (0, 1)), constant_values=1.0)
        py, ps, pw, pg = _project(b, weights, vectors).transpose(2, 0, 1)
        norm = np.maximum(_dot(ps * weights, ps), 1.0e-20)
        amp = np.maximum(_dot(ps * weights, py) / norm, 1.0e-8)
        err = py - ps * amp[:, None]

        def tangent(z):
            return (z - ps * (_dot(ps * weights, z) / norm)[:, None]) * amp[:, None]

        c, d = tangent(pw), tangent(pg)
        cc, cd, dd = _dot(c * weights, c), _dot(c * weights, d), _dot(d * weights, d)
        det = cc * dd - cd * cd
        inv = 1.0 / np.maximum(det, 1.0e-21)
        cu, du = _dot(c * weights, err), _dot(d * weights, err)
        dx, dy = (dd * cu - cd * du) * inv, (cc * du - cd * cu) * inv
        pred = (obs - err)[:, : len(x)]
        if step < 5:
            w = np.clip(w + np.clip(dx, -14, 14), _W[0], _W[-1])
            g = np.clip(g + np.clip(dy, -24, 24), _G[0], _G[-1])
            weights = 1.0 / np.maximum(pred, 2.0)
    chi = _dot(err * weights, err) / (len(x) - b.shape[2] - 3)
    scale = inv * np.maximum(1.0, chi)
    peak, fw, fg = _interp(peaks, w, g)
    se = np.sqrt(np.maximum(0.0, scale * (dd * fw**2 + cc * fg**2 - 2 * cd * fw * fg)))
    # Shape reported on the nominal nonnegative grid. It does not depend on
    # axis offsets of individual readings.
    z, zw, zg = _interp(template, w, g)
    z = z[:, x >= 0]
    zw = zw[:, x >= 0]
    zg = zg[:, x >= 0]
    ix = (np.arange(len(z)), np.argmax(z, axis=1))
    mx = np.maximum(z[ix][:, None], 1.0e-12)
    z = z / mx
    uw = (zw - z * zw[ix][:, None]) / mx
    ug = (zg - z * zg[ix][:, None]) / mx
    ss = np.sqrt(
        np.maximum(
            0.0,
            scale
            * (dd * np.mean(uw**2, axis=1) + cc * np.mean(ug**2, axis=1) - 2 * cd * np.mean(uw * ug, axis=1)),
        )
    )
    good = (
        (w > 41)
        & (w < 179)
        & (g > 26)
        & (g < 204)
        & (det > 1.0e-18)
        & (amp * np.sqrt(norm) > 6)
        & (np.abs(dx) < 4)
        & (np.abs(dy) < 8)
        & (chi < 2.3)
        & (pred.min(axis=1) >= -1.0)
    )
    return SignedCounts(peak, se, ss, w, g, chi, good, z, pred, s * amp[:, None])
