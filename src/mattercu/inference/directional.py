"""Empirical directional broadening and dispersion for one magnetic RIXS scan path.

Use background-subtracted spectra from one film, T, polarization and scattering
angle. This calibration has no independent L term. See docs/rixs_scan.md.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from mattercu.constants import KB_MEV_PER_K
from mattercu.inference.magnon_fit import MagnonScan
from mattercu.rixs.secno_closure import _thermal_response, _FWHM


def _features(q, bare_mev):
    points = np.asarray(q, float)
    e = np.asarray(bare_mev, float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or e.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(e).all()
        or (e < 0).any()
    ):
        raise ValueError("Supply finite (H,K) pairs and one nonnegative bare energy per point.")
    a, b = np.sin(np.pi * points.T) ** 2
    f = (a + b) / 2
    angle = (a * a - 6 * a * b + b * b) / ((a + b) ** 2 + 0.05**2)
    return np.column_stack([np.ones_like(e), e**2, f * angle]), np.column_stack([1 - f, f, (1 - f) * angle])


@dataclass(frozen=True)
class DirectionalMagnonFit:
    gap_mev: float
    scale: float
    gamma0_mev: float
    gamma1_mev: float
    real_mev2: float
    imag_mev: float
    objective_per_scan: float
    issues: tuple[str, ...]

    def predict(self, hk, bare_mev):
        """Return the pole and coefficient of -2i gamma omega for this path, both in meV."""
        r, d = _features(hk, bare_mev)
        w2 = r @ [self.gap_mev**2, self.scale**2, self.real_mev2]
        gamma = d @ [self.gamma0_mev, self.gamma1_mev, self.imag_mev]
        if np.any(w2 <= 0) or np.any(gamma <= 0):
            raise ValueError("Unstable directional extrapolation.")
        return np.sqrt(w2), gamma


def fit_directional_magnons(
    scans: Sequence[MagnonScan], bare_mev, *, peak_mev=None, dho_constraints=None, step_mev=1.0
) -> DirectionalMagnonFit:
    """Fit one calibrated Ni L-edge path to magnetic shapes and optional same-scan labels.

    dho_constraints has columns E0, E0 standard error, gamma, gamma standard error.
    This equal-scan objective uses the nonnegative part of 25–340 meV spectra.
    Labels from the same fit are regularizers, not independent observations.
    Bounds and weights are specific to the SECNO benchmark.
    """
    n = len(scans)
    if n < 3 or not 0.25 <= step_mev <= 2.0:
        raise ValueError("Require at least three scans and a 0.25–2 meV convolution step.")
    r, d = _features([s.q_rlu for s in scans], bare_mev)
    if min(np.linalg.matrix_rank(r), np.linalg.matrix_rank(d)) < 3:
        raise ValueError("Insufficient momentum coverage to resolve the two directional terms.")
    # Keep the entire least-squares box above a 30 meV pole even when the bare
    # dispersion is softer than the SECNO reference. Use only training HK here.
    angular = np.abs(r[:, 2])
    nonzero = angular > 0
    safe = (2500 + 0.25 * r[nonzero, 1] - 30**2) / (1e4 * angular[nonzero])
    real_limit = min(0.50, float(np.min(safe)))
    temp = scans[0].temperature_k
    res = scans[0].resolution_fwhm_mev
    if not np.isfinite([temp, res]).all() or temp < 0 or not 10 <= res <= 120:
        raise ValueError("Require a nonnegative temperature and resolution FWHM of 10–120 meV.")
    peaks = None if peak_mev is None else np.asarray(peak_mev, float)
    if peaks is not None and (peaks.shape != (n,) or not np.isfinite(peaks).all() or np.any(peaks <= 0)):
        raise ValueError("Expected one positive measured peak per scan.")
    labels = None if dho_constraints is None else np.asarray(dho_constraints, float)
    if labels is not None and (
        labels.shape != (n, 4) or not np.isfinite(labels).all() or np.any(labels <= 0)
    ):
        raise ValueError("Use positive (E0, dE0, gamma, dgamma) per scan.")
    grids = []
    traces = []
    seen = set()
    for s in scans:
        if s.temperature_k != temp or s.resolution_fwhm_mev != res:
            raise ValueError("Use one temperature and resolution per path.")
        if s.continuum is not None or s.phonon_mev is not None or s.sigma is not None:
            raise ValueError(
                "Use magnetic spectra with equal scan weights, without nuisance templates or sigma."
            )
        x, y = np.asarray(s.loss_mev, float), np.asarray(s.intensity, float)
        if x.ndim != 1 or y.shape != x.shape or not np.isfinite([x, y]).all() or np.any(np.diff(x) <= 0):
            raise ValueError("Expected finite aligned spectra with increasing energy.")
        key = (tuple(x), tuple(y))
        if key in seen:
            raise ValueError(
                "Identical input traces. Check calibration and quarantine duplicates before fitting."
            )
        seen.add(key)
        mask = (x >= 25) & (x <= 340)
        z = np.maximum(y[mask], 0.0)
        if len(z) < 5 or not np.any(z):
            raise ValueError("Insufficient positive magnetic data in the 25–340 meV window.")
        grids.append(x[mask])
        traces.append(z / np.linalg.norm(z))

    width = res / _FWHM
    pad = int(np.ceil(8 * width / step_mev))
    kernel = np.exp(-0.5 * (np.arange(-pad, pad + 1) * step_mev / width) ** 2)
    kernel /= kernel.sum()
    # Keep the thermal tail and broaden outside the data window before sampling.
    axis = np.arange(-pad, int(np.ceil(500 / step_mev)) + pad + 1) * step_mev
    if np.sqrt(np.max(10500 + 1.4 * r[:, 1] + 1e4 * real_limit * angular)) > 450:
        raise ValueError("Bare energies outside the Ni L-edge calibration window.")

    axes = np.broadcast_to(axis, (n, len(axis)))

    def loss(v):
        pole = np.sqrt(r @ [v[0] * 1e4, v[1], v[4] * 1e4])
        gamma = d @ (100 * v[[2, 3, 5]])
        # Finite zero-frequency limit of the thermal response on an exact zero bin.
        y = _thermal_response(axes, pole[:, None], gamma[:, None], 1.0, KB_MEV_PER_K * temp, True)
        conv = fftconvolve(y, kernel[None, :], mode="same", axes=1)
        terms = []
        for x, obs, pred in zip(grids, traces, conv):
            z = np.interp(x, axis, pred)
            terms.append((z / np.linalg.norm(z) - obs) / 0.10)
        if peaks is not None:
            ix = conv.argmax(axis=1)
            left, mid, right = (conv[np.arange(n), ix + j] for j in (-1, 0, 1))
            peak = axis[ix] + 0.5 * step_mev * (left - right) / (left + right - 2 * mid)
            terms.append((peak - peaks) / 5.0)
        if labels is not None:
            w, dw, g, dg = labels.T
            terms.extend([(pole - w) / dw, (gamma - g) / dg])
        return np.concatenate(terms)

    bounds = ([0.25, 0.25, 0.35, 0.35, -real_limit, -0.3], [1.05, 1.4, 1.8, 1.8, real_limit, 0.3])
    trials = [
        least_squares(loss, initial, bounds=bounds, xtol=3.0e-8, ftol=3.0e-9, gtol=3.0e-8, max_nfev=140)
        for initial in ([0.5, 0.6, 0.8, 1.0, 0.0, 0.0], [0.33, 0.85, 1.05, 0.8, 0.05, -0.05])
    ]
    good = [v for v in trials if v.success]
    if not good:
        raise RuntimeError("Directional calibration did not converge.")
    opt = min(good, key=lambda v: v.cost)
    issues = []
    if np.any(opt.active_mask):
        issues.append("parameter on a bound")
    if np.linalg.cond(opt.jac) > 1.0e7:
        issues.append("ill-conditioned fit")
    a, b, g0, g1, u, v = opt.x
    return DirectionalMagnonFit(
        100 * np.sqrt(a),
        np.sqrt(b),
        100 * g0,
        100 * g1,
        1e4 * u,
        100 * v,
        float(2 * opt.cost / n),
        tuple(issues),
    )
