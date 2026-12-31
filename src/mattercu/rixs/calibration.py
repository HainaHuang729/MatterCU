"""Calibrations for independent elastic standards and homogeneous thin films."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

_FWHM = np.sqrt(8.0 * np.log(2.0))


def film_transmission(thickness_nm, mu_in_nm_inv, mu_out_nm_inv, alpha_deg, two_theta_deg):
    """Depth-averaged intensity relative to the same unattenuated emitting volume.

    Incidence and exit angles are measured from the surface. The coefficients
    are absolute linear *intensity* attenuation in inverse nm. The homogeneous
    slab has no cap, refraction, footprint clipping or standing waves.
    """
    d, a, tt = map(float, (thickness_nm, alpha_deg, two_theta_deg))
    if not np.isfinite([d, a, tt]).all() or d < 0 or not 0 < a < tt <= 180:
        raise ValueError("Require nonnegative finite thickness and 0 < alpha < two_theta <= 180.")
    u, v = np.broadcast_arrays(np.asarray(mu_in_nm_inv, float), np.asarray(mu_out_nm_inv, float))
    if not u.size or not np.isfinite([u, v]).all() or min(u.min(), v.min()) < 0:
        raise ValueError("Expected finite, nonnegative inverse-nm attenuation coefficients.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        tau = d * (u / np.sin(np.deg2rad(a)) + v / np.sin(np.deg2rad(tt - a)))
        factor = np.divide(-np.expm1(-tau), tau, out=np.ones_like(tau), where=tau != 0)
    if not np.isfinite(factor).all() or np.any(factor <= 0):
        raise ValueError("Unrepresentable film transmission. Check units and angles.")
    return float(factor) if factor.ndim == 0 else factor


@dataclass(frozen=True)
class ElasticReference:
    offset_mev: float
    se_mev: float
    fwhm_mev: float
    snr: float


def fit_elastic_reference(loss_mev, intensity, resolution_mev, *, sigma=None):
    """Fit one isolated Gaussian elastic standard and linear floor with robust residuals.

    Centroid SE is local, excluding reference systematics and drift interpolation.
    Reject unusable standards rather than substituting a sample magnetic peak.
    """
    x, y = np.asarray(loss_mev, float), np.asarray(intensity, float)
    r = float(resolution_mev)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.size < 13
        or not np.isfinite([x, y]).all()
        or np.any(np.diff(x) <= 0)
        or not np.isfinite(r)
        or r <= 0
    ):
        raise ValueError("Need at least 13 ordered finite elastic bins and positive resolution.")
    if sigma is not None:
        sig = np.broadcast_to(np.asarray(sigma, float), x.shape)
        if not np.isfinite(sig).all() or np.any(sig <= 0):
            raise ValueError("Nonpositive or nonfinite reference uncertainty.")
    # Work in units of nominal FWHM. Do not fit remote spectral features.
    use = np.abs(x) <= 2.5 * r
    t, y = x[use] / r, y[use]
    if len(t) < 13 or t[0] > -1 or t[-1] < 1 or np.count_nonzero(np.abs(t) <= 0.6) < 5:
        raise ValueError("Elastic reference requires resolved data on both sides of zero.")
    if np.any(np.convolve((y == y.max()).astype(int), np.ones(3), mode="valid") == 3):
        raise ValueError("Flat or clipped elastic reference core.")
    left, right = t <= -0.85, t >= 0.85
    if min(left.sum(), right.sum()) < 2:
        raise ValueError("Need at least two reference points on each background wing.")
    y0, y1 = np.median(y[left]), np.median(y[right])
    a, b = np.median(t[left]), np.median(t[right])
    slope = (y1 - y0) / (b - a)
    base = y0 - a * slope
    z = y - base - slope * t
    mid = np.flatnonzero(np.abs(t) <= 0.75)
    smooth = np.median(np.stack([z[mid - 1], z[mid], z[mid + 1]]), axis=0)
    i = np.argmax(smooth)
    height = smooth[i]
    if height <= 0:
        raise ValueError("No positive elastic reference peak.")
    y = (y - base) / height

    def mad(v):
        return np.median(np.abs(v - np.median(v))) * 1.4826

    rough = max(1e-6, mad(np.diff(z / height, n=2)) / np.sqrt(6.0))
    sd = sig[use] / height if sigma is not None else np.full_like(y, rough)

    def resid(p):
        amp, center, width, c0, c1 = p
        return (amp * np.exp(-0.5 * ((t - center) * _FWHM / width) ** 2) + c0 + c1 * t - y) / sd

    theta = [1.0, t[mid[i]], 1.0, 0.0, slope / height]
    limits = ([0.0, -0.85, 0.4, -np.inf, -np.inf], [np.inf, 0.85, 1.8, np.inf, np.inf])
    for n in range(2):
        fit = least_squares(resid, theta, bounds=limits, loss="soft_l1", f_scale=2.5, x_scale="jac")
        theta = fit.x
        if sigma is None and n == 0:
            sd = np.full_like(y, max(1e-6, mad(fit.fun * sd)))
    amp, center, width = theta[:3]
    if (
        not fit.success
        or np.any(fit.active_mask)
        or abs(center) > 0.5
        or not 0.7 <= width <= 1.3
        or t[0] > center - width
        or t[-1] < center + width
    ):
        raise ValueError("Unresolved, shifted or width-inconsistent elastic reference.")
    core = t[(t > center - width) & (t < center + width)]
    if len(core) < 6 or np.max(np.diff(core), initial=0) > 0.4 * width:
        raise ValueError("Undersampled elastic reference.")
    residual = fit.fun * sd
    scale = max(1.0, mad(fit.fun))
    snr = amp / (np.median(sd[np.abs(t - center) < 0.5 * width]) * scale)
    if not np.isfinite(snr) or snr < 8 or np.linalg.cond(fit.jac) > 1e7:
        raise ValueError("Weak or ill-conditioned elastic reference.")
    if np.count_nonzero(np.abs(residual) > np.maximum(0.12 * amp, 5 * sd)) > max(1, len(t) // 20):
        raise ValueError("Elastic standard has structured residuals or additional peaks.")
    covariance = np.linalg.inv(fit.jac.T @ fit.jac)
    se = r * np.sqrt(covariance[1, 1]) * scale
    if not np.isfinite(se) or se > 0.08 * r:
        raise ValueError("Elastic centroid is poorly constrained.")
    return ElasticReference(float(center * r), float(se), float(width * r), float(snr))
