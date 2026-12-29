"""Apparent out-of-plane spacing from an isolated symmetric thin-film reflection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .profile import PowderPattern
from .refinement import _uncertainty
from .uncertainty import CellEstimate


@dataclass(frozen=True)
class FilmReflection:
    order: int
    center_deg: float
    local_center_sd_deg: float
    angle_floor_deg: float
    fwhm_deg: float
    height: float
    background_midpoint: float
    background_slope: float
    rms: float
    input_category: str
    cell: CellEstimate


def fit_film_reflection(
    pattern: PowderPattern,
    *,
    order: int,
    window_deg: tuple[float, float],
    wavelength: float,
    source_id: str,
    angle_floor_deg: float,
    zero_deg: float = 0.0,
) -> FilmReflection:
    """Fit one (00l) peak with a Gaussian and affine background.

    The caller supplies the positive reflection order, wavelength in Å, an
    independently known zero (degrees) and a positive angular uncertainty
    floor (degrees). Apparent c = l d assumes c* parallel to the sample normal
    and orthogonal c. No inference of symmetry, tilt, phase or stoichiometry.
    """
    left, right = window_deg
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("The (00l) reflection order must be a positive integer")
    if (
        not np.isfinite([wavelength, angle_floor_deg, zero_deg]).all()
        or wavelength <= 0
        or angle_floor_deg <= 0
        or not 0 < left - zero_deg < right - zero_deg < 180
    ):
        raise ValueError("Invalid angular window, zero, wavelength or angular floor")
    mask = (pattern.two_theta >= left) & (pattern.two_theta <= right)
    x = pattern.two_theta[mask]
    y = pattern.intensity[mask]
    if len(x) < 12 or not np.ptp(y) > 0:
        raise ValueError("Need at least twelve points around a visible film peak")
    sd = pattern.sigma[mask] if pattern.sigma is not None else np.ones_like(x)
    step, span = np.median(np.diff(x)), np.ptp(x)
    if np.max(np.diff(x)) > max(4 * step, span / 10):
        raise ValueError("Gaps in the film reflection window")
    mid = (x[0] + x[-1]) / 2

    def residual(p):
        center, width, height, base, slope = p
        signal = height * np.exp(-4 * np.log(2) * ((x - center) / width) ** 2)
        return (signal + base + slope * (x - mid) - y) / sd

    fit = least_squares(
        residual,
        [x[np.argmax(y)], max(span / 5, 2 * step), np.ptp(y), np.min(y), 0.0],
        bounds=(
            [x[0], 2 * step, 0.0, -np.inf, -np.inf],
            [x[-1], span * 0.75, np.inf, np.inf, np.inf],
        ),
        x_scale="jac",
    )
    center, width, height, base, slope = fit.x
    if (
        not fit.success
        or fit.active_mask.any()
        or center - x[0] < width / 2
        or x[-1] - center < width / 2
    ):
        raise ValueError("Film peak is unresolved or truncated by the supplied window")
    variance = max(
        float(pattern.sigma is not None), float(fit.fun @ fit.fun) / (len(x) - 5)
    )
    cov, _ = _uncertainty(fit.jac, variance)
    if cov is None or height < 5 * np.sqrt(cov[2, 2]):
        raise ValueError("Cannot resolve an independent film reflection")
    theta = np.deg2rad((center - zero_deg) / 2)
    c = order * wavelength / (2 * np.sin(theta))
    c_sd = c * np.deg2rad(np.sqrt(cov[0, 0] + angle_floor_deg**2)) / (2 * np.tan(theta))
    return FilmReflection(
        order,
        float(center),
        float(np.sqrt(cov[0, 0])),
        float(angle_floor_deg),
        float(width),
        float(height),
        float(base),
        float(slope),
        float(np.sqrt(np.mean((sd * fit.fun) ** 2))),
        pattern.data_category,
        CellEstimate(
            ("c",),
            np.array([c]),
            np.array([[c_sd**2]]),
            source_id,
            "unverified_prediction",
        ),
    )
