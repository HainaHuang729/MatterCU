"""Bounded single-phase profile fitting with fixed fractional coordinates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from .profile import _TAIL_FWHM, PowderPattern, _gaussian_sum, _profile_lines
from .structure import PowderStructure


@dataclass(frozen=True)
class FitStage:
    name: str
    accepted: bool
    rwp_percent: float
    parameters: dict[str, float]
    message: str


@dataclass(frozen=True)
class ProfileFit:
    """Covariance and correlation matrices follow parameter insertion order."""

    parameters: dict[str, float]
    bounds: dict[str, tuple[float, float]]
    lattice: np.ndarray
    calculated: np.ndarray
    residual: np.ndarray
    rwp_percent: float
    covariance: np.ndarray | None
    correlation: np.ndarray | None
    residual_peaks_deg: tuple[float, ...]
    warnings: tuple[str, ...]
    stages: tuple[FitStage, ...]


def _uncertainty(jac, variance):
    """Scale columns before rank checks to separate units from degeneracies."""
    scales = np.linalg.norm(jac, axis=0)
    if not np.all(scales > 0):
        return None, None
    _, s, vt = np.linalg.svd(jac / scales, full_matrices=False)
    if s[-1] < 1e-9 * s[0]:
        return None, None
    inverse = (vt.T / s) / scales[:, None]
    base = inverse @ inverse.T
    std = np.sqrt(np.diag(base))
    return base * variance, base / np.outer(std, std)


def fit_profile(
    structure: PowderStructure,
    observed: PowderPattern,
    *,
    wavelength: float = 1.5406,
    fwhm_deg: float = 0.15,
    refine: Literal["zero_deg", "lattice_scale"] = "zero_deg",
) -> ProfileFit:
    """Fit scale, constant background, one position parameter and Gaussian width.

    Choose an instrument zero shift (±0.5°) OR a uniform lattice multiplier
    (±1%). In the latter case the scan must already be zero-calibrated.
    This is a local fit for a known single phase, with fixed atomic parameters.
    Standard deviations, if supplied, are absolute and assumed independent.
    """
    x, y = observed.two_theta, observed.intensity
    if len(x) < 8 or np.ptp(y) == 0:
        raise ValueError("Need at least eight points and nonconstant intensity")
    if refine not in ("zero_deg", "lattice_scale"):
        raise ValueError("refine must be 'zero_deg' or 'lattice_scale', never both")
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("wavelength must be positive and finite")
    is_zero = refine == "zero_deg"
    center, delta = (0.0, 0.5) if is_zero else (1.0, 0.01)
    min_width = max(2 * float(np.median(np.diff(x))), 0.01)
    max_width = 2.0
    if wavelength < 0.5:
        # Keep every trial's Gaussian tails inside the IT92 validity range.
        limit = 2 * np.rad2deg(np.arcsin(2 * wavelength))
        margin = limit - x[-1] - (delta if is_zero else 0.0)
        max_width = min(max_width, float((margin - 1e-9) / _TAIL_FWHM))
        if max_width <= min_width:
            raise ValueError("Scan and fit margin exceed the IT92 form-factor range")
    if not min_width < fwhm_deg < max_width:
        raise ValueError(
            f"Starting FWHM must be in ({min_width:g}, {max_width:g}) degrees for this grid"
        )
    sigma = observed.sigma if observed.sigma is not None else np.ones_like(x)
    norm = np.linalg.norm(y / sigma)
    weights = 1 / sigma**2
    mean_y = np.average(y, weights=weights)
    bounds = {refine: (center - delta, center + delta), "fwhm_deg": (min_width, max_width)}
    names = ("scale", "background", refine, "fwhm_deg")

    # The reflection table is invariant under a rigid zero shift. Include
    # extra margin for every permitted width and displacement.
    fixed_lines = None
    if is_zero:
        fixed_lines = _profile_lines(
            structure, [x[0] - delta, x[-1] + delta], wavelength, max_width, 0.0
        )

    def curve(position, width):
        if fixed_lines is not None:
            return _gaussian_sum(x, fixed_lines, width, position)
        model = replace(structure, lattice=structure.lattice * position)
        lines = _profile_lines(model, x, wavelength, width, 0.0)
        return _gaussian_sum(x, lines, width, 0.0)

    def objective(p):
        scale, bg, position, width = p
        return (scale * curve(position, width) + bg - y) / sigma

    def initial(position):
        # Eliminate the linear nuisance terms for each coarse search point.
        line = curve(position, fwhm_deg)
        mean = np.average(line, weights=weights)
        contrast = (line - mean) / sigma
        power = contrast @ contrast
        scale = max(0.0, contrast @ ((y - mean_y) / sigma) / power) if power > 0 else 0.0
        bg = mean_y - scale * mean
        error = np.linalg.norm((scale * line + bg - y) / sigma)
        return error, np.array([scale, bg, position, fwhm_deg])

    def stage(name, accepted, p, error, message):
        return FitStage(
            name, accepted, float(100 * error / norm), dict(zip(names, map(float, p))), message
        )

    error, current = initial(center)
    history = [stage("scale_background", True, current, error, "Fixed cell, zero and width")]
    # An isolated narrow line can have negligible gradient at the starting
    # model. Search the bounded interval before switching to local refinement.
    # Bragg's law gives |d(2θ)/d(log a)| = 2 tan(θ) in radians. For
    # high-angle data, adjust the grid to keep shifts below half a FWHM.
    sensitivity = 1.0 if is_zero else np.rad2deg(2 * np.tan(np.deg2rad(x[-1] / 2)))
    half_steps = max(8, int(np.ceil(2 * delta * sensitivity / fwhm_deg)))
    grid = np.linspace(*bounds[refine], 2 * min(half_steps, 300) + 1)
    _, start = min(map(initial, grid), key=lambda pair: pair[0])
    if start[0] <= 0:
        raise ValueError("No positive diffraction signal matched the candidate structure")
    warnings = []
    if half_steps > 300:
        warnings.append("coarse_search_resolution_limited")
    # Solve in relative units. A unit-peak profile can have a scale below
    # 1e-8 without being physically close to the zero-signal solution.
    units = np.array([start[0], np.max(np.abs(y)), 1.0, 1.0])
    rms = norm / np.sqrt(len(y))
    last = None
    lower = [0, -np.inf, bounds[refine][0], min_width]
    upper = [np.inf, np.inf, bounds[refine][1], max_width]
    for name, n in (("position", 3), ("position_width", 4)):

        def scaled_objective(p, fixed=start[n:], factors=units[:n]):
            return objective(np.r_[p * factors, fixed]) / rms

        result = least_squares(
            scaled_objective,
            start[:n] / units[:n],
            bounds=(lower[:n], upper[:n]),
            x_scale="jac",
            jac="3-point",
            max_nfev=100,
        )
        candidate = np.r_[result.x * units[:n], start[n:]]
        proposed_error = np.linalg.norm(result.fun) * rms
        accepted = bool(result.success and proposed_error <= error * (1 + 1e-10) + 1e-12 * norm)
        reason = result.message if not result.success or accepted else "Weighted error increased"
        history.append(stage(name, accepted, candidate, proposed_error, reason))
        if accepted:
            current, error, last = candidate, proposed_error, result
        else:
            warnings.append(f"{name}_rejected")
        start = current

    if current[0] <= 0 or last is None:
        raise ValueError("No converged positive-scale profile fit")
    scale, bg, position, width = current
    calculated = scale * curve(position, width) + bg
    residual = y - calculated
    covariance = correlation = None
    if not history[-1].accepted or last.active_mask.any():
        warnings.append("incomplete_or_bound_limited_fit")
    else:
        variance = 1.0 if observed.sigma is not None else error**2 / (len(x) - len(names))
        covariance, correlation = _uncertainty(last.jac * rms / units, variance)
        if covariance is None:
            warnings.append("rank_deficient")
        elif np.max(np.abs(correlation - np.eye(len(names)))) > 0.98:
            warnings.append("strong_parameter_correlation")
    # Do not promote a lower Rwp to structural validation. Flag sustained
    # positive residuals for review rather than identifying a missing phase.
    if observed.sigma is not None:
        noise = sigma
    else:
        mad = np.median(np.abs(residual - np.median(residual)))
        noise = max(mad / 0.67449, np.max(np.abs(y)) * 1e-9)
    above = residual > 5 * noise
    edges = np.flatnonzero(np.diff(np.r_[False, above, False]))
    peaks = tuple(float(x[i + np.argmax(residual[i:j])]) for i, j in edges.reshape(-1, 2) if j - i >= 3)
    if peaks:
        warnings.append("unexplained_positive_residual")
    return ProfileFit(
        dict(zip(names, map(float, current))),
        bounds,
        structure.lattice * (1.0 if is_zero else position),
        calculated,
        residual,
        float(100 * error / norm),
        covariance,
        correlation,
        peaks,
        tuple(warnings),
        tuple(history),
    )
