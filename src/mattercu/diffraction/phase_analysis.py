"""Whole-pattern identification and conditional quantification of supplied phases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import least_squares, nnls
from scipy.signal import convolve, find_peaks

from .heuristic_init import estimate_xrd_initial_params
from .profile import _TAIL_FWHM, PowderPattern, _gaussian_sum, _profile_lines
from .refinement import _uncertainty
from .structure import PowderStructure, _require_gemmi


@dataclass(frozen=True)
class PhaseEstimate:
    """Scale on the unnormalized profile, in-window area share and Hill–Howard estimate."""

    name: str
    scale: float
    intensity_fraction: float
    mass_fraction: float | None
    mass_fraction_sd: float | None
    supported: bool
    conditional_mass_fraction: float | None
    cell_mass_u: float
    cell_volume_a3: float
    omission_snr: float
    ambiguous_with: tuple[str, ...]
    corroborated_peaks_deg: tuple[float, ...]


@dataclass(frozen=True)
class PhaseMixtureFit:
    """Background and individual contributions sum to calculated on the input grid."""

    phases: tuple[PhaseEstimate, ...]
    zero_deg: float
    fwhm_deg: float
    background_coefficients: tuple[float, ...]
    rwp_percent: float
    residual_peaks_deg: tuple[float, ...]
    warnings: tuple[str, ...]
    calculated: np.ndarray
    residual: np.ndarray
    background: np.ndarray
    components: dict[str, np.ndarray]
    profile_parameters: dict[str, float] | None = None
    response_id: str | None = None
    scan_id: str | None = None


def _line_table(cell, grid, radiation, max_width):
    lines = []
    for wavelength, fraction in radiation:
        for line in _profile_lines(cell, grid, wavelength, max_width, 0.0):
            lines.append(replace(line, intensity=line.intensity * fraction))
    return lines


def _profile(x, lines, zero, width, eta):
    """Unit-area pseudo-Voigt with a fixed Lorentzian area fraction."""
    y = (1 - eta) * _gaussian_sum(x, lines, width, zero)
    if eta:
        half = width / 2
        for line in lines:
            y += (eta * line.intensity * half / np.pi) / (
                (x - line.two_theta - zero) ** 2 + half**2
            )
    return y


def _phase_scales(design, target):
    # Avoid an absolute NNLS threshold in structure-factor or detector units.
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1
    return nnls(design / norms, target)[0] / norms


def _diagnostics(
    x, profiles, residual, sigma, absolute_errors, width, profile_lines=None
):
    """Distinguish residuals near fitted peaks from isolated unexplained maxima."""
    standardized = residual / sigma
    mad = np.median(np.abs(standardized - np.median(standardized)))
    # Avoid treating the solver's final numerical error as a missing phase in
    # noiseless calculations.
    noise = max(float(absolute_errors), mad / 0.67449, 1e-7 * np.max(profiles / sigma))
    score, expected = standardized / noise, profiles / (sigma * noise)
    step = np.median(np.diff(x))
    if np.allclose(
        np.diff(x), step, atol=1e-10, rtol=1e-3 if profile_lines is not None else 1e-6
    ):
        # Look for a line above a local pedestal. Normalize the matched filter
        # to unit variance under independent, standardized counting errors.
        radius = min(len(x) // 2, int(np.ceil(2 * width / step)))
        shape = np.exp(
            -4 * np.log(2) * (np.arange(-radius, radius + 1) * step / width) ** 2
        )
        kernel = shape - shape.mean()
        kernel /= np.linalg.norm(kernel)
        shape /= np.linalg.norm(shape)
        positive = convolve(score, shape, mode="same")
        score = convolve(score, kernel, mode="same")
        # A deep negative residual can generate positive filter sidelobes.
        score[positive <= 0] = 0
        expected = convolve(expected, shape, mode="same")
    min_width = max(1.5, 0.25 * width / step)
    peaks = find_peaks(score, height=5, prominence=5, width=min_width)[0]
    predicted = find_peaks(profiles)[0]
    predicted = predicted[expected[predicted] >= 2]
    centers, widths = x[predicted], width
    if profile_lines is not None:
        # Unresolved doublets can have only one maximum. Use the individual
        # line centers and their local widths, counting detectable lines only.
        centers, widths, heights = profile_lines
        visible = (centers >= x[0]) & (centers <= x[-1])
        visible &= heights >= 2 * noise * np.interp(centers, x, sigma)
        centers, widths = centers[visible], widths[visible]
    isolated = tuple(
        float(x[i]) for i in peaks if not np.any(abs(centers - x[i]) < 2 * widths)
    )
    return noise, isolated, bool(len(peaks))


def _corroborated(x, contribution, residual, sigma, noise, width, zero, radiation):
    """Count independent peak groups in the data after subtracting other phases."""
    candidates = find_peaks(contribution)[0]
    observed = contribution + residual
    result = []
    for i in candidates:
        if result and x[i] - result[-1] < 2 * width:
            continue
        if len(radiation) == 2:
            ratio = radiation[0][0] / radiation[1][0]
            primary = zero + 2 * np.rad2deg(
                np.arcsin(ratio * np.sin(np.deg2rad(x[i] - zero) / 2))
            )
            if any(abs(primary - center) < width for center in result):
                continue
        start, stop = x.searchsorted([x[i] - width, x[i] + width])
        local = slice(start, max(stop, i + 1))
        template = contribution[local] / sigma[local]
        strength = np.linalg.norm(template)
        measured = template @ (observed[local] / sigma[local])
        if strength >= 3 * noise and measured >= strength * max(
            3 * noise, 0.25 * strength
        ):
            result.append(float(x[i]))
    return tuple(sorted(result))


def _mass_sd(
    curves, profiles, scales, background, point, sigma, variance, zmv, fractions
):
    """Propagate the joint linearized covariance, conditional on the positive scales."""
    active = scales > 0
    if active.sum() < 2:
        return None
    derivatives = []
    for offset in np.eye(2) * (1e-5 * point[1]):
        delta = curves(point + offset) - curves(point - offset)
        derivatives.append((delta @ scales) / (2 * offset.sum()))
    jac = (
        np.column_stack((profiles[:, active], background, *derivatives))
        / sigma[:, None]
    )
    cov, _ = _uncertainty(jac, variance)
    if cov is None:
        return None
    count = int(active.sum())
    gradient = (np.eye(count) - fractions[active, None]) * zmv[active] / (scales @ zmv)
    out = np.zeros_like(scales)
    out[active] = np.sqrt(
        np.maximum(0, np.diag(gradient @ cov[:count, :count] @ gradient.T))
    )
    return out


class _MixtureProblem:
    """Remove the background subspace, then solve the positive scales."""

    def __init__(self, candidates, observed, curves, background):
        self.candidates = candidates
        self.observed = observed
        self.curves = curves
        self.background = background
        y = observed.intensity
        self.sigma = observed.sigma if observed.sigma is not None else np.ones_like(y)
        self.norm = np.linalg.norm(y / self.sigma)
        self.q, self.r = np.linalg.qr(background / self.sigma[:, None])
        if np.linalg.cond(self.r) > 1e10:
            raise ValueError(
                "Ill-conditioned background. Reduce the polynomial degree."
            )
        self.target = self._project(y / self.sigma / self.norm)

    def _project(self, a):
        return a - self.q @ (self.q.T @ a)

    def solve(self, point):
        design = self._project(self.curves(point) / self.sigma[:, None])
        scales = _phase_scales(design, self.target)
        return self.target - design @ scales, design, scales

    def objective(self, point):
        return self.solve(point)[0]


def fit_phase_mixture(
    candidates: Mapping[str, PowderStructure],
    observed: PowderPattern,
    *,
    wavelength: float = 1.5406,
    secondary_wavelength: float | None = None,
    secondary_ratio: float = 0.5,
    fwhm_deg: float = 0.15,
    background_degree: int = 2,
    lorentz_fraction: float = 0.0,
    init_mode: str = "baseline",
) -> PhaseMixtureFit:
    """Fit nonnegative fixed-structure profiles with common zero, width and background.

    Wavelengths are in Å. The optional second line has the specified integrated
    intensity ratio relative to the first. The Chebyshev background is unconstrained.
    Identification is conditional on the candidate list, geometry and line model.
    Inspect warnings before interpreting estimates. See docs/diffraction_phases.md.
    """
    names = tuple(candidates)
    if not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("Supply at least one named candidate structure")
    if not isinstance(background_degree, int) or not 0 <= background_degree <= 6:
        raise ValueError("background_degree must be an integer from 0 to 6")
    if not 0 <= lorentz_fraction <= 1:
        raise ValueError("lorentz_fraction must be in [0, 1]")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be positive and finite")
    if init_mode not in ("baseline", "heuristic", "safe_heuristic"):
        raise ValueError(
            "init_mode must be one of 'baseline', 'heuristic', 'safe_heuristic'"
        )
    radiation = [(wavelength, 1.0)]
    if secondary_wavelength is not None:
        if not np.isfinite(secondary_wavelength) or secondary_wavelength <= wavelength:
            raise ValueError(
                "secondary_wavelength must be finite and greater than wavelength"
            )
        if not np.isfinite(secondary_ratio) or secondary_ratio <= 0:
            raise ValueError("secondary_ratio must be positive and finite")
        radiation = [
            (wavelength, 1 / (1 + secondary_ratio)),
            (secondary_wavelength, secondary_ratio / (1 + secondary_ratio)),
        ]

    x, y = observed.two_theta, observed.intensity
    dof = len(x) - (len(names) + background_degree + 3)
    if dof < 3 or np.ptp(y) == 0:
        raise ValueError(
            "Need a nonconstant scan with at least three residual degrees of freedom"
        )
    if len(names) * len(x) > 4_000_000:
        raise ValueError("Too many candidate-grid pairs for a dense profile fit")
    low = max(0.01, 2 * float(np.median(np.diff(x))))
    high = 2.0
    if wavelength < 0.5:
        max_angle = 2 * np.rad2deg(np.arcsin(2 * wavelength))
        high = min(high, (max_angle - x[-1] - 0.5 - 1e-9) / _TAIL_FWHM)
    if not low < fwhm_deg < high:
        raise ValueError(
            f"Starting FWHM must be in ({low:g}, {high:g}) degrees for this scan"
        )
    padded = (x[0] - 0.5, x[-1] + 0.5)
    tables = [_line_table(candidates[n], padded, radiation, high) for n in names]

    def curves(point):
        return np.column_stack(
            [_profile(x, lines, *point, lorentz_fraction) for lines in tables]
        )

    background = np.polynomial.chebyshev.chebvander(
        2 * (x - x[0]) / np.ptp(x) - 1, background_degree
    )
    problem = _MixtureProblem(candidates, observed, curves, background)
    objective = problem.objective
    bounds = ([-0.5, low], [0.5, high])

    def _baseline_start():
        shifts = np.linspace(-0.5, 0.5, 2 * max(8, int(np.ceil(1 / fwhm_deg))) + 1)
        return min(
            ((z, fwhm_deg) for z in shifts), key=lambda p: np.linalg.norm(objective(p))
        )

    def _heuristic_start():
        est = estimate_xrd_initial_params(
            observed, candidates=candidates, wavelength=wavelength
        )
        z0 = float(np.clip(est.effective_zero_deg, -0.495, 0.495))
        w0 = float(np.clip(est.fwhm_deg, low + 1e-4, high - 1e-4))
        probe = [
            (float(np.clip(z0 + dz, -0.495, 0.495)), w0) for dz in (-0.02, 0.0, 0.02)
        ]
        return min(probe, key=lambda p: np.linalg.norm(objective(p)))

    if init_mode == "baseline":
        fit = least_squares(
            objective, _baseline_start(), bounds=bounds, max_nfev=100
        )
    elif init_mode == "heuristic":
        fit = least_squares(
            objective, _heuristic_start(), bounds=bounds, max_nfev=100
        )
    else:
        start_h = _heuristic_start()
        start_b = _baseline_start()
        cost_h0 = float(np.linalg.norm(objective(start_h)))
        cost_b0 = float(np.linalg.norm(objective(start_b)))
        first, second = (start_h, start_b) if cost_h0 <= cost_b0 else (start_b, start_h)
        fit = least_squares(objective, first, bounds=bounds, max_nfev=100)
        clear_win = (
            cost_h0 <= 0.995 * cost_b0
            and fit.success
            and float(np.linalg.norm(fit.fun)) < cost_h0
        )
        if not clear_win and (
            not fit.success
            or float(np.linalg.norm(fit.fun)) >= min(cost_h0, cost_b0)
            or cost_h0 > 0.995 * cost_b0
        ):
            alt = least_squares(objective, second, bounds=bounds, max_nfev=100)
            if alt.success and (
                not fit.success
                or float(np.linalg.norm(alt.fun)) < float(np.linalg.norm(fit.fun))
            ):
                fit = alt
    if not fit.success:
        raise RuntimeError(f"Mixture optimization failed: {fit.message}")
    return _summarize(problem, fit, fit.x[1], radiation, dof)


def _summarize(
    problem,
    fit,
    width,
    radiation,
    dof,
    *,
    profile_lines=None,
    primary_profiles=None,
    volume_scale=1.0,
    parameters=None,
    response_id=None,
    scan_id=None,
):
    """Common support, omission and residual checks for both profile models."""
    candidates, observed = problem.candidates, problem.observed
    curves, background = problem.curves, problem.background
    q, r, target = problem.q, problem.r, problem.target
    sigma, norm = problem.sigma, problem.norm
    names = tuple(candidates)
    x, y = observed.two_theta, observed.intensity
    zero = fit.x[0]
    error, design, scales = problem.solve(fit.x)
    profiles = curves(fit.x)
    scales *= norm
    if profile_lines is not None:
        profile_lines = profile_lines(fit.x, peak_scales=scales)
    parts = profiles * scales
    signal = parts.sum(axis=1)
    areas = trapezoid(parts, x=x, axis=0)
    if areas.sum() <= 0 or np.linalg.norm(signal / sigma) < 1e-10 * norm:
        raise ValueError(
            "No positive diffraction signal matched the supplied candidates"
        )
    coefficients = np.linalg.solve(r, q.T @ ((y - signal) / sigma))
    baseline = background @ coefficients
    calculated = baseline + signal
    residual = y - calculated
    noise, isolated, structured = _diagnostics(
        x, signal, residual, sigma, observed.sigma is not None, width, profile_lines
    )

    warnings = []
    if structured:
        warnings.append("structured_positive_residual")
    if isolated:
        warnings.append("unexplained_positive_residual")
    if fit.active_mask.any():
        warnings.append("profile_parameter_at_bound")

    # Check local identifiability in the same weighted, background-free metric.
    norms = np.linalg.norm(design, axis=0)
    visible = norms > 0
    normalized = design[:, visible] / norms[visible]
    singular = np.linalg.svd(normalized, compute_uv=False)
    ambiguous = np.zeros((len(names), len(names)), dtype=bool)
    ambiguous[np.ix_(visible, visible)] = np.abs(normalized.T @ normalized) >= 0.995
    np.fill_diagonal(ambiguous, False)
    degenerate = ambiguous.any() or singular[-1] < 1e-6 * singular[0]
    if degenerate:
        warnings.append("indistinguishable_candidates")
    if not visible.all():
        warnings.append("candidate_without_signal")

    # How much weighted signal is lost if each candidate is omitted? Refit
    # all other scales and the background at the common fitted zero and width.
    omission = np.zeros(len(names))
    for i in np.flatnonzero(scales > 0):
        other = np.delete(design, i, axis=1)
        reduced = (
            target - other @ _phase_scales(other, target) if other.shape[1] else target
        )
        omission[i] = np.sqrt(max(0, reduced @ reduced - error @ error)) * norm / noise
    independent = parts if primary_profiles is None else primary_profiles * scales
    corroborated = [
        _corroborated(x, p, residual, sigma, noise, width, zero, radiation)
        for p in independent.T
    ]
    supported = (
        (omission >= 5)
        & ~ambiguous.any(axis=1)
        & np.array([len(c) >= 2 for c in corroborated])
    )
    if not supported.all():
        warnings.append("unsupported_candidate")

    gemmi = _require_gemmi()
    cells = [candidates[n] for n in names]
    masses = np.array(
        [c.occupancies @ [gemmi.Element(s).weight for s in c.species] for c in cells]
    )
    volumes = np.array([abs(np.linalg.det(c.lattice)) for c in cells]) * volume_scale
    zmv = masses * volumes
    fractions = scales * zmv / (scales @ zmv)
    identifiable = not degenerate and visible.all()
    valid = identifiable and not (isolated or fit.active_mask.any()) and supported.any()
    sd = None
    if valid and parameters is None:
        variance = 1.0 if observed.sigma is not None else residual @ residual / dof
        sd = _mass_sd(
            curves, profiles, scales, background, fit.x, sigma, variance, zmv, fractions
        )
        if sd is None and np.count_nonzero(scales) >= 2:
            warnings.append("singular_uncertainty")
    elif valid and np.count_nonzero(scales) >= 2:
        variance = max(
            1.0 if observed.sigma is not None else 0.0,
            np.sum((residual / sigma) ** 2) / dof,
        )
        sd = _profile_mass_sd(
            curves, profiles, scales, background, fit.x, sigma, variance, zmv, fractions
        )
        if sd is None:
            warnings.append("singular_uncertainty")
    phases = tuple(
        PhaseEstimate(
            name=name,
            scale=float(scales[i]),
            intensity_fraction=float(areas[i] / areas.sum()),
            mass_fraction=float(fractions[i]) if valid and supported[i] else None,
            mass_fraction_sd=float(sd[i]) if sd is not None and supported[i] else None,
            supported=bool(supported[i]),
            conditional_mass_fraction=float(fractions[i]) if identifiable else None,
            cell_mass_u=float(masses[i]),
            cell_volume_a3=float(volumes[i]),
            omission_snr=float(omission[i]),
            ambiguous_with=tuple(names[j] for j in np.flatnonzero(ambiguous[i])),
            corroborated_peaks_deg=corroborated[i],
        )
        for i, name in enumerate(names)
    )
    return PhaseMixtureFit(
        phases=phases,
        zero_deg=float(zero),
        fwhm_deg=float(width),
        background_coefficients=tuple(map(float, coefficients)),
        rwp_percent=float(100 * np.linalg.norm(residual / sigma) / norm),
        residual_peaks_deg=isolated,
        warnings=tuple(warnings),
        calculated=calculated,
        residual=residual,
        background=baseline,
        components={name: parts[:, i] for i, name in enumerate(names)},
        profile_parameters=parameters,
        response_id=response_id,
        scan_id=scan_id,
    )


def _profile_mass_sd(
    curves, profiles, scales, background, point, sigma, variance, zmv, fractions
):
    """Local fit covariance including the refined phase volumes (last n parameters)."""
    if np.any(scales <= 0):
        return None
    n = len(scales)
    derivatives = []
    for step in np.eye(len(point)) * 1e-6:
        derivatives.append(
            (curves(point + step) - curves(point - step)) @ scales / 2e-6
        )
    jac = np.column_stack((profiles, background, *derivatives)) / sigma[:, None]
    cov, _ = _uncertainty(jac, variance)
    if cov is None:
        return None
    grad = np.zeros((n, jac.shape[1]))
    grad[:, :n] = (np.eye(n) - fractions[:, None]) * zmv / (scales @ zmv)
    grad[:, -n:] = grad[:, :n] * (3 * scales / (1 + point[-n:]))
    return np.sqrt(np.maximum(0, np.diag(grad @ cov @ grad.T)))
