"""Wavelength grouping and local line refinement for an indexed primitive cubic phase."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np
from scipy.optimize import brentq, least_squares

from .indexing import DetectedPeak
from .profile import PowderPattern
from .refinement import _uncertainty


@dataclass(frozen=True)
class WavelengthMatch:
    """Candidate companion only. Unrelated reflections can coincide."""

    primary_deg: float
    observed_deg: float
    predicted_deg: float
    wavelength: float
    prominence_ratio: float


def _bragg_companion(angle, ratio):
    return 2 * np.rad2deg(np.arcsin(np.sin(np.deg2rad(angle / 2)) * ratio))


def group_wavelength_peaks(
    peaks: Sequence[DetectedPeak],
    *,
    wavelength: float,
    secondary_wavelength: float | None = None,
    satellite_wavelength: float | None = None,
    tolerance_deg: float = 0.02,
    zero_deg: float = 0.0,
) -> tuple[tuple[DetectedPeak, ...], tuple[WavelengthMatch, ...]]:
    """Separate unique weak companions before indexing, retaining ambiguous peaks.

    Predict angles from each stronger parent by Bragg's law. The optional
    shorter wavelength is for weak leakage (<5% of parent prominence).
    Use zero-corrected angles and no fitted lattice or reference spacings.
    """
    if (
        not np.isfinite([wavelength, tolerance_deg, zero_deg]).all()
        or wavelength <= 0
        or tolerance_deg <= 0
    ):
        raise ValueError("Invalid wavelength, grouping tolerance or zero")
    sources = []
    if secondary_wavelength is not None:
        if not isfinite(secondary_wavelength) or secondary_wavelength <= wavelength:
            raise ValueError("Secondary wavelength must exceed primary")
        sources.append((secondary_wavelength, 1.0))
    if satellite_wavelength is not None:
        if not 0 < satellite_wavelength < wavelength:
            raise ValueError("Expected a shorter satellite wavelength")
        sources.append((satellite_wavelength, 0.05))
    if len(peaks) > 5000:
        raise ValueError("Too many maxima for wavelength grouping")
    ordered = sorted(peaks, key=lambda p: p.two_theta)
    x = np.array([p.two_theta for p in ordered])
    if any(
        not 0 < p.two_theta - zero_deg < 180 or not 0 < p.prominence < np.inf
        for p in ordered
    ):
        raise ValueError("Need positive prominences and corrected angles in (0,180)")
    parents = [[] for _ in ordered]
    for i, peak in enumerate(ordered):
        for wave, limit in sources:
            if np.sin(np.deg2rad((peak.two_theta - zero_deg) / 2)) * wave >= wavelength:
                continue
            predicted = float(
                zero_deg
                + _bragg_companion(peak.two_theta - zero_deg, wave / wavelength)
            )
            lo, hi = x.searchsorted(
                [predicted - tolerance_deg, predicted + tolerance_deg]
            )
            possible = [
                j
                for j in range(lo, hi)
                if ordered[j].prominence < limit * peak.prominence
            ]
            if len(possible) == 1:
                j = possible[0]
                parents[j].append(
                    (
                        i,
                        WavelengthMatch(
                            peak.two_theta,
                            ordered[j].two_theta,
                            predicted,
                            wave,
                            ordered[j].prominence / peak.prominence,
                        ),
                    )
                )
            elif possible:
                for j in possible:
                    parents[j].append(None)
    matched = {}
    for j, entry in enumerate(parents):
        if len(entry) == 1 and entry[0] is not None and not parents[entry[0][0]]:
            matched[j] = entry[0][1]
    return tuple(p for j, p in enumerate(ordered) if j not in matched), tuple(
        matched.values()
    )


@dataclass(frozen=True)
class CubicLine:
    shell: int  # h²+k²+l²
    two_theta_deg: float
    center_sd_deg: float
    fwhm_deg: float
    skew: float
    lorentz_height_fraction: float
    weighted_rms: float
    apparent_a_angstrom: float
    center_window_deg: tuple[float, float]
    shape_at_bound: bool


@dataclass(frozen=True)
class CubicFit:
    a_angstrom: float
    local_sd_angstrom: float
    jackknife_sd_angstrom: float
    displacement_deg: float
    axial_deg: float
    zero_deg: float
    angular_scatter_deg: float
    outlier_shells: tuple[int, ...]
    response_id: str | None
    scan_id: str
    rms_deg: float
    residuals_deg: tuple[float, ...]
    lines: tuple[CubicLine, ...]
    rejected_shells: dict[int, str]
    warnings: tuple[str, ...]


def _line(pattern, nominal, shell, width, wave, ratio, intensity_ratio):
    x, y, sigma = pattern.two_theta, pattern.intensity, pattern.sigma
    radius = 2.7 * width + nominal * 0.0007
    lo, hi = x.searchsorted([nominal - radius, nominal + radius])
    if hi - lo < 5:
        raise ValueError("outside_measured_region")
    apex = x[lo + np.argmax(y[lo:hi])]
    max_angle = 2 * np.rad2deg(np.arcsin(1 / ratio))
    if apex + 1.6 * width >= max_angle:
        raise ValueError("doublet_beyond_bragg_limit")
    companion = _bragg_companion(apex, ratio)
    lo, hi = x.searchsorted([apex - 5 * width, companion + 5 * width])
    if hi - lo < 10 or x[lo] >= apex or x[hi - 1] <= companion:
        raise ValueError("incomplete_peak_region")
    xx, yy = x[lo:hi], y[lo:hi]
    sd = np.ones_like(yy) if sigma is None else sigma[lo:hi]
    base = np.median(yy)
    height = np.max(yy) - base
    if height <= 0 or (sigma is not None and height < 4 * np.median(sd)):
        raise ValueError("low_contrast")

    def residual(p):
        pos, w, eta, amp, offset, slope, skew = p

        def peak(t):
            u = ((xx - t) / (w * (1 + skew * np.sign(xx - t)))) ** 2
            return (1 - eta) * np.exp(-4 * np.log(2) * u) + eta / (1 + 4 * u)

        shape = peak(pos)
        if ratio != 1.0:
            shape += intensity_ratio * peak(_bragg_companion(pos, ratio))
        return (amp * shape + offset + slope * (xx - apex) - yy) / sd

    fit = least_squares(
        residual,
        [apex, width, 0.5, height, base, 0.0, 0.0],
        bounds=(
            [apex - 1.6 * width, width / 4, 0.0, 0.0, -np.inf, -np.inf, -0.4],
            [apex + 1.6 * width, 4 * width, 1.0, np.inf, np.inf, np.inf, 0.4],
        ),
        x_scale="jac",
        max_nfev=80,
    )
    if not fit.success or abs(fit.x[0] - apex) > width or fit.active_mask[1]:
        raise ValueError("line_fit_failed_or_width_limited")
    variance = max(
        float(sigma is not None), fit.fun @ fit.fun / (len(xx) - len(fit.x)), 1e-20
    )
    cov, _ = _uncertainty(fit.jac, variance)
    if cov is None or fit.x[3] < 5 * max(
        np.sqrt(cov[3, 3]), np.median(sd) if sigma is not None else 0
    ):
        raise ValueError("weak_or_singular_line")
    pos, w, eta, _, _, _, skew = fit.x
    center_sd = max(np.sqrt(cov[0, 0]), 1e-8)
    rms = np.sqrt(np.mean(fit.fun**2))
    if sigma is not None and rms > 6:
        raise ValueError("poor_local_fit")
    return CubicLine(
        int(shell),
        float(pos),
        float(center_sd),
        float(w),
        float(skew),
        float(eta),
        float(rms),
        float(np.sqrt(shell) * wave / (2 * np.sin(np.deg2rad(pos / 2)))),
        (float(xx[0]), float(xx[-1])),
        bool(fit.active_mask.any()),
    )


def _solve(lines, wave, initial, displacement, axial, refine_zero, estimate_scatter):
    n = np.array([p.shell for p in lines])
    observed = np.array([p.two_theta_deg for p in lines])
    sigmas = np.array([p.center_sd_deg for p in lines])
    k = wave * np.sqrt(n) / 2
    npar = 1 + int(displacement or refine_zero) + int(axial)

    def residual(p, errors):
        theta = np.arcsin(k / p[0])
        predicted = np.rad2deg(2 * theta)
        if refine_zero:
            predicted += p[1]
        if displacement:
            predicted += p[1] * np.cos(theta)
        if axial:
            predicted += p[-1] / np.tan(2 * theta)
        return (predicted - observed) / errors

    lower = max(0.99 * initial, max(k) * (1 + 1e-10))
    # A robust spacing seed avoids very large scaled residuals when the
    # nominal cell is rounded but the line centers are precise.
    seed = np.median([p.apparent_a_angstrom for p in lines])
    seed = seed if lower < seed < initial * 1.01 else initial

    def solve(guess, sd):
        fit = least_squares(
            residual,
            guess,
            args=(sd,),
            loss="soft_l1",
            bounds=(
                [lower] + [-0.5] * (npar - 1),
                [initial * 1.01] + [0.5] * (npar - 1),
            ),
            x_scale="jac",
        )
        if not fit.success or fit.active_mask.any():
            raise ValueError("Unstable or bound-limited cubic cell fit")
        return fit

    errors = sigmas
    scatter = 0.0
    fit = solve([seed] + [0.0] * (npar - 1), errors)
    if estimate_scatter:
        # Allow excess line-to-line variation in quadrature. Fit the median
        # absolute standardized residual to the half-normal median, without
        # assuming that all residuals are Gaussian or deleting outliers.
        for _ in range(6):
            absolute = np.abs(fit.fun * errors)

            def excess(tau, absolute=absolute):
                return np.median(absolute / np.hypot(sigmas, tau)) - 0.6744897501960817

            new = (
                float(brentq(excess, 0.0, 2 * absolute.max()))
                if excess(0.0) > 0
                else 0.0
            )
            if abs(new - scatter) < 1e-10:
                break
            scatter = new
            errors = np.hypot(sigmas, scatter)
            fit = solve(fit.x, errors)
    # Robust local curvature and independent delete-one-shell spread are
    # conditional on nominal wavelengths and the chosen angular model.
    cov, _ = _uncertainty(fit.jac, 1.0)
    if cov is None:
        raise ValueError("Singular angular correction model")
    return fit.x, float(np.sqrt(cov[0, 0])), -fit.fun * errors, scatter


def refine_cubic(
    pattern: PowderPattern,
    *,
    a_start: float,
    wavelength: float,
    secondary_wavelength: float | None = None,
    secondary_ratio: float = 0.5,
    fwhm_deg: float = 0.11,
    displacement: bool = False,
    axial: bool = False,
    refine_zero: bool = False,
    estimate_scatter: bool = False,
    instrument_id: str | None = None,
) -> CubicFit:
    """Refine a known primitive cubic phase from local split pseudo-Voigt fits.

    Supply an indexed cell near the solution (Å), a nominal FWHM (degrees)
    and the photon wavelength(s) in Å. Both doublet positions share d. The
    optional angular terms are D cos θ or a constant zero, plus A cot(2θ)
    in degrees. Wavelength stays fixed. Use estimate_scatter to allow excess
    line-center scatter and instrument_id for a calibration on other scans.
    Inspect rejected shells and the uncertainty from deleting each line.
    """
    if (
        not np.isfinite([a_start, wavelength, fwhm_deg]).all()
        or min(a_start, wavelength, fwhm_deg) <= 0
    ):
        raise ValueError("Need positive finite starting cell, wavelength and width")
    if secondary_wavelength is not None and not (
        wavelength < secondary_wavelength <= 1.05 * wavelength
        and 0 < secondary_ratio <= 1
    ):
        raise ValueError("Invalid doublet parameters")
    if displacement and refine_zero:
        raise ValueError("Choose specimen displacement or a constant zero, not both")
    response = None
    if instrument_id is not None:
        if not isinstance(instrument_id, str) or not instrument_id.strip():
            raise ValueError("Expected a nonempty instrument and acquisition ID")
        settings = (
            "cubic/1",
            instrument_id.strip(),
            float(wavelength),
            float(secondary_wavelength or 0.0),
            float(secondary_ratio),
            float(fwhm_deg),
            displacement,
            axial,
            refine_zero,
            estimate_scatter,
            pattern.sigma is not None,
        )
        response = sha256(repr(settings).encode()).hexdigest()
    scan = sha256(pattern.intensity.astype("<f8").tobytes()).hexdigest()
    ratio = 1.0 if secondary_wavelength is None else secondary_wavelength / wavelength
    x = pattern.two_theta
    limit = 2 * a_start / wavelength * np.sin(np.deg2rad(x[-1] / 2))
    if limit > 50:
        raise ValueError("Too many cubic shells for a local fit")
    # Distinct sums of three squares. Keep one line per shell, including
    # multiple families with identical d spacings.
    shells = np.unique(np.sum(np.indices((int(limit) + 2,) * 3) ** 2, axis=0))
    shells = shells[
        (shells > 0)
        & (shells <= limit**2 * 1.007)
        & (shells < (2 * a_start / wavelength) ** 2)
    ]
    angles = 2 * np.rad2deg(np.arcsin(wavelength * np.sqrt(shells) / (2 * a_start)))
    lines, rejected = [], {}
    for shell, angle in zip(shells, angles):
        if angle < x[0]:
            continue
        try:
            line = _line(
                pattern, angle, shell, fwhm_deg, wavelength, ratio, secondary_ratio
            )
        except ValueError as exc:
            rejected[int(shell)] = str(exc)
            continue
        if lines and line.center_window_deg[0] <= lines[-1].center_window_deg[1]:
            rejected[int(shell)] = "overlapping_line_windows"
            continue
        lines.append(line)
    if len(lines) < 4 + int(displacement or refine_zero) + int(axial):
        raise ValueError("Insufficient independent cubic lines for a stable refinement")
    args = (wavelength, a_start, displacement, axial, refine_zero, estimate_scatter)
    params, sd, residual, scatter = _solve(lines, *args)
    jack = [_solve(lines[:i] + lines[i + 1 :], *args)[0][0] for i in range(len(lines))]
    warnings = []
    if any(p.shape_at_bound for p in lines):
        warnings.append("local_shape_at_bound")
    outlier_shells = tuple(
        p.shell
        for r, p in zip(residual, lines)
        if abs(r) > 5 * np.hypot(p.center_sd_deg, scatter)
    )
    if outlier_shells:
        warnings.append("outlying_line_centers")
    if rejected:
        warnings.append("rejected_shells")
    return CubicFit(
        float(params[0]),
        sd,
        float(np.sqrt(len(lines) - 1) * np.std(jack)),
        float(params[1]) if displacement else 0.0,
        float(params[-1]) if axial else 0.0,
        float(params[1]) if refine_zero else 0.0,
        scatter,
        outlier_shells,
        response,
        scan,
        float(np.sqrt(np.mean(residual**2))),
        tuple(map(float, residual)),
        tuple(lines),
        rejected,
        tuple(warnings),
    )


@dataclass(frozen=True)
class CubicScaleTransfer:
    """Same-standard check on disjoint sets of reflections, never an independent standard."""

    calibration_shells: tuple[int, ...]
    test_shells: tuple[int, ...]
    scale: float
    scale_sd: float
    test_a_before: float
    test_a_after: float
    propagated_sd: float
    corrected_line_errors: tuple[float, ...]


def check_cubic_scale(
    fit: CubicFit,
    *,
    calibration_shells: Sequence[int],
    reference_a: float,
    reference_sd: float,
) -> CubicScaleTransfer:
    """Estimate a multiplicative spacing scale on a subset and test its complement.

    No peak window is reused. The reference SD is in Å (one standard
    deviation). The propagated SD includes local scatter and reference SD,
    conditional on shared sample temperature and a uniform scale error.
    """
    if (
        not np.isfinite([reference_a, reference_sd]).all()
        or reference_a <= 0
        or reference_sd <= 0
    ):
        raise ValueError("Expected a positive reference length and standard deviation")
    if fit.displacement_deg or fit.axial_deg or fit.zero_deg:
        raise ValueError("Use local lines before fitting any shared angular correction")
    chosen = set(calibration_shells)
    lines = fit.lines
    shells = {p.shell for p in lines}
    if (
        len(chosen) != len(calibration_shells)
        or not chosen <= shells
        or len(chosen) < 2
        or len(shells - chosen) < 2
        or len(shells) != len(lines)
    ):
        raise ValueError(
            "Need two or more disjoint lines in each group and unique valid shell IDs"
        )
    if any(
        a.center_window_deg[1] >= b.center_window_deg[0]
        for a, b in itertools.pairwise(lines)
    ):
        raise ValueError("Calibration requires ordered, nonoverlapping peak windows")
    train = [p for p in lines if p.shell in chosen]
    test = [p for p in lines if p.shell not in chosen]

    def combine(group):
        a = np.array([p.apparent_a_angstrom for p in group])
        theta = np.deg2rad([p.two_theta_deg for p in group]) / 2
        sd = a * np.deg2rad([p.center_sd_deg for p in group]) / (2 * np.tan(theta))
        w = 1 / sd**2
        mean = np.average(a, weights=w)
        scale = max(1.0, np.sum(w * (a - mean) ** 2) / (len(a) - 1))
        return float(mean), float(np.sqrt(scale / np.sum(w)))

    base, base_sd = combine(train)
    target, target_sd = combine(test)
    factor = reference_a / base
    factor_sd = float(factor * np.hypot(reference_sd / reference_a, base_sd / base))
    return CubicScaleTransfer(
        tuple(p.shell for p in train),
        tuple(p.shell for p in test),
        factor,
        factor_sd,
        target,
        target * factor,
        float(np.hypot(factor * target_sd, target * factor_sd)),
        tuple(p.apparent_a_angstrom * factor - reference_a for p in test),
    )
