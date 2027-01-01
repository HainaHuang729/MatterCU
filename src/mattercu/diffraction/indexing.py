"""Peak detection, supplied-cell tests and bounded high-symmetry powder indexing."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import combinations, product
from math import exp, hypot, prod, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .forward import Reflection, powder_reflections
from .profile import PowderPattern
from .structure import PowderStructure


@dataclass(frozen=True)
class DetectedPeak:
    """A local maximum and its apparent width at half prominence, in degrees."""

    two_theta: float
    intensity: float
    prominence: float
    fwhm_deg: float
    unresolved: bool


def detect_peaks(
    pattern: PowderPattern,
    *,
    min_prominence: float | None = None,
    min_separation_deg: float = 0.1,
) -> tuple[DetectedPeak, ...]:
    """Locate maxima on a possibly nonuniform angular grid without deconvolution.

    An explicit prominence is in intensity units. Otherwise require at least
    0.25% of the scan range and eight times the supplied point uncertainty
    or a robust estimate of noise from first differences. A quadratic vertex
    gives a subgrid location. Widths approximate FWHM for isolated peaks.
    """
    x, y = pattern.two_theta, pattern.intensity
    if not np.isfinite(min_separation_deg) or min_separation_deg < 0:
        raise ValueError("min_separation_deg must be finite and nonnegative")
    if min_prominence is None:
        sigma = pattern.sigma
        if sigma is None:
            delta = np.diff(y)
            sigma = np.median(np.abs(delta - np.median(delta))) / (0.67449 * sqrt(2))
        min_prominence = np.maximum(0.0025 * np.ptp(y), 8 * sigma)
    elif not np.isfinite(min_prominence) or min_prominence < 0:
        raise ValueError("min_prominence must be finite and nonnegative")
    idx, props = find_peaks(y, prominence=min_prominence, width=(None, None), plateau_size=(None, None))
    if not len(idx):
        return ()
    left = x[idx] - x[idx - 1]
    right = x[idx + 1] - x[idx]
    rise = (y[idx] - y[idx - 1]) / left
    fall = (y[idx] - y[idx + 1]) / right
    curvature = (rise + fall) / (left + right)
    shift = np.divide(
        rise - left * curvature, 2 * curvature, out=np.zeros_like(rise), where=curvature > 0
    )
    plateau = props["plateau_sizes"] > 1
    middle = (x[props["left_edges"]] + x[props["right_edges"]]) / 2
    centers = np.where(plateau, middle, x[idx] + shift)
    heights = np.where(plateau, y[idx], y[idx] + curvature * shift**2)
    width = np.diff(np.interp([props["left_ips"], props["right_ips"]], np.arange(len(x)), x), axis=0)[0]
    # Keep the most prominent peak within the exclusion radius, in degrees.
    # Mark unresolved neighbors even if one was suppressed by this operation.
    gaps = np.diff(centers)
    close = gaps < np.maximum(min_separation_deg, np.maximum(width[1:], width[:-1]))
    unresolved = (
        plateau
        | (props["widths"] < 2)
        | np.r_[False, close]
        | np.r_[close, False]
        | (centers - x[0] < width)
        | (x[-1] - centers < width)
    )
    keep = np.zeros(len(idx), dtype=bool)
    blocked = np.zeros(len(idx), dtype=bool)
    for i in np.argsort(-props["prominences"], kind="stable"):
        if not blocked[i]:
            keep[i] = True
            lo = np.searchsorted(centers, centers[i] - min_separation_deg, side="right")
            hi = np.searchsorted(centers, centers[i] + min_separation_deg)
            blocked[lo:hi] = True
    return tuple(
        DetectedPeak(
            float(centers[i]),
            float(heights[i]),
            float(props["prominences"][i]),
            float(width[i]),
            bool(unresolved[i]),
        )
        for i in np.flatnonzero(keep)
    )


@dataclass(frozen=True)
class MetricLine:
    """Allowed line for a trial lattice. No atomic basis or intensity is inferred."""

    two_theta: float
    d_spacing: float
    hkls: tuple[tuple[int, int, int], ...]
    intensity: None = None

    @property
    def multiplicity(self) -> int:
        return len(self.hkls)


@dataclass(frozen=True)
class PeakMatch:
    """One pair with raw observed angle, ideal line and zero-corrected residual."""

    observed_index: int
    observed_two_theta: float
    reflection_index: int
    reflection: Reflection | MetricLine
    residual_deg: float
    alternative_reflection_indices: tuple[int, ...]
    competing_observed_indices: tuple[int, ...]

    @property
    def ambiguous(self) -> bool:
        """Another pair is locally possible, even if the global optimum is unique."""
        return bool(self.alternative_reflection_indices or self.competing_observed_indices)


@dataclass(frozen=True)
class PeakMatchResult:
    """Assignments and unpaired inputs, each in original input order."""

    matches: tuple[PeakMatch, ...]
    unmatched_observed: tuple[float, ...]
    unmatched_reflections: tuple[Reflection | MetricLine, ...]
    tolerance_deg: float
    zero_deg: float = 0.0

    @property
    def rms_error_deg(self) -> float | None:
        """Root mean square angular error over assigned pairs only."""
        if not self.matches:
            return None
        return hypot(*(m.residual_deg for m in self.matches)) / sqrt(len(self.matches))


def match_peaks(
    observed_two_theta: Iterable[float],
    reflections: Iterable[Reflection | MetricLine],
    *,
    tolerance_deg: float = 0.1,
    zero_deg: float = 0.0,
) -> PeakMatchResult:
    """Maximize the number of one-to-one matches, then minimize total absolute error.

    A positive zero_deg places calculated lines at higher measured angles.
    The inclusive tolerance applies to 2θ in degrees. Each supplied line counts
    once, including lines with multiple coincident hkls. Intensities are ignored.
    The dense assignment is limited to four million observation–line pairs.
    This checks an existing candidate and cannot identify a phase or infer a cell.
    """
    if not np.isfinite(tolerance_deg) or tolerance_deg < 0:
        raise ValueError("tolerance_deg must be finite and nonnegative")
    if not np.isfinite(zero_deg):
        raise ValueError("zero_deg must be finite")
    lines = tuple(reflections)
    obs = np.asarray(tuple(observed_two_theta), dtype=float)
    calc = np.asarray([line.two_theta for line in lines], dtype=float)
    for angles in (obs, calc):
        if angles.ndim != 1 or not np.all((angles > 0) & (angles <= 180)):
            raise ValueError("2θ must be one-dimensional with angles in (0, 180] degrees")
    calc += zero_deg
    rows, cols, valid = _assign(obs, calc, tolerance_deg)
    matches = tuple(
        PeakMatch(
            observed_index=int(i),
            observed_two_theta=float(obs[i]),
            reflection_index=int(j),
            reflection=lines[j],
            residual_deg=float(obs[i] - calc[j]),
            alternative_reflection_indices=tuple(int(k) for k in np.flatnonzero(valid[i]) if k != j),
            competing_observed_indices=tuple(int(k) for k in np.flatnonzero(valid[:, j]) if k != i),
        )
        for i, j in zip(rows, cols)
    )
    return PeakMatchResult(
        matches=matches,
        unmatched_observed=tuple(np.delete(obs, rows).tolist()),
        unmatched_reflections=tuple(lines[j] for j in np.delete(np.arange(len(lines)), cols)),
        tolerance_deg=float(tolerance_deg),
        zero_deg=float(zero_deg),
    )


def _assign(obs, calc, tolerance_deg):
    if obs.size * calc.size > 4_000_000:
        raise ValueError("Too many peak pairs for dense assignment. Reduce the angular range.")
    # Compare around the lower angle to keep decimal boundaries such as 20.0 + 0.1.
    low = np.minimum(obs[:, None], calc)
    valid = np.maximum(obs[:, None], calc) <= low + tolerance_deg
    del low
    # A single forbidden pair costs more than the sum of all possible valid errors.
    cost = np.abs(obs[:, None] - calc)
    cost[~valid] = 180.0 * (min(valid.shape) + 1)
    rows, cols = linear_sum_assignment(cost)
    keep = valid[rows, cols]
    return rows[keep], cols[keep], valid


@dataclass(frozen=True)
class CellCandidate:
    """Cell lengths (Å), angles (degrees) and a position-only ranking in [0, 1]."""

    name: str
    a: float
    b: float
    c: float
    angles_deg: tuple[float, float, float]
    score: float
    coverage: float
    completeness: float
    rms_error_deg: float | None
    assignments: PeakMatchResult
    warnings: tuple[str, ...]


def _window(observed, two_theta_range, wavelength, tolerance, zero):
    lo, hi = map(float, two_theta_range)
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be positive and finite")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance_deg must be positive and finite for ranking")
    if not 0 <= lo < hi < 180 or not np.isfinite(zero):
        raise ValueError("Expected finite zero_deg and 0 <= MIN < MAX < 180 degrees")
    obs = np.asarray(tuple(observed), dtype=float)
    if obs.ndim != 1 or not len(obs) or not np.all((lo <= obs) & (obs <= hi) & (obs > 0)):
        raise ValueError("Provide observed peaks inside the measured two_theta_range")
    if not np.all((obs - zero > 0) & (obs - zero < 180)):
        raise ValueError("The zero correction places observed peaks outside (0, 180) degrees")
    return obs, (max(0.0, lo - zero), min(179.999999, hi - zero))


def _candidate(name, lengths, angles, matches):
    n = len(matches.matches)
    n_obs = n + len(matches.unmatched_observed)
    n_calc = n + len(matches.unmatched_reflections)
    rms = matches.rms_error_deg
    score = (
        0.0 if rms is None else 2 * n / (n_obs + n_calc) * exp(-0.5 * (rms / matches.tolerance_deg) ** 2)
    )
    warnings = []
    if n < 4:
        warnings.append("few_matches")
    if matches.unmatched_observed:
        warnings.append("unindexed_peaks")
    if any(m.ambiguous for m in matches.matches):
        warnings.append("ambiguous_assignments")
    if n < n_calc / 2:
        warnings.append("many_unobserved_lines")
    return CellCandidate(
        name,
        *map(float, lengths),
        tuple(map(float, angles)),
        score,
        n / n_obs,
        n / max(1, n_calc),
        rms,
        matches,
        tuple(warnings),
    )


def _rank(candidates):
    ordered = sorted(candidates, key=lambda item: (-item.score, -item.coverage, item.name))
    if len(ordered) >= 2 and ordered[0].score - ordered[1].score < 0.02:
        ordered[0] = replace(ordered[0], warnings=(*ordered[0].warnings, "competing_cells"))
    return tuple(ordered)


def compare_cells(
    observed_two_theta: Iterable[float],
    candidates: Mapping[str, PowderStructure],
    *,
    wavelength: float = 1.5406,
    two_theta_range: tuple[float, float] = (10.0, 90.0),
    tolerance_deg: float = 0.1,
    zero_deg: float = 0.0,
    min_relative_intensity: float = 0.01,
) -> tuple[CellCandidate, ...]:
    """Compare each supplied crystal independently using all observed peaks.

    Supply measured angles and scan limits. The known zero offset is subtracted
    once. Weak calculated lines below the specified fraction of the strongest
    integrated line in the window are omitted before one-to-one assignment.
    """
    obs, limits = _window(observed_two_theta, two_theta_range, wavelength, tolerance_deg, zero_deg)
    if not candidates:
        raise ValueError("Supply at least one candidate structure")
    if not 0 <= min_relative_intensity <= 1:
        raise ValueError("min_relative_intensity must be between 0 and 1")
    results = []
    for name, crystal in candidates.items():
        lines = powder_reflections(crystal, wavelength=wavelength, two_theta_range=limits)
        threshold = min_relative_intensity * max((r.intensity for r in lines), default=0.0)
        strong = [r for r in lines if r.intensity >= threshold]
        matches = match_peaks(obs, strong, tolerance_deg=tolerance_deg, zero_deg=zero_deg)
        lengths = np.linalg.norm(crystal.lattice, axis=1)
        axes = crystal.lattice / lengths[:, None]
        cosines = (axes @ axes.T)[[1, 2, 0], [2, 0, 1]]
        angles = np.degrees(np.arccos(cosines.clip(-1, 1)))
        results.append(_candidate(name, lengths, angles, matches))
    return _rank(results)


_SYSTEMS = ("cubic", "bcc", "fcc", "diamond", "tetragonal", "bct", "hexagonal", "hcp")
_HEX_SYSTEMS = frozenset({"hexagonal", "hcp"})


def _families(system, limits, max_inv_d):
    """Group unsigned triples sharing the same reciprocal-metric coefficients."""
    a_max, c_max = limits[1, 0], limits[1, -1]
    is_hex = system in _HEX_SYSTEMS
    h_max = int(a_max * max_inv_d * (1 + 1e-12)) + 1
    c_count = int(c_max * max_inv_d * (1 + 1e-12)) + 1
    shape = (h_max, h_max, c_count)
    if prod(shape) > 200_000:
        raise ValueError("Index search too large. Reduce the cell bounds or angular range.")
    families = {}
    if is_hex:
        for h in range(h_max):
            for k in range(h + 1):
                hk = h * h + h * k + k * k
                base = (4.0 / 3.0) * hk / a_max**2
                if base > max_inv_d**2 * (1 + 1e-12):
                    break
                for ell in range(c_count):
                    if h + k + ell == 0:
                        continue
                    if system == "hcp" and (h + 2 * k) % 3 == 0 and ell % 2 == 1:
                        continue
                    if base + ell**2 / c_max**2 > max_inv_d**2 * (1 + 1e-12):
                        break
                    families.setdefault((hk, ell * ell), []).append((h, k, ell))
    else:
        for h, k, ell in product(*(range(n) for n in shape)):
            total = h + k + ell
            if total == 0 or (system in ("bcc", "bct") and total % 2):
                continue
            if system in ("fcc", "diamond") and not (h % 2 == k % 2 == ell % 2):
                continue
            if system == "diamond" and total % 4 == 2:
                continue  # even FCC reflections with h+k+l = 4n+2
            if (h * h + k * k) / a_max**2 + ell**2 / c_max**2 > max_inv_d**2 * (1 + 1e-12):
                continue
            coeff = (h * h + k * k, ell * ell) if limits.shape[1] == 2 else (h * h + k * k + ell * ell,)
            families.setdefault(coeff, []).append((h, k, ell))
    if len(families) > 2048:
        raise ValueError("Too many line families. Reduce the cell bounds or angular range.")
    return np.asarray(list(families), dtype=float), list(families.values())


def _seeds(terms, q, bounds):
    """Solve short lists of measured 1/d² values against trial integer indices."""
    if terms.shape[1] == 1:
        seeds = (q[:24, None] / terms[:, 0]).reshape(-1, 1)
    else:
        # Two distinct peaks determine a and c only for independent equations.
        short = terms[(terms[:, 0] <= 16) & (terms[:, 1] <= 64)]
        i, j = np.where(short[:, None, 0] * short[:, 1] != short[:, None, 1] * short[:, 0])
        if not len(i):
            return np.empty((0, 2))
        inverses = np.linalg.inv(np.stack([short[i], short[j]], axis=1))
        pairs = np.asarray(list(combinations(q[:8], 2)))
        seeds = (pairs @ inverses.transpose(0, 2, 1)).reshape(-1, 2)
    # Allow a small edge margin for noisy measurements. All accepted cells
    # and subsequent local refinements are clipped to the requested bounds.
    inside = (seeds >= 0.99 * bounds[0]) & (seeds <= 1.01 * bounds[1])
    seeds = seeds[inside.all(axis=1)].clip(*bounds)
    if not len(seeds):
        return seeds
    # Group nearby hypotheses in relative parameter space. Retain the
    # strongest support first when the pair enumeration is very large.
    _, first, votes = np.unique(
        np.round(np.log(seeds) * 5000), axis=0, return_index=True, return_counts=True
    )
    return seeds[first[np.argsort(-votes, kind="stable")[:8192]]]


def _angles(inv_d2, wavelength):
    return np.degrees(2 * np.arcsin(np.minimum(1, np.sqrt(inv_d2) * (wavelength / 2))))


def _shortlist(seeds, terms, angles, window, wavelength, tolerance):
    """Screen trial cells in batches, rewarding distinct observed peak hits."""
    midpoints = (angles[:-1] + angles[1:]) / 2
    scores = np.zeros(len(seeds))
    step = max(1, 131072 // len(terms))
    for offset in range(0, len(seeds), step):
        sl = slice(offset, offset + step)
        predicted = _angles(seeds[sl] @ terms.T, wavelength)
        visible = (predicted >= window[0]) & (predicted <= window[1])
        nearest = np.searchsorted(midpoints, predicted)
        distance = (predicted - angles[nearest]) / (2 * tolerance)
        weights = np.exp(-0.5 * distance**2) * visible
        # A dense reciprocal lattice should not gain repeated credit for
        # predicting multiple lines close to the same observed peak.
        hits = np.zeros((len(predicted), len(angles)))
        np.maximum.at(hits, (np.arange(len(predicted))[:, None], nearest), weights)
        scores[sl] = 2 * hits.sum(axis=1) / (len(angles) + visible.sum(axis=1))
    return seeds[np.argsort(-scores, kind="stable")[:24]]


def _lines(terms, metric, window, wavelength):
    q = terms @ metric
    positions = _angles(q, wavelength)
    active = np.flatnonzero((positions >= window[0]) & (positions <= window[1]))
    ordered = active[np.argsort(q[active])]
    breaks = 1 + np.flatnonzero(np.diff(q[ordered]) > 1e-10 * q[ordered[:-1]])
    groups = np.split(ordered, breaks) if len(ordered) else []
    indices = np.array([g[0] for g in groups], dtype=int)
    return positions[indices], indices, groups


def _refine_metric(seed, terms, bounds, angles, window, wavelength, tolerance):
    """Alternate one-to-one assignments with bounded angular Gauss-Newton steps."""
    metric = seed
    for factor in (3, 1.5, 1, 1, 1):
        predicted, indices, _ = _lines(terms, metric, window, wavelength)
        rows, cols, _ = _assign(angles, predicted, factor * tolerance)
        if len(rows) < len(seed) + 2:
            return None
        # d(2theta_rad)/d(1/d²) = lambda² / (2 sin(2theta)).
        derivative = np.degrees(wavelength**2 / (2 * np.sin(np.radians(predicted[cols]))))
        jac = terms[indices[cols]] * derivative[:, None]
        dx, _, rank, _ = np.linalg.lstsq(jac, angles[rows] - predicted[cols], rcond=None)
        if rank < len(seed):
            return None
        metric = (metric + dx).clip(*bounds)
        if factor == 1 and np.all(np.abs(dx) <= 1e-10 * metric):
            break
    return metric


def _hex_hk_orbit(h: int, k: int) -> set[tuple[int, int]]:
    """Return the exact 6-fold + mirror in-plane hexagonal orbit preserving h² + hk + k²."""
    pairs = {
        (h, k),
        (-k, h + k),
        (-h - k, h),
        (-h, -k),
        (k, -h - k),
        (h + k, -h),
        (k, h),
        (-h, h + k),
        (-h - k, k),
        (-k, -h),
        (h, -h - k),
        (h + k, -k),
    }
    return pairs


def _metric_lines(terms, families, metric, window, wavelength, *, hexagonal: bool = False):
    positions, indices, groups = _lines(terms, metric, window, wavelength)
    lines = []
    for angle, idx, group in zip(positions, indices, groups):
        signed: set[tuple[int, int, int]] = set()
        for family in group:
            for h, k, ell in families[family]:
                l_vals = (-ell, ell) if ell else (0,)
                if hexagonal:
                    for hh, kk in _hex_hk_orbit(h, k):
                        for ll in l_vals:
                            signed.add((hh, kk, ll))
                else:
                    for hkl in product(*[(-v, v) if v else (0,) for v in (h, k, ell)]):
                        signed.add(hkl)
        lines.append(MetricLine(float(angle), 1 / sqrt(terms[idx] @ metric), tuple(sorted(signed))))
    return lines


def index_peaks(
    observed_two_theta: Iterable[float],
    *,
    wavelength: float = 1.5406,
    two_theta_range: tuple[float, float] = (10.0, 90.0),
    tolerance_deg: float = 0.1,
    zero_deg: float = 0.0,
    a_range: tuple[float, float] = (2.0, 10.0),
    c_range: tuple[float, float] = (2.0, 15.0),
    systems: Iterable[str] = ("cubic", "bcc", "fcc", "diamond", "tetragonal", "hexagonal", "hcp"),
    max_results: int = 5,
) -> tuple[CellCandidate, ...]:
    """Propose bounded cubic, tetragonal, or hexagonal cells without a supplied structure.

    Input angles and scan limits are measured 2θ. At least three distinct
    observations are required for cubic candidates and four for tetragonal or
    hexagonal. Optional bct and hcp filters model body-centered tetragonal and
    hexagonal close-packed systematic absences. See diffraction_indexing.md for
    seed limits and score assumptions. An empty tuple means no admissible
    candidate was found by this search. Results do not establish space group,
    phase identity, atomic coordinates, or uniqueness.
    """
    obs, window = _window(observed_two_theta, two_theta_range, wavelength, tolerance_deg, zero_deg)
    angles = np.unique(obs) - zero_deg
    if not 3 <= len(obs) <= 256 or len(angles) != len(obs):
        raise ValueError("Blind indexing requires 3–256 distinct observed peaks")
    if not isinstance(max_results, (int, np.integer)) or not 1 <= max_results <= 50:
        raise ValueError("max_results must be an integer between 1 and 50")
    systems = tuple(dict.fromkeys(systems))
    if not systems or not set(systems).issubset(_SYSTEMS):
        raise ValueError(f"systems must contain one or more of {_SYSTEMS}")
    ranges = np.asarray([a_range, c_range], dtype=float).T
    if (
        ranges.shape != (2, 2)
        or not np.isfinite(ranges).all()
        or np.any(ranges <= 0)
        or not np.all(ranges[0] < ranges[1])
    ):
        raise ValueError("Expected positive increasing length bounds a_range and c_range")
    q = (2 * np.sin(np.radians(angles / 2)) / wavelength) ** 2
    max_inv_d = 2 * np.sin(np.radians(window[1] / 2)) / wavelength
    results = []
    for system in systems:
        is_hex = system in _HEX_SYSTEMS
        dimensions = 2 if (system in ("tetragonal", "bct") or is_hex) else 1
        limits = ranges[:, :dimensions]
        bounds = 1 / limits[::-1] ** 2
        if is_hex:
            bounds = bounds.copy()
            bounds[:, 0] *= 4.0 / 3.0
        terms, families = _families(system, limits, max_inv_d)
        if len(terms) < dimensions + 2 or len(angles) < dimensions + 2:
            continue
        seeds = _seeds(terms, q, bounds)
        seen = []
        for seed in _shortlist(seeds, terms, angles, window, wavelength, tolerance_deg):
            metric = _refine_metric(seed, terms, bounds, angles, window, wavelength, tolerance_deg)
            if metric is None or any(np.allclose(metric, prev, rtol=1e-5, atol=0) for prev in seen):
                continue
            seen.append(metric)
            lines = _metric_lines(terms, families, metric, window, wavelength, hexagonal=is_hex)
            pairs = match_peaks(obs, lines, tolerance_deg=tolerance_deg, zero_deg=zero_deg)
            if len(pairs.matches) < dimensions + 2:
                continue
            if is_hex:
                a_len = sqrt(4.0 / (3.0 * float(metric[0])))
                c_len = 1.0 / sqrt(float(metric[1]))
                lengths = (a_len, a_len, c_len)
                angles_deg = (90.0, 90.0, 120.0)
            else:
                lengths = tuple(1 / np.sqrt(metric[[0, 0, -1]]))
                angles_deg = (90.0, 90.0, 90.0)
            item = _candidate(system, lengths, angles_deg, pairs)
            if np.any(np.isclose(metric, bounds, atol=0, rtol=1e-6)):
                item = replace(item, warnings=(*item.warnings, "bound_limited"))
            results.append(item)
    return _rank(results)[:max_results]
