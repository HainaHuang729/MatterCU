"""Assign measured powder peak positions to lines from a supplied candidate cell."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from .forward import Reflection


@dataclass(frozen=True)
class PeakMatch:
    """One assignment with zero-based input indices and observed minus calculated 2θ."""

    observed_index: int
    observed_two_theta: float
    reflection_index: int
    reflection: Reflection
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
    unmatched_reflections: tuple[Reflection, ...]
    tolerance_deg: float

    @property
    def rms_error_deg(self) -> float | None:
        """Root mean square angular error over assigned pairs only."""
        if not self.matches:
            return None
        return hypot(*(m.residual_deg for m in self.matches)) / sqrt(len(self.matches))


def match_peaks(
    observed_two_theta: Iterable[float],
    reflections: Iterable[Reflection],
    *,
    tolerance_deg: float = 0.1,
) -> PeakMatchResult:
    """Maximize the number of one-to-one matches, then minimize total absolute error.

    The inclusive tolerance applies to 2θ in degrees. Each supplied line counts
    once, including lines with multiple coincident hkls. Intensities are ignored.
    The dense assignment is limited to four million observation–line pairs.
    This checks an existing candidate and cannot identify a phase or infer a cell.
    """
    if not np.isfinite(tolerance_deg) or tolerance_deg < 0:
        raise ValueError("tolerance_deg must be finite and nonnegative")
    lines = tuple(reflections)
    obs = np.asarray(tuple(observed_two_theta), dtype=float)
    calc = np.asarray([line.two_theta for line in lines], dtype=float)
    for angles in (obs, calc):
        if angles.ndim != 1 or not np.all((angles > 0) & (angles <= 180)):
            raise ValueError("2θ must be one-dimensional with angles in (0, 180] degrees")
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
    rows, cols = rows[keep], cols[keep]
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
    )
