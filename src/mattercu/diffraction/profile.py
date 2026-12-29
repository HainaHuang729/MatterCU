"""Monochromatic, constant-width Gaussian powder profiles on a supplied 2θ grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mattercu.constants import validate_data_category

from .forward import Reflection, powder_reflections
from .structure import PowderStructure

_FWHM_PER_SIGMA = np.sqrt(8 * np.log(2))
_CUTOFF_SIGMA = 8.0
_TAIL_FWHM = _CUTOFF_SIGMA / _FWHM_PER_SIGMA


def _grid(values) -> np.ndarray:
    x = np.array(values, dtype=float, copy=True)
    if (
        x.ndim != 1
        or len(x) < 2
        or not np.isfinite(x).all()
        or x[0] <= 0
        or x[-1] >= 180
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("Expected increasing 2θ in (0, 180) degrees with at least two points")
    x.setflags(write=False)
    return x


@dataclass(frozen=True)
class PowderPattern:
    """Point intensities with optional absolute standard deviations, all on the same grid."""

    two_theta: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray | None = None
    data_category: str = "synthetic"

    def __post_init__(self):
        validate_data_category(self.data_category)
        object.__setattr__(self, "two_theta", _grid(self.two_theta))
        for name in ("intensity", "sigma"):
            if name == "sigma" and self.sigma is None:
                continue
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.shape != self.two_theta.shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite with one value per 2θ point")
            if name == "sigma" and np.any(values <= 0):
                raise ValueError("sigma values must be positive")
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @classmethod
    def read(cls, path: str | Path, *, data_category: str | None = None) -> PowderPattern:
        """Read whitespace-delimited XY/XYE. E is a standard deviation, not a weight."""
        with Path(path).open(encoding="utf-8-sig") as stream:
            first = stream.readline().strip()
            if first.startswith("# data_category:"):
                declared = first.partition(":")[2].strip()
                if data_category is not None and data_category != declared:
                    raise ValueError("Supplied data category conflicts with the XY/XYE header")
                data_category = declared
            stream.seek(0)
            columns = np.loadtxt(stream, ndmin=2).T
        if len(columns) not in (2, 3):
            raise ValueError("Expected XY or XYE columns: 2θ, intensity, optional sigma")
        category = "unverified_prediction" if data_category is None else data_category
        return cls(*columns, data_category=category)

    def write(self, path: str | Path) -> None:
        columns = [self.two_theta, self.intensity]
        header = f"data_category: {self.data_category}\ntwo_theta_deg intensity"
        if self.sigma is not None:
            columns.append(self.sigma)
            header += " sigma"
        np.savetxt(path, np.column_stack(columns), header=header)


def _profile_lines(structure, x, wavelength, fwhm_deg, zero_deg):
    if not np.isfinite([fwhm_deg, zero_deg]).all() or fwhm_deg <= 0:
        raise ValueError("A finite zero shift and a positive finite FWHM are required")
    # Include tails from reflections just outside the sampled interval.
    pad = _TAIL_FWHM * fwhm_deg
    limits = (max(0.0, x[0] - zero_deg - pad), min(179.999999, x[-1] - zero_deg + pad))
    return powder_reflections(structure, wavelength=wavelength, two_theta_range=limits)


def _gaussian_sum(x: np.ndarray, lines: Sequence[Reflection], fwhm_deg: float, zero_deg: float):
    """Area-normalized kernels, no renormalization at scan edges or sampled maxima."""
    sigma = fwhm_deg / _FWHM_PER_SIGMA
    radius = sigma * _CUTOFF_SIGMA
    y = np.zeros_like(x)
    for line in lines:
        center = line.two_theta + zero_deg
        start, stop = x.searchsorted([center - radius, center + radius])
        z = (x[start:stop] - center) / sigma
        y[start:stop] += line.intensity * np.exp(-0.5 * z**2)
    return y / (np.sqrt(2 * np.pi) * sigma)


def simulate_pattern(
    structure: PowderStructure,
    two_theta,
    *,
    wavelength: float = 1.5406,
    fwhm_deg: float = 0.15,
    zero_deg: float = 0.0,
    scale: float = 1.0,
    background: float = 0.0,
) -> PowderPattern:
    """Simulate a synthetic pattern. Positive zero_deg moves every peak to larger 2θ."""
    x = _grid(two_theta)
    if not np.isfinite([scale, background]).all() or scale < 0:
        raise ValueError("Scale must be finite and nonnegative, background finite")
    lines = _profile_lines(structure, x, wavelength, fwhm_deg, zero_deg)
    y = _gaussian_sum(x, lines, fwhm_deg, zero_deg)
    return PowderPattern(x, scale * y + background, data_category="synthetic")
