"""Kinematic X-ray powder diffraction for an expanded unit cell."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from .structure import PowderStructure, _require_gemmi


@dataclass(frozen=True)
class Reflection:
    """One powder line, including coincident reflections and both Friedel mates."""

    two_theta: float  # degrees
    d_spacing: float  # angstroms
    hkls: tuple[tuple[int, int, int], ...]
    intensity: float  # integrated area in arbitrary units

    @property
    def multiplicity(self) -> int:
        return len(self.hkls)


def _it92_coefficients(species: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    gemmi = _require_gemmi()
    symbols, indices = np.unique(species, return_inverse=True)
    rows = []
    for symbol in symbols:
        element = gemmi.Element(str(symbol))
        # Gemmi assigns oxygen's coefficients to the unknown element X.
        if element.atomic_number == 0 or element.name != symbol or element.it92 is None:
            raise ValueError(f"No neutral-atom IT92 X-ray form factor for {symbol!r}")
        coeff = element.it92
        rows.append([*coeff.a, *coeff.b, coeff.c])
    return np.asarray(rows, dtype=float), indices


def _friedel_pairs(
    lattice: np.ndarray, g_min: float, g_max: float
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate one representative of each +/- pair, with |g| = 1/d."""
    # h_i = a_i . g, so these bounds also cover skew cells. Dividing
    # g_max by the lengths of the individual reciprocal vectors would not.
    bounds = np.floor(np.linalg.norm(lattice, axis=1) * g_max * (1 + 1e-12))
    if not np.all(np.isfinite(bounds)) or np.any(bounds > 1_000_000):
        raise ValueError("Reciprocal search too large for powder diffraction")
    bounds = bounds.astype(int)
    shape = tuple(2 * int(h) + 1 for h in bounds)
    count = prod(shape)
    if count > 2_000_000:
        raise ValueError(
            "Reciprocal search too large. Reduce the cell or the angular range."
        )
    # In a symmetric lexicographic grid the origin is the middle element.
    flat = np.arange(count // 2 + 1, count)
    hkls = np.column_stack(np.unravel_index(flat, shape)) - bounds
    lengths = np.linalg.norm(hkls @ np.linalg.inv(lattice).T, axis=1)
    keep = (lengths >= g_min * (1 - 1e-12)) & (lengths <= g_max * (1 + 1e-12))
    if np.count_nonzero(keep) > 100_000:
        raise ValueError("Too many reflections. Reduce the cell or the angular range.")
    return hkls[keep], lengths[keep]


def _structure_factors_squared(
    structure: PowderStructure,
    hkls: np.ndarray,
    lengths: np.ndarray,
    coefficients: np.ndarray,
    site_indices: np.ndarray,
    dispersion: np.ndarray | None = None,
) -> np.ndarray:
    n_sites = len(site_indices)
    if len(hkls) * n_sites > 20_000_000:
        raise ValueError(
            "Too many reflection-site pairs. Reduce the cell or the angular range."
        )
    # Bound the size of the reflection-by-site arrays. Evaluate the IT92
    # Gaussians in float64 so small lattice changes give smooth intensities.
    chunk = max(1, 131_072 // n_sites)
    result = np.empty(len(hkls))
    for start in range(0, len(hkls), chunk):
        sl = slice(start, start + chunk)
        s2 = (lengths[sl, None] / 2) ** 2
        f0 = np.column_stack(
            [np.exp(-s2 * row[4:8]) @ row[:4] + row[8] for row in coefficients]
        )
        if dispersion is not None:
            f0 = f0 + dispersion
        weights = (
            f0[:, site_indices] * structure.occupancies * np.exp(-s2 * structure.b_iso)
        )
        phases = 2j * np.pi * (hkls[sl] @ structure.frac_coords.T)
        wave = np.exp(phases)
        amplitude = np.abs(np.sum(weights * wave, axis=1))
        if dispersion is not None:
            # f'' breaks Friedel symmetry. Average the intensities, not the
            # amplitudes, before accounting for both signs in the line area.
            mate = np.abs(np.sum(weights * wave.conj(), axis=1))
            amplitude = np.hypot(amplitude, mate) / np.sqrt(2.0)
        # Remove numerical remnants of destructive interference, without
        # imposing a peak-height cutoff relative to unrelated strong lines.
        amplitude[amplitude <= 1e-12 * np.abs(weights).sum(axis=1)] = 0.0
        result[sl] = amplitude**2
    return result


def powder_reflections(
    structure: PowderStructure,
    *,
    wavelength: float = 1.5406,
    two_theta_range: tuple[float, float] = (10.0, 90.0),
    anomalous: bool = False,
    monochromator_two_theta_deg: float = 0.0,
) -> list[Reflection]:
    """Calculate unnormalized integrated lines of a randomly oriented powder.

    Wavelength and lattice vectors are in angstroms. The inclusive 2θ window
    is in degrees. For each signed hkl the amplitude is the coherent sum of
    occupancy × neutral IT92 f₀(s) × exp(-B_iso s²) × exp(2πi hkl·x) over
    fractional sites, with s = sin(θ)/λ. Optionally add Gemmi Cromer–Liberman
    f' + i f'' at the photon energy. The Bragg–Brentano factor is
    (1 + cos²(2θ_m) cos²(2θ)) / (sin²(θ) cos(θ)), with a monochromator
    scattering angle 2θ_m (zero for unpolarized). A constant scale is left
    to the caller. Absorption, texture and profile broadening are excluded.

    Only numerical degeneracies are merged. Intensities of distinct hkl
    add incoherently even for accidental coincidences. A window with no
    allowed reflections yields an empty list.
    """
    wavelength = float(wavelength)
    lo, hi = map(float, two_theta_range)
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be positive and finite")
    if not 0 <= lo < hi < 180:
        raise ValueError(
            "two_theta_range must satisfy 0 <= lower < upper < 180 degrees"
        )
    if not 0 <= monochromator_two_theta_deg < 180:
        raise ValueError("Monochromator scattering angle must be in [0, 180) degrees")
    sin_limits = np.sin(np.deg2rad([lo, hi]) / 2)
    if sin_limits[1] >= 2 * wavelength:
        raise ValueError(
            "IT92 form factors require sin(theta)/wavelength < 2 inverse angstroms"
        )
    coefficients, indices = _it92_coefficients(structure.species)
    hkls, lengths = _friedel_pairs(structure.lattice, *(2 * sin_limits / wavelength))
    dispersion = None
    if anomalous:
        gemmi = _require_gemmi()
        energy_ev = 12398.419843320026 / wavelength
        dispersion = np.array(
            [
                complex(
                    *gemmi.cromer_liberman(
                        gemmi.Element(str(s)).atomic_number, energy_ev
                    )
                )
                for s in np.unique(structure.species)
            ]
        )
        if not np.isfinite(dispersion).all():
            raise ValueError(
                "Nonfinite dispersion corrections at the specified wavelength"
            )
    f2 = _structure_factors_squared(
        structure, hkls, lengths, coefficients, indices, dispersion
    )
    sin_theta = lengths * wavelength / 2
    keep = np.flatnonzero((f2 > 0) & (sin_theta < 1))
    if not len(keep):
        return []
    order = keep[np.argsort(lengths[keep])]
    lengths, hkls = lengths[order], hkls[order]
    sin2 = sin_theta[order] ** 2
    polarization = np.cos(np.deg2rad(monochromator_two_theta_deg)) ** 2
    lp = (1 + polarization * (1 - 2 * sin2) ** 2) / (sin2 * np.sqrt(1 - sin2))
    areas = 2 * f2[order] * lp  # Sum the two Friedel mates.

    starts = np.r_[0, 1 + np.flatnonzero(np.diff(lengths) > 1e-12 * lengths[:-1])]
    totals = np.add.reduceat(areas, starts)
    # The area-weighted center keeps the first moment continuous when
    # strain or a change of lattice symmetry splits a line during fitting.
    centers = np.add.reduceat(lengths * areas, starts) / totals
    angles = np.rad2deg(2 * np.arcsin(centers * wavelength / 2))
    lines = []
    for start, stop, angle, g, area in zip(
        starts, [*starts[1:], len(hkls)], angles, centers, totals
    ):
        signed = []
        for h, k, ell in hkls[start:stop].tolist():
            signed.extend(((h, k, ell), (-h, -k, -ell)))
        lines.append(
            Reflection(float(angle), float(1 / g), tuple(sorted(signed)), float(area))
        )
    return lines
