"""Independent standard checks for mixture response and cubic lattice scale."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .cubic import CubicFit
from .phase_analysis import PhaseMixtureFit


@dataclass(frozen=True)
class CalibratedComposition:
    """Closure over supplied phases. Standard scatter excludes target fit error."""

    sample_id: str
    standard_ids: tuple[str, ...]
    conditional_mass_fractions: dict[str, float]
    mass_fractions: dict[str, float] | None
    calibration_jackknife_sd: dict[str, float] | None
    warnings: tuple[str, ...]


def _closure(raw, factors):
    corrected = raw * factors
    return corrected / corrected.sum(axis=-1, keepdims=True)


def _estimate(raw, references):
    # Only relative sensitivity is identifiable. Hold phase zero at unity.
    def errors(p):
        return (_closure(raw, np.exp(np.r_[0.0, p])) - references).ravel()

    fit = least_squares(
        errors, np.zeros(raw.shape[1] - 1), bounds=(-np.log(10), np.log(10))
    )
    if (
        not fit.success
        or np.any(fit.active_mask)
        or np.linalg.matrix_rank(fit.jac) < len(fit.x)
    ):
        raise ValueError("Singular or bound-limited phase response calibration")
    return tuple(map(float, np.exp(np.r_[0.0, fit.x])))


def _vector(fit):
    if not fit.response_id or not fit.scan_id:
        raise ValueError("Fit with an instrument ID before calibrating")
    if any(not p.supported or p.conditional_mass_fraction is None for p in fit.phases):
        raise ValueError("Calibration needs identifiable, supported phases")
    values = np.array([p.conditional_mass_fraction for p in fit.phases])
    if (
        not np.isfinite(values).all()
        or np.any(values <= 0)
        or not np.isclose(values.sum(), 1.0)
    ):
        raise ValueError("Expected a positive closed composition")
    return values


def _key(label):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("A nonempty sample ID is required")
    return label.strip().casefold()


@dataclass(frozen=True)
class PhaseResponseCalibration:
    """Instrument and phase-specific multipliers learned from standards only."""

    names: tuple[str, ...]
    response_id: str
    standard_ids: tuple[str, ...]
    scan_ids: tuple[str, ...]
    factors: tuple[float, ...]
    jackknife_factors: tuple[tuple[float, ...], ...]

    @classmethod
    def from_standards(
        cls, standards: Mapping[str, tuple[PhaseMixtureFit, Mapping[str, float]]]
    ) -> PhaseResponseCalibration:
        """Require separate, reportable scans and weighed fractions in [0, 1]."""
        if len(standards) < 2:
            raise ValueError("Supply at least two independent weighed standards")
        first = next(iter(standards.values()))[0]
        names = tuple(p.name for p in first.phases)
        if len(names) < 2:
            raise ValueError("At least two phases are required")
        scan_ids, sample_ids, raw, weighed = [], set(), [], []
        for label, (fit, reference) in standards.items():
            vector = _vector(fit)
            if any(p.mass_fraction is None for p in fit.phases):
                raise ValueError("Withheld fits cannot serve as standards")
            if (
                fit.response_id != first.response_id
                or tuple(p.name for p in fit.phases) != names
            ):
                raise ValueError(
                    "Use the same instrument, settings, grid and ordered structures"
                )
            if _key(label) in sample_ids or fit.scan_id in scan_ids:
                raise ValueError("Duplicate sample ID or standard scan")
            if set(reference) != set(names):
                raise ValueError("Expected a weighed fraction for every phase")
            values = np.array([reference[name] for name in names], dtype=float)
            if (
                values.shape != vector.shape
                or not np.isfinite(values).all()
                or np.any(values <= 0)
                or abs(values.sum() - 1.0) > 0.0005
            ):
                raise ValueError(
                    "Weighed fractions must be positive and sum to one within rounding"
                )
            raw.append(vector)
            weighed.append(values / values.sum())
            sample_ids.add(_key(label))
            scan_ids.append(fit.scan_id)
        raw, weighed = np.array(raw), np.array(weighed)
        jackknife = ()
        if len(raw) > 2:
            jackknife = tuple(
                _estimate(np.delete(raw, i, 0), np.delete(weighed, i, 0))
                for i in range(len(raw))
            )
        return cls(
            names,
            first.response_id,
            tuple(standards),
            tuple(scan_ids),
            _estimate(raw, weighed),
            jackknife,
        )

    def apply(self, fit: PhaseMixtureFit, *, sample_id: str) -> CalibratedComposition:
        """Apply frozen factors without target labels. Preserve every withholding decision."""
        raw = _vector(fit)
        if (
            _key(sample_id) in set(map(_key, self.standard_ids))
            or fit.scan_id in self.scan_ids
        ):
            raise ValueError("The target must be independent of all standards")
        if (
            self.response_id != fit.response_id
            or tuple(p.name for p in fit.phases) != self.names
        ):
            raise ValueError(
                "Incompatible instrument, settings, grid or ordered structures"
            )
        fractions = dict(zip(self.names, map(float, _closure(raw, self.factors))))
        scatter = None
        if self.jackknife_factors:
            estimates = _closure(raw, np.asarray(self.jackknife_factors))
            sd = np.sqrt(len(estimates) - 1) * np.std(estimates, axis=0)
            scatter = dict(zip(self.names, map(float, sd)))
        reportable = all(p.mass_fraction is not None for p in fit.phases)
        return CalibratedComposition(
            sample_id,
            self.standard_ids,
            fractions,
            fractions.copy() if reportable else None,
            scatter,
            fit.warnings,
        )


@dataclass(frozen=True)
class CalibratedCell:
    """Transferred lattice parameter. SD is conditional on a common scale error."""

    sample_id: str
    standard_ids: tuple[str, ...]
    a_angstrom: float
    propagated_sd_angstrom: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class CubicScaleCalibration:
    """Spacing scale fitted on separate preparations of a certified material.

    Group replicate preparations under the same physical sample ID and give
    each group equal weight. Supply the reference at the measurement
    temperature. The reference uncertainty is shared across all standards.
    Matching acquisition IDs must denote unchanged optics and temperature
    conditions. The user is responsible for checking these assumptions.
    """

    response_id: str
    standard_ids: tuple[str, ...]
    scan_ids: tuple[str, ...]
    group_means_angstrom: tuple[float, ...]
    scale: float
    scale_sd: float

    @classmethod
    def from_standards(
        cls,
        standards: Mapping[str, Sequence[CubicFit]],
        *,
        reference_a: float,
        reference_sd: float,
    ) -> CubicScaleCalibration:
        if len(standards) < 2:
            raise ValueError("Supply at least two independent standard groups")
        if (
            not np.isfinite([reference_a, reference_sd]).all()
            or min(reference_a, reference_sd) <= 0
        ):
            raise ValueError(
                "Expected a positive reference length and standard deviation in Å"
            )
        response = None
        seen, scans, centers, errors = set(), [], [], []
        for label, group in standards.items():
            key = _key(label)
            if not group or key in seen:
                raise ValueError(
                    "Supply distinct sample IDs with at least one scan per group"
                )
            seen.add(key)
            for fit in group:
                if (
                    not fit.response_id
                    or response is not None
                    and fit.response_id != response
                ):
                    raise ValueError(
                        "Use the same explicit instrument ID, wavelengths and model"
                    )
                if fit.scan_id in scans:
                    raise ValueError("Duplicate standard scan")
                response = fit.response_id
                scans.append(fit.scan_id)
            centers.append(float(np.mean([f.a_angstrom for f in group])))
            errors.append(
                np.linalg.norm(
                    [max(f.local_sd_angstrom, f.jackknife_sd_angstrom) for f in group]
                )
                / len(group)
            )
        mean = float(np.mean(centers))
        # Group spread already includes measurement noise. Floor the SD
        # of the mean with the contribution from the individual fits.
        sd = max(
            np.std(centers, ddof=1) / np.sqrt(len(centers)),
            np.linalg.norm(errors) / len(centers),
        )
        scale = reference_a / mean
        scale_sd = float(scale * np.hypot(reference_sd / reference_a, sd / mean))
        return cls(
            response, tuple(standards), tuple(scans), tuple(centers), scale, scale_sd
        )

    def apply(self, fit: CubicFit, *, sample_id: str) -> CalibratedCell:
        """Scale an independent measurement without using its reference value."""
        if (
            _key(sample_id) in set(map(_key, self.standard_ids))
            or fit.scan_id in self.scan_ids
        ):
            raise ValueError("The target must be independent of all standards")
        if self.response_id != fit.response_id:
            raise ValueError("Incompatible instrument, wavelengths or angular model")
        sd = max(fit.local_sd_angstrom, fit.jackknife_sd_angstrom)
        propagated = float(np.hypot(self.scale * sd, fit.a_angstrom * self.scale_sd))
        return CalibratedCell(
            sample_id,
            self.standard_ids,
            fit.a_angstrom * self.scale,
            propagated,
            fit.warnings,
        )
