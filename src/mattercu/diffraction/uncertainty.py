"""Transfer correlated cell measurements to sample-constrained (Mode C) inversion."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mattercu.constants import validate_data_category
from mattercu.contracts.prediction_config import ProvenanceViolationError

if TYPE_CHECKING:
    from mattercu.inference.joint_inversion import (
        AuxiliaryProbeMeasurement,
        JointInversionPrior,
        JointInversionResult,
    )

    from .refinement import ProfileFit


_ANGLES = ("alpha", "beta", "gamma")
_CELL = ("a", "b", "c", *_ANGLES)
CellModel = Callable[[dict[str, float]], Mapping[str, float]]


def _validate_cell(names, values):
    if values.shape != (len(names),) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Expected one finite positive cell value per name")
    angles = [value for name, value in zip(names, values) if name in _ANGLES]
    if any(v >= 180 for v in angles):
        raise ValueError("Cell angles must be in (0, 180) degrees")
    if len(angles) == 3:
        a, b, c = np.cos(np.deg2rad(angles))
        if 1 + 2 * a * b * c - a * a - b * b - c * c <= 1e-12:
            raise ValueError("Angles do not define a positive-volume cell")


def _cell_modes(cov):
    # Normalize first so that switching a unit convention cannot hide a
    # small but genuinely independent variance behind a large angular one.
    var = np.diag(cov)
    if np.any(var < 0) or not np.any(var > 0) or np.any(cov[var == 0] != 0):
        raise ValueError("Cell covariance must be nonzero positive semidefinite")
    scale = np.sqrt(np.where(var > 0, var, 1.0))
    eig, basis = np.linalg.eigh(cov / np.outer(scale, scale))
    tol = eig[-1] * 1e-12
    if eig[0] < -tol:
        raise ValueError("Cell covariance must be positive semidefinite")
    active = eig > tol
    projected = basis.T / scale
    null = projected[~active]
    if len(null):
        null = null / np.linalg.norm(null, axis=1, keepdims=True)
    return projected[active] / np.sqrt(eig[active, None]), null


@dataclass(frozen=True, eq=False)
class CellEstimate:
    """Direct cell parameters in Å and degrees, with covariance in the same order.

    Use from_rietveld to check the refinement status and diagnostics.
    A singular covariance can represent symmetry constraints or a shared scale.
    """

    names: tuple[str, ...]
    values: np.ndarray
    covariance: np.ndarray
    source_id: str
    data_category: str

    def __post_init__(self):
        names = tuple(self.names)
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names) <= set(_CELL)
            or isinstance(self.names, str)
        ):
            raise ValueError(f"Cell names must be distinct entries from {_CELL}")
        if not self.source_id.strip():
            raise ValueError("A cell source_id is required")
        validate_data_category(self.data_category)
        y = np.array(self.values, dtype=float, copy=True)
        _validate_cell(names, y)
        cov = np.array(self.covariance, dtype=float, copy=True)
        if (
            cov.shape != (len(y), len(y))
            or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T, rtol=1e-10, atol=0)
        ):
            raise ValueError("Expected a finite symmetric covariance in cell parameter order")
        cov = (cov + cov.T) / 2
        _cell_modes(cov)
        y.setflags(write=False)
        cov.setflags(write=False)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "values", y)
        object.__setattr__(self, "covariance", cov)

    @classmethod
    def from_rietveld(cls, report: Mapping, phase: str, *, reviewed: bool = False) -> CellEstimate:
        """Read a completed refinement. Expose any limitations before propagating its fit covariance."""
        if report.get("status") != "completed" or phase not in report.get("cell_estimates", {}):
            raise ValueError("A completed refinement with a cell estimate for this phase is required")
        if report.get("warnings") and not reviewed:
            raise ValueError(f"Review GSAS-II diagnostics before propagation: {report['warnings']}")
        return cls(**report["cell_estimates"][phase])

    @classmethod
    def from_profile_fit(cls, fit: ProfileFit, *, source_id: str, data_category: str) -> CellEstimate:
        """Propagate the fitted common lattice multiplier to three correlated lengths."""
        if "lattice_scale" not in fit.parameters or fit.covariance is None:
            raise ValueError("A lattice_scale fit with covariance is required")
        if fit.warnings or fit.residual_peaks_deg or not fit.stages[-1].accepted:
            raise ValueError("Review unresolved profile diagnostics before using the cell")
        i = tuple(fit.parameters).index("lattice_scale")
        lengths = np.linalg.norm(fit.lattice, axis=1)
        derivative = lengths / fit.parameters["lattice_scale"]
        cov = np.outer(derivative, derivative) * fit.covariance[i, i]
        return cls(("a", "b", "c"), lengths, cov, source_id, data_category)

    def subset(self, *names: str) -> CellEstimate:
        """Marginalize over unused cell parameters without conditioning on them."""
        idx = [self.names.index(name) for name in names]
        return CellEstimate(
            names,
            self.values[idx],
            self.covariance[np.ix_(idx, idx)],
            self.source_id,
            self.data_category,
        )

    def _probes(self, predict_cell: CellModel) -> tuple[AuxiliaryProbeMeasurement, ...]:
        from mattercu.inference import AuxiliaryProbeMeasurement

        # Whiten only the supported subspace. Do not count symmetry-linked
        # dimensions multiple times or silently discard violations of exact ties.
        whitening, null = _cell_modes(self.covariance)

        def project(p, row):
            prediction = predict_cell(p)
            values = np.array([prediction[n] for n in self.names], dtype=float)
            _validate_cell(self.names, values)
            residual = values - self.values
            if np.any(np.abs(null @ residual) > 1e-10 * np.linalg.norm(self.values)):
                raise ValueError(
                    "Cell model violates a fixed or tied direction. Use a compatible subset."
                )
            return float(row @ residual)

        return tuple(
            AuxiliaryProbeMeasurement(
                f"{self.source_id}/component-{i}",
                "xrd",
                0.0,
                1.0,
                lambda p, w=row: project(p, w),
                unit="standard deviations",
            )
            for i, row in enumerate(whitening)
        )


def compare_xrd_constraints(
    prior: JointInversionPrior,
    probes: Sequence[AuxiliaryProbeMeasurement],
    cell: CellEstimate,
    *,
    predict_cell: CellModel,
    target_id: str,
    mode: str = "sample_constrained",
    seed: int = 34,
    n_samples: int = 512,
) -> tuple[JointInversionResult, JointInversionResult]:
    """Infer parameters without and with one XRD source, holding all other inputs fixed.

    Use probe names as unique source IDs. The target ID is reserved for later
    scoring. No target intensities or target-dependent calibration enter this API.
    predict_cell maps the latent parameter dictionary to named direct cell values.
    """
    from mattercu.inference import (
        VALID_AUXILIARY_PROBES,
        AuxiliaryProbeMeasurement,
        run_joint_inversion,
    )

    if mode != "sample_constrained":
        raise ProvenanceViolationError("Sample inversion is restricted to Mode C")
    independent = tuple(probes)
    if any(
        not isinstance(probe, AuxiliaryProbeMeasurement)
        or probe.probe.strip().lower() not in set(VALID_AUXILIARY_PROBES) - {"xrd"}
        or probe.correlated_group is not None
        for probe in independent
    ):
        raise ProvenanceViolationError("Use only independent non-XRD auxiliary probes")
    sources = [p.name for p in independent]
    ids = [name.strip().casefold() for name in [*sources, cell.source_id, target_id]]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ProvenanceViolationError(
            "Each source and the withheld target need distinct nonempty IDs"
        )
    if not prior.parameter_names or len(set(prior.parameter_names)) != len(prior.parameter_names):
        raise ValueError("Expected distinct prior parameter names")
    if n_samples < 64:
        raise ValueError("Importance sampling requires at least 64 draws")
    xrd = cell._probes(predict_cell)

    def infer(extra):
        result = run_joint_inversion(
            prior, independent + extra, sampler="importance_sampling", seed=seed, n_samples=n_samples
        )
        result.provenance.update(
            mode=mode,
            target_id=target_id,
            independent_source_ids=list(sources),
            xrd_source_id=cell.source_id if extra else None,
            xrd_data_category=cell.data_category if extra else None,
            xrd_covariance_rank=len(extra),
            xrd_cell_parameters=list(cell.names) if extra else [],
        )
        return result

    return infer(()), infer(xrd)
