"""Multi-fidelity surrogates for native RIXS spectra on a common energy grid."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, dataclass, field, is_dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from mattercu.rixs.evaluation import FrozenExperimentalBenchmark
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.records import OutOfDistributionError, ValidatedModelRecord
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.uncertainty.gp import GaussianProcessSurrogate


FidelityTier = Literal["low", "medium", "high"]
ExcitationChannel = Literal["local_dd_ct", "bilayer_dd_ct", "low_energy_magnon"]


class IncompatibleFidelityError(ValueError):
    """The two native solvers cannot represent the same spectral observable."""


class SplitLeakageError(ValueError):
    """Design coordinates or material identities violate the held-out split."""


def _grid(values: np.ndarray, name: str) -> np.ndarray:
    grid = np.asarray(values, dtype=np.float64)
    if (grid.ndim != 1 or not grid.size or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError(f"{name} must be a finite, strictly increasing 1D energy grid")
    return grid


def _readonly_array(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FidelitySpec:
    """Declare a solver, its supported excitation channels and sampled energy axes."""

    tier: FidelityTier
    model_kind: str
    supported_channels: tuple[ExcitationChannel, ...]
    eloss_ev: np.ndarray
    ominc_ev: np.ndarray
    provenance: str
    purpose: Literal["production", "synthetic_benchmark"] = "production"
    model_hash: str = ""
    input_hash: str = ""
    material: str = ""
    domain: str = ""
    observable_definition: str = "intrinsic RIXS intensity"
    validated_records: tuple[ValidatedModelRecord, ...] = ()

    @property
    def observable_key(self):
        return canonical_hash([self.observable_definition, self.eloss_ev, self.ominc_ev])

    def __post_init__(self) -> None:
        if self.purpose not in ("production", "synthetic_benchmark"):
            raise ValueError("Unknown fidelity purpose")
        if self.tier not in ("low", "medium", "high"):
            raise ValueError(f"Unknown fidelity tier {self.tier!r}")
        channels = tuple(self.supported_channels)
        if not channels or set(channels) - {"local_dd_ct", "bilayer_dd_ct", "low_energy_magnon"}:
            raise ValueError(f"Invalid supported_channels {channels!r}")
        if not self.model_kind.strip() or not self.provenance.strip():
            raise ValueError("model_kind and provenance must be nonempty")
        object.__setattr__(self, "supported_channels", channels)
        for name in ("eloss_ev", "ominc_ev"):
            object.__setattr__(self, name, _readonly_array(_grid(getattr(self, name), name)))


def validate_fidelity_compatibility(
    base_spec: FidelitySpec, high_spec: FidelitySpec, target_channel: ExcitationChannel,
) -> None:
    """Require both solvers to compute the requested channel on identical energy axes."""
    for spec in (base_spec, high_spec):
        if (target_channel not in spec.supported_channels
                or (spec.model_kind == "lswt" and target_channel != "low_energy_magnon")):
            raise IncompatibleFidelityError(f"{spec.model_kind} cannot supply channel {target_channel!r}")
    for name in ("eloss_ev", "ominc_ev"):
        if not np.array_equal(getattr(base_spec, name), getattr(high_spec, name)):
            raise IncompatibleFidelityError(f"{name} differs between fidelities")


@dataclass(frozen=True)
class ParameterBounds:
    """Parameter order and native-unit limits for the unit-cube design transform."""

    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        names = tuple(self.names)
        lo, hi = _readonly_array(self.lower), _readonly_array(self.upper)
        if (not names or len(set(names)) != len(names) or lo.shape != (len(names),)
                or hi.shape != lo.shape or not np.isfinite(lo).all()
                or not np.isfinite(hi).all() or np.any(lo >= hi)):
            raise ValueError("Supply unique parameter names and finite 1D bounds with lower < upper")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    def normalize(self, X: np.ndarray) -> np.ndarray:
        """Express parameter vectors in fractions of each physical parameter range."""
        x = np.asarray(X, dtype=np.float64)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.names) or not np.isfinite(x).all():
            raise ValueError("Expected finite parameter vectors in the declared parameter order")
        return (x - self.lower) / (self.upper - self.lower)


def generate_qmc_design(
    bounds: ParameterBounds, n_samples: int, method: Literal["sobol", "lhs"] = "sobol",
    seed: int = 42,
) -> np.ndarray:
    """Generate a reproducible scrambled Sobol prefix or Latin hypercube design."""
    if not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    dimension = len(bounds.names)
    if method == "sobol":
        exponent = (int(n_samples) - 1).bit_length()
        unit = qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(exponent)[:n_samples]
    elif method == "lhs":
        unit = qmc.LatinHypercube(d=dimension, seed=seed).random(n_samples)
    else:
        raise ValueError(f"Unknown design method {method!r}")
    return qmc.scale(unit, bounds.lower, bounds.upper)


def _validate_provenance(provenance: str, split: str) -> None:
    """Reject target-fit or measured RIXS labels, including established config origins."""
    if not isinstance(provenance, str) or not provenance.strip():
        raise ProvenanceViolationError(f"{split} requires an explicit spectrum provenance")
    label = provenance.casefold().replace("-", "_").replace(" ", "_")
    spectral = any(word in label for word in ("rixs", "spectrum", "spectra"))
    measured = any(word in label for word in ("experiment", "measured", "measurement"))
    if (spectral and ("target" in label or measured)
            or label in {"reproduction_or_calibration", "published_experiment"}
            or "target_experiment" in label or "target_derived" in label or "target_fit" in label):
        raise ProvenanceViolationError(f"{split} uses a forbidden target or experimental source: {provenance!r}")


@dataclass(frozen=True)
class SplitIsolationContract:
    """Check split isolation before fitting and before scoring a frozen holdout.

    Distances are Euclidean after scaling each parameter by its declared range.
    The inclusive holdout box uses physical coordinates. Material labels may be
    supplied per sample or as a single material name for the entire split.
    """

    bounds: ParameterBounds
    min_separation: float = 0.0
    holdout_materials: tuple[str, ...] = ()
    holdout_box: tuple[np.ndarray, np.ndarray] | None = None
    active_parameters: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.min_separation) or self.min_separation < 0:
            raise ValueError("min_separation must be finite and nonnegative")
        materials = self.holdout_materials
        if self.active_parameters is not None:
            active = tuple(self.active_parameters)
            if not active or len(active) != len(set(active)) or set(active)-set(self.bounds.names):
                raise ValueError("Invalid active parameter names")
            object.__setattr__(self, "active_parameters", active)
        object.__setattr__(self, "holdout_materials", (materials,) if isinstance(materials, str) else tuple(materials))
        if self.holdout_box is not None:
            lo, hi = (_readonly_array(v) for v in self.holdout_box)
            if (lo.shape != self.bounds.lower.shape or hi.shape != lo.shape
                    or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi)):
                raise ValueError("holdout_box requires physical lower and upper coordinates for every parameter")
            object.__setattr__(self, "holdout_box", (lo, hi))

    def validate(
        self, X_train: np.ndarray, X_cal: np.ndarray | None = None,
        X_holdout: np.ndarray | None = None, *,
        training_provenance: str = "native_solver_simulation",
        calibration_provenance: str = "native_solver_simulation",
        train_materials: Sequence[str] | str | None = None,
        calibration_materials: Sequence[str] | str | None = None,
        test_materials: Sequence[str] | str | None = None,
        X_pool=None, X_tune=None, pool_materials=None, tuning_materials=None, within_material_holdout=False,
    ) -> dict[str, int | float | None]:
        """Audit disjoint coordinate hashes, holdout distance and declared material/region isolation."""
        _validate_provenance(training_provenance, "training")
        _validate_provenance(calibration_provenance, "calibration")
        dimension = len(self.bounds.names)
        designs: list[np.ndarray] = []
        seen = set()
        columns = [self.bounds.names.index(k) for k in (self.active_parameters or self.bounds.names)]
        for name, raw, labels in (("training", X_train, train_materials), ("calibration", X_cal, calibration_materials),
                                  ("holdout", X_holdout, test_materials), ("acquisition pool", X_pool, pool_materials),
                                  ("tuning", X_tune, tuning_materials)):
            x = np.empty((0, dimension)) if raw is None else np.asarray(raw, dtype=np.float64)
            if x.ndim != 2 or (name == "training" and not len(x)):
                raise ValueError(f"{name} must be a design matrix with one row per sample")
            unit = self.bounds.normalize(x)[:, columns]
            names = _labels(labels, len(x))
            rows = {(label, *row) for label, row in zip(names, unit)}
            if len(rows) != len(unit) or rows.intersection(seen):
                raise SplitLeakageError(f"Duplicate normalized parameter row in {name} or across splits")
            seen.update(rows)
            designs.append(unit)
            if self.holdout_box is not None:
                lo, hi = self.holdout_box
                inside = np.all((x >= lo) & (x <= hi), axis=1)
                if (name == "holdout" and not inside.all()) or (name != "holdout" and inside.any()):
                    raise SplitLeakageError(f"{name} violates the reserved holdout box")

        train, cal, holdout, pool, tune = designs
        minimum = None
        if len(holdout):
            nearest, _ = cKDTree(np.vstack((train, cal, pool, tune))).query(holdout)
            minimum = float(nearest.min())
            if minimum < self.min_separation:
                raise SplitLeakageError(f"Holdout distance {minimum:g} falls below {self.min_separation:g}")

        def materials(labels: Sequence[str] | str | None, n: int) -> set[str]:
            if labels is None:
                return set()
            if isinstance(labels, str):
                return {labels} if n else set()
            if len(labels) != n:
                raise ValueError("Supply one material label per design row, or one string for the entire split")
            return set(labels)

        test_names = materials(test_materials, len(holdout))
        reserved = set(self.holdout_materials)
        if reserved and not test_names.issubset(reserved):
            raise SplitLeakageError("Holdout rows have materials outside the declared holdout set")
        # A within-material interpolation test reserves active coordinates. Materials
        # seen only on the test side are still entirely excluded from acquisition.
        reserved.update(test_names-materials(train_materials, len(train)) if within_material_holdout else test_names)
        if reserved:
            for labels, design in ((train_materials, train), (calibration_materials, cal),
                                   (pool_materials, pool), (tuning_materials, tune)):
                if len(design) and labels is None:
                    raise SplitLeakageError("Material isolation requires labels for training and calibration rows")
                if reserved.intersection(materials(labels, len(design))):
                    raise SplitLeakageError("A held-out material occurs in training, calibration, tuning or acquisition pool")
        return {"n_train": len(train), "n_cal": len(cal), "n_holdout": len(holdout),
                "n_pool": len(pool), "n_tune": len(tune), "min_holdout_distance": minimum}


def _spectra_batch(spectra: np.ndarray) -> np.ndarray:
    values = np.asarray(spectra, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if (values.ndim not in (2, 3) or not values.size or not np.isfinite(values).all()
            or np.any(values < 0.0)):
        raise ValueError("Expected a nonempty batch of finite nonnegative RIXS cuts or maps")
    if np.any(values.reshape(len(values), -1).max(axis=1) == 0):
        raise ValueError("Each spectrum must have positive spectral weight")
    return values


def _dominant_peaks(
    spectra: np.ndarray, eloss_ev: np.ndarray, peak_window: tuple[float, float] | None = None,
) -> np.ndarray:
    """Dominant grid-peak energy for each loss cut, with NaN for a dark cut."""
    loss = _grid(eloss_ev, "eloss_ev")
    values = np.asarray(spectra, dtype=np.float64)
    if values.shape[-1] != len(loss):
        raise ValueError("Spectrum loss axis does not match eloss_ev")
    if peak_window is not None:
        mask = (loss >= peak_window[0]) & (loss <= peak_window[1])
        if not mask.any():
            raise ValueError("No loss bins fall inside peak_window")
        values, loss = values[..., mask], loss[mask]
    return np.where(values.max(axis=-1) > 0, loss[values.argmax(axis=-1)], np.nan)


def _spectral_metrics(
    reference: np.ndarray, prediction: np.ndarray, eloss_ev: np.ndarray,
    peak_window: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Measure cut-wise peak displacement, per-sample integrated weight and intensity error.

    The optional peak window affects only peak positions. Loss integrals use
    the trapezoidal rule and sum over incident energies. L-infinity is divided
    by the largest reference intensity across the entire batch.
    """
    ref, pred = _spectra_batch(reference), _spectra_batch(prediction)
    if ref.shape != pred.shape:
        raise ValueError("Reference and predicted spectra must have matching shapes")
    peaks = _dominant_peaks(ref, eloss_ev, peak_window)
    delta = 1000 * np.abs(_dominant_peaks(pred, eloss_ev, peak_window) - peaks)[np.isfinite(peaks)]
    if not len(delta) or not np.all(np.isfinite(delta)):
        raise ValueError("A reference or predicted spectrum has no peak in the requested window")
    loss = np.asarray(eloss_ev, dtype=np.float64)

    def weights(values: np.ndarray) -> np.ndarray:
        area = trapezoid(values, loss, axis=-1) if len(loss) > 1 else values[..., 0]
        return area.reshape(len(values), -1).sum(axis=1)

    native_area = weights(ref)
    error = pred - ref
    return {"peak_mae_mev": float(delta.mean()), "peak_max_mev": float(delta.max()),
            "rel_area_error": float(np.mean(np.abs(weights(pred) - native_area) / native_area)),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "norm_linf_error": float(np.max(np.abs(error)) / ref.max())}


@dataclass
class PhysicsConstrainedSpectralRepresentation:
    """Log-intensity PCA for a batch of loss cuts or incident-energy/loss maps.

    The positive intensity scale defaults to the median positive training bin.
    Both the scale and PCA basis are fitted using only the supplied fit batch.
    Encoding and decoding preserve a leading sample dimension.
    """

    n_components: int = 8
    scale: float | None = None
    grid_shape: tuple[int, ...] = field(init=False, default=())
    mean_: np.ndarray = field(init=False, repr=False)
    components_: np.ndarray = field(init=False, repr=False)
    _specified_scale: float | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.n_components, (int, np.integer)) or self.n_components <= 0:
            raise ValueError("n_components must be a positive integer")
        if self.scale is not None and (not np.isfinite(self.scale) or self.scale <= 0):
            raise ValueError("Spectral intensity scale must be finite and positive")
        self._specified_scale = self.scale

    def fit(self, spectra: np.ndarray) -> PhysicsConstrainedSpectralRepresentation:
        """Fit a centered truncated SVD of log1p(I / scale) on the training sample axis."""
        batch = _spectra_batch(spectra)
        scale = self._specified_scale
        if scale is None:
            scale = float(np.median(batch[batch > 0]))
        log_values = np.log1p(batch.reshape(len(batch), -1) / scale)
        mean = log_values.mean(axis=0)
        _, _, vt = np.linalg.svd(log_values - mean, full_matrices=False)
        self.grid_shape, self.scale, self.mean_ = batch.shape[1:], scale, mean
        self.components_ = vt[:min(self.n_components, max(1, len(batch) - 1))].copy()
        return self

    def encode(self, spectra: np.ndarray) -> np.ndarray:
        """Project nonnegative cuts/maps onto the training log-intensity components."""
        if not self.grid_shape or self.scale is None:
            raise RuntimeError("Fit the representation before encoding spectra")
        values = np.asarray(spectra, dtype=np.float64)
        if values.shape == self.grid_shape:
            values = values[None, ...]
        batch = _spectra_batch(values)
        if batch.shape[1:] != self.grid_shape:
            raise ValueError(f"Spectra must have grid_shape {self.grid_shape}")
        return (np.log1p(batch.reshape(len(batch), -1) / self.scale) - self.mean_) @ self.components_.T

    def decode(self, latents: np.ndarray) -> np.ndarray:
        """Invert PCA and log1p, projecting small negative intensity estimates to zero."""
        if not self.grid_shape or self.scale is None:
            raise RuntimeError("Fit the representation before decoding latents")
        z = np.atleast_2d(np.asarray(latents, dtype=np.float64))
        if z.ndim != 2 or z.shape[1] != len(self.components_) or not np.isfinite(z).all():
            raise ValueError("Expected a finite vector of fitted PCA coefficients per sample")
        log_values = self.mean_ + z @ self.components_
        intensities = self.scale * np.expm1(np.maximum(log_values, 0.0))
        return intensities.reshape((len(z), *self.grid_shape))

    def reconstruction_metrics(self, spectra: np.ndarray, eloss_ev: np.ndarray) -> dict[str, float]:
        """Compare original and decoded spectra in physical intensity and energy units."""
        reference = np.asarray(spectra)
        if reference.shape == self.grid_shape:
            reference = reference[None, ...]
        metrics = _spectral_metrics(reference, self.decode(self.encode(reference)), eloss_ev)
        return {key: metrics[key] for key in ("peak_mae_mev", "peak_max_mev", "rel_area_error", "norm_linf_error")}


class ResMLPBackbone:
    """Tanh residual network with deterministic full-batch L-BFGS training.

    Each hidden block adds tanh(h W + b) to its input. Targets are
    standardized by mode, and L2 regularization applies only to weights.
    """

    def __init__(self, hidden_width: int = 16, n_blocks: int = 1, max_iter: int = 100,
                 l2: float = 2e-4, seed: int = 42) -> None:
        if hidden_width < 1 or n_blocks < 0 or max_iter < 1 or l2 < 0:
            raise ValueError("Invalid network width, depth, regularization or iteration count")
        self.hidden_width, self.n_blocks = hidden_width, n_blocks
        self.max_iter, self.l2, self.seed = max_iter, l2, seed
        self.weights: list[np.ndarray] = []

    def _forward(self, X: np.ndarray, weights: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        hidden = [np.tanh(X @ weights[0] + weights[1])]
        updates = []
        for i in range(self.n_blocks):
            index = 2 * (i + 1)
            update = np.tanh(hidden[-1] @ weights[index] + weights[index + 1])
            updates.append(update)
            hidden.append(hidden[-1] + update)
        return hidden[-1] @ weights[-2] + weights[-1], hidden, updates

    def fit(self, X: np.ndarray, Y: np.ndarray) -> ResMLPBackbone:
        """Fit all weights and biases by exact reverse-mode differentiation."""
        x, y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if (x.ndim != 2 or y.ndim != 2 or len(x) == 0 or len(y) != len(x)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected finite aligned input and target matrices")
        self.y_mean = y.mean(axis=0)
        self.y_scale = np.maximum(y.std(axis=0), 1e-12)
        targets = (y - self.y_mean) / self.y_scale
        rng = np.random.Generator(np.random.Philox(self.seed))
        dims = [x.shape[1], *([self.hidden_width] * (1 + self.n_blocks)), y.shape[1]]
        weights = []
        for fan_in, fan_out in zip(dims, dims[1:]):
            weights.extend([rng.normal(0, 1 / np.sqrt(fan_in), (fan_in, fan_out)), np.zeros(fan_out)])
        shapes = [a.shape for a in weights]
        offsets = np.cumsum([0] + [a.size for a in weights])

        def unpack(flat: np.ndarray) -> list[np.ndarray]:
            return [flat[start:end].reshape(shape) for start, end, shape in zip(offsets, offsets[1:], shapes)]

        def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
            params = unpack(flat)
            output, hidden, updates = self._forward(x, params)
            errors = output - targets
            loss = 0.5 * (np.sum(errors ** 2) / len(x) + self.l2 * sum(np.sum(w ** 2) for w in params[::2]))
            delta = errors / len(x)
            grads = [np.empty_like(p) for p in params]
            grads[-2] = hidden[-1].T @ delta + self.l2 * params[-2]
            grads[-1] = delta.sum(axis=0)
            delta = delta @ params[-2].T
            for i in reversed(range(self.n_blocks)):
                index = 2 * (i + 1)
                update_delta = delta * (1 - updates[i] ** 2)
                grads[index] = hidden[i].T @ update_delta + self.l2 * params[index]
                grads[index + 1] = update_delta.sum(axis=0)
                delta = delta + update_delta @ params[index].T
            delta *= 1 - hidden[0] ** 2
            grads[0] = x.T @ delta + self.l2 * params[0]
            grads[1] = delta.sum(axis=0)
            return float(loss), np.concatenate([g.ravel() for g in grads])

        result = minimize(objective, np.concatenate([w.ravel() for w in weights]), jac=True,
                          method="L-BFGS-B", options={"maxiter": self.max_iter, "ftol": 1e-11})
        if not np.isfinite(result.fun):
            raise RuntimeError("Non-finite ResMLP loss")
        self.weights = unpack(result.x)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the predicted correction in original latent units."""
        if not self.weights:
            raise RuntimeError("Fit the backbone before prediction")
        output, _, _ = self._forward(np.atleast_2d(X), self.weights)
        return self.y_mean + output * self.y_scale


class LocalARDGPResidual:
    """One Matérn-5/2 posterior per latent, optionally conditioned on local neighbors.

    In local mode, a deterministic training subset estimates ARD hyperparameters.
    Each query then conditions those kernels on its own k nearest training points.
    Coordinates supplied by the emulator are normalized by the parameter bounds.
    """

    def __init__(self, local_k: int = 32, seed: int = 42) -> None:
        if local_k < 2:
            raise ValueError("local_k must be at least two")
        self.local_k, self.seed = local_k, seed
        self.models: list[GaussianProcessSurrogate] = []

    def fit(self, X: np.ndarray, residuals: np.ndarray) -> LocalARDGPResidual:
        """Learn the ARD lengthscales and condition the reference GPs."""
        x, y = np.asarray(X, dtype=float), np.asarray(residuals, dtype=float)
        if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 1
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected aligned, finite GP training matrices")
        self.X = x.copy()
        self.center = y.mean(axis=0)
        self.scale = y.std(axis=0)
        self.targets = np.divide(y - self.center, self.scale, out=np.zeros_like(y), where=self.scale > 0)
        reference = self._reference()
        self.models = []
        for mode in range(y.shape[1]):
            gp = GaussianProcessSurrogate(kernel="matern52", normalize_y=False)
            gp.fit(x[reference], self.targets[reference, mode], n_restarts=1, seed=self.seed)
            self.models.append(gp)
        return self

    def _reference(self) -> np.ndarray:
        return np.linspace(0, len(self.X) - 1, min(len(self.X), self.local_k), dtype=int)

    def _condition(self, model: GaussianProcessSurrogate, mode: int, neighbors: np.ndarray) -> GaussianProcessSurrogate:
        """Condition a learned kernel on new observations in its original coordinates."""
        gp = copy(model)
        gp.X_train, gp.y_train = self.X[neighbors], self.targets[neighbors, mode]
        x = gp._scale_x(gp.X_train)
        kernel = gp._kernel_matrix(x, x, gp.signal_variance, gp.lengthscales)
        kernel.flat[::len(kernel) + 1] += gp.noise_fit + 1e-9
        gp._L_fac = cho_factor(kernel, lower=True)
        gp._alpha = cho_solve(gp._L_fac, gp.y_train)
        return gp

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior means and variances in original latent units."""
        if not self.models:
            raise RuntimeError("Fit the residual GPs before prediction")
        x = np.atleast_2d(np.asarray(X, dtype=float))
        mean, variance = np.empty((len(x), len(self.models))), np.empty((len(x), len(self.models)))
        if len(self.X) <= self.local_k:
            groups = [(None, np.arange(len(x)))]
        else:
            distances = cdist(x, self.X)
            nearest = np.argsort(distances, axis=1, kind="stable")[:, :self.local_k]
            neighborhoods, inverse = np.unique(np.sort(nearest, axis=1), axis=0, return_inverse=True)
            groups = [(idx, np.flatnonzero(inverse == i)) for i, idx in enumerate(neighborhoods)]
        for neighbors, rows in groups:
            for mode, template in enumerate(self.models):
                gp = template if neighbors is None else self._condition(template, mode, neighbors)
                mu, sd = gp.predict(x[rows])
                mean[rows, mode] = self.center[mode] + self.scale[mode] * mu
                variance[rows, mode] = (self.scale[mode] * sd) ** 2
        return mean, variance

    def _kernel_state(self) -> np.ndarray:
        """Reference GP scales and hyperparameters sufficient to rebuild every posterior."""
        return np.array([np.r_[gp._x_min, gp._x_scale, gp.lengthscales,
                               gp.signal_variance, gp.noise_fit] for gp in self.models])

    def _restore(self, kernels: np.ndarray) -> None:
        d, reference = self.X.shape[1], self._reference()
        self.models = []
        for mode, row in enumerate(kernels):
            gp = GaussianProcessSurrogate(kernel="matern52", normalize_y=False)
            gp._x_min, gp._x_scale, gp.lengthscales = row[:d], row[d:2*d], row[2*d:3*d]
            gp.signal_variance, gp.noise_fit = row[-2:]
            self.models.append(self._condition(gp, mode, reference))


def _labels(labels, n, default=""):
    if labels is None or isinstance(labels, str):
        return (default if labels is None else labels,)*n
    if len(labels) != n or not all(isinstance(s, str) and s for s in labels):
        raise ValueError("Expected a material/domain name per design row")
    return tuple(labels)


def conformal_quantile(scores, coverage):
    """Split-conformal order statistic with the extra test score at positive infinity."""
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or not np.isfinite(scores).all() or (scores < 0).any()
            or not 0 < coverage < 1):
        raise ValueError("Invalid conformal scores or coverage")
    k = ceil((len(scores)+1)*Fraction(str(coverage)))
    return np.inf if k > len(scores) else float(np.partition(scores, k-1)[k-1])


@dataclass(frozen=True)
class ValidatedNativeSolver:
    record: ValidatedModelRecord
    solve: Callable[[np.ndarray], np.ndarray]

    def __call__(self, x):
        return self.solve(x)


def _coverage_report(truth, mean, half68, low95, high95):
    from scipy.stats import binomtest
    out = {"holdout_count": len(truth), "unassisted_rmse": float(np.sqrt(np.mean((truth-mean)**2)))}
    for level, inside, width in (
        (68, abs(truth-mean) <= half68, mean+half68-np.maximum(0., mean-half68)),
        (95, (truth >= low95) & (truth <= high95), high95-low95),
    ):
        count = int(inside.reshape(len(truth), -1).all(axis=1).sum())
        ci = binomtest(count, len(truth)).proportion_ci(confidence_level=.95)
        out[f"covered_{level}"] = count
        out[f"coverage_{level}"] = count/len(truth)
        out[f"coverage_{level}_ci95"] = [ci.low, ci.high]
        w = float(np.mean(width))
        out[f"mean_interval_width_{level}"] = w if np.isfinite(w) else None
    return out


class OODGate:
    """Calibrated distance and uncertainty tests on the normalized parameter box."""

    def __init__(self, bounds: ParameterBounds) -> None:
        self.bounds = bounds

    def _distances(self, normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centered = normalized - self.center
        mahal = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", centered, self.precision, centered), 0))
        return cdist(normalized, self.training).min(axis=1), mahal

    def fit(self, X_train: np.ndarray, X_cal: np.ndarray | None,
            uncertainty_ratio: np.ndarray) -> OODGate:
        """Use calibration distances, or training leave-one-out distances without calibration."""
        self.training = self.bounds.normalize(X_train)
        self.center = self.training.mean(axis=0)
        centered = self.training - self.center
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        # A small diagonal shrinkage keeps the distance defined for thin designs.
        self.precision = np.linalg.inv(covariance + np.eye(len(self.center)) * 1e-3)
        if X_cal is None:
            distances = cdist(self.training, self.training)
            np.fill_diagonal(distances, np.inf)
            nn = distances.min(axis=1) if len(distances) > 1 else np.ones(1)
            _, mahal = self._distances(self.training)
        else:
            nn, mahal = self._distances(self.bounds.normalize(X_cal))
        # Small finite-sample margins soften the empirical support estimates.
        self.thresholds = np.maximum(1.2 * np.array([nn.max(), mahal.max(), uncertainty_ratio.max()]), 1e-12)
        return self

    def evaluate(self, X: np.ndarray, uncertainty_ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[tuple[str, ...], ...]]:
        """Return per-row OOD flags, maximum threshold ratios and triggering criteria."""
        normalized = self.bounds.normalize(X)
        nn, mahal = self._distances(normalized)
        scores = np.column_stack((nn, mahal, uncertainty_ratio)) / self.thresholds
        violation = np.maximum(-normalized, normalized - 1).max(axis=1)
        score = np.maximum(scores.max(axis=1), np.where(violation > 0, 1 + violation, 0))
        criteria = ("nearest_neighbor_distance", "mahalanobis_distance", "latent_gp_uncertainty")
        reasons = []
        for outside, row in zip(violation > 0, scores):
            labels = ["parameter_bounds"] if outside else []
            labels.extend(label for label, value in zip(criteria, row) if value > 1)
            reasons.append(tuple(labels))
        return np.array([bool(row) for row in reasons]), score, tuple(reasons)


@dataclass(frozen=True)
class EmulatorPrediction:
    """Spectral means, calibrated half-widths, provenance and per-row error budgets."""

    mean_spectra: np.ndarray
    std_spectra: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    is_ood: np.ndarray
    ood_scores: np.ndarray
    ood_reasons: tuple[tuple[str, ...], ...]
    used_native_fallback: np.ndarray
    wall_time_s: float
    provenance: tuple[str, ...]
    error_budgets: tuple[dict, ...] = ()


class MultiFidelityRIXSEmulator:
    """Autoregressive co-kriging of native RIXS spectra on compatible energy grids.

    Spectral PCA and the neural/GP regression are learned exclusively from
    training simulations. Production calibration estimates simultaneous spectral
    bands after the acquisition design freezes.
    """

    def __init__(self, bounds: ParameterBounds, high_spec: FidelitySpec, base_spec: FidelitySpec | None = None,
                 target_channel: ExcitationChannel = "bilayer_dd_ct", *, n_components: int = 8,
                 hidden_width: int = 16, n_blocks: int = 1, max_iter: int = 100, local_k: int = 32,
                 seed: int = 42, min_separation: float = 0.0,
                 split_contract: SplitIsolationContract | None = None,
                 validated_records: Sequence[ValidatedModelRecord] = ()) -> None:
        validate_fidelity_compatibility(base_spec or high_spec, high_spec, target_channel)
        for spec in (high_spec, base_spec):
            if spec is not None:
                _validate_provenance(spec.provenance, "fidelity")
        self.bounds, self.high_spec, self.base_spec = bounds, high_spec, base_spec
        self.target_channel = target_channel
        self.production = high_spec.purpose == "production"
        self.records = (*high_spec.validated_records, *validated_records)
        self.groups = {}
        self.bands = {}
        self.coverage_by_material = {}
        self.frozen = False
        if self.production:
            if high_spec.tier != "high":
                raise ValueError("Production requires a validated high tier")
            self._record(high_spec.material, high_spec.domain)
        self.split_contract = split_contract or SplitIsolationContract(bounds, min_separation=min_separation)
        contract_bounds = self.split_contract.bounds
        if (contract_bounds.names != bounds.names or not np.array_equal(contract_bounds.lower, bounds.lower)
                or not np.array_equal(contract_bounds.upper, bounds.upper)):
            raise ValueError("Split contract bounds differ from emulator bounds")
        self.representation = PhysicsConstrainedSpectralRepresentation(n_components=n_components)
        self.backbone = ResMLPBackbone(hidden_width, n_blocks, max_iter, seed=seed)
        self.gp = LocalARDGPResidual(local_k, seed)
        self.ood_gate = OODGate(bounds)

    def _record(self, material, domain, point=None, *, native=None):
        spec = self.high_spec
        for record in self.records if native is None else (native,):
            if (isinstance(record, ValidatedModelRecord) and record.purpose == spec.purpose
                    and tuple(row[0] for row in record.parameter_bounds) == self.bounds.names
                    and (record.model_hash, record.input_hash, record.material, record.domain,
                         record.channel, record.observable_definition) ==
                        (spec.model_hash, spec.input_hash, material, domain, self.target_channel, spec.observable_key)
                    and (point is None or record.covers(self.bounds.names, point))):
                return record.verify()
        raise OutOfDistributionError(f"No validated model record for {material!r}/{domain!r} and requested observable")

    def _native(self, solver, material, domain, point):
        if not self.production:
            self._record(self.high_spec.material, domain, point)
            if not callable(solver):
                raise OutOfDistributionError("No synthetic native reference solver available")
            return solver
        route = solver.get((material, domain)) if isinstance(solver, dict) else solver
        if not isinstance(route, ValidatedNativeSolver):
            raise OutOfDistributionError(f"No validated native solver for {material!r}/{domain!r}")
        self._record(material, domain, point, native=route.record)
        return route

    def _split_args(self):
        return {arg: value for group, (coords, labels) in self.groups.items()
                for arg, value in ((f"X_{group}", coords),
                                   ({"pool": "pool_materials", "tune": "tuning_materials",
                                     "holdout": "test_materials"}[group], labels))}

    def _points(self, X: np.ndarray, *, in_bounds: bool = False) -> np.ndarray:
        x = np.atleast_2d(np.asarray(X, dtype=float))
        if x.ndim != 2 or x.shape[1] != len(self.bounds.names) or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite matrix of parameter vectors")
        if in_bounds and np.any((x < self.bounds.lower) | (x > self.bounds.upper)):
            raise ValueError("Training and calibration parameters must lie within bounds")
        return x

    def _spectra(self, spectra: np.ndarray, count: int) -> np.ndarray:
        arr = np.asarray(spectra, dtype=float)
        nel, nom = len(self.high_spec.eloss_ev), len(self.high_spec.ominc_ev)
        grid = arr.shape[1:]
        if (arr.shape[:1] != (count,) or not (grid == (nom, nel) or (nom == 1 and grid == (nel,)))
                or not np.all(np.isfinite(arr)) or np.any(arr < 0)
                or np.any(arr.reshape(count, -1).sum(axis=1) <= 0)):
            raise ValueError("Expected one finite nonnegative positive-weight spectrum on the fidelity grid per point")
        return arr

    def _base_latents(self, Y_base: np.ndarray | None, count: int) -> np.ndarray | float:
        if self.base_spec is None:
            if Y_base is not None:
                raise ValueError("Single-fidelity mode does not take base spectra")
            return 0.0
        if Y_base is None:
            raise ValueError("Multi-fidelity prediction requires corresponding base spectra")
        base = self._spectra(Y_base, count)
        if base.shape[1:] != self.representation.grid_shape:
            raise ValueError("Base spectrum shape differs from fitted output shape")
        return self.representation.encode(base)

    def fit(self, X_train: np.ndarray, Y_high_train: np.ndarray, Y_base_train: np.ndarray | None = None,
            X_cal: np.ndarray | None = None, Y_high_cal: np.ndarray | None = None,
            Y_base_cal: np.ndarray | None = None, training_provenance: str = "native_solver_simulation", *,
            calibration_provenance: str = "native_solver_simulation", train_materials: Sequence[str] | None = None,
            calibration_materials: Sequence[str] | None = None, X_pool=None, pool_materials=None,
            X_tune=None, tuning_materials=None, X_holdout=None, test_materials=None) -> MultiFidelityRIXSEmulator:
        """Train on simulations and estimate uncertainty multipliers on isolated calibration rows."""
        # Keep the last fitted model usable if any stage of a refit fails.
        staged = copy(self)
        if self.frozen:
            raise ValueError("Active learning and training are frozen after independent calibration")
        staged.groups = self.groups.copy()
        if self.production:
            def keys(coords, labels):
                return {(m, *row) for m, row in zip(labels, coords)}
            train_materials = _labels(train_materials, len(X_train), self.high_spec.material)
            calibration_materials = _labels(calibration_materials, 0 if X_cal is None else len(X_cal),
                                           self.high_spec.material)
            training = keys(X_train, train_materials)
            if hasattr(self, "X_train"):
                old = keys(self.X_train, self.train_materials)
                pool = keys(*self.groups["pool"]) if "pool" in self.groups else set()
                if not old <= training or training-old-pool:
                    raise SplitLeakageError("New training labels must come from the frozen acquisition pool")
            for group, coords, labels in (("pool", X_pool, pool_materials), ("tune", X_tune, tuning_materials),
                                          ("holdout", X_holdout, test_materials)):
                if coords is not None:
                    names = _labels(labels, len(coords), self.high_spec.material)
                    if hasattr(self, "X_train") and (group not in self.groups or
                            keys(coords, names) != keys(*self.groups[group])):
                        raise SplitLeakageError(f"Cannot replace frozen {group} design")
                    staged.groups[group] = (_readonly_array(self._points(coords)), names)
            if "holdout" not in staged.groups:
                raise SplitLeakageError("Freeze the blind holdout design before using production labels")
            if hasattr(self, "X_train") and "pool" in staged.groups:
                coords, labels = staged.groups["pool"]
                keep = [(name, *row) not in training for name, row in zip(labels, coords)]
                staged.groups["pool"] = (_readonly_array(coords[keep]), tuple(np.asarray(labels)[keep]))
        staged.representation = copy(self.representation)
        staged.backbone = copy(self.backbone)
        staged.gp = copy(self.gp)
        staged.ood_gate = copy(self.ood_gate)
        staged._fit(X_train, Y_high_train, Y_base_train, X_cal, Y_high_cal, Y_base_cal,
                    training_provenance, calibration_provenance, train_materials, calibration_materials)
        self.__dict__ = staged.__dict__
        return self

    def _fit(self, X_train: np.ndarray, Y_high_train: np.ndarray, Y_base_train: np.ndarray | None,
             X_cal: np.ndarray | None, Y_high_cal: np.ndarray | None, Y_base_cal: np.ndarray | None,
             training_provenance: str, calibration_provenance: str, train_materials: Sequence[str] | None,
             calibration_materials: Sequence[str] | None) -> None:
        x = self._points(X_train, in_bounds=True)
        xc = None if X_cal is None else self._points(X_cal, in_bounds=True)
        self.split_contract.validate(x, xc, training_provenance=training_provenance,
                                     calibration_provenance=calibration_provenance, train_materials=train_materials,
                                     calibration_materials=calibration_materials, within_material_holdout=self.production,
                                     **self._split_args())
        if self.production:
            designs = [(x, train_materials)]
            if "pool" in self.groups:
                designs.append(self.groups["pool"])
            for coords, names in designs:
                if coords is not None:
                    for row, material in zip(coords, names):
                        self._record(material, self.high_spec.domain, row)
        if (xc is None) != (Y_high_cal is None) or (xc is None and Y_base_cal is not None):
            raise ValueError("Calibration coordinates and high spectra must be provided together")
        y = self._spectra(Y_high_train, len(x))
        self.representation.fit(y)
        z = self.representation.encode(y)
        base = self._base_latents(Y_base_train, len(x))
        self.rho = np.zeros(z.shape[1])
        if self.base_spec is not None:
            # Centered per-mode co-kriging coefficients, weakly shrunk toward identity.
            centered_base = base - np.mean(base, axis=0)
            regularization = 0.05 * np.sum((z - z.mean(axis=0)) ** 2, axis=0) + 1e-15
            self.rho = np.clip((np.sum(centered_base * (z - z.mean(axis=0)), axis=0) + regularization)
                               / (np.sum(centered_base ** 2, axis=0) + regularization), -3., 3.)
        u = self.bounds.normalize(x)
        correction = z - self.rho * base
        self.backbone.fit(2 * u - 1, correction)
        self.gp.fit(u, correction - self.backbone.predict(2 * u - 1))
        self.latent_scale = np.maximum(np.std(z, axis=0), 1e-12)
        reconstruction = self.representation.decode(z)
        self.reconstruction_sd = np.sqrt(np.mean((y - reconstruction) ** 2, axis=0))
        self.reconstruction_sd = np.maximum(self.reconstruction_sd, max(float(y.max()) * 1e-12, np.finfo(float).tiny))
        self.multiplier_68, self.multiplier_95 = 1., 1.96
        gate_design = xc
        if self.production:
            gate_design = self.groups.get("tune", (None,))[0]
            gate_x = x if gate_design is None else gate_design
            gate_ratios = self._uncertainty_ratio(self.gp.predict(self.bounds.normalize(gate_x))[1])
        elif xc is not None:
            ratios, gp_var = self._standardized_errors(xc, Y_high_cal, Y_base_cal)
            self.multiplier_68, self.multiplier_95 = map(float, np.quantile(ratios, [.68, .95], method="higher"))
            gate_ratios = self._uncertainty_ratio(gp_var)
        else:
            # Prior amplitude bounds the full-GP interpolation uncertainty.
            prior_variance = self.gp.scale ** 2 * np.array([model.signal_variance for model in self.gp.models])
            gate_ratios = self._uncertainty_ratio(prior_variance[None, :])
        self.ood_gate.fit(x, gate_design, gate_ratios)
        self.X_train = _readonly_array(x)
        self.X_cal = None if xc is None or self.production else _readonly_array(xc)
        self.training_provenance, self.calibration_provenance = training_provenance, calibration_provenance
        self.train_materials = ((train_materials,) * len(x) if isinstance(train_materials, str) else
                                None if train_materials is None else tuple(train_materials))
        self.calibration_materials = ((calibration_materials,) * (0 if xc is None else len(xc))
                                      if isinstance(calibration_materials, str) else
                                      None if calibration_materials is None else tuple(calibration_materials))
        if self.production and xc is not None:
            self.freeze_acquisitions().calibrate(xc, Y_high_cal, Y_base_cal, materials=calibration_materials,
                                                provenance=calibration_provenance)

    def _standardized_errors(self, x, high, base):
        truth = self._spectra(high, len(x))
        if truth.shape[1:] != self.representation.grid_shape:
            raise ValueError("Calibration spectrum shape differs from fitted output shape")
        u = self.bounds.normalize(x)
        mean, var = self.gp.predict(u)
        mu, sd = self._spectral_prediction(u, self._base_latents(base, len(x)), mean, var)
        return (np.abs(truth-mu)/sd).reshape(len(x), -1), var

    def freeze_acquisitions(self):
        """Close the production training, tuning and acquisition designs before opening calibration."""
        if not self.production or not hasattr(self, "X_train"):
            raise ValueError("Fit a production model before freezing acquisition")
        self.frozen = True
        return self

    def calibrate(self, X_cal, Y_high_cal, Y_base_cal=None, *, materials=None, provenance="native_solver_simulation"):
        """Calibrate the frozen predictor once. Its regression and OOD thresholds stay fixed."""
        if not self.production or not self.frozen or self.X_cal is not None:
            raise ValueError("Independent calibration requires a frozen, uncalibrated production model")
        x = self._points(X_cal, in_bounds=True)
        names = _labels(materials, len(x), self.high_spec.material)
        self.split_contract.validate(self.X_train, x, train_materials=self.train_materials, calibration_materials=names,
                                     training_provenance=self.training_provenance, calibration_provenance=provenance,
                                     within_material_holdout=True, **self._split_args())
        for material, row in zip(names, x):
            self._record(material, self.high_spec.domain, row)
        scores = self._standardized_errors(x, Y_high_cal, Y_base_cal)[0].max(axis=1)
        bands = {}
        for material in set(names):
            group = scores[np.asarray(names) == material]
            bands[material] = (len(group), conformal_quantile(group, .68), conformal_quantile(group, .95))
        self.X_cal, self.bands = _readonly_array(x), bands
        self.calibration_materials, self.calibration_provenance = names, provenance
        return self

    def _uncertainty_ratio(self, variances: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(variances / self.latent_scale ** 2, axis=1))

    def _spectral_prediction(self, u: np.ndarray, base: np.ndarray | float, gp_mean: np.ndarray,
                             gp_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self.rho * base + self.backbone.predict(2 * u - 1) + gp_mean
        mean = self.representation.decode(z)
        # Diagonal latent posterior propagated through inverse PCA and expm1.
        log_variance = (gp_var @ (self.representation.components_ ** 2)).reshape(mean.shape)
        jacobian = self.representation.scale + mean
        return mean, np.hypot(jacobian * np.sqrt(log_variance), self.reconstruction_sd)

    def predict(self, X_query: np.ndarray, Y_base_query: np.ndarray | None = None,
                native_solver: Callable[[np.ndarray], np.ndarray] | None = None, fallback_on_ood: bool = True,
                reject_ood_without_solver: bool = False, *, materials=None, domains=None, error_budget=None) -> EmulatorPrediction:
        """Serve released bands or route rejected rows to their certified native domain."""
        if self.production and not fallback_on_ood:
            raise ValueError("Production predictions require validated native routing")
        return self._predict(X_query, Y_base_query, native_solver, fallback_on_ood, reject_ood_without_solver,
                             materials, domains, error_budget)

    def _predict(self, X_query, Y_base_query=None, native_solver=None, fallback_on_ood=True,
                 reject_ood_without_solver=False, materials=None, domains=None, error_budget=None):
        started = perf_counter()
        if not hasattr(self, "X_train"):
            raise RuntimeError("Fit the emulator before prediction")
        x = self._points(X_query)
        u = self.bounds.normalize(x)
        gp_mean, gp_var = self.gp.predict(u)
        flags, scores, reasons = self.ood_gate.evaluate(x, self._uncertainty_ratio(gp_var))
        names = _labels(materials, len(x), self.high_spec.material)
        domains = _labels(domains, len(x), self.high_spec.domain)
        q68, q95 = np.full(len(x), self.multiplier_68), np.full(len(x), self.multiplier_95)
        if self.production:
            reasons = list(reasons)
            for i, (name, domain) in enumerate(zip(names, domains)):
                count, q68[i], q95[i] = self.bands.get(name, (0, 1., 1.96))
                reason = None
                if domain != self.high_spec.domain or name not in self.train_materials:
                    reason = "outside_surrogate_domain"
                elif not count or not np.isfinite(q95[i]):
                    reason = "insufficient_calibration"
                elif not self.coverage_by_material.get(name, {}).get("passed"):
                    reason = "calibration_unverified_or_undercoverage"
                else:
                    try:
                        self._record(name, domain, x[i])
                    except OutOfDistributionError:
                        reason = "uncertified_parameter_domain"
                if reason:
                    reasons[i] = (*reasons[i], reason)
                    flags[i] = True
            reasons = tuple(reasons)
        if fallback_on_ood and flags.any() and native_solver is None and (self.production or reject_ood_without_solver):
            raise OutOfDistributionError(f"No native solver available for OOD queries {np.flatnonzero(flags).tolist()}")
        fallback = flags & (fallback_on_ood and native_solver is not None)
        routes = [(i, self._native(native_solver, names[i], domains[i], x[i])) for i in np.flatnonzero(fallback)]
        shape = (len(x), *self.representation.grid_shape)
        mean, sd = np.zeros(shape), np.zeros(shape)
        if not fallback.all():
            base = self._base_latents(Y_base_query, len(x))
            keep = ~fallback
            mean[keep], sd[keep] = self._spectral_prediction(
                u[keep], base[keep] if isinstance(base, np.ndarray) else base, gp_mean[keep], gp_var[keep])
        for i, solve in routes:
            native = np.asarray(solve(x[i]), dtype=float)
            self._spectra(native[None, ...], 1)
            if native.shape != shape[1:]:
                raise ValueError("Native solver spectrum shape differs from fitted output shape")
            mean[i] = native
        q68[fallback] = q95[fallback] = 0.
        expand = (len(x),) + (1,)*(mean.ndim-1)
        half68, width = q68.reshape(expand)*sd, q95.reshape(expand)*sd
        prefix = "" if self.production else "synthetic_benchmark_"
        provenance = tuple(prefix + ("native_solver_fallback" if use else "native_solver_emulator") for use in fallback)
        budgets = []
        supplied_budget = asdict(error_budget) if is_dataclass(error_budget) else dict(error_budget or {})
        for i, used in enumerate(fallback):
            budget = {"physical": None, "numerical": None, "detector": None, **supplied_budget}
            budget["emulator"] = 0. if used else budget.get("emulator", float(np.max(half68[i])))
            if used and "emulator_approximation_mev" in budget:
                budget["emulator_approximation_mev"] = 0.
            budgets.append(budget)
        return EmulatorPrediction(mean, half68, np.maximum(0., mean - width), mean + width,
                                  flags, scores, reasons, fallback, perf_counter() - started, provenance, tuple(budgets))

    @staticmethod
    def _paths(path_prefix_or_dir: str | Path) -> tuple[Path, Path]:
        prefix = Path(path_prefix_or_dir)
        if prefix.is_dir():
            prefix = prefix / "emulator"
        elif prefix.suffix in {".npz", ".json"}:
            prefix = prefix.with_suffix("")
        return Path(f"{prefix}.npz"), Path(f"{prefix}.json")

    def save_npz_json(self, path_prefix_or_dir: str | Path) -> None:
        """Write model arrays to NPZ and a human-readable JSON configuration alongside.

        An existing directory uses the prefix 'emulator'. Reconstruction of GP
        Cholesky factors on load requires no optimization or access to a solver.
        """
        if not hasattr(self, "X_train"):
            raise RuntimeError("Fit the emulator before saving")
        npz, sidecar = self._paths(path_prefix_or_dir)
        npz.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "loss": self.high_spec.eloss_ev, "incident": self.high_spec.ominc_ev,
            "lower": self.bounds.lower, "upper": self.bounds.upper, "X_train": self.X_train,
            "X_cal": self.X_cal if self.X_cal is not None else np.empty((0, self.X_train.shape[1])),
            "pca_mean": self.representation.mean_, "components": self.representation.components_,
            "rho": self.rho, "latent_scale": self.latent_scale, "reconstruction_sd": self.reconstruction_sd,
            "network_mean": self.backbone.y_mean, "network_scale": self.backbone.y_scale,
            "gp_targets": self.gp.targets, "gp_center": self.gp.center, "gp_scale": self.gp.scale,
            "gp_kernels": self.gp._kernel_state(), "ood_center": self.ood_gate.center,
            "ood_precision": self.ood_gate.precision, "ood_thresholds": self.ood_gate.thresholds,
        }
        arrays.update({f"weight_{i}": w for i, w in enumerate(self.backbone.weights)})

        def spec_metadata(spec: FidelitySpec | None) -> dict[str, Any] | None:
            if spec is None:
                return None
            return {k: v for k, v in vars(spec).items() if k not in ("eloss_ev", "ominc_ev", "validated_records")}

        box = self.split_contract.holdout_box
        meta = {
            "format_version": 2, "names": self.bounds.names,
            "validated_records": [vars(r) for r in self.records], "frozen": self.frozen,
            "bands": {m: [n, a if np.isfinite(a) else None, b if np.isfinite(b) else None]
                      for m, (n, a, b) in self.bands.items()},
            "coverage_by_material": self.coverage_by_material, "active_parameters": self.split_contract.active_parameters,
            "groups": {k: [x.tolist(), labels] for k, (x, labels) in self.groups.items()},
            "high_spec": spec_metadata(self.high_spec), "base_spec": spec_metadata(self.base_spec),
            "target_channel": self.target_channel, "n_components": self.representation.n_components,
            "grid_shape": self.representation.grid_shape, "intensity_scale": self.representation.scale,
            "hidden_width": self.backbone.hidden_width, "n_blocks": self.backbone.n_blocks,
            "max_iter": self.backbone.max_iter, "local_k": self.gp.local_k, "seed": self.gp.seed,
            "l2": self.backbone.l2, "multiplier_68": self.multiplier_68, "multiplier_95": self.multiplier_95,
            "min_separation": self.split_contract.min_separation, "holdout_materials": self.split_contract.holdout_materials,
            "holdout_box": None if box is None else [np.asarray(v).tolist() for v in box],
            "train_materials": self.train_materials, "calibration_materials": self.calibration_materials,
            "training_provenance": self.training_provenance, "calibration_provenance": self.calibration_provenance,
        }
        metadata = json.dumps(meta, indent=2, allow_nan=False) + "\n"
        # Keep an authoritative copy with the arrays, so a mismatched sidecar is detected.
        with NamedTemporaryFile(dir=npz.parent, suffix=".npz", delete=False) as payload:
            temp_npz = Path(payload.name)
        with NamedTemporaryFile(dir=sidecar.parent, suffix=".json", delete=False) as manifest:
            temp_json = Path(manifest.name)
        try:
            np.savez_compressed(temp_npz, metadata=metadata, **arrays)
            temp_json.write_text(metadata, encoding="utf-8")
            temp_npz.replace(npz)
            temp_json.replace(sidecar)
        finally:
            temp_npz.unlink(missing_ok=True)
            temp_json.unlink(missing_ok=True)

    @classmethod
    def load_npz_json(cls, path_prefix_or_dir: str | Path) -> MultiFidelityRIXSEmulator:
        """Restore the fitted emulator, including the fitted split and OOD contracts."""
        npz, sidecar = cls._paths(path_prefix_or_dir)
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        with np.load(npz, allow_pickle=False) as arrays:
            if meta.get("format_version") not in (1, 2) or json.loads(str(arrays["metadata"].item())) != meta:
                raise ValueError("Unsupported or inconsistent emulator manifest")

            def spec(record: dict[str, Any]) -> FidelitySpec:
                fields = dict(record)
                if meta["format_version"] == 1:
                    fields["purpose"] = "synthetic_benchmark"
                return FidelitySpec(**fields, eloss_ev=arrays["loss"], ominc_ev=arrays["incident"])

            bounds = ParameterBounds(tuple(meta["names"]), arrays["lower"], arrays["upper"])
            box = meta["holdout_box"]
            contract = SplitIsolationContract(bounds, meta["min_separation"], tuple(meta["holdout_materials"]),
                                               None if box is None else (np.array(box[0]), np.array(box[1])),
                                               meta.get("active_parameters"))
            model = cls(bounds, spec(meta["high_spec"]), None if meta["base_spec"] is None else spec(meta["base_spec"]),
                        meta["target_channel"], n_components=meta["n_components"], hidden_width=meta["hidden_width"],
                        n_blocks=meta["n_blocks"], max_iter=meta["max_iter"], local_k=meta["local_k"],
                        seed=meta["seed"], split_contract=contract,
                        validated_records=[ValidatedModelRecord(**r) for r in meta.get("validated_records", [])])
            model.frozen = meta.get("frozen", False)
            model.groups = {k: (_readonly_array(x).reshape(-1, len(bounds.names)), tuple(labels))
                            for k, (x, labels) in meta.get("groups", {}).items()}
            model.bands = {m: (n, np.inf if a is None else a, np.inf if b is None else b)
                           for m, (n, a, b) in meta.get("bands", {}).items()}
            model.coverage_by_material = meta.get("coverage_by_material", {})
            model.representation.grid_shape = tuple(meta["grid_shape"])
            model.representation.scale = meta["intensity_scale"]
            model.representation.mean_, model.representation.components_ = arrays["pca_mean"], arrays["components"]
            model.backbone.y_mean, model.backbone.y_scale = arrays["network_mean"], arrays["network_scale"]
            model.backbone.l2 = meta["l2"]
            model.backbone.weights = [arrays[f"weight_{i}"] for i in range(2 * (2 + model.backbone.n_blocks))]
            model.rho, model.latent_scale = arrays["rho"], arrays["latent_scale"]
            model.reconstruction_sd = arrays["reconstruction_sd"]
            model.X_train = arrays["X_train"]
            x_cal = arrays["X_cal"]
            model.X_cal = x_cal if len(x_cal) else None
            model.gp.X = bounds.normalize(model.X_train)
            model.gp.center, model.gp.scale, model.gp.targets = arrays["gp_center"], arrays["gp_scale"], arrays["gp_targets"]
            model.gp._restore(arrays["gp_kernels"])
            model.multiplier_68, model.multiplier_95 = meta["multiplier_68"], meta["multiplier_95"]
            model.ood_gate.training = model.gp.X
            model.ood_gate.center, model.ood_gate.precision = arrays["ood_center"], arrays["ood_precision"]
            model.ood_gate.thresholds = arrays["ood_thresholds"]
        model.training_provenance, model.calibration_provenance = meta["training_provenance"], meta["calibration_provenance"]
        model.train_materials = None if meta["train_materials"] is None else tuple(meta["train_materials"])
        model.calibration_materials = None if meta["calibration_materials"] is None else tuple(meta["calibration_materials"])
        return model


def select_active_learning_batch(
    emulator: MultiFidelityRIXSEmulator,
    X_cand: np.ndarray,
    Y_base_cand: np.ndarray | None = None,
    *,
    batch_size: int,
    energy_window: tuple[float, float] | None = None,
    posterior_mean: np.ndarray | None = None,
    posterior_cov: np.ndarray | None = None,
    sensitivity_weights: np.ndarray | None = None,
    diversity_weight: float = 0.5,
    candidate_materials: Sequence[str] | str | None = None,
) -> np.ndarray:
    """Return original pool indices for distinct, in-bounds high-fidelity acquisitions.

    Acquisition combines RMS spectral uncertainty with distance to the nearest
    training or selected point in range-normalized coordinates. Sensitivities
    weight the squared coordinate distances. Optional Gaussian posterior density
    weights the joint score and is evaluated in the original parameter units.
    Calibration points and reserved holdout boxes or materials are ineligible.
    """
    X = np.asarray(X_cand, dtype=float)
    if not emulator.production:
        emulator._record(emulator.high_spec.material, emulator.high_spec.domain)
    if emulator.production:
        if emulator.frozen:
            raise ValueError("Active learning is frozen after independent calibration")
        groups = emulator._split_args()
        names = _labels(candidate_materials, len(X), emulator.high_spec.material)
        candidate_materials = names
        groups.update(X_pool=X, pool_materials=names)
        emulator.split_contract.validate(emulator.X_train, train_materials=emulator.train_materials,
                                         within_material_holdout=True, **groups)
        coords, labels = emulator.groups.get("pool", ((), ()))
        registered = {(m, *row) for m, row in zip(labels, coords)}
        for row, name in zip(X, names):
            if (name, *row) not in registered:
                raise SplitLeakageError("Candidate absent from frozen acquisition pool")
            emulator._record(name, emulator.high_spec.domain, row)
    d = len(emulator.bounds.names)
    if X.ndim != 2 or X.shape[1] != d or not np.all(np.isfinite(X)):
        raise ValueError("X_cand must be a finite (n_candidates, n_parameters) matrix")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not 0 <= diversity_weight <= 1:
        raise ValueError("diversity_weight must be between zero and one")
    weights = np.ones(d) if sensitivity_weights is None else np.asarray(sensitivity_weights, dtype=float)
    if weights.shape != (d,) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights):
        raise ValueError("Provide one finite, nonnegative sensitivity per parameter, with positive sum")

    # Production pool membership and active-coordinate uniqueness were verified above.
    seen = set() if emulator.production else set(map(tuple, emulator.bounds.normalize(emulator.X_train)))
    if not emulator.production and emulator.X_cal is not None and len(emulator.X_cal):
        seen.update(map(tuple, emulator.bounds.normalize(emulator.X_cal)))
    coords = emulator.bounds.normalize(X)
    eligible = np.all((coords >= 0) & (coords <= 1), axis=1)
    box = emulator.split_contract.holdout_box
    if box is not None:
        eligible &= ~np.all((X >= box[0]) & (X <= box[1]), axis=1)
    reserved = emulator.split_contract.holdout_materials
    if reserved or candidate_materials is not None:
        labels = ([candidate_materials] * len(X) if isinstance(candidate_materials, str)
                  else candidate_materials)
        if labels is None or len(labels) != len(X):
            raise SplitLeakageError("Material-isolated acquisition requires one material per candidate")
        eligible &= ~np.isin(labels, reserved)
    eligible_indices: list[int] = []
    for i in np.flatnonzero(eligible):
        row = (names[i], *coords[i]) if emulator.production else tuple(coords[i])
        if row not in seen:
            eligible_indices.append(int(i))
            seen.add(row)
    if len(eligible_indices) < batch_size:
        raise ValueError("Too few distinct eligible candidate points for batch_size")
    pool = np.asarray(eligible_indices, dtype=int)
    if not emulator.production:
        for row in X[pool]:
            emulator._record(emulator.high_spec.material, emulator.high_spec.domain, row)
    base = None
    if Y_base_cand is not None:
        base = np.asarray(Y_base_cand)
        if len(base) != len(X):
            raise ValueError("Y_base_cand must align with X_cand")
        base = base[pool]
    pred = emulator._predict(X[pool], base, fallback_on_ood=False,
                             materials=np.asarray(names)[pool] if emulator.production else None)
    std = pred.std_spectra
    if energy_window is not None:
        lo, hi = energy_window
        grid = emulator.high_spec.eloss_ev
        mask = (grid >= lo) & (grid <= hi)
        if not np.any(mask):
            raise ValueError("energy_window must contain at least one energy-loss bin")
        std = std[..., mask]
    uncertainty = np.sqrt(np.mean(std.reshape(len(pool), -1) ** 2, axis=1))
    uncertainty /= max(float(np.max(uncertainty)), np.finfo(float).tiny)

    if (posterior_mean is None) != (posterior_cov is None):
        raise ValueError("Supply both posterior_mean and posterior_cov")
    density = np.ones(len(pool))
    if posterior_mean is not None:
        mu = np.asarray(posterior_mean, dtype=float)
        cov = np.asarray(posterior_cov, dtype=float)
        if (mu.shape != (d,) or cov.shape != (d, d) or not np.all(np.isfinite(mu))
                or not np.all(np.isfinite(cov)) or not np.allclose(cov, cov.T)):
            raise ValueError("Invalid Gaussian posterior dimensions, symmetry or values")
        try:
            whitened = np.linalg.solve(np.linalg.cholesky(cov), (X[pool] - mu).T)
        except np.linalg.LinAlgError as exc:
            raise ValueError("posterior_cov must be positive definite") from exc
        log_density = -0.5 * (whitened**2).sum(axis=0)
        density = np.exp(log_density - np.max(log_density))

    scale = np.sqrt(weights / weights.sum())
    positions = coords[pool] * scale
    nearest = cKDTree(emulator.bounds.normalize(emulator.X_train) * scale).query(positions)[0]
    selected: list[int] = []
    for _ in range(batch_size):
        score = density * ((1 - diversity_weight) * uncertainty + diversity_weight * nearest)
        score[selected] = -np.inf
        i = int(np.argmax(score))
        selected.append(i)
        nearest = np.minimum(nearest, np.linalg.norm(positions - positions[i], axis=1))
    return pool[selected]


def run_closed_loop_verification(
    emulator: MultiFidelityRIXSEmulator,
    X_holdout: np.ndarray,
    native_solver: Callable[[np.ndarray], np.ndarray],
    base_solver: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    reference_peak_ev: float | FrozenExperimentalBenchmark | None = None,
    peak_window: tuple[float, float] | None = None,
    X_ood: np.ndarray | None = None,
    test_materials: Sequence[str] | None = None,
    native_workers: int = 1,
) -> dict[str, Any]:
    """Score unassisted predictions on every holdout, then verify native routing.

    Production coverage counts whole spectra in each independent material group.
    A reference landmark is read only for the discrepancy of the high solver.
    Supply a frozen benchmark with exactly one prespecified peak or its energy.
    Timings separate high ED, base ED and prediction given the base spectrum.
    Independent holdout solves can use multiple workers with thread-safe solvers.
    """
    X = np.atleast_2d(np.asarray(X_holdout, dtype=float))
    if len(X) == 0:
        raise ValueError("Closed-loop verification requires a nonempty holdout")
    groups = emulator._split_args()
    names = _labels(test_materials, len(X), emulator.high_spec.material)
    if emulator.production:
        if not emulator.frozen or emulator.X_cal is None:
            raise ValueError("Freeze active learning and calibrate before opening the blind holdout")
        expected = {(m, *row) for m, row in zip(groups.pop("test_materials"), groups.pop("X_holdout"))}
        if expected != {(m, *row) for m, row in zip(names, X)}:
            raise SplitLeakageError("Verification requires the entire frozen blind holdout")
    isolation = emulator.split_contract.validate(
        emulator.X_train, emulator.X_cal, X,
        training_provenance=emulator.training_provenance,
        calibration_provenance=emulator.calibration_provenance,
        train_materials=emulator.train_materials, calibration_materials=emulator.calibration_materials,
        test_materials=names if emulator.production else test_materials,
        within_material_holdout=emulator.production, **groups,
    )
    if emulator.base_spec is not None and base_solver is None:
        raise ValueError("Multi-fidelity verification requires the base solver for the query spectra")
    extra = np.empty((0, X.shape[1])) if X_ood is None else np.atleast_2d(np.asarray(X_ood, dtype=float))
    if extra.ndim != 2 or extra.shape[1:] != X.shape[1:] or not np.all(np.isfinite(extra)):
        raise ValueError("Invalid OOD probe coordinates")
    if len(extra):
        splits = [emulator.X_train, X]
        splits.extend(coords for coords, _ in emulator.groups.values())
        if emulator.X_cal is not None:
            splits.append(emulator.X_cal)
        cols = [emulator.bounds.names.index(k) for k in (emulator.split_contract.active_parameters or emulator.bounds.names)]
        seen = set(map(tuple, emulator.bounds.normalize(np.vstack(splits))[:, cols]))
        for row in emulator.bounds.normalize(extra)[:, cols]:
            key = tuple(row)
            if key in seen:
                raise SplitLeakageError("OOD probes must be distinct from all other splits and probes")
            seen.add(key)
    if isinstance(native_workers, bool) or not isinstance(native_workers, (int, np.integer)) or native_workers < 1:
        raise ValueError("native_workers must be a positive integer")

    def solve_holdout(solvers) -> np.ndarray:
        def evaluate(pair):
            solver, row = pair
            return solver(row)
        pairs = zip(solvers, X)
        if native_workers == 1:
            return np.stack([evaluate(pair) for pair in pairs])
        with ThreadPoolExecutor(max_workers=int(native_workers)) as workers:
            return np.stack(list(workers.map(evaluate, pairs)))

    solvers = [emulator._native(native_solver, m, emulator.high_spec.domain, x) for m, x in zip(names, X)]
    tic = perf_counter()
    base = solve_holdout([base_solver]*len(X)) if base_solver is not None else None
    base_seconds = perf_counter() - tic if base_solver is not None else 0.0
    tic = perf_counter()
    reference = solve_holdout(solvers)
    high_seconds = perf_counter() - tic
    query_base = base if emulator.base_spec is not None else None
    prediction = emulator._predict(X, query_base, fallback_on_ood=False, materials=test_materials)
    loss = emulator.high_spec.eloss_ev
    errors = _spectral_metrics(reference, prediction.mean_spectra, loss, peak_window=peak_window)
    errors["coverage_68"] = float(np.mean(np.abs(reference - prediction.mean_spectra) <= prediction.std_spectra))
    errors["coverage_95"] = float(np.mean((reference >= prediction.lower_95) & (reference <= prediction.upper_95)))
    domain_report = {}
    if emulator.production:
        coverage = {}
        for material in sorted(set(names)):
            rows = np.asarray(names) == material
            stats = _coverage_report(reference[rows], prediction.mean_spectra[rows], prediction.std_spectra[rows],
                                     prediction.lower_95[rows], prediction.upper_95[rows])
            n, _, upper = emulator.bands.get(material, (0, np.inf, np.inf))
            stats.update(calibration_count=n, passed=bool(n and np.isfinite(upper)
                         and stats["coverage_68"] >= .68 and stats["coverage_95"] >= .95))
            coverage[material] = stats
        emulator.coverage_by_material = coverage
        domain_report[emulator.high_spec.domain] = coverage
        for level in (68, 95):
            errors[f"coverage_{level}"] = sum(s[f"covered_{level}"] for s in coverage.values())/len(X)
        prediction = emulator._predict(X, query_base, fallback_on_ood=False, materials=names)
    gap = None
    if base is not None:
        gap = _spectral_metrics(reference, base, loss, peak_window=peak_window)

    discrepancy = None
    if reference_peak_ev is not None:
        dataset_id = None
        if isinstance(reference_peak_ev, FrozenExperimentalBenchmark):
            if len(reference_peak_ev.peak_positions_ev) != 1:
                raise ValueError("Specify one prespecified reference peak for the discrepancy comparison")
            dataset_id = reference_peak_ev.dataset_id
            landmark = float(reference_peak_ev.peak_positions_ev[0])
        else:
            landmark = float(reference_peak_ev)
        if not np.isfinite(landmark):
            raise ValueError("The evaluation landmark must be finite")
        peaks = _dominant_peaks(reference, loss, peak_window=peak_window)
        finite_peaks = peaks[np.isfinite(peaks)]
        offsets = 1000 * np.abs(finite_peaks - landmark)
        discrepancy = {
            "provenance": "evaluation_landmark_only", "dataset_id": dataset_id,
            "reference_peak_ev": landmark, "native_peak_ev": finite_peaks.tolist(),
            "peak_mae_mev": float(np.mean(offsets)) if offsets.size else None,
            "peak_max_mev": float(np.max(offsets)) if offsets.size else None,
        }

    # Score held-out emulator errors above before substituting any native spectra.
    # Request the high solver again to independently verify routed outputs.
    probes: list[dict[str, Any]] = []
    fallback_errors: list[float] = []
    flagged = prediction.is_ood
    if emulator.production:
        for material, stats in domain_report[emulator.high_spec.domain].items():
            rows = np.asarray(names) == material
            stats["fallback_count"] = int(np.count_nonzero(flagged[rows]))
            stats["fallback_frequency"] = float(np.mean(flagged[rows]))
    if np.any(flagged):
        routed = emulator.predict(X[flagged], None if query_base is None else query_base[flagged],
                                  native_solver=native_solver, materials=np.asarray(names)[flagged] if emulator.production else None)
        if not np.all(routed.used_native_fallback):
            raise RuntimeError("A flagged holdout did not invoke the requested native solver")
        fallback_errors.append(float(np.max(np.abs(routed.mean_spectra - reference[flagged]))))
    if len(extra):
        # The hard bounds check routes an entirely outside-box batch directly to high fidelity.
        in_box = np.all((extra >= emulator.bounds.lower) & (extra <= emulator.bounds.upper), axis=1)
        extra_base = None
        if emulator.base_spec is not None and np.any(in_box):
            extra_base = np.stack([base_solver(x) for x in extra])
        routed = emulator.predict(extra, extra_base, native_solver=native_solver)
        for i, x in enumerate(extra):
            used = bool(routed.used_native_fallback[i])
            probes.append({"score": float(routed.ood_scores[i]), "is_ood": bool(routed.is_ood[i]),
                           "used_native_fallback": used, "reasons": list(routed.ood_reasons[i])})
            if used:
                solve = emulator._native(native_solver, emulator.high_spec.material, emulator.high_spec.domain, x)
                fallback_errors.append(float(np.max(np.abs(routed.mean_spectra[i] - solve(x)))))
                if np.any(routed.std_spectra[i] != 0):
                    raise RuntimeError("Native fallback must have zero emulator uncertainty")
    return {
        "split_isolation": isolation, "emulator_error": errors, "fidelity_gap_error": gap,
        "unassisted_holdout_error": errors.copy(), "coverage_by_domain": domain_report,
        "holdout_fallback_frequency": float(np.mean(flagged)),
        "physical_model_discrepancy": discrepancy,
        "ood_verification": {"holdout_accepted": int(np.count_nonzero(~flagged)),
                             "holdout_flagged": int(np.count_nonzero(flagged)),
                             "holdout_scores": prediction.ood_scores.tolist(),
                             "holdout_reasons": [list(row) for row in prediction.ood_reasons],
                             "n_probes": len(probes), "n_fallback": sum(p["used_native_fallback"] for p in probes),
                             "fallback_error": max(fallback_errors, default=None), "probes": probes},
        "timing": {"emulator_wall_time_s": prediction.wall_time_s, "native_high_wall_time_s": high_seconds,
                   "base_wall_time_s": base_seconds, "base_plus_emulator_wall_time_s": base_seconds + prediction.wall_time_s},
    }
