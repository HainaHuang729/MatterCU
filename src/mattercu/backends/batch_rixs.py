"""Batched dense Kramers–Heisenberg spectra with optional XLA acceleration.

The host constructs the multiplet eigenbasis in FP64. Compact polarized dipoles
stay on the selected device throughout the incident-energy scan. The fast mode
reduces precision only in the complex resolvent and amplitude contraction.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import platform
import tracemalloc
from dataclasses import asdict, dataclass, fields, replace
from math import comb
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Literal, Mapping, Sequence

from mattercu.contracts._hdf5 import require_h5py
import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid

from mattercu.backends.jax_backend import HAS_JAX, jax, jnp, require_jax
from mattercu.quantum.bilayer_embedding import BilayerEmbeddingConfig, BilayerEmbeddingModel
from mattercu.contracts.prediction_config import VALID_PREDICTION_MODES, PredictionMode
from mattercu.contracts.geometry import RIXSGeometry

NumericalMode = Literal["strict", "balanced", "fast", "ensemble"]
_MODES = ("strict", "balanced", "fast", "ensemble")


def _check_mode(mode: str) -> None:
    if mode not in _MODES:
        raise ValueError(f"Unknown RIXS numerical mode {mode!r}. TreePM, 3LPT and FoF are unsupported.")


@dataclass(frozen=True)
class NumericalModeConfig:
    """Independent solver and prediction selections and mixed-precision tolerances."""

    numerical_mode: NumericalMode = "strict"
    prediction_mode: PredictionMode = "literature_constrained"
    max_peak_err_mev: float = 5.0
    max_rel_area_err: float = 1e-2
    max_norm_spec_err: float = 2e-2
    allow_unverified_fast: bool = False

    def __post_init__(self) -> None:
        _check_mode(self.numerical_mode)
        if self.prediction_mode not in VALID_PREDICTION_MODES:
            raise ValueError(f"Unknown prediction mode {self.prediction_mode!r}")
        tolerances = (self.max_peak_err_mev, self.max_rel_area_err, self.max_norm_spec_err)
        if not all(np.isfinite(t) and t >= 0 for t in tolerances):
            raise ValueError("Parity tolerances must be finite and nonnegative")


@dataclass(frozen=True)
class MemoryBudgetEstimate:
    """Conservative analytical storage plan in bytes, before allocator overhead."""

    hamiltonian_bytes: int
    workspace_bytes: int
    dipole_bytes: int
    output_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.hamiltonian_bytes + self.workspace_bytes + self.dipole_bytes + self.output_bytes

    @property
    def total_mib(self) -> float:
        return self.total_bytes / (1024 ** 2)


def estimate_rixs_memory_budget(
    n_init: int, n_inter: int, n_ominc: int, n_eloss: int,
    batch_size: int = 1, numerical_mode: NumericalMode = "strict",
) -> MemoryBudgetEstimate:
    """Plan for FP64 ED and a streamed incident-energy scan with all states populated.

    Count both Fock/eigenbasis Cartesian dipoles, two outgoing polarizations,
    real loss profiles and complex amplitudes. XLA/BLAS scratch depends on the
    vendor and device and can require additional memory.
    """
    _check_mode(numerical_mode)
    dims = (n_init, n_inter, n_ominc, n_eloss, batch_size)
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in dims):
        raise ValueError("Dimensions and batch size must be positive integers")
    i, m, o, n_loss, b = map(int, dims)
    c = 8 if numerical_mode == "fast" else 16
    h = b * 16 * (i * i + m * m)
    workspace = h + b * (8 * (i + m + n_loss * i * i + m * i) + c * (m * i + 2 * i * i))
    dipoles = b * m * i * (16 * 6 + c * 3)
    return MemoryBudgetEstimate(h, workspace, dipoles, b * 8 * o * (n_loss + 1))


@dataclass(frozen=True)
class MixedPrecisionParityReport:
    """Spectral deviations across sampled models and incident energies."""

    parity_passed: bool
    finite: bool
    nonnegative: bool
    peak_mae_mev: float
    rel_area_err: float
    norm_spec_err: float
    fallback_triggered: bool = False


def _grid(values: ArrayLike, name: str, *, increasing: bool = False) -> np.ndarray:
    grid = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all():
        raise ValueError(f"{name} must be a finite nonempty 1D grid")
    if increasing and np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return grid


class MixedPrecisionParityGate:
    """Decide whether a candidate satisfies the spectral tolerances against FP64."""

    def __init__(self, config: NumericalModeConfig | None = None) -> None:
        self.config = config or NumericalModeConfig()

    def compare(self, reference: ArrayLike, candidate: ArrayLike, eloss_ev: ArrayLike) -> MixedPrecisionParityReport:
        """Measure sampled peak MAE, worst relative area and per-spectrum normalized L∞."""
        grid = _grid(eloss_ev, "eloss_ev", increasing=True)
        ref = np.asarray(reference, dtype=np.float64)
        value = np.asarray(candidate, dtype=np.float64)
        if value.shape != ref.shape or not ref.size or ref.ndim == 0 or ref.shape[-1] != len(grid):
            raise ValueError("Spectra must have equal nonempty shapes ending in the energy-loss axis")
        if not np.isfinite(ref).all() or (ref < 0).any():
            raise ValueError("The strict reference must be finite and nonnegative")
        finite = bool(np.isfinite(value).all())
        positive = bool((value >= 0).all())
        if finite:
            shift = grid[np.argmax(ref, axis=-1)] - grid[np.argmax(value, axis=-1)]
            peak = float(1000 * np.mean(np.abs(shift)))
            if len(grid) == 1:
                ref_area, area = ref[..., 0], value[..., 0]
            else:
                ref_area, area = trapezoid(ref, grid, axis=-1), trapezoid(value, grid, axis=-1)

            def worst_relative(error: np.ndarray, scale: np.ndarray) -> float:
                ratio = np.where(error == 0, 0.0, np.inf)
                np.divide(error, scale, out=ratio, where=scale > 0)
                return float(np.max(ratio))

            area_err = worst_relative(np.abs(area - ref_area), ref_area)
            norm_err = worst_relative(np.max(np.abs(value - ref), axis=-1), np.max(ref, axis=-1))
        else:
            peak = area_err = norm_err = np.inf
        cfg = self.config
        passed = bool(finite and positive and peak <= cfg.max_peak_err_mev
                      and area_err <= cfg.max_rel_area_err and norm_err <= cfg.max_norm_spec_err)
        return MixedPrecisionParityReport(passed, finite, positive, peak, area_err, norm_err)

    def enforce(
        self, reference: ArrayLike, candidate: ArrayLike, eloss_ev: ArrayLike,
    ) -> tuple[np.ndarray, MixedPrecisionParityReport]:
        """Return the accepted spectrum along with the observed gate decision."""
        report = self.compare(reference, candidate, eloss_ev)
        fallback = not report.parity_passed and not self.config.allow_unverified_fast
        return np.asarray(reference if fallback else candidate), replace(report, fallback_triggered=fallback)


@dataclass(frozen=True)
class DLPackBuffer:
    """Keep a producer alive and defer capsule creation until the consumer supplies its stream."""

    array: Any

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.array.__dlpack_device__()

    def __dlpack__(self, stream: int | None = None, **kwargs: Any) -> Any:
        try:
            return self.array.__dlpack__(stream=stream, **kwargs)
        except TypeError:
            # NumPy <2 and older JAX implement the original stream-only protocol.
            if kwargs.get("copy") or kwargs.get("dl_device") not in (None, self.__dlpack_device__()):
                raise BufferError("This DLPack producer cannot copy or relocate the buffer")
            return self.array.__dlpack__(stream=stream)


def to_dlpack_capsule(arr: Any) -> DLPackBuffer:
    """Export a zero-copy, stream-aware capsule producer. Call __dlpack__ for a raw capsule."""
    if not hasattr(arr, "__dlpack__") or not hasattr(arr, "__dlpack_device__"):
        raise TypeError("Expected an array supporting the DLPack protocol")
    return DLPackBuffer(arr)


class _RawCapsule:
    """Adapt an existing unversioned PyCapsule to the array interchange protocol."""

    def __init__(self, capsule: Any) -> None:
        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.argtypes = (ctypes.py_object, ctypes.c_char_p)
        get_pointer.restype = ctypes.c_void_p
        addr = get_pointer(capsule, b"dltensor")

        class TensorHeader(ctypes.Structure):
            # DLTensor is the first field of the unversioned DLManagedTensor.
            _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int32),
                        ("device_id", ctypes.c_int32)]

        tensor = TensorHeader.from_address(addr)
        self.device = (tensor.device_type, tensor.device_id)
        self.capsule = capsule

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.device

    def __dlpack__(self, stream: int | None = None, **kwargs: Any) -> Any:
        return self.capsule


def from_dlpack_capsule(obj: Any, backend: Literal["numpy", "jax"] = "numpy") -> Any:
    """Import a capsule producer or a single-use raw DLPack capsule without a host transfer."""
    producer = obj if hasattr(obj, "__dlpack__") else _RawCapsule(obj)
    if backend == "numpy":
        return np.from_dlpack(producer)
    if backend == "jax":
        require_jax()
        jax.config.update("jax_enable_x64", True)
        return jax.dlpack.from_dlpack(producer, copy=False)
    raise ValueError("DLPack backend must be 'numpy' or 'jax'")


def _json(value: Any) -> str:
    def encode(item: Any) -> Any:
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item).__name__}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=encode, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _base_hash(item: BilayerEmbeddingConfig | BilayerEmbeddingModel) -> str:
    if isinstance(item, BilayerEmbeddingConfig):
        return _digest(asdict(item))
    digest = hashlib.sha256(_json(asdict(item.config)).encode())
    for operator in (item.H_init, item.H_inter, item.D_abs):
        digest.update(np.ascontiguousarray(operator).view(np.uint8))
    return digest.hexdigest()


class BatchCheckpointStore:
    """Single-writer HDF5 checkpoint. A row is published after its data and RNG state are flushed."""

    def __init__(self, path: str | Path, model_hash: str, numerical_mode: NumericalMode, seed: int) -> None:
        _check_mode(numerical_mode)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = _digest([model_hash, numerical_mode, seed])
        h5py = require_h5py()
        with h5py.File(self.path, "a") as file:
            group = file.require_group(self.key)
            group.attrs.update(model_hash=model_hash, numerical_mode=numerical_mode, seed=str(seed))

    def completed_indices(self) -> tuple[int, ...]:
        """Return only fully published row indices."""
        h5py = require_h5py()
        with h5py.File(self.path, "r") as file:
            return tuple(sorted(int(k) for k in file[self.key] if k.isdecimal()))

    def save(
        self, index: int, parameters: Mapping[str, Any], spectrum: ArrayLike, xas: ArrayLike,
        rng_state: Mapping[str, Any],
    ) -> None:
        """Persist outputs and the post-draw Philox state as one immutable row."""
        if index < 0 or int(index) != index or rng_state.get("bit_generator") != "Philox":
            raise ValueError("Expected a nonnegative integer index and NumPy Philox state")
        h5py = require_h5py()
        with h5py.File(self.path, "a") as file:
            group = file[self.key]
            key = str(int(index))
            if key in group:
                row = group[key]
                if (row.attrs["parameters"] == _json(parameters) and row.attrs["rng_state"] == _json(rng_state)
                        and np.array_equal(row["spectrum"][...], spectrum) and np.array_equal(row["xas"][...], xas)):
                    return
                raise ValueError(f"Conflicting checkpoint data for completed index {index}")
            if "pending" in group:
                del group["pending"]
            row = group.create_group("pending")
            row.attrs.update(parameters=_json(parameters), rng_state=_json(rng_state))
            row.create_dataset("spectrum", data=spectrum)
            row.create_dataset("xas", data=xas)
            file.flush()
            group.move("pending", key)
            file.flush()

    def load(self, index: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
        """Read a completed parameter point and its restorable Philox state."""
        h5py = require_h5py()
        with h5py.File(self.path, "r") as file:
            row = file[self.key][str(index)]
            return (json.loads(row.attrs["parameters"]), row["spectrum"][...], row["xas"][...],
                    json.loads(row.attrs["rng_state"]))


@dataclass(frozen=True)
class BatchRIXSResult:
    """Batch observables, numerical provenance, synchronized timings and allocator metrics."""

    spectra: np.ndarray
    xas: np.ndarray
    hardware_info: dict[str, Any]
    compile_time_s: float
    steady_state_wall_time_s: float
    wall_time_s: float
    peak_cpu_alloc_kb: float
    peak_gpu_bytes: int | None
    parity_report: MixedPrecisionParityReport | None
    provenance: dict[str, Any]


@dataclass(frozen=True)
class _SpectralInputs:
    """Energy-basis operators for just the populated initial states and retained final states."""

    final_energy: np.ndarray
    inter_energy: np.ndarray
    initial_energy: np.ndarray
    weights: np.ndarray
    dipole_in: np.ndarray
    emission: np.ndarray
    gamma: np.ndarray

    def arrays(self) -> tuple[np.ndarray, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))


def _prepare(
    model: BilayerEmbeddingModel, incoming: np.ndarray, outgoing: np.ndarray,
    temperature: float, exclude: int,
) -> _SpectralInputs:
    # Match the dense reference's occupied-state cutoff and thermal normalization.
    weights = model._boltzmann_weights(temperature)
    active = np.flatnonzero(weights > 1e-8)
    dipoles = model._D_eig
    di = np.tensordot(incoming, dipoles[:, :, active], axes=(0, 0))
    n_inter, n_final = dipoles.shape[1], len(model.evals_init_ev[exclude:])
    do = outgoing @ dipoles[:, :, exclude:].reshape(3, n_inter * n_final)
    emission = do.reshape(len(outgoing), n_inter, n_final).conj().transpose(0, 2, 1)
    return _SpectralInputs(model.evals_init_ev[exclude:], model.evals_inter_ev,
                           model.evals_init_ev[active], weights[active], di,
                           np.ascontiguousarray(emission), np.asarray(model.gamma_ev, dtype=np.float64))


def _spectrum(
    xp: Any, scan: Callable[..., Any], mixed: bool,
    ef: Any, en: Any, ei: Any, weights: Any, absorption: Any, emission: Any,
    gamma: Any, incident: Any, loss: Any, width: Any,
) -> tuple[Any, Any]:
    """Execute the identical spectral equations using NumPy or JAX array operations."""
    lorentz = (width / np.pi) / ((loss[:, None, None] - (ef[:, None] - ei)) ** 2 + width ** 2)
    oscillator = xp.abs(absorption) ** 2
    dtype = xp.complex64 if mixed else xp.complex128
    dipole = absorption.astype(dtype)
    detector = emission.astype(dtype)
    pol_count, n_final, n_inter = detector.shape
    detector = detector.reshape((pol_count * n_final, n_inter))

    def at_energy(omega: Any) -> tuple[Any, Any]:
        # Subtract the absolute edge in float64 before casting the small detuning.
        z = ((omega - en[:, None]) + ei + 1j * gamma).astype(dtype)
        amplitudes = detector @ (dipole / z)
        intensity = xp.abs(amplitudes.astype(xp.complex128)) ** 2
        lines = xp.mean(intensity.reshape((pol_count, n_final, ei.shape[0])), axis=0)
        spectrum = xp.sum(lorentz * (lines * weights)[None, :, :], axis=(1, 2))
        xas_kernel = (gamma / np.pi) / ((omega - (en[:, None] - ei)) ** 2 + gamma ** 2)
        xas_value = xp.sum(weights * xp.sum(xas_kernel * oscillator, axis=0))
        return spectrum, xas_value

    return scan(at_energy, incident)


def _numpy_scan(function: Callable[..., Any], axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    maps, xas = zip(*(function(omega) for omega in axis))
    return np.stack(maps), np.asarray(xas)


def _select_device(device: str) -> Any:
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
    if HAS_JAX:
        jax.config.update("jax_enable_x64", True)
        if device != "cpu":
            try:
                return jax.devices("gpu")[0]
            except (RuntimeError, IndexError):
                pass
        if device != "gpu":
            try:
                return jax.devices("cpu")[0]
            except (RuntimeError, IndexError):
                pass
    if device == "gpu":
        raise RuntimeError("device='gpu' requires a visible GPU with CUDA-enabled JAX")
    return None


def _hilbert_dimensions(c: BilayerEmbeddingConfig) -> tuple[int, int]:
    """Count configurations before constructing a Hamiltonian, including the planar cap."""
    if c.model_type == "single_site_atomic_3d8":
        return comb(10, 2), 6 * 10
    if c.model_type == "single_site_ct_nio6":
        return comb(20, 2), 6 * 20
    if c.model_type == "bilayer_ni2o_minimal":
        return comb(10, 4), 6 * comb(10, 3)

    def count(holes: int) -> int:
        return sum(comb(2, planar) * comb(10, holes - planar) for planar in range(c.max_bath_holes + 1))
    return count(4), 6 * count(3)


class BatchRIXSExecutor:
    """Evaluate RIXS on an ensemble of Hamiltonians with dense FP64 host preparation."""

    def __init__(
        self, device: Literal["auto", "cpu", "gpu"] = "auto", numerical_mode: NumericalMode = "strict",
        *, config: NumericalModeConfig | None = None,
    ) -> None:
        self.config = config or NumericalModeConfig(numerical_mode=numerical_mode)
        self.device = _select_device(device)
        self.hardware_info = {
            "device_kind": self.device.platform if self.device is not None else "cpu",
            "device_name": self.device.device_kind if self.device is not None else platform.machine(),
            "backend_library": "jax" if self.device is not None else "numpy",
            "jax_version": jax.__version__ if HAS_JAX else None,
        }
        self._executables: dict[tuple[Any, ...], Any] = {}

    def _evaluate(
        self, rows: Sequence[_SpectralInputs], mixed: bool, grids: tuple[Any, ...],
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Vectorize same-shape models, compile once per signature, and synchronize device timers."""
        compile_s = 0.0
        started = perf_counter()
        if self.device is None:
            result = [_spectrum(np, _numpy_scan, mixed, *row.arrays(), *grids) for row in rows]
            maps, xas = map(np.stack, zip(*result))
        else:
            # Each operator batch is uploaded once for all polarizations and incident energies.
            host = [np.stack(col) for col in zip(*(row.arrays() for row in rows))]
            args = (*[jax.device_put(a, self.device) for a in host], *grids)
            signature = (mixed, tuple((a.shape, a.dtype.name) for a in args))
            if signature not in self._executables:
                tic = perf_counter()

                def one(*inputs: Any) -> tuple[Any, Any]:
                    return _spectrum(jnp, jax.lax.map, mixed, *inputs)

                if self.config.numerical_mode == "ensemble":
                    # A scalar model kernel preserves its contraction order when a
                    # partially completed chunk is resumed at a different width.
                    def batched(*arrays: Any) -> tuple[Any, Any]:
                        def per_model(row: tuple[Any, ...]) -> tuple[Any, Any]:
                            return one(*row, *arrays[len(host):])
                        return jax.lax.map(per_model, arrays[:len(host)])
                else:
                    batched = jax.vmap(one, in_axes=(0,) * len(host) + (None,) * len(grids))
                with jax.default_matmul_precision("highest"):
                    self._executables[signature] = jax.jit(batched).lower(*args).compile()
                compile_s = perf_counter() - tic
            result = jax.block_until_ready(self._executables[signature](*args))
            maps, xas = map(np.asarray, result)
        return maps, xas, compile_s, perf_counter() - started - compile_s

    def run_grid(
        self, configs: Sequence[BilayerEmbeddingConfig | BilayerEmbeddingModel],
        ominc_ev: ArrayLike, eloss_ev: ArrayLike, *, geometry: RIXSGeometry | None = None,
        pol_in: str = "pi", pol_out: str = "unpolarized", intrinsic_fwhm_ev: float = .08,
        temperature_k: float = 20.0, exclude_gs_manifold_dim: int = 0, chunk_size: int = 4,
        seed: int = 42, perturbation_stds: Mapping[str, float] | None = None,
        checkpoint_path: str | Path | None = None, max_workspace_mib: float | None = None,
    ) -> BatchRIXSResult:
        """Evaluate and optionally resume independent parameter points.

        In ensemble mode, perturbation_stds specifies independent Gaussian
        displacements (configuration units). With no perturbations, evaluate the
        supplied configurations verbatim. A checkpoint can be extended with new
        rows as long as all previously completed base configurations agree. The
        optional memory limit reduces the chunk size before model construction.
        """
        started = perf_counter()
        om = _grid(ominc_ev, "ominc_ev")
        loss = _grid(eloss_ev, "eloss_ev", increasing=True)
        if len(configs) == 0 or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("run_grid requires at least one model and a positive chunk_size")
        if not np.isfinite([temperature_k, intrinsic_fwhm_ev]).all() or temperature_k < 0 or intrinsic_fwhm_ev <= 0:
            raise ValueError("Temperature must be finite and nonnegative and FWHM finite and positive")
        if not isinstance(exclude_gs_manifold_dim, (int, np.integer)) or exclude_gs_manifold_dim < 0:
            raise ValueError("exclude_gs_manifold_dim must be a nonnegative integer")
        mode = self.config.numerical_mode
        stds = dict(sorted((perturbation_stds or {}).items()))
        if (stds or checkpoint_path is not None) and mode != "ensemble":
            raise ValueError("Perturbations and checkpoints require ensemble mode")
        names = {f.name for f in fields(BilayerEmbeddingConfig) if f.name.endswith("_ev")}
        if set(stds) - names or any(not np.isfinite(v) or v < 0 for v in stds.values()):
            raise ValueError("Expected nonnegative finite standard deviations for continuous energy parameters")
        base = [m.config if isinstance(m, BilayerEmbeddingModel) else m for m in configs]
        if not all(isinstance(c, BilayerEmbeddingConfig) for c in base):
            raise TypeError("Each batch row must be a BilayerEmbeddingConfig or BilayerEmbeddingModel")
        dimensions = {_hilbert_dimensions(c) for c in base}
        # Fast validation can execute the strict kernel, so budget for that too.
        plans = [estimate_rixs_memory_budget(ni, nm, len(om), len(loss)) for ni, nm in dimensions]
        largest = max(plans, key=lambda plan: plan.total_bytes)
        chunk_size = min(len(base), chunk_size)
        if max_workspace_mib is not None:
            if not np.isfinite(max_workspace_mib) or max_workspace_mib <= 0:
                raise ValueError("max_workspace_mib must be finite and positive")
            capacity = int(max_workspace_mib // largest.total_mib)
            if capacity < 1:
                raise MemoryError(f"A single RIXS model needs an estimated {largest.total_mib:.2f} MiB "
                                  f"with a workspace limit of {max_workspace_mib:.2f} MiB")
            chunk_size = min(chunk_size, capacity)
        geom = geometry or RIXSGeometry(853., 150., 20.)
        incoming = geom.polarization_in(pol_in)
        out_names = ("pi", "sigma") if pol_out.lower() == "unpolarized" else (pol_out,)
        outgoing = np.stack([geom.polarization_out(name) for name in out_names])
        grids = (om, loss, np.asarray(max(intrinsic_fwhm_ev / 2, 1e-4)))
        if self.device is not None:
            grids = tuple(jax.device_put(g, self.device) for g in grids)

        store = None
        completed: set[int] = set()
        if checkpoint_path is not None:
            fingerprint = _digest([1, _base_hash(configs[0]), om, loss, asdict(geom), pol_in, pol_out,
                                   temperature_k, intrinsic_fwhm_ev, exclude_gs_manifold_dim, stds,
                                   self.config.prediction_mode, self.hardware_info])
            store = BatchCheckpointStore(checkpoint_path, fingerprint, mode, seed)
            completed = set(store.completed_indices()).intersection(range(len(base)))
        rng = np.random.Generator(np.random.Philox(seed))
        maps = np.empty((len(base), len(om), len(loss)))
        xas = np.empty((len(base), len(om)))
        checked = (sorted(set((0, len(base) // 2, len(base) - 1))) if mode in ("balanced", "fast") else [])
        strict_checks: dict[int, np.ndarray] = {}
        compile_s = kernel_s = 0.0
        report = None
        own_trace = not tracemalloc.is_tracing()
        if own_trace:
            tracemalloc.start()
        try:
            def evaluate_chunk(
                entries: list[tuple[int, BilayerEmbeddingConfig]], mixed: bool, verify: bool,
            ) -> None:
                nonlocal compile_s, kernel_s
                groups: dict[tuple[int, ...], list[tuple[int, _SpectralInputs]]] = {}
                prepared: dict[BilayerEmbeddingConfig | int, _SpectralInputs] = {}
                for index, cfg in entries:
                    supplied = configs[index]
                    use_model = isinstance(supplied, BilayerEmbeddingModel) and supplied.config == cfg
                    cache_key = id(supplied) if use_model else cfg
                    if cache_key not in prepared:
                        model = supplied if use_model else BilayerEmbeddingModel(cfg)
                        prepared[cache_key] = _prepare(model, incoming, outgoing, temperature_k, exclude_gs_manifold_dim)
                    row = prepared[cache_key]
                    shape = (len(row.final_energy), len(row.inter_energy), len(row.weights))
                    groups.setdefault(shape, []).append((index, row))
                for group in groups.values():
                    indices, inputs = zip(*group)
                    spec, absorp, comp, wall = self._evaluate(inputs, mixed, grids)
                    maps[list(indices)], xas[list(indices)] = spec, absorp
                    compile_s += comp
                    kernel_s += wall
                    if verify:
                        invalid = ~np.all(np.isfinite(spec) & (spec >= 0), axis=(1, 2))
                        selected = [(idx, row) for (idx, row), bad in zip(group, invalid)
                                    if idx in checked or bad]
                        if selected:
                            check_ids, check_rows = zip(*selected)
                            ref, _, comp, wall = self._evaluate(check_rows, False, grids)
                            compile_s += comp
                            kernel_s += wall
                            strict_checks.update(zip(check_ids, ref))

            for start in range(0, len(base), chunk_size):
                pending = []
                metadata: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
                for i in range(start, min(start + chunk_size, len(base))):
                    if i in completed and store is not None:
                        saved, maps[i], xas[i], state = store.load(i)
                        if saved["base_hash"] != _base_hash(configs[i]):
                            raise ValueError(f"Changed configuration at completed checkpoint index {i}")
                        rng.bit_generator.state = state
                        continue
                    updates = {name: getattr(base[i], name) + rng.normal(0., sd) for name, sd in stds.items()}
                    cfg = replace(base[i], **updates) if updates else base[i]
                    pending.append((i, cfg))
                    if store is not None:
                        metadata[i] = (dict(asdict(cfg), base_hash=_base_hash(configs[i])), rng.bit_generator.state)
                evaluate_chunk(pending, mode == "fast", bool(checked))
                if store is not None:
                    for i, (parameters, state) in metadata.items():
                        store.save(i, parameters, maps[i], xas[i], state)
            if checked:
                checked = sorted(strict_checks)
                strict = np.stack([strict_checks[i] for i in checked])
                _, report = MixedPrecisionParityGate(self.config).enforce(strict, maps[checked], loss)
                if report.fallback_triggered:
                    for start in range(0, len(base), chunk_size):
                        indices = range(start, min(start + chunk_size, len(base)))
                        evaluate_chunk([(i, base[i]) for i in indices], False, False)
            peak_kb = tracemalloc.get_traced_memory()[1] / 1024
        finally:
            if own_trace:
                tracemalloc.stop()
        gpu_bytes = None
        if self.hardware_info["device_kind"] == "gpu":
            stats = self.device.memory_stats() or {}
            gpu_bytes = stats.get("peak_bytes_in_use")
        fallback = bool(report and report.fallback_triggered)
        provenance = dict(requested_numerical_mode=mode, effective_numerical_mode="strict" if fallback else mode,
                          prediction_mode=self.config.prediction_mode, fallback_triggered=fallback,
                          parity_indices=checked, resumed_count=len(completed), computed_count=len(base) - len(completed),
                          eigensystem="host_fp64", allow_unverified_fast=self.config.allow_unverified_fast,
                          memory_plan=dict(chunk_size=chunk_size, estimated_chunk_mib=largest.total_mib * chunk_size,
                                           largest_single_model_bytes=asdict(largest), max_workspace_mib=max_workspace_mib),
                          perturbation_stds=stds, seed=seed if mode == "ensemble" else None)
        return BatchRIXSResult(maps, xas, self.hardware_info.copy(), compile_s, kernel_s,
                               perf_counter() - started, peak_kb, gpu_bytes, report, provenance)


def benchmark_ad_and_gpu_parity(
    device: Literal["auto", "cpu", "gpu"] = "auto",
    batch_sizes: Sequence[int] = (1, 4, 16),
) -> dict[str, Any]:
    """Measure AD, experimental design and cold batch-grid execution on this host.

    Each timing counts a complete batch of distinct atomic Hamiltonians. A
    spectrum is one incident-energy/loss map with two outgoing polarizations.
    The auxiliary probe precisions and observation errors are synthetic.
    """
    from dataclasses import asdict, replace
    from mattercu.inference.differentiable import (
        CandidateProbeExperiment, DifferentiableRIXSModel, SUPPORTED_AD_PARAMETERS,
        compute_fisher_identifiability, rank_next_experiments_by_eig,
    )

    sizes = tuple(batch_sizes)
    if not sizes or any(int(b) != b or b < 1 for b in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    atomic = BilayerEmbeddingConfig(model_type="single_site_atomic_3d8", zeeman_splitting_ev=0.0)
    embedded = BilayerEmbeddingConfig(max_bath_holes=1, zeeman_splitting_ev=0.0,
                                      j_interlayer_ev=0.023, u_pd_screen_ev=0.35)
    geometry = RIXSGeometry(853., 149., 31., phi_deg=17.)
    incident = np.array([852.85, 853.05, 853.35])
    loss = np.linspace(0., 2.5, 101)
    ad_incident, ad_loss = incident[1:2], np.array([0.07, 0.51, 1.34])
    cluster_names = ("t_perp_ev", "delta_apical_ev", "v_planar_bath_ev",
                     "delta_planar_ev", "u_pd_screen_ev", "j_interlayer_ev")
    atomic_names = tuple(n for n in SUPPORTED_AD_PARAMETERS if n not in cluster_names)
    atomic_ad = DifferentiableRIXSModel(atomic, geometry)
    cases = {}
    for label, config, model, names in (
        ("atomic", atomic, atomic_ad, atomic_names),
        ("embedded", embedded, DifferentiableRIXSModel(embedded, geometry), cluster_names),
    ):
        cases[label] = {
            "config": asdict(config),
            "rixs": model.verify_gradients_against_fd(names, ad_incident, ad_loss,
                                                      step_sizes=(1e-4, 1e-5, 1e-6)),
            "xas": model.verify_gradients_against_fd(names, ad_incident, step_sizes=(1e-5,)),
        }

    # RIXS derivatives quantify prediction sensitivity. A separate, sparse XAS
    # measurement is the only existing observation used in the design ranking.
    names = ("ten_dq_ev", "zeta_3d_ev", "gamma_ev", "edge_energy_ev")
    prior = np.array([0.20, 0.02, 0.06, 0.15])
    _, jac, diag = atomic_ad.rixs_and_jacobian(incident, loss, names)
    _, xas_jac, _ = atomic_ad.xas_and_jacobian(incident, names)
    sigma = 0.003
    fisher = compute_fisher_identifiability(jac, sigma, names, prior_stds=prior)
    existing = np.outer(xas_jac[0], xas_jac[0]) / sigma**2
    probes = [
        CandidateProbeExperiment("XAS energy scan", "xas", xas_jac[1:], sigma),
        CandidateProbeExperiment("Raman field proxy", "raman", [[1., 0., 0., 0.]], 0.05),
        CandidateProbeExperiment("XPS edge proxy", "xps", [[0., 0., 0., 1.]], 0.08),
    ]
    design = rank_next_experiments_by_eig(probes, prior, existing, jac)
    geometry_args = {"geometry": geometry, "temperature_k": 20., "intrinsic_fwhm_ev": 0.08}
    strict = BatchRIXSExecutor(device=device, numerical_mode="strict").run_grid(
        [atomic], incident, loss, **geometry_args)
    mixed = BatchRIXSExecutor(device=device, numerical_mode="fast").run_grid(
        [atomic], incident, loss, **geometry_args)
    dense = BilayerEmbeddingModel(atomic)
    pol_in = geometry.polarization_in("pi")
    pol_out = [geometry.polarization_out(s) for s in ("sigma", "pi")]
    dense_map = dense.compute_rixs_2d(incident, loss, pol_in, pol_out, 0.08, 20.)
    dense_xas = dense.compute_xas(incident, pol_in, 20.)
    if mixed.parity_report is None:
        raise RuntimeError("Fast batch completed without its FP64 parity report")

    timings = []
    for b in sizes:
        configs = [replace(atomic, ten_dq_ev=atomic.ten_dq_ev + 0.001 * k) for k in range(b)]
        result = BatchRIXSExecutor(device=device, numerical_mode="strict").run_grid(
            configs, incident, loss, chunk_size=b, **geometry_args)
        plan = estimate_rixs_memory_budget(len(dense.H_init), len(dense.H_inter),
                                           len(incident), len(loss), b, "strict")
        timings.append({
            "batch_size": b, "spectra_per_s": b / result.wall_time_s,
            "wall_time_s": result.wall_time_s, "compile_time_s": result.compile_time_s,
            "steady_state_wall_time_s": result.steady_state_wall_time_s,
            "peak_cpu_alloc_kb": result.peak_cpu_alloc_kb,
            "peak_gpu_bytes": result.peak_gpu_bytes,
            "memory_plan": dict(asdict(plan), total_bytes=plan.total_bytes, total_mib=plan.total_mib),
        })

    return {
        "data_category": "synthetic", "hardware_info": strict.hardware_info,
        "geometry": asdict(geometry), "temperature_k": 20., "intrinsic_fwhm_ev": 0.08,
        "pol_in": "pi", "pol_out": "unpolarized", "fixed_edge_anchor": True,
        "incident_ev": incident.tolist(), "loss_ev": loss.tolist(),
        "ad_incident_ev": ad_incident.tolist(), "ad_loss_ev": ad_loss.tolist(),
        "ad": cases, "ad_diagnostics": diag,
        "fisher": {"parameter_names": names, "noise_sigma": sigma, "prior_stds": prior.tolist(),
                   "whitened_j_singular_values": fisher.singular_values.tolist(),
                   "matrix": fisher.fisher_matrix.tolist(), "condition_number": fisher.condition_number,
                   "contraction_ratios": fisher.contraction_ratios.tolist()},
        "design": {"existing_xas_energy_ev": incident[0], "existing_fisher": existing.tolist(),
                   "current_covariance": design.current_covariance.tolist(),
                   "candidates": [{"name": p.name, "probe": p.probe,
                                   "jacobian": np.asarray(p.jacobian).tolist(),
                                   "noise_sigma": p.noise_sigma} for p in probes],
                   "ranking": [{"name": r.name, "probe": r.probe, "eig_nats": r.eig,
                                "logdet_reduction": r.d_optimality, "trace_reduction": r.a_optimality,
                                "predictive_variance_reduction": r.predictive_variance_reduction}
                               for r in design.rankings]},
        "parity": {"report": asdict(mixed.parity_report), "provenance": mixed.provenance,
                   "thresholds": asdict(NumericalModeConfig(numerical_mode="fast")),
                   "dense_strict_max_abs_error": float(np.max(abs(dense_map - strict.spectra[0]))),
                   "dense_strict_xas_max_abs_error": float(np.max(abs(dense_xas - strict.xas[0]))),
                   "strict": strict.spectra[0].tolist(), "fast_effective": mixed.spectra[0].tolist(),
                   "strict_xas": strict.xas[0].tolist(), "fast_effective_xas": mixed.xas[0].tolist()},
        "throughput": timings,
    }
