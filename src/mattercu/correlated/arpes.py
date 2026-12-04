"""One-particle Bloch spectra, local DOS and the occupied photoemission forward model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.correlated import (
    AnalyticContinuationReport,
    ARPESConfig,
    ARPESResult,
    FrequencyGrid,
    GreensFunctionContract,
    OrbitalBasisConvention,
)
from mattercu.contracts.records import ProvenanceRecord
from mattercu.electronic.wannier90 import Wannier90Hamiltonian
from .analytic_continuation import ContinuationResult, _quadrature_weights
from .dmft import DMFTLatticeProblem, _k_points


@dataclass(frozen=True)
class LatticeSpectralFunction:
    """Per-spin full Bloch trace and diagonals, ordered (k, omega[, orbital])."""

    grid: FrequencyGrid
    k_points_rlu: np.ndarray
    spectral_function: np.ndarray
    spectral_orbitals: np.ndarray
    correlated_orbitals: tuple[int, ...]
    coordinate_kind: str
    continuation_report: AnalyticContinuationReport | None
    orbital_samples: np.ndarray | None

    @property
    def uncertainty_std(self):
        if self.orbital_samples is not None:
            return self.orbital_samples.sum(axis=-1).std(axis=0, ddof=self._ddof)
        return None

    @property
    def _ddof(self):
        return int(self.continuation_report is not None and self.continuation_report.method == "tikhonov_mem")

    @property
    def fermi_surface(self):
        """Interpolated Fermi-level intensity A(k,0) at the supplied points."""
        w = self.grid.values_ev
        if not w[0] <= 0 <= w[-1]:
            raise ValueError("The energy grid must bracket zero for a Fermi-surface map")
        return np.array([np.interp(0.0, w, curve) for curve in self.spectral_function])


def _same_real_grid(source, target):
    if (
        source.kind != "real"
        or source.broadening_eta_ev != target.broadening_eta_ev
        or not np.array_equal(source.values_ev, target.values_ev)
    ):
        raise ValueError("The self-energy and spectrum must use the same retarded frequency grid")


def _sigma_matrix(value, grid, basis):
    if isinstance(value, (GreensFunctionContract, ContinuationResult)):
        _same_real_grid(value.grid, grid)
        if isinstance(value, GreensFunctionContract):
            if value.basis != basis or value.self_energy_Sigma is None:
                raise ValueError("Supply a self-energy in the lattice's active orbital basis")
            value = value.self_energy_Sigma
        else:
            value = value.real_gf
    m = len(basis.orbital_labels)
    shape = (len(grid.values_ev), m, m)
    if value is None:
        return np.zeros(shape, complex)
    sigma = np.asarray(value, dtype=complex)
    if m == 1 and sigma.shape == shape[:1]:
        sigma = sigma[:, None, None]
    if sigma.shape != shape or not np.all(np.isfinite(sigma)):
        raise ValueError(f"The active self-energy must be finite with shape {shape}")
    return sigma


def _nonnegative(a):
    if not np.all(np.isfinite(a)) or np.any(a < -1e-12):
        raise ValueError("Noncausal spectrum: diagonal spectral weight must be finite and nonnegative")
    return np.maximum(a, 0.0)


def compute_lattice_spectral_function(
    lattice: DMFTLatticeProblem | Wannier90Hamiltonian,
    k_points_rlu,
    real_grid,
    self_energy_real=None,
    mu_ev=0.0,
    v_dc_ev=0.0,
    *,
    h_k_path=None,
    continuation_report=None,
    self_energy_samples=None,
):
    """Invert the full lattice matrix, including spectator orbitals, on any supplied path.

    A scalar ContinuationResult carries its self-energy draws through every
    inversion. Matrix self-energies can supply joint (draw,omega,m,m) samples.
    All energies are relative to the chemical potential on the output axis.
    """
    k = _k_points(k_points_rlu).copy()
    k.setflags(write=False)
    if real_grid.kind != "real" or not np.all(np.isfinite([mu_ev, v_dc_ev])):
        raise ValueError("Use a retarded real grid and finite chemical and double-counting potentials")
    if isinstance(lattice, Wannier90Hamiltonian):
        hr = lattice
        hk = hr.bloch_hamiltonian(k) if h_k_path is None else h_k_path
        labels = hr.orbital_labels or tuple(f"w{i}" for i in range(hr.num_wann))
        lattice = DMFTLatticeProblem(
            "wannier",
            h_k_ev=hk,
            correlated_orbitals=tuple(range(hr.num_wann)),
            basis=OrbitalBasisConvention(labels),
            k_points_rlu=k,
        )
        hk = lattice.h_k_ev
    else:
        hk = lattice.bloch_matrices(k, h_k_path=h_k_path)
    if isinstance(self_energy_real, ContinuationResult):
        if self_energy_samples is not None or continuation_report is not None:
            raise ValueError("The continuation already supplies its report and samples")
        self_energy_samples = self_energy_real.real_gf_samples
        continuation_report = self_energy_real.report

    def diagonals(value):
        sigma = _sigma_matrix(value, real_grid, lattice.basis)
        a = np.empty((len(k), len(real_grid.values_ev), hk.shape[-1]))
        for sl, resolvent in lattice._resolvent_blocks(real_grid, hk, sigma, mu_ev, v_dc_ev):
            diagonal = resolvent.diagonal(axis1=-2, axis2=-1)
            a[:, sl] = _nonnegative(-diagonal.imag.swapaxes(0, 1) / np.pi)
        return a

    central = diagonals(self_energy_real)
    samples = None
    if self_energy_samples is not None:
        if len(self_energy_samples) < (
            2 if continuation_report and continuation_report.method == "tikhonov_mem" else 1
        ):
            raise ValueError("Too few self-energy samples for the requested uncertainty method")
        samples = np.stack([diagonals(s) for s in self_energy_samples])
    coordinate = "bethe_semicircular_energy_quantile" if lattice.kind == "bethe" else "crystal_momentum_rlu"
    return LatticeSpectralFunction(
        real_grid,
        k,
        central.sum(axis=-1),
        central,
        lattice.correlated_orbitals,
        coordinate,
        continuation_report,
        samples,
    )


@dataclass(frozen=True)
class LocalDOS:
    grid: FrequencyGrid
    orbital_dos: np.ndarray
    total_dos: np.ndarray
    integrated_weight: np.ndarray
    low_energy_window_ev: float
    lower_hubbard_weight: np.ndarray
    low_energy_weight: np.ndarray
    upper_hubbard_weight: np.ndarray
    band_narrowing_ratio: np.ndarray | None


def compute_local_dos(
    greens_function_or_lattice,
    real_grid=None,
    self_energy_real=None,
    mu_ev=0.0,
    v_dc_ev=0.0,
    *,
    low_energy_window_ev=0.5,
    k_weights=None,
):
    """Active-orbital DOS for a local Green function or DMFT Brillouin-zone integral.

    A sampled spectrum can instead be integrated with Brillouin-zone weights
    (equal by default). The three weight windows are split at +/- the supplied
    cutoff. The optional band-narrowing estimate is 1/(1-d Re Sigma_mm/dw)
    at zero. A nonpositive denominator gives NaN outside the quasiparticle regime.
    """
    obj = greens_function_or_lattice
    if k_weights is not None and not isinstance(obj, LatticeSpectralFunction):
        raise ValueError("k_weights apply to a sampled lattice spectrum")
    sigma = None
    if isinstance(obj, LatticeSpectralFunction):
        grid = obj.grid
        if k_weights is not None:
            k_weights = np.asarray(k_weights)
            if (
                k_weights.shape != (len(obj.k_points_rlu),)
                or not np.all(np.isfinite(k_weights))
                or np.any(k_weights < 0)
                or not np.any(k_weights > 0)
            ):
                raise ValueError("Supply finite nonnegative Brillouin-zone weights with positive sum")
        orbital = np.average(obj.spectral_orbitals, axis=0, weights=k_weights)
    elif isinstance(obj, GreensFunctionContract):
        grid = obj.grid
        orbital = _nonnegative(obj.spectral_function_matrix().diagonal(axis1=1, axis2=2).real)
        sigma = obj.self_energy_Sigma
    elif isinstance(obj, DMFTLatticeProblem):
        grid = real_grid
        if grid is None or grid.kind != "real":
            raise ValueError("A real grid is required for the lattice DOS")
        sigma = _sigma_matrix(self_energy_real, grid, obj.basis)
        g = obj.local_green(grid, sigma, mu_ev, v_dc_ev)
        orbital = _nonnegative(-g.diagonal(axis1=1, axis2=2).imag / np.pi)
    else:
        raise TypeError("Expected a real Green function, DMFT lattice or sampled lattice spectrum")
    w = grid.values_ev
    if len(w) < 2 or not np.isfinite(low_energy_window_ev) or low_energy_window_ev <= 0:
        raise ValueError("DOS integration requires multiple energies and a positive low-energy window")
    # Insert the cuts into the quadrature so that partial bins count exactly once.
    cuts = np.clip([-low_energy_window_ev, low_energy_window_ev], w[0], w[-1])
    x = np.union1d(w, cuts)
    y = np.column_stack([np.interp(x, w, channel) for channel in orbital.T])
    lo, hi = np.searchsorted(x, cuts)
    lower, middle, upper = [
        trapezoid(y[s], x=x[s], axis=0) for s in (slice(None, lo + 1), slice(lo, hi + 1), slice(hi, None))
    ]
    z = None
    if sigma is not None and w[0] < 0 < w[-1]:
        left = np.searchsorted(w, 0.0, side="left") - 1
        right = np.searchsorted(w, 0.0, side="right")
        slope = ((sigma[right] - sigma[left]) / (w[right] - w[left])).diagonal().real
        z = np.divide(1.0, 1.0 - slope, out=np.full_like(slope, np.nan), where=slope < 1)
    return LocalDOS(
        grid,
        orbital,
        orbital.sum(axis=1),
        lower + middle + upper,
        low_energy_window_ev,
        lower,
        middle,
        upper,
        z,
    )


@dataclass(frozen=True)
class DipoleMatrixElementModel:
    """Complex amplitudes M_m, or a callable M(k_points_rlu, polarization, photon_energy_ev)."""

    amplitudes: np.ndarray | Callable

    def evaluate(self, k, n_orbitals, polarization=None, photon_energy_ev=None):
        values = (
            self.amplitudes(k, polarization, photon_energy_ev)
            if callable(self.amplitudes)
            else self.amplitudes
        )
        matrix = np.broadcast_to(np.asarray(values, dtype=complex), (len(k), n_orbitals))
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Dipole amplitudes must be finite")
        return matrix


@dataclass(frozen=True, kw_only=True)
class ARPESSimulation(ARPESResult):
    spectral_orbitals: np.ndarray
    mode: str
    warning: str | None
    energy_fwhm_ev: float
    momentum_fwhm_rlu: float
    occupied_weight_before_resolution: float
    occupied_weight_after_resolution: float

    @property
    def approximate_spectral_function_only(self):
        return self.mode == "approximate_spectral_function_only"

    @property
    def continuation_report(self):
        return self.continuation


def _broaden_axis(signal, x, fwhm, axis):
    if not np.isfinite(fwhm) or fwhm < 0:
        raise ValueError("Resolution FWHM must be finite and nonnegative")
    if fwhm == 0 or len(x) == 1:
        return signal
    step = np.diff(x)
    if np.any(step <= 0):
        raise ValueError("Resolution convolution requires distinct successive path coordinates")
    sigma = fwhm / np.sqrt(8 * np.log(2))
    if np.allclose(step, step[0], rtol=1e-9, atol=0):
        # Whole-sample reflection conserves the trapezoidal endpoint weights.
        return gaussian_filter1d(signal, sigma / step[0], axis=axis, mode="mirror")
    # Convolve in physical coordinates. Normalize each source cell's truncated
    # kernel to conserve its mass on a nonuniform finite detector window.
    weights = _quadrature_weights(x)
    kernel = np.exp(-0.5 * ((x[:, None] - x) / sigma) ** 2)
    kernel *= weights / (weights @ kernel)
    return np.moveaxis(kernel @ np.moveaxis(signal, axis, 0), 0, axis)


class ARPESForwardModel:
    """Fermi weighting, incoherent orbital dipole intensities and Gaussian resolution."""

    def simulate(
        self,
        spectrum: LatticeSpectralFunction,
        *,
        temperature_k=290.0,
        matrix_elements=None,
        polarization=None,
        photon_energy_ev=None,
        energy_fwhm_ev=0.0,
        momentum_fwhm_rlu=0.0,
        provenance=None,
    ):
        k, grid = spectrum.k_points_rlu, spectrum.grid
        report = spectrum.continuation_report
        provenance = provenance or (
            report.provenance
            if report
            else ProvenanceRecord("unverified_prediction", "Supplied lattice spectrum")
        )
        config = ARPESConfig(grid, k, temperature_k, provenance)
        w = grid.values_ev
        fermi = expit(-w / (temperature_k * KB_MEV_PER_K * 1e-3))
        along_path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]
        orbitals = spectrum.spectral_orbitals
        if matrix_elements is None:
            strengths = np.ones((len(k), orbitals.shape[-1]))
            mode = "approximate_spectral_function_only"
            warning = (
                "Photoemission dipole matrix elements omitted; output is Fermi-weighted broadened "
                "A(k, omega), NOT full experimental ARPES intensity."
            )
        else:
            model = (
                matrix_elements
                if isinstance(matrix_elements, DipoleMatrixElementModel)
                else DipoleMatrixElementModel(matrix_elements)
            )
            strengths = abs(model.evaluate(k, orbitals.shape[-1], polarization, photon_energy_ev)) ** 2
            mode, warning = "with_dipole_matrix_elements", None

        def occupy(a):
            return np.einsum("kwm,km->kw", a, strengths) * fermi

        def resolve(occupied):
            energy = _broaden_axis(occupied, w, energy_fwhm_ev, axis=1)
            return _broaden_axis(energy, along_path, momentum_fwhm_rlu, axis=0)

        def area(a):
            kw = _quadrature_weights(along_path) if len(k) > 1 else np.ones(1)
            ew = _quadrature_weights(w) if len(w) > 1 else np.ones(1)
            return float(kw @ a @ ew)

        occupied = occupy(orbitals)
        intensity = resolve(occupied)
        std = None
        if spectrum.orbital_samples is not None:
            std = np.std([resolve(occupy(a)) for a in spectrum.orbital_samples], axis=0, ddof=spectrum._ddof)
        return ARPESSimulation(
            config,
            spectrum.spectral_function,
            intensity,
            std,
            report,
            spectral_orbitals=orbitals,
            mode=mode,
            warning=warning,
            energy_fwhm_ev=energy_fwhm_ev,
            momentum_fwhm_rlu=momentum_fwhm_rlu,
            occupied_weight_before_resolution=area(occupied),
            occupied_weight_after_resolution=area(intensity),
        )
