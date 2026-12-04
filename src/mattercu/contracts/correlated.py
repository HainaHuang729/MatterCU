"""Correlated-electron contracts. Energies are in eV and temperature is in K."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.records import ProvenanceRecord


def _array(value, dtype, name):
    if dtype == np.float64 and np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.array(value, dtype=dtype, copy=True)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


def _dagger(a):
    return a.conj().swapaxes(-1, -2)


def _hermitian(a):
    return (a + _dagger(a)) / 2


def _positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _default_provenance():
    return ProvenanceRecord("unverified_prediction", "User-specified correlated-electron model")


@dataclass(frozen=True)
class FrequencyGrid:
    """Ascending frequencies. Constructors use the nonnegative Matsubara branch.

    A supplied signed Matsubara grid can carry independent reflection data.
    The zero bosonic frequency belongs to the boundary of the upper half-plane.
    """

    kind: Literal["matsubara_fermionic", "matsubara_bosonic", "real"]
    values_ev: np.ndarray
    beta_ev_inv: float | None = None
    broadening_eta_ev: float = 0.0

    def __post_init__(self):
        w = _array(self.values_ev, np.float64, "values_ev")
        if w.ndim != 1 or not w.size or np.any(np.diff(w) <= 0):
            raise ValueError("values_ev must be a nonempty strictly increasing vector")
        eta = self.broadening_eta_ev
        beta = self.beta_ev_inv
        if beta is not None and not (np.isfinite(beta) and beta > 0):
            raise ValueError("beta_ev_inv must be finite and positive")
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("broadening_eta_ev must be finite and nonnegative")
        if self.kind == "real":
            if eta == 0:
                raise ValueError("A retarded grid requires positive broadening")
        elif self.kind in ("matsubara_fermionic", "matsubara_bosonic"):
            if beta is None:
                raise ValueError("A Matsubara grid requires beta_ev_inv")
            index = w * beta / (2 * np.pi) - (0.5 if self.kind == "matsubara_fermionic" else 0)
            roundoff = 8 * np.finfo(float).eps * np.abs(index)
            if np.any(np.abs(index - np.rint(index)) > 1e-9 + roundoff):
                raise ValueError("Frequencies are incommensurate with the Matsubara grid")
        else:
            raise ValueError(f"Unknown frequency grid {self.kind!r}")
        object.__setattr__(self, "values_ev", w)

    @classmethod
    def matsubara_fermionic(cls, beta_ev_inv, n_matsubara):
        n = np.arange(_positive_int(n_matsubara, "n_matsubara"))
        if beta_ev_inv is None or not (np.isfinite(beta_ev_inv) and beta_ev_inv > 0):
            raise ValueError("beta_ev_inv must be positive")
        return cls("matsubara_fermionic", (2 * n + 1) * np.pi / beta_ev_inv, beta_ev_inv)

    @classmethod
    def matsubara_bosonic(cls, beta_ev_inv, n_matsubara):
        n = np.arange(_positive_int(n_matsubara, "n_matsubara"))
        if beta_ev_inv is None or not (np.isfinite(beta_ev_inv) and beta_ev_inv > 0):
            raise ValueError("beta_ev_inv must be positive")
        return cls("matsubara_bosonic", 2 * n * np.pi / beta_ev_inv, beta_ev_inv)

    @classmethod
    def real_axis(cls, omega_min_ev, omega_max_ev, n_freq, broadening_eta_ev):
        w = np.linspace(omega_min_ev, omega_max_ev, _positive_int(n_freq, "n_freq", 2))
        return cls("real", w, broadening_eta_ev=broadening_eta_ev)

    @property
    def complex_frequencies(self):
        if self.kind == "real":
            return self.values_ev + 1j * self.broadening_eta_ev
        return 1j * self.values_ev


@dataclass(frozen=True)
class OrbitalBasisConvention:
    orbital_labels: tuple[str, ...]
    spin_convention: Literal["spin_degenerate", "collinear_spin", "spin_orbital"] = "spin_degenerate"
    gauge_id: str = "wannier90_canonical"
    site_indices: tuple[int, ...] = ()

    def __post_init__(self):
        labels, sites = tuple(self.orbital_labels), tuple(self.site_indices)
        if not labels or not all(isinstance(s, str) and s.strip() for s in labels):
            raise ValueError("Supply at least one nonempty orbital label")
        if sites and len(sites) != len(labels):
            raise ValueError("site_indices must map each orbital to a site")
        for i in sites:
            _positive_int(i, "site index", 0)
        if (
            self.spin_convention not in ("spin_degenerate", "collinear_spin", "spin_orbital")
            or not self.gauge_id
        ):
            raise ValueError("Invalid spin convention or gauge")
        object.__setattr__(self, "orbital_labels", labels)
        object.__setattr__(self, "site_indices", sites)


@dataclass(frozen=True)
class HighFrequencyMoments:
    """Hermitian coefficients of G = c0/z + c1/z² + c2/z³ + ... .

    For a self-energy expansion the same record can store the static
    coefficient in c0 and the coefficient of 1/z in c1.
    """

    c0: np.ndarray
    c1: np.ndarray
    c2: np.ndarray | None = None
    c3: np.ndarray | None = None

    def __post_init__(self):
        for name in ("c0", "c1", "c2", "c3"):
            value = getattr(self, name)
            if value is None and name in ("c2", "c3"):
                continue
            a = _array(value, np.complex128, name)
            if a.ndim != 2 or not a.size or a.shape[0] != a.shape[1] or a.shape != np.shape(self.c0):
                raise ValueError("Moments must be square matrices of the same size")
            if not np.allclose(a, _dagger(a), atol=1e-10, rtol=0):
                raise ValueError(f"{name} must be Hermitian")
            object.__setattr__(self, name, a)


@dataclass(frozen=True)
class GreensFunctionContract:
    grid: FrequencyGrid
    basis: OrbitalBasisConvention
    local_G: np.ndarray
    bath_G0: np.ndarray | None = None
    hybridization_Delta: np.ndarray | None = None
    self_energy_Sigma: np.ndarray | None = None
    sigma_inf_ev: np.ndarray | None = None
    moments_G: HighFrequencyMoments | None = None

    def __post_init__(self):
        m = len(self.basis.orbital_labels)
        for name in ("local_G", "bath_G0", "hybridization_Delta", "self_energy_Sigma", "sigma_inf_ev"):
            value = getattr(self, name)
            if value is None and name != "local_G":
                continue
            a = _array(value, np.complex128, name)
            shape = (m, m) if name == "sigma_inf_ev" else (self.grid.values_ev.size, m, m)
            if a.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if name == "sigma_inf_ev" and not np.allclose(a, _dagger(a), atol=1e-10, rtol=0):
                raise ValueError("sigma_inf_ev must be Hermitian")
            object.__setattr__(self, name, a)
        if self.moments_G is not None and self.moments_G.c0.shape != (m, m):
            raise ValueError("moments_G must use the orbital basis of local_G")

    def check_hermitian_symmetry(self, atol: float = 1e-10) -> tuple[bool, float]:
        """Compare measured conjugate Matsubara pairs when available.

        With upper-half-plane data alone, only the Hermiticity of the spectral
        part and finiteness are observable. Complex orbital gauges are allowed.
        """
        g = self.local_G
        spectral = (g - _dagger(g)) / (2j)
        error = float(np.max(np.abs(spectral - _dagger(spectral))))
        if self.grid.kind != "real":
            w = self.grid.values_ev
            modes = np.rint(w * self.grid.beta_ev_inv / np.pi)
            for i in np.flatnonzero(w <= 0):
                j = np.searchsorted(modes, -modes[i])
                if j == w.size or modes[j] != -modes[i]:
                    return False, float("inf")
                error = max(error, float(np.max(np.abs(g[i] - _dagger(g[j])))))
        return error <= atol, error

    def check_causality(self, atol: float = 1e-9) -> tuple[bool, float]:
        upper = self.grid.complex_frequencies.imag > 0
        if not np.any(upper):
            raise ValueError("Causality requires a frequency in the upper half-plane")
        minimum = np.inf
        for a in (self.local_G, self.bath_G0, self.hybridization_Delta, self.self_energy_Sigma):
            if a is not None:
                if a is self.self_energy_Sigma and self.sigma_inf_ev is not None:
                    a = a - self.sigma_inf_ev
                loss = (_dagger(a[upper]) - a[upper]) / (2j)
                minimum = min(minimum, float(np.min(np.linalg.eigvalsh(loss))))
        return bool(minimum >= -atol), float(minimum)

    def spectral_function_matrix(self) -> np.ndarray:
        if self.grid.kind != "real":
            raise ValueError("A retarded real grid is required for the spectral function")
        return (_dagger(self.local_G) - self.local_G) / (2j * np.pi)

    def check_spectral_positivity(self, atol: float = 1e-9) -> tuple[bool, float]:
        minimum = float(np.min(np.linalg.eigvalsh(self.spectral_function_matrix())))
        return minimum >= -atol, minimum

    def _tail(self, n_tail):
        _positive_int(n_tail, "n_tail")
        if self.grid.kind == "real":
            raise ValueError("Tail diagnostics require Matsubara frequencies")
        idx = np.flatnonzero(self.grid.values_ev > 0)[-n_tail:]
        if not idx.size:
            raise ValueError("Tail diagnostics require positive frequencies")
        z = self.grid.complex_frequencies[idx, None, None]
        return z, z * self.local_G[idx]

    @staticmethod
    def _tail_limit(z, values, odd_power=1):
        # Hermitian spectral moments give even and odd inverse powers on the
        # two matrix components. Extrapolate both so a spurious constant
        # anti-Hermitian component also contributes to the diagnostic.
        h = _hermitian(values)
        if len(z) == 1:
            return values[-1]
        a = values - h
        ratio = z[0].imag / z[-1].imag
        return (h[-1] - ratio**2 * h[0]) / (1 - ratio**2) + (a[-1] - ratio**odd_power * a[0]) / (
            1 - ratio**odd_power
        )

    def spectral_weight_sum_rule(self) -> dict[str, Any]:
        """Compare each canonical orbital's weight to one.

        On a real grid estimate each exterior wing by the Lorentzian matching
        the complex diagonal G at that endpoint. This is exact for one pole
        and asymptotic when the endpoints lie beyond a band. Report both the
        corrected integral and the independent zeroth moment when available.
        """
        m = self.local_G.shape[-1]
        if self.grid.kind == "real":
            if len(self.grid.values_ev) < 2:
                raise ValueError("Spectral integration requires at least two distinct grid points")
            a = self.spectral_function_matrix().diagonal(axis1=1, axis2=2).real
            integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            window = integrate(a, x=self.grid.values_ev, axis=0)
            wings = np.zeros(m)
            for index, sign in ((0, -1), (-1, 1)):
                edge = self.local_G[index].diagonal()
                loss = -edge.imag
                strength = np.divide(
                    self.grid.broadening_eta_ev * abs(edge) ** 2,
                    loss,
                    out=np.zeros_like(loss),
                    where=loss > 0,
                )
                wings += strength * np.arctan2(loss, sign * edge.real) / np.pi
            weight = window + wings
            data = {
                "integrated_weight": window,
                "estimated_wing_weight": wings,
                "corrected_window_weight": weight,
                "method": "trapezoid_with_endpoint_wings",
                "quadrature_passed": bool(np.max(abs(weight - 1)) <= 1e-3),
            }
            if self.moments_G is not None:
                weight = self.moments_G.c0.diagonal().real
                data.update(method="zeroth_moment", missing_window_weight=weight - window)
        else:
            z, zg = self._tail(8)
            weight = self._tail_limit(z, zg).diagonal().real
            data = {"method": "matsubara_tail"}
        error = float(np.max(np.abs(weight - np.ones(m))))
        return dict(
            data,
            weight_per_orbital=weight,
            max_error=error,
            passed=error <= 1e-3 and data.get("quadrature_passed", True),
        )

    def check_high_frequency_tail(self, n_tail: int = 8) -> dict[str, Any]:
        z, zg = self._tail(n_tail)
        if self.moments_G is None:
            return {"available": False, "passed": None}
        c0, c1 = self.moments_G.c0, self.moments_G.c1
        next_coefficient = z * (zg - c0)
        e0 = float(np.max(np.abs(self._tail_limit(z, zg - c1 / z, odd_power=3) - c0)))
        c2 = self.moments_G.c2
        next_limit = (
            self._tail_limit(z, next_coefficient)
            if c2 is None
            else self._tail_limit(z, next_coefficient - c2 / z, odd_power=3)
        )
        e1 = float(np.max(np.abs(next_limit - c1)))
        return {
            "available": True,
            "n_tail": len(z),
            "c0_error": e0,
            "c1_error_ev": e1,
            "raw_c0_error": float(np.max(np.abs(zg - c0))),
            "raw_c1_error_ev": float(np.max(np.abs(next_coefficient - c1))),
            "passed": bool(e0 <= 1e-3 and e1 <= 1e-3 * max(1, np.max(np.abs(c1)))),
        }


@dataclass(frozen=True)
class DoubleCountingSpec:
    """Spin-unpolarized potential. M counts spatial orbitals and n_d counts both spins.

    AMF uses U (n_d - n_d/(2M)) - J (n_d/2 - n_d/(2M)).
    """

    scheme: Literal["FLL", "AMF", "Held", "nominal", "exact_zero", "custom"]
    u_ev: float
    j_ev: float = 0.0
    n_nominal: float | None = None
    custom_potential_ev: float | None = None

    def __post_init__(self):
        if self.scheme not in ("FLL", "AMF", "Held", "nominal", "exact_zero", "custom"):
            raise ValueError("Unknown double-counting scheme")
        if self.scheme == "custom" and self.custom_potential_ev is None:
            raise ValueError("custom requires custom_potential_ev")
        if not all(
            np.isfinite(v)
            for v in (self.u_ev, self.j_ev, self.n_nominal, self.custom_potential_ev)
            if v is not None
        ):
            raise ValueError("Double-counting parameters must be finite")

    def compute_potential_ev(self, n_d: float, n_orbitals: int = 5) -> float:
        m = _positive_int(n_orbitals, "n_orbitals")
        if not np.isfinite(n_d):
            raise ValueError("n_d must be finite")
        u, j = self.u_ev, self.j_ev
        if self.scheme == "exact_zero":
            return 0.0
        if self.scheme == "custom":
            return float(self.custom_potential_ev)
        if self.scheme == "AMF":
            return u * (n_d - n_d / (2 * m)) - j * (n_d / 2 - n_d / (2 * m))
        if self.scheme == "Held":
            return (u + (m - 1) * (2 * u - 5 * j)) / (2 * m - 1) * (n_d - 0.5)
        n = self.n_nominal if self.scheme == "nominal" and self.n_nominal is not None else n_d
        return u * (n - 0.5) - j * (n - 1) / 2


@dataclass(frozen=True)
class DynamicalInteractionSpec:
    """Screened U(z) in eV. Tabulations interpolate on their measured axis.

    A positive-frequency retarded loss table also determines a forward
    dispersion integral, with zero loss assumed beyond the tabulated window.
    Continuing a Matsubara table to the real axis requires a separate model.
    """

    kind: Literal["static", "plasmon_pole", "tabulated_crpa"]
    u_static_ev: float
    u_bare_ev: float
    omega_plasmon_ev: float | None = None
    coupling_g2_ev2: float | None = None
    grid: FrequencyGrid | None = None
    u_values_ev: np.ndarray | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self):
        if not np.all(np.isfinite([self.u_static_ev, self.u_bare_ev])):
            raise ValueError("Interaction energies must be finite")
        if self.kind == "static":
            if not np.isclose(self.u_static_ev, self.u_bare_ev):
                raise ValueError("A static interaction must have equal static and bare limits")
        elif self.kind == "plasmon_pole":
            w = self.omega_plasmon_ev
            if w is None or not np.isfinite(w) or w <= 0:
                raise ValueError("A plasmon pole requires positive omega_plasmon_ev")
            g2 = (self.u_bare_ev - self.u_static_ev) * w / 2
            if g2 < 0 or (
                self.coupling_g2_ev2 is not None
                and not np.isclose(g2, self.coupling_g2_ev2, atol=1e-12, rtol=1e-10)
            ):
                raise ValueError("Pole strength must reproduce the screened static limit")
            object.__setattr__(self, "coupling_g2_ev2", g2)
        elif self.kind == "tabulated_crpa":
            if self.grid is None or self.grid.kind == "matsubara_fermionic":
                raise ValueError("Tabulated U requires a real or bosonic grid")
            a = _array(self.u_values_ev, np.complex128, "u_values_ev")
            if a.shape != self.grid.values_ev.shape:
                raise ValueError("u_values_ev must match its frequency grid")
            object.__setattr__(self, "u_values_ev", a)
        else:
            raise ValueError("Unknown interaction kind")

    def _evaluate(self, z, axis):
        if not np.all(np.isfinite(z)):
            raise ValueError("Use finite evaluation frequencies")
        if self.kind == "static":
            return np.full(np.shape(z), self.u_static_ev, dtype=complex)
        if self.kind == "plasmon_pole":
            w = self.omega_plasmon_ev
            return self.u_bare_ev + 2 * w * self.coupling_g2_ev2 / ((z - w) * (z + w))
        if self.grid.kind != axis:
            raise ValueError(
                "Cross-axis evaluation of tabulated cRPA requires an explicit continuation model"
            )
        x = z.real if axis == "real" else z.imag
        w = self.grid.values_ev
        if np.any(x < w[0]) or np.any(x > w[-1]):
            raise ValueError("Requested frequency lies outside the cRPA table")
        return np.interp(x, w, self.u_values_ev)

    def evaluate_real_axis(self, omega_ev, eta_ev):
        if not np.isfinite(eta_ev) or eta_ev <= 0:
            raise ValueError("Retarded evaluation requires positive eta_ev")
        if (
            self.kind == "tabulated_crpa"
            and self.grid.kind == "real"
            and not np.isclose(eta_ev, self.grid.broadening_eta_ev, rtol=1e-12, atol=0)
        ):
            raise ValueError("Use the broadening of the cRPA table")
        return self._evaluate(np.asarray(omega_ev) + 1j * eta_ev, "real")

    def evaluate_matsubara(self, omega_n_ev):
        nu = np.asarray(omega_n_ev, dtype=float)
        if self.kind != "tabulated_crpa" or self.grid.kind != "real":
            return self._evaluate(1j * nu, "matsubara_bosonic")
        # U(w+i*eta) is the boundary data for the half-plane Im z > eta.
        # Use bosonic reflection to fold its dispersion integral onto w > 0.
        eta = self.grid.broadening_eta_ev
        if not np.all(np.isfinite(nu)) or np.any((abs(nu) > 0) & (abs(nu) < eta)):
            raise ValueError("Forward dispersion requires |nu| >= the tabulated broadening, or nu=0")
        positive = self.grid.values_ev > 0
        if not np.any(positive):
            raise ValueError("Forward dispersion requires positive real-frequency samples")
        w = np.r_[0.0, self.grid.values_ev[positive]]
        loss = np.r_[0.0, self.u_values_ev.imag[positive]]
        shift = abs(nu)[..., None] - eta
        denominator = w**2 + shift**2
        kernel = np.divide(w * loss, denominator, out=np.zeros_like(denominator), where=denominator > 0)
        kernel[..., 0] = np.where(shift[..., 0] == 0, loss[1] / w[1], 0.0)
        integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        screened = self.u_bare_ev + (2 / np.pi) * integrate(kernel, x=w, axis=-1)
        return np.where(nu == 0, self.u_static_ev, screened)

    def check_causality(self, atol=1e-9) -> tuple[bool, float]:
        """Return pass and maximum Im U on positive real frequencies (zero for static U)."""
        if self.kind == "tabulated_crpa":
            if self.grid.kind != "real" or not np.any(self.grid.values_ev > 0):
                raise ValueError("Retarded causality requires positive real-frequency samples")
            maximum = float(self.u_values_ev.imag[self.grid.values_ev > 0].max())
        else:
            # Im U = -4 g² Omega omega eta / |z²-Omega²|² for positive omega.
            # Its supremum over the positive half-line is zero.
            maximum = 0.0
        return maximum <= atol, maximum


@dataclass(frozen=True)
class DMFTConfig:
    """Paramagnetic DMFT at finite T. n_bath counts spatial bath sites in total.

    target_occupancy counts both spins over the active lattice orbitals. Without
    a target the solver holds mu_ev fixed, using the symmetric Hartree estimate
    if the caller omits mu_ev.
    """

    u_ev: float = 0.0
    j_ev: float = 0.0
    temperature_k: float = 290.0
    n_matsubara: int = 128
    n_bath: int = 3
    max_iter: int = 100
    tol: float = 1e-6
    mixing: float = 0.65
    mu_ev: float | None = None
    target_occupancy: float | None = None
    double_counting: DoubleCountingSpec | None = None
    provenance: ProvenanceRecord = field(default_factory=_default_provenance)

    def __post_init__(self):
        for name, minimum in (("n_matsubara", 2), ("n_bath", 0), ("max_iter", 1)):
            _positive_int(getattr(self, name), name, minimum)
        if not np.all(np.isfinite([self.temperature_k, self.u_ev, self.j_ev, self.tol, self.mixing])):
            raise ValueError("DMFT parameters must be finite")
        if self.temperature_k <= 0 or self.tol <= 0 or not 0 < self.mixing <= 1:
            raise ValueError("DMFT requires T > 0, tol > 0 and 0 < mixing <= 1")
        if self.mu_ev is not None and not np.isfinite(self.mu_ev):
            raise ValueError("mu_ev must be finite")
        if self.target_occupancy is not None and not (
            np.isfinite(self.target_occupancy) and self.target_occupancy > 0
        ):
            raise ValueError("target_occupancy must be finite and positive")

    @property
    def beta_ev_inv(self):
        return 1 / (KB_MEV_PER_K * 1e-3 * self.temperature_k)


@dataclass(frozen=True)
class DMFTConvergenceDiagnostics:
    """Unmixed Weiss-field residuals in eV and independent numerical checks."""

    converged: bool
    residual_history: tuple[float, ...]
    bath_fit_residual_ev: float | None
    occupancy_error: float | None
    causality: tuple[bool, float]
    hermitian_symmetry: tuple[bool, float]
    spectral_sum_rule: dict[str, Any]
    high_frequency_tail: dict[str, Any]
    provenance: ProvenanceRecord
    epistemic_status: str = "model_calculation"

    @property
    def iterations(self):
        return len(self.residual_history)

    @property
    def residual(self):
        return self.residual_history[-1]


@dataclass(frozen=True)
class AnalyticContinuationReport:
    """Record the regularizer and uncertainty of an inferred real-axis spectrum."""

    method: str
    provenance: ProvenanceRecord
    regularization: str
    uncertainty_method: str
    uncertainty_ev: float | None = None
    epistemic_status: Literal["ill_posed_inference"] = "ill_posed_inference"

    def __post_init__(self):
        if not all((self.method, self.regularization, self.uncertainty_method)):
            raise ValueError("Describe the continuation, regularization and uncertainty")
        if self.epistemic_status != "ill_posed_inference":
            raise ValueError("Analytic continuation carries ill-posed inference uncertainty")
        if self.uncertainty_ev is not None and not (
            np.isfinite(self.uncertainty_ev) and self.uncertainty_ev >= 0
        ):
            raise ValueError("uncertainty_ev must be finite and nonnegative")


@dataclass(frozen=True)
class ARPESConfig:
    grid: FrequencyGrid
    k_points_rlu: np.ndarray
    temperature_k: float
    provenance: ProvenanceRecord

    def __post_init__(self):
        k = _array(self.k_points_rlu, np.float64, "k_points_rlu")
        if k.ndim != 2 or k.shape[1] != 3 or not len(k):
            raise ValueError("k_points_rlu must have shape (Nk, 3)")
        if self.grid.kind != "real" or not (np.isfinite(self.temperature_k) and self.temperature_k > 0):
            raise ValueError("ARPES requires a real grid and positive temperature")
        object.__setattr__(self, "k_points_rlu", k)


@dataclass(frozen=True)
class ARPESResult:
    config: ARPESConfig
    spectral_function: np.ndarray
    intensity: np.ndarray | None = None
    uncertainty_std: np.ndarray | None = None
    continuation: AnalyticContinuationReport | None = None
    epistemic_status: Literal["single_particle_spectrum"] = "single_particle_spectrum"

    def __post_init__(self):
        if self.epistemic_status != "single_particle_spectrum":
            raise ValueError("ARPES requires a single-particle spectrum")
        shape = (len(self.config.k_points_rlu), len(self.config.grid.values_ev))
        for name in ("spectral_function", "intensity", "uncertainty_std"):
            value = getattr(self, name)
            if value is None and name != "spectral_function":
                continue
            a = _array(value, np.float64, name)
            if a.shape != shape or np.any(a < 0):
                raise ValueError(f"{name} must be nonnegative with shape {shape}")
            object.__setattr__(self, name, a)

    @property
    def provenance(self):
        return self.config.provenance


@dataclass(frozen=True)
class TwoParticleRIXSBoundary:
    """A KH intensity needs a coherent amplitude through core-hole intermediate states."""

    provenance: ProvenanceRecord
    response_kind: Literal["single_particle_A", "bare_bubble_chi0", "kramers_heisenberg"]
    has_core_hole_propagator: bool = False
    has_dipole_vertices: bool = False

    def __post_init__(self):
        if self.response_kind not in ("single_particle_A", "bare_bubble_chi0", "kramers_heisenberg"):
            raise ValueError("Unknown RIXS boundary input")
        if self.response_kind == "kramers_heisenberg":
            self.assert_kramers_heisenberg()

    @property
    def epistemic_status(self):
        return self.response_kind

    def assert_kramers_heisenberg(self):
        if (
            self.response_kind != "kramers_heisenberg"
            or not self.has_core_hole_propagator
            or not self.has_dipole_vertices
        ):
            raise ValueError(
                "Kramers-Heisenberg RIXS requires dipole vertices and a core-hole propagator. "
                "Single-particle A(k,omega) and bare-bubble chi0 cannot supply a KH spectrum."
            )


@dataclass(frozen=True)
class GWBSEBoundarySpec:
    """Describe which many-body ingredients an imported response actually contains."""

    provenance: ProvenanceRecord
    epistemic_status: Literal["gw_quasiparticles", "bare_bubble", "bse_response"]
    kernel_source: str | None = None
    screening_source: str | None = None

    def __post_init__(self):
        if self.epistemic_status not in ("gw_quasiparticles", "bare_bubble", "bse_response"):
            raise ValueError("Unknown GW/BSE status")
        if self.epistemic_status == "bse_response" and not (self.kernel_source and self.screening_source):
            raise ValueError("A BSE response needs a documented electron-hole kernel and screening")
