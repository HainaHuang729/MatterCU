"""Forward derivatives of thermal Ni L-edge spectra in a fixed atomic basis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular
from scipy.optimize import OptimizeResult, minimize
from scipy.sparse import csr_matrix

from mattercu.montecarlo.analysis import integrated_autocorrelation_time
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.uncertainty.inference import compute_split_rhat
from mattercu.quantum.bilayer_embedding import BilayerEmbeddingConfig, BilayerEmbeddingModel
from mattercu.contracts.geometry import RIXSGeometry


@dataclass(frozen=True)
class DualArray:
    """Real or complex primal values with forward tangents along the trailing axis."""

    val: np.ndarray
    deriv: np.ndarray
    __array_priority__ = 1000

    def __post_init__(self) -> None:
        value, deriv = np.asarray(self.val), np.asarray(self.deriv)
        if deriv.ndim != value.ndim + 1 or deriv.shape[:-1] != value.shape:
            raise ValueError("deriv must have shape val.shape + (n_params,)")
        object.__setattr__(self, "val", value)
        object.__setattr__(self, "deriv", deriv)

    def _coerce(self, other: DualArray | ArrayLike) -> DualArray:
        if isinstance(other, DualArray):
            if self.deriv.shape[-1] != other.deriv.shape[-1]:
                raise ValueError("incompatible numbers of dual parameters")
            return other
        value = np.asarray(other)
        return DualArray(value, np.zeros(value.shape + self.deriv.shape[-1:], dtype=value.dtype))

    def __add__(self, other: DualArray | ArrayLike) -> DualArray:
        b = self._coerce(other)
        return DualArray(self.val + b.val, self.deriv + b.deriv)

    __radd__ = __add__

    def __neg__(self) -> DualArray:
        return DualArray(-self.val, -self.deriv)

    def __sub__(self, other: DualArray | ArrayLike) -> DualArray:
        return self + (-self._coerce(other))

    def __rsub__(self, other: DualArray | ArrayLike) -> DualArray:
        return -self + other

    def __mul__(self, other: DualArray | ArrayLike) -> DualArray:
        b = self._coerce(other)
        return DualArray(self.val * b.val, self.deriv * b.val[..., None] + self.val[..., None] * b.deriv)

    __rmul__ = __mul__

    def __truediv__(self, other: DualArray | ArrayLike) -> DualArray:
        b = self._coerce(other)
        value = self.val / b.val
        return DualArray(value, (self.deriv - value[..., None] * b.deriv) / b.val[..., None])

    def __rtruediv__(self, other: DualArray | ArrayLike) -> DualArray:
        return self._coerce(other) / self

    def __matmul__(self, other: DualArray | ArrayLike) -> DualArray:
        b = self._coerce(other)
        value = self.val @ b.val
        deriv = np.empty(value.shape + self.deriv.shape[-1:], dtype=np.result_type(value, self.deriv, b.deriv))
        for k in range(deriv.shape[-1]):
            deriv[..., k] = self.deriv[..., k] @ b.val + self.val @ b.deriv[..., k]
        return DualArray(value, deriv)

    def __rmatmul__(self, other: DualArray | ArrayLike) -> DualArray:
        return self._coerce(other) @ self

    def conj(self) -> DualArray:
        """Complex conjugate of the value and its real-parameter tangents."""
        return DualArray(self.val.conj(), self.deriv.conj())

    @property
    def real(self) -> DualArray:
        """Real part of value and tangents."""
        return DualArray(self.val.real, self.deriv.real)

    @property
    def imag(self) -> DualArray:
        """Imaginary part of value and tangents."""
        return DualArray(self.val.imag, self.deriv.imag)

    def abs2(self) -> DualArray:
        """Squared complex modulus."""
        return DualArray(abs(self.val)**2, 2 * (self.val.conj()[..., None] * self.deriv).real)

    def sin(self) -> DualArray:
        """Elementwise sine."""
        return DualArray(np.sin(self.val), np.cos(self.val)[..., None] * self.deriv)

    def cos(self) -> DualArray:
        """Elementwise cosine."""
        return DualArray(np.cos(self.val), -np.sin(self.val)[..., None] * self.deriv)

    def exp(self) -> DualArray:
        """Elementwise exponential."""
        value = np.exp(self.val)
        return DualArray(value, value[..., None] * self.deriv)

    def sqrt(self) -> DualArray:
        """Principal square root."""
        value = np.sqrt(self.val)
        return DualArray(value, self.deriv / (2 * value[..., None]))

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> DualArray:
        """Sum over value axes, retaining the direction axis."""
        axes = tuple(range(self.val.ndim)) if axis is None else (
            (axis,) if isinstance(axis, (int, np.integer)) else axis
        )
        value = self.val.sum(axis=axis, keepdims=keepdims)
        value_axes = tuple(a % self.val.ndim for a in axes) if self.val.ndim else ()
        deriv = self.deriv.sum(axis=value_axes, keepdims=keepdims)
        return DualArray(value, deriv)

    def trace(self, offset: int = 0, axis1: int = 0, axis2: int = 1) -> DualArray:
        """Matrix trace over two value axes."""
        value = self.val.trace(offset, axis1, axis2)
        deriv = self.deriv.trace(offset, axis1 % self.val.ndim, axis2 % self.val.ndim)
        return DualArray(value, deriv)


def dual_solve(A: DualArray | ArrayLike, B: DualArray | ArrayLike) -> DualArray:
    """Solve AX=B, reusing each LU for all tangent directions and RHS columns.

    Leading batch dimensions broadcast. A 1D B denotes a vector. For a
    batch of vector right-hand sides, use shape (..., n, 1).
    """
    from scipy.linalg import lu_factor, lu_solve

    if isinstance(A, DualArray):
        a, b = A, A._coerce(B)
    elif isinstance(B, DualArray):
        a, b = B._coerce(A), B
    else:
        raise TypeError("at least one solve operand must carry dual tangents")
    if a.val.ndim < 2 or a.val.shape[-1] != a.val.shape[-2] or b.val.ndim == 0:
        raise ValueError("Expected square matrices and a vector or matrix right-hand side")
    vector = b.val.ndim == 1
    rhs = b.val[:, None] if vector else b.val
    drhs = b.deriv[:, None, :] if vector else b.deriv
    n, cols = rhs.shape[-2:]
    if a.val.shape[-1] != n:
        raise ValueError("Right-hand side dimension does not match the matrix")
    batch = np.broadcast_shapes(a.val.shape[:-2], rhs.shape[:-2])
    p = a.deriv.shape[-1]
    matrices = np.broadcast_to(a.val, batch + (n, n))
    da = np.broadcast_to(a.deriv, batch + (n, n, p))
    rhs = np.broadcast_to(rhs, batch + (n, cols))
    db = np.broadcast_to(drhs, batch + (n, cols, p))
    value = np.empty(rhs.shape, dtype=np.result_type(a.val, rhs, np.float32))
    deriv = np.empty(db.shape, dtype=np.result_type(value, da, db))
    for index in np.ndindex(batch):
        lu = lu_factor(matrices[index])
        if np.any(lu[0].diagonal() == 0):
            raise np.linalg.LinAlgError("Singular dual system")
        x = lu_solve(lu, rhs[index])
        value[index] = x
        if p:
            tangent_rhs = db[index] - np.einsum("ijk,jc->ick", da[index], x)
            deriv[index] = lu_solve(lu, tangent_rhs.reshape(n, cols * p)).reshape(n, cols, p)
    if vector:
        return DualArray(value[..., 0], deriv[..., 0, :])
    return DualArray(value, deriv)


SUPPORTED_AD_PARAMETERS = (
    "F0_dd_ev", "F2_dd_ev", "F4_dd_ev", "F0_dp_ev", "F2_dp_ev", "G1_dp_ev", "G3_dp_ev",
    "zeta_3d_ev", "zeta_2p_ev", "ten_dq_ev", "ds_ev", "dt_ev", "t_perp_ev", "delta_apical_ev",
    "v_planar_bath_ev", "delta_planar_ev", "u_pd_screen_ev", "j_interlayer_ev",
    "gamma_ev", "edge_energy_ev", "theta_deg", "two_theta_deg", "phi_deg",
)
_HAMILTONIAN_NAMES = SUPPORTED_AD_PARAMETERS[:18]
_ANGLES = SUPPORTED_AD_PARAMETERS[-3:]
_DEGENERACY_EV = 1e-11


def _names(names: Sequence[str]) -> tuple[str, ...]:
    result = tuple(names)
    if len(set(result)) != len(result) or set(result).difference(SUPPORTED_AD_PARAMETERS):
        raise ValueError(f"unknown or repeated AD parameters: {result!r}")
    return result


def _grid(values: ArrayLike) -> np.ndarray:
    grid = np.atleast_1d(np.asarray(values, dtype=float))
    if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all():
        raise ValueError("spectrum grids must be finite nonempty vectors")
    return grid


@lru_cache(maxsize=80)
def _unit_operator(model_type: str, cap: int, name: str | None) -> tuple[csr_matrix, csr_matrix]:
    """Coefficient extraction by exact affine-basis assembly at zero and unit coordinates."""
    knobs = dict.fromkeys(_HAMILTONIAN_NAMES, 0.)
    inactive = name in ("u_pd_screen_ev", "j_interlayer_ev") and model_type != "bilayer_ni2o_embedded"
    if name and not inactive:
        knobs[name] = 1.
    if inactive:
        base_i, base_n = _unit_operator(model_type, cap, None)
        return csr_matrix(base_i.shape, dtype=complex), csr_matrix(base_n.shape, dtype=complex)
    model = BilayerEmbeddingModel(BilayerEmbeddingConfig(
        model_type=model_type, max_bath_holes=cap, zeeman_splitting_ev=0., **knobs,
    ))
    hi, hn = csr_matrix(model.H_init), csr_matrix(model.H_inter)
    if name is not None:
        # The single-site CT model includes fixed ligand energies and hopping.
        base_i, base_n = _unit_operator(model_type, cap, None)
        hi, hn = hi - base_i, hn - base_n
    return hi, hn


def _polarization(geom: RIXSGeometry, pol: str, outgoing: bool, names: tuple[str, ...]) -> DualArray:
    """Rotate the analytic pi/sigma angular tangents into the laboratory frame."""
    value = geom.polarization_out(pol) if outgoing else geom.polarization_in(pol)
    p = pol.strip().lower().rstrip("'")
    angle = np.deg2rad(geom.two_theta_deg - geom.theta_deg if outgoing else geom.theta_deg)
    pi_component = {"sigma": 0., "cl": 1j/np.sqrt(2), "circular_left": 1j/np.sqrt(2),
                    "cr": -1j/np.sqrt(2), "circular_right": -1j/np.sqrt(2)}.get(p, 1.)
    dx = np.cos(angle) if outgoing else -np.cos(angle)
    dangle = pi_component * (geom._rot_z() @ np.array([dx, 0., np.sin(angle)]))
    tangents = {"theta_deg": -dangle if outgoing else dangle,
                "two_theta_deg": dangle if outgoing else np.zeros(3),
                "phi_deg": np.array([-value[1], value[0], 0.])}
    deriv = np.zeros((3, len(names)), complex)
    for k, name in enumerate(names):
        if name in tangents:
            deriv[:, k] = (np.pi / 180) * tangents[name]
    return DualArray(value, deriv)


def _thermal(energies: np.ndarray, temperature_k: float) -> tuple[float, np.ndarray]:
    if not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("temperature_k must be finite and nonnegative")
    beta = 1 / (8.617333262e-5 * max(temperature_k, 1e-6))
    weights = np.exp(-beta * (energies - energies[0]))
    return beta, weights / weights.sum()


@dataclass
class _Direction:
    initial: np.ndarray | None       # V_i† dH_i V_i
    inter: csr_matrix | None         # dH_n in the fixed atomic basis
    edge_shift: float                # shift of H_n including the edge and ground reference
    initial_ground: float            # derivative of initial ground reference (XAS)
    gamma: float


def _ground_dim(e: np.ndarray) -> int:
    return int(np.count_nonzero(e - e[0] <= _DEGENERACY_EV))


def _initial_frechet(
    i: int, amplitude: np.ndarray, retarded: np.ndarray, keep: slice,
    ei: np.ndarray, w: np.ndarray, beta: float, directions: list[_Direction],
) -> np.ndarray:
    """Initial-index divided differences of h_f(E)=w(E)L(loss−E_f+E).

    The product rule for divided differences separates the thermal and kernel
    factors. Pairing Hermitian conjugates visits each unordered pair once.
    """
    result = np.zeros((len(retarded), len(directions)))
    if not any(d.initial is not None for d in directions):
        return result
    gaps = ei[i:] - ei[i]
    # Energies are sorted. expm1 remains accurate for a nearly degenerate pair.
    dw = np.full(len(gaps), -beta * w[i])
    split = gaps > _DEGENERACY_EV
    dw[split] = w[i] * np.expm1(-beta * gaps[split]) / gaps[split]
    multiplicity = np.full(len(gaps), 2.)
    multiplicity[0] = 1.
    transition = amplitude[keep, i:].copy()
    transition *= amplitude[keep, i].conj()[:, None]
    g = retarded[:, keep]
    profile = -g.imag / np.pi
    # The rational divided difference of L with respect to E_i is
    # Im(g_i g_j)/pi, including Im(g_i²)/pi on a degenerate manifold.
    occupied = np.flatnonzero(w[i:] > 0.)
    # Δ_ji is generally complex; keep the complex contraction until multiplication.
    weighted_transition = transition[:, occupied] * (w[i:][occupied] * multiplicity[occupied])
    kernel_terms = np.empty((len(g), len(occupied)), dtype=complex)
    for col, j in enumerate(occupied):
        gj = g if gaps[j] <= _DEGENERACY_EV else g / (1 + gaps[j] * g)
        kernel_terms[:, col] = ((g * gj).imag / np.pi) @ weighted_transition[:, col]
    for k, d in enumerate(directions):
        if d.initial is None:
            continue
        delta = d.initial[i:, i]
        weights_part = transition @ ((dw * multiplicity) * delta)
        result[:, k] = profile @ weights_part.real + (kernel_terms @ delta[occupied]).real
    return result


class DifferentiableRIXSModel:
    """Gauge-invariant finite-temperature derivatives of the dense bilayer response.

    The anchored intermediate energies are edge + E_n − E_n0. Disabling
    fixed_edge_anchor gives edge + E_n in the raw cluster energy convention.
    Both resolvents reference each thermal initial energy to its ground energy.
    At an exactly degenerate threshold the energy derivative is the normalized
    trace over the ground manifold. A direction that physically splits this
    manifold can give the lowest individual branch a cusp.
    """

    def __init__(self, config: BilayerEmbeddingConfig, geometry: RIXSGeometry | None = None,
                 fixed_edge_anchor: bool = True) -> None:
        self.config = config
        self.geometry = geometry or RIXSGeometry(config.edge_energy_ev, 150., 20.)
        self.fixed_edge_anchor = fixed_edge_anchor
        self._model = BilayerEmbeddingModel(config)
        self._directions: dict[str, _Direction] = {}

    @cached_property
    def _levels(self) -> tuple[np.ndarray, np.ndarray]:
        m = self._model
        if self.config.model_type == "bilayer_ni2o_embedded":
            raw = m._intermediate_ed[0]
            levels = raw - raw[0] if self.fixed_edge_anchor else raw
        else:
            # The legacy constructor stores aligned energies in the same order
            # as its dipoles and eigenvectors. Recover the discarded origin
            # from that eigenbasis without performing a second diagonalization.
            levels = m.evals_inter_ev - m.edge_energy_ev
            if not self.fixed_edge_anchor:
                ground = m.evecs_inter[:, 0]
                levels = levels + np.vdot(ground, m.H_inter @ ground).real
        return m.evals_init_ev, levels

    @cached_property
    def _threshold(self) -> tuple[int, int, bool]:
        ei, en = self._levels
        gi, gn = _ground_dim(ei), _ground_dim(en)
        return gi, gn, bool(gn < len(en) and en[gn] - en[0] < 1e-6)

    def _direction(self, name: str) -> _Direction:
        if name in self._directions:
            return self._directions[name]
        m = self._model
        di, dn = None, None
        e0i, e0n = 0., 0.
        if name in _HAMILTONIAN_NAMES:
            hi, hn = _unit_operator(self.config.model_type, self.config.max_bath_holes, name)
            gi, gn, _ = self._threshold
            if hi.nnz:
                di = m.evecs_init.conj().T @ (hi @ m.evecs_init)
                e0i = float(di.diagonal()[:gi].real.mean())
            if hn.nnz:
                dn = hn
                ground = m.evecs_inter[:, :gn]
                e0n = float(np.vdot(ground, hn @ ground).real / gn)
        shift = float(name == "edge_energy_ev") - (e0n if self.fixed_edge_anchor else 0.)
        result = _Direction(di, dn, shift, e0i, float(name == "gamma_ev"))
        self._directions[name] = result
        return result

    def _diagnostics(self) -> dict[str, Any]:
        gi, gn, near = self._threshold
        return {"inter_gs_degeneracy": gn, "init_gs_degeneracy": gi,
                "near_degenerate_warning": near, "fixed_edge_anchor": self.fixed_edge_anchor}

    def parameter_values(self, parameter_names: Sequence[str]) -> np.ndarray:
        """Return the requested physical and geometric coordinates in user order."""
        return np.array([getattr(self.geometry if n in _ANGLES else self.config, n)
                         for n in _names(parameter_names)], dtype=float)

    def with_parameters(self, parameter_names: Sequence[str], values: ArrayLike) -> DifferentiableRIXSModel:
        """Construct the same model at new physical or angular coordinates."""
        names, vals = _names(parameter_names), np.asarray(values, dtype=float)
        if vals.shape != (len(names),):
            raise ValueError("parameter vector length mismatch")
        config = replace(self.config, **{n: v for n, v in zip(names, vals) if n not in _ANGLES})
        geom = replace(self.geometry, **{n: v for n, v in zip(names, vals) if n in _ANGLES})
        return DifferentiableRIXSModel(config, geom, self.fixed_edge_anchor)

    def _dipole(self, pol: str, outgoing: bool, names: tuple[str, ...]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        p = _polarization(self.geometry, pol, outgoing, names)
        operators = self._model._D_eig
        values = np.tensordot(p.val, operators, axes=1)
        tangents = {k: np.tensordot(dp, operators, axes=1)
                    for k, dp in enumerate(p.deriv.T) if np.any(dp)}
        return values, tangents

    def xas_and_jacobian(
        self, ominc_ev: ArrayLike, parameter_names: Sequence[str], temperature_k: float = 20.,
        pol_in: str = "pi",
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Thermal absorption and its analytic energy-by-parameter Jacobian."""
        om, names = _grid(ominc_ev), _names(parameter_names)
        ei, en = self._levels
        beta, w = _thermal(ei, temperature_k)
        dirs = [self._direction(n) for n in names]
        amp, damp = self._dipole(pol_in, False, names)
        vn = self._model.evecs_inter
        spec, jac = np.zeros(len(om)), np.zeros((len(om), len(names)))
        for i in np.flatnonzero(w):
            g = 1 / ((om-self.config.edge_energy_ev)[:, None] + ei[i] - en + 1j*self.config.gamma_ev)
            osc = abs(amp[:, i])**2
            profile = -g.imag / np.pi
            spec += w[i] * (profile @ osc)
            if not dirs:
                continue
            jac += _initial_frechet(i, amp, g, slice(None), ei, w, beta, dirs)
            if any(d.inter is not None for d in dirs):
                left = vn @ (g.conj() * amp[:, i]).T
                right = vn @ (g * amp[:, i]).T
            scalar = (g**2) @ osc
            for k, d in enumerate(dirs):
                if k in damp:
                    jac[:, k] += (2*w[i]) * (profile @ (amp[:, i].conj()*damp[k][:, i]).real)
                dg = (d.edge_shift + d.initial_ground - 1j*d.gamma) * scalar
                if d.inter is not None:
                    dg += np.sum(left.conj() * (d.inter @ right), axis=0)
                jac[:, k] -= (w[i]/np.pi) * dg.imag
        self._thermal_normalization(spec, jac, w, beta, dirs)
        return spec, jac, self._diagnostics()

    @staticmethod
    def _thermal_normalization(spec: np.ndarray, jac: np.ndarray, w: np.ndarray,
                               beta: float, dirs: list[_Direction]) -> None:
        for k, d in enumerate(dirs):
            if d.initial is not None:
                jac[..., k] += (beta * (w @ d.initial.diagonal().real)) * spec

    def rixs_and_jacobian(
        self, ominc_ev: ArrayLike, eloss_ev: ArrayLike, parameter_names: Sequence[str],
        intrinsic_fwhm_ev: float = .08, temperature_k: float = 20., pol_in: str = "pi",
        pol_out: str = "unpolarized", exclude_gs_manifold_dim: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Thermal loss map with implicit intermediate and two-index Fréchet derivatives."""
        om, loss, names = _grid(ominc_ev), _grid(eloss_ev), _names(parameter_names)
        ei, en = self._levels
        start = exclude_gs_manifold_dim
        if not isinstance(start, (int, np.integer)) or not 0 <= start <= len(ei):
            raise ValueError("invalid final-state exclusion dimension")
        if 0 < start < len(ei) and ei[start] - ei[start-1] <= _DEGENERACY_EV:
            raise ValueError("exclusion splits a degenerate final manifold")
        if not np.isfinite(intrinsic_fwhm_ev) or intrinsic_fwhm_ev <= 0:
            raise ValueError("intrinsic_fwhm_ev must be finite and positive")
        width = max(1e-4, intrinsic_fwhm_ev / 2)
        beta, w = _thermal(ei, temperature_k)
        dirs = [self._direction(n) for n in names]
        active = np.flatnonzero(w)
        keep = slice(start, None)
        din, d_din = self._dipole(pol_in, False, names)
        channels = ("pi", "sigma") if pol_out.lower() == "unpolarized" else (pol_out,)
        outputs = [self._dipole(p, True, names) for p in channels]
        vn = self._model.evecs_inter
        # Mixing of the initial spectral projectors couples occupied and
        # unoccupied columns. Other directions only need occupied columns.
        mix_initial = any(d.initial is not None for d in dirs)
        sources = din if mix_initial else din[:, active]
        spectrum = np.zeros((len(om), len(loss)))
        jac = np.zeros(spectrum.shape + (len(names),))
        for row, incident in enumerate(om):
            initial_levels = ei if mix_initial else ei[active]
            g = 1 / ((incident-self.config.edge_energy_ev - en[:, None])
                     + initial_levels + 1j*self.config.gamma_ev)
            x = g * sources
            xa = x[:, active] if mix_initial else x
            ga = g[:, active] if mix_initial else g
            raw_x = vn @ xa if any(d.inter is not None for d in dirs) else None
            # Differentiate (z-H_n)X + X(H_i-E_0) = D in the fixed basis.
            # The full right action is needed even within degenerate initial manifolds.
            dx = {}
            for k, d in enumerate(dirs):
                if d.initial is None and d.inter is None and not (d.edge_shift or d.gamma or k in d_din):
                    continue
                rhs = (d.edge_shift + d.initial_ground - 1j*d.gamma) * xa
                if d.initial is not None:
                    rhs -= x @ d.initial[:, active]
                if d.inter is not None:
                    rhs += vn.conj().T @ (d.inter @ raw_x)
                if k in d_din:
                    rhs += d_din[k][:, active]
                dx[k] = ga * rhs
            for dout, d_dout in outputs:
                amp = dout.conj().T @ x
                d_amp = {k: dout.conj().T @ v for k, v in dx.items()}
                for k, v in d_dout.items():
                    d_amp[k] = d_amp.get(k, 0.) + v.conj().T @ xa
                for a, i in enumerate(active):
                    trace_g = 1 / (loss[:, None] - (ei-ei[i]) + 1j*width)
                    gf = trace_g[:, keep]
                    profile = -gf.imag / np.pi
                    r = amp[keep, i if mix_initial else a]
                    spectrum[row] += w[i] * (profile @ (abs(r)**2))
                    if mix_initial:
                        jac[row] += _initial_frechet(i, amp, trace_g, keep, ei, w, beta, dirs)
                        # D_f L = -Im(g_f g_b)/pi, including its coincident limit.
                        # Excluded projectors add cross-block divided differences.
                        left, right = gf * r.conj(), (gf*r).T
                    for k, d in enumerate(dirs):
                        if k in d_amp:
                            jac[row, :, k] += 2*w[i] * (profile @ (r.conj()*d_amp[k][keep, a]).real)
                        if d.initial is None:
                            continue
                        pair = np.einsum("lf,fl->l", left, d.initial[keep, keep] @ right)
                        jac[row, :, k] -= (w[i]/np.pi) * pair.imag
                        if start:
                            cross = d.initial[keep, :start] / (ei[keep, None] - ei[None, :start])
                            strength = (r.conj() * (cross @ amp[:start, i])).real
                            jac[row, :, k] += 2*w[i] * (profile @ strength)
        spectrum /= len(channels)
        jac /= len(channels)
        self._thermal_normalization(spectrum, jac, w, beta, dirs)
        return spectrum, jac, self._diagnostics()

    def verify_gradients_against_fd(
        self, parameter_names: Sequence[str], ominc_ev: ArrayLike, eloss_ev: ArrayLike | None = None,
        *, step_sizes: Sequence[float] = (1e-4, 1e-5, 1e-6), intrinsic_fwhm_ev: float = .08,
        temperature_k: float = 20., pol_in: str = "pi", pol_out: str = "unpolarized",
        exclude_gs_manifold_dim: int = 0,
    ) -> dict[str, Any]:
        """Compare rebuilt central-FD spectra using the larger AD/FD column sup norm (floor 1e−12)."""
        names, om = _names(parameter_names), _grid(ominc_ev)
        if not names:
            raise ValueError("provide at least one parameter to check")
        kw = {"temperature_k": temperature_k, "pol_in": pol_in}
        if eloss_ev is None:
            _, jac, _ = self.xas_and_jacobian(om, names, **kw)
        else:
            loss = _grid(eloss_ev)
            _, jac, _ = self.rixs_and_jacobian(om, loss, names, pol_out=pol_out,
                intrinsic_fwhm_ev=intrinsic_fwhm_ev, exclude_gs_manifold_dim=exclude_gs_manifold_dim, **kw)

        def forward(name: str, val: float) -> np.ndarray:
            # Central differences must use the same smooth thermal trace.
            # The legacy dense spectrum drops states below a population cutoff.
            model = self.with_parameters([name], [val])
            if eloss_ev is None:
                return model.xas_and_jacobian(om, (), **kw)[0]
            return model.rixs_and_jacobian(
                om, loss, (), pol_out=pol_out, intrinsic_fwhm_ev=intrinsic_fwhm_ev,
                exclude_gs_manifold_dim=exclude_gs_manifold_dim, **kw,
            )[0]

        table = []
        ad_scales = np.max(np.abs(jac.reshape(-1, len(names))), axis=0).tolist()
        for step in step_sizes:
            if not np.isfinite(step) or step <= 0:
                raise ValueError("central FD step sizes must be finite and positive")
            absolute, relative, fd_scales = [], [], []
            for k, (name, x0) in enumerate(zip(names, self.parameter_values(names))):
                if (self.config.model_type != "bilayer_ni2o_embedded"
                        and name in ("u_pd_screen_ev", "j_interlayer_ev")):
                    fd = np.zeros_like(jac[..., k])
                else:
                    fd = (forward(name, x0+step) - forward(name, x0-step)) / (2*step)
                err = float(np.max(abs(jac[..., k] - fd)))
                absolute.append(err)
                fd_scales.append(float(np.max(abs(fd))))
                relative.append(err / max(fd_scales[-1], ad_scales[k], 1e-12))
            table.append({"step_size": float(step), "max_abs_error": max(absolute),
                          "max_rel_error": max(relative), "per_parameter_abs_error": absolute,
                          "per_parameter_rel_error": relative, "per_parameter_ad_max_abs": ad_scales,
                          "per_parameter_fd_max_abs": fd_scales})
        return {"parameter_names": list(names), "steps": table}


@dataclass(frozen=True)
class FisherIdentifiabilityReport:
    """Local Gaussian information in the supplied parameter coordinates.

    Singular values are those of the noise-whitened Jacobian. Rows of
    right_singular_vectors are its parameter directions, strongest first.
    Cramér–Rao bounds are likelihood-only marginal variances. Without a
    prior, a rank-deficient covariance is the inverse on the identifiable
    subspace only, and unbounded marginal variances are reported as infinity.
    """

    parameter_names: tuple[str, ...]
    fisher_matrix: np.ndarray
    prior_precision: np.ndarray
    posterior_covariance: np.ndarray
    singular_values: np.ndarray
    right_singular_vectors: np.ndarray
    rank: int
    condition_number: float
    cramer_rao_bounds: np.ndarray
    contraction_ratios: np.ndarray | None


def _positive_stds(values: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    stds = np.broadcast_to(np.asarray(values, dtype=float), shape)
    if not np.all(np.isfinite(stds) & (stds > 0)):
        raise ValueError("Standard deviations must be finite and positive")
    return stds


def _whiten(jacobian: ArrayLike, noise_sigma: ArrayLike) -> np.ndarray:
    """Whiten rows by independent standard deviations or a full noise covariance."""
    jac = np.asarray(jacobian, dtype=float)
    if jac.ndim < 1 or jac.size == 0 or not np.isfinite(jac).all():
        raise ValueError("A finite nonempty Jacobian with parameters on its last axis is required")
    rows = jac.reshape(-1, jac.shape[-1])
    noise = np.asarray(noise_sigma, dtype=float)
    if noise.shape != jac.shape[:-1] and noise.shape == (len(rows), len(rows)):
        if not np.isfinite(noise).all() or not np.allclose(noise, noise.T):
            raise ValueError("Noise covariance must be finite and symmetric")
        return solve_triangular(np.linalg.cholesky(noise), rows, lower=True)
    if noise.ndim == 1 and noise.size == len(rows):
        noise = noise.reshape(jac.shape[:-1])
    return rows / _positive_stds(noise, jac.shape[:-1]).reshape(-1, 1)


def compute_fisher_identifiability(
    jacobian: ArrayLike, noise_sigma: ArrayLike, parameter_names: Sequence[str],
    prior_stds: ArrayLike | None = None,
) -> FisherIdentifiabilityReport:
    """Compute local Fisher information, identifiable directions and marginal contraction."""
    names = tuple(parameter_names)
    design = _whiten(jacobian, noise_sigma)
    p = design.shape[-1]
    if len(names) != p or len(set(names)) != p:
        raise ValueError("Provide one distinct name per parameter column")
    # Only underdetermined systems need a full V to include their null space.
    _, s, vt = np.linalg.svd(design, full_matrices=len(design) < p)
    rank = int(np.sum(s > s[0] * np.finfo(float).eps * max(design.shape)))
    inv_rows = vt[:rank] / s[:rank, None]
    inverse_on_range = inv_rows.T @ inv_rows
    bounds = np.diag(inverse_on_range).copy()
    bounds[np.sum(vt[rank:] ** 2, axis=0) > (100 * np.finfo(float).eps) ** 2] = np.inf
    fisher = design.T @ design
    precision = np.zeros_like(fisher)
    covariance = inverse_on_range
    contraction = None
    if prior_stds is not None:
        prior = _positive_stds(prior_stds, (p,))
        precision = np.diag(prior ** -2)
        # Augment the whitened design to avoid squaring its condition number.
        _, post_s, post_vt = np.linalg.svd(np.vstack((design, np.diag(1 / prior))),
                                          full_matrices=False)
        inverse_rows = post_vt / post_s[:, None]
        covariance = inverse_rows.T @ inverse_rows
        contraction = np.sqrt(np.diag(covariance)) / prior
    return FisherIdentifiabilityReport(
        names, fisher, precision, covariance, np.pad(s, (0, p - len(s))), vt, rank,
        float((s[0] / s[-1]) ** 2) if rank == p else float("inf"), bounds, contraction,
    )


def gradient_optimize_rixs_parameters(
    forward_and_jacobian: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]
                                   | tuple[np.ndarray, np.ndarray, dict]],
    q_init: ArrayLike, observed: ArrayLike, noise_sigma: ArrayLike,
    bounds: Sequence[tuple[float | None, float | None]], *,
    prior_means: ArrayLike | None = None, prior_stds: ArrayLike | None = None,
    provenance_mode: str = "literature_constrained",
) -> OptimizeResult:
    """Fit a bounded Gaussian MAP model using analytical spectrum derivatives.

    A callback returns (prediction, jacobian) or the full AD method output.
    The OptimizeResult records calibration provenance even for synthetic data.
    """
    if provenance_mode == "ab_initio":
        raise ProvenanceViolationError("Blind ab_initio predictions forbid target RIXS optimization")
    if provenance_mode not in ("literature_constrained", "sample_constrained"):
        raise ValueError(f"Unknown prediction mode {provenance_mode!r}")
    initial = np.asarray(q_init, dtype=float)
    data = np.asarray(observed, dtype=float)
    if initial.ndim != 1 or len(initial) != len(bounds) or not np.isfinite(data).all():
        raise ValueError("Provide a parameter vector, matching bounds, and finite observations")
    if (prior_means is None) != (prior_stds is None):
        raise ValueError("Gaussian priors require both means and standard deviations")
    means = np.broadcast_to(prior_means, initial.shape) if prior_means is not None else None
    prior = _positive_stds(prior_stds, initial.shape) if prior_stds is not None else None

    def objective(q: np.ndarray) -> tuple[float, np.ndarray]:
        prediction, jac = forward_and_jacobian(q)[:2]
        if np.shape(prediction) != data.shape or np.shape(jac) != (*data.shape, q.size):
            raise ValueError("Prediction or Jacobian shape does not match observations")
        block = np.concatenate(((prediction - data)[..., None], jac), axis=-1)
        white = _whiten(block, noise_sigma)
        resid = white[:, 0]
        value = 0.5 * float(resid @ resid)
        grad = white[:, 1:].T @ resid
        if prior is not None:
            offset = (q - means) / prior
            value += 0.5 * float(offset @ offset)
            grad += offset / prior
        return value, grad

    result = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"ftol": 1e-13, "gtol": 1e-9})
    result.provenance_mode = provenance_mode
    result.evaluation_class = "reproduction_or_calibration"
    return result


@dataclass(frozen=True)
class HMCResult:
    """Retained chains, post-warmup acceptance, split R-hat and autocorrelation ESS."""

    samples: np.ndarray
    parameter_names: tuple[str, ...]
    acceptance_rate: float
    split_rhat: np.ndarray
    ess: np.ndarray


def run_hmc_posterior(
    log_prob_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]], q_init: ArrayLike,
    parameter_names: Sequence[str], step_size: float = 0.05, n_leapfrog: int = 8,
    n_samples: int = 200, n_warmup: int = 100, n_chains: int = 2, seed: int = 42,
    mass_matrix_inv: ArrayLike | None = None,
) -> HMCResult:
    """Sample a differentiable log posterior with a constant inverse mass.

    A Fisher/Laplace estimate of the *parameter covariance* can be supplied
    as the inverse mass. Initial positions may be shared or supplied per chain.
    """
    names = tuple(parameter_names)
    p = len(names)
    if (not p or not np.isfinite(step_size) or step_size <= 0 or n_leapfrog < 1
            or n_samples < 2 or n_chains < 1 or n_warmup < 0):
        raise ValueError("Invalid HMC dimensions, step size or trajectory length")
    starts = np.broadcast_to(np.asarray(q_init, dtype=float), (n_chains, p))
    metric = np.eye(p) if mass_matrix_inv is None else np.asarray(mass_matrix_inv, dtype=float)
    if metric.ndim == 1:
        metric = np.diag(metric)
    if metric.shape != (p, p) or not np.isfinite(metric).all() or not np.allclose(metric, metric.T):
        raise ValueError("Inverse mass must be symmetric positive definite")
    chol = np.linalg.cholesky(metric)
    momentum_factor = solve_triangular(chol.T, np.eye(p), lower=False)
    rng = np.random.Generator(np.random.Philox(seed))
    samples = np.empty((n_chains, n_samples, p))
    accepted = 0

    def evaluate(q: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = log_prob_and_grad(q)
        gradient = np.asarray(gradient, dtype=float)
        if gradient.shape != (p,):
            raise ValueError("log_prob_and_grad must return one gradient entry per parameter")
        return float(value), gradient

    for c, start in enumerate(starts):
        q = start.copy()
        value, grad = evaluate(q)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise ValueError("Each chain must start at a finite differentiable point")
        for step in range(n_samples + n_warmup):
            candidate = q.copy()
            momentum = momentum_factor @ rng.standard_normal(p)
            initial_kinetic = 0.5 * momentum @ metric @ momentum
            momentum += 0.5 * step_size * grad
            for leap in range(n_leapfrog):
                candidate += step_size * (metric @ momentum)
                new_value, new_grad = evaluate(candidate)
                if not np.isfinite(new_value) or not np.isfinite(new_grad).all():
                    break
                fraction = 0.5 if leap == n_leapfrog - 1 else 1.0
                momentum += fraction * step_size * new_grad
            else:
                log_accept = new_value - value + initial_kinetic - 0.5 * momentum @ metric @ momentum
                if np.log(rng.random()) < log_accept:
                    q, value, grad = candidate, new_value, new_grad
                    accepted += int(step >= n_warmup)
            if step >= n_warmup:
                samples[c, step - n_warmup] = q
    ess = np.sum([[n_samples / (2 * integrated_autocorrelation_time(col))
                   if np.ptp(col) > 0 else 0.0 for col in chain.T] for chain in samples], axis=0)
    return HMCResult(samples, names, accepted / (n_samples * n_chains), compute_split_rhat(samples), ess)


@dataclass(frozen=True)
class CandidateProbeExperiment:
    """Independent characterization probe with a local response Jacobian and noise."""

    name: str
    probe: str
    jacobian: ArrayLike
    noise_sigma: ArrayLike

    def __post_init__(self) -> None:
        if self.probe.lower() == "rixs":
            raise ProvenanceViolationError("Target RIXS measurements cannot serve as auxiliary probes")
        if self.probe not in ("xrd", "xas", "xps", "exafs", "raman"):
            raise ValueError(f"Unknown characterization probe {self.probe!r}")


@dataclass(frozen=True)
class ProbeInformationGain:
    """EIG in nats, log-determinant and trace reductions, and the updated covariance."""

    name: str
    probe: str
    eig: float
    d_optimality: float
    a_optimality: float
    predictive_variance_reduction: float
    posterior_covariance: np.ndarray
    fisher_matrix: np.ndarray


@dataclass(frozen=True)
class ExperimentalDesignReport:
    """Current parameter covariance and independent candidates ordered by descending EIG."""

    current_covariance: np.ndarray
    rankings: list[ProbeInformationGain]


def rank_next_experiments_by_eig(
    candidates: Sequence[CandidateProbeExperiment], prior_stds: ArrayLike,
    existing_fisher: ArrayLike | None = None, rixs_jacobian: ArrayLike | None = None,
) -> ExperimentalDesignReport:
    """Rank local linear-Gaussian measurements by expected entropy reduction in nats.

    D-optimality is the reduction in log determinant of parameter covariance.
    A-optimality and predictive variance reductions use traces in the supplied units.
    """
    priors = np.atleast_1d(np.asarray(prior_stds, dtype=float))
    if priors.ndim != 1 or not priors.size:
        raise ValueError("Provide a prior standard deviation for every parameter")
    p = priors.size
    factor = np.diag(_positive_stds(priors, (p,)))
    if existing_fisher is not None:
        existing = np.asarray(existing_fisher, dtype=float)
        if (existing.shape != (p, p) or not np.isfinite(existing).all()
                or not np.allclose(existing, existing.T)
                or np.linalg.eigvalsh(existing)[0] < -1e-12 * max(1.0, np.max(np.abs(existing)))):
            raise ValueError("Existing Fisher information must be symmetric positive semidefinite")
        ev, basis = np.linalg.eigh(priors[:, None] * existing * priors)
        factor = (priors[:, None] * basis) / np.sqrt(1 + np.maximum(ev, 0))
    # C C^T is the current covariance; J C is dimensionless after noise whitening.
    current = factor @ factor.T
    predictive = None
    if rixs_jacobian is not None:
        predictive = np.asarray(rixs_jacobian, dtype=float)
        if predictive.ndim < 1 or predictive.shape[-1] != p or not np.isfinite(predictive).all():
            raise ValueError("RIXS prediction Jacobian must have one column per parameter")
        predictive = predictive.reshape(-1, p)
    rankings = []
    for candidate in candidates:
        white = _whiten(candidate.jacobian, candidate.noise_sigma)
        if white.shape[1] != p:
            raise ValueError(f"Wrong parameter count for {candidate.name!r}")
        _, s, vt = np.linalg.svd(white @ factor, full_matrices=len(white) < p)
        d_opt = float(np.sum(np.log1p(s * s)))
        # Covariance reduction K K^T avoids subtracting two nearly equal traces.
        basis = factor @ vt.T
        gain = basis[:, :len(s)] * (s / np.hypot(1.0, s))
        post_factor = basis.copy()
        post_factor[:, :len(s)] /= np.hypot(1.0, s)
        rankings.append(ProbeInformationGain(
            candidate.name, candidate.probe, 0.5 * d_opt, d_opt, float(np.sum(gain**2)),
            float(np.sum((predictive @ gain)**2)) if predictive is not None else 0.0,
            post_factor @ post_factor.T, white.T @ white,
        ))
    return ExperimentalDesignReport(current, sorted(rankings, key=lambda row: row.eig, reverse=True))
