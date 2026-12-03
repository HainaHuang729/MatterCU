"""Retarded Feshbach and Krylov resolvents in the cluster hole basis.

All energies are in eV.  The initial eigenbasis, optical edge alignment, and
thermal conventions follow :class:`NiOClusterRIXSModel`.  Only Hilbert-space
partitions enter the Schur identity. No physical parameter is calibrated here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
import tracemalloc
from typing import Any, TypeVar

import numpy as np
from scipy import linalg, sparse
from scipy.integrate import trapezoid
from scipy.sparse.linalg import LinearOperator, aslinearoperator, eigsh, splu

from mattercu.contracts.rixs_channels import loss_profiles
from mattercu.contracts.quantum_solver import SolverDiagnostics, SolverMemoryBudget, outgoing_weight
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel

Matrix = np.ndarray | sparse.spmatrix
ArrayLike = Sequence[float] | np.ndarray
Polarization = Sequence[complex] | np.ndarray
_T = TypeVar('_T')


@dataclass(frozen=True)
class HilbertPartition:
    """Ordered P/Q coordinates forming a disjoint cover of the Fock basis."""

    p_indices: np.ndarray
    q_indices: np.ndarray
    label: str = 'custom'

    def __post_init__(self) -> None:
        for key in ('p_indices', 'q_indices'):
            values = np.asarray(getattr(self, key))
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f'{key} must be a one-dimensional integer array')
            values = values.astype(np.intp, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, key, values)
        both = np.concatenate((self.p_indices, self.q_indices))
        if not np.array_equal(np.sort(both), np.arange(both.size)):
            raise ValueError('indices must be disjoint and cover 0 through n_dim - 1 exactly once')


def _energy_partition(h: Matrix, cutoff_ev: float) -> HilbertPartition:
    diagonal = np.asarray(h.diagonal()).real
    kept = diagonal <= diagonal.min() + cutoff_ev
    if (not np.any(kept) or np.all(kept)) and len(kept) > 1:
        kept[:] = False
        kept[np.argsort(diagonal, kind='stable')[:max(1, len(kept) // 2)]] = True
    return HilbertPartition(np.flatnonzero(kept), np.flatnonzero(~kept), 'energy_cutoff')


def partition_from_cluster_model(
    model: NiOClusterRIXSModel, strategy: str = 'ligand_hole', cutoff_ev: float = 1.0,
) -> tuple[HilbertPartition, HilbertPartition]:
    """Partition both particle sectors by ligand occupancy or diagonal energy.

    The 3d9 CT intermediate has only a core hole, so its physical Q is empty.
    Atomic models use the diagonal-energy rule with a stable lowest-half tie
    break when the cutoff selects all states or none.
    """
    if strategy not in ('ligand_hole', 'energy_cutoff'):
        raise ValueError(f'unknown partition strategy {strategy!r}')
    if strategy == 'energy_cutoff' or model.model_type.startswith('atomic_'):
        return _energy_partition(model._H_init, cutoff_ev), _energy_partition(model._H_inter, cutoff_ev)
    ligand_mask = {'bilayer_ni2o_ct': 0x300, 'bilayer_ni2o_embedded': 0xc00}.get(model.model_type, 0xffc00)
    label = 'planar_ligand_hole' if model.model_type == 'bilayer_ni2o_embedded' else 'ligand_hole'

    def split(basis: list[int]) -> HilbertPartition:
        keep = np.array([not (state & ligand_mask) for state in basis])
        return HilbertPartition(np.flatnonzero(keep), np.flatnonzero(~keep), label)

    return split(model._init_basis), split(model._inter_basis)


@dataclass
class SchurSelfEnergyResult:
    """Projected retarded response and absolute Frobenius coupling-solve residual."""

    omega_ev: float
    gamma_ev: float
    sigma_p: np.ndarray
    g_pp: np.ndarray
    is_causal: bool
    krylov_residual: float
    n_krylov_steps: int
    method: str
    wall_time_s: float
    peak_memory_kb: int


@dataclass
class BlockLanczosBath:
    """Orthonormal Krylov blocks, projected Hamiltonian, and first-block coupling.

    ``seed = Q_basis[:, :block_sizes[0]] @ B0`` up to the rank tolerance.
    ``residual_norm`` is the absolute Frobenius norm of ``H Q - Q T``.
    """

    Q_basis: np.ndarray
    T_mat: np.ndarray
    B0: np.ndarray
    block_sizes: tuple[int, ...]
    n_steps: int
    residual_norm: float


@dataclass
class ProjectionLeakageReport:
    """Effect of dropping the intermediate Q dipoles on a thermal RIXS map."""

    q_weight_init: float
    q_weight_final_max: float
    q_dipole_norm_ratio: float
    max_amp_error_vs_exact: float
    rel_area_error_vs_exact: float
    p_only_spectrum: np.ndarray
    exact_spectrum: np.ndarray


def _hermitian(h: Matrix) -> Matrix:
    if len(h.shape) != 2 or h.shape[0] != h.shape[1] or not h.shape[0]:
        raise ValueError('expected a nonempty square Hamiltonian')
    if sparse.issparse(h):
        h = sparse.csr_matrix(h, dtype=np.complex128)
        return ((h + h.conj().T) * .5).tocsr()
    h = np.asarray(h, dtype=np.complex128)
    return (h + h.conj().T) * .5


def _dense(a: Matrix) -> np.ndarray:
    return a.toarray() if sparse.issparse(a) else np.asarray(a)


def _ground(h: Matrix | LinearOperator) -> float:
    n = h.shape[0]
    if n <= 2 and (isinstance(h, LinearOperator) or sparse.issparse(h)):
        # ARPACK's complex Hermitian driver requires k < n - 1. Evaluate
        # the two eigenvalues analytically through individual coordinate probes.
        v = np.zeros(n, dtype=complex)
        v[0] = 1
        first = h @ v
        if n == 1:
            return float(first[0].real)
        v[:] = (0, 1)
        second = h @ v
        a, b = first[0].real, second[1].real
        return float((a + b - np.hypot(a - b, 2 * abs(first[1]))) / 2)
    if sparse.issparse(h) or isinstance(h, LinearOperator):
        rng = np.random.default_rng(302)
        v0 = rng.normal(size=n)
        # ARPACK versions differ on a zero initial image. A scalar shift
        # preserves eigenvectors and also handles an exactly dark probe of a
        # nonzero operator without inferring that its ground energy is zero.
        op = aslinearoperator(h)
        shift = float(not np.any(op @ v0))
        if shift:
            op = op + LinearOperator(op.shape, matvec=lambda v: v, dtype=op.dtype)
        return float(eigsh(op, k=1, which='SA', v0=v0, tol=1e-14,
                           return_eigenvectors=False)[0] - shift)
    return float(linalg.eigvalsh(h, subset_by_index=(0, 0), check_finite=False)[0])


def _measured(f: Callable[[], _T]) -> tuple[_T, float, int]:
    """Time a call and measure its traced allocations in KiB.

    In an existing tracing session, the peak is an upper bound because Python
    exposes one process-wide high-water mark. Standalone benchmarks start a
    fresh session for each method.
    """
    owns_trace = not tracemalloc.is_tracing()
    if owns_trace:
        tracemalloc.start()
    start_bytes = tracemalloc.get_traced_memory()[0]
    start = perf_counter()
    try:
        value = f()
        elapsed = perf_counter() - start
        peak_kb = max(0, tracemalloc.get_traced_memory()[1] - start_bytes + 1023) // 1024
        return value, elapsed, int(peak_kb)
    finally:
        if owns_trace:
            tracemalloc.stop()


def _rank_basis(seed: np.ndarray, tol: float, limit: int) -> np.ndarray:
    if not seed.size or not limit:
        return np.empty((seed.shape[0], 0), dtype=complex)
    q, r, _ = linalg.qr(seed, mode='economic', pivoting=True, check_finite=False)
    pivots = abs(r.diagonal())
    threshold = tol * max(1.0, pivots[0])
    rank = min(limit, int(np.count_nonzero(pivots > threshold)))
    return q[:, :rank].copy()


def _chain(h: Matrix | LinearOperator, seed: np.ndarray, max_steps: int, tol: float,
           reorthogonalize: bool = True) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Hermitian block Lanczos on the unshifted operator with partial deflation."""
    if max_steps < 1 or tol <= 0 or not np.isfinite(tol):
        raise ValueError('max_steps and tol must be positive')
    n = h.shape[0]
    q = _rank_basis(seed, tol, n)
    blocks: list[np.ndarray] = []
    images: list[np.ndarray] = []
    remaining = n
    while q.shape[1]:
        blocks.append(q)
        image = h @ q
        images.append(image)
        remaining -= q.shape[1]
        if len(blocks) == max_steps or remaining == 0:
            break
        w = image.copy()
        against = blocks if reorthogonalize else blocks[-2:]
        for _ in range(2 if reorthogonalize else 1):
            for prev in against:
                w -= prev @ (prev.conj().T @ w)
        q = _rank_basis(w, tol, remaining)
        # Normalization of a nearly deflated residual can amplify roundoff.
        # Reproject the accepted directions before they enter the recurrence.
        if reorthogonalize and q.shape[1]:
            for _ in range(2):
                for prev in blocks:
                    q -= prev @ (prev.conj().T @ q)
            q = _rank_basis(q, tol, remaining)
    return blocks, images


def _bath(h: Matrix, seed: np.ndarray, shift: float, max_steps: int, tol: float,
          reorthogonalize: bool = True) -> BlockLanczosBath:
    blocks, images = _chain(h, seed, max_steps, tol, reorthogonalize)
    if not blocks:
        q = np.empty((h.shape[0], 0), dtype=complex)
        return BlockLanczosBath(q, q[:0], np.empty((0, seed.shape[1]), complex), (), 0, 0.)
    q = np.column_stack(blocks)
    hq = np.column_stack(images)
    t = _hermitian(q.conj().T @ hq)
    residual = float(linalg.norm(hq - q @ t))
    t.flat[::len(t) + 1] += shift
    return BlockLanczosBath(q, t, blocks[0].conj().T @ seed,
                            tuple(b.shape[1] for b in blocks), len(blocks), residual)


def _resolvent(h: Matrix, z: complex, rhs: np.ndarray) -> np.ndarray:
    if not rhs.size:
        return np.empty_like(rhs)
    if sparse.issparse(h):
        lhs = z * sparse.eye(h.shape[0], format='csc') - h.tocsc()
        return splu(lhs).solve(np.asfortranarray(rhs, dtype=complex))
    lhs = -h.astype(complex, copy=True)
    lhs.flat[::len(lhs) + 1] += z
    return linalg.solve(lhs, rhs, assume_a='gen', check_finite=False)


def _crop(a: Matrix, rows: np.ndarray, cols: np.ndarray) -> Matrix:
    return a[rows][:, cols] if sparse.issparse(a) else a[np.ix_(rows, cols)]


def _initial(h: Matrix, eigensystem: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    if eigensystem is None:
        e, v = np.linalg.eigh(_dense(_hermitian(h)))
    else:
        e, v = (np.asarray(x) for x in eigensystem)
        if e.shape != (h.shape[0],) or v.shape != h.shape:
            raise ValueError('initial eigensystem dimensions do not match H_init')
    return e.real - e[0].real, v


def _dipoles(d: np.ndarray, pol: Polarization, vecs: np.ndarray) -> np.ndarray:
    return np.tensordot(np.asarray(pol, complex), d, axes=(0, 0)) @ vecs


def _model_ground(model: NiOClusterRIXSModel) -> float:
    v = model.evecs_inter[:, 0]
    return float(np.vdot(v, model._H_inter @ v).real)


class FeshbachSchurSolver:
    """Energy-dependent downfolding of a Hermitian intermediate Hamiltonian.

    Optional precomputed eigendata allow a caller to preserve the gauge within
    degenerate initial eigenspaces. Sparse intermediate Q blocks stay sparse.
    """

    def __init__(self, H_init: Matrix, H_inter: Matrix, D_abs: np.ndarray,
                 edge_energy_ev: float, gamma_ev: float, init_partition: HilbertPartition | None = None,
                 inter_partition: HilbertPartition | None = None, *,
                 initial_eigensystem: tuple[np.ndarray, np.ndarray] | None = None,
                 e_inter_ground: float | None = None) -> None:
        h = _hermitian(H_inter)
        self.evals_init_ev, self.evecs_init = _initial(H_init, initial_eigensystem)
        self.D_abs = np.asarray(D_abs, dtype=complex)
        if self.D_abs.shape != (3, h.shape[0], H_init.shape[0]):
            raise ValueError('D_abs must have shape (3, N_inter, N_init)')
        self.edge_energy_ev = float(edge_energy_ev)
        self.gamma_ev = float(gamma_ev)
        if not np.isfinite(self.gamma_ev) or self.gamma_ev <= 0:
            raise ValueError('gamma_ev must be finite and positive')
        self.e_inter_shift = self.edge_energy_ev - (_ground(h) if e_inter_ground is None else e_inter_ground)
        self.init_partition = init_partition or _energy_partition(H_init, 1.)
        self.inter_partition = inter_partition or _energy_partition(h, 1.)
        for part, n in ((self.init_partition, H_init.shape[0]), (self.inter_partition, h.shape[0])):
            if part.p_indices.size + part.q_indices.size != n:
                raise ValueError('partition does not cover Hamiltonian dimension')
        p, q = self.inter_partition.p_indices, self.inter_partition.q_indices
        self._hpp = _dense(_crop(h, p, p))
        self._hqp = _dense(_crop(h, q, p))
        self._hqq = _crop(h, q, q)
        self._identity_p = np.eye(len(p), dtype=complex)

    @classmethod
    def from_cluster_model(cls, model: NiOClusterRIXSModel, strategy: str = 'ligand_hole',
                           cutoff_ev: float = 1.) -> FeshbachSchurSolver:
        """Use the model's Fock basis, edge convention and exact initial eigenvectors."""
        parts = partition_from_cluster_model(model, strategy, cutoff_ev)
        return cls(model._H_init, model._H_inter, model._D_abs, model.edge_energy_ev, model.gamma_ev,
                   *parts, initial_eigensystem=(model.evals_init_ev, model.evecs_init),
                   e_inter_ground=_model_ground(model))

    def build_block_lanczos_bath(self, max_steps: int = 20, tol: float = 1e-12,
                                 reorthogonalize: bool = True) -> BlockLanczosBath:
        """Factorize the Q bath once, seeded from every P-to-Q coupling column."""
        return _bath(self._hqq, self._hqp, self.e_inter_shift, max_steps, tol, reorthogonalize)

    def _self_energy(self, z: complex, bath: BlockLanczosBath | None) -> SchurSelfEnergyResult:
        relative_z = z - self.e_inter_shift

        def evaluate() -> tuple[np.ndarray, np.ndarray, float, bool]:
            if bath is None:
                y = _resolvent(self._hqq, relative_z, self._hqp)
                sigma = self._hqp.conj().T @ y
            else:
                seed = np.zeros((bath.T_mat.shape[0], self._hqp.shape[1]), dtype=complex)
                seed[:bath.B0.shape[0]] = bath.B0
                reduced = _resolvent(bath.T_mat, z, seed)
                y = bath.Q_basis @ reduced
                sigma = seed.conj().T @ reduced
            residual = float(linalg.norm(relative_z * y - self._hqq @ y - self._hqp))
            g = _resolvent(self._hpp + sigma, relative_z, self._identity_p)
            imag = (sigma - sigma.conj().T) / (2j)
            causal = not imag.size or np.linalg.eigvalsh(imag)[-1] <= 1e-10
            return sigma, g, residual, bool(causal)

        (sigma, g, residual, causal), wall, mem = _measured(evaluate)
        return SchurSelfEnergyResult(z.real, z.imag, sigma, g, causal, residual,
                                     bath.n_steps if bath else 0, 'block_lanczos' if bath else 'exact', wall, mem)

    def compute_self_energy_exact(self, omega_in_ev: float, gamma_ev: float | None = None) -> SchurSelfEnergyResult:
        """Evaluate the exact self-energy and P-projected Green function."""
        gamma = self.gamma_ev if gamma_ev is None else gamma_ev
        if not np.isfinite(omega_in_ev) or not np.isfinite(gamma) or gamma <= 0:
            raise ValueError('a retarded shift requires finite energy and finite positive broadening')
        return self._self_energy(complex(omega_in_ev, gamma), None)

    def compute_self_energy_block_lanczos(self, z_grid: Sequence[complex] | np.ndarray,
                                          max_steps: int = 20, tol: float = 1e-12,
                                          bath: BlockLanczosBath | None = None) -> list[SchurSelfEnergyResult]:
        """Evaluate all retarded shifts using one Krylov basis. Real inputs use gamma_ev."""
        bath = bath or self.build_block_lanczos_bath(max_steps, tol)
        grid = np.atleast_1d(z_grid)
        results = []
        for value in grid:
            z = complex(value) if np.iscomplexobj(grid) else complex(value, self.gamma_ev)
            if not np.isfinite(z) or z.imag <= 0:
                raise ValueError('a retarded shift requires finite energy and finite positive broadening')
            results.append(self._self_energy(z, bath))
        return results

    def _response(self, vin: np.ndarray, vout: np.ndarray, method: str, max_steps: int,
                  want_projected: bool = False) -> Callable[..., tuple[np.ndarray, np.ndarray | None]]:
        p, q = self.inter_partition.p_indices, self.inter_partition.q_indices
        vi, vo = vin[q], vout[q]
        hqp = self._hqp
        hqq = self._hqq
        shift = self.e_inter_shift
        if method == 'block_lanczos':
            bath = _bath(hqq, np.column_stack((hqp, vi, vo)), 0., max_steps, 1e-12)
            basis_h = bath.Q_basis.conj().T
            hqp, vi, vo = basis_h @ hqp, basis_h @ vi, basis_h @ vo
            hqq = bath.T_mat
        elif method != 'exact':
            raise ValueError(f'unknown resolvent method {method!r}')
        hpq, voh = hqp.conj().T, vo.conj().T
        vi_p, vo_p_h = vin[p], vout[p].conj().T
        def response(z: complex, columns=slice(None)) -> tuple[np.ndarray, np.ndarray | None]:
            rhs_q = np.column_stack((hqp, vi[:, columns]))
            incoming_p = vi_p[:, columns]
            w = z - shift
            y = _resolvent(hqq, w, rhs_q)
            yh, yi = np.split(y, [len(p)], axis=1)
            dressed_in = incoming_p + hpq @ yi
            rhs_p = np.column_stack((dressed_in, incoming_p)) if want_projected else dressed_in
            xp = _resolvent(self._hpp + hpq @ yh, w, rhs_p)
            # The left vertex uses the SAME retarded shift, not the adjoint
            # of the retarded right vertex. This also retains the pure-Q term.
            full = (vo_p_h + voh @ yh) @ xp[:, :incoming_p.shape[1]] + voh @ yi
            projected = vo_p_h @ xp[:, incoming_p.shape[1]:] if want_projected else None
            return full, projected

        return response

    def kramers_heisenberg_exact_schur(self, omega_in_ev: float, eps_in: Polarization,
                                       eps_out: Polarization, method: str = 'exact',
                                       max_steps: int = 24) -> np.ndarray:
        """Return the full amplitude matrix in the initial Hamiltonian's eigenbasis."""
        vi = _dipoles(self.D_abs, eps_in, self.evecs_init)
        vo = _dipoles(self.D_abs, eps_out, self.evecs_init)
        amplitude = np.empty((vo.shape[1], vi.shape[1]), complex)
        response = self._response(vi, vo, method, max_steps)
        for energy in np.unique(self.evals_init_ev):
            cols = self.evals_init_ev == energy
            amplitude[:, cols] = response(complex(omega_in_ev + energy, self.gamma_ev), cols)[0]
        return amplitude

    def _thermal(self, temperature_k: float) -> tuple[np.ndarray, np.ndarray]:
        weights = np.exp(-np.clip(self.evals_init_ev / (8.617333262e-5 * max(temperature_k, 1e-6)), 0., 500.))
        weights /= weights.sum()
        return weights, np.flatnonzero(weights > 1e-8)

    def compute_xas(self, ominc_ev: ArrayLike, eps_in: Polarization, temperature_k: float = 300.,
                    method: str = 'exact', max_steps: int = 24) -> np.ndarray:
        """Thermal absorption from the imaginary part of the retarded resolvent."""
        grid = np.atleast_1d(np.asarray(ominc_ev, float))
        weights, active = self._thermal(temperature_k)
        v = _dipoles(self.D_abs, eps_in, self.evecs_init[:, active])
        response = self._response(v, v, method, max_steps)
        xas = np.zeros_like(grid)
        for j, i in enumerate(active):
            for k, om in enumerate(grid):
                r = response(complex(om + self.evals_init_ev[i], self.gamma_ev))[0]
                xas[k] -= weights[i] * r[j, j].imag / np.pi
        return np.maximum(xas, 0.)

    def _maps(self, ominc_ev: ArrayLike, eloss_ev: ArrayLike, eps_in: Polarization,
              eps_out: Polarization | Sequence[Polarization], intrinsic_fwhm_ev: float,
              temperature_k: float, exclude_gs_manifold_dim: int, energy_cutoff_ev: float | None,
              method: str, max_steps: int, leakage: bool, outgoing_aggregation: str = "mean",
              bin_integrals: bool = False, exclude_pp_only: bool = False) -> ProjectionLeakageReport:
        grid = np.atleast_1d(np.asarray(ominc_ev, float))
        loss = np.atleast_1d(np.asarray(eloss_ev, float))
        weights, active = self._thermal(temperature_k)
        energies = self.evals_init_ev
        keep = np.arange(len(energies)) >= (0 if exclude_pp_only else exclude_gs_manifold_dim)
        if energy_cutoff_ev is not None:
            keep &= energies <= energy_cutoff_ev
        final = np.flatnonzero(keep)
        vi = _dipoles(self.D_abs, eps_in, self.evecs_init[:, active])
        outs = np.atleast_2d(np.asarray(eps_out, complex))
        vo = np.column_stack([_dipoles(self.D_abs, pol, self.evecs_init[:, final]) for pol in outs])
        pol_weight = outgoing_weight(outgoing_aggregation, len(outs))
        profiles = [loss_profiles(loss, energies[final] - energies[i], intrinsic_fwhm_ev, bin_integrals=bin_integrals)
                    for i in active]
        exact = np.zeros((len(grid), len(loss)-int(bin_integrals)))
        projected = np.zeros_like(exact)
        amp_error = 0.
        response = self._response(vi, vo, method, max_steps, leakage)
        for j, i in enumerate(active):
            for k, om in enumerate(grid):
                full, approx = response(complex(om + energies[i], self.gamma_ev), slice(j, j + 1))
                if approx is not None:
                    amp_error = max(amp_error, float(np.max(abs(full - approx), initial=0.)))
                for amplitude, intensity in ((full, exact), (approx, projected)):
                    if amplitude is not None:
                        strength = np.sum(abs(amplitude.reshape(len(outs), len(final))) ** 2, axis=0)
                        if exclude_pp_only and i < exclude_gs_manifold_dim:
                            strength[final < exclude_gs_manifold_dim] = 0
                        intensity[k] += weights[i] * pol_weight * (profiles[j] @ strength)
        q0 = self.init_partition.q_indices
        q = self.inter_partition.q_indices
        q_weights = np.clip(np.sum(abs(self.evecs_init[q0]) ** 2, axis=0), 0., 1.)
        dip_norm = linalg.norm(vi)
        dipole_ratio = float(np.clip(linalg.norm(vi[q]) / dip_norm, 0., 1.)) if dip_norm else 0.
        def area(a: np.ndarray) -> float:
            by_omega = trapezoid(a, loss, axis=1) if len(loss) > 1 else a[:, 0]
            return float(trapezoid(by_omega, grid) if len(grid) > 1 else by_omega[0])
        ref_area = area(exact) if leakage else 0.
        return ProjectionLeakageReport(float(q_weights[0]), float(np.max(q_weights[final], initial=0.)),
                                       dipole_ratio, amp_error,
                                       abs(area(projected) - ref_area) / max(abs(ref_area), 1e-300) if leakage else 0.,
                                       projected, exact)

    def compute_rixs_2d(self, ominc_ev: ArrayLike, eloss_ev: ArrayLike, eps_in: Polarization,
                        eps_out: Polarization | Sequence[Polarization], intrinsic_fwhm_ev: float = .03,
                        temperature_k: float = 300., exclude_gs_manifold_dim: int = 0,
                        energy_cutoff_ev: float | None = None, method: str = 'exact',
                        max_steps: int = 24, *, outgoing_aggregation: str = "mean",
                        bin_integrals: bool = False, exclude_pp_only: bool = False) -> np.ndarray:
        """Intrinsic thermal RIXS with mean or summed analyser intensities."""
        return self._maps(ominc_ev, eloss_ev, eps_in, eps_out, intrinsic_fwhm_ev, temperature_k,
                          exclude_gs_manifold_dim, energy_cutoff_ev, method, max_steps, False, outgoing_aggregation,
                          bin_integrals, exclude_pp_only).exact_spectrum

    def kramers_heisenberg_p_only_projected(
        self, ominc_ev: ArrayLike, eloss_ev: ArrayLike, eps_in: Polarization,
        eps_out: Polarization | Sequence[Polarization], intrinsic_fwhm_ev: float = .03,
        temperature_k: float = 300., exclude_gs_manifold_dim: int = 0,
        energy_cutoff_ev: float | None = None,
    ) -> ProjectionLeakageReport:
        """Compare the bare P dipoles times exact G_PP to the complete Schur identity.

        Initial weight refers to the ground state. Final weight is the maximum
        over retained final states. The dipole ratio uses Frobenius norms of
        the active incoming columns, and both map areas integrate the same grid.
        """
        return self._maps(ominc_ev, eloss_ev, eps_in, eps_out, intrinsic_fwhm_ev, temperature_k,
                          exclude_gs_manifold_dim, energy_cutoff_ev, 'exact', 24, True)

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        dim_i = int(self.evecs_init.shape[0])
        dim_n = int(self.inter_partition.p_indices.size + self.inter_partition.q_indices.size)
        est_mb = float(((dim_i ** 2 + self._hpp.size + self._hqq.size + self._hqp.size) * 16) / (1024.0 ** 2))
        dense_mb = float(((dim_i ** 2 + dim_n ** 2) * 16) / (1024.0 ** 2))
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=est_mb,
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(est_mb > float(max_memory_mb)),
            strategy="feshbach_schur_dressed_pq",
        )

    def solver_diagnostics(self) -> SolverDiagnostics:
        dim_i = int(self.evecs_init.shape[0])
        dim_n = int(self.inter_partition.p_indices.size + self.inter_partition.q_indices.size)
        return SolverDiagnostics(
            backend="schur",
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            krylov_steps_used=0,
            max_eigen_residual=0.0,
            max_resolvent_residual=0.0,
            materialized_dense_hamiltonian=True,
            memory_budget=self.estimate_memory_budget(),
            truncation_notes=(),
        )


class DirectLanczosRIXSSolver:
    """Multi-shift block Lanczos on a full sparse or Hermitian linear operator.

    Each channel batch reuses one fully reorthogonalized recurrence for every
    incident energy. The projected block tridiagonal is stored in sparse form.
    A LinearOperator must implement Hermitian action; only matvec/matmat are
    needed. The initial (final) sector is diagonalized separately.
    """

    def __init__(self, H_init: Matrix, H_inter: Matrix | LinearOperator, D_abs: np.ndarray,
                 edge_energy_ev: float, gamma_ev: float, *, e_inter_ground: float | None = None,
                 initial_eigensystem: tuple[np.ndarray, np.ndarray] | None = None,
                 default_max_steps: int = 96) -> None:
        if isinstance(H_inter, LinearOperator):
            if H_inter.shape[0] != H_inter.shape[1] or not H_inter.shape[0]:
                raise ValueError('expected a nonempty square intermediate Hamiltonian')
            self._h = H_inter
        else:
            self._h = aslinearoperator(_hermitian(sparse.csr_matrix(H_inter)))
        self.evals_init_ev, self.evecs_init = _initial(H_init, initial_eigensystem)
        self.D_abs = np.asarray(D_abs, dtype=complex)
        if self.D_abs.shape != (3, self._h.shape[0], H_init.shape[0]):
            raise ValueError('D_abs must have shape (3, N_inter, N_init)')
        self.gamma_ev = float(gamma_ev)
        if not np.isfinite(self.gamma_ev) or self.gamma_ev <= 0:
            raise ValueError('gamma_ev must be finite and positive')
        self.e_inter_shift = edge_energy_ev - (_ground(self._h) if e_inter_ground is None else e_inter_ground)
        self.edge_energy_ev = float(edge_energy_ev)
        self.default_max_steps = int(default_max_steps)
        self._last_steps = 0

    @classmethod
    def from_cluster_model(cls, model: NiOClusterRIXSModel, *, default_max_steps: int = 96) -> DirectLanczosRIXSSolver:
        """Use a cluster as a parity fixture with a shared initial eigenbasis."""
        return cls(model._H_init, sparse.csr_matrix(model._H_inter), model._D_abs,
                   model.edge_energy_ev, model.gamma_ev, e_inter_ground=_model_ground(model),
                   initial_eigensystem=(model.evals_init_ev, model.evecs_init),
                   default_max_steps=default_max_steps)

    def _batch(self, shifts: np.ndarray, vi: np.ndarray, vo: np.ndarray, max_steps: int,
               tol: float, initial_energies: np.ndarray | None = None) -> np.ndarray:
        # On one- and two-dimensional spaces a single vector suffices and
        # avoids materializing a square seed. Every outgoing channel still
        # enters the final contraction.
        seed = np.column_stack((vi, vo)) if self._h.shape[0] > 2 else vi
        blocks, images = _chain(self._h, seed, max_steps, tol)
        self._last_steps = max(self._last_steps, len(blocks))
        result = np.zeros((len(shifts), vo.shape[1], vi.shape[1]), complex)
        if not blocks:
            return result
        diagonals = [sparse.csc_matrix(_hermitian(q.conj().T @ hq)) for q, hq in zip(blocks, images)]
        t = sparse.block_diag(diagonals, format='csc')
        if len(blocks) > 1:
            couplings = [sparse.csc_matrix(q.conj().T @ hq) for q, hq in zip(blocks[1:], images[:-1])]
            sub = sparse.block_diag(couplings, format='coo')
            lower = sparse.csc_matrix((sub.data, (sub.row + blocks[0].shape[1], sub.col)), shape=t.shape)
            t = t + lower + lower.conj().T
        identity = sparse.eye(t.shape[0], format='csc')
        in_k = np.vstack([q.conj().T @ vi for q in blocks])
        out_h = np.column_stack([vo.conj().T @ q for q in blocks])
        # Reuse one reduced Krylov chain over all photon and initial energies.
        offsets = np.zeros(vi.shape[1]) if initial_energies is None else initial_energies
        for energy in np.unique(offsets):
            cols = offsets == energy
            for k, shift in enumerate(shifts):
                reduced = splu((shift + energy) * identity - t).solve(in_k[:, cols])
                result[k][:, cols] = out_h @ reduced
        return result

    def kramers_heisenberg_multi_shift(self, ominc_ev: ArrayLike, eps_in: Polarization,
                                       eps_out: Polarization, max_steps: int = 24,
                                       tol: float = 1e-12) -> np.ndarray:
        """Return amplitudes with axes (incident energy, final state, initial state)."""
        shifts = np.atleast_1d(np.asarray(ominc_ev, float)) - self.e_inter_shift + 1j * self.gamma_ev
        vi = _dipoles(self.D_abs, eps_in, self.evecs_init)
        vo = _dipoles(self.D_abs, eps_out, self.evecs_init)
        # Keep the linear operator matrix-free even when a set of optical
        # sources would otherwise span its entire domain in the first block.
        width = max(1, (self._h.shape[0] - 1) // 2)
        count = vi.shape[1]
        amplitude = np.empty((len(shifts), count, count), complex)
        for i in range(0, count, width):
            for f in range(0, count, width):
                ins = slice(i, min(i + width, count))
                outs = slice(f, min(f + width, count))
                amplitude[:, outs, ins] = self._batch(
                    shifts, vi[:, ins], vo[:, outs], max_steps, tol, self.evals_init_ev[ins])
        return amplitude

    def compute_xas(self, ominc_ev: ArrayLike, eps_in: Polarization, temperature_k: float = 300.,
                    max_steps: int | None = None, tol: float = 1e-12) -> np.ndarray:
        """Compute thermal XAS via multi-shift block Lanczos resolvents."""
        grid = np.atleast_1d(np.asarray(ominc_ev, float))
        steps = self.default_max_steps if max_steps is None else int(max_steps)
        weights = np.exp(-np.clip(self.evals_init_ev / (8.617333262e-5 * max(temperature_k, 1e-6)), 0., 500.))
        weights /= weights.sum()
        active = np.flatnonzero(weights > 1e-8)
        vi = _dipoles(self.D_abs, eps_in, self.evecs_init[:, active])
        xas = np.zeros(len(grid), dtype=np.float64)
        for j, i in enumerate(active):
            shifts = grid + float(self.evals_init_ev[i]) - self.e_inter_shift + 1j * self.gamma_ev
            r_diag = self._batch(shifts, vi[:, j:j + 1], vi[:, j:j + 1], steps, tol)[:, 0, 0]
            xas -= float(weights[i]) * np.imag(r_diag) / np.pi
        return np.maximum(xas, 0.)

    def compute_rixs_2d(
        self,
        ominc_ev: ArrayLike,
        eloss_ev: ArrayLike,
        eps_in: Polarization,
        eps_out: Polarization | Sequence[Polarization],
        intrinsic_fwhm_ev: float = .03,
        temperature_k: float = 300.,
        exclude_gs_manifold_dim: int = 0,
        energy_cutoff_ev: float | None = None,
        max_steps: int | None = None,
        tol: float = 1e-12,
        *, outgoing_aggregation: str = "mean", bin_integrals: bool = False, exclude_pp_only: bool = False,
    ) -> np.ndarray:
        """Compute thermal 2D RIXS map via multi-shift block Lanczos."""
        grid = np.atleast_1d(np.asarray(ominc_ev, float))
        loss = np.atleast_1d(np.asarray(eloss_ev, float))
        steps = self.default_max_steps if max_steps is None else int(max_steps)
        eout_arr = np.asarray(eps_out, complex)
        eout_list = [eout_arr] if eout_arr.ndim == 1 else list(eout_arr)

        weights = np.exp(-np.clip(self.evals_init_ev / (8.617333262e-5 * max(temperature_k, 1e-6)), 0., 500.))
        weights /= weights.sum()
        active = np.flatnonzero(weights > 1e-8)
        keep = np.arange(len(self.evals_init_ev)) >= (0 if exclude_pp_only else exclude_gs_manifold_dim)
        if energy_cutoff_ev is not None:
            keep &= self.evals_init_ev <= float(energy_cutoff_ev)
        final = np.flatnonzero(keep)

        shifts = grid - self.e_inter_shift + 1j * self.gamma_ev
        vi = _dipoles(self.D_abs, eps_in, self.evecs_init[:, active])
        pol_w = outgoing_weight(outgoing_aggregation, len(eout_list))
        profiles = [
            loss_profiles(loss, self.evals_init_ev[final] - self.evals_init_ev[i], intrinsic_fwhm_ev, bin_integrals=bin_integrals)
            for i in active
        ]
        intensity = np.zeros((len(grid), len(loss)-int(bin_integrals)), dtype=np.float64)
        for pol in eout_list:
            vo = _dipoles(self.D_abs, pol, self.evecs_init[:, final])
            amps = self._batch(shifts, vi, vo, steps, tol, self.evals_init_ev[active])
            for j, i in enumerate(active):
                strength = np.abs(amps[:, :, j]) ** 2  # (N_om, N_final)
                if exclude_pp_only and i < exclude_gs_manifold_dim:
                    strength[:, final < exclude_gs_manifold_dim] = 0
                intensity += float(weights[i] * pol_w) * (strength @ profiles[j].T)
        return np.maximum(intensity, 0.)

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        dim_i = int(self.evecs_init.shape[0])
        dim_n = int(self._h.shape[0])
        est_mb = float(((dim_i ** 2) * 16 + self.default_max_steps * dim_n * 16) / (1024.0 ** 2))
        dense_mb = float(((dim_i ** 2 + dim_n ** 2) * 16) / (1024.0 ** 2))
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=est_mb,
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(est_mb > float(max_memory_mb)),
            strategy="direct_block_lanczos",
        )

    def solver_diagnostics(self) -> SolverDiagnostics:
        dim_i = int(self.evecs_init.shape[0])
        dim_n = int(self._h.shape[0])
        return SolverDiagnostics(
            backend="lanczos",
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            krylov_steps_used=int(self._last_steps),
            max_eigen_residual=0.0,
            max_resolvent_residual=0.0,
            materialized_dense_hamiltonian=False,
            memory_budget=self.estimate_memory_budget(),
            truncation_notes=(),
        )

    def compare_with_dense(self, model: NiOClusterRIXSModel, ominc_ev: ArrayLike, eps_in: Polarization,
                           eps_out: Polarization, max_steps: int = 24) -> float:
        """Maximum absolute amplitude error against the supplied dense ED reference."""
        grid = np.atleast_1d(ominc_ev)
        reference = np.stack([model.kramers_heisenberg_operator(om, eps_in, eps_out) for om in grid])
        result = self.kramers_heisenberg_multi_shift(grid, eps_in, eps_out, max_steps)
        return float(np.max(abs(result - reference)))


def benchmark_schur_vs_dense(
    model_types: Sequence[str] = ('atomic_3d8', 'nio6_3d8_ct', 'bilayer_ni2o_ct'),
) -> dict[str, Any]:
    """FP64 comparison on the same cluster, incident grid and initial eigenbasis.

    Times and traced allocation peaks cover evaluating full amplitude matrices
    for the grid (including Krylov construction), after model initialization.
    Peak errors compare the global loss maxima on the specified inelastic grid.
    """
    rows: dict[str, Any] = {}
    loss = np.linspace(.10, 4., 157)
    offsets = np.array([-.15, .25, .85])
    ein = np.array([1., 1j, 0.]) / np.sqrt(2)
    eout = np.array([.5, 0., np.sqrt(.75)])
    kwargs = dict(intrinsic_fwhm_ev=.03, temperature_k=10., exclude_gs_manifold_dim=1, energy_cutoff_ev=4.5)
    for name in model_types:
        model = NiOClusterRIXSModel(model_type=name)
        schur = FeshbachSchurSolver.from_cluster_model(model)
        direct = DirectLanczosRIXSSolver.from_cluster_model(model)
        grid = model.edge_energy_ev + offsets
        def schur_grid(method: str) -> np.ndarray:
            return np.stack([schur.kramers_heisenberg_exact_schur(om, ein, eout, method) for om in grid])

        def dense_grid() -> np.ndarray:
            return np.stack([model.kramers_heisenberg_operator(om, ein, eout) for om in grid])

        dense, td, md = _measured(dense_grid)
        exact, ts, ms = _measured(lambda: schur_grid('exact'))
        block, tb, mb = _measured(lambda: schur_grid('block_lanczos'))
        lanczos, tl, ml = _measured(lambda: direct.kramers_heisenberg_multi_shift(grid, ein, eout))
        ed_map = model.compute_rixs_2d(grid, loss, ein, eout, **kwargs)
        sc_map = schur.compute_rixs_2d(grid, loss, ein, eout, **kwargs)
        block_map = schur.compute_rixs_2d(grid, loss, ein, eout, method='block_lanczos', **kwargs)
        ed_xas = model.compute_xas(grid, ein, temperature_k=10.)
        sc_xas = schur.compute_xas(grid, ein, temperature_k=10.)
        block_xas = schur.compute_xas(grid, ein, temperature_k=10., method='block_lanczos')
        weights, active = schur._thermal(kwargs['temperature_k'])
        energies = schur.evals_init_ev
        keep = (np.arange(len(energies)) >= kwargs['exclude_gs_manifold_dim']) & (energies <= kwargs['energy_cutoff_ev'])
        direct_map = np.zeros_like(ed_map)
        half = kwargs['intrinsic_fwhm_ev'] / 2
        for i in active:
            lines = (half / np.pi) / ((loss[:, None] - (energies[keep] - energies[i])) ** 2 + half ** 2)
            direct_map += weights[i] * (abs(lanczos[:, keep, i]) ** 2 @ lines.T)

        def area(a: np.ndarray) -> float:
            return float(trapezoid(trapezoid(a, loss, axis=1), grid))

        def map_errors(a: np.ndarray) -> dict[str, float]:
            return {
                'rixs_max_abs_error': float(np.max(abs(ed_map - a))),
                'peak_mae_mev': float(1000 * np.mean(abs(loss[ed_map.argmax(axis=1)] - loss[a.argmax(axis=1)]))),
                'rel_area_error': abs(area(a) - area(ed_map)) / max(abs(area(ed_map)), 1e-300),
            }

        z = complex(grid[1], model.gamma_ev)
        ref = schur.compute_self_energy_exact(z.real)
        convergence = []
        for m in (1, 2, 4, 24):
            bath = schur.build_block_lanczos_bath(m)
            result = schur.compute_self_energy_block_lanczos([z], bath=bath)[0]
            q = bath.Q_basis
            convergence.append({
                'max_steps': m, 'n_steps': bath.n_steps, 'block_sizes': list(bath.block_sizes), 'rank': q.shape[1],
                'orthogonality_fro': float(linalg.norm(q.conj().T @ q - np.eye(q.shape[1]))),
                'invariance_residual_fro': bath.residual_norm, 'coupling_solve_residual_fro': result.krylov_residual,
                'is_causal': result.is_causal, 'sigma_max_abs_error': float(np.max(abs(ref.sigma_p - result.sigma_p))),
                'g_pp_max_abs_error': float(np.max(abs(ref.g_pp - result.g_pp))),
            })
        rows[name] = {
            'dim_init': len(model.evals_init_ev), 'dim_inter': len(model.evals_inter_ev),
            'dim_p_inter': len(schur.inter_partition.p_indices), 'dim_q_inter': len(schur.inter_partition.q_indices),
            'max_amp_error': float(np.max(abs(exact - dense))),
            'block_max_amp_error': float(np.max(abs(block - dense))),
            'direct_max_amp_error': float(np.max(abs(lanczos - dense))),
            'xas_max_abs_error': float(np.max(abs(ed_xas - sc_xas))),
            **map_errors(sc_map),
            'block_spectral_parity': {**map_errors(block_map), 'xas_max_abs_error': float(np.max(abs(ed_xas - block_xas)))},
            'direct_spectral_parity': map_errors(direct_map),
            'bath_convergence': convergence, 'bath_probe_ev': [z.real, z.imag],
            'incident_grid_ev': grid.tolist(), 'active_initial_states': active.tolist(),
            'boltzmann_weights_active': weights[active].tolist(), 'retained_final_states': int(keep.sum()),
            'wall_time_s': dict(dense=td, schur=ts, block_lanczos=tb, direct_lanczos=tl),
            'peak_memory_kb': dict(dense=md, schur=ms, block_lanczos=mb, direct_lanczos=ml),
        }
    return {'models': rows, 'dtype': 'complex128', 'incident_offsets_ev': offsets.tolist(),
            'loss_grid_ev': loss.tolist(), 'thermal_temperature_k': kwargs['temperature_k'],
            'rixs_settings': kwargs, 'eps_in_real_imag': [[v.real, v.imag] for v in ein],
            'eps_out_real_imag': [[v.real, v.imag] for v in eout],
            'active_weight_threshold': 1e-8, 'lanczos_tol': 1e-12, 'max_lanczos_steps': 24,
            'timing_scope': 'Warm full amplitude grid including polarization contraction and any Krylov construction. '
                            'Excludes Hamiltonian construction, solver initialization and ground-state/eigenbasis setup. '
                            'Dense ED starts with the existing cluster eigenbasis dipoles.',
            'memory_scope': 'tracemalloc peak additional KiB; excludes untraced native allocations.'}
