"""Native matrix-free Fock-bitstring Hamiltonians, dipole actions, and 2-step Krylov RIXS solver (S1 / #10)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, wraps
from math import comb
import os
import sys
from time import perf_counter
from threading import RLock
from typing import Any, Sequence

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from mattercu.contracts.rixs_channels import loss_profiles
from mattercu.contracts.quantum_solver import (
    FockExecutionConfig, MemoryBudgetExceededError, SolverProfileReport, SolverResourcePlan, sample_rng,
    SolverDiagnostics,
    SolverMemoryBudget,
    outgoing_weight,
)

# 256-entry uint8 popcount lookup table for fast vectorized uint64 bit-parity
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Vectorized population count on a 1D uint64 NumPy array."""
    a = np.ascontiguousarray(arr, dtype=np.uint64)
    if len(a) == 0:
        return np.zeros(0, dtype=np.int32)
    bytes_view = a.view(np.uint8).reshape(len(a), 8)
    return _POPCOUNT_LUT[bytes_view].sum(axis=1, dtype=np.int32)


def _parity_below(masks: np.ndarray, bit_idx: int) -> np.ndarray:
    """Return +1.0 / -1.0 fermionic Jordan-Wigner sign (-1)**popcount(masks & ((1<<bit_idx)-1))."""
    if bit_idx == 0:
        return np.ones(len(masks), dtype=np.float64)
    lower = np.uint64((1 << int(bit_idx)) - 1)
    cnt = _popcount_u64(masks & lower)
    return np.where((cnt & 1) == 0, 1.0, -1.0)


def validate_conserved_symmetries(h1: np.ndarray, sz_twice: int | None, u2_terms=(), *, core_orbitals=0) -> None:
    """Reject S_z symmetry blocking when spin-orbit or spin-flip terms break S_z conservation.

    Assumes alternating `(up, down)` spin-orbital indexing (`2*m` up, `2*m + 1` down).
    """
    if sz_twice is None and not core_orbitals:
        return
    h = np.asarray(h1)
    core_start = len(h) - core_orbitals
    for p, q in zip(*np.nonzero(abs(h) > 1e-14)):
        if sz_twice is not None and (p & 1) != (q & 1):
            raise ValueError(f"One-body spin-flip h1[{p}, {q}] violates fixed S_z={sz_twice}/2")
        if (p >= core_start) != (q >= core_start):
            raise ValueError(f"One-body h1[{p}, {q}] violates fixed core particle number")
    for i, j, a, b, value in u2_terms:
        if abs(value) <= 1e-14 or i == j or a == b:
            continue
        if sz_twice is not None and (i & 1) + (j & 1) != (a & 1) + (b & 1):
            raise ValueError(f"Two-body spin-flip u2[{i}, {j}, {a}, {b}] violates fixed S_z={sz_twice}/2")
        if sum(k >= core_start for k in (i, j)) != sum(k >= core_start for k in (a, b)):
            raise ValueError(f"Two-body u2[{i}, {j}, {a}, {b}] violates fixed core particle number")


@dataclass(init=False)
class FockSectorBasis:
    """Sorted uint64 bitstring Fock basis with particle-number, optional core-shell, and S_z sectoring."""

    n_orbitals: int
    n_particles: int
    sz_twice: int | None
    bitstrings: np.ndarray
    core_orbitals: int = 0
    n_core_particles: int = 0

    def __init__(
        self,
        n_orbitals: int,
        n_particles: int,
        *,
        sz_twice: int | None = None,
        core_orbitals: int = 0,
        n_core_particles: int = 0,
        h1_for_symmetry_check: np.ndarray | None = None,
        bitstrings: np.ndarray | None = None,
    ) -> None:
        n_orb = int(n_orbitals)
        n_val_orb = n_orb - int(core_orbitals)
        n_occ = int(n_particles)
        n_c_orb = int(core_orbitals)
        n_c_occ = int(n_core_particles)
        if n_orb <= 0 or n_orb > 64 or n_c_orb < 0:
            raise ValueError(f"Invalid orbital counts for uint64 masks: {n_orb}, core={n_c_orb}")
        if n_val_orb <= 0:
            raise ValueError(f"n_orbitals ({n_orb}) must exceed core_orbitals ({n_c_orb})")
        if n_occ < 0 or n_occ > n_val_orb:
            raise ValueError(f"n_particles={n_occ} out of range [0, {n_val_orb}]")
        if n_c_occ < 0 or n_c_occ > n_c_orb:
            raise ValueError(f"n_core_particles={n_c_occ} out of range [0, {n_c_orb}]")
        if h1_for_symmetry_check is not None:
            validate_conserved_symmetries(h1_for_symmetry_check, sz_twice, core_orbitals=n_c_orb)

        self.n_orbitals = n_orb
        self.n_particles = n_occ
        self.sz_twice = sz_twice
        self.core_orbitals = n_c_orb
        self.n_core_particles = n_c_occ

        if sz_twice is not None and (n_occ + n_c_occ + sz_twice) % 2:
            raise ValueError("Incompatible particle number and S_z (sz_twice)")
        self.explicit = bitstrings is not None
        if self.explicit:
            raw = np.asarray(bitstrings)
            if raw.dtype.kind not in "ui" or np.any(raw < 0):
                raise ValueError("Explicit Fock masks must be unsigned integers")
            bits = raw.astype(np.uint64, copy=False)
            if bits.ndim != 1 or not len(bits) or np.any(bits[1:] <= bits[:-1]):
                raise ValueError("Explicit Fock masks must be sorted and distinct")
            if any((int(b) >> n_val_orb).bit_count() != n_c_occ or int(b).bit_count() != n_occ+n_c_occ
                   or int(b).bit_length() > n_orb for b in bits):
                raise ValueError("Explicit Fock masks disagree with the particle sectors")
            if sz_twice is not None:
                up = bits & np.uint64(0x5555555555555555)
                if np.any(2 * _popcount_u64(up) - n_occ - n_c_occ != sz_twice):
                    raise ValueError("Explicit Fock masks disagree with the declared S_z (sz_twice)")
            self.bitstrings = bits.copy()
            self.bitstrings.flags.writeable = False

    @cached_property
    def dim(self) -> int:
        if self.explicit:
            return len(self.bitstrings)
        v = self.n_orbitals - self.core_orbitals
        if self.sz_twice is None:
            return comb(v, self.n_particles) * comb(self.core_orbitals, self.n_core_particles)
        total_up = (self.n_particles + self.n_core_particles + self.sz_twice) // 2
        def ways(n, k):
            return comb(n, k) if 0 <= k <= n else 0
        core_up = (self.n_orbitals + 1)//2 - (v + 1)//2
        return sum(ways(core_up, c) * ways(self.core_orbitals-core_up, self.n_core_particles-c)
                   * ways((v+1)//2, total_up-c) * ways(v//2, self.n_particles-total_up+c)
                   for c in range(self.n_core_particles + 1))

    @cached_property
    def bitstrings(self) -> np.ndarray:
        """Enumerate in unsigned numeric order only when a consumer actually needs masks."""
        v = self.n_orbitals - self.core_orbitals
        def masks(n, h):
            if h == 0:
                yield 0
                return
            mask = (1 << h) - 1
            while mask < 1 << n:
                yield mask
                low = mask & -mask
                carry = mask + low
                mask = carry | (((mask ^ carry) >> 2) // low)
        def generate():
            for core in masks(self.core_orbitals, self.n_core_particles):
                for val in masks(v, self.n_particles):
                    mask = (core << v) | val
                    if self.sz_twice is None or (2 * (mask & 0x5555555555555555).bit_count()
                            - self.n_particles - self.n_core_particles == self.sz_twice):
                        yield mask
        bits = np.fromiter(generate(), dtype=np.uint64, count=self.dim)
        bits.flags.writeable = False
        return bits

    @property
    def memory_bytes(self) -> int:
        return self.dim * 8

    def index_of(self, target_masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(found_bool_mask, indices)` for uint64 target bitstrings via binary search."""
        if self.dim == 0 or len(target_masks) == 0:
            empty = np.zeros(len(target_masks), dtype=bool)
            return empty, np.zeros(len(target_masks), dtype=np.intp)
        idx = np.searchsorted(self.bitstrings, target_masks)
        in_range = idx < self.dim
        safe_idx = np.where(in_range, idx, 0)
        found = in_range & (self.bitstrings[safe_idx] == target_masks)
        return found, safe_idx


class MatrixFreeFockHamiltonian(LinearOperator):
    """Matrix-free normal-ordered fermionic Hamiltonian acting on a uint64 FockSectorBasis.

    Applies a diagonal vector and microscopic operator tuples. Repeated small-cluster
    solves may cache the signed destination/source transitions within the memory budget.
    """

    def __init__(
        self,
        basis: FockSectorBasis,
        h1: np.ndarray,
        u2_terms: Sequence[tuple[int, int, int, int, complex]] = (),
        *,
        max_memory_mb: float = 2048.0,
        check_sz_symmetry: bool = True,
    ) -> None:
        self.basis = basis
        self.h1 = np.asarray(h1, dtype=np.complex128)
        if self.h1.shape != (basis.n_orbitals, basis.n_orbitals):
            raise ValueError(
                f"h1 shape {self.h1.shape} does not match basis n_orbitals={basis.n_orbitals}"
            )
        if check_sz_symmetry:
            validate_conserved_symmetries(self.h1, basis.sz_twice, u2_terms, core_orbitals=basis.core_orbitals)

        self.max_memory_mb = float(max_memory_mb)
        self.materialized_dense_hamiltonian = False
        self.dim = basis.dim
        super().__init__(dtype=np.complex128, shape=(self.dim, self.dim))

        # Check pre-flight working memory (bitstrings + diag + ~4 temporary vectors)
        if self.estimate_memory_mb() > self.max_memory_mb:
            raise MemoryBudgetExceededError(
                f"MatrixFreeFockHamiltonian estimated memory {self.estimate_memory_mb():.2f} MB "
                f"exceeds budget {self.max_memory_mb:.2f} MB for dim={self.dim}."
            )

        bits = basis.bitstrings
        self._transition_table = None
        self.transition_bytes = 0
        self.diag_e = np.zeros(self.dim, dtype=np.complex128)
        self.one_body_offdiag: list[tuple[int, int, complex]] = []
        for a in range(basis.n_orbitals):
            v_aa = self.h1[a, a]
            if abs(v_aa) > 1e-14:
                self.diag_e += v_aa * ((bits >> np.uint64(a)) & np.uint64(1))
            for i in range(basis.n_orbitals):
                if i == a:
                    continue
                v_ai = self.h1[a, i]
                if abs(v_ai) > 1e-14:
                    # Term c^\dagger_a c_i: annihilates i, creates a
                    self.one_body_offdiag.append((i, a, complex(v_ai)))

        # Normal-ordered 2-body terms (i, j, a, b, val) representing val * c^\dagger_a c^\dagger_b c_j c_i
        # Grouped by annihilation pair (i, j) so bit extraction & searchsorted run once per occupied pair.
        self.two_body_offdiag: list[tuple[int, int, int, int, complex]] = []
        self._two_body_by_ij: dict[tuple[int, int], list[tuple[int, int, complex]]] = {}
        for i, j, a, b, val in u2_terms:
            cval = complex(val)
            if abs(cval) <= 1e-14 or i == j or a == b:
                continue
            if a == i and b == j:
                self.diag_e += cval * (
                    ((bits >> np.uint64(i)) & np.uint64(1)) & ((bits >> np.uint64(j)) & np.uint64(1))
                )
            elif a == j and b == i:
                self.diag_e -= cval * (
                    ((bits >> np.uint64(i)) & np.uint64(1)) & ((bits >> np.uint64(j)) & np.uint64(1))
                )
            else:
                ii, jj, aa, bb = int(i), int(j), int(a), int(b)
                self.two_body_offdiag.append((ii, jj, aa, bb, cval))
                self._two_body_by_ij.setdefault((ii, jj), []).append((aa, bb, cval))

    def estimate_memory_mb(self) -> float:
        # bitstrings (8B) + diag_e (16B) + ~4 scratch vectors (64B) = 88 bytes/state
        return float((self.dim * 88) / (1024.0 ** 2))

    def _one_body_transitions(self):
        bits = self.basis.bitstrings
        for i, a, val in self.one_body_offdiag:
            ui = np.uint64(1 << i)
            ua = np.uint64(1 << a)
            mask = ((bits & ui) != 0) & ((bits & ua) == 0)
            src_idx = np.flatnonzero(mask)
            if len(src_idx) == 0:
                continue
            b_src = bits[src_idx]
            s1 = _parity_below(b_src, i)
            m1 = b_src ^ ui
            s2 = _parity_below(m1, a)
            m2 = m1 | ua
            found, dst_idx = self.basis.index_of(m2)
            if not np.all(found):
                src_idx = src_idx[found]
                dst_idx = dst_idx[found]
                sgn = (s1[found] * s2[found]) * val
            else:
                sgn = (s1 * s2) * val
            yield dst_idx, src_idx, sgn

    def _two_body_transitions(self):
        bits = self.basis.bitstrings
        for (i, j), targets in self._two_body_by_ij.items():
            ui = np.uint64(1 << i)
            uj = np.uint64(1 << j)
            src_idx = np.flatnonzero(((bits & ui) != 0) & ((bits & uj) != 0))
            if len(src_idx) == 0:
                continue
            b0 = bits[src_idx]
            s1 = _parity_below(b0, i)
            m1 = b0 ^ ui
            s2 = _parity_below(m1, j)
            m2 = m1 ^ uj
            s12 = s1 * s2
            for a, b, val in targets:
                ub = np.uint64(1 << b)
                ua = np.uint64(1 << a)
                free = ((m2 & ub) == 0) & ((m2 & ua) == 0)
                if not np.any(free):
                    continue
                s_loc = src_idx[free]
                m2_loc = m2[free]
                s12_loc = s12[free]
                s3 = _parity_below(m2_loc, b)
                m3 = m2_loc | ub
                s4 = _parity_below(m3, a)
                m4 = m3 | ua
                found, dst_idx = self.basis.index_of(m4)
                if not np.all(found):
                    s_loc = s_loc[found]
                    dst_idx = dst_idx[found]
                    sgn = (s12_loc[found] * s3[found] * s4[found]) * val
                else:
                    sgn = (s12_loc * s3 * s4) * val
                yield dst_idx, s_loc, sgn

    def prepare_transitions(self, max_bytes: float) -> None:
        """Cache signed transitions for repeated small-cluster actions, within a byte cap."""
        rows, columns, values = [], [], []
        size = 0
        for transitions in (self._one_body_transitions(), self._two_body_transitions()):
            for dst, src, val in transitions:
                size += dst.nbytes + src.nbytes + val.nbytes
                if size * 3 > max_bytes:
                    return
                if len(dst):
                    rows.append(dst)
                    columns.append(src)
                    values.append(val)
        if rows:
            dst = np.concatenate(rows)
            order = dst.argsort(kind="stable")
            row, starts = np.unique(dst[order], return_index=True)
            self._transition_table = (row, starts, np.concatenate(columns)[order], np.concatenate(values)[order])
            self.transition_bytes = sum(a.nbytes for a in self._transition_table)

    def _action(self, x):
        block = x.ndim == 2
        out = (self.diag_e[:, None] if block else self.diag_e) * x
        if self._transition_table is not None:
            row, starts, src, val = self._transition_table
            terms = (val[:, None] if block else val) * x[src]
            out[row] += np.add.reduceat(terms, starts, axis=0)
        else:
            for transitions in (self._one_body_transitions(), self._two_body_transitions()):
                for dst, src, val in transitions:
                    out[dst] += (val[:, None] if block else val) * x[src]
        return out

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return self._action(np.asarray(x, dtype=np.complex128).ravel())

    def _matmat(self, x: np.ndarray) -> np.ndarray:
        return self._action(np.asarray(x, dtype=np.complex128))

    def check_hermiticity(self, n_probes: int = 4, seed: int = 0) -> float:
        """Randomized matrix-free Hermitian test max |x^H (H y) - (H x)^H y| / (||x|| ||y||)."""
        if self.dim == 0:
            return 0.0
        rng = np.random.default_rng(int(seed))
        max_err = 0.0
        for _ in range(int(n_probes)):
            x = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
            y = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
            hx = self._matvec(x)
            hy = self._matvec(y)
            lhs = np.vdot(x, hy)
            rhs = np.vdot(hx, y)
            norm = max(float(np.linalg.norm(x) * np.linalg.norm(y)), 1e-18)
            max_err = max(max_err, float(abs(lhs - rhs) / norm))
        return max_err


class MatrixFreeDipoleAction:
    """Matrix-free Cartesian dipole transition operator `D_alpha = sum_{p,q} T_{alpha,p,q} c^\\dagger_p c_q`."""

    def __init__(
        self,
        init_basis: FockSectorBasis,
        inter_basis: FockSectorBasis,
        dipole_1body: np.ndarray,
    ) -> None:
        self.init_basis = init_basis
        self.inter_basis = inter_basis
        t = np.asarray(dipole_1body, dtype=np.complex128)
        n_orb = max(init_basis.n_orbitals, inter_basis.n_orbitals)
        if t.shape != (3, n_orb, n_orb):
            raise ValueError(f"dipole_1body must have shape (3, {n_orb}, {n_orb}), got {t.shape}")
        self.dipole_1body = t
        # Sparse triplets (p_create, q_annihilate, T_{a, p, q}) per Cartesian axis a
        self._terms_by_axis: list[list[tuple[int, int, complex]]] = []
        for a in range(3):
            terms = [
                (int(p), int(q), complex(t[a, p, q]))
                for p in range(n_orb)
                for q in range(n_orb)
                if abs(t[a, p, q]) > 1e-14
            ]
            self._terms_by_axis.append(terms)

    def apply(self, pol_vec: Sequence[complex] | np.ndarray, psi_init: np.ndarray) -> np.ndarray:
        """Return `D(pol) @ psi_init` in `inter_basis` without constructing dense `(N_inter, N_init)`."""
        eps = np.asarray(pol_vec, dtype=np.complex128)
        v = np.asarray(psi_init, dtype=np.complex128).ravel()
        out = np.zeros(self.inter_basis.dim, dtype=np.complex128)
        bits = self.init_basis.bitstrings
        for a in range(3):
            ca = complex(eps[a])
            if abs(ca) <= 1e-14:
                continue
            for p, q, val in self._terms_by_axis[a]:
                uq = np.uint64(1 << q)
                up = np.uint64(1 << p)
                src_idx = np.flatnonzero((bits & uq) != 0)
                if len(src_idx) == 0:
                    continue
                b0 = bits[src_idx]
                s1 = _parity_below(b0, q)
                m1 = b0 ^ uq
                free = (m1 & up) == 0
                if not np.any(free):
                    continue
                src_idx, m1, s1 = src_idx[free], m1[free], s1[free]
                s2 = _parity_below(m1, p)
                m2 = m1 | up
                found, dst_idx = self.inter_basis.index_of(m2)
                if not np.all(found):
                    src_idx, dst_idx = src_idx[found], dst_idx[found]
                    sgn = (s1[found] * s2[found]) * (ca * val)
                else:
                    sgn = (s1 * s2) * (ca * val)
                out[dst_idx] += sgn * v[src_idx]
        return out

    def apply_adjoint(self, pol_vec: Sequence[complex] | np.ndarray, phi_inter: np.ndarray) -> np.ndarray:
        """Return `D(pol)^H @ phi_inter` in `init_basis` using conjugate transpose `conj(ca * val) c^\\dagger_q c_p`."""
        eps = np.asarray(pol_vec, dtype=np.complex128)
        w = np.asarray(phi_inter, dtype=np.complex128).ravel()
        out = np.zeros(self.init_basis.dim, dtype=np.complex128)
        bits = self.inter_basis.bitstrings
        for a in range(3):
            ca = complex(eps[a])
            if abs(ca) <= 1e-14:
                continue
            for p, q, val in self._terms_by_axis[a]:
                up = np.uint64(1 << p)
                uq = np.uint64(1 << q)
                src_idx = np.flatnonzero((bits & up) != 0)
                if len(src_idx) == 0:
                    continue
                b0 = bits[src_idx]
                s1 = _parity_below(b0, p)
                m1 = b0 ^ up
                free = (m1 & uq) == 0
                if not np.any(free):
                    continue
                src_idx, m1, s1 = src_idx[free], m1[free], s1[free]
                s2 = _parity_below(m1, q)
                m2 = m1 | uq
                found, dst_idx = self.init_basis.index_of(m2)
                if not np.all(found):
                    src_idx, dst_idx = src_idx[found], dst_idx[found]
                    sgn = (s1[found] * s2[found]) * np.conj(ca * val)
                else:
                    sgn = (s1 * s2) * np.conj(ca * val)
                out[dst_idx] += sgn * w[src_idx]
        return out


class _ClusterDipoleAction:
    """Matrix-free sparse-CSR wrapper around cluster dipole tensor `_D_abs` of shape `(3, N_inter, N_init)`."""

    def __init__(self, d_abs: np.ndarray) -> None:
        self._d_csr = [csr_matrix(d_abs[a]) for a in range(3)]
        self._d_dag_csr = [m.getH().tocsr() for m in self._d_csr]

    def apply(self, pol_vec: Sequence[complex] | np.ndarray, psi_init: np.ndarray) -> np.ndarray:
        eps = np.asarray(pol_vec, dtype=np.complex128)
        v = np.asarray(psi_init, dtype=np.complex128).ravel()
        out = np.zeros(self._d_csr[0].shape[0], dtype=np.complex128)
        for a in range(3):
            if abs(eps[a]) > 1e-14:
                out += complex(eps[a]) * (self._d_csr[a] @ v)
        return out

    def apply_adjoint(self, pol_vec: Sequence[complex] | np.ndarray, phi_inter: np.ndarray) -> np.ndarray:
        eps = np.asarray(pol_vec, dtype=np.complex128)
        w = np.asarray(phi_inter, dtype=np.complex128).ravel()
        out = np.zeros(self._d_csr[0].shape[1], dtype=np.complex128)
        for a in range(3):
            if abs(eps[a]) > 1e-14:
                out += np.conj(complex(eps[a])) * (self._d_dag_csr[a] @ w)
        return out


def _as_linear_operator(mat_or_op: np.ndarray | csr_matrix | LinearOperator) -> LinearOperator:
    if isinstance(mat_or_op, LinearOperator):
        return mat_or_op
    sp = csr_matrix(mat_or_op, dtype=np.complex128)
    n = sp.shape[0]
    return LinearOperator(
        shape=(n, n),
        dtype=np.complex128,
        matvec=lambda v: sp @ v,
        matmat=lambda X: sp @ X,
        rmatvec=lambda v: sp.getH() @ v,
    )


def _timed_matvec(op, x, profile):
    start = perf_counter()
    result = op.matvec(x)
    profile.matvec_count += 1
    profile.matvec_s += perf_counter() - start
    return result


def _lanczos_tridiagonal(op, v0, max_steps, profile, *, complete=False, tol=1e-12, workspace=None):
    """Fully reorthogonalized Lanczos. Complete mode restarts at each invariant subspace."""
    start = perf_counter()
    n = op.shape[0]
    norm0 = float(np.linalg.norm(v0))
    steps = min(max_steps, n)
    if norm0 <= 1e-15:
        return np.empty((n, 0), complex), np.empty(0), np.empty(0), 0.
    q = np.empty((n, steps), dtype=np.complex128, order="F") if workspace is None else workspace
    alpha, beta = np.empty(steps), np.empty(steps - 1)
    q[:, 0] = v0 / norm0
    for j in range(steps):
        w = _timed_matvec(op, q[:, j], profile)
        alpha[j] = np.vdot(q[:, j], w).real
        w = w - alpha[j] * q[:, j]
        if j:
            w -= beta[j-1] * q[:, j-1]
        ortho_start = perf_counter()
        basis = q[:, :j+1]
        for _ in range(2):
            # (w†Q)† avoids a conjugated copy of the entire basis.
            w -= basis @ (w.conj() @ basis).conj()
        profile.reorthogonalization_s += perf_counter() - ortho_start
        if j + 1 == steps:
            break
        norm = np.linalg.norm(w)
        if norm <= tol:
            if not complete:
                break
            beta[j] = 0.
            # Pick a deterministic direction outside all previously spanned blocks.
            pivot = np.argmin(np.einsum("ij,ij->i", basis.conj(), basis).real)
            w = np.zeros(n, complex)
            w[pivot] = 1.
            for _ in range(2):
                w -= basis @ (w.conj() @ basis).conj()
            norm = np.linalg.norm(w)
        else:
            beta[j] = norm
        q[:, j+1] = w / norm
    profile.krylov_steps += j + 1
    profile.krylov_s += perf_counter() - start
    return q[:, :j+1], alpha[:j+1], beta[:j], norm0


def _projected_eigh(alpha, beta, profile):
    start = perf_counter()
    if len(alpha) == 1:
        result = alpha.copy(), np.ones((1, 1))
    else:
        result = eigh_tridiagonal(alpha, beta, lapack_driver="stev")
    profile.projected_eigensolves += 1
    profile.projected_eigensolve_s += perf_counter() - start
    return result


def _solve_tridiagonal(alpha: np.ndarray, beta: np.ndarray, shift: complex, profile) -> np.ndarray:
    """Solve the shifted tridiagonal system with linear workspace."""
    m = len(alpha)
    if m == 0:
        return np.zeros(0, dtype=np.complex128)
    from scipy.linalg import solve_banded
    start = perf_counter()
    bands = np.zeros((3, m), complex)
    bands[0, 1:] = bands[2, :-1] = -beta
    bands[1] = shift - alpha
    rhs = np.zeros(m, complex)
    rhs[0] = 1.
    y = solve_banded((1, 1), bands, rhs, check_finite=False) if m > 1 else rhs / bands[1]
    profile.shifted_solves += 1
    profile.shifted_solve_s += perf_counter() - start
    return y


def _low_eigenpairs(op, k, profile):
    """Strict reference Ritz states, including repeated eigenvalues in small complete sectors."""
    n = op.shape[0]
    rng = sample_rng(0, n, 1)
    v0 = rng.standard_normal(n) + 1j*rng.standard_normal(n)
    if n <= 16 or k >= n - 1:
        q, alpha, beta, _ = _lanczos_tridiagonal(op, v0, n, profile, complete=True, tol=1e-14)
        values, vectors = _projected_eigh(alpha, beta, profile)
        return values[:k], q @ vectors[:, :k]
    measured = LinearOperator(op.shape, dtype=op.dtype, matvec=lambda x: _timed_matvec(op, x, profile))
    _, vectors = eigsh(measured, k=k, which="SA", v0=v0, tol=1e-13, maxiter=max(1500, 15*n))
    # Complex ARPACK can return nonorthogonal Ritz vectors in a degenerate manifold.
    q, _ = np.linalg.qr(vectors)
    hq = np.column_stack([measured.matvec(v) for v in q.T])
    start = perf_counter()
    projected = q.conj().T @ hq
    values, vectors = np.linalg.eigh((projected + projected.conj().T) * 0.5)
    profile.projected_eigensolves += 1
    profile.projected_eigensolve_s += perf_counter() - start
    return values, q @ vectors


def _solver_operation(method):
    @wraps(method)
    def measured(self, *args, **kwargs):
        with self._workspace_lock:
            start = perf_counter()
            try:
                return method(self, *args, **kwargs)
            finally:
                self._profile.wall_time_s += perf_counter() - start
    return measured


def build_slater_u2_terms_for_atomic_model(
    n_d_orb: int,
    F0_dd: float,
    F2_dd: float,
    F4_dd: float,
    *,
    F0_dp: float = 0.0,
    F2_dp: float = 0.0,
    G1_dp: float = 0.0,
    G3_dp: float = 0.0,
    d_offset: int = 0,
    p_offset: int = 10,
    include_pd: bool = False,
) -> list[tuple[int, int, int, int, complex]]:
    """Build normal-ordered `(i, j, a, b, val)` 2-body Coulomb terms matching `cluster_multiplet.py`."""
    from .cluster_multiplet import _dd_transitions, _pd_transitions, slater_2p3d_4index_tensors, slater_3d_4index_tensor
    from .fock_problem import _terms

    g_dd = slater_3d_4index_tensor(F0_dd, F2_dd, F4_dd)[:n_d_orb, :n_d_orb, :n_d_orb, :n_d_orb]
    terms = list(_terms(_dd_transitions(g_dd), d_offset, d_offset))
    if include_pd:
        direct, exchange = slater_2p3d_4index_tensors(F0_dp, F2_dp, G1_dp, G3_dp)
        terms.extend(_terms(_pd_transitions(direct[:n_d_orb, :, :n_d_orb], exchange[:n_d_orb, :, :, :n_d_orb]),
                            d_offset, p_offset))
    return terms


class MatrixFreeKrylovRIXSSolver:
    """Matrix-free 2-step Lanczos RIXS/XAS solver avoiding dense Hamiltonians and O(N^2) amplitude arrays.

    Implements `QuantumSolverProtocol`.
    """

    def __init__(
        self,
        H_init: LinearOperator | np.ndarray | csr_matrix,
        H_inter: LinearOperator | np.ndarray | csr_matrix,
        dipole_action: MatrixFreeDipoleAction | _ClusterDipoleAction | Any,
        edge_energy_ev: float,
        gamma_ev: float,
        *,
        max_krylov_steps: int = 96,
        max_memory_mb: float = 2048.0,
        n_init_states: int = 8,
        thermal_weight_tol: float = 1e-8,
        e_init_ground: float | None = None,
        e_inter_ground: float | None = None,
        initial_eigensystem: tuple[np.ndarray, np.ndarray] | None = None,
        materialized_dense_hamiltonian: bool = False,
        dense_input: bool = False,
        execution: FockExecutionConfig | None = None,
    ) -> None:
        start = perf_counter()
        execution = execution or FockExecutionConfig()
        self._profile = SolverProfileReport(requested=execution)
        self._spectra = 0
        self._workspace_lock = RLock()
        self._workspaces = {}
        self._capped_sectors = set()
        self._omitted_population_bound = None
        self._dense_input = dense_input or any(isinstance(h, np.ndarray) for h in (H_init, H_inter))
        if (execution.backend, execution.device, execution.precision) != ("numpy", "cpu", "fp64"):
            reason = f"CPU reference cannot execute {execution.backend}/{execution.device}/{execution.precision}"
            if execution.fallback == "error":
                raise ValueError(reason)
            self._profile.fallback_reason = reason
        self._h_init = _as_linear_operator(H_init)
        self._h_inter = _as_linear_operator(H_inter)
        self._dipole = dipole_action
        self.dim_init = int(self._h_init.shape[0])
        self.dim_inter = int(self._h_inter.shape[0])
        self.edge_energy_ev = float(edge_energy_ev)
        self.gamma_ev = float(gamma_ev)
        self.max_krylov_steps = int(max_krylov_steps)
        self.max_memory_mb = float(max_memory_mb)
        self.thermal_weight_tol = float(thermal_weight_tol)
        self._materialized_dense_hamiltonian = bool(materialized_dense_hamiltonian)

        self._n_retained = (len(initial_eigensystem[0]) if initial_eigensystem is not None
                            else min(max(1, int(n_init_states)), self.dim_init))
        if min(self.dim_init, self.dim_inter, self.max_krylov_steps) < 1:
            raise ValueError("Empty sector or Krylov workspace")
        budget = self.estimate_memory_budget(self.max_memory_mb)
        if budget.exceeds_budget:
            raise MemoryBudgetExceededError(
                f"MatrixFreeKrylovRIXSSolver estimated memory {budget.estimated_memory_mb:.2f} MB "
                f"exceeds cap {self.max_memory_mb:.2f} MB (dim_init={self.dim_init}, dim_inter={self.dim_inter})."
            )

        prep_start = perf_counter()
        if execution.reuse_workspace:
            available = (self.max_memory_mb - budget.estimated_memory_mb) * 2**20
            for op in (self._h_init, self._h_inter):
                if isinstance(op, MatrixFreeFockHamiltonian) and op._transition_table is None:
                    op.prepare_transitions(available)
                    available -= 2 * op.transition_bytes
        self._profile.operator_prep_s = perf_counter() - prep_start
        eig_start = perf_counter()
        if initial_eigensystem is not None:
            e_raw = np.asarray(initial_eigensystem[0], dtype=np.float64)
            v_raw = np.asarray(initial_eigensystem[1], dtype=np.complex128)
            order = np.argsort(e_raw)
            self._e0_init_raw = float(e_raw[order[0]]) if e_init_ground is None else float(e_init_ground)
            self.evals_init_ev = e_raw[order] - self._e0_init_raw
            self.evecs_init = v_raw[:, order]
        else:
            e_raw, v_raw = _low_eigenpairs(self._h_init, self._n_retained, self._profile)
            self._e0_init_raw = float(e_raw[0]) if e_init_ground is None else float(e_init_ground)
            self.evals_init_ev = np.asarray(e_raw - self._e0_init_raw, dtype=np.float64)
            self.evecs_init = np.asarray(v_raw, dtype=np.complex128)

        # Eigenproblem residual tracking on retained initial eigenstates
        self._max_eigen_residual = 0.0
        for idx in range(self.evecs_init.shape[1]):
            psi = self.evecs_init[:, idx]
            e_abs = self._e0_init_raw + self.evals_init_ev[idx]
            res = float(np.linalg.norm(_timed_matvec(self._h_init, psi, self._profile) - e_abs * psi))
            self._max_eigen_residual = max(self._max_eigen_residual, res)

        if e_inter_ground is None:
            en, vn = _low_eigenpairs(self._h_inter, 1, self._profile)
            self._e0_inter_raw = float(en[0])
            residual = np.linalg.norm(_timed_matvec(self._h_inter, vn[:, 0], self._profile) - en[0]*vn[:, 0])
            self._max_eigen_residual = max(self._max_eigen_residual, float(residual))
        else:
            self._e0_inter_raw = float(e_inter_ground)
        self._profile.eigensolve_s = perf_counter() - eig_start
        self._profile.wall_time_s = perf_counter() - start
        self._e_inter_shift = self.edge_energy_ev - self._e0_inter_raw

        self._last_krylov_steps = 0
        self._last_resolvent_residual = 0.0

    @classmethod
    def from_fock_tensors(
        cls,
        *,
        n_orbitals: int,
        n_particles_init: int,
        n_particles_inter: int | None = None,
        core_orbitals: int = 0,
        n_core_particles_init: int = 0,
        n_core_particles_inter: int = 0,
        h1_init: np.ndarray,
        h1_inter: np.ndarray,
        u2_terms_init: Sequence[tuple[int, int, int, int, complex]],
        u2_terms_inter: Sequence[tuple[int, int, int, int, complex]],
        dipole_1body: np.ndarray,
        edge_energy_ev: float,
        gamma_ev: float,
        sz_twice_init: int | None = None,
        sz_twice_inter: int | None = None,
        max_krylov_steps: int = 64,
        max_memory_mb: float = 2048.0,
        n_init_states: int = 16,
        solver_factory=None,
        execution: FockExecutionConfig | None = None,
    ) -> MatrixFreeKrylovRIXSSolver:
        """Build from microscopic tensors. A supplied solver factory owns placement and preflight.

        The public mattercu.backends.from_fock_tensors entry point supplies the resident factory.
        """
        start = perf_counter()
        n_inter = n_particles_init if n_particles_inter is None else n_particles_inter
        b_init = FockSectorBasis(
            n_orbitals,
            n_particles_init,
            sz_twice=sz_twice_init,
            core_orbitals=core_orbitals,
            n_core_particles=n_core_particles_init,
            h1_for_symmetry_check=h1_init,
        )
        b_inter = FockSectorBasis(
            n_orbitals,
            n_inter,
            sz_twice=sz_twice_inter,
            core_orbitals=core_orbitals,
            n_core_particles=n_core_particles_inter,
            h1_for_symmetry_check=h1_inter,
        )
        if solver_factory is not None:
            from .cluster_multiplet import ClusterParameters
            from .fock_problem import FockProblem
            problem = FockProblem(ClusterParameters(edge_energy_ev=edge_energy_ev, gamma_ev=gamma_ev),
                                  b_init, b_inter, None, None, h1_init, h1_inter, tuple(u2_terms_init),
                                  tuple(u2_terms_inter), dipole_1body, 0, 300., perf_counter()-start, 0.)
            return solver_factory(problem, execution=execution or FockExecutionConfig(), n_init_states=n_init_states,
                                  max_krylov_steps=max_krylov_steps, max_memory_mb=max_memory_mb)
        ops_start = perf_counter()
        h_i = MatrixFreeFockHamiltonian(b_init, h1_init, u2_terms_init, max_memory_mb=max_memory_mb)
        h_n = MatrixFreeFockHamiltonian(b_inter, h1_inter, u2_terms_inter, max_memory_mb=max_memory_mb)
        dip = MatrixFreeDipoleAction(b_init, b_inter, dipole_1body)
        operator_prep = perf_counter() - ops_start
        solver = cls(
            h_i,
            h_n,
            dip,
            edge_energy_ev=edge_energy_ev,
            gamma_ev=gamma_ev,
            max_krylov_steps=max_krylov_steps,
            max_memory_mb=max_memory_mb,
            n_init_states=n_init_states,
            materialized_dense_hamiltonian=False,
            execution=execution,
        )
        solver._profile.basis_prep_s = ops_start - start
        solver._profile.operator_prep_s += operator_prep
        solver._profile.wall_time_s += solver._profile.basis_prep_s + operator_prep
        return solver

    @classmethod
    def from_cluster_model(
        cls,
        cluster: Any,
        *,
        max_krylov_steps: int = 64,
        max_memory_mb: float = 2048.0,
    ) -> MatrixFreeKrylovRIXSSolver:
        """Wrap an existing cluster's sparse CSR operators in the 2-step matrix-free Krylov engine."""
        vi = cluster.evecs_init[:, np.argmin(cluster.evals_init_ev)]
        e_i0 = float(np.vdot(vi, cluster._H_init @ vi).real)
        e_n0 = None
        if hasattr(cluster, "evecs_inter") and hasattr(cluster, "evals_inter_ev"):
            vn = cluster.evecs_inter[:, np.argmin(cluster.evals_inter_ev)]
            e_n0 = float(np.vdot(vn, cluster._H_inter @ vn).real)
        return cls(
            csr_matrix(cluster._H_init),
            csr_matrix(cluster._H_inter),
            _ClusterDipoleAction(cluster._D_abs),
            edge_energy_ev=cluster.edge_energy_ev,
            gamma_ev=cluster.gamma_ev,
            max_krylov_steps=max_krylov_steps,
            max_memory_mb=max_memory_mb,
            n_init_states=len(cluster.evals_init_ev),
            e_init_ground=e_i0,
            e_inter_ground=e_n0,
            initial_eigensystem=(cluster.evals_init_ev + e_i0, cluster.evecs_init),
            dense_input=True,
            materialized_dense_hamiltonian=True,
        )

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        est_mb = self.resource_plan().estimated_bytes / 2**20
        dense_mb = float(((self.dim_init ** 2 + self.dim_inter ** 2) * 16) / (1024.0 ** 2))
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=est_mb,
            hilbert_dim_init=self.dim_init,
            hilbert_dim_inter=self.dim_inter,
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(est_mb > float(max_memory_mb)),
            strategy="matrix_free_2step_krylov",
        )

    def resource_plan(self) -> SolverResourcePlan:
        ni, nn = self.dim_init, self.dim_inter
        qi, qn = min(ni, self.max_krylov_steps), min(nn, self.max_krylov_steps)
        table_bytes = sum(getattr(op, "transition_bytes", 0) for op in (self._h_init, self._h_inter))
        allocations = dict(initial_q=16*ni*qi, intermediate_q=16*nn*qn,
                           sector_masks_and_diagonals=24*(ni+nn), retained_states=16*ni*self._n_retained,
                           action_scratch=96*max(ni, nn), projected_solve=8*max(qi, qn)**2,
                           transition_tables=table_bytes, transition_gather_scratch=table_bytes)
        limit = int(self.max_memory_mb*2**20) if np.isfinite(self.max_memory_mb) else None
        return SolverResourcePlan("numpy", "cpu", "fp64", ni, nn, allocations, limit)

    def profile_report(self) -> SolverProfileReport:
        p = self._profile
        rank = next((int(os.environ[k]) for k in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID")
                     if k in os.environ), 0)
        peaks = {}
        try:
            import resource
        except ImportError:
            pass
        else:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peaks[rank] = int(rss if sys.platform == "darwin" else rss*1024)
        return replace(p, rank_peak_rss_bytes=peaks,
                       matvecs_per_s=p.matvec_count/p.matvec_s if p.matvec_s else None,
                       spectra_per_s=self._spectra/p.wall_time_s if p.wall_time_s else None,
                       fallback_s=p.wall_time_s if p.fallback_reason else None)

    def _krylov(self, sector, rhs):
        op = self._h_inter if sector == "intermediate" else self._h_init
        dim = op.shape[0]
        if self._profile.requested.reuse_workspace and sector not in self._workspaces:
            self._workspaces[sector] = np.empty((dim, min(dim, self.max_krylov_steps)), complex, order="F")
        result = _lanczos_tridiagonal(op, rhs, self.max_krylov_steps, self._profile,
                                      workspace=self._workspaces.get(sector))
        steps = len(result[1])
        self._last_krylov_steps = max(self._last_krylov_steps, steps)
        if steps == self.max_krylov_steps < dim:
            self._capped_sectors.add(sector)
        return result

    def _apply_dipole(self, pol, vector, *, adjoint=False):
        start = perf_counter()
        apply = self._dipole.apply_adjoint if adjoint else self._dipole.apply
        result = apply(pol, vector)
        self._profile.dipole_count += 1
        self._profile.dipole_s += perf_counter() - start
        return result

    def _resolvent(self, v0, q, alpha, beta, norm0, shift):
        y = _solve_tridiagonal(alpha, beta, shift, self._profile)
        phi = q @ (norm0 * y)
        residual = shift*phi - _timed_matvec(self._h_inter, phi, self._profile) - v0
        self._last_resolvent_residual = max(self._last_resolvent_residual, float(np.linalg.norm(residual)/norm0))
        return phi

    def solver_diagnostics(self) -> SolverDiagnostics:
        notes = [f"{sector}_krylov_capped_at_{self.max_krylov_steps}" for sector in sorted(self._capped_sectors)]
        omitted = self.dim_init - len(self.evals_init_ev)
        if omitted:
            notes.append(f"thermal_manifold_omits_{omitted}_of_{self.dim_init}_states")
        policy = self._profile.requested
        converged = True
        if self._max_eigen_residual > policy.eigen_tolerance:
            notes.append("unconverged_eigensolve")
            converged = False
        if self._last_resolvent_residual > policy.resolvent_tolerance:
            notes.append("unconverged_shifted_solve")
            converged = False
        return SolverDiagnostics(
            dense_input=self._dense_input, projected_diagonalization=bool(self._profile.projected_eigensolves),
            omitted_thermal_states=omitted, converged=converged,
            omitted_thermal_population_upper_bound=self._omitted_population_bound,
            backend="matrix_free_fock",
            hilbert_dim_init=self.dim_init,
            hilbert_dim_inter=self.dim_inter,
            krylov_steps_used=int(self._last_krylov_steps),
            max_eigen_residual=float(self._max_eigen_residual),
            max_resolvent_residual=float(self._last_resolvent_residual),
            materialized_dense_hamiltonian=self._materialized_dense_hamiltonian,
            memory_budget=self.estimate_memory_budget(self.max_memory_mb),
            truncation_notes=tuple(notes),
        )

    def _boltzmann_weights(self, temperature_k: float) -> np.ndarray:
        t_k = max(float(temperature_k), 1e-6)
        beta = 1.0 / (8.617333262e-5 * t_k)
        w = np.exp(-np.clip(self.evals_init_ev * beta, 0.0, 500.0))
        tail = (self.dim_init - len(w)) * w[-1]
        self._omitted_population_bound = max(self._omitted_population_bound or 0., float(tail / (w.sum() + tail)))
        return w / np.sum(w)

    @_solver_operation
    def compute_xas(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray:
        om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
        weights = self._boltzmann_weights(temperature_k)
        active = np.flatnonzero(weights > self.thermal_weight_tol)
        xas = np.zeros(len(om_arr), dtype=np.float64)

        for idx in active:
            v0 = self._apply_dipole(eps_in, self.evecs_init[:, idx])
            q_mat, alpha, beta, norm0 = self._krylov("intermediate", v0)
            if q_mat.shape[1] == 0:
                continue
            e_i = float(self.evals_init_ev[idx])
            for k, om in enumerate(om_arr):
                shift = complex(float(om) + e_i - self._e_inter_shift, self.gamma_ev)
                phi = self._resolvent(v0, q_mat, alpha, beta, norm0, shift)
                g_diag = np.vdot(v0, phi)
                xas[k] -= float(weights[idx]) * float(np.imag(g_diag)) / np.pi
        self._spectra += len(om_arr)
        return np.maximum(xas, 0.0)

    @_solver_operation
    def compute_rixs_2d(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eloss_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        eps_out: Sequence[complex] | np.ndarray | Sequence[Sequence[complex]],
        intrinsic_fwhm_ev: float = 0.03,
        temperature_k: float = 300.0,
        exclude_gs_manifold_dim: int = 0,
        energy_cutoff_ev: float | None = None,
        *, outgoing_aggregation: str = "mean", bin_integrals: bool = False, exclude_pp_only: bool = False,
    ) -> np.ndarray:
        om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
        el_arr = np.atleast_1d(np.asarray(eloss_ev, dtype=np.float64))
        eout_arr = np.asarray(eps_out, dtype=np.complex128)
        eout_list = [eout_arr] if eout_arr.ndim == 1 else list(eout_arr)

        weights = self._boltzmann_weights(temperature_k)
        active = np.flatnonzero(weights > self.thermal_weight_tol)
        pol_weight = outgoing_weight(outgoing_aggregation, len(eout_list))
        intensity = np.zeros((len(om_arr), len(el_arr)-int(bin_integrals)), dtype=np.float64)

        excl = int(exclude_gs_manifold_dim)
        if excl > self.evecs_init.shape[1]:
            raise ValueError(
                f"exclude_gs_manifold_dim={excl} exceeds computed initial eigenvectors ({self.evecs_init.shape[1]})"
            )
        v_excl = self.evecs_init[:, :excl] if excl > 0 else None

        for idx in active:
            v0 = self._apply_dipole(eps_in, self.evecs_init[:, idx])
            q_inter, a_inter, b_inter, norm0 = self._krylov("intermediate", v0)
            if q_inter.shape[1] == 0:
                continue
            e_i = float(self.evals_init_ev[idx])

            for k, om in enumerate(om_arr):
                shift_inter = complex(float(om) - self._e_inter_shift + e_i, self.gamma_ev)
                phi = self._resolvent(v0, q_inter, a_inter, b_inter, norm0, shift_inter)

                for eout in eout_list:
                    chi = self._apply_dipole(eout, phi, adjoint=True)
                    if v_excl is not None and (not exclude_pp_only or idx < excl):
                        chi = chi - v_excl @ (v_excl.conj().T @ chi)
                    q_fin, a_fin, b_fin, chi_norm = self._krylov("final", chi)
                    del q_fin
                    if not len(a_fin):
                        continue
                    a_fin_rel = a_fin - self._e0_init_raw
                    if len(a_fin_rel) == 1:
                        evals_f = a_fin_rel
                        w_all = np.array([chi_norm ** 2], dtype=np.float64)
                    else:
                        evals_f, evecs_f = _projected_eigh(a_fin_rel, b_fin, self._profile)
                        w_all = (chi_norm ** 2) * (np.abs(evecs_f[0]) ** 2)
                    if energy_cutoff_ev is not None:
                        keep = evals_f <= float(energy_cutoff_ev)
                        evals_f = evals_f[keep]
                        w_all = w_all[keep]
                    if len(evals_f) > 0:
                        de_f = evals_f - e_i
                        prof = loss_profiles(el_arr, de_f, intrinsic_fwhm_ev, bin_integrals=bin_integrals)
                        intensity[k] += float(weights[idx] * pol_weight) * (prof @ w_all)

        self._spectra += len(om_arr)
        return np.maximum(intensity, 0.0)
