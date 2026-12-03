"""Native matrix-free Fock-bitstring Hamiltonians, dipole actions, and 2-step Krylov RIXS solver (S1 / #10)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from mattercu.contracts.rixs_channels import loss_profiles
from mattercu.contracts.quantum_solver import (
    MemoryBudgetExceededError,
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


def validate_conserved_symmetries(h1: np.ndarray, sz_twice: int | None) -> None:
    """Reject S_z symmetry blocking when spin-orbit or spin-flip terms break S_z conservation.

    Assumes alternating `(up, down)` spin-orbital indexing (`2*m` up, `2*m + 1` down).
    """
    if sz_twice is None:
        return
    h = np.asarray(h1, dtype=np.complex128)
    n_so = h.shape[0]
    for p in range(n_so):
        for q in range(n_so):
            if (p & 1) != (q & 1) and abs(h[p, q]) > 1e-12:
                raise ValueError(
                    f"Cannot restrict Fock basis to fixed S_z (sz_twice={sz_twice}) when "
                    f"spin-flip / spin-orbit matrix element h1[{p}, {q}]={h[p, q]!r} is non-zero; "
                    "pass sz_twice=None."
                )


@dataclass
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
        if n_orb <= 0 or n_orb > 63:
            raise ValueError(f"n_orbitals must be in [1, 63] for uint64 bitstrings, got {n_orb}")
        if n_val_orb <= 0:
            raise ValueError(f"n_orbitals ({n_orb}) must exceed core_orbitals ({n_c_orb})")
        if n_occ < 0 or n_occ > n_val_orb:
            raise ValueError(f"n_particles={n_occ} out of range [0, {n_val_orb}]")
        if n_c_occ < 0 or n_c_occ > n_c_orb:
            raise ValueError(f"n_core_particles={n_c_occ} out of range [0, {n_c_orb}]")
        if h1_for_symmetry_check is not None:
            validate_conserved_symmetries(h1_for_symmetry_check, sz_twice)

        self.n_orbitals = n_orb
        self.n_particles = n_occ
        self.sz_twice = sz_twice
        self.core_orbitals = n_c_orb
        self.n_core_particles = n_c_occ

        if bitstrings is not None:
            bits = np.asarray(bitstrings, np.uint64)
            if bits.ndim != 1 or not len(bits) or np.any(bits[1:] <= bits[:-1]):
                raise ValueError("Explicit Fock masks must be sorted and distinct")
            if any((int(b) >> n_val_orb).bit_count() != n_c_occ or int(b).bit_count() != n_occ+n_c_occ
                   or int(b).bit_length() > n_orb for b in bits):
                raise ValueError("Explicit Fock masks disagree with the particle sectors")
            self.bitstrings = bits
            return

        if sz_twice is None:
            val_masks = []
            for comb in combinations(range(n_val_orb), n_occ):
                m = 0
                for bit in comb:
                    m |= 1 << bit
                val_masks.append(m)
            val_arr = np.asarray(val_masks, dtype=np.uint64)
        else:
            if (n_val_orb % 2) != 0:
                raise ValueError("sz_twice requires even number of alternating (up, down) valence spin-orbitals.")
            n_orb_spatial = n_val_orb // 2
            if (n_occ + int(sz_twice)) % 2 != 0:
                raise ValueError(f"Incompatible n_particles={n_occ} and sz_twice={sz_twice}.")
            n_up = (n_occ + int(sz_twice)) // 2
            n_dn = n_occ - n_up
            if n_up < 0 or n_dn < 0 or n_up > n_orb_spatial or n_dn > n_orb_spatial:
                val_arr = np.zeros(0, dtype=np.uint64)
            else:
                up_masks = [sum(1 << (2 * k) for k in comb) for comb in combinations(range(n_orb_spatial), n_up)]
                dn_masks = [sum(1 << (2 * k + 1) for k in comb) for comb in combinations(range(n_orb_spatial), n_dn)]
                up_arr = np.asarray(up_masks, dtype=np.uint64)
                dn_arr = np.asarray(dn_masks, dtype=np.uint64)
                val_arr = (up_arr[:, None] | dn_arr[None, :]).ravel()

        if n_c_orb > 0:
            core_masks = []
            for comb in combinations(range(n_c_orb), n_c_occ):
                m = 0
                for bit in comb:
                    m |= 1 << (n_val_orb + bit)
                core_masks.append(m)
            core_arr = np.asarray(core_masks, dtype=np.uint64)
            arr = (core_arr[:, None] | val_arr[None, :]).ravel()
        else:
            arr = val_arr

        arr.sort()
        self.bitstrings = arr

    @property
    def dim(self) -> int:
        return int(len(self.bitstrings))

    @property
    def memory_bytes(self) -> int:
        return int(self.bitstrings.nbytes)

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

    Stores ONLY a 1D diagonal vector of size `(dim,)` and nonzero microscopic operator tuples;
    never materializes an `(dim, dim)` dense matrix.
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
        if check_sz_symmetry and basis.sz_twice is not None:
            validate_conserved_symmetries(self.h1, basis.sz_twice)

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

    def _apply_offdiag_1b(self, v: np.ndarray, out: np.ndarray) -> None:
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
            out[dst_idx] += sgn * v[src_idx]

    def _apply_offdiag_2b(self, v: np.ndarray, out: np.ndarray) -> None:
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
                out[dst_idx] += sgn * v[s_loc]

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=np.complex128).ravel()
        out = self.diag_e * v
        if self.one_body_offdiag:
            self._apply_offdiag_1b(v, out)
        if self.two_body_offdiag:
            self._apply_offdiag_2b(v, out)
        return out

    def _matmat(self, X: np.ndarray) -> np.ndarray:
        mat = np.asarray(X, dtype=np.complex128)
        out = self.diag_e[:, None] * mat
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
                src_idx, dst_idx = src_idx[found], dst_idx[found]
                sgn = (s1[found] * s2[found]) * val
            else:
                sgn = (s1 * s2) * val
            out[dst_idx] += sgn[:, None] * mat[src_idx]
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
                s_loc, m2_loc, s12_loc = src_idx[free], m2[free], s12[free]
                s3 = _parity_below(m2_loc, b)
                m3 = m2_loc | ub
                s4 = _parity_below(m3, a)
                m4 = m3 | ua
                found, dst_idx = self.basis.index_of(m4)
                if not np.all(found):
                    s_loc, dst_idx = s_loc[found], dst_idx[found]
                    sgn = (s12_loc[found] * s3[found] * s4[found]) * val
                else:
                    sgn = (s12_loc * s3 * s4) * val
                out[dst_idx] += sgn[:, None] * mat[s_loc]
        return out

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


def _lanczos_tridiagonal(
    op: LinearOperator,
    v0: np.ndarray,
    max_steps: int,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Reorthogonalized Hermitian Lanczos generating orthonormal basis `Q_m` and tridiagonal `(alpha, beta)`."""
    n = op.shape[0]
    norm0 = float(np.linalg.norm(v0))
    if norm0 <= 1e-15 or n == 0:
        return np.zeros((n, 0), dtype=np.complex128), np.zeros(0), np.zeros(0), 0.0

    steps = min(int(max_steps), n)
    q_cols: list[np.ndarray] = [np.asarray(v0, dtype=np.complex128) / norm0]
    alphas: list[float] = []
    betas: list[float] = []

    for j in range(steps):
        w = np.asarray(op.matvec(q_cols[j]), dtype=np.complex128)
        alpha = float(np.real(np.vdot(q_cols[j], w)))
        alphas.append(alpha)
        if j > 0:
            w = w - betas[-1] * q_cols[j - 1]
        w = w - alpha * q_cols[j]
        # Modified Gram-Schmidt twice for numerical orthogonality against Krylov drift
        if q_cols:
            q_mat = np.column_stack(q_cols)
            w = w - q_mat @ (q_mat.conj().T @ w)
            w = w - q_mat @ (q_mat.conj().T @ w)
        beta = float(np.linalg.norm(w))
        if beta <= float(tol) or j == steps - 1:
            break
        betas.append(beta)
        q_cols.append(w / beta)

    return (
        np.column_stack(q_cols),
        np.asarray(alphas, dtype=np.float64),
        np.asarray(betas, dtype=np.float64),
        norm0,
    )


def _solve_tridiagonal(alpha: np.ndarray, beta: np.ndarray, shift: complex) -> np.ndarray:
    """Solve `(shift * I - T_m) y = e_1` stably via dense m x m tridiagonal solve (`m <= ~100`)."""
    m = len(alpha)
    if m == 0:
        return np.zeros(0, dtype=np.complex128)
    mat = np.diag(shift - alpha.astype(np.complex128))
    if m > 1:
        off = -beta[: m - 1].astype(np.complex128)
        mat += np.diag(off, 1) + np.diag(off, -1)
    rhs = np.zeros(m, dtype=np.complex128)
    rhs[0] = 1.0
    return np.linalg.solve(mat, rhs)


def _lowest_eigenenergy(op: LinearOperator) -> float:
    n = op.shape[0]
    if n <= 16:
        mat = op.matmat(np.eye(n, dtype=np.complex128))
        return float(np.min(np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))))
    vals, _ = eigsh(op, k=1, which="SA", tol=1e-9, maxiter=max(1000, 10 * n))
    return float(np.min(np.real(vals)))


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
    from mattercu.quantum.cluster_multiplet import slater_2p3d_4index_tensors, slater_3d_4index_tensor

    g_dd = slater_3d_4index_tensor(F0_dd, F2_dd, F4_dd)
    n_d_so = 2 * n_d_orb
    pairs = [(i, j) for i in range(n_d_so) for j in range(i + 1, n_d_so)]
    terms: list[tuple[int, int, int, int, complex]] = []
    for i, j in pairs:
        mi, si = divmod(i, 2)
        mj, sj = divmod(j, 2)
        for a, b in pairs:
            ma, sa = divmod(a, 2)
            mb, sb = divmod(b, 2)
            val = 0.0j
            if sa == si and sb == sj:
                val += g_dd[ma, mb, mi, mj]
            if sa == sj and sb == si:
                val -= g_dd[ma, mb, mj, mi]
            if abs(val) > 1e-14:
                terms.append((d_offset + i, d_offset + j, d_offset + a, d_offset + b, complex(val)))

    if include_pd:
        g_dir, g_exc = slater_2p3d_4index_tensors(F0_dp, F2_dp, G1_dp, G3_dp)
        for d in range(n_d_so):
            md_c, sd_c = divmod(d, 2)
            for p in range(6):
                mp_c, sp_c = divmod(p, 2)
                for dp in range(n_d_so):
                    md_r, sd_r = divmod(dp, 2)
                    for pp in range(6):
                        mp_r, sp_r = divmod(pp, 2)
                        val = 0.0j
                        if sd_r == sd_c and sp_r == sp_c:
                            val += g_dir[md_r, mp_r, md_c, mp_c]
                        if sd_r == sp_c and sp_r == sd_c:
                            val -= g_exc[md_r, mp_r, mp_c, md_c]
                        if abs(val) > 1e-14:
                            terms.append((d_offset + d, p_offset + p, d_offset + dp, p_offset + pp, complex(val)))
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
    ) -> None:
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

        budget = self.estimate_memory_budget(self.max_memory_mb)
        if budget.exceeds_budget:
            raise MemoryBudgetExceededError(
                f"MatrixFreeKrylovRIXSSolver estimated memory {budget.estimated_memory_mb:.2f} MB "
                f"exceeds cap {self.max_memory_mb:.2f} MB (dim_init={self.dim_init}, dim_inter={self.dim_inter})."
            )

        if initial_eigensystem is not None:
            e_raw = np.asarray(initial_eigensystem[0], dtype=np.float64)
            v_raw = np.asarray(initial_eigensystem[1], dtype=np.complex128)
            order = np.argsort(e_raw)
            self._e0_init_raw = float(e_raw[order[0]]) if e_init_ground is None else float(e_init_ground)
            self.evals_init_ev = e_raw[order] - self._e0_init_raw
            self.evecs_init = v_raw[:, order]
        else:
            k_init = min(max(int(n_init_states), 1), self.dim_init)
            if self.dim_init <= 16 or k_init >= self.dim_init - 1:
                h_dense = self._h_init.matmat(np.eye(self.dim_init, dtype=np.complex128))
                e_raw, v_raw = np.linalg.eigh(0.5 * (h_dense + h_dense.conj().T))
                e_raw = np.real(e_raw[:k_init])
                v_raw = v_raw[:, :k_init]
            else:
                e_raw, v_raw = eigsh(
                    self._h_init, k=k_init, which="SA", tol=1e-10, maxiter=max(1500, 15 * self.dim_init)
                )
                order = np.argsort(np.real(e_raw))
                e_raw = np.real(e_raw[order])
                v_raw = v_raw[:, order]
            self._e0_init_raw = float(e_raw[0]) if e_init_ground is None else float(e_init_ground)
            self.evals_init_ev = np.asarray(e_raw - self._e0_init_raw, dtype=np.float64)
            self.evecs_init = np.asarray(v_raw, dtype=np.complex128)

        # Eigenproblem residual tracking on retained initial eigenstates
        self._max_eigen_residual = 0.0
        for idx in range(self.evecs_init.shape[1]):
            psi = self.evecs_init[:, idx]
            e_abs = self._e0_init_raw + self.evals_init_ev[idx]
            res = float(np.linalg.norm(self._h_init.matvec(psi) - e_abs * psi))
            self._max_eigen_residual = max(self._max_eigen_residual, res)

        self._e0_inter_raw = _lowest_eigenenergy(self._h_inter) if e_inter_ground is None else float(e_inter_ground)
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
    ) -> MatrixFreeKrylovRIXSSolver:
        """Build a native bitstring Fock solver strictly from 1-/2-body tensors without dense matrices."""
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
        h_i = MatrixFreeFockHamiltonian(b_init, h1_init, u2_terms_init, max_memory_mb=max_memory_mb)
        h_n = MatrixFreeFockHamiltonian(b_inter, h1_inter, u2_terms_inter, max_memory_mb=max_memory_mb)
        dip = MatrixFreeDipoleAction(b_init, b_inter, dipole_1body)
        return cls(
            h_i,
            h_n,
            dip,
            edge_energy_ev=edge_energy_ev,
            gamma_ev=gamma_ev,
            max_krylov_steps=max_krylov_steps,
            max_memory_mb=max_memory_mb,
            n_init_states=n_init_states,
            materialized_dense_hamiltonian=False,
        )

    @classmethod
    def from_cluster_model(
        cls,
        cluster: Any,
        *,
        max_krylov_steps: int = 64,
        max_memory_mb: float = 2048.0,
    ) -> MatrixFreeKrylovRIXSSolver:
        """Wrap an existing cluster's sparse CSR operators in the 2-step matrix-free Krylov engine."""
        h_n_dense = np.asarray(cluster._H_inter, dtype=np.complex128)
        e_n0 = float(np.min(np.linalg.eigvalsh(0.5 * (h_n_dense + h_n_dense.conj().T))))
        e_i0 = float(np.min(np.linalg.eigvalsh(0.5 * (cluster._H_init + cluster._H_init.conj().T))))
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
            materialized_dense_hamiltonian=False,
        )

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        dim_max = max(self.dim_init, self.dim_inter, 1)
        # Bitstrings/CSR overhead + max_krylov_steps complex128 Krylov vectors
        krylov_bytes = self.max_krylov_steps * dim_max * 16
        basis_bytes = self.dim_init * 24 + self.dim_inter * 24
        est_mb = float((krylov_bytes + basis_bytes) / (1024.0 ** 2))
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

    def solver_diagnostics(self) -> SolverDiagnostics:
        notes: list[str] = []
        if self._last_krylov_steps >= self.max_krylov_steps and self.dim_inter > self.max_krylov_steps:
            notes.append(f"krylov_capped_at_{self.max_krylov_steps}_for_dim_{self.dim_inter}")
        return SolverDiagnostics(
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
        # Note: if not all initial states were retained, degenerate low manifold dominates low-T physics
        w = np.exp(-np.clip(self.evals_init_ev * beta, 0.0, 500.0))
        return w / np.sum(w)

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
            v0 = self._dipole.apply(eps_in, self.evecs_init[:, idx])
            q_mat, alpha, beta, norm0 = _lanczos_tridiagonal(self._h_inter, v0, self.max_krylov_steps)
            if q_mat.shape[1] == 0:
                continue
            self._last_krylov_steps = max(self._last_krylov_steps, int(q_mat.shape[1]))
            e_i = float(self.evals_init_ev[idx])
            for k, om in enumerate(om_arr):
                shift = complex(float(om) + e_i - self._e_inter_shift, self.gamma_ev)
                y = _solve_tridiagonal(alpha, beta, shift)
                g_diag = (norm0 ** 2) * y[0]
                xas[k] -= float(weights[idx]) * float(np.imag(g_diag)) / np.pi
        return np.maximum(xas, 0.0)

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

        max_steps_used = 0
        max_res = 0.0

        for idx in active:
            v0 = self._dipole.apply(eps_in, self.evecs_init[:, idx])
            q_inter, a_inter, b_inter, norm0 = _lanczos_tridiagonal(
                self._h_inter, v0, self.max_krylov_steps
            )
            if q_inter.shape[1] == 0:
                continue
            max_steps_used = max(max_steps_used, int(q_inter.shape[1]))
            e_i = float(self.evals_init_ev[idx])

            for k, om in enumerate(om_arr):
                shift_inter = complex(float(om) - self._e_inter_shift + e_i, self.gamma_ev)
                y = _solve_tridiagonal(a_inter, b_inter, shift_inter)
                phi = q_inter @ (norm0 * y)

                # Track resolvent residual on actual intermediate Krylov solution
                res_vec = shift_inter * phi - self._h_inter.matvec(phi) - v0
                max_res = max(max_res, float(np.linalg.norm(res_vec)) / max(norm0, 1e-18))

                for eout in eout_list:
                    chi = self._dipole.apply_adjoint(eout, phi)
                    if v_excl is not None and (not exclude_pp_only or idx < excl):
                        chi = chi - v_excl @ (v_excl.conj().T @ chi)
                    q_fin, a_fin, b_fin, chi_norm = _lanczos_tridiagonal(
                        self._h_init, chi, self.max_krylov_steps
                    )
                    if q_fin.shape[1] == 0:
                        continue
                    max_steps_used = max(max_steps_used, int(q_fin.shape[1]))
                    a_fin_rel = a_fin - self._e0_init_raw
                    if len(a_fin_rel) == 1:
                        evals_f = a_fin_rel
                        w_all = np.array([chi_norm ** 2], dtype=np.float64)
                    else:
                        evals_f, evecs_f = eigh_tridiagonal(a_fin_rel, b_fin[: len(a_fin_rel) - 1])
                        w_all = (chi_norm ** 2) * (np.abs(evecs_f[0]) ** 2)
                    if energy_cutoff_ev is not None:
                        keep = evals_f <= float(energy_cutoff_ev)
                        evals_f = evals_f[keep]
                        w_all = w_all[keep]
                    if len(evals_f) > 0:
                        de_f = evals_f - e_i
                        prof = loss_profiles(el_arr, de_f, intrinsic_fwhm_ev, bin_integrals=bin_integrals)
                        intensity[k] += float(weights[idx] * pol_weight) * (prof @ w_all)

        self._last_krylov_steps = max_steps_used
        self._last_resolvent_residual = max_res
        return np.maximum(intensity, 0.0)
