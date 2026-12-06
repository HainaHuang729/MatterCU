"""2D lattice Hubbard kinetic builder and Loh-Bai UDT / block-2N imaginary-time stabilization."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.linalg import qr

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def build_2d_hubbard_kinetic(
    lx: int,
    ly: int,
    *,
    t: float = 1.0,
    boundary: Literal["pbc", "obc"] = "pbc",
    double_bond_convention: Literal["pbc_unique_edges", "pbc_standard_kspace", "obc"] = "pbc_standard_kspace",
) -> tuple[np.ndarray, tuple[int, ...], list[tuple[int, int, float]]]:
    """Build single-particle hopping matrix K_{ij}, bipartite parity, and undirected bond list.

    Explicitly separates:
    - `pbc_standard_kspace`: on L=2 periodic axis, summing +1/-1 neighbor displacements yields -2t hopping
      (matching -2t(cos kx + cos ky) Fourier convention).
    - `pbc_unique_edges`: deduplicates undirected bonds when L=2 so (0, 1) has hopping -t (matching ExactFermionCluster).
    """
    nx, ny = int(lx), int(ly)
    n_sites = nx * ny
    k_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    parity = tuple((x + y) % 2 for x in range(nx) for y in range(ny))
    bonds: list[tuple[int, int, float]] = []
    seen_edges: set[tuple[int, int]] = set()

    def idx(x: int, y: int) -> int:
        return x * ny + y

    use_pbc = boundary == "pbc" and double_bond_convention != "obc"
    for x in range(nx):
        for y in range(ny):
            i = idx(x, y)
            neighbors: list[tuple[int, int]] = []
            if x + 1 < nx or (use_pbc and nx > 1):
                neighbors.append(((x + 1) % nx, y))
            if y + 1 < ny or (use_pbc and ny > 1):
                neighbors.append((x, (y + 1) % ny))
            for xn, yn in neighbors:
                j = idx(xn, yn)
                if i == j:
                    continue
                edge = (min(i, j), max(i, j))
                if double_bond_convention == "pbc_unique_edges" and edge in seen_edges:
                    continue
                seen_edges.add(edge)
                k_mat[i, j] -= float(t)
                k_mat[j, i] -= float(t)
                bonds.append((i, j, float(t)))
    return k_mat, parity, bonds


def udt_decompose(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute column-pivoted QR UDT factorization `mat = u @ diag(d) @ t_mat`."""
    m = np.asarray(mat, dtype=np.float64)
    n = m.shape[0]
    q, r, piv = qr(m, mode="economic", pivoting=True)
    diag = np.diag(r).copy()
    d = np.abs(diag)
    d_safe = np.where(d > 1e-300, d, 1.0)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    t_perm = (signs / d_safe)[:, None] * r
    t_mat = np.empty((n, n), dtype=np.float64)
    t_mat[:, piv] = t_perm
    u = q * signs[None, :]
    return u, d, t_mat


def udt_multiply_left(
    b_mat: np.ndarray, u: np.ndarray, d: np.ndarray, t_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute stabilized product `(b_mat @ u @ diag(d)) @ t_mat` -> `(u_new, d_new, t_new)`."""
    scaled = (np.asarray(b_mat, dtype=np.float64) @ u) * d[None, :]
    u_new, d_new, t_mid = udt_decompose(scaled)
    t_new = t_mid @ t_mat
    return u_new, d_new, t_new


def stable_green_and_logdet(
    u_a: np.ndarray,
    d_a: np.ndarray,
    t_a: np.ndarray,
    u_r: np.ndarray,
    d_r: np.ndarray,
    t_r: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute `(I + (u_a d_a t_a)(t_r^T d_r u_r^T))^{-1}`, `log|det|`, and `sign(det)` stably via Loh split."""
    d_a_hi = np.maximum(d_a, 1.0)
    d_a_lo = np.minimum(d_a, 1.0)
    d_r_hi = np.maximum(d_r, 1.0)
    d_r_lo = np.minimum(d_r, 1.0)

    inv_da_hi = 1.0 / d_a_hi
    inv_dr_hi = 1.0 / d_r_hi

    m_left = inv_da_hi[:, None] * (u_a.T @ u_r) * inv_dr_hi[None, :]
    m_right = d_a_lo[:, None] * (t_a @ t_r.T) * d_r_lo[None, :]
    m_mat = m_left + m_right

    sign_m, logabsdet_m = np.linalg.slogdet(m_mat)
    sign_ua, _ = np.linalg.slogdet(u_a)
    sign_ur, _ = np.linalg.slogdet(u_r)
    total_sign = float(sign_ua * sign_ur * sign_m)
    total_logdet = float(np.sum(np.log(d_a_hi)) + np.sum(np.log(d_r_hi)) + logabsdet_m)

    m_inv = np.linalg.inv(m_mat)
    g_mat = (u_r * inv_dr_hi[None, :]) @ m_inv @ (inv_da_hi[:, None] * u_a.T)
    return g_mat, total_logdet, total_sign


def stable_green_from_single_udt(
    u: np.ndarray, d: np.ndarray, t_mat: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Compute `(I + u diag(d) t_mat)^{-1}` stably by splitting against identity `I`."""
    n = u.shape[0]
    eye = np.eye(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    return stable_green_and_logdet(u, d, t_mat, eye, ones, eye)


def stable_unequal_time_green(
    u_f: np.ndarray,
    d_f: np.ndarray,
    t_f: np.ndarray,
    u_q: np.ndarray,
    d_q: np.ndarray,
    t_q: np.ndarray,
) -> np.ndarray:
    """Compute unequal-time Green's function `G(tau, 0) = (F^{-1} + Q)^{-1}` stably via 2N x 2N block preconditioning.

    Here `F = B_l...B_1 = u_f @ diag(d_f) @ t_f` and `Q^T = (B_L...B_{l+1})^T = u_q @ diag(d_q) @ t_q`
    so `Q = t_q.T @ diag(d_q) @ u_q.T`.
    """
    n = u_f.shape[0]
    with threadpool_limits(limits=1):
        d_f_hi = np.maximum(d_f, 1.0)
        d_f_lo = np.minimum(d_f, 1.0)
        d_q_hi = np.maximum(d_q, 1.0)
        d_q_lo = np.minimum(d_q, 1.0)

        inv_df_hi = 1.0 / d_f_hi
        inv_dq_hi = 1.0 / d_q_hi

        # T_q has column-permuted QR factors (well-conditioned, not strictly triangular)
        t_q_inv_t = np.linalg.solve(t_q.T, np.eye(n, dtype=np.float64))

        m2 = np.zeros((2 * n, 2 * n), dtype=np.float64)
        m2[:n, :n] = inv_df_hi[:, None] * u_f.T
        m2[:n, n:] = -d_f_lo[:, None] * t_f
        m2[n:, :n] = d_q_lo[:, None] * u_q.T
        m2[n:, n:] = inv_dq_hi[:, None] * t_q_inv_t

        rhs = np.zeros((2 * n, n), dtype=np.float64)
        rhs[n:, :] = inv_dq_hi[:, None] * t_q_inv_t
        sol = np.linalg.solve(m2, rhs)
    return sol[:n, :]


def compute_exact_free_fermion_green(k_mat: np.ndarray, *, mu: float, beta: float) -> np.ndarray:
    """Exact non-interacting (U=0) equal-time Green's function `(I + exp(-beta * (K - mu I)))^{-1}`."""
    n = k_mat.shape[0]
    h0 = np.asarray(k_mat, dtype=np.float64) - float(mu) * np.eye(n, dtype=np.float64)
    with threadpool_limits(limits=1):
        evals, evecs = np.linalg.eigh(0.5 * (h0 + h0.T))
    # G_eig = 1 / (1 + exp(-beta * e)) = exp(beta*e) / (1 + exp(beta*e)) = 1 - fermi(e)
    x = np.clip(-float(beta) * evals, -500.0, 500.0)
    g_eig = 1.0 / (1.0 + np.exp(x))
    return (evecs * g_eig[None, :]) @ evecs.T


def compute_exact_free_fermion_unequal_green(
    k_mat: np.ndarray, *, mu: float, beta: float, tau: float
) -> np.ndarray:
    """Exact U=0 unequal-time Green's function `exp(-tau H0) / (I + exp(-beta H0))` for `0 <= tau <= beta`."""
    n = k_mat.shape[0]
    h0 = np.asarray(k_mat, dtype=np.float64) - float(mu) * np.eye(n, dtype=np.float64)
    with threadpool_limits(limits=1):
        evals, evecs = np.linalg.eigh(0.5 * (h0 + h0.T))
    # Stable for both e > 0 and e < 0:
    # exp(-tau*e) / (1 + exp(-beta*e))
    vals = np.empty_like(evals)
    for i, e in enumerate(evals):
        if e >= 0.0:
            vals[i] = math.exp(-float(tau) * e) / (1.0 + math.exp(-float(beta) * e))
        else:
            vals[i] = math.exp((float(beta) - float(tau)) * e) / (1.0 + math.exp(float(beta) * e))
    return (evecs * vals[None, :]) @ evecs.T
