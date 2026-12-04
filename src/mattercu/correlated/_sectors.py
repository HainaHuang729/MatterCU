"""Spin-conserving impurity sectors, ordered as all up modes followed by all down modes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from mattercu.hamiltonian.hubbard import _hop_sign, _sector_basis


@lru_cache(maxsize=128)
def _spin_states(n_modes, n_particles):
    return _sector_basis(n_modes, n_particles)[0]


@lru_cache(maxsize=256)
def sector_basis(n_modes, up, down):
    hi = np.array(_spin_states(n_modes, up))
    lo = np.array(_spin_states(n_modes, down))
    masks = (hi[:, None] | (lo << n_modes)).ravel()
    bits = np.arange(n_modes)
    occ_up = ((masks[:, None] >> bits) & 1).astype(np.int8)
    occ_down = ((masks[:, None] >> (bits + n_modes)) & 1).astype(np.int8)
    return masks, {int(s): i for i, s in enumerate(masks)}, occ_up, occ_down


@lru_cache(maxsize=4096)
def _transfer(n_modes, up, down, a, b):
    """Indices and signs for c†_a c_b summed over the two independent spin blocks."""
    masks, index, _, _ = sector_basis(n_modes, up, down)
    rows, cols, signs = [], [], []
    for shift in (0, n_modes):
        dest, src = a + shift, b + shift
        cols_spin = np.flatnonzero(((masks >> src) & 1) & ~((masks >> dest) & 1))
        cols.extend(cols_spin)
        for col in cols_spin:
            state = int(masks[col])
            rows.append(index[state ^ (1 << src) ^ (1 << dest)])
            signs.append(_hop_sign(state, dest, src))
    return np.array(rows, dtype=int), np.array(cols, dtype=int), np.array(signs)


def hamiltonian(model, up, down):
    h = model.one_body_matrix
    n_modes = len(h)
    masks, index, occ_up, occ_down = sector_basis(n_modes, up, down)
    dim = len(masks)
    diagonal = (occ_up + occ_down) @ h.diagonal().real
    double = occ_up[:, : model.n_imp] * occ_down[:, : model.n_imp]
    diagonal += model.u_ev * double.sum(axis=1)
    rows, cols, entries = [], [], []
    if model.single_site_kanamori:
        u, j = model.u_ev, model.j_ev
        parallel = occ_up[:, 0] * occ_up[:, 1] + occ_down[:, 0] * occ_down[:, 1]
        opposite = occ_up[:, 0] * occ_down[:, 1] + occ_down[:, 0] * occ_up[:, 1]
        diagonal += (u - 3 * j) * parallel + (u - 2 * j) * opposite
        if j:
            # J (T_up + T_up†)(T_down + T_down†), T = c†_0 c_1.
            # The two cross terms exchange spins and the other two transfer a pair.
            source = np.flatnonzero(((masks & 3) == 2) & (occ_down[:, 0] != occ_down[:, 1]))
            flip = 3 | (3 << n_modes)
            rows.append(np.array([index[int(masks[k]) ^ flip] for k in source], dtype=int))
            cols.append(source)
            entries.append(np.full(len(source), j))
    for a, b in zip(*np.nonzero(np.triu(h, 1))):
        row, col, sign = _transfer(n_modes, up, down, int(a), int(b))
        rows.append(row)
        cols.append(col)
        entries.append(sign * h[a, b])
    if dim <= 512:
        matrix = np.diag(diagonal).astype(h.dtype)
        for r, c, v in zip(rows, cols, entries):
            matrix[r, c] += v
            matrix[c, r] += v.conj()
        return matrix
    ids = np.arange(dim)
    r = np.concatenate([ids, *rows, *cols])
    c = np.concatenate([ids, *cols, *rows])
    v = np.concatenate([diagonal, *entries, *(a.conj() for a in entries)])
    return sparse.csr_matrix((v, (r, c)), shape=(dim, dim))


@lru_cache(maxsize=2048)
def electron_transition(n_modes, up, down, orbital, direction):
    """Map source basis rows to the adjacent sector for a spin-up electron."""
    masks = sector_basis(n_modes, up, down)[0]
    target_index = sector_basis(n_modes, up + direction, down)[1]
    bit = 1 << orbital
    cols = np.flatnonzero((masks & bit != 0) == (direction == -1))
    rows = np.array([target_index[int(s) ^ bit] for s in masks[cols]], dtype=int)
    sign = np.array([1 - 2 * ((int(s) & (bit - 1)).bit_count() % 2) for s in masks[cols]])
    return rows, cols, sign


@dataclass
class Sector:
    energies: np.ndarray
    vectors: np.ndarray
    sparse_h: sparse.csr_matrix | None = None


def diagonalize(matrix, thermal_window):
    if matrix.shape == (1, 1):
        return Sector(matrix.diagonal().real, np.ones((1, 1)))
    if not sparse.issparse(matrix):
        return Sector(*eigh(matrix, driver="evd", overwrite_a=True, check_finite=False))
    # All states inside the Boltzmann window enter the trace. The full sparse
    # operator is retained for intermediate states in the addition/removal resolvents.
    dim = matrix.shape[0]
    k = 8
    while k < dim - 1:
        e, v = eigsh(matrix, k=k, which="SA", tol=1e-13)
        order = np.argsort(e)
        e, v = e[order], v[:, order]
        if e[-1] > e[0] + thermal_window:
            return Sector(e, v, matrix)
        k *= 2
    return Sector(*eigh(matrix.toarray(), driver="evd", check_finite=False))
