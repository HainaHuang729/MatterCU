"""Numba JIT-accelerated Monte Carlo and spin-field kernels (with graceful CPU fallback)."""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except (ImportError, AttributeError):  # pragma: no cover - optional dependency / ABI mismatch
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        def _wrap(fn):
            return fn
        return _wrap


@njit(cache=True, nogil=True)
def nb_metropolis_color_ising(
    spins_flat: np.ndarray,
    sites: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_J: np.ndarray,
    zeeman: np.ndarray,
    beta: float,
    rand_u: np.ndarray,
) -> int:
    """Compiled Ising Metropolis update for an independent color batch."""
    n_c = sites.shape[0]
    k_deg = nbr_idx.shape[1]
    accepted = 0
    for c in range(n_c):
        s_i = sites[c]
        bx = zeeman[c, 0]
        by = zeeman[c, 1]
        bz = zeeman[c, 2]
        for k in range(k_deg):
            j_i = nbr_idx[c, k]
            sx = spins_flat[j_i, 0]
            sy = spins_flat[j_i, 1]
            sz = spins_flat[j_i, 2]
            bx -= nbr_J[c, k, 0, 0] * sx + nbr_J[c, k, 0, 1] * sy + nbr_J[c, k, 0, 2] * sz
            by -= nbr_J[c, k, 1, 0] * sx + nbr_J[c, k, 1, 1] * sy + nbr_J[c, k, 1, 2] * sz
            bz -= nbr_J[c, k, 2, 0] * sx + nbr_J[c, k, 2, 1] * sy + nbr_J[c, k, 2, 2] * sz

        sox = spins_flat[s_i, 0]
        soy = spins_flat[s_i, 1]
        soz = spins_flat[s_i, 2]
        dE = 2.0 * (sox * bx + soy * by + soz * bz)
        if dE <= 0.0:
            spins_flat[s_i, 0] = -sox
            spins_flat[s_i, 1] = -soy
            spins_flat[s_i, 2] = -soz
            accepted += 1
        else:
            x = beta * dE
            if x < 700.0 and rand_u[c] < np.exp(-x):
                spins_flat[s_i, 0] = -sox
                spins_flat[s_i, 1] = -soy
                spins_flat[s_i, 2] = -soz
                accepted += 1
    return accepted


@njit(cache=True, nogil=True)
def nb_metropolis_color_heisenberg(
    spins_flat: np.ndarray,
    sites: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_J: np.ndarray,
    s_mag: np.ndarray,
    aniso: np.ndarray,
    zeeman: np.ndarray,
    has_aniso: bool,
    beta: float,
    cone_sigma: float,
    rand_norm: np.ndarray,
    rand_u: np.ndarray,
) -> int:
    """Compiled Heisenberg Metropolis update for an independent color batch."""
    n_c = sites.shape[0]
    k_deg = nbr_idx.shape[1]
    accepted = 0
    for c in range(n_c):
        s_i = sites[c]
        bx = zeeman[c, 0]
        by = zeeman[c, 1]
        bz = zeeman[c, 2]
        for k in range(k_deg):
            j_i = nbr_idx[c, k]
            sx = spins_flat[j_i, 0]
            sy = spins_flat[j_i, 1]
            sz = spins_flat[j_i, 2]
            bx -= nbr_J[c, k, 0, 0] * sx + nbr_J[c, k, 0, 1] * sy + nbr_J[c, k, 0, 2] * sz
            by -= nbr_J[c, k, 1, 0] * sx + nbr_J[c, k, 1, 1] * sy + nbr_J[c, k, 1, 2] * sz
            bz -= nbr_J[c, k, 2, 0] * sx + nbr_J[c, k, 2, 1] * sy + nbr_J[c, k, 2, 2] * sz

        sox = spins_flat[s_i, 0]
        soy = spins_flat[s_i, 1]
        soz = spins_flat[s_i, 2]
        sm = s_mag[c]
        scale = cone_sigma * sm
        px = sox + scale * rand_norm[c, 0]
        py = soy + scale * rand_norm[c, 1]
        pz = soz + scale * rand_norm[c, 2]
        norm = np.sqrt(px * px + py * py + pz * pz)
        if norm < 1e-14:
            norm = 1.0
        inv_n = sm / norm
        snx = px * inv_n
        sny = py * inv_n
        snz = pz * inv_n

        dE = -((snx - sox) * bx + (sny - soy) * by + (snz - soz) * bz)
        if has_aniso:
            e_new_a = (
                snx * (aniso[c, 0, 0] * snx + aniso[c, 0, 1] * sny + aniso[c, 0, 2] * snz)
                + sny * (aniso[c, 1, 0] * snx + aniso[c, 1, 1] * sny + aniso[c, 1, 2] * snz)
                + snz * (aniso[c, 2, 0] * snx + aniso[c, 2, 1] * sny + aniso[c, 2, 2] * snz)
            )
            e_old_a = (
                sox * (aniso[c, 0, 0] * sox + aniso[c, 0, 1] * soy + aniso[c, 0, 2] * soz)
                + soy * (aniso[c, 1, 0] * sox + aniso[c, 1, 1] * soy + aniso[c, 1, 2] * soz)
                + soz * (aniso[c, 2, 0] * sox + aniso[c, 2, 1] * soy + aniso[c, 2, 2] * soz)
            )
            dE += e_new_a - e_old_a

        if dE <= 0.0:
            spins_flat[s_i, 0] = snx
            spins_flat[s_i, 1] = sny
            spins_flat[s_i, 2] = snz
            accepted += 1
        else:
            x = beta * dE
            if x < 700.0 and rand_u[c] < np.exp(-x):
                spins_flat[s_i, 0] = snx
                spins_flat[s_i, 1] = sny
                spins_flat[s_i, 2] = snz
                accepted += 1
    return accepted


@njit(cache=True, nogil=True)
def nb_overrelax_color(
    spins_flat: np.ndarray,
    sites: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_J: np.ndarray,
    s_mag: np.ndarray,
    zeeman: np.ndarray,
) -> None:
    """Compiled microcanonical over-relaxation reflection for an independent color batch."""
    n_c = sites.shape[0]
    k_deg = nbr_idx.shape[1]
    for c in range(n_c):
        s_i = sites[c]
        bx = zeeman[c, 0]
        by = zeeman[c, 1]
        bz = zeeman[c, 2]
        for k in range(k_deg):
            j_i = nbr_idx[c, k]
            sx = spins_flat[j_i, 0]
            sy = spins_flat[j_i, 1]
            sz = spins_flat[j_i, 2]
            bx -= nbr_J[c, k, 0, 0] * sx + nbr_J[c, k, 0, 1] * sy + nbr_J[c, k, 0, 2] * sz
            by -= nbr_J[c, k, 1, 0] * sx + nbr_J[c, k, 1, 1] * sy + nbr_J[c, k, 1, 2] * sz
            bz -= nbr_J[c, k, 2, 0] * sx + nbr_J[c, k, 2, 1] * sy + nbr_J[c, k, 2, 2] * sz

        b_sq = bx * bx + by * by + bz * bz
        if b_sq > 1e-20:
            sox = spins_flat[s_i, 0]
            soy = spins_flat[s_i, 1]
            soz = spins_flat[s_i, 2]
            proj = (sox * bx + soy * by + soz * bz) / b_sq
            rx = 2.0 * proj * bx - sox
            ry = 2.0 * proj * by - soy
            rz = 2.0 * proj * bz - soz
            norm = np.sqrt(rx * rx + ry * ry + rz * rz)
            if norm > 1e-15:
                inv_n = s_mag[c] / norm
                spins_flat[s_i, 0] = rx * inv_n
                spins_flat[s_i, 1] = ry * inv_n
                spins_flat[s_i, 2] = rz * inv_n
