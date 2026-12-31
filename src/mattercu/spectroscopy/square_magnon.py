"""Spin-1/2 Néel magnons in one square layer, in structural r.l.u. and meV.

Katanin & Kampf, Phys. Rev. B 66, 100403(R) (2002), Eqs. (5)-(12).
The Hubbard parametrization uses Wang et al., arXiv:2311.16553, Eq. (1).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from mattercu.spectroscopy.lswt import UnstableMagneticStateError


@dataclass(frozen=True)
class SquareMagnons:
    omega0_mev: np.ndarray
    bare_mev: np.ndarray
    z_q: np.ndarray
    exchange_mev: tuple[float, float, float, float]  # J, J', J'', plaquette
    effective_mev: tuple[float, float, float]  # quadratic J1, J2, J3
    iterations: int


def _harmonics(x, y):
    return (x + y) / 2, x * y, x**2 + y**2 - 1


@lru_cache(maxsize=4)
def _mesh(size):
    # Midpoints avoid the two integrable Goldstone singularities.
    if not isinstance(size, int) or not 8 <= size <= 1024:
        raise ValueError("mesh must be an integer from 8 to 1024")
    x = np.cos(np.pi * (np.arange(size) + 0.5) / size)
    return _harmonics(x[:, None], x)


def _bands(harmonics, effective):
    j1, j2, j3 = effective
    v1, v2, v3 = harmonics
    if j1 <= 0 or j3 < 0 or j1 <= 2 * j2 + 4 * j3:
        raise UnstableMagneticStateError("Require a stable Néel state with nonnegative J3.")
    a = j1 - j2 * (1 - v2) - j3 * (1 - v3)
    b = j1 * v1
    # The common coefficient j1 enforces A(0) = B(0), including ring exchange.
    return a, b, np.sqrt(np.maximum((a - b) * (a + b), 0))


def _dress(exchange, bare, mesh, max_iter):
    j1, j2, j3, ring = exchange
    v1, v2, v3 = grid = _mesh(mesh)
    current = bare
    for iteration in range(1, max_iter + 1):
        a, b, e = _bands(grid, current)
        occupation = a / (2 * e)
        n = occupation.mean() - 0.5
        m = -(b * v1 / (2 * e)).mean()
        p = (occupation * v2).mean()
        s = (occupation * v3).mean()
        g1, g2, g3 = 1 - 2 * np.array([n + m, n - p, n - s])
        # Two plaquettes per edge, one per diagonal. S^2 = 1/4.
        r1 = 1 - 2 * (3 * n + 5 * m + 2 * p)
        r2 = 1 - 2 * (3 * n + 4 * m + p)
        update = np.array([j1 * g1 - ring * r1 / 2, j2 * g2 - ring * r2 / 4, j3 * g3])
        if np.max(np.abs(update - current)) <= 1e-10 * j1:
            if n >= 0.5:
                raise UnstableMagneticStateError("Nonpositive ordered moment.")
            return update, iteration
        current = (current + update) / 2
    raise RuntimeError("Square-lattice spin-wave iteration failed to converge.")


def square_magnons(
    q_rlu, j1_mev, j2_mev=0.0, j3_mev=0.0, ring_mev=0.0, *, zc=None, mesh=64, max_iter=100
) -> SquareMagnons:
    """Return zero-temperature spin waves at an (N, 2) array of (h, k).

    With zc=None solve the self-consistency equations. A positive constant
    instead scales the bare bands. z_q at a Goldstone point is the velocity
    ratio. The implementation covers J3 >= 0 and AF nearest-neighbor J.
    """
    q = np.asarray(q_rlu, dtype=float)
    exchange = (j1_mev, j2_mev, j3_mev, ring_mev)
    if q.ndim != 2 or q.shape[1] != 2 or not q.size or not np.isfinite(q).all():
        raise ValueError("q_rlu must contain finite (h, k) pairs")
    if not np.isfinite(exchange).all() or j1_mev <= 0 or j3_mev < 0:
        raise ValueError("Expected finite exchanges, J1 > 0 and J3 >= 0")
    bare = np.array([j1_mev - ring_mev / 2, j2_mev - ring_mev / 4, j3_mev])
    harmonics = _harmonics(*np.cos(2 * np.pi * q.T))
    energy = 2 * _bands(harmonics, bare)[2]
    if zc is None:
        effective, steps = _dress(exchange, bare, mesh, max_iter)
    else:
        if not np.isfinite(zc) or zc <= 0:
            raise ValueError("zc must be positive")
        effective, steps = zc * bare, 0
    omega = 2 * _bands(harmonics, effective)[2]

    def velocity_squared(j):
        return j[0] * (j[0] - 2 * j[1] - 4 * j[2])

    z = np.full_like(energy, np.sqrt(velocity_squared(effective) / velocity_squared(bare)))
    np.divide(omega, energy, out=z, where=energy > 0)
    return SquareMagnons(omega, energy, z, exchange, tuple(effective), steps)


def hubbard_magnons(q_rlu, t_mev, u_over_t, *, tp_over_t=-0.4, tpp_over_t=0.2, mesh=64) -> SquareMagnons:
    """Half-filled Hubbard approximation with self-consistent magnon dressing.

    Includes t^4/U^3 and the leading t'^2/U and t''^2/U contributions.
    Mixed fourth-order hopping processes are omitted. Hopping signs cannot
    be inferred at this order.
    """
    if not np.isfinite([t_mev, u_over_t, tp_over_t, tpp_over_t]).all() or min(t_mev, u_over_t) <= 0:
        raise ValueError("Require positive t and U/t and finite hopping ratios.")
    scale = 4 * t_mev / u_over_t
    fourth = scale / u_over_t**2
    return square_magnons(
        q_rlu,
        scale - 6 * fourth,
        scale * tp_over_t**2 + fourth,
        scale * tpp_over_t**2 + fourth,
        20 * fourth,
        mesh=mesh,
    )
