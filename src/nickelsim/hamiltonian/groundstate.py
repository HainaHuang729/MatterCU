"""Classical spin ground-state constructors and damped-LLG energy minimizer."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from nickelsim.constants import HBAR_MEV_PS
from nickelsim.hamiltonian.spin import SpinHamiltonian


def normalize_to_spin_lengths(spins: np.ndarray, spin_lengths: np.ndarray) -> np.ndarray:
    """Project vectors onto spheres of radii `spin_lengths` (shape `(N_sub,)`)."""
    norms = np.linalg.norm(spins, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-15, 1.0, norms)
    return (spins / norms) * spin_lengths[None, None, None, :, None]


def ferromagnetic_state(
    hamiltonian: SpinHamiltonian,
    supercell_size: tuple[int, int, int] = (1, 1, 1),
    axis: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Uniform ferromagnetic spin state aligned along `axis`."""
    lx, ly, lz = supercell_size
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    spins = np.zeros((lx, ly, lz, hamiltonian.n_sub, 3), dtype=np.float64)
    spins[..., :] = u[None, None, None, None, :] * hamiltonian.spins_mag[None, None, None, :, None]
    return spins


def neel_state(
    hamiltonian: SpinHamiltonian,
    supercell_size: tuple[int, int, int] = (1, 1, 1),
    axis: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Construct bipartite Neel AFM state using either cell-parity or sublattice z/in-plane alternation.

    - If `N_sub == 1`: alternates (-1)^(x + y + z) across supercell sites.
    - If `N_sub >= 2` (e.g. sqrt(2)xsqrt(2) cell, bilayer, trilayer): assigns sublattice signs
      via bipartite BFS over the k=0 bond graph so all AFM bonds are antiparallel.
    """
    lx, ly, lz = supercell_size
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    n_sub = hamiltonian.n_sub

    if n_sub == 1:
        ix = np.arange(lx)[:, None, None]
        iy = np.arange(ly)[None, :, None]
        iz = np.arange(lz)[None, None, :]
        signs = np.where((ix + iy + iz) % 2 == 0, 1.0, -1.0)
        spins = np.zeros((lx, ly, lz, 1, 3), dtype=np.float64)
        spins[..., 0, :] = signs[..., None] * hamiltonian.spins_mag[0] * u[None, None, None, :]
        return spins

    # Bipartite BFS on the sublattice graph weighted by trace(J)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_sub)]
    has_intra_sublattice_afm = False
    for b in hamiltonian.bonds:
        j_iso = float(np.trace(b.matrix)) / 3.0
        if abs(j_iso) > 1e-12:
            if b.sub_a == b.sub_b and j_iso > 0 and b.dR != (0, 0, 0):
                has_intra_sublattice_afm = True
            else:
                adj[b.sub_a].append((b.sub_b, j_iso))
                adj[b.sub_b].append((b.sub_a, j_iso))

    sub_signs = np.zeros(n_sub, dtype=np.float64)
    for start in range(n_sub):
        if sub_signs[start] != 0.0:
            continue
        sub_signs[start] = 1.0
        queue = [start]
        while queue:
            cur = queue.pop(0)
            for nxt, j_iso in adj[cur]:
                desired = -sub_signs[cur] if j_iso > 0 else sub_signs[cur]
                if sub_signs[nxt] == 0.0:
                    sub_signs[nxt] = desired
                    queue.append(nxt)

    sub_signs = np.where(sub_signs == 0.0, 1.0, sub_signs)
    spins = np.zeros((lx, ly, lz, n_sub, 3), dtype=np.float64)
    if has_intra_sublattice_afm and (lx > 1 or ly > 1):
        ix = np.arange(lx)[:, None, None]
        iy = np.arange(ly)[None, :, None]
        cell_signs = np.where((ix + iy) % 2 == 0, 1.0, -1.0)
        spins[..., :] = (
            cell_signs[..., None, None]
            * sub_signs[None, None, None, :, None]
            * hamiltonian.spins_mag[None, None, None, :, None]
            * u[None, None, None, None, :]
        )
    else:
        spins[..., :] = (
            sub_signs[None, None, None, :, None]
            * hamiltonian.spins_mag[None, None, None, :, None]
            * u[None, None, None, None, :]
        )
    return spins


def stripe_state(
    hamiltonian: SpinHamiltonian,
    q_stripe: tuple[float, float, float] = (0.5, 0.0, 0.0),
    supercell_size: tuple[int, int, int] = (2, 2, 1),
    axis: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Collinear stripe state modulated by cos(2*pi * q_stripe . R) across supercell cells."""
    lx, ly, lz = supercell_size
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ix = np.arange(lx)[:, None, None]
    iy = np.arange(ly)[None, :, None]
    iz = np.arange(lz)[None, None, :]
    phase = 2.0 * np.pi * (q_stripe[0] * ix + q_stripe[1] * iy + q_stripe[2] * iz)
    signs = np.where(np.cos(phase) >= 0.0, 1.0, -1.0)
    spins = np.zeros((lx, ly, lz, hamiltonian.n_sub, 3), dtype=np.float64)
    spins[..., :] = (
        signs[..., None, None]
        * hamiltonian.spins_mag[None, None, None, :, None]
        * u[None, None, None, None, :]
    )
    return spins


def random_spins(
    hamiltonian: SpinHamiltonian,
    supercell_size: tuple[int, int, int] = (4, 4, 1),
    seed: int = 42,
) -> np.ndarray:
    """Isotropic random spin configuration on spheres of radius `S_m`."""
    rng = np.random.default_rng(seed)
    lx, ly, lz = supercell_size
    vec = rng.normal(size=(lx, ly, lz, hamiltonian.n_sub, 3))
    return normalize_to_spin_lengths(vec, hamiltonian.spins_mag)


def relax_ground_state(
    hamiltonian: SpinHamiltonian,
    initial_spins: np.ndarray,
    max_steps: int = 5000,
    dt_ps: float = 0.002,
    torque_tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Minimize classical spin energy using Barzilai-Borwein Riemannian gradient descent on S^2.

    Falls back cleanly on small damped steps whenever energy increases, allowing rapid
    convergence even when exchange and weak anisotropy differ by orders of magnitude.
    Returns `(relaxed_spins, max_torque_meV)`.
    """
    spins = normalize_to_spin_lengths(np.asarray(initial_spins, dtype=np.float64), hamiltonian.spins_mag)
    s_mag = hamiltonian.spins_mag[None, None, None, :, None]
    # Tangent gradient of H on S^2: grad = -S x (S x B_eff) / S^2?
    # Note: dE/dt under dS/dt = -S x (S x B_eff) / S is -sum |S x B_eff|^2 / S <= 0,
    # so the descent direction on the unit sphere is g = +S x (S x B_eff) / S (Wait: check sign!).
    # Let's check: dH/dS = -B_eff. Tangent projection of -dH/dS = B_eff onto T_S S^2 is
    # B_perp = B_eff - (B_eff . S_hat) S_hat = -S_hat x (S_hat x B_eff) = -(1/S^2) S x (S x B_eff)!
    # Yes! So moving along +B_perp = -(1/S^2) S x (S x B_eff) decreases H!
    def _grad_perp(sp: np.ndarray) -> tuple[np.ndarray, float]:
        b_eff = hamiltonian.effective_field(sp)
        cross1 = np.cross(sp, b_eff)
        max_tq = float(np.max(np.linalg.norm(cross1, axis=-1)))
        # Descent direction = B_perp = -(1/S^2) S x (S x B_eff)
        descent = -np.cross(sp, cross1) / (s_mag ** 2)
        return descent, max_tq

    step = float(dt_ps) / HBAR_MEV_PS
    d_prev: np.ndarray | None = None
    s_prev: np.ndarray | None = None
    e_cur = hamiltonian.energy(spins)
    d_cur, max_torque = _grad_perp(spins)

    for _ in range(max_steps):
        if max_torque < torque_tol:
            break

        # Barzilai-Borwein step size when available
        if s_prev is not None and d_prev is not None:
            ds = spins - s_prev
            dg = (-d_cur) - (-d_prev)  # gradient difference
            denom = float(np.sum(ds * dg))
            if denom > 1e-20:
                step = float(np.sum(ds * ds)) / denom
                step = float(np.clip(step, 1e-6, 50.0))

        # Backtracking Armijo safeguard so energy strictly decreases
        alpha_step = step
        accepted = False
        for _bt in range(12):
            cand = normalize_to_spin_lengths(spins + alpha_step * d_cur, hamiltonian.spins_mag)
            e_cand = hamiltonian.energy(cand)
            if e_cand <= e_cur + 1e-12 * abs(e_cur):
                s_prev = spins
                d_prev = d_cur
                spins = cand
                e_cur = e_cand
                d_cur, max_torque = _grad_perp(spins)
                accepted = True
                break
            alpha_step *= 0.5
        if not accepted:
            break

    return spins, max_torque
