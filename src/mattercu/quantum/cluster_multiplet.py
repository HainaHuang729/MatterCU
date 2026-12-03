"""Exact Slater-Condon and Ni-O ligand-hole cluster Kramers-Heisenberg solver for RIXS and XAS."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import factorial, sqrt
from typing import Any, Literal, Sequence

import numpy as np

from mattercu.contracts.rixs_channels import loss_profiles
from mattercu.contracts.quantum_solver import SolverDiagnostics, SolverMemoryBudget, outgoing_weight
from mattercu.quantum.atomic import (
    D_ORBITALS,
    P_ORBITALS,
    _spin_orbit_matrix,
    angular_momentum_d,
    angular_momentum_p,
    dipole_transition_dp,
    spin_matrices_half,
    wigner_d_real_d_orbitals,
    wigner_d_real_p_orbitals,
)

ClusterModelType = Literal[
    "atomic_3d9",
    "atomic_3d8",
    "nio6_3d9_ct",
    "nio6_3d8_ct",
    "bilayer_ni2o_ct",
]

VALID_CLUSTER_MODELS: tuple[str, ...] = (
    "atomic_3d9",
    "atomic_3d8",
    "nio6_3d9_ct",
    "nio6_3d8_ct",
    "bilayer_ni2o_ct",
)


def wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Exact integer-argument Wigner 3j symbol."""
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    total = 0.0
    for t in range(t_min, t_max + 1):
        denom = (
            factorial(t)
            * factorial(j1 + j2 - j3 - t)
            * factorial(j1 - m1 - t)
            * factorial(j2 + m2 - t)
            * factorial(j3 - j2 + m1 + t)
            * factorial(j3 - j1 - m2 + t)
        )
        total += ((-1) ** t) / float(denom)
    tri = (
        factorial(j1 + j2 - j3)
        * factorial(j1 - j2 + j3)
        * factorial(-j1 + j2 + j3)
        / float(factorial(j1 + j2 + j3 + 1))
    )
    pref = ((-1) ** (j1 - j2 - m3)) * sqrt(
        tri
        * factorial(j1 + m1)
        * factorial(j1 - m1)
        * factorial(j2 + m2)
        * factorial(j2 - m2)
        * factorial(j3 + m3)
        * factorial(j3 - m3)
    )
    return float(pref * total)


def gaunt_ck(k: int, l: int, m: int, lp: int, mp: int) -> float:
    """Gaunt coefficient c^k(l m; l' m') with Condon-Shortley phase."""
    return (
        ((-1) ** m)
        * sqrt((2 * l + 1) * (2 * lp + 1))
        * wigner_3j(l, k, lp, 0, 0, 0)
        * wigner_3j(l, k, lp, -m, m - mp, mp)
    )


def _real_harmonic_transforms() -> tuple[np.ndarray, np.ndarray]:
    """Return unitary matrices U_d (5x5) and U_p (3x3) from spherical Y_lm to real orbitals."""
    inv_s2 = 1.0 / sqrt(2.0)
    # m = [-2, -1, 0, +1, +2] -> ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
    u_d = np.array(
        [
            [0.0, 0.0, 0.0, inv_s2, 1j * inv_s2],
            [0.0, inv_s2, 1j * inv_s2, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -inv_s2, 1j * inv_s2, 0.0, 0.0],
            [0.0, 0.0, 0.0, inv_s2, -1j * inv_s2],
        ],
        dtype=np.complex128,
    )
    # m = [-1, 0, +1] -> ("px", "py", "pz")
    u_p = np.array(
        [
            [inv_s2, 1j * inv_s2, 0.0],
            [0.0, 0.0, 1.0],
            [-inv_s2, 1j * inv_s2, 0.0],
        ],
        dtype=np.complex128,
    )
    return u_d, u_p


@lru_cache(maxsize=1)
def _unit_slater_3d() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached unit-Slater 4-index real-orbital tensors for k = 0, 2, 4."""
    u_d, _ = _real_harmonic_transforms()
    md = (-2, -1, 0, 1, 2)
    out = []
    for k in (0, 2, 4):
        g_sph = np.zeros((5, 5, 5, 5), dtype=np.complex128)
        for i1, m1 in enumerate(md):
            for i2, m2 in enumerate(md):
                for i3, m3 in enumerate(md):
                    for i4, m4 in enumerate(md):
                        if m1 + m2 == m3 + m4:
                            g_sph[i1, i2, i3, i4] = gaunt_ck(k, 2, m1, 2, m3) * gaunt_ck(k, 2, m4, 2, m2)
        out.append(np.einsum("ia,jb,ijkl,kc,ld->abcd", u_d.conj(), u_d.conj(), g_sph, u_d, u_d))
    return out[0], out[1], out[2]


@lru_cache(maxsize=1)
def _unit_slater_2p3d() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached unit-Slater real-orbital tensors for F0_dp, F2_dp, G1_dp, G3_dp."""
    u_d, u_p = _real_harmonic_transforms()
    md = (-2, -1, 0, 1, 2)
    mp = (-1, 0, 1)

    dir_out = []
    for k in (0, 2):
        g_sph = np.zeros((5, 3, 5, 3), dtype=np.complex128)
        for id1, md1 in enumerate(md):
            for ip1, mp1 in enumerate(mp):
                for id2, md2 in enumerate(md):
                    for ip2, mp2 in enumerate(mp):
                        if md1 + mp1 == md2 + mp2:
                            g_sph[id1, ip1, id2, ip2] = gaunt_ck(k, 2, md1, 2, md2) * gaunt_ck(k, 1, mp2, 1, mp1)
        dir_out.append(np.einsum("ia,jb,ijkl,kc,ld->abcd", u_d.conj(), u_p.conj(), g_sph, u_d, u_p))

    exc_out = []
    for k in (1, 3):
        g_sph = np.zeros((5, 3, 3, 5), dtype=np.complex128)
        for id1, md1 in enumerate(md):
            for ip1, mp1 in enumerate(mp):
                for ip2, mp2 in enumerate(mp):
                    for id2, md2 in enumerate(md):
                        if md1 + mp1 == mp2 + md2:
                            g_sph[id1, ip1, ip2, id2] = gaunt_ck(k, 2, md1, 1, mp2) * gaunt_ck(k, 2, md2, 1, mp1)
        exc_out.append(np.einsum("ia,jb,ijkl,kc,ld->abcd", u_d.conj(), u_p.conj(), g_sph, u_p, u_d))

    return dir_out[0], dir_out[1], exc_out[0], exc_out[1]


def slater_3d_4index_tensor(F0_dd: float, F2_dd: float, F4_dd: float) -> np.ndarray:
    """Build real-orbital 4-index Coulomb tensor <a, b | V_ee | c, d> (5, 5, 5, 5)."""
    u0, u2, u4 = _unit_slater_3d()
    return float(F0_dd) * u0 + float(F2_dd) * u2 + float(F4_dd) * u4


def slater_2p3d_4index_tensors(
    F0_dp: float, F2_dp: float, G1_dp: float, G3_dp: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return real-orbital direct G_dir(d', p', d, p) and exchange G_exc(d', p', p, d)."""
    uf0, uf2, ug1, ug3 = _unit_slater_2p3d()
    return float(F0_dp) * uf0 + float(F2_dp) * uf2, float(G1_dp) * ug1 + float(G3_dp) * ug3


def slater_3d_2hole_matrix(F0_dd: float, F2_dd: float, F4_dd: float) -> np.ndarray:
    """Exact 45x45 Hermitian Slater-Condon Coulomb matrix on 2-hole |i < j> basis."""
    g_dd = slater_3d_4index_tensor(F0_dd, F2_dd, F4_dd)
    pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    h_dd = np.zeros((len(pairs), len(pairs)), dtype=np.complex128)
    for col, (i, j) in enumerate(pairs):
        mi, si = divmod(i, 2)
        mj, sj = divmod(j, 2)
        for row, (a, b) in enumerate(pairs):
            ma, sa = divmod(a, 2)
            mb, sb = divmod(b, 2)
            val = 0.0j
            if sa == si and sb == sj:
                val += g_dd[ma, mb, mi, mj]
            if sa == sj and sb == si:
                val -= g_dd[ma, mb, mj, mi]
            h_dd[row, col] = val
    return 0.5 * (h_dd + h_dd.conj().T)


def slater_2p3d_1d1p_matrix(
    F0_dp: float, F2_dp: float, G1_dp: float, G3_dp: float
) -> np.ndarray:
    """Exact 60x60 Hermitian 2p-3d Coulomb matrix on 1 d-hole x 1 p-hole basis (d*6 + p)."""
    g_dir, g_exc = slater_2p3d_4index_tensors(F0_dp, F2_dp, G1_dp, G3_dp)
    h_dp = np.zeros((60, 60), dtype=np.complex128)
    for d in range(10):
        md_c, sd_c = divmod(d, 2)
        for p in range(6):
            mp_c, sp_c = divmod(p, 2)
            col = d * 6 + p
            for dp in range(10):
                md_r, sd_r = divmod(dp, 2)
                for pp in range(6):
                    mp_r, sp_r = divmod(pp, 2)
                    row = dp * 6 + pp
                    val = 0.0j
                    if sd_r == sd_c and sp_r == sp_c:
                        val += g_dir[md_r, mp_r, md_c, mp_c]
                    if sd_r == sp_c and sp_r == sd_c:
                        val -= g_exc[md_r, mp_r, mp_c, md_c]
                    h_dp[row, col] = val
    return 0.5 * (h_dp + h_dp.conj().T)


def _generate_combinations(n_orb: int, n_holes: int) -> list[int]:
    """Generate integer bitmasks with `n_holes` set among `n_orb` spin-orbitals."""
    out: list[int] = []

    def rec(start: int, left: int, mask: int) -> None:
        if left == 0:
            out.append(mask)
            return
        for pos in range(start, n_orb - left + 1):
            rec(pos + 1, left - 1, mask | (1 << pos))

    rec(0, n_holes, 0)
    return out


def _apply_one_body(basis: list[int], h1: np.ndarray, offset: int = 0) -> np.ndarray:
    """Embed 1-body matrix `h1` starting at bit `offset` onto Fock `basis` (occupied-only loop)."""
    dim = len(basis)
    n_op = h1.shape[0]
    idx_map = {m: k for k, m in enumerate(basis)}
    H = np.zeros((dim, dim), dtype=np.complex128)
    by_col: list[list[tuple[int, complex]]] = [
        [(int(r), h1[r, c]) for r in range(n_op) if abs(h1[r, c]) > 1e-14] for c in range(n_op)
    ]
    full_c = (1 << n_op) - 1
    for col, mask in enumerate(basis):
        sub = (mask >> offset) & full_c
        while sub:
            lsb = sub & -sub
            c = lsb.bit_length() - 1
            sub ^= lsb
            targets = by_col[c]
            if not targets:
                continue
            op_c = offset + c
            s_ann = (-1) ** (mask & ((1 << op_c) - 1)).bit_count()
            m1 = mask & ~(1 << op_c)
            for r, val in targets:
                op_r = offset + r
                if (m1 >> op_r) & 1:
                    continue
                s_cre = (-1) ** (m1 & ((1 << op_r) - 1)).bit_count()
                row = idx_map.get(m1 | (1 << op_r))
                if row is not None:
                    H[row, col] += (s_ann * s_cre) * val
    return H


def _embed_pair_transitions(
    basis: list[int],
    by_pair: dict[tuple[int, int], list[tuple[int, int, complex]]],
    offset_1: int,
    offset_2: int,
    n_1: int,
    n_2: int,
    same_shell: bool,
) -> np.ndarray:
    """Shared sparse 2-body embedding looping only over occupied Fock pairs."""
    dim = len(basis)
    idx_map = {m: k for k, m in enumerate(basis)}
    H = np.zeros((dim, dim), dtype=np.complex128)
    m1_full = (1 << n_1) - 1
    m2_full = (1 << n_2) - 1

    for col, mask in enumerate(basis):
        s1 = (mask >> offset_1) & m1_full
        while s1:
            b1 = s1 & -s1
            i = b1.bit_length() - 1
            s1 ^= b1
            oi = offset_1 + i
            s2 = (mask >> offset_2) & m2_full
            while s2:
                b2 = s2 & -s2
                j = b2.bit_length() - 1
                s2 ^= b2
                if same_shell and j <= i:
                    continue
                targets = by_pair.get((i, j))
                if not targets:
                    continue
                oj = offset_2 + j
                m = mask
                # Operator h^+_oa h^+_ob h_oj h_oi: annihilate oi (rightmost) first, then oj
                sgn_ann = (-1) ** (m & ((1 << oi) - 1)).bit_count()
                m &= ~(1 << oi)
                sgn_ann *= (-1) ** (m & ((1 << oj) - 1)).bit_count()
                m &= ~(1 << oj)
                for a, b, val in targets:
                    oa, ob = offset_1 + a, offset_2 + b
                    if ((m >> ob) & 1) or ((m >> oa) & 1):
                        continue
                    sgn = sgn_ann * ((-1) ** (m & ((1 << ob) - 1)).bit_count())
                    m_b = m | (1 << ob)
                    sgn *= (-1) ** (m_b & ((1 << oa) - 1)).bit_count()
                    row = idx_map.get(m_b | (1 << oa))
                    if row is not None:
                        H[row, col] += sgn * val
    return H


def _apply_dd_coulomb(basis: list[int], g_dd: np.ndarray, d_offset: int = 0) -> np.ndarray:
    """Embed 2-hole d-d Slater-Condon interaction (supports 5d or 2-orbital eg blocks)."""
    n_orb = g_dd.shape[0]
    n_so = 2 * n_orb
    pairs = [(i, j) for i in range(n_so) for j in range(i + 1, n_so)]
    by_pair: dict[tuple[int, int], list[tuple[int, int, complex]]] = {}
    for i, j in pairs:
        mi, si = divmod(i, 2)
        mj, sj = divmod(j, 2)
        tlist: list[tuple[int, int, complex]] = []
        for a, b in pairs:
            ma, sa = divmod(a, 2)
            mb, sb = divmod(b, 2)
            val = 0.0j
            if sa == si and sb == sj:
                val += g_dd[ma, mb, mi, mj]
            if sa == sj and sb == si:
                val -= g_dd[ma, mb, mj, mi]
            if abs(val) > 1e-14:
                tlist.append((a, b, val))
        if tlist:
            by_pair[(i, j)] = tlist
    return _embed_pair_transitions(basis, by_pair, d_offset, d_offset, n_so, n_so, same_shell=True)


def _apply_pd_coulomb(
    basis: list[int],
    g_dir: np.ndarray,
    g_exc: np.ndarray,
    d_offset: int,
    p_offset: int,
) -> np.ndarray:
    """Embed 2p-3d core-valence Coulomb interaction (supports 5d or 2-orbital eg blocks)."""
    n_d_orb = g_dir.shape[0]
    n_d_so = 2 * n_d_orb
    by_pair: dict[tuple[int, int], list[tuple[int, int, complex]]] = {}
    for d in range(n_d_so):
        md_c, sd_c = divmod(d, 2)
        for p in range(6):
            mp_c, sp_c = divmod(p, 2)
            tlist: list[tuple[int, int, complex]] = []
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
                        tlist.append((dp, pp, val))
            if tlist:
                by_pair[(d, p)] = tlist
    return _embed_pair_transitions(basis, by_pair, d_offset, p_offset, n_d_so, 6, same_shell=False)


def _apply_dipole_d_to_p(
    init_basis: list[int],
    inter_basis: list[int],
    t_so: np.ndarray,
    d_offset: int,
    p_offset: int,
) -> np.ndarray:
    """Apply absorption operator (destroy d-hole, create p-hole) from init to inter Fock space."""
    inter_map = {m: k for k, m in enumerate(inter_basis)}
    D = np.zeros((3, len(inter_basis), len(init_basis)), dtype=np.complex128)
    n_d_so = t_so.shape[1]
    d_full = (1 << n_d_so) - 1
    for a in range(3):
        by_d = [
            [(int(p_i), t_so[a, d_i, p_i]) for p_i in range(6) if abs(t_so[a, d_i, p_i]) > 1e-14]
            for d_i in range(n_d_so)
        ]
        for col, mask in enumerate(init_basis):
            sub = (mask >> d_offset) & d_full
            while sub:
                b = sub & -sub
                d_i = b.bit_length() - 1
                sub ^= b
                targets = by_d[d_i]
                if not targets:
                    continue
                od = d_offset + d_i
                sgn = (-1) ** (mask & ((1 << od) - 1)).bit_count()
                m1 = mask & ~(1 << od)
                for p_i, val in targets:
                    op = p_offset + p_i
                    if (m1 >> op) & 1:
                        continue
                    s2 = sgn * ((-1) ** (m1 & ((1 << op) - 1)).bit_count())
                    row = inter_map.get(m1 | (1 << op))
                    if row is not None:
                        D[a, row, col] += s2 * val
    return D


class EigenstateKH:
    """Finite-temperature KH in a common eigenbasis, including imported ED eigenstates."""
    def __init__(self, initial_ev, intermediate_ev, dipoles, gamma_ev):
        self.evals_init_ev = np.asarray(initial_ev, float)
        self.evals_inter_ev = np.asarray(intermediate_ev, float)
        self._D_eig = np.asarray(dipoles, complex)
        self.gamma_ev = float(gamma_ev)
        if self._D_eig.shape != (3, len(self.evals_inter_ev), len(self.evals_init_ev)) or self.gamma_ev <= 0:
            raise ValueError("Expected Cartesian [xyz,intermediate,initial] absorption dipoles and positive HWHM")

    def _boltzmann_weights(self, temperature_k: float) -> np.ndarray:
        t_k = max(float(temperature_k), 1e-6)
        kb_ev = 8.617333262e-5
        beta = 1.0 / (kb_ev * t_k)
        # Degeneracy-preserving weights anchored at ground energy 0
        w = np.exp(-np.clip(self.evals_init_ev * beta, 0.0, 500.0))
        return w / np.sum(w)

    def projected_kh(self, dimension, omega_in_ev, eps_in, eps_out):
        """P R_i P with the same dipoles and energy references as the local KH spectrum."""
        dipoles = self._D_eig[:, :, :dimension]
        din, dout = (np.tensordot(pol, dipoles, axes=1) for pol in (eps_in, eps_out))
        z = (omega_in_ev - self.evals_inter_ev[:, None]) + self.evals_init_ev[:dimension] + 1j*self.gamma_ev
        return dout.conj().T @ (din / z)

    def kramers_heisenberg_operator(
        self,
        omega_in_ev: float,
        eps_in: Sequence[complex] | np.ndarray,
        eps_out: Sequence[complex] | np.ndarray,
    ) -> np.ndarray:
        """Compute exact Kramers-Heisenberg amplitude matrix R_{f, i}(omega_in)."""
        ein = np.asarray(eps_in, dtype=np.complex128)
        eout = np.asarray(eps_out, dtype=np.complex128)
        d_in = np.tensordot(ein, self._D_eig, axes=(0, 0))
        d_out = np.tensordot(eout, self._D_eig, axes=(0, 0))
        denom = (omega_in_ev - self.evals_inter_ev[:, None]) + self.evals_init_ev + 1j * self.gamma_ev
        return d_out.conj().T @ (d_in / denom)

    def compute_xas(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        temperature_k: float = 300.0,
    ) -> np.ndarray:
        """Compute exact non-negative theoretical XAS absorption intensity along `ominc_ev`."""
        om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
        ein = np.asarray(eps_in, dtype=np.complex128)
        d_in = np.tensordot(ein, self._D_eig, axes=(0, 0))
        weights_i = self._boltzmann_weights(temperature_k)
        active = np.where(weights_i > 1e-8)[0]

        xas = np.zeros_like(om_arr)
        g = float(self.gamma_ev)
        for i in active:
            osc = np.abs(d_in[:, i]) ** 2
            de = self.evals_inter_ev - self.evals_init_ev[i]
            diff = om_arr[:, None] - de[None, :]
            prof = (g / np.pi) / (diff ** 2 + g ** 2)
            xas += weights_i[i] * (prof @ osc)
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
        """Compute exact 2D intrinsic RIXS map `I(E_in, E_loss)` via Kramers-Heisenberg formula.

        With bin_integrals=True the loss axis supplies bin edges and the result is bin mass.
        exclude_pp_only restricts the exclusion to initial states also in P. By default,
        `exclude_gs_manifold_dim > 0` excludes final states `f < exclude_gs_manifold_dim` to
        prevent double counting low-energy magnon/quasi-elastic excitations modeled collectively.
        """
        om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
        el_arr = np.atleast_1d(np.asarray(eloss_ev, dtype=np.float64))
        ein = np.asarray(eps_in, dtype=np.complex128)
        eout_arr = np.asarray(eps_out, dtype=np.complex128)
        eout_list = [eout_arr] if eout_arr.ndim == 1 else list(eout_arr)

        weights_i = self._boltzmann_weights(temperature_k)
        active = np.where(weights_i > 1e-8)[0]
        min_final = 0 if exclude_pp_only else int(exclude_gs_manifold_dim)

        if energy_cutoff_ev is not None:
            keep_f = np.where(
                (np.arange(len(self.evals_init_ev)) >= min_final)
                & (self.evals_init_ev <= float(energy_cutoff_ev))
            )[0]
        else:
            keep_f = np.where(np.arange(len(self.evals_init_ev)) >= min_final)[0]

        d_in_act = np.tensordot(ein, self._D_eig[:, :, active], axes=(0, 0))  # (N_inter, N_act)
        d_out_keep = [
            np.tensordot(np.asarray(eout, dtype=np.complex128), self._D_eig[:, :, keep_f], axes=(0, 0)).conj().T
            for eout in eout_list
        ]  # each (N_keep, N_inter)

        intensity = np.zeros((len(om_arr), len(el_arr) - int(bin_integrals)), dtype=np.float64)
        pol_weight = outgoing_weight(outgoing_aggregation, len(eout_list))
        lorentz_by_i = [
            loss_profiles(el_arr, self.evals_init_ev[keep_f] - self.evals_init_ev[i],
                          intrinsic_fwhm_ev, bin_integrals=bin_integrals)
            for i in active
        ]

        for i_om, om in enumerate(om_arr):
            denom = (om - self.evals_inter_ev[:, None]) + self.evals_init_ev[active] + 1j * self.gamma_ev
            scaled_din = d_in_act / denom
            for d_out_dag in d_out_keep:
                r_sub = d_out_dag @ scaled_din  # (N_keep, N_act)
                for idx_a, i in enumerate(active):
                    amp2 = np.abs(r_sub[:, idx_a]) ** 2
                    if exclude_pp_only and i < exclude_gs_manifold_dim:
                        amp2[keep_f < exclude_gs_manifold_dim] = 0
                    intensity[i_om] += (weights_i[i] * pol_weight) * (lorentz_by_i[idx_a] @ amp2)
        return np.maximum(intensity, 0.0)


@dataclass
class NiOClusterRIXSModel(EigenstateKH):
    """Exact Slater-Condon and Ni-O charge-transfer cluster Kramers-Heisenberg RIXS/XAS engine.

    Supports five exact diagonalization cluster scopes in one unified hole Fock space:
      - `atomic_3d9`: 1 d-hole atomic/crystal-field multiplet (`dim_init=10, dim_inter=6`)
      - `atomic_3d8`: 2 d-hole full Slater-Condon multiplet (`dim_init=45, dim_inter=60`)
      - `nio6_3d9_ct`: 3d^9 + 3d^10 L ligand-hole cluster (`dim_init=20, dim_inter=6`)
      - `nio6_3d8_ct`: 3d^8 + 3d^9 L + 3d^10 L^2 full Slater-Condon CT cluster (`dim_init=190, dim_inter=120`)
      - `bilayer_ni2o_ct`: La3Ni2O7 active-eg bilayer Ni1-O_ap-Ni2 double cluster (`dim_init=210, dim_inter=720`)
    """

    model_type: ClusterModelType = "nio6_3d8_ct"
    crystal_field_ev: np.ndarray = field(
        default_factory=lambda: np.diag([0.35, 1.45, 1.45, 0.0, 1.30])
    )
    zeta_3d_ev: float = 0.083
    zeta_2p_ev: float = 11.51
    edge_energy_ev: float = 853.0
    gamma_ev: float = 0.30
    F0_dd_ev: float = 6.0
    F2_dd_ev: float = 9.0
    F4_dd_ev: float = 5.6
    F0_dp_ev: float = 6.8
    F2_dp_ev: float = 5.6
    G1_dp_ev: float = 4.2
    G3_dp_ev: float = 2.4
    delta_ct_ev: float = 2.5
    v_pd_ev: np.ndarray | float = field(default_factory=lambda: np.array([1.2, 0.7, 0.7, 1.5, 0.7]))
    ligand_onsite_ev: np.ndarray | None = None
    local_frame_rotation: np.ndarray | None = None
    orbital_basis_unitary: np.ndarray | None = None
    t_perp_ev: float = 0.65
    delta_apical_ev: float = 2.0
    zeeman_splitting_ev: float = 1e-6
    data_category: str = "dft_computed"
    parameter_source: str = "ab_initio"
    reference: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model_type not in VALID_CLUSTER_MODELS:
            raise ValueError(f"Unsupported model_type '{self.model_type}'. Expected {VALID_CLUSTER_MODELS}.")
        cf = np.asarray(self.crystal_field_ev, dtype=np.complex128)
        if cf.shape == (5,):
            cf = np.diag(cf)
        elif cf.shape != (5, 5):
            raise ValueError(f"crystal_field_ev must have shape (5,) or (5, 5), got {cf.shape}")
        self.crystal_field_ev = 0.5 * (cf + cf.conj().T)

        v_arr = np.asarray(self.v_pd_ev, dtype=np.complex128)
        if v_arr.ndim == 0:
            self._v_pd_mat = complex(v_arr) * np.eye(5, dtype=np.complex128)
            self._v_pd_5 = np.full(5, float(np.real(v_arr)), dtype=np.float64)
        elif v_arr.shape == (5,):
            self._v_pd_mat = np.diag(v_arr)
            self._v_pd_5 = np.asarray(np.real(v_arr), dtype=np.float64)
        elif v_arr.shape == (5, 5):
            self._v_pd_mat = v_arr.copy()
            self._v_pd_5 = np.sqrt(np.sum(np.abs(v_arr) ** 2, axis=1)).astype(np.float64)
        else:
            raise ValueError(f"v_pd_ev must be scalar, length-5, or (5, 5), got shape {v_arr.shape}")

        if self.ligand_onsite_ev is None:
            self._ligand_onsite_5x5 = np.zeros((5, 5), dtype=np.complex128)
        else:
            lig = np.asarray(self.ligand_onsite_ev, dtype=np.complex128)
            if lig.shape == (5,):
                lig = np.diag(lig)
            elif lig.shape != (5, 5):
                raise ValueError(f"ligand_onsite_ev must have shape (5,) or (5, 5), got {lig.shape}")
            self._ligand_onsite_5x5 = 0.5 * (lig + lig.conj().T)

        if self.local_frame_rotation is None:
            self._local_rot = np.eye(3, dtype=np.float64)
            self._has_local_rot = False
        else:
            self._local_rot = wigner_d_real_p_orbitals(self.local_frame_rotation)
            self._has_local_rot = True

        if self.orbital_basis_unitary is None:
            self._u_d = np.eye(5, dtype=np.complex128)
            self._has_u_d = False
        else:
            ud = np.asarray(self.orbital_basis_unitary, dtype=np.complex128)
            if ud.shape != (5, 5):
                raise ValueError(f"orbital_basis_unitary must have shape (5, 5), got {ud.shape}")
            uerr = float(np.max(np.abs(ud.conj().T @ ud - np.eye(5))))
            if uerr > 1e-8:
                raise ValueError(f"orbital_basis_unitary is not unitary (max error {uerr:.3e}).")
            self._u_d = ud.copy()
            self._has_u_d = True

        self._T_dp = dipole_transition_dp()
        self._L_d = angular_momentum_d()
        self._L_p = angular_momentum_p()
        self._S_half = spin_matrices_half()
        self._build_cluster()

    def _build_1body_d_and_p(self) -> tuple[np.ndarray, np.ndarray]:
        l_d_eff = (
            np.array([self._u_d.conj().T @ self._L_d[a] @ self._u_d for a in range(3)], dtype=np.complex128)
            if self._has_u_d
            else self._L_d
        )
        ls_d = _spin_orbit_matrix(l_d_eff)
        h_d = np.kron(self.crystal_field_ev, np.eye(2, dtype=np.complex128)) - float(self.zeta_3d_ev) * ls_d
        if self.zeeman_splitting_ev != 0.0:
            sz_d = np.kron(np.eye(5), self._S_half[2])
            h_d = h_d - float(self.zeeman_splitting_ev) * sz_d

        ls_p = _spin_orbit_matrix(self._L_p)
        h_p = -float(self.zeta_2p_ev) * ls_p
        return 0.5 * (h_d + h_d.conj().T), 0.5 * (h_p + h_p.conj().T)

    def _build_cluster(self) -> None:
        h_d1, h_p1 = self._build_1body_d_and_p()
        t_dp_eff = self._T_dp
        if self._has_u_d:
            # Dipole absorption is proportional to p^\dagger d, so d_i = sum_a U_{i,a} d'_a transforms T by U_d^T
            t_dp_eff = np.array([self._u_d.T @ t_dp_eff[a] for a in range(3)], dtype=np.complex128)
        if self._has_local_rot:
            t_dp_eff = np.einsum("ab,bmq->amq", self._local_rot, t_dp_eff)
        t_so = np.array([np.kron(t_dp_eff[a], np.eye(2, dtype=np.complex128)) for a in range(3)])
        g_dd = slater_3d_4index_tensor(self.F0_dd_ev, self.F2_dd_ev, self.F4_dd_ev)
        g_dir, g_exc = slater_2p3d_4index_tensors(self.F0_dp_ev, self.F2_dp_ev, self.G1_dp_ev, self.G3_dp_ev)
        if self._has_u_d:
            ud = self._u_d
            g_dd = np.einsum("ia,jb,ijkl,kc,ld->abcd", ud.conj(), ud.conj(), g_dd, ud, ud)
            g_dir = np.einsum("ia,ijkl,kc->ajcl", ud.conj(), g_dir, ud)
            g_exc = np.einsum("ia,ijkl,ld->ajkd", ud.conj(), g_exc, ud)

        if self.model_type == "atomic_3d9":
            init_b = _generate_combinations(10, 1)
            inter_b = [m << 10 for m in _generate_combinations(6, 1)]
            h_init = _apply_one_body(init_b, h_d1, offset=0)
            h_inter = _apply_one_body(inter_b, h_p1, offset=10)
            d_abs = _apply_dipole_d_to_p(init_b, inter_b, t_so, d_offset=0, p_offset=10)
            n_val_orbs = 10

        elif self.model_type == "atomic_3d8":
            init_b = _generate_combinations(10, 2)
            # Intermediate: 1 d-hole (bits 0..9) x 1 p-hole (bits 10..15)
            inter_b = [(1 << d) | (1 << (10 + p)) for d in range(10) for p in range(6)]
            h_init = _apply_one_body(init_b, h_d1, offset=0) + _apply_dd_coulomb(init_b, g_dd, d_offset=0)
            h_inter = (
                _apply_one_body(inter_b, h_d1, offset=0)
                + _apply_one_body(inter_b, h_p1, offset=10)
                + _apply_pd_coulomb(inter_b, g_dir, g_exc, d_offset=0, p_offset=10)
            )
            d_abs = _apply_dipole_d_to_p(init_b, inter_b, t_so, d_offset=0, p_offset=10)
            n_val_orbs = 10

        elif self.model_type == "nio6_3d9_ct":
            # Valence: bits 0..9 = d_so, bits 10..19 = L_so; Core: bits 20..25 = p_so
            init_b = _generate_combinations(20, 1)
            inter_b = [m << 20 for m in _generate_combinations(6, 1)]
            mean_cf = float(np.real(np.trace(self.crystal_field_ev)) / 5.0)
            e_l = (mean_cf + float(self.delta_ct_ev)) * np.eye(10, dtype=np.complex128) + np.kron(
                self._ligand_onsite_5x5, np.eye(2, dtype=np.complex128)
            )
            v_hyb = np.kron(self._v_pd_mat, np.eye(2, dtype=np.complex128))
            h1_val = np.zeros((20, 20), dtype=np.complex128)
            h1_val[:10, :10] = h_d1
            h1_val[10:, 10:] = e_l
            h1_val[:10, 10:] = v_hyb
            h1_val[10:, :10] = v_hyb.conj().T
            h_init = _apply_one_body(init_b, h1_val, offset=0)
            h_inter = _apply_one_body(inter_b, h_p1, offset=20)
            d_abs = _apply_dipole_d_to_p(init_b, inter_b, t_so, d_offset=0, p_offset=20)
            n_val_orbs = 20

        elif self.model_type == "nio6_3d8_ct":
            # Valence: bits 0..9 = d_so, bits 10..19 = L_so (2 holes -> C(20,2)=190)
            # Intermediate: 1 p-hole (bits 20..25) + 1 valence hole in (d+L) -> 6*20=120
            init_b = _generate_combinations(20, 2)
            inter_b = [(1 << v) | (1 << (20 + p)) for v in range(20) for p in range(6)]
            u_eff_mono = float(self.F0_dd_ev)
            mean_cf = float(np.real(np.trace(self.crystal_field_ev)) / 5.0)
            e_l = (mean_cf + u_eff_mono + float(self.delta_ct_ev)) * np.eye(10, dtype=np.complex128) + np.kron(
                self._ligand_onsite_5x5, np.eye(2, dtype=np.complex128)
            )
            v_hyb = np.kron(self._v_pd_mat, np.eye(2, dtype=np.complex128))
            h1_val = np.zeros((20, 20), dtype=np.complex128)
            h1_val[:10, :10] = h_d1
            h1_val[10:, 10:] = e_l
            h1_val[:10, 10:] = v_hyb
            h1_val[10:, :10] = v_hyb.conj().T

            h_init = _apply_one_body(init_b, h1_val, offset=0) + _apply_dd_coulomb(init_b, g_dd, d_offset=0)
            h_inter = (
                _apply_one_body(inter_b, h1_val, offset=0)
                + _apply_one_body(inter_b, h_p1, offset=20)
                + _apply_pd_coulomb(inter_b, g_dir, g_exc, d_offset=0, p_offset=20)
            )
            d_abs = _apply_dipole_d_to_p(init_b, inter_b, t_so, d_offset=0, p_offset=20)
            n_val_orbs = 20

        else:
            # bilayer_ni2o_ct: active eg basis on 2 Ni sites + bridging apical O_pz:
            # bits 0..9   : Ni_top full d_so mapped cleanly? Restrict to 10 valence spin-orbitals:
            #   0..1: Ni1 dz2 (up,dn), 2..3: Ni1 dx2-y2 (up,dn)
            #   4..5: Ni2 dz2 (up,dn), 6..7: Ni2 dx2-y2 (up,dn)
            #   8..9: O_ap pz (up,dn)
            # Core bits 10..15: 2p on Ni1 (couples to local d orbitals 0 [dz2] and 3 [dx2-y2])
            init_b = _generate_combinations(10, 4)  # dim = 210
            inter_b = [m | (1 << (10 + p)) for m in _generate_combinations(10, 3) for p in range(6)]  # dim = 720
            e_dz2 = float(np.real(self.crystal_field_ev[0, 0]))
            e_dx2 = float(np.real(self.crystal_field_ev[3, 3]))
            u_mono = float(self.F0_dd_ev)
            e_oap = 0.5 * (e_dz2 + e_dx2) + u_mono + float(self.delta_apical_ev)

            h1_bi = np.zeros((10, 10), dtype=np.complex128)
            for s in (0, 1):
                h1_bi[s, s] = e_dz2
                h1_bi[2 + s, 2 + s] = e_dx2
                h1_bi[4 + s, 4 + s] = e_dz2
                h1_bi[6 + s, 6 + s] = e_dx2
                h1_bi[8 + s, 8 + s] = e_oap
                # Apical p_z bridging coupling between Ni1 dz2 and Ni2 dz2 (opposite z-parity sign on lobe)
                h1_bi[s, 8 + s] = float(self.t_perp_ev)
                h1_bi[8 + s, s] = float(self.t_perp_ev)
                h1_bi[4 + s, 8 + s] = -float(self.t_perp_ev)
                h1_bi[8 + s, 4 + s] = -float(self.t_perp_ev)
            if self.zeeman_splitting_ev != 0.0:
                for orb in range(5):
                    h1_bi[2 * orb, 2 * orb] -= 0.5 * self.zeeman_splitting_ev
                    h1_bi[2 * orb + 1, 2 * orb + 1] += 0.5 * self.zeeman_splitting_ev

            # Build 2-site Coulomb by projecting 5-orbital g_dd onto (dz2=0, dx2-y2=3) and shifting site indices
            idx_eg = np.ix_([0, 3], [0, 3], [0, 3], [0, 3])
            g_eg = g_dd[idx_eg]
            # Helper embedding for 2-orbital g_eg onto 4-spin-orbital site blocks
            h_coul = _apply_dd_coulomb(init_b, g_eg, d_offset=0) + _apply_dd_coulomb(init_b, g_eg, d_offset=4)
            h_inter_coul = _apply_dd_coulomb(inter_b, g_eg, d_offset=0) + _apply_dd_coulomb(inter_b, g_eg, d_offset=4)
            # Core-hole p on Ni1 (bits 10..15) interacting with Ni1 eg (bits 0..3)
            g_dir_eg = g_dir[np.ix_([0, 3], [0, 1, 2], [0, 3], [0, 1, 2])]
            g_exc_eg = g_exc[np.ix_([0, 3], [0, 1, 2], [0, 1, 2], [0, 3])]
            h_pd_bi = _apply_pd_coulomb(inter_b, g_dir_eg, g_exc_eg, d_offset=0, p_offset=10)

            h_init = _apply_one_body(init_b, h1_bi, offset=0) + h_coul
            h_inter = _apply_one_body(inter_b, h1_bi, offset=0) + _apply_one_body(inter_b, h_p1, offset=10) + h_inter_coul + h_pd_bi
            t_eg_so = np.array([np.kron(self._T_dp[a][[0, 3], :], np.eye(2, dtype=np.complex128)) for a in range(3)])
            d_abs = _apply_dipole_d_to_p(init_b, inter_b, t_eg_so, d_offset=0, p_offset=10)
            n_val_orbs = 10

        self._init_basis = init_b
        self._inter_basis = inter_b
        self._n_val_orbs = n_val_orbs
        self._H_init = 0.5 * (h_init + h_init.conj().T)
        self._H_inter = 0.5 * (h_inter + h_inter.conj().T)

        e_i, v_i = np.linalg.eigh(self._H_init)
        e_n, v_n = np.linalg.eigh(self._H_inter)
        self.evals_init_ev = np.real(e_i - e_i[0])
        self.evecs_init = v_i

        # Anchor L3 intermediate excitation threshold (lowest j=3/2 peak) at edge_energy_ev
        # matching the AtomicRIXSModel / EDRIXS convention for relative L3 energy alignment.
        e_n_rel = np.real(e_n - e_n[0]) + float(self.edge_energy_ev)
        self.evals_inter_ev = e_n_rel
        self.evecs_inter = v_n
        self._D_abs = d_abs
        self._D_eig = np.array([v_n.conj().T @ d_abs[a] @ v_i for a in range(3)], dtype=np.complex128)

    def ground_state_character(self) -> dict[str, float]:
        """Return orbital/charge-transfer configuration weights for the ground state."""
        v0_sq = np.abs(self.evecs_init[:, 0]) ** 2
        if self.model_type in ("atomic_3d9", "atomic_3d8"):
            n_dh = 1.0 if self.model_type == "atomic_3d9" else 2.0
            n_dz2 = float(sum(v0_sq[i] * (((m >> 0) & 1) + ((m >> 1) & 1)) for i, m in enumerate(self._init_basis)))
            n_dx2 = float(sum(v0_sq[i] * (((m >> 6) & 1) + ((m >> 7) & 1)) for i, m in enumerate(self._init_basis)))
            return {"n_d_holes": n_dh, "n_ligand_holes": 0.0, "n_dz2_holes": n_dz2, "n_dx2y2_holes": n_dx2}

        if self.model_type in ("nio6_3d9_ct", "nio6_3d8_ct"):
            d_counts = np.array([(m & ((1 << 10) - 1)).bit_count() for m in self._init_basis], dtype=int)
            l_counts = np.array([((m >> 10) & ((1 << 10) - 1)).bit_count() for m in self._init_basis], dtype=int)
            n_dz2 = float(sum(v0_sq[i] * (((m >> 0) & 1) + ((m >> 1) & 1)) for i, m in enumerate(self._init_basis)))
            n_dx2 = float(sum(v0_sq[i] * (((m >> 6) & 1) + ((m >> 7) & 1)) for i, m in enumerate(self._init_basis)))
            out: dict[str, float] = {
                "n_d_holes": float(np.sum(v0_sq * d_counts)),
                "n_ligand_holes": float(np.sum(v0_sq * l_counts)),
                "n_dz2_holes": n_dz2,
                "n_dx2y2_holes": n_dx2,
            }
            if self.model_type == "nio6_3d8_ct":
                out["w_d8"] = float(np.sum(v0_sq[d_counts == 2]))
                out["w_d9L"] = float(np.sum(v0_sq[d_counts == 1]))
                out["w_d10L2"] = float(np.sum(v0_sq[d_counts == 0]))
            else:
                out["w_d9"] = float(np.sum(v0_sq[d_counts == 1]))
                out["w_d10L"] = float(np.sum(v0_sq[d_counts == 0]))
            return out

        # bilayer_ni2o_ct
        d1 = np.array([(m & 0xF).bit_count() for m in self._init_basis], dtype=float)
        d2 = np.array([((m >> 4) & 0xF).bit_count() for m in self._init_basis], dtype=float)
        lap = np.array([((m >> 8) & 0x3).bit_count() for m in self._init_basis], dtype=float)
        return {
            "n_d_holes_site1": float(np.sum(v0_sq * d1)),
            "n_d_holes_site2": float(np.sum(v0_sq * d2)),
            "n_apical_o_holes": float(np.sum(v0_sq * lap)),
        }

    def projected_spin_basis(self, dimension):
        """Identity and physical spin generators in the dressed low-energy manifold."""
        v = self.evecs_init[:, :dimension]
        # For the bilayer dipole the core sits on Ni1 (first two eg orbitals).
        n = 2 if self.model_type == "bilayer_ni2o_ct" else self._n_val_orbs // 2
        spins = [_apply_one_body(self._init_basis, np.kron(np.eye(n), axis)) for axis in self._S_half]
        return np.array([np.eye(dimension), *(v.conj().T @ op @ v for op in spins)])

    def l3_scalar_numerator(self, dimension):
        """Cartesian scalar numerator in P for the separated 2p3/2 pole of a d9 cluster."""
        if self.model_type not in ("atomic_3d9", "nio6_3d9_ct") or dimension != 2:
            return None
        if self.evals_inter_ev[4] - self.evals_inter_ev[3] <= self.gamma_ev:
            return None
        dip = self._D_eig[:, :4, :dimension]
        return np.einsum("ami,bmi->ab", dip.conj(), dip) / dimension

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        dim_i = int(self._H_init.shape[0])
        dim_n = int(self._H_inter.shape[0])
        dense_mb = float(((dim_i ** 2 + dim_n ** 2) * 16) / (1024.0 ** 2))
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=dense_mb,
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(dense_mb > float(max_memory_mb)),
            strategy="dense_ed_full",
        )

    def solver_diagnostics(self) -> SolverDiagnostics:
        dim_i = int(self._H_init.shape[0])
        dim_n = int(self._H_inter.shape[0])
        return SolverDiagnostics(
            backend="dense",
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            krylov_steps_used=0,
            max_eigen_residual=0.0,
            max_resolvent_residual=0.0,
            materialized_dense_hamiltonian=True,
            memory_budget=self.estimate_memory_budget(),
            truncation_notes=(),
        )
