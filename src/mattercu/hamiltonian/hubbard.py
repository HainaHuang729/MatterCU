"""Small-cluster fermionic Exact Diagonalization (ED) for single-band and multi-orbital Hubbard models.

Strictly distinguishes finite-cluster exploratory diagnostics (e.g., pair binding or
orbital-resolved spin correlations) from macroscopic thermodynamic superconductivity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from mattercu.constants import validate_data_category

_PAIRING_WARNING = (
    "Exploratory finite-cluster exact diagonalization diagnostic ONLY; pair-binding energies "
    "or short-range spin correlations do NOT predict superconducting Tc in the thermodynamic limit."
)


def _sector_basis(n_orbitals: int, n_elec: int) -> tuple[list[int], dict[int, int]]:
    """Return bitmask basis states and lookup map for `n_elec` spinless fermions on `n_orbitals` modes."""
    if n_elec < 0 or n_elec > n_orbitals:
        return [], {}
    states = [sum(1 << i for i in comb) for comb in combinations(range(n_orbitals), n_elec)]
    return states, {s: idx for idx, s in enumerate(states)}


def _hop_sign(state: int, create_idx: int, annihilate_idx: int) -> float:
    """Fermionic Jordan-Wigner sign for c^+_create c_annihilate on bitmask `state`."""
    lo = min(create_idx, annihilate_idx)
    hi = max(create_idx, annihilate_idx)
    mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    n_between = (state & mask).bit_count()
    return -1.0 if (n_between % 2) else 1.0


def _diagonalize_sector(
    rows: list[int],
    cols: list[int],
    vals: list[float],
    dim: int,
    n_eigs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize real symmetric Fock matrix cleanly via dense `eigh` or sparse `eigsh`."""
    k = min(int(n_eigs), dim)
    if dim == 1:
        mat = coo_matrix((vals, (rows, cols)), shape=(1, 1), dtype=np.float64).toarray()
        return np.array([float(mat[0, 0])], dtype=np.float64), np.ones((1, 1), dtype=np.float64)
    if dim <= 512 or k >= dim - 1:
        mat = coo_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=np.float64).toarray()
        mat = 0.5 * (mat + mat.T)
        evals, evecs = np.linalg.eigh(mat)
        return evals[:k], evecs[:, :k]
    sp = coo_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsr()
    sp = 0.5 * (sp + sp.T)
    v0 = np.random.default_rng(0).standard_normal(dim)
    evals, evecs = eigsh(sp, k=k, which="SA", v0=v0)
    order = np.argsort(evals)
    return evals[order], evecs[:, order]


@dataclass
class HubbardEDResult:
    """Result container from small-cluster fermionic Hubbard / Kanamori ED."""

    ground_state_energy: float
    eigenvalues: np.ndarray
    n_up: int
    n_down: int
    hilbert_dim: int
    double_occupancy: np.ndarray            # <n_{i,up} n_{i,dn}> per spatial mode
    orbital_occupations: np.ndarray         # <n_{i}> per spatial mode
    spin_correlations: np.ndarray           # (n_modes, n_modes) <S_i . S_j>
    total_spin_squared: float               # <S_tot^2>
    pair_binding_energy: float | None = None
    d_wave_pair_correlation: float | None = None
    data_category: str = "synthetic"
    reference: str = "NickelSim fermionic small-cluster ED"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HubbardModel:
    """Single-band / extended Hubbard model with small-cluster ED (`n_sites <= 8`).

    Convention:
        H = -t sum_{<ij>,sigma} (c^+_{i,sigma} c_{j,sigma} + h.c.)
            - t' sum_{<<ij>>,sigma} (...) - t_perp sum_{interlayer,sigma} (...)
            + U sum_i n_{i,up} n_{i,dn} + V sum_{<ij>} n_i n_j
    """

    t: float
    U: float
    t_prime: float = 0.0
    V: float = 0.0
    n_sites: int = 2
    geometry: str = "chain"  # "chain", "square_2x2", "bilayer_2x2"
    t_perp: float = 0.0
    data_category: str = "synthetic"
    reference: str = "Exact small-cluster Hubbard diagonalization"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.geometry == "square_2x2" and self.n_sites == 2:
            self.n_sites = 4
        elif self.geometry == "bilayer_2x2" and self.n_sites == 2:
            self.n_sites = 8

    def _build_bonds(self) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]], list[tuple[int, int, float]]]:
        """Return `(nn_hop, nnn_hop, nn_V)` undirected bond lists."""
        n = int(self.n_sites)
        nn_hop: list[tuple[int, int, float]] = []
        nnn_hop: list[tuple[int, int, float]] = []
        if self.geometry == "chain":
            for i in range(n - 1):
                nn_hop.append((i, i + 1, float(self.t)))
            if n > 2 and abs(self.t_prime) > 1e-14:
                for i in range(n - 2):
                    nnn_hop.append((i, i + 2, float(self.t_prime)))
        elif self.geometry == "square_2x2":
            if n != 4:
                raise ValueError("geometry='square_2x2' requires n_sites=4.")
            for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
                nn_hop.append((a, b, float(self.t)))
            if abs(self.t_prime) > 1e-14:
                for a, b in ((0, 3), (1, 2)):
                    nnn_hop.append((a, b, float(self.t_prime)))
        elif self.geometry == "bilayer_2x2":
            if n != 8:
                raise ValueError("geometry='bilayer_2x2' requires n_sites=8.")
            for offset in (0, 4):
                for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
                    nn_hop.append((offset + a, offset + b, float(self.t)))
                if abs(self.t_prime) > 1e-14:
                    for a, b in ((0, 3), (1, 2)):
                        nnn_hop.append((offset + a, offset + b, float(self.t_prime)))
            if abs(self.t_perp) > 1e-14:
                for k in range(4):
                    nn_hop.append((k, k + 4, float(self.t_perp)))
        else:
            raise ValueError(f"Unknown Hubbard geometry '{self.geometry}'.")
        nn_v = [(a, b, float(self.V)) for a, b, _ in nn_hop if abs(self.V) > 1e-14]
        return nn_hop, nnn_hop, nn_v

    def _solve_sector(self, n_up: int, n_down: int, n_eigenvalues: int) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
        n = int(self.n_sites)
        up_states, up_map = _sector_basis(n, n_up)
        dn_states, dn_map = _sector_basis(n, n_down)
        n_u, n_d = len(up_states), len(dn_states)
        dim = n_u * n_d
        if dim == 0:
            raise ValueError(f"Empty Hilbert space for n_sites={n}, n_up={n_up}, n_down={n_down}.")

        nn_hop, nnn_hop, nn_v = self._build_bonds()
        hops = nn_hop + nnn_hop

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        # Diagonal Hubbard U + extended V terms
        for iu, bu in enumerate(up_states):
            for idn, bd in enumerate(dn_states):
                idx = iu * n_d + idn
                diag = float(self.U) * float((bu & bd).bit_count())
                if nn_v:
                    for a, b, v_val in nn_v:
                        na = ((bu >> a) & 1) + ((bd >> a) & 1)
                        nb = ((bu >> b) & 1) + ((bd >> b) & 1)
                        diag += v_val * float(na * nb)
                if abs(diag) > 1e-15:
                    rows.append(idx)
                    cols.append(idx)
                    vals.append(diag)

        # Up-spin hopping: -t (c^+_a c_b + c^+_b c_a)
        for iu, bu in enumerate(up_states):
            for a, b, t_val in hops:
                for p, q in ((a, b), (b, a)):
                    if ((bu >> q) & 1) and not ((bu >> p) & 1):
                        new_bu = (bu ^ (1 << q)) | (1 << p)
                        ju = up_map[new_bu]
                        sgn = _hop_sign(bu, p, q)
                        val = -float(t_val) * sgn
                        base_r = ju * n_d
                        base_c = iu * n_d
                        for idn in range(n_d):
                            rows.append(base_r + idn)
                            cols.append(base_c + idn)
                            vals.append(val)

        # Down-spin hopping
        for idn, bd in enumerate(dn_states):
            for a, b, t_val in hops:
                for p, q in ((a, b), (b, a)):
                    if ((bd >> q) & 1) and not ((bd >> p) & 1):
                        new_bd = (bd ^ (1 << q)) | (1 << p)
                        jdn = dn_map[new_bd]
                        sgn = _hop_sign(bd, p, q)
                        val = -float(t_val) * sgn
                        for iu in range(n_u):
                            rows.append(iu * n_d + jdn)
                            cols.append(iu * n_d + idn)
                            vals.append(val)

        evals, evecs = _diagonalize_sector(rows, cols, vals, dim, n_eigenvalues)
        return evals, evecs, up_states, dn_states

    def _compute_observables(
        self,
        psi: np.ndarray,
        up_states: list[int],
        dn_states: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        n = int(self.n_sites)
        n_u, n_d = len(up_states), len(dn_states)
        up_map = {s: i for i, s in enumerate(up_states)}
        dn_map = {s: i for i, s in enumerate(dn_states)}

        prob = np.abs(psi) ** 2
        prob_2d = prob.reshape(n_u, n_d)
        psi_2d = psi.reshape(n_u, n_d)

        docc = np.zeros(n, dtype=np.float64)
        occ = np.zeros(n, dtype=np.float64)
        s_corr = np.zeros((n, n), dtype=np.float64)

        bu_arr = np.array(up_states, dtype=np.int64)[:, None]
        bd_arr = np.array(dn_states, dtype=np.int64)[None, :]
        nu_bits = [(bu_arr >> i) & 1 for i in range(n)]
        nd_bits = [(bd_arr >> i) & 1 for i in range(n)]
        sz_bits = [0.5 * (nu_bits[i] - nd_bits[i]) for i in range(n)]

        for i in range(n):
            docc[i] = float(np.sum(prob_2d * (nu_bits[i] * nd_bits[i])))
            occ[i] = float(np.sum(prob_2d * (nu_bits[i] + nd_bits[i])))

        # <Sz_i Sz_j> and 0.5*(<S+_i S-_j> + <S-_i S+_j>)
        for i in range(n):
            for j in range(i, n):
                zz = float(np.sum(prob_2d * (sz_bits[i] * sz_bits[j])))
                if i == j:
                    # S_i^2 = (3/4) (n_up + n_dn - 2 n_up n_dn)
                    xy = float(0.5 * np.sum(prob_2d * (nu_bits[i] * (1 - nd_bits[i]) + nd_bits[i] * (1 - nu_bits[i]))))
                    val = zz + xy
                else:
                    # 0.5 * <psi | c^+_{i,up} c_{i,dn} c^+_{j,dn} c_{j,up} + h.c. | psi>
                    # Note: c^+_{i,up} c_{j,up} c^+_{j,dn} c_{i,dn} has extra -1 when reordering across S_j^-/S_i^+?
                    # Exact check: S^+_i S^-_j = c^+_{i,up} c_{i,dn} c^+_{j,dn} c_{j,up}
                    #   = - c^+_{i,up} c_{j,up} c^+_{j,dn} c_{i,dn}  (Wait: c_{i,dn} c^+_{j,dn} = - c^+_{j,dn} c_{i,dn},
                    #   then moving c^+_{j,dn}c_{i,dn} past c_{j,up} is 2 operators => +1! So overall -1!)
                    sp_sm = 0.0
                    for iu, bu in enumerate(up_states):
                        if ((bu >> j) & 1) and not ((bu >> i) & 1):
                            ju = up_map[(bu ^ (1 << j)) | (1 << i)]
                            su = _hop_sign(bu, i, j)
                            for idn, bd in enumerate(dn_states):
                                if ((bd >> i) & 1) and not ((bd >> j) & 1):
                                    jdn = dn_map[(bd ^ (1 << i)) | (1 << j)]
                                    sd = _hop_sign(bd, j, i)
                                    # Coefficient of S^+_i S^-_j is -su * sd!
                                    sp_sm += (-su * sd) * float(psi_2d[ju, jdn] * psi_2d[iu, idn])
                    val = zz + sp_sm  # already 0.5 * 2 * Re<S+_i S-_j> = Re<S+_i S-_j> for real GS
                s_corr[i, j] = val
                s_corr[j, i] = val

        total_s2 = float(np.sum(s_corr))
        return docc, occ, s_corr, total_s2

    def _compute_pair_correlation(
        self,
        psi: np.ndarray,
        up_states: list[int],
        dn_states: list[int],
        n_up: int,
        n_down: int,
        pair_bonds: Sequence[tuple[int, int, float]],
    ) -> float:
        """Compute exact static singlet pair correlation <psi | Delta^+ Delta | psi>."""
        if n_up < 1 or n_down < 1 or not pair_bonds:
            return 0.0
        n = int(self.n_sites)
        up_m1_states, up_m1_map = _sector_basis(n, n_up - 1)
        dn_m1_states, dn_m1_map = _sector_basis(n, n_down - 1)
        n_u1, n_d1 = len(up_m1_states), len(dn_m1_states)
        psi_2d = psi.reshape(len(up_states), len(dn_states))
        out_2d = np.zeros((n_u1, n_d1), dtype=np.float64)
        inv_s2 = 1.0 / np.sqrt(2.0)

        for i, j, weight in pair_bonds:
            # Delta_ij = (w / sqrt(2)) * (c_{j,dn} c_{i,up} + c_{i,dn} c_{j,up})
            for a, b in ((i, j), (j, i)):
                w_eff = float(weight) * inv_s2
                u_transitions: list[tuple[int, int, float]] = []
                for iu, bu in enumerate(up_states):
                    if (bu >> a) & 1:
                        ju = up_m1_map[bu ^ (1 << a)]
                        su = -1.0 if ((bu & ((1 << a) - 1)).bit_count() % 2) else 1.0
                        u_transitions.append((iu, ju, su))
                if not u_transitions:
                    continue
                for idn, bd in enumerate(dn_states):
                    if (bd >> b) & 1:
                        jdn = dn_m1_map[bd ^ (1 << b)]
                        sd = -1.0 if ((bd & ((1 << b) - 1)).bit_count() % 2) else 1.0
                        c_dn = w_eff * sd
                        for iu, ju, su in u_transitions:
                            out_2d[ju, jdn] += (c_dn * su) * psi_2d[iu, idn]

        return float(np.sum(out_2d ** 2))

    def solve(
        self,
        n_up: int | None = None,
        n_down: int | None = None,
        n_eigenvalues: int = 4,
        backend: str = "ed",
        compute_pair_binding: bool = False,
    ) -> HubbardEDResult:
        """Exact diagonalization on small clusters (`n_sites <= 8`, `backend='ed'`)."""
        if backend != "ed":
            raise NotImplementedError(
                f"Backend '{backend}' requires external many-body solvers (TRIQS/DCore/ITensor). "
                "Use `backend='ed'` for exact small-cluster diagonalization (`n_sites <= 8`)."
            )
        n = int(self.n_sites)
        if n > 8:
            raise NotImplementedError(
                f"Exact diagonalization is restricted to small clusters (`n_sites <= 8`, got {n}). "
                "Larger lattice Hubbard models require external DMFT/DMRG/QMC backends."
            )

        nu = (n // 2) if n_up is None else int(n_up)
        nd = (n - nu) if n_down is None else int(n_down)
        evals, evecs, up_states, dn_states = self._solve_sector(nu, nd, n_eigenvalues)
        docc, occ, s_corr, total_s2 = self._compute_observables(evecs[:, 0], up_states, dn_states)

        pair_bind: float | None = None
        if compute_pair_binding and nu >= 1 and nd >= 1:
            e_n = float(evals[0])
            e_nm2 = float(self._solve_sector(nu - 1, nd - 1, 1)[0][0])
            e_nm1 = min(
                float(self._solve_sector(nu - 1, nd, 1)[0][0]),
                float(self._solve_sector(nu, nd - 1, 1)[0][0]),
            )
            pair_bind = e_n + e_nm2 - 2.0 * e_nm1

        d_wave_corr: float | None = None
        extra_meta: dict[str, Any] = {
            "scientific_warning": _PAIRING_WARNING,
            "geometry": self.geometry,
            "n_sites": n,
        }
        if nu >= 1 and nd >= 1:
            if self.geometry == "square_2x2":
                d_bonds = [(0, 1, 0.5), (2, 3, 0.5), (0, 2, -0.5), (1, 3, -0.5)]
                d_wave_corr = self._compute_pair_correlation(evecs[:, 0], up_states, dn_states, nu, nd, d_bonds)
            elif self.geometry == "bilayer_2x2":
                w8 = 1.0 / np.sqrt(8.0)
                d_bonds = [
                    (0, 1, w8), (2, 3, w8), (0, 2, -w8), (1, 3, -w8),
                    (4, 5, w8), (6, 7, w8), (4, 6, -w8), (5, 7, -w8),
                ]
                d_wave_corr = self._compute_pair_correlation(evecs[:, 0], up_states, dn_states, nu, nd, d_bonds)
                rung_bonds = [(k, k + 4, 0.5) for k in range(4)]
                extra_meta["interlayer_pair_correlation"] = self._compute_pair_correlation(
                    evecs[:, 0], up_states, dn_states, nu, nd, rung_bonds
                )
            elif self.geometry == "chain" and n >= 2:
                nn_bonds = [(i, i + 1, 1.0 / np.sqrt(float(n - 1))) for i in range(n - 1)]
                extra_meta["nn_singlet_pair_correlation"] = self._compute_pair_correlation(
                    evecs[:, 0], up_states, dn_states, nu, nd, nn_bonds
                )

        return HubbardEDResult(
            ground_state_energy=float(evals[0]),
            eigenvalues=evals,
            n_up=nu,
            n_down=nd,
            hilbert_dim=len(up_states) * len(dn_states),
            double_occupancy=docc,
            orbital_occupations=occ,
            spin_correlations=s_corr,
            total_spin_squared=total_s2,
            pair_binding_energy=pair_bind,
            d_wave_pair_correlation=d_wave_corr,
            data_category=self.data_category,
            reference=self.reference,
            metadata=extra_meta,
        )


@dataclass
class MultiOrbitalHubbardModel:
    """Multi-orbital Kanamori Hubbard model with small-cluster ED (`n_sites * n_orb <= 6`).

    Supports rotationally invariant intra-site Kanamori Coulomb interaction
    `(U, U' = U - 2 JH, JH)` plus optional crystal field and orbital-resolved hopping.
    """

    U: float
    JH: float
    orbitals: tuple[str, ...] = ("dx2-y2", "dz2")
    crystal_field_ev: np.ndarray | Sequence[float] | None = None
    t_hopping: np.ndarray | None = None
    n_sites: int = 1
    data_category: str = "synthetic"
    reference: str = "Exact multi-orbital Kanamori small-cluster ED"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        self.orbitals = tuple(self.orbitals)

    def _mode_index(self, site: int, orb: int) -> int:
        return site * len(self.orbitals) + orb

    def solve(
        self,
        n_up: int | None = None,
        n_down: int | None = None,
        n_eigenvalues: int = 6,
        backend: str = "ed",
    ) -> HubbardEDResult:
        """Solve the multi-orbital Kanamori Hamiltonian in `(n_up, n_down)` sector via ED."""
        if backend != "ed":
            raise NotImplementedError(
                f"Backend '{backend}' is external (DFT+DMFT / EDRIXS / DCore); use `backend='ed'` "
                "for exact small-cluster Kanamori diagonalization (`n_sites * n_orb <= 6`)."
            )
        n_orb = len(self.orbitals)
        n_sites = int(self.n_sites)
        n_modes = n_sites * n_orb
        if n_modes > 6:
            raise NotImplementedError(
                f"MultiOrbitalHubbardModel ED supports `n_sites * n_orb <= 6` (got {n_modes}). "
                "Use TRIQS/EDRIXS for larger multi-orbital clusters."
            )

        nu = n_modes // 2 if n_up is None else int(n_up)
        nd = n_modes // 2 if n_down is None else int(n_down)
        up_states, up_map = _sector_basis(n_modes, nu)
        dn_states, dn_map = _sector_basis(n_modes, nd)
        n_u, n_d = len(up_states), len(dn_states)
        dim = n_u * n_d
        if dim == 0:
            raise ValueError(f"Empty Hilbert space for n_modes={n_modes}, n_up={nu}, n_down={nd}.")

        u_val = float(self.U)
        jh_val = float(self.JH)
        u_prime = u_val - 2.0 * jh_val

        # One-body matrix h1[m1, m2] of shape (n_modes, n_modes)
        h1 = np.zeros((n_modes, n_modes), dtype=np.float64)
        if self.crystal_field_ev is not None:
            cf = np.asarray(self.crystal_field_ev, dtype=np.float64)
            if cf.shape == (n_orb,):
                cf_mat = np.diag(cf)
            elif cf.shape == (n_orb, n_orb):
                cf_mat = cf
            else:
                raise ValueError(f"crystal_field_ev must match {n_orb} orbitals, got {cf.shape}")
            for s in range(n_sites):
                sl = slice(s * n_orb, (s + 1) * n_orb)
                h1[sl, sl] += cf_mat
        if self.t_hopping is not None:
            t_arr = np.asarray(self.t_hopping, dtype=np.float64)
            if t_arr.shape != (n_modes, n_modes):
                raise ValueError(f"t_hopping must have shape ({n_modes}, {n_modes}), got {t_arr.shape}")
            h1 += t_arr
        h1 = 0.5 * (h1 + h1.T)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        # 1. Diagonal terms: on-site crystal field, Kanamori U, U', and -JH * (n_{m,s} n_{m',s})
        for iu, bu in enumerate(up_states):
            for idn, bd in enumerate(dn_states):
                idx = iu * n_d + idn
                diag = 0.0
                for a in range(n_modes):
                    na_u = (bu >> a) & 1
                    na_d = (bd >> a) & 1
                    diag += h1[a, a] * float(na_u + na_d)
                    diag += u_val * float(na_u * na_d)
                for s in range(n_sites):
                    for m1 in range(n_orb):
                        i1 = self._mode_index(s, m1)
                        n1u, n1d = (bu >> i1) & 1, (bd >> i1) & 1
                        for m2 in range(m1 + 1, n_orb):
                            i2 = self._mode_index(s, m2)
                            n2u, n2d = (bu >> i2) & 1, (bd >> i2) & 1
                            diag += (u_prime - jh_val) * float(n1u * n2u + n1d * n2d)
                            diag += u_prime * float(n1u * n2d + n1d * n2u)
                if abs(diag) > 1e-15:
                    rows.append(idx)
                    cols.append(idx)
                    vals.append(diag)

        # 2. One-body off-diagonal hopping / crystal-field terms
        for p in range(n_modes):
            for q in range(n_modes):
                if p == q or abs(h1[p, q]) < 1e-15:
                    continue
                val_pq = float(h1[p, q])
                for iu, bu in enumerate(up_states):
                    if ((bu >> q) & 1) and not ((bu >> p) & 1):
                        ju = up_map[(bu ^ (1 << q)) | (1 << p)]
                        v = val_pq * _hop_sign(bu, p, q)
                        for idn in range(n_d):
                            rows.append(ju * n_d + idn)
                            cols.append(iu * n_d + idn)
                            vals.append(v)
                for idn, bd in enumerate(dn_states):
                    if ((bd >> q) & 1) and not ((bd >> p) & 1):
                        jdn = dn_map[(bd ^ (1 << q)) | (1 << p)]
                        v = val_pq * _hop_sign(bd, p, q)
                        for iu in range(n_u):
                            rows.append(iu * n_d + jdn)
                            cols.append(iu * n_d + idn)
                            vals.append(v)

        # 3. Off-diagonal Kanamori terms per site:
        #    Spin-flip: +JH * c^+_{m1,up} c_{m2,up} c^+_{m2,dn} c_{m1,dn}
        #    Pair hopping: +JH * c^+_{m1,up} c_{m2,up} c^+_{m1,dn} c_{m2,dn}
        if abs(jh_val) > 1e-15:
            for s in range(n_sites):
                for m1 in range(n_orb):
                    for m2 in range(n_orb):
                        if m1 == m2:
                            continue
                        i1 = self._mode_index(s, m1)
                        i2 = self._mode_index(s, m2)
                        for iu, bu in enumerate(up_states):
                            if not (((bu >> i2) & 1) and not ((bu >> i1) & 1)):
                                continue
                            ju = up_map[(bu ^ (1 << i2)) | (1 << i1)]
                            su = _hop_sign(bu, i1, i2)
                            for idn, bd in enumerate(dn_states):
                                # Spin-flip: down moves i1 -> i2
                                if ((bd >> i1) & 1) and not ((bd >> i2) & 1):
                                    jdn = dn_map[(bd ^ (1 << i1)) | (1 << i2)]
                                    sd = _hop_sign(bd, i2, i1)
                                    rows.append(ju * n_d + jdn)
                                    cols.append(iu * n_d + idn)
                                    vals.append(jh_val * su * sd)
                                # Pair hopping: down moves i2 -> i1
                                if ((bd >> i2) & 1) and not ((bd >> i1) & 1):
                                    jdn = dn_map[(bd ^ (1 << i2)) | (1 << i1)]
                                    sd = _hop_sign(bd, i1, i2)
                                    rows.append(ju * n_d + jdn)
                                    cols.append(iu * n_d + idn)
                                    vals.append(jh_val * su * sd)

        evals, evecs = _diagonalize_sector(rows, cols, vals, dim, n_eigenvalues)
        # Reuse observable helper over `n_modes` spin-orbitals
        dummy = HubbardModel(t=0.0, U=0.0, n_sites=n_modes)
        docc, occ, s_corr, total_s2 = dummy._compute_observables(evecs[:, 0], up_states, dn_states)

        return HubbardEDResult(
            ground_state_energy=float(evals[0]),
            eigenvalues=evals,
            n_up=nu,
            n_down=nd,
            hilbert_dim=dim,
            double_occupancy=docc,
            orbital_occupations=occ,
            spin_correlations=s_corr,
            total_spin_squared=total_s2,
            data_category=self.data_category,
            reference=self.reference,
            metadata={
                "scientific_warning": _PAIRING_WARNING,
                "n_sites": n_sites,
                "orbitals": list(self.orbitals),
            },
        )
