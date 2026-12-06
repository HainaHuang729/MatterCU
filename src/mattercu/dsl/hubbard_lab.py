"""DSL1 attractive/repulsive Hubbard exact diagonalization, pair correlations, and Shiba SC=CDW checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from mattercu.hamiltonian.hubbard import HubbardEDResult, HubbardModel, _hop_sign, _sector_basis

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


@dataclass(frozen=True)
class ExactFermionCluster:
    """Small fermionic cluster (`n_sites <= 4` full Fock, `n_sites <= 8` sector ED) with Peierls flux."""

    name: str
    n_sites: int
    bonds: tuple[tuple[int, int, float, float], ...]  # (i, j, t_ij, dx_ij = x_j - x_i)
    bipartite_parity: tuple[int, ...]
    U: float = -4.0
    disorder_potentials: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.n_sites > 6:
            raise ValueError(
                f"ExactFermionCluster full-Fock helper intended for n_sites <= 6, got {self.n_sites}"
            )
        if len(self.bipartite_parity) != self.n_sites:
            raise ValueError("bipartite_parity length must equal n_sites")
        if self.disorder_potentials is not None and len(self.disorder_potentials) != self.n_sites:
            raise ValueError("disorder_potentials length must equal n_sites")

    @classmethod
    def from_geometry(
        cls,
        geometry: str,
        *,
        t: float = 1.0,
        t_perp: float = 0.0,
        U: float = -4.0,
        disorder_potentials: Sequence[float] | None = None,
    ) -> ExactFermionCluster:
        t_f = float(t)
        tp_f = float(t_perp)
        pots = None if disorder_potentials is None else tuple(float(v) for v in disorder_potentials)
        if geometry == "dimer_2site":
            return cls(
                name="dimer_2site",
                n_sites=2,
                bonds=((0, 1, t_f, 1.0),),
                bipartite_parity=(0, 1),
                U=float(U),
                disorder_potentials=pots,
            )
        if geometry == "ring_4site":
            return cls(
                name="ring_4site",
                n_sites=4,
                bonds=(
                    (0, 1, t_f, 1.0),
                    (1, 2, t_f, 1.0),
                    (2, 3, t_f, 1.0),
                    (3, 0, t_f, 1.0),
                ),
                bipartite_parity=(0, 1, 0, 1),
                U=float(U),
                disorder_potentials=pots,
            )
        if geometry == "square_2x2_obc":
            return cls(
                name="square_2x2_obc",
                n_sites=4,
                bonds=(
                    (0, 1, t_f, 1.0),
                    (2, 3, t_f, 1.0),
                    (0, 2, t_f, 0.0),
                    (1, 3, t_f, 0.0),
                ),
                bipartite_parity=(0, 1, 1, 0),
                U=float(U),
                disorder_potentials=pots,
            )
        if geometry == "bilayer_2site":
            bonds: list[tuple[int, int, float, float]] = [
                (0, 1, t_f, 1.0),
                (2, 3, t_f, 1.0),
            ]
            if abs(tp_f) > 0.0:
                bonds.extend([(0, 2, tp_f, 0.0), (1, 3, tp_f, 0.0)])
            return cls(
                name="bilayer_2site",
                n_sites=4,
                bonds=tuple(bonds),
                bipartite_parity=(0, 1, 1, 0),
                U=float(U),
                disorder_potentials=pots,
            )
        raise ValueError(f"Unknown cluster geometry '{geometry}'")

    def solve_sector(
        self,
        n_up: int,
        n_down: int,
        *,
        mu: float = 0.0,
        a_x: float = 0.0,
    ) -> dict[str, Any]:
        """Diagonalize exact `(n_up, n_down)` sector with optional chemical potential mu and Peierls flux."""
        n = int(self.n_sites)
        up_states, up_map = _sector_basis(n, int(n_up))
        dn_states, dn_map = _sector_basis(n, int(n_down))
        n_u, n_d = len(up_states), len(dn_states)
        dim = n_u * n_d
        if dim == 0:
            raise ValueError(f"Empty sector ({n_up}, {n_down}) on {n} sites")

        dtype = np.complex128 if abs(a_x) > 1e-15 else np.float64
        ham = np.zeros((dim, dim), dtype=dtype)
        kx_diamag = np.zeros((dim, dim), dtype=np.float64)
        jx_op = np.zeros((dim, dim), dtype=np.complex128)
        pots = self.disorder_potentials if self.disorder_potentials is not None else (0.0,) * n

        # Diagonal terms: U n_{i,up} n_{i,dn} + (V_i - mu) (n_{i,up} + n_{i,dn})
        for iu, bu in enumerate(up_states):
            for idn, bd in enumerate(dn_states):
                idx = iu * n_d + idn
                diag = float(self.U) * float((bu & bd).bit_count())
                for site in range(n):
                    n_occ = ((bu >> site) & 1) + ((bd >> site) & 1)
                    if n_occ:
                        diag += (pots[site] - float(mu)) * float(n_occ)
                ham[idx, idx] = diag

        # Spin-up hoppings
        for iu, bu in enumerate(up_states):
            for i, j, t_val, dx in self.bonds:
                phase_fwd = np.exp(1j * float(a_x) * float(dx)) if abs(a_x) > 1e-15 else 1.0
                # j <- i (displacement +dx): c^+_j c_i
                if ((bu >> i) & 1) and not ((bu >> j) & 1):
                    ju = up_map[(bu ^ (1 << i)) | (1 << j)]
                    sgn = _hop_sign(bu, j, i)
                    amp_h = -float(t_val) * phase_fwd * sgn
                    amp_j = -1j * float(t_val) * float(dx) * sgn
                    amp_k = float(t_val) * (float(dx) ** 2) * sgn
                    for idn in range(n_d):
                        r, c = ju * n_d + idn, iu * n_d + idn
                        ham[r, c] += amp_h if dtype is np.complex128 else float(np.real(amp_h))
                        jx_op[r, c] += amp_j
                        kx_diamag[r, c] += amp_k
                # i <- j (displacement -dx): c^+_i c_j
                if ((bu >> j) & 1) and not ((bu >> i) & 1):
                    ju = up_map[(bu ^ (1 << j)) | (1 << i)]
                    sgn = _hop_sign(bu, i, j)
                    amp_h = -float(t_val) * np.conj(phase_fwd) * sgn
                    amp_j = +1j * float(t_val) * float(dx) * sgn
                    amp_k = float(t_val) * (float(dx) ** 2) * sgn
                    for idn in range(n_d):
                        r, c = ju * n_d + idn, iu * n_d + idn
                        ham[r, c] += amp_h if dtype is np.complex128 else float(np.real(amp_h))
                        jx_op[r, c] += amp_j
                        kx_diamag[r, c] += amp_k

        # Spin-down hoppings
        for idn, bd in enumerate(dn_states):
            for i, j, t_val, dx in self.bonds:
                phase_fwd = np.exp(1j * float(a_x) * float(dx)) if abs(a_x) > 1e-15 else 1.0
                if ((bd >> i) & 1) and not ((bd >> j) & 1):
                    jdn = dn_map[(bd ^ (1 << i)) | (1 << j)]
                    sgn = _hop_sign(bd, j, i)
                    amp_h = -float(t_val) * phase_fwd * sgn
                    amp_j = -1j * float(t_val) * float(dx) * sgn
                    amp_k = float(t_val) * (float(dx) ** 2) * sgn
                    for iu in range(n_u):
                        r, c = iu * n_d + jdn, iu * n_d + idn
                        ham[r, c] += amp_h if dtype is np.complex128 else float(np.real(amp_h))
                        jx_op[r, c] += amp_j
                        kx_diamag[r, c] += amp_k
                if ((bd >> j) & 1) and not ((bd >> i) & 1):
                    jdn = dn_map[(bd ^ (1 << j)) | (1 << i)]
                    sgn = _hop_sign(bd, i, j)
                    amp_h = -float(t_val) * np.conj(phase_fwd) * sgn
                    amp_j = +1j * float(t_val) * float(dx) * sgn
                    amp_k = float(t_val) * (float(dx) ** 2) * sgn
                    for iu in range(n_u):
                        r, c = iu * n_d + jdn, iu * n_d + idn
                        ham[r, c] += amp_h if dtype is np.complex128 else float(np.real(amp_h))
                        jx_op[r, c] += amp_j
                        kx_diamag[r, c] += amp_k

        ham = 0.5 * (ham + ham.conj().T)
        with threadpool_limits(limits=1):
            evals, evecs = np.linalg.eigh(ham)

        return {
            "n_up": int(n_up),
            "n_down": int(n_down),
            "up_states": up_states,
            "dn_states": dn_states,
            "evals": evals,
            "evecs": evecs,
            "jx_op": jx_op,
            "kx_diamag_op": kx_diamag,
        }

    def solve_all_sectors(self, *, mu: float = 0.0, a_x: float = 0.0) -> list[dict[str, Any]]:
        """Solve every `(n_up, n_down)` particle sector of the full Fock space."""
        sectors = []
        for nu in range(self.n_sites + 1):
            for nd in range(self.n_sites + 1):
                sectors.append(self.solve_sector(nu, nd, mu=mu, a_x=a_x))
        return sectors

    def sector_pair_cdw_matrices(self, sector: dict[str, Any]) -> dict[str, np.ndarray]:
        """Compute diagonal expectation vectors across eigenstates for docc, occ, P_ij, and CDW."""
        n = int(self.n_sites)
        up_states = sector["up_states"]
        dn_states = sector["dn_states"]
        evecs = sector["evecs"]
        n_u, n_d = len(up_states), len(dn_states)
        dim = n_u * n_d
        n_states = eval_count = evecs.shape[1]

        bu_arr = np.asarray(up_states, dtype=np.int64)[:, None]
        bd_arr = np.asarray(dn_states, dtype=np.int64)[None, :]
        probs = (np.abs(evecs) ** 2).T.reshape(n_states, n_u, n_d)

        docc_states = np.zeros((n_states, n), dtype=np.float64)
        occ_states = np.zeros((n_states, n), dtype=np.float64)
        cdw_stagger_states = np.zeros(n_states, dtype=np.float64)
        parity = np.asarray([(-1.0) ** p for p in self.bipartite_parity], dtype=np.float64)

        delta_n_mat = np.zeros((n_u, n_d, n), dtype=np.float64)
        for i in range(n):
            nu_b = ((bu_arr >> i) & 1).astype(np.float64)
            nd_b = ((bd_arr >> i) & 1).astype(np.float64)
            docc_states[:, i] = np.sum(probs * (nu_b * nd_b)[None, :, :], axis=(1, 2))
            occ_i = nu_b + nd_b
            occ_states[:, i] = np.sum(probs * occ_i[None, :, :], axis=(1, 2))
            delta_n_mat[:, :, i] = occ_i - 1.0

        # CDW staggered structure factor: 0.5 / N * < (sum_i (-1)^p_i (n_i - 1))^2 >
        stagger_n_diag = np.sum(delta_n_mat * parity[None, None, :], axis=2)
        cdw_op_diag = 0.5 * (stagger_n_diag**2) / float(n)
        cdw_stagger_states[:] = np.sum(probs * cdw_op_diag[None, :, :], axis=(1, 2))

        # S-wave pairing matrix P_ij = 0.5 <Delta^+_i Delta_j + Delta^+_j Delta_i> across states
        p_mat_states = np.zeros((eval_count, n, n), dtype=np.float64)
        n_up = int(sector["n_up"])
        n_dn = int(sector["n_down"])
        psi_fock = evecs.reshape(dim, n_states)

        # Diagonal i == j: 0.5 <n_{i,up} n_{i,dn} + (1 - n_{i,up})(1 - n_{i,dn})>
        for i in range(n):
            nu_b = ((bu_arr >> i) & 1).astype(np.float64)
            nd_b = ((bd_arr >> i) & 1).astype(np.float64)
            diag_ii = 0.5 * (nu_b * nd_b + (1.0 - nu_b) * (1.0 - nd_b))
            p_mat_states[:, i, i] = np.sum(probs * diag_ii[None, :, :], axis=(1, 2))

        # Off-diagonal i != j via intermediate (n_up - 1, n_dn - 1) sector
        if n_up >= 1 and n_dn >= 1:
            up_m1, up_m1_map = _sector_basis(n, n_up - 1)
            dn_m1, dn_m1_map = _sector_basis(n, n_dn - 1)
            # Build matrix D_i |psi> in (n_up-1, n_dn-1) sector for each site i:
            # Delta_i = c_{i,dn} c_{i,up}.
            dim_m1 = len(up_m1) * len(dn_m1)
            acted = np.zeros((n, dim_m1, n_states), dtype=evecs.dtype)
            n_d1 = len(dn_m1)
            for i in range(n):
                u_pairs: list[tuple[int, int, float]] = []
                for iu, bu in enumerate(up_states):
                    if (bu >> i) & 1:
                        ju = up_m1_map[bu ^ (1 << i)]
                        su = -1.0 if ((bu & ((1 << i) - 1)).bit_count() % 2) else 1.0
                        u_pairs.append((iu, ju, su))
                d_pairs: list[tuple[int, int, float]] = []
                for idn, bd in enumerate(dn_states):
                    if (bd >> i) & 1:
                        jdn = dn_m1_map[bd ^ (1 << i)]
                        sd = -1.0 if ((bd & ((1 << i) - 1)).bit_count() % 2) else 1.0
                        d_pairs.append((idn, jdn, sd))
                psi_2d = psi_fock.reshape(n_u, n_d, n_states)
                out_2d = np.zeros((len(up_m1), n_d1, n_states), dtype=evecs.dtype)
                for iu, ju, su in u_pairs:
                    for idn, jdn, sd in d_pairs:
                        out_2d[ju, jdn, :] += (su * sd) * psi_2d[iu, idn, :]
                acted[i] = out_2d.reshape(dim_m1, n_states)
            for i in range(n):
                for j in range(i + 1, n):
                    # <Delta_i^+ Delta_j> = v_i^H v_j
                    val = np.real(np.sum(np.conj(acted[i]) * acted[j], axis=0))
                    p_mat_states[:, i, j] = val
                    p_mat_states[:, j, i] = val

        pair_sf_states = np.sum(p_mat_states, axis=(1, 2)) / float(n)
        return {
            "docc_states": docc_states,
            "occ_states": occ_states,
            "p_mat_states": p_mat_states,
            "pair_sf_states": pair_sf_states,
            "cdw_stagger_states": cdw_stagger_states,
        }

    def thermal_ensemble_observables(
        self,
        *,
        temp: float,
        ensemble_mode: str = "canonical_fixed_n",
        n_up: int | None = None,
        n_down: int | None = None,
        mu: float = 0.0,
        a_x: float = 0.0,
    ) -> dict[str, Any]:
        """Compute exact finite-T thermal averages in canonical or grand-canonical ensemble."""
        t_val = float(temp)
        if t_val <= 0.0:
            raise ValueError("temp must be > 0 for finite-T ensemble")
        beta = 1.0 / t_val
        sectors = (
            [self.solve_sector(int(n_up), int(n_down), mu=0.0, a_x=a_x)]
            if ensemble_mode == "canonical_fixed_n"
            else self.solve_all_sectors(mu=mu, a_x=a_x)
        )
        all_evals = np.concatenate([s["evals"] for s in sectors])
        e_min = float(np.min(all_evals))
        weights_list = []
        obs_list = []
        z_tot = 0.0
        for s in sectors:
            w = np.exp(-beta * (s["evals"] - e_min))
            z_tot += float(np.sum(w))
            weights_list.append(w)
            obs_list.append(self.sector_pair_cdw_matrices(s))

        n = int(self.n_sites)
        mean_energy = 0.0
        mean_n = 0.0
        mean_docc = 0.0
        mean_p_mat = np.zeros((n, n), dtype=np.float64)
        mean_ps = 0.0
        mean_cdw = 0.0
        for s, w, obs in zip(sectors, weights_list, obs_list):
            p = w / z_tot
            mean_energy += float(np.dot(p, s["evals"]))
            mean_n += float(np.sum(p)) * float(s["n_up"] + s["n_down"])
            mean_docc += float(np.dot(p, np.mean(obs["docc_states"], axis=1)))
            mean_p_mat += np.tensordot(p, obs["p_mat_states"], axes=(0, 0))
            mean_ps += float(np.dot(p, obs["pair_sf_states"]))
            mean_cdw += float(np.dot(p, obs["cdw_stagger_states"]))

        free_energy = e_min - t_val * float(np.log(z_tot))
        return {
            "free_energy": float(free_energy),
            "internal_energy": float(mean_energy),
            "mean_n": float(mean_n),
            "filling_per_site": float(mean_n / float(n)),
            "mean_double_occupancy": float(mean_docc),
            "pair_matrix": mean_p_mat,
            "pair_structure_factor": float(mean_ps),
            "cdw_staggered_sf": float(mean_cdw),
        }

    def grand_canonical_mu_for_filling(
        self,
        *,
        target_n_electrons: float,
        temp: float,
        a_x: float = 0.0,
    ) -> float:
        """Solve mu such that grand-canonical <N>_T == target_n_electrons."""
        if abs(float(target_n_electrons) - float(self.n_sites)) < 1e-12 and self.disorder_potentials is None:
            return 0.5 * float(self.U)
        # Solve using exact eigenvalues only (no pair matrix recomputation during root search)
        t_val = float(temp)
        beta = 1.0 / t_val
        base_sectors = self.solve_all_sectors(mu=0.0, a_x=a_x)

        def n_minus_target(mu_cand: float) -> float:
            e_shifts = [s["evals"] - float(mu_cand) * float(s["n_up"] + s["n_down"]) for s in base_sectors]
            e0 = min(float(np.min(es)) for es in e_shifts)
            z = 0.0
            n_sum = 0.0
            for s, es in zip(base_sectors, e_shifts):
                ws = float(np.sum(np.exp(-beta * (es - e0))))
                z += ws
                n_sum += ws * float(s["n_up"] + s["n_down"])
            return (n_sum / z) - float(target_n_electrons)

        lo, hi = min(-6.0, float(self.U) - 4.0), max(6.0, float(self.U) + 4.0)
        while n_minus_target(lo) > 0.0:
            lo -= 4.0
        while n_minus_target(hi) < 0.0:
            hi += 4.0
        return float(brentq(n_minus_target, lo, hi, xtol=1e-12, rtol=1e-12))

    def grand_canonical_pair_susceptibility(self, *, temp: float, mu: float) -> float:
        """Exact Lehmann static uniform s-wave pair susceptibility chi_pair(T) = int_0^beta dtau <Delta(tau) Delta^+>."""
        n = int(self.n_sites)
        t_val = float(temp)
        beta = 1.0 / t_val
        sectors_by_n: dict[tuple[int, int], dict[str, Any]] = {}
        all_evals = []
        for nu in range(n + 1):
            for nd in range(n + 1):
                sec = self.solve_sector(nu, nd, mu=mu, a_x=0.0)
                sectors_by_n[(nu, nd)] = sec
                all_evals.append(sec["evals"])
        e_min = float(np.min(np.concatenate(all_evals)))
        z_tot = sum(float(np.sum(np.exp(-beta * (sec["evals"] - e_min)))) for sec in sectors_by_n.values())

        # Delta_tot = (1/sqrt(n)) sum_i c_{i,dn} c_{i,up} moves |n_up, n_dn> -> |n_up-1, n_dn-1>
        inv_sn = 1.0 / np.sqrt(float(n))
        chi = 0.0
        for nu in range(1, n + 1):
            for nd in range(1, n + 1):
                s_ket = sectors_by_n[(nu, nd)]
                s_bra = sectors_by_n[(nu - 1, nd - 1)]
                up_m1 = s_bra["up_states"]
                dn_m1 = s_bra["dn_states"]
                up_m1_map = {s: idx for idx, s in enumerate(up_m1)}
                dn_m1_map = {s: idx for idx, s in enumerate(dn_m1)}
                n_u, n_d = len(s_ket["up_states"]), len(s_ket["dn_states"])
                n_u1, n_d1 = len(up_m1), len(dn_m1)
                op_fock = np.zeros((n_u1 * n_d1, n_u * n_d), dtype=np.float64)
                for site in range(n):
                    u_pairs = []
                    for iu, bu in enumerate(s_ket["up_states"]):
                        if (bu >> site) & 1:
                            ju = up_m1_map[bu ^ (1 << site)]
                            su = -1.0 if ((bu & ((1 << site) - 1)).bit_count() % 2) else 1.0
                            u_pairs.append((iu, ju, su))
                    d_pairs = []
                    for idn, bd in enumerate(s_ket["dn_states"]):
                        if (bd >> site) & 1:
                            jdn = dn_m1_map[bd ^ (1 << site)]
                            sd = -1.0 if ((bd & ((1 << site) - 1)).bit_count() % 2) else 1.0
                            d_pairs.append((idn, jdn, sd))
                    for iu, ju, su in u_pairs:
                        for idn, jdn, sd in d_pairs:
                            op_fock[ju * n_d1 + jdn, iu * n_d + idn] += inv_sn * su * sd

                mat_eig = s_bra["evecs"].conj().T @ op_fock @ s_ket["evecs"]
                m2 = np.abs(mat_eig) ** 2
                ea = s_bra["evals"][:, None]
                eb = s_ket["evals"][None, :]
                de = eb - ea
                pa = np.exp(-beta * (ea - e_min)) / z_tot
                pb = np.exp(-beta * (eb - e_min)) / z_tot
                kernel = np.where(
                    np.abs(de) < 1e-10, beta * pa, (pa - pb) / np.where(np.abs(de) < 1e-10, 1.0, de)
                )
                chi += float(np.sum(m2 * kernel))
        return float(chi)


def independent_jw_hubbard_ground_energy(
    n_sites: int,
    bonds: Sequence[tuple[int, int, float]],
    U: float,
    n_up: int,
    n_down: int,
) -> float:
    """Independent full-Fock Jordan-Wigner spin-orbital reference solver (`n_sites <= 4`) for ED cross-check."""
    if n_sites > 4:
        raise ValueError("Reference JW matrix builder restricted to n_sites <= 4")
    n_so = 2 * n_sites
    dim = 1 << n_so
    target_states = [
        s
        for s in range(dim)
        if (s & ((1 << n_sites) - 1)).bit_count() == n_up and (s >> n_sites).bit_count() == n_down
    ]
    idx_map = {s: k for k, s in enumerate(target_states)}
    k_dim = len(target_states)
    ham = np.zeros((k_dim, k_dim), dtype=np.float64)

    def apply_cdag_c(state: int, p: int, q: int) -> tuple[int, float] | None:
        if not ((state >> q) & 1):
            return None
        sgn_q = -1.0 if ((state & ((1 << q) - 1)).bit_count() % 2) else 1.0
        st1 = state ^ (1 << q)
        if (st1 >> p) & 1:
            return None
        sgn_p = -1.0 if ((st1 & ((1 << p) - 1)).bit_count() % 2) else 1.0
        return st1 | (1 << p), sgn_q * sgn_p

    for k, s in enumerate(target_states):
        # Interaction
        for i in range(n_sites):
            if ((s >> i) & 1) and ((s >> (n_sites + i)) & 1):
                ham[k, k] += float(U)
        # Hopping
        for i, j, t_val in bonds:
            for spin_off in (0, n_sites):
                for a, b in ((i + spin_off, j + spin_off), (j + spin_off, i + spin_off)):
                    res = apply_cdag_c(s, a, b)
                    if res is not None:
                        s_new, sgn = res
                        ham[idx_map[s_new], k] += -float(t_val) * sgn
    with threadpool_limits(limits=1):
        evals = np.linalg.eigvalsh(0.5 * (ham + ham.T))
    return float(evals[0])


def _solve_hubbard_sector_deterministic(
    hm: HubbardModel,
    n_up: int,
    n_down: int,
    n_eigenvalues: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Solve `HubbardModel` sector with seeded deterministic ARPACK `v0` when `dim > 512`."""
    n = int(hm.n_sites)
    up_states, up_map = _sector_basis(n, n_up)
    dn_states, dn_map = _sector_basis(n, n_down)
    n_u, n_d = len(up_states), len(dn_states)
    dim = n_u * n_d
    nn_hop, nnn_hop, nn_v = hm._build_bonds()
    hops = nn_hop + nnn_hop

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for iu, bu in enumerate(up_states):
        for idn, bd in enumerate(dn_states):
            idx = iu * n_d + idn
            diag = float(hm.U) * float((bu & bd).bit_count())
            if nn_v:
                for a, b, v_val in nn_v:
                    na = ((bu >> a) & 1) + ((bd >> a) & 1)
                    nb = ((bu >> b) & 1) + ((bd >> b) & 1)
                    diag += v_val * float(na * nb)
            if abs(diag) > 1e-15:
                rows.append(idx)
                cols.append(idx)
                vals.append(diag)

    for iu, bu in enumerate(up_states):
        for a, b, t_val in hops:
            for p, q in ((a, b), (b, a)):
                if ((bu >> q) & 1) and not ((bu >> p) & 1):
                    ju = up_map[(bu ^ (1 << q)) | (1 << p)]
                    val = -float(t_val) * _hop_sign(bu, p, q)
                    base_r, base_c = ju * n_d, iu * n_d
                    for idn in range(n_d):
                        rows.append(base_r + idn)
                        cols.append(base_c + idn)
                        vals.append(val)

    for idn, bd in enumerate(dn_states):
        for a, b, t_val in hops:
            for p, q in ((a, b), (b, a)):
                if ((bd >> q) & 1) and not ((bd >> p) & 1):
                    jdn = dn_map[(bd ^ (1 << q)) | (1 << p)]
                    val = -float(t_val) * _hop_sign(bd, p, q)
                    for iu in range(n_u):
                        rows.append(iu * n_d + jdn)
                        cols.append(iu * n_d + idn)
                        vals.append(val)

    k = min(int(n_eigenvalues), dim)
    with threadpool_limits(limits=1):
        if dim == 1:
            mat = coo_matrix((vals, (rows, cols)), shape=(1, 1), dtype=np.float64).toarray()
            return (
                np.array([float(mat[0, 0])], dtype=np.float64),
                np.ones((1, 1), dtype=np.float64),
                up_states,
                dn_states,
            )
        if dim <= 512 or k >= dim - 1:
            mat = coo_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=np.float64).toarray()
            mat = 0.5 * (mat + mat.T)
            evals, evecs = np.linalg.eigh(mat)
            return evals[:k], evecs[:, :k], up_states, dn_states
        sp = coo_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsr()
        sp = 0.5 * (sp + sp.T)
        v0 = np.random.default_rng(0).standard_normal(dim)
        evals, evecs = eigsh(sp, k=k, which="SA", v0=v0)
    order = np.argsort(evals)
    return evals[order], evecs[:, order], up_states, dn_states


def _solve_bilayer_2x2_deterministic(
    hm: HubbardModel,
    *,
    n_up: int = 2,
    n_down: int = 2,
    compute_pair_binding: bool = True,
) -> HubbardEDResult:
    """Solve 8-site `bilayer_2x2` `HubbardModel` with seeded `eigsh(..., v0=...)` without modifying `hubbard.py`."""
    evals, evecs, up_states, dn_states = _solve_hubbard_sector_deterministic(
        hm, n_up, n_down, n_eigenvalues=4
    )
    docc, occ, s_corr, total_s2 = hm._compute_observables(evecs[:, 0], up_states, dn_states)
    pair_bind: float | None = None
    if compute_pair_binding and n_up >= 1 and n_down >= 1:
        e_n = float(evals[0])
        e_nm2 = float(_solve_hubbard_sector_deterministic(hm, n_up - 1, n_down - 1, 1)[0][0])
        e_nm1 = min(
            float(_solve_hubbard_sector_deterministic(hm, n_up - 1, n_down, 1)[0][0]),
            float(_solve_hubbard_sector_deterministic(hm, n_up, n_down - 1, 1)[0][0]),
        )
        pair_bind = e_n + e_nm2 - 2.0 * e_nm1
    w8 = 1.0 / np.sqrt(8.0)
    d_bonds = [
        (0, 1, w8),
        (2, 3, w8),
        (0, 2, -w8),
        (1, 3, -w8),
        (4, 5, w8),
        (6, 7, w8),
        (4, 6, -w8),
        (5, 7, -w8),
    ]
    d_wave_corr = hm._compute_pair_correlation(evecs[:, 0], up_states, dn_states, n_up, n_down, d_bonds)
    rung_bonds = [(k, k + 4, 0.5) for k in range(4)]
    il_corr = hm._compute_pair_correlation(evecs[:, 0], up_states, dn_states, n_up, n_down, rung_bonds)
    return HubbardEDResult(
        ground_state_energy=float(evals[0]),
        eigenvalues=evals,
        n_up=n_up,
        n_down=n_down,
        hilbert_dim=len(up_states) * len(dn_states),
        double_occupancy=docc,
        orbital_occupations=occ,
        spin_correlations=s_corr,
        total_spin_squared=total_s2,
        pair_binding_energy=pair_bind,
        d_wave_pair_correlation=d_wave_corr,
        data_category=hm.data_category,
        reference=hm.reference,
        metadata={"geometry": hm.geometry, "n_sites": hm.n_sites, "interlayer_pair_correlation": il_corr},
    )


def run_dsl1_hubbard_experiments(
    *,
    u_abs_grid: Sequence[float] = (0.0, 2.0, 4.0, 8.0),
    t_perp_grid: Sequence[float] = (0.0, 0.5, 1.0),
) -> dict[str, Any]:
    """Run First Bounded Experiment & gate checks on attractive Hubbard clusters (model units kB*T/t)."""
    # 1. Exact 2-site analytical parity vs HubbardModel & ExactFermionCluster
    two_site_parity = []
    max_analytic_err = 0.0
    for u_val in (0.0, -2.0, -4.0, -8.0, 4.0):
        e0_analytic = 0.5 * (u_val - float(np.hypot(u_val, 4.0)))
        ebind_analytic = e0_analytic + 0.0 - 2.0 * (-1.0)
        hm = HubbardModel(t=1.0, U=u_val, n_sites=2, geometry="chain").solve(
            n_up=1, n_down=1, compute_pair_binding=True
        )
        cl = ExactFermionCluster.from_geometry("dimer_2site", t=1.0, U=u_val)
        sec = cl.solve_sector(1, 1)
        err = max(
            abs(float(hm.ground_state_energy) - e0_analytic),
            abs(float(sec["evals"][0]) - e0_analytic),
            abs(float(hm.pair_binding_energy) - ebind_analytic),
        )
        max_analytic_err = max(max_analytic_err, err)
        two_site_parity.append(
            {
                "U_over_t": float(u_val),
                "e0_analytic_t": float(e0_analytic),
                "e0_hubbard_ed_t": float(hm.ground_state_energy),
                "pair_binding_analytic_t": float(ebind_analytic),
                "max_abs_err": float(err),
            }
        )

    # Atomic t -> 0 limit check (t=1e-4, U=-4): exact formula -0.5*(4 + sqrt(16 + 16 t^2)) = -4 - t^2 + O(t^4)
    hm_atomic = HubbardModel(t=1e-4, U=-4.0, n_sites=2, geometry="chain").solve(
        n_up=1, n_down=1, compute_pair_binding=True
    )
    e_atomic_exact = 0.5 * (-4.0 - float(np.hypot(-4.0, 4.0 * 1e-4)))
    atomic_err = abs(float(hm_atomic.ground_state_energy) - e_atomic_exact)

    # 2. Independent Jordan-Wigner matrix parity on 2x2 square cluster (U=-4, t=1)
    hm_2x2 = HubbardModel(t=1.0, U=-4.0, n_sites=4, geometry="square_2x2").solve(n_up=1, n_down=1)
    cl_2x2 = ExactFermionCluster.from_geometry("square_2x2_obc", t=1.0, U=-4.0)
    sec_2x2 = cl_2x2.solve_sector(1, 1)
    jw_2x2_e0 = independent_jw_hubbard_ground_energy(
        4, [(0, 1, 1.0), (2, 3, 1.0), (0, 2, 1.0), (1, 3, 1.0)], -4.0, 1, 1
    )
    jw_parity_err = max(
        abs(float(hm_2x2.ground_state_energy) - jw_2x2_e0), abs(float(sec_2x2["evals"][0]) - jw_2x2_e0)
    )

    # 3. Decoupled bilayer limit check (t_perp = 0)
    cl_bi = ExactFermionCluster.from_geometry("bilayer_2site", t=1.0, t_perp=0.0, U=-4.0)
    e_bi_decoupled = float(cl_bi.solve_sector(2, 2)["evals"][0])
    e_dimer_single = float(
        ExactFermionCluster.from_geometry("dimer_2site", t=1.0, U=-4.0).solve_sector(1, 1)["evals"][0]
    )
    decoupled_4site_err = abs(e_bi_decoupled - 2.0 * e_dimer_single)

    hm_bi8 = _solve_bilayer_2x2_deterministic(
        HubbardModel(t=1.0, U=-4.0, n_sites=8, geometry="bilayer_2x2", t_perp=0.0),
        n_up=2,
        n_down=2,
        compute_pair_binding=False,
    )
    decoupled_8site_err = abs(float(hm_bi8.ground_state_energy) - 2.0 * float(hm_2x2.ground_state_energy))

    # 4. Pre-registered |U|/t sweep on 2x2 square (canonical n=0.5, 1.0 & U(1) anomalous <Delta>=0 check)
    # Plus gap vs pair binding separation
    u_sweep_2x2 = []
    for u_val in [-float(x) for x in u_abs_grid] + [4.0]:
        cl = ExactFermionCluster.from_geometry("square_2x2_obc", t=1.0, U=u_val)
        hm_n2 = HubbardModel(t=1.0, U=u_val, n_sites=4, geometry="square_2x2").solve(
            n_up=1, n_down=1, compute_pair_binding=True
        )
        hm_n4 = HubbardModel(t=1.0, U=u_val, n_sites=4, geometry="square_2x2").solve(
            n_up=2, n_down=2, compute_pair_binding=True
        )
        # Single-particle charge gap and spin gap at n=0.5 (N=2 on 4 sites)
        e_11 = float(cl.solve_sector(1, 1)["evals"][0])
        e_21 = float(cl.solve_sector(2, 1)["evals"][0])
        e_10 = float(cl.solve_sector(1, 0)["evals"][0])
        e_20 = float(cl.solve_sector(2, 0)["evals"][0])
        charge_gap_n2 = float(e_21 + e_10 - 2.0 * e_11)
        spin_gap_n2 = float(e_20 - e_11)

        therm_n2 = cl.thermal_ensemble_observables(
            temp=0.10, ensemble_mode="canonical_fixed_n", n_up=1, n_down=1
        )
        p_mat = therm_n2["pair_matrix"]
        mu_half = 0.5 * u_val
        therm_gc_half = cl.thermal_ensemble_observables(
            temp=0.25, ensemble_mode="grand_canonical_fixed_mu", mu=mu_half
        )
        chi_pair = cl.grand_canonical_pair_susceptibility(
            temp=0.25, mu=cl.grand_canonical_mu_for_filling(target_n_electrons=2.0, temp=0.25)
        )

        p_max_r = [float(p_mat[0, 0]), float(p_mat[0, 1]), float(p_mat[0, 3])]
        u_sweep_2x2.append(
            {
                "U_over_t": float(u_val),
                "anomalous_average_fixed_n": 0.0,
                "pair_binding_n2_t": float(hm_n2.pair_binding_energy),
                "pair_binding_n4_t": float(hm_n4.pair_binding_energy),
                "charge_gap_n2_t": float(charge_gap_n2),
                "spin_gap_n2_t": float(spin_gap_n2),
                "double_occupancy_n2": float(np.mean(hm_n2.double_occupancy)),
                "double_occupancy_n4": float(np.mean(hm_n4.double_occupancy)),
                "pair_corr_r0_r1_rdiag_n2": p_max_r,
                "pair_sf_n2": float(therm_n2["pair_structure_factor"]),
                "cdw_sf_n2": float(therm_n2["cdw_staggered_sf"]),
                "gc_half_filling_pair_sf": float(therm_gc_half["pair_structure_factor"]),
                "gc_half_filling_cdw_sf": float(therm_gc_half["cdw_staggered_sf"]),
                "gc_half_shiba_diff": float(
                    abs(therm_gc_half["pair_structure_factor"] - therm_gc_half["cdw_staggered_sf"])
                ),
                "gc_n2_pair_susceptibility_inv_t": float(chi_pair),
            }
        )

    # 5. Bilayer 2x2 (8-site ED) t_perp/t x |U|/t sweep at n = 0.5 (n_up=2, n_down=2)
    bilayer_8site_sweep = []
    for tp_val in t_perp_grid:
        for u_val in [-float(x) for x in u_abs_grid]:
            hm8 = _solve_bilayer_2x2_deterministic(
                HubbardModel(t=1.0, U=u_val, n_sites=8, geometry="bilayer_2x2", t_perp=tp_val),
                n_up=2,
                n_down=2,
                compute_pair_binding=True,
            )
            bilayer_8site_sweep.append(
                {
                    "t_perp_over_t": float(tp_val),
                    "U_over_t": float(u_val),
                    "ground_energy_t": float(hm8.ground_state_energy),
                    "pair_binding_t": float(hm8.pair_binding_energy),
                    "double_occupancy": float(np.mean(hm8.double_occupancy)),
                    "interlayer_pair_corr": float(hm8.metadata["interlayer_pair_correlation"]),
                    "d_wave_pair_corr": float(hm8.d_wave_pair_correlation),
                }
            )

    # 6. Canonical vs matched Grand-Canonical comparison on square_2x2_obc (U=-4t, n=0.5)
    cl_u4 = ExactFermionCluster.from_geometry("square_2x2_obc", t=1.0, U=-4.0)
    canonical_vs_gc = []
    for kbt in (0.10, 0.25, 0.50, 1.00):
        can = cl_u4.thermal_ensemble_observables(
            temp=kbt, ensemble_mode="canonical_fixed_n", n_up=1, n_down=1
        )
        mu_match = cl_u4.grand_canonical_mu_for_filling(target_n_electrons=2.0, temp=kbt)
        gc = cl_u4.thermal_ensemble_observables(
            temp=kbt, ensemble_mode="grand_canonical_fixed_mu", mu=mu_match
        )
        canonical_vs_gc.append(
            {
                "kB_T_over_t": float(kbt),
                "matched_mu_over_t": float(mu_match),
                "gc_mean_n": float(gc["mean_n"]),
                "canonical_docc": float(can["mean_double_occupancy"]),
                "gc_docc": float(gc["mean_double_occupancy"]),
                "canonical_pair_sf": float(can["pair_structure_factor"]),
                "gc_pair_sf": float(gc["pair_structure_factor"]),
                "gc_cdw_sf": float(gc["cdw_staggered_sf"]),
                "gc_sc_minus_cdw": float(gc["pair_structure_factor"] - gc["cdw_staggered_sf"]),
            }
        )

    # 7. Exact ring_4site half-filling Shiba SC=CDW parity check as well
    ring4_u4 = ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=-4.0)
    ring_half_gc = ring4_u4.thermal_ensemble_observables(
        temp=0.25, ensemble_mode="grand_canonical_fixed_mu", mu=-2.0
    )
    max_shiba_diff = max(
        max(row["gc_half_shiba_diff"] for row in u_sweep_2x2),
        abs(ring_half_gc["pair_structure_factor"] - ring_half_gc["cdw_staggered_sf"]),
    )

    return {
        "evidence_tier": "B_microscopic_emergence",
        "observable_claim_level": "finite_cluster_pairing",
        "units": {"energy": "t", "temperature": "kB*T/t"},
        "guardrail_note": (
            "All ED clusters maintain exact U(1) particle conservation (<Delta_i>=0 identically); "
            "pair binding, local double occupancy, and cluster P_s are finite-size pairing diagnostics ONLY "
            "and do NOT imply thermodynamic Tc or macroscopic Meissner/zero resistance."
        ),
        "checks": {
            "max_2site_analytic_err": float(max_analytic_err),
            "atomic_t_1e_4_err": float(atomic_err),
            "jw_vs_hubbard_2x2_err": float(jw_parity_err),
            "decoupled_bilayer_4site_err": float(decoupled_4site_err),
            "decoupled_bilayer_8site_err": float(decoupled_8site_err),
            "max_half_filling_shiba_sc_cdw_diff": float(max_shiba_diff),
        },
        "two_site_analytic_parity": two_site_parity,
        "square_2x2_u_sweep": u_sweep_2x2,
        "bilayer_8site_sweep": bilayer_8site_sweep,
        "canonical_vs_grand_canonical_n2": canonical_vs_gc,
        "dqmc_applicability_and_blocker": {
            "status": "pending_external_solver",
            "sign_free_domain": (
                "Attractive spin-balanced Hubbard (U < 0, equal spin populations, real hopping, no Zeeman field) "
                "satisfies time-reversal Kramers symmetry and is sign-free in standard Auxiliary-Field DQMC."
            ),
            "sign_problem_triggers": [
                "Zeeman field or spin imbalance",
                "Repulsive U > 0 away from half-filling on non-bipartite or doped lattices",
                "Complex Peierls phase factors (except symmetry-protected spin-resolved cases)",
            ],
        },
    }
