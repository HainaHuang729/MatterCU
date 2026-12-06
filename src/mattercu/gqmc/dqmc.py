"""Determinant Quantum Monte Carlo (BSS-DQMC) with exact reference, Sherman-Morrison, and Woodbury delayed updates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np
from scipy.linalg import expm

from mattercu.contracts.gqmc import QMCChainResult, QMCObservableEstimate
from mattercu.dsl.hubbard_lab import ExactFermionCluster
from mattercu.gqmc.stabilization import (
    build_2d_hubbard_kinetic,
    stable_green_and_logdet,
    stable_unequal_time_green,
    udt_multiply_left,
)
from mattercu.montecarlo.analysis import integrated_autocorrelation_time, jackknife_error

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


@dataclass
class HubbardDQMCSolver:
    """2D single-band Hubbard DQMC solver supporting attractive (sign-free) and repulsive Hubbard models."""

    lx: int
    ly: int
    t: float = 1.0
    U: float = -4.0
    mu: float = -2.6
    beta: float = 2.0
    dtau: float = 0.05
    n_wrap: int = 5
    boundary: Literal["pbc", "obc"] = "pbc"
    double_bond_convention: Literal["pbc_unique_edges", "pbc_standard_kspace", "obc"] = "pbc_unique_edges"

    def __post_init__(self) -> None:
        self.lx = int(self.lx)
        self.ly = int(self.ly)
        self.n_sites = self.lx * self.ly
        self.n_slices = int(round(float(self.beta) / float(self.dtau)))
        if abs(self.n_slices * float(self.dtau) - float(self.beta)) > 1e-10:
            raise ValueError("beta must be an integer multiple of dtau")
        self.n_wrap = max(1, int(self.n_wrap))
        self.k_mat, self.bipartite_parity, self.bonds = build_2d_hubbard_kinetic(
            self.lx,
            self.ly,
            t=float(self.t),
            boundary=self.boundary,
            double_bond_convention=self.double_bond_convention,
        )
        # Shifted chemical potential mu_eff = mu - U/2 in particle-hole symmetric U(n_up-1/2)(n_dn-1/2) form
        self.mu_eff = float(self.mu) - 0.5 * float(self.U)
        self.h0 = self.k_mat - self.mu_eff * np.eye(self.n_sites, dtype=np.float64)
        with threadpool_limits(limits=1):
            self.t_half = expm(-0.5 * float(self.dtau) * self.h0)
            self.t_half_inv = expm(+0.5 * float(self.dtau) * self.h0)
            self.t_full = expm(-float(self.dtau) * self.h0)
            self.t_full_inv = expm(+float(self.dtau) * self.h0)

        self.is_attractive = float(self.U) < 0.0
        abs_u = abs(float(self.U))
        self.alpha_hs = float(math.acosh(math.exp(0.5 * float(self.dtau) * abs_u))) if abs_u > 0.0 else 0.0

        # Precompute distance-bin index arrays once for vectorized P(r) measurements
        pair_groups: dict[str, tuple[list[int], list[int]]] = {}
        for i in range(self.n_sites):
            ix, iy = divmod(i, self.ly)
            for j in range(self.n_sites):
                jx, jy = divmod(j, self.ly)
                dx = abs(ix - jx)
                dy = abs(iy - jy)
                if self.boundary == "pbc":
                    dx = min(dx, self.lx - dx)
                    dy = min(dy, self.ly - dy)
                r_key = f"{math.hypot(dx, dy):.3f}"
                rows_l, cols_l = pair_groups.setdefault(r_key, ([], []))
                rows_l.append(i)
                cols_l.append(j)
        self._pair_r_indices: list[tuple[str, np.ndarray, np.ndarray]] = [
            (r_key, np.asarray(rows_l, dtype=np.intp), np.asarray(cols_l, dtype=np.intp))
            for r_key, (rows_l, cols_l) in sorted(pair_groups.items(), key=lambda kv: float(kv[0]))
        ]

    def _slice_potential_exp(self, s_slice: np.ndarray, spin: int) -> np.ndarray:
        """Diagonal exp(V_l(s)) for spin in (+1, -1)."""
        if abs(float(self.U)) <= 1e-15:
            return np.ones(self.n_sites, dtype=np.float64)
        if self.is_attractive:
            return np.exp(self.alpha_hs * s_slice)
        return np.exp((self.alpha_hs if spin > 0 else -self.alpha_hs) * s_slice)

    def _build_working_b(self, s_slice: np.ndarray, spin: int) -> np.ndarray:
        exp_v = self._slice_potential_exp(s_slice, spin)
        return exp_v[:, None] * self.t_full

    def _build_working_b_inv(self, s_slice: np.ndarray, spin: int) -> np.ndarray:
        exp_mv = 1.0 / self._slice_potential_exp(s_slice, spin)
        return self.t_full_inv * exp_mv[None, :]

    def _chunk_stack_forward(
        self, fields: np.ndarray, spin: int
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Compute UDT stack after each stabilizer chunk `c = 0..n_chunks-1` going `l = 0 -> L_tau-1`."""
        n = self.n_sites
        u = np.eye(n, dtype=np.float64)
        d = np.ones(n, dtype=np.float64)
        t_m = np.eye(n, dtype=np.float64)
        stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(u, d, t_m)]
        b_prod = np.eye(n, dtype=np.float64)
        for l_idx in range(self.n_slices):
            b_prod = self._build_working_b(fields[l_idx], spin) @ b_prod
            if (l_idx + 1) % self.n_wrap == 0 or l_idx == self.n_slices - 1:
                u, d, t_m = udt_multiply_left(b_prod, u, d, t_m)
                stack.append((u, d, t_m))
                b_prod = np.eye(n, dtype=np.float64)
        return stack

    def _chunk_stack_backward(
        self, fields: np.ndarray, spin: int
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Compute transposed backward UDT stack `Q^T` after each chunk going `l = L_tau-1 -> 0`."""
        n = self.n_sites
        u = np.eye(n, dtype=np.float64)
        d = np.ones(n, dtype=np.float64)
        t_m = np.eye(n, dtype=np.float64)
        n_chunks = (self.n_slices + self.n_wrap - 1) // self.n_wrap
        out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [None] * (n_chunks + 1)  # type: ignore[list-item]
        out[n_chunks] = (u, d, t_m)
        b_t_prod = np.eye(n, dtype=np.float64)
        chunk_idx = n_chunks - 1
        for l_idx in range(self.n_slices - 1, -1, -1):
            b_t = self._build_working_b(fields[l_idx], spin).T
            b_t_prod = b_t @ b_t_prod
            if l_idx % self.n_wrap == 0:
                u, d, t_m = udt_multiply_left(b_t_prod, u, d, t_m)
                out[chunk_idx] = (u, d, t_m)
                chunk_idx -= 1
                b_t_prod = np.eye(n, dtype=np.float64)
        return out

    def reconstruct_working_green_at_slice(
        self,
        fields: np.ndarray,
        slice_after_idx: int,
        spin: int,
    ) -> tuple[np.ndarray, float, float]:
        """Exact UDT-stabilized working Green's function right after advancing past slice `slice_after_idx` (-1 => I+B_L..B_1)."""
        n = self.n_sites
        u_a, d_a, t_a = np.eye(n), np.ones(n), np.eye(n)
        b_a = np.eye(n, dtype=np.float64)
        count = 0
        for l_idx in range(0, slice_after_idx + 1):
            b_a = self._build_working_b(fields[l_idx], spin) @ b_a
            count += 1
            if count == self.n_wrap or l_idx == slice_after_idx:
                u_a, d_a, t_a = udt_multiply_left(b_a, u_a, d_a, t_a)
                b_a = np.eye(n, dtype=np.float64)
                count = 0

        u_r, d_r, t_r = np.eye(n), np.ones(n), np.eye(n)
        b_rt = np.eye(n, dtype=np.float64)
        count = 0
        for l_idx in range(self.n_slices - 1, slice_after_idx, -1):
            b_rt = self._build_working_b(fields[l_idx], spin).T @ b_rt
            count += 1
            if count == self.n_wrap or l_idx == slice_after_idx + 1:
                u_r, d_r, t_r = udt_multiply_left(b_rt, u_r, d_r, t_r)
                b_rt = np.eye(n, dtype=np.float64)
                count = 0

        return stable_green_and_logdet(u_a, d_a, t_a, u_r, d_r, t_r)

    def _wrap_advance(self, g_work: np.ndarray, s_slice: np.ndarray, spin: int) -> np.ndarray:
        b = self._build_working_b(s_slice, spin)
        b_inv = self._build_working_b_inv(s_slice, spin)
        return (b @ g_work) @ b_inv

    def _to_symmetric_green(self, g_work: np.ndarray) -> np.ndarray:
        return (self.t_half @ g_work) @ self.t_half_inv

    def measure_equal_time_observables(self, g_sym_up: np.ndarray, g_sym_dn: np.ndarray) -> dict[str, Any]:
        """Compute exact equal-time observables from symmetric-Trotter Green's functions via Wick's theorem."""
        n = self.n_sites
        n_up = 1.0 - np.diag(g_sym_up)
        n_dn = 1.0 - np.diag(g_sym_dn)
        density = float(np.mean(n_up + n_dn))
        docc = float(np.mean(n_up * n_dn))

        # Kinetic energy Tr(K (I - G)) / N
        ke = float(np.sum(self.k_mat * (-g_sym_up - g_sym_dn))) / float(n)
        # Total H (including -mu N so it matches ED grand-canonical <H - mu N>/N):
        # <H_grand>/N = KE/N + U * <n_up n_dn> - mu * <n>
        e_grand_per_site = ke + float(self.U) * docc - float(self.mu) * density
        e_internal_per_site = ke + float(self.U) * docc

        # S-wave pairing matrix P_ij = <c^+_{i,up} c^+_{i,dn} c_{j,dn} c_{j,up}>
        # = delta_{ij} (1 - <n_i>) + <c_{j,dn} c_{j,up} c^+_{i,up} c^+_{i,dn}>? Wait:
        # <Delta^+_i Delta_j> = <c^+_{i,up} c_{j,up}> <c^+_{i,dn} c_{j,dn}> = (delta_{ij} - G_{ji}^up)(delta_{ij} - G_{ji}^dn)
        # Wait: let's match #29 DSL1 convention!
        # In DSL1: P_{ij} = 0.5 <Delta^+_i Delta_j + Delta^+_j Delta_i> with Delta_i = c_{i,dn} c_{i,up},
        # where Delta^+_i Delta_i = n_{i,up} n_{i,dn}, Delta_i Delta^+_i = (1-n_{i,up})(1-n_{i,dn}),
        # so P_{ii} = 0.5 (<n_{i,up} n_{i,dn}> + <(1-n_{i,up})(1-n_{i,dn})>) = 0.5 (1 - <n_i> + 2 <n_{i,up} n_{i,dn}>)!
        # For i != j: <Delta^+_i Delta_j> = (G^T_sym)_{ij}? Careful: <c^+_{i,s} c_{j,s}> = delta_{ij} - G_{ji}^s = (I - G)^T_{ij}!
        c_up = np.eye(n, dtype=np.float64) - g_sym_up.T
        c_dn = np.eye(n, dtype=np.float64) - g_sym_dn.T
        p_dag_d = c_up * c_dn  # <Delta^+_i Delta_j>
        # Off-diagonal P_{ij} (i != j) = Re <Delta^+_i Delta_j>; diagonal P_{ii} = 0.5 * (1 - n_i + 2 docc_i)
        p_mat = p_dag_d.copy()
        np.fill_diagonal(p_mat, 0.5 * (1.0 - (n_up + n_dn) + 2.0 * (n_up * n_dn)))
        pair_sf = float(np.sum(p_mat) / float(n))
        pair_dag_d_sf = float(np.sum(p_dag_d) / float(n))

        # Staggered CDW structure factor matching DSL1: 0.5 / N * < (sum_i (-1)^p_i (n_i - 1))^2 >
        par = np.asarray([(-1.0) ** p for p in self.bipartite_parity], dtype=np.float64)
        # < (n_{i,up} + n_{i,dn} - 1) (n_{j,up} + n_{j,dn} - 1) >
        # = <n_{i,u}><n_{j,u}> + c_up_{ij} G_up_{ij} + <n_{i,d}><n_{j,d}> + c_dn_{ij} G_dn_{ij}
        #   + <n_{i,u}><n_{j,d}> + <n_{i,d}><n_{j,u}> - <n_i> - <n_j> + 1
        dn_i = (n_up + n_dn) - 1.0
        nn_conn = c_up * g_sym_up + c_dn * g_sym_dn
        cdw_mat = np.outer(dn_i, dn_i) + nn_conn
        cdw_sf = float(0.5 * float(par @ cdw_mat @ par) / float(n))

        # AF spin structure factor S_AF = (1/N) sum_{ij} (-1)^{p_i+p_j} <Sz_i Sz_j>
        sz_i = 0.5 * (n_up - n_dn)
        sz_mat = np.outer(sz_i, sz_i) + 0.25 * (c_up * g_sym_up + c_dn * g_sym_dn)
        af_spin_sf = float(float(par @ sz_mat @ par) / float(n))

        # Distance-binned pairing P(r) over precomputed periodic/open index pairs
        p_r_avg = {r_key: float(np.mean(p_dag_d[rows, cols])) for r_key, rows, cols in self._pair_r_indices}

        return {
            "density": density,
            "double_occupancy": docc,
            "energy_per_site": e_internal_per_site,
            "grand_energy_per_site": e_grand_per_site,
            "pair_structure_factor": pair_sf,
            "pair_dag_d_sf": pair_dag_d_sf,
            "cdw_staggered_sf": cdw_sf,
            "af_spin_sf": af_spin_sf,
            "pair_corr_by_r": p_r_avg,
        }

    def measure_pair_susceptibility(
        self,
        fields: np.ndarray,
        *,
        f_up_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
        f_dn_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> float:
        """Compute static uniform s-wave pair susceptibility `(dtau/N) sum_{l,ij} G_up(tau_l,0) * G_dn(tau_l,0)`."""
        n = self.n_sites
        n_chunks = (self.n_slices + self.n_wrap - 1) // self.n_wrap
        f_up = self._chunk_stack_forward(fields, +1) if f_up_stack is None else f_up_stack
        q_up = self._chunk_stack_backward(fields, +1)
        if self.is_attractive or abs(float(self.U)) <= 1e-15:
            f_dn, q_dn = f_up, q_up
        else:
            f_dn = self._chunk_stack_forward(fields, -1) if f_dn_stack is None else f_dn_stack
            q_dn = self._chunk_stack_backward(fields, -1)

        # Average unequal-time correlator across chunks scaled by beta = n_slices * dtau
        # Notice exact sum over all l=0..L-1 is beta * mean_c (at c=0..n_chunks-1 chunk endpoints, G(0,0) included).
        # Wait: let's check both symmetric boundary transformation:
        # F_sym = T_half F_work T_half_inv, wait: (F_sym^{-1} + Q_sym)^{-1} = T_half (F_work^{-1} + Q_work)^{-1} T_half^{-1}!
        # Let's propagate cleanly slice-by-slice across chunks OR compute at every chunk boundary?
        # Even better: inside each chunk c, wrap G(tau, 0) from slice l-1 to l via B_l @ G(tau_{l-1}, 0) cleanly!
        # Wait: B_l conditioning over just n_wrap=5 slices is O(2), completely exact!
        total_sum = 0.0
        g0_up, _, _ = stable_green_and_logdet(*f_up[n_chunks], np.eye(n), np.ones(n), np.eye(n))
        g0_dn = (
            g0_up
            if (self.is_attractive or abs(float(self.U)) <= 1e-15)
            else stable_green_and_logdet(*f_dn[n_chunks], np.eye(n), np.ones(n), np.eye(n))[0]
        )

        for c in range(n_chunks):
            l_start = c * self.n_wrap
            l_end = min((c + 1) * self.n_wrap, self.n_slices)
            if c == 0:
                g_cur_up = g0_up.copy()
                g_cur_dn = g0_dn.copy()
            else:
                g_cur_up = stable_unequal_time_green(*f_up[c], *q_up[c])
                g_cur_dn = (
                    g_cur_up
                    if (self.is_attractive or abs(float(self.U)) <= 1e-15)
                    else stable_unequal_time_green(*f_dn[c], *q_dn[c])
                )
            for l_idx in range(l_start, l_end):
                # Convert working G(tau_l, 0) -> symmetric G_sym(tau_l, 0)
                # Note at l=0, tau_0=0, G(0,0) contributes + chi_0; let's accumulate for l_idx = 0..L-1
                g_sym_u = self._to_symmetric_green(g_cur_up)
                g_sym_d = (
                    g_sym_u
                    if (self.is_attractive or abs(float(self.U)) <= 1e-15)
                    else self._to_symmetric_green(g_cur_dn)
                )
                # Pair correlator for Delta_tot = (1/sqrt(N)) sum_i c_{i,dn} c_{i,up}:
                # <T Delta_tot(tau) Delta^+_tot(0)> = (1/N) sum_{ij} G^up_{ij}(tau, 0) G^dn_{ij}(tau, 0)
                total_sum += float(np.sum(g_sym_u * g_sym_d)) / float(n)
                if l_idx + 1 < l_end:
                    g_cur_up = self._build_working_b(fields[l_idx], +1) @ g_cur_up
                    if not (self.is_attractive or abs(float(self.U)) <= 1e-15):
                        g_cur_dn = self._build_working_b(fields[l_idx], -1) @ g_cur_dn
        return float(float(self.dtau) * total_sum)

    def _sweep_slice(
        self,
        fields: np.ndarray,
        l_idx: int,
        g_up: np.ndarray,
        g_dn: np.ndarray,
        rng: np.random.Generator,
        *,
        update_strategy: Literal["full_recompute", "sherman_morrison_rank1", "woodbury_delayed_gemm"],
        delay_k: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        """Perform local HS spin updates across all spatial sites i=0..N-1 on slice l_idx."""
        n = self.n_sites
        equal_spins = self.is_attractive or abs(float(self.U)) <= 1e-15
        accepted = 0
        sign_flips = 1.0

        # Delayed buffers (used when update_strategy == 'woodbury_delayed_gemm')
        u_buf_up = np.zeros((n, delay_k), dtype=np.float64)
        v_buf_up = np.zeros((n, delay_k), dtype=np.float64)
        u_buf_dn = None if equal_spins else np.zeros((n, delay_k), dtype=np.float64)
        v_buf_dn = None if equal_spins else np.zeros((n, delay_k), dtype=np.float64)
        m_cur = 0

        def flush_delayed() -> None:
            nonlocal g_up, g_dn, m_cur
            if m_cur > 0:
                g_up = g_up + u_buf_up[:, :m_cur] @ v_buf_up[:, :m_cur].T
                if equal_spins:
                    g_dn = g_up
                else:
                    assert u_buf_dn is not None and v_buf_dn is not None
                    g_dn = g_dn + u_buf_dn[:, :m_cur] @ v_buf_dn[:, :m_cur].T
                m_cur = 0

        for i in range(n):
            s_val = float(fields[l_idx, i])
            # Draw random acceptance threshold BEFORE branch so full_recompute / rank1 / delayed execute SAME RNG sequence
            u_rand = float(rng.random())
            if self.is_attractive:
                delta_up = math.expm1(-2.0 * self.alpha_hs * s_val)
                delta_dn = delta_up
                scalar_wt = math.exp(+2.0 * self.alpha_hs * s_val)
            else:
                delta_up = math.expm1(-2.0 * self.alpha_hs * s_val)
                delta_dn = math.expm1(+2.0 * self.alpha_hs * s_val)
                scalar_wt = 1.0

            if update_strategy == "woodbury_delayed_gemm" and m_cur > 0:
                g_ii_up = float(g_up[i, i] + np.dot(u_buf_up[i, :m_cur], v_buf_up[i, :m_cur]))
                if equal_spins:
                    g_ii_dn = g_ii_up
                else:
                    assert u_buf_dn is not None and v_buf_dn is not None
                    g_ii_dn = float(g_dn[i, i] + np.dot(u_buf_dn[i, :m_cur], v_buf_dn[i, :m_cur]))
            else:
                g_ii_up = float(g_up[i, i])
                g_ii_dn = g_ii_up if equal_spins else float(g_dn[i, i])

            r_up = 1.0 + delta_up * (1.0 - g_ii_up)
            r_dn = r_up if equal_spins else (1.0 + delta_dn * (1.0 - g_ii_dn))
            ratio = scalar_wt * r_up * r_dn
            prob = min(1.0, abs(ratio))

            if u_rand < prob:
                accepted += 1
                if ratio < 0.0:
                    sign_flips = -sign_flips
                fields[l_idx, i] = -s_val
                if update_strategy == "full_recompute":
                    g_up, _, _ = self.reconstruct_working_green_at_slice(fields, l_idx, +1)
                    g_dn = (
                        g_up if equal_spins else self.reconstruct_working_green_at_slice(fields, l_idx, -1)[0]
                    )
                elif update_strategy == "sherman_morrison_rank1":
                    coeff_u = delta_up / r_up
                    col_u = g_up[:, i].copy()
                    row_u = g_up[i, :].copy()
                    row_u[i] -= 1.0
                    g_up = g_up + coeff_u * np.outer(col_u, row_u)
                    if equal_spins:
                        g_dn = g_up
                    else:
                        coeff_d = delta_dn / r_dn
                        col_d = g_dn[:, i].copy()
                        row_d = g_dn[i, :].copy()
                        row_d[i] -= 1.0
                        g_dn = g_dn + coeff_d * np.outer(col_d, row_d)
                else:
                    # Woodbury delayed GEMM update
                    col_u = g_up[:, i] + (u_buf_up[:, :m_cur] @ v_buf_up[i, :m_cur] if m_cur > 0 else 0.0)
                    row_u = g_up[i, :] + (u_buf_up[i, :m_cur] @ v_buf_up[:, :m_cur].T if m_cur > 0 else 0.0)
                    row_u[i] -= 1.0
                    u_buf_up[:, m_cur] = (delta_up / r_up) * col_u
                    v_buf_up[:, m_cur] = row_u
                    if not equal_spins:
                        assert u_buf_dn is not None and v_buf_dn is not None
                        col_d = g_dn[:, i] + (u_buf_dn[:, :m_cur] @ v_buf_dn[i, :m_cur] if m_cur > 0 else 0.0)
                        row_d = g_dn[i, :] + (
                            u_buf_dn[i, :m_cur] @ v_buf_dn[:, :m_cur].T if m_cur > 0 else 0.0
                        )
                        row_d[i] -= 1.0
                        u_buf_dn[:, m_cur] = (delta_dn / r_dn) * col_d
                        v_buf_dn[:, m_cur] = row_d
                    m_cur += 1
                    if m_cur == delay_k:
                        flush_delayed()

        if update_strategy == "woodbury_delayed_gemm":
            flush_delayed()
        return g_up, g_dn, float(accepted / float(n)), sign_flips, accepted

    def run_single_chain(
        self,
        *,
        seed: int,
        n_warmup_sweeps: int = 80,
        n_meas_sweeps: int = 240,
        update_strategy: Literal[
            "full_recompute", "sherman_morrison_rank1", "woodbury_delayed_gemm"
        ] = "sherman_morrison_rank1",
        delay_k: int = 4,
        measure_susceptibility: bool = False,
        record_parity_trace: bool = False,
    ) -> dict[str, Any]:
        """Run one Markov chain returning time-series observables, sign, drift residual, and timing."""
        rng = np.random.default_rng(int(seed))
        fields = rng.choice(np.array([-1.0, +1.0], dtype=np.float64), size=(self.n_slices, self.n_sites))
        equal_spins = self.is_attractive or abs(float(self.U)) <= 1e-15

        # Initial Green's function after wrapping around slice L_tau-1 (i.e. B_L...B_1)
        g_up, _, cur_sign_up = self.reconstruct_working_green_at_slice(fields, self.n_slices - 1, +1)
        if equal_spins:
            g_dn, cur_sign_dn = g_up, cur_sign_up
        else:
            g_dn, _, cur_sign_dn = self.reconstruct_working_green_at_slice(fields, self.n_slices - 1, -1)
        cur_sign = 1.0 if equal_spins else (cur_sign_up * cur_sign_dn)

        tot_sweeps = int(n_warmup_sweeps) + int(n_meas_sweeps)
        total_acc = 0.0
        max_drift = 0.0
        obs_names = (
            "density",
            "double_occupancy",
            "energy_per_site",
            "grand_energy_per_site",
            "pair_structure_factor",
            "pair_dag_d_sf",
            "cdw_staggered_sf",
            "af_spin_sf",
        )
        series: dict[str, list[float]] = {k: [] for k in obs_names}
        if measure_susceptibility:
            series["pair_susceptibility"] = []
        signs: list[float] = []
        p_r_accum: dict[str, list[float]] = {}
        final_pair_r: dict[str, float] = {}

        n = self.n_sites
        n_chunks = (self.n_slices + self.n_wrap - 1) // self.n_wrap
        t0 = perf_counter()
        for sw in range(tot_sweeps):
            # Textbook O(L_tau N^3) forward sweep using precomputed backward Q_stack and incremental F_udt
            q_stack_up = self._chunk_stack_backward(fields, +1)
            q_stack_dn = q_stack_up if equal_spins else self._chunk_stack_backward(fields, -1)
            u_fu, d_fu, t_fu = (
                np.eye(n, dtype=np.float64),
                np.ones(n, dtype=np.float64),
                np.eye(n, dtype=np.float64),
            )
            prod_fu = np.eye(n, dtype=np.float64)
            f_up_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(u_fu, d_fu, t_fu)]
            if not equal_spins:
                u_fd, d_fd, t_fd = (
                    np.eye(n, dtype=np.float64),
                    np.ones(n, dtype=np.float64),
                    np.eye(n, dtype=np.float64),
                )
                prod_fd = np.eye(n, dtype=np.float64)
                f_dn_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(u_fd, d_fd, t_fd)]
            else:
                f_dn_stack = f_up_stack

            obs_accum = {k: 0.0 for k in obs_names}
            p_r_sw: dict[str, list[float]] = {}
            n_eq_meas = 0
            chunk_idx = 0

            for l_idx in range(self.n_slices):
                g_up = self._wrap_advance(g_up, fields[l_idx], +1)
                g_dn = g_up if equal_spins else self._wrap_advance(g_dn, fields[l_idx], -1)
                g_up, g_dn, acc_rate, sgn_flip, _ = self._sweep_slice(
                    fields,
                    l_idx,
                    g_up,
                    g_dn,
                    rng,
                    update_strategy=update_strategy,
                    delay_k=int(delay_k),
                )
                total_acc += acc_rate
                if not equal_spins:
                    cur_sign *= sgn_flip

                prod_fu = self._build_working_b(fields[l_idx], +1) @ prod_fu
                if not equal_spins:
                    prod_fd = self._build_working_b(fields[l_idx], -1) @ prod_fd

                # Periodic UDT stabilization & drift audit every n_wrap slices
                if (l_idx + 1) % self.n_wrap == 0 or l_idx == self.n_slices - 1:
                    u_fu, d_fu, t_fu = udt_multiply_left(prod_fu, u_fu, d_fu, t_fu)
                    prod_fu = np.eye(n, dtype=np.float64)
                    f_up_stack.append((u_fu, d_fu, t_fu))
                    u_qu, d_qu, t_qu = q_stack_up[chunk_idx + 1]
                    g_ref_up, _, sg_u = stable_green_and_logdet(u_fu, d_fu, t_fu, u_qu, d_qu, t_qu)
                    max_drift = max(max_drift, float(np.max(np.abs(g_up - g_ref_up))))
                    g_up = g_ref_up
                    if equal_spins:
                        g_dn = g_up
                        cur_sign = 1.0
                    else:
                        u_fd, d_fd, t_fd = udt_multiply_left(prod_fd, u_fd, d_fd, t_fd)
                        prod_fd = np.eye(n, dtype=np.float64)
                        f_dn_stack.append((u_fd, d_fd, t_fd))
                        u_qd, d_qd, t_qd = q_stack_dn[chunk_idx + 1]
                        g_ref_dn, _, sg_d = stable_green_and_logdet(u_fd, d_fd, t_fd, u_qd, d_qd, t_qd)
                        max_drift = max(max_drift, float(np.max(np.abs(g_dn - g_ref_dn))))
                        g_dn = g_ref_dn
                        cur_sign = float(sg_u * sg_d)
                    chunk_idx += 1

                    if sw >= int(n_warmup_sweeps):
                        gs_u = self._to_symmetric_green(g_up)
                        gs_d = gs_u if equal_spins else self._to_symmetric_green(g_dn)
                        m_obs = self.measure_equal_time_observables(gs_u, gs_d)
                        for k in obs_names:
                            obs_accum[k] += float(m_obs[k])
                        for rk, rv in m_obs["pair_corr_by_r"].items():
                            p_r_sw.setdefault(rk, []).append(rv)
                        n_eq_meas += 1

            assert chunk_idx == n_chunks
            if sw >= int(n_warmup_sweeps):
                signs.append(float(cur_sign))
                for k in obs_names:
                    series[k].append(float(cur_sign) * (obs_accum[k] / float(max(n_eq_meas, 1))))
                for rk, vals in p_r_sw.items():
                    p_r_accum.setdefault(rk, []).append(float(cur_sign) * float(np.mean(vals)))
                if measure_susceptibility:
                    series["pair_susceptibility"].append(
                        float(cur_sign)
                        * self.measure_pair_susceptibility(
                            fields, f_up_stack=f_up_stack, f_dn_stack=f_dn_stack
                        )
                    )

        wall_s = perf_counter() - t0
        sgn_arr = np.asarray(signs, dtype=np.float64)
        mean_sign, sign_mcse = jackknife_error(sgn_arr, np.mean)

        means_reweighted: dict[str, float] = {}
        for k, vals in series.items():
            arr = np.asarray(vals, dtype=np.float64)
            means_reweighted[k] = float(np.mean(arr) / mean_sign) if abs(mean_sign) > 1e-12 else 0.0
        for rk, vals in p_r_accum.items():
            final_pair_r[rk] = float(np.mean(vals) / mean_sign) if abs(mean_sign) > 1e-12 else 0.0

        chain_res = QMCChainResult(
            seed=int(seed),
            mean_sign=mean_sign,
            sign_mcse=sign_mcse,
            acceptance_rate=float(total_acc / float(tot_sweeps * self.n_slices)),
            max_green_drift=float(max_drift),
            observables=means_reweighted,
            wall_time_s=round(float(wall_s), 5),
            sweep_rate_per_s=round(float(tot_sweeps / max(wall_s, 1e-9)), 3),
        )
        out: dict[str, Any] = {
            "chain_result": chain_res,
            "series_numerator": {k: np.asarray(v, dtype=np.float64) for k, v in series.items()},
            "sign_series": sgn_arr,
            "pair_corr_by_r": final_pair_r,
            "final_green_sym": self._to_symmetric_green(g_up),
        }
        if record_parity_trace:
            out["final_fields"] = fields.copy()
        return out

    def run_multichain(
        self,
        *,
        seeds: Sequence[int] = (101, 202, 303, 404),
        n_warmup_sweeps: int = 80,
        n_meas_sweeps: int = 240,
        update_strategy: Literal[
            "full_recompute", "sherman_morrison_rank1", "woodbury_delayed_gemm"
        ] = "sherman_morrison_rank1",
        delay_k: int = 4,
        measure_susceptibility: bool = False,
        ed_reference: dict[str, float] | None = None,
        trotter_budget_map: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run independent seeded chains and aggregate MCSE, Madras-Sokal tau_int, ESS, and ED parity."""
        with threadpool_limits(limits=1):
            chain_outputs = [
                self.run_single_chain(
                    seed=int(s),
                    n_warmup_sweeps=n_warmup_sweeps,
                    n_meas_sweeps=n_meas_sweeps,
                    update_strategy=update_strategy,
                    delay_k=delay_k,
                    measure_susceptibility=measure_susceptibility,
                )
                for s in seeds
            ]
        chains = [c["chain_result"] for c in chain_outputs]
        mean_sign = float(np.mean([c.mean_sign for c in chains]))
        sign_mcse = (
            float(np.std([c.mean_sign for c in chains], ddof=1) / math.sqrt(len(chains)))
            if len(chains) > 1
            else chains[0].sign_mcse
        )
        total_wall = float(sum(c.wall_time_s for c in chains))

        # Recompute between-chain & pooled within-chain autocorrelation stats cleanly
        obs_keys = tuple(chain_outputs[0]["series_numerator"].keys())
        estimates: dict[str, dict[str, Any]] = {}
        pair_r_keys = list(chain_outputs[0]["pair_corr_by_r"].keys())
        pair_r_summary: dict[str, dict[str, float]] = {}
        for rk in pair_r_keys:
            rvals = np.array([c["pair_corr_by_r"][rk] for c in chain_outputs], dtype=np.float64)
            pair_r_summary[rk] = {
                "mean": float(np.mean(rvals)),
                "mcse": float(np.std(rvals, ddof=1) / math.sqrt(len(rvals))) if len(rvals) > 1 else 0.0,
            }

        for k in obs_keys:
            chain_means = np.array([c.observables[k] for c in chains], dtype=np.float64)
            mean_val = float(np.mean(chain_means))
            # Between-chain MCSE across independent seeds
            mcse_chain = (
                float(np.std(chain_means, ddof=1) / math.sqrt(len(chains))) if len(chains) > 1 else 0.0
            )
            # Pooled within-chain jackknife & tau_int using ratio numerator / mean_sign
            taus = []
            jk_vars = []
            for c_out in chain_outputs:
                num = c_out["series_numerator"][k]
                sgn = c_out["sign_series"]
                eff_series = num / max(abs(mean_sign), 1e-12) if abs(mean_sign - 1.0) > 1e-12 else num
                taus.append(float(integrated_autocorrelation_time(eff_series)))
                if abs(mean_sign - 1.0) > 1e-12:
                    _, jk_err = jackknife_error(
                        np.column_stack([num, sgn]),
                        lambda a: float(np.mean(a[:, 0]) / np.mean(a[:, 1]))
                        if abs(np.mean(a[:, 1])) > 1e-12
                        else 0.0,
                    )
                else:
                    _, jk_err = jackknife_error(num, np.mean)
                jk_vars.append(float(jk_err**2))
            mcse_within = float(math.sqrt(sum(jk_vars)) / len(chains))
            mcse = max(mcse_chain, mcse_within)
            tau_int = max(0.5, float(np.mean(taus)))
            n_tot = len(chains) * int(n_meas_sweeps)
            ess = float(n_tot / (2.0 * tau_int))

            ed_ref = None if ed_reference is None else ed_reference.get(k)
            t_bud = 0.0 if trotter_budget_map is None else float(trotter_budget_map.get(k, 0.05))
            within_bud = None
            if ed_ref is not None:
                # Combined 3*MCSE + preregistered Trotter budget
                within_bud = bool(abs(mean_val - float(ed_ref)) <= (3.0 * mcse + t_bud + 1e-9))

            estimates[k] = QMCObservableEstimate(
                name=k,
                mean=mean_val,
                mcse=mcse,
                tau_int=tau_int,
                ess=ess,
                n_chains=len(chains),
                n_samples_per_chain=int(n_meas_sweeps),
                ed_reference=ed_ref,
                trotter_budget=t_bud if ed_ref is not None else None,
                within_budget=within_bud,
                units="inv_t" if "susceptibility" in k else ("t" if "energy" in k else "dimensionless"),
            ).to_dict()

        return {
            "mean_sign": mean_sign,
            "sign_mcse": sign_mcse,
            "acceptance_rate": float(np.mean([c.acceptance_rate for c in chains])),
            "max_green_drift": float(max(c.max_green_drift for c in chains)),
            "observables": estimates,
            "pair_corr_by_r": pair_r_summary,
            "chains": [c.to_dict() for c in chains],
            "wall_time_s": round(total_wall, 5),
            "sweep_rate_per_s": round(
                float(len(chains) * (n_warmup_sweeps + n_meas_sweeps) / max(total_wall, 1e-9)), 3
            ),
            "ess_pair_sf_per_second": round(
                float(estimates["pair_structure_factor"]["ess"] / max(total_wall, 1e-9)), 3
            ),
            "final_green_sym": chain_outputs[0]["final_green_sym"],
        }


def exact_grand_canonical_ed_reference(
    lx: int,
    ly: int,
    *,
    t: float = 1.0,
    U: float = -4.0,
    mu: float = -2.6,
    beta: float = 2.0,
    boundary: Literal["pbc", "obc"] = "obc",
    double_bond_convention: Literal["pbc_unique_edges", "pbc_standard_kspace", "obc"] = "obc",
) -> dict[str, float]:
    """Exact finite-temperature grand-canonical ED reference sharing identical hopping matrix K."""
    n = int(lx) * int(ly)
    if n > 4:
        raise ValueError("Exact full-Fock reference limited to n_sites <= 4")
    k_mat, parity, bonds = build_2d_hubbard_kinetic(
        lx, ly, t=float(t), boundary=boundary, double_bond_convention=double_bond_convention
    )
    bond_tuples = tuple((i, j, float(t_ij), 1.0 if (i % ly) == (j % ly) else 0.0) for i, j, t_ij in bonds)
    cl = ExactFermionCluster(
        name=f"ed_{lx}x{ly}_{boundary}",
        n_sites=n,
        bonds=bond_tuples,
        bipartite_parity=parity,
        U=float(U),
    )
    temp = 1.0 / float(beta)
    th = cl.thermal_ensemble_observables(temp=temp, ensemble_mode="grand_canonical_fixed_mu", mu=float(mu))
    chi_pair = cl.grand_canonical_pair_susceptibility(temp=temp, mu=float(mu))
    # Notice: ExactFermionCluster grand_canonical solves H_grand = K + U n_up n_dn - mu N,
    # so th["internal_energy"] is <H_grand>, i.e. grand_energy_per_site = th["internal_energy"] / N!
    grand_e = float(th["internal_energy"] / float(n))
    mean_n = float(th["filling_per_site"])
    docc = float(th["mean_double_occupancy"])
    internal_e = grand_e + float(mu) * mean_n
    return {
        "density": mean_n,
        "double_occupancy": docc,
        "energy_per_site": internal_e,
        "grand_energy_per_site": grand_e,
        "pair_structure_factor": float(th["pair_structure_factor"]),
        "cdw_staggered_sf": float(th["cdw_staggered_sf"]),
        "pair_susceptibility": float(chi_pair),
    }
