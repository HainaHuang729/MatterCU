"""GQ2 continuous-field Hamiltonian Monte Carlo (HMC) for attractive Hubbard with Leapfrog & Omelyan integrators."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Literal

import numpy as np
from scipy.linalg import expm

from mattercu.gqmc.stabilization import (
    build_2d_hubbard_kinetic,
    stable_green_and_logdet,
    udt_multiply_left,
)
from mattercu.montecarlo.analysis import integrated_autocorrelation_time, jackknife_error

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


_OMELYAN_LAMBDA = 0.1931833275037836


class ContinuousHubbardHMC:
    """Continuous Gaussian HS HMC sampler (`phi_{l,i} in R`) for spin-balanced attractive Hubbard (U < 0).

    Note: HMC fictitious trajectory time is purely a statistical sampling coordinate, NOT physical electron time.
    """

    def __init__(
        self,
        lx: int = 2,
        ly: int = 2,
        *,
        t: float = 1.0,
        U: float = -4.0,
        mu: float = -2.6,
        beta: float = 2.0,
        dtau: float = 0.10,
        n_wrap: int = 5,
        boundary: Literal["pbc", "obc"] = "pbc",
        double_bond_convention: Literal[
            "pbc_unique_edges", "pbc_standard_kspace", "obc"
        ] = "pbc_unique_edges",
    ) -> None:
        if U >= 0.0:
            raise ValueError("Continuous density-channel HMC benchmark applies to attractive U < 0")
        self.lx = int(lx)
        self.ly = int(ly)
        self.n_sites = self.lx * self.ly
        self.t = float(t)
        self.U = float(U)
        self.mu = float(mu)
        self.beta = float(beta)
        self.dtau = float(dtau)
        self.n_slices = int(round(self.beta / self.dtau))
        self.n_wrap = max(1, int(n_wrap))
        self.c_hs = math.sqrt(self.dtau * abs(self.U))

        self.k_mat, self.bipartite_parity, _ = build_2d_hubbard_kinetic(
            self.lx,
            self.ly,
            t=self.t,
            boundary=boundary,
            double_bond_convention=double_bond_convention,
        )
        mu_eff = self.mu - 0.5 * self.U
        h0 = self.k_mat - mu_eff * np.eye(self.n_sites, dtype=np.float64)
        with threadpool_limits(limits=1):
            self.t_half = expm(-0.5 * self.dtau * h0)
            self.t_half_inv = expm(+0.5 * self.dtau * h0)
            self.t_full = expm(-self.dtau * h0)

    def _b_slice(self, phi_slice: np.ndarray) -> np.ndarray:
        arg = np.clip(self.c_hs * phi_slice, -40.0, 40.0)
        return np.exp(arg)[:, None] * self.t_full

    def action_force_and_greens(self, phi: np.ndarray) -> tuple[float, np.ndarray, list[np.ndarray]]:
        """Evaluate exact S_eff(phi), gradient dS_eff/dphi, and working Green's functions at all slices."""
        n = self.n_sites
        l_tot = self.n_slices

        b_list = [self._b_slice(phi[l_idx]) for l_idx in range(l_tot)]

        # Sweep forward with UDT checkpoints at chunk boundaries + exact wrap inside chunks
        u_f, d_f, t_f = np.eye(n), np.ones(n), np.eye(n)
        f_checkpoints: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {-1: (u_f, d_f, t_f)}
        prod_f = np.eye(n)
        for l_idx in range(l_tot):
            prod_f = b_list[l_idx] @ prod_f
            if (l_idx + 1) % self.n_wrap == 0 or l_idx == l_tot - 1:
                u_f, d_f, t_f = udt_multiply_left(prod_f, u_f, d_f, t_f)
                prod_f = np.eye(n)
                f_checkpoints[l_idx] = (u_f, d_f, t_f)

        # Evaluate G_work at chunk boundaries stably; wrap intermediate slices within chunk (n_wrap<=5)
        logdet_val = 0.0
        g_list: list[np.ndarray] = [None] * l_tot  # type: ignore[list-item]
        q_checkpoints: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        u_q, d_q, t_q = np.eye(n), np.ones(n), np.eye(n)
        q_checkpoints[l_tot - 1] = (u_q, d_q, t_q)
        prod_bt = np.eye(n)
        for l_idx in range(l_tot - 1, 0, -1):
            prod_bt = b_list[l_idx].T @ prod_bt
            if l_idx % self.n_wrap == 0:
                u_q, d_q, t_q = udt_multiply_left(prod_bt, u_q, d_q, t_q)
                prod_bt = np.eye(n)
                q_checkpoints[l_idx - 1] = (u_q, d_q, t_q)

        # Build Green's function cleanly across chunks
        chunk_starts = list(range(0, l_tot, self.n_wrap))
        for c_start in chunk_starts:
            c_end = min(c_start + self.n_wrap - 1, l_tot - 1)
            uf, df, tf = f_checkpoints[c_end]
            uq, dq, tq = q_checkpoints[c_end]
            g_end, ld, _ = stable_green_and_logdet(uf, df, tf, uq, dq, tq)
            if c_end == l_tot - 1:
                logdet_val = ld
            g_list[c_end] = g_end
            # Backward wrap within short chunk [c_start .. c_end]: G(l-1) = B(l)^{-1} G(l) B(l)
            g_cur = g_end
            for l_idx in range(c_end, c_start, -1):
                b_l = b_list[l_idx]
                b_inv = np.linalg.inv(b_l)
                g_cur = (b_inv @ g_cur) @ b_l
                g_list[l_idx - 1] = g_cur

        g_diag = np.array([np.diag(g_l) for g_l in g_list], dtype=np.float64)
        s_boson = 0.5 * float(np.sum(phi * phi)) + self.c_hs * float(np.sum(phi))
        s_eff = s_boson - 2.0 * logdet_val
        grad = phi - self.c_hs * (1.0 - 2.0 * g_diag)
        return float(s_eff), grad, g_list

    def check_force_against_fd(self, phi: np.ndarray, *, eps: float = 1e-6) -> float:
        """Verify analytical HMC gradient dS_eff/dphi against central finite differences."""
        _, grad, _ = self.action_force_and_greens(phi)
        fd_grad = np.zeros_like(phi)
        for l_idx in range(phi.shape[0]):
            for i in range(phi.shape[1]):
                p_p = phi.copy()
                p_m = phi.copy()
                p_p[l_idx, i] += eps
                p_m[l_idx, i] -= eps
                sp, _, _ = self.action_force_and_greens(p_p)
                sm, _, _ = self.action_force_and_greens(p_m)
                fd_grad[l_idx, i] = (sp - sm) / (2.0 * eps)
        return float(np.max(np.abs(grad - fd_grad)))

    def _integrate(
        self,
        phi0: np.ndarray,
        mom0: np.ndarray,
        *,
        step_size: float,
        n_steps: int,
        integrator: Literal["leapfrog", "omelyan"],
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, list[np.ndarray]]:
        phi = phi0.copy()
        mom = mom0.copy()
        eps = float(step_size)
        s_cur, grad, g_list = self.action_force_and_greens(phi)

        if integrator == "leapfrog":
            mom = mom - 0.5 * eps * grad
            for st in range(n_steps):
                phi = phi + eps * mom
                s_cur, grad, g_list = self.action_force_and_greens(phi)
                if st < n_steps - 1:
                    mom = mom - eps * grad
                else:
                    mom = mom - 0.5 * eps * grad
        elif integrator == "omelyan":
            lam = _OMELYAN_LAMBDA
            for _ in range(n_steps):
                phi = phi + lam * eps * mom
                _, grad, _ = self.action_force_and_greens(phi)
                mom = mom - 0.5 * eps * grad
                phi = phi + (1.0 - 2.0 * lam) * eps * mom
                _, grad, _ = self.action_force_and_greens(phi)
                mom = mom - 0.5 * eps * grad
                phi = phi + lam * eps * mom
            s_cur, grad, g_list = self.action_force_and_greens(phi)
        else:
            raise ValueError(f"Unknown integrator {integrator!r}")
        return phi, mom, s_cur, grad, g_list

    def run_hmc(
        self,
        *,
        seed: int = 2026,
        integrator: Literal["leapfrog", "omelyan"] = "leapfrog",
        step_size: float = 0.08,
        n_steps: int = 8,
        n_warmup: int = 40,
        n_traj: int = 120,
    ) -> dict[str, Any]:
        """Run bounded HMC sampling returning observables, reversibility check, |dH|, and ESS/s."""
        rng = np.random.default_rng(int(seed))
        phi = 0.1 * rng.standard_normal((self.n_slices, self.n_sites))
        s_cur, _, g_list = self.action_force_and_greens(phi)

        # Time-reversibility check before trajectory sampling: integrate forward then negate momentum and backward
        mom_rev = rng.standard_normal(phi.shape)
        phi_f, mom_f, _, _, _ = self._integrate(
            phi, mom_rev, step_size=step_size, n_steps=n_steps, integrator=integrator
        )
        phi_b, mom_b, _, _, _ = self._integrate(
            phi_f, -mom_f, step_size=step_size, n_steps=n_steps, integrator=integrator
        )
        rev_phi_err = float(np.max(np.abs(phi_b - phi)))
        rev_mom_err = float(np.max(np.abs((-mom_b) - mom_rev)))

        dens_list: list[float] = []
        ps_list: list[float] = []
        dh_list: list[float] = []
        n_acc = 0
        t0 = perf_counter()
        with threadpool_limits(limits=1):
            for tr in range(int(n_warmup) + int(n_traj)):
                mom0 = rng.standard_normal(phi.shape)
                h0 = s_cur + 0.5 * float(np.sum(mom0 * mom0))
                phi_new, mom_new, s_new, _, g_new = self._integrate(
                    phi, mom0, step_size=step_size, n_steps=n_steps, integrator=integrator
                )
                h1 = s_new + 0.5 * float(np.sum(mom_new * mom_new))
                dh = float(h1 - h0)
                u_r = float(rng.random())
                if dh < 0.0 or u_r < math.exp(-min(dh, 500.0)):
                    phi = phi_new
                    s_cur = s_new
                    g_list = g_new
                    n_acc += 1
                if tr >= int(n_warmup):
                    dh_list.append(abs(dh))
                    d_vals = []
                    p_vals = []
                    for g_w in g_list:
                        gs = (self.t_half @ g_w) @ self.t_half_inv
                        n_i = 1.0 - np.diag(gs)
                        d_vals.append(float(2.0 * np.mean(n_i)))
                        c_m = np.eye(self.n_sites) - gs.T
                        p_m = c_m * c_m
                        np.fill_diagonal(p_m, 0.5 * (1.0 - 2.0 * n_i + 2.0 * (n_i * n_i)))
                        p_vals.append(float(np.sum(p_m) / float(self.n_sites)))
                    dens_list.append(float(np.mean(d_vals)))
                    ps_list.append(float(np.mean(p_vals)))

        wall_s = perf_counter() - t0
        ps_arr = np.asarray(ps_list, dtype=np.float64)
        dens_arr = np.asarray(dens_list, dtype=np.float64)
        tau_ps = max(0.5, float(integrated_autocorrelation_time(ps_arr)))
        ess_ps = float(len(ps_arr) / (2.0 * tau_ps))
        dens_mean, dens_mcse = jackknife_error(dens_arr, np.mean)
        ps_mean, ps_mcse = jackknife_error(ps_arr, np.mean)
        return {
            "integrator": integrator,
            "step_size": float(step_size),
            "n_steps": int(n_steps),
            "acceptance_rate": float(n_acc / float(n_warmup + n_traj)),
            "mean_abs_delta_h": float(np.mean(dh_list)),
            "reversibility_max_phi_err": rev_phi_err,
            "reversibility_max_mom_err": rev_mom_err,
            "density_mean": float(dens_mean),
            "density_mcse": float(dens_mcse),
            "pair_sf_mean": float(ps_mean),
            "pair_sf_mcse": float(ps_mcse),
            "tau_int_pair_sf": tau_ps,
            "ess_pair_sf": ess_ps,
            "wall_time_s": round(float(wall_s), 5),
            "ess_per_second": round(float(ess_ps / max(wall_s, 1e-9)), 3),
        }
