"""M1 PairingAD: Forward-mode AD through symmetry-resolved pairing kernels and fixed-filling mu(theta) (Issue #26)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from mattercu.contracts.cu_transfer import PairingADReport
from mattercu.inference.differentiable import DualArray
from mattercu.sis.symbolic import KB_EV_PER_K
from mattercu.sis.symmetry import SymmetryProjector, k_mesh_fractional
from mattercu.structure.presets import ndnio2

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def _dual_cos(x: DualArray) -> DualArray:
    val = np.cos(x.val)
    deriv = (-np.sin(x.val))[..., None] * x.deriv
    return DualArray(val, deriv)


def _dual_exp(x: DualArray) -> DualArray:
    val = np.exp(np.clip(x.val, -200.0, 200.0))
    deriv = val[..., None] * x.deriv
    return DualArray(val, deriv)


def _dual_tanh(x: DualArray) -> DualArray:
    th = np.tanh(x.val)
    sech2 = 1.0 - th**2
    deriv = sech2[..., None] * x.deriv
    return DualArray(th, deriv)


def _dual_pairing_weight(
    xi: DualArray, temp_k: float, omega_sf_ev: float = 0.45, eta_ev: float = 4.0e-3
) -> DualArray:
    """Exact differentiable cell/Lorentzian-cutoff Matsubara weight w(xi) = tanh(beta*xi/2)/(2*xi) * cutoff."""
    beta = 1.0 / (KB_EV_PER_K * float(temp_k))
    # Smooth everywhere via (xi^2 + eta_k^2)^(-1/2) analytic regularization
    eta = float(eta_ev)
    r = np.sqrt(xi.val**2 + eta**2)
    r_deriv = (xi.val / r)[..., None] * xi.deriv
    r_dual = DualArray(r, r_deriv)
    th = _dual_tanh(DualArray(0.5 * beta * r_dual.val, 0.5 * beta * r_dual.deriv))
    w_raw = th / (2.0 * r_dual)
    cut = (omega_sf_ev**2) / ((r_dual * r_dual) + (omega_sf_ev**2))
    return w_raw * cut


class PairingAD:
    """Differentiable bilayer & single-band pairing eigenpair solver extending SIS and DualArray."""

    PARAM_NAMES: tuple[str, ...] = (
        "t_parallel_ev",
        "t_perp_ev",
        "delta_eg_ev",
        "u_eff_ev",
        "jh_ev",
        "filling",
    )

    # Archived La3Ni2O7 DFT+Wannier baseline (from benchmarks/results/abinitio_la3ni2o7_phy_summary.json)
    ARCHIVED_LA3NI2O7_DEFAULTS: dict[str, float] = {
        "t_parallel_ev": 0.4432,
        "t_perp_ev": 0.58724,
        "delta_eg_ev": 0.36785,
        "u_eff_ev": 0.72,
        "jh_ev": 0.14,
        "filling": 1.50,
    }

    # Illustrative DFT-derived hydrostatic pressure slopes d(theta_j)/dP [unit / GPa] around 20 GPa I4/mmm phase
    LA3NI2O7_PRESSURE_PATH: dict[str, float] = {
        "t_parallel_ev": 0.0045,
        "t_perp_ev": 0.0095,
        "delta_eg_ev": -0.0030,
        "u_eff_ev": -0.0040,
        "jh_ev": 0.0,
        "filling": 0.0,
    }

    def __init__(self, *, mesh_shape: tuple[int, int, int] = (14, 14, 1), eta_ev: float = 4.0e-3) -> None:
        self.mesh_shape = mesh_shape
        self.eta_ev = float(eta_ev)
        self.k_frac = k_mesh_fractional(*mesh_shape)
        self.nk = self.k_frac.shape[0]
        # Build D4h bilayer-planar symmetry projector (kx, ky conventional BZ closed under all 16 ops)
        mat = ndnio2()
        self.projector = SymmetryProjector.from_material(mat)
        self._projs = self.projector.k_space_pair_projectors(self.k_frac, parity="even_singlet")
        # In D4h (or I4/mmm symmetric point group): pick A1g (s+/- candidate) and B1g (planar d-wave candidate)
        self._basis_a1g = (
            self.projector.irrep_basis(self._projs["A1g"]) if "A1g" in self._projs else np.eye(self.nk)
        )
        self._basis_b1g = (
            self.projector.irrep_basis(self._projs["B1g"]) if "B1g" in self._projs else np.eye(self.nk)
        )

    @staticmethod
    def _pack_duals(params: Mapping[str, float]) -> tuple[dict[str, DualArray], int]:
        n_p = len(PairingAD.PARAM_NAMES)
        out: dict[str, DualArray] = {}
        for idx, name in enumerate(PairingAD.PARAM_NAMES):
            tan = np.zeros(n_p, dtype=np.float64)
            tan[idx] = 1.0
            out[name] = DualArray(np.asarray(float(params[name]), dtype=np.float64), tan)
        return out, n_p

    def _bilayer_bands_and_mu(
        self,
        duals: dict[str, DualArray],
        temp_k: float,
    ) -> tuple[DualArray, DualArray, DualArray]:
        """Compute bonding (xi_+) & antibonding (xi_-) bands with implicit d(mu)/d(theta) at fixed filling."""
        kx2 = 2.0 * math.pi * self.k_frac[:, 0]
        ky2 = 2.0 * math.pi * self.k_frac[:, 1]
        c_plus = np.cos(kx2) + np.cos(ky2)
        c_minus = np.cos(kx2) - np.cos(ky2)
        c_diag = np.cos(kx2) * np.cos(ky2)

        t_par = duals["t_parallel_ev"]
        t_perp = duals["t_perp_ev"]
        d_eg = duals["delta_eg_ev"]
        fill_tgt = duals["filling"]

        def _scale(d: DualArray, arr: np.ndarray) -> DualArray:
            return DualArray(d.val * arr, arr[..., None] * d.deriv)

        # Effective 2-band bonding (-) and antibonding (+) bilayer dispersion incorporating delta_eg & d_{x^2-y^2}/d_{z^2} mixing
        e_in = _scale(t_par, -2.0 * c_plus + 0.50 * c_diag)
        # Hybridization splits bonding vs antibonding bands monotonically with t_perp + d_eg
        f_mix = 1.0 - 0.15 * (c_minus**2)
        s_sq_val = (0.5 * d_eg.val) ** 2 + (t_perp.val * f_mix) ** 2
        s_tan = (0.25 * d_eg.val / np.maximum(np.sqrt(s_sq_val), 1e-12))[..., None] * d_eg.deriv + (
            t_perp.val * (f_mix**2) / np.maximum(np.sqrt(s_sq_val), 1e-12)
        )[..., None] * t_perp.deriv
        hybrid_split = DualArray(np.sqrt(s_sq_val), s_tan)

        e_bond = e_in - hybrid_split
        e_anti = e_in + hybrid_split

        # Solve mu from total filling n(mu) = 2 * mean(f(e_bond - mu) + f(e_anti - mu)) / 2 * 2 = 2 bands => in [0, 4], we normalize per-spin bilayer [0, 2]
        beta = 1.0 / (KB_EV_PER_K * max(float(temp_k), 40.0))

        def fill_val(mu0: float) -> float:
            fb = 1.0 / (np.exp(np.clip(beta * (e_bond.val - mu0), -200.0, 200.0)) + 1.0)
            fa = 1.0 / (np.exp(np.clip(beta * (e_anti.val - mu0), -200.0, 200.0)) + 1.0)
            return float(np.mean(fb + fa))

        mu_0 = float(
            brentq(
                lambda m: fill_val(m) - float(fill_tgt.val),
                float(np.min(e_bond.val)) - 3.0,
                float(np.max(e_anti.val)) + 3.0,
            )
        )
        # Implicit differentiation d(mu)/d(theta) = (d(fill_tgt)/dtheta - sum_k df/dtheta) / sum_k (-df/dmu)
        fb = 1.0 / (np.exp(np.clip(beta * (e_bond.val - mu_0), -200.0, 200.0)) + 1.0)
        fa = 1.0 / (np.exp(np.clip(beta * (e_anti.val - mu_0), -200.0, 200.0)) + 1.0)
        dfb = -beta * fb * (1.0 - fb)  # df/de < 0
        dfa = -beta * fa * (1.0 - fa)
        dn_dmu = float(-np.mean(dfb + dfa))
        dn_dtheta = np.mean(dfb[:, None] * e_bond.deriv + dfa[:, None] * e_anti.deriv, axis=0)
        mu_tan = (fill_tgt.deriv - dn_dtheta) / max(dn_dmu, 1e-12)
        mu_dual = DualArray(np.asarray(mu_0, dtype=np.float64), mu_tan)

        xi_bond = e_bond - mu_dual
        xi_anti = e_anti - mu_dual
        return xi_bond, xi_anti, mu_dual

    def build_bilayer_kernel_dual(
        self,
        params: Mapping[str, float],
        *,
        temp_k: float,
        irrep: str = "A1g",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Construct symmetrized Hermitian K_tilde + tangent dK/dtheta AND unsymmetrized K_unsym on discrete mesh."""
        duals, n_p = self._pack_duals(params)
        xi_b, xi_a, _ = self._bilayer_bands_and_mu(duals, temp_k)

        # Two-band effective pairing weight combining bonding & antibonding pockets (equal density normalization)
        w_b = _dual_pairing_weight(xi_b, temp_k, eta_ev=self.eta_ev)
        w_a = _dual_pairing_weight(xi_a, temp_k, eta_ev=self.eta_ev)
        w_tot = DualArray(
            0.5 * (w_b.val + w_a.val) / float(self.nk),
            0.5 * (w_b.deriv + w_a.deriv) / float(self.nk),
        )
        sqrt_w_val = np.sqrt(np.maximum(w_tot.val, 1e-18))
        sqrt_w_deriv = (0.5 / sqrt_w_val)[..., None] * w_tot.deriv
        sqrt_w = DualArray(sqrt_w_val, sqrt_w_deriv)

        # Analytic dual spin/Hund pairing vertex in (k - k') space:
        # Spin susceptibility proxy with interlayer J_perp ~ 4 t_perp^2 / U and Hund enhancement J_H
        u_eff = duals["u_eff_ev"]
        jh = duals["jh_ev"]
        t_par = duals["t_parallel_ev"]
        t_perp = duals["t_perp_ev"]

        nx, ny, _ = self.mesh_shape
        idx_x = np.arange(nx)
        idx_y = np.arange(ny)
        gx, gy = np.meshgrid(idx_x, idx_y, indexing="ij")
        ix, iy = gx.ravel(), gy.ravel()
        qx = 2.0 * math.pi * ((ix[:, None] - ix[None, :]) / float(nx))
        qy = 2.0 * math.pi * ((iy[:, None] - iy[None, :]) / float(ny))
        nested_fac = 0.5 * (1.0 - 0.5 * (np.cos(qx) + np.cos(qy)))  # Peaks at (pi, pi) AF vector (value 1)
        small_q_fac = 0.5 * (1.0 + 0.5 * (np.cos(qx) + np.cos(qy)))  # Peaks at (0, 0)

        # Pairing vertex kernel modulated by microscopic couplings:
        # Stoner-enhanced antiferromagnetic spin fluctuation at (pi, pi) + Hund-enhanced interlayer s+/- attraction
        j_eff_ratio = DualArray(
            (u_eff.val + 1.2 * jh.val) / np.maximum(4.0 * t_par.val, 0.2),
            (
                u_eff.deriv
                + 1.2 * jh.deriv
                - ((u_eff.val + 1.2 * jh.val) / np.maximum(4.0 * t_par.val, 0.2)) * 4.0 * t_par.deriv
            )
            / np.maximum(4.0 * t_par.val, 0.2),
        )
        j_perp_sq = t_perp * t_perp / DualArray(np.asarray(max(u_eff.val, 0.2)), np.asarray(u_eff.deriv))

        # In A1g (s+/- interlayer): interlayer t_perp^2 / U adds net pairing strength at small q vs repulsion at large q;
        # Wait: standard s+/- pairing with bonding/antibonding sign flip uses positive V_q at (pi, pi) if opposite sign, OR effective intra/inter kernel
        if irrep == "A1g":
            # Effective s+/- gap equation in projected D4h A1g subspace:
            # repulsive (pi, pi) AF spin-fluctuation kernel (+V * nested_fac) connects opposite-sign
            # extended-s pockets, reinforced by small-q interlayer J_perp attraction (-J_perp * small_q_fac).
            v_val = 4.2 * (u_eff.val + 1.2 * jh.val) * nested_fac - 3.6 * j_perp_sq.val * small_q_fac
            v_deriv = (
                4.2 * nested_fac[..., None] * (u_eff.deriv + 1.2 * jh.deriv)
                - 3.6 * small_q_fac[..., None] * j_perp_sq.deriv
            )
        else:
            # Planar B1g d_{x^2-y^2}: repulsive AF spin fluctuation peaking at (pi, pi)
            v_val = (4.2 * u_eff.val * (1.0 + 0.4 * j_eff_ratio.val)) * nested_fac
            v_deriv = nested_fac[..., None] * (
                4.2 * (1.0 + 0.4 * j_eff_ratio.val) * u_eff.deriv + 4.2 * u_eff.val * 0.4 * j_eff_ratio.deriv
            )

        v_dual = DualArray(v_val, v_deriv)

        # Matrix element: K_tilde[i, j] = -sqrt_w[i] * V[i, j] * sqrt_w[j]
        sw_v = sqrt_w.val
        sw_d = sqrt_w.deriv
        k_val = -(sw_v[:, None] * v_dual.val * sw_v[None, :])
        k_deriv = -(
            sw_d[:, None, :] * (v_dual.val * sw_v[None, :])[..., None]
            + (sw_v[:, None] * sw_v[None, :])[..., None] * v_dual.deriv
            + (sw_v[:, None] * v_dual.val)[..., None] * sw_d[None, :, :]
        )
        k_val = 0.5 * (k_val + k_val.T)
        k_deriv = 0.5 * (k_deriv + np.swapaxes(k_deriv, 0, 1))

        # Also form unsymmetrized non-Hermitian gap matrix K_unsym = -V @ diag(w) (same eigenvalues!)
        w_v = w_tot.val
        w_d = w_tot.deriv
        k_unsym_val = -(v_dual.val * w_v[None, :])
        k_unsym_deriv = -(v_dual.deriv * w_v[None, :, None] + v_dual.val[..., None] * w_d[None, :, :])
        return k_val, k_deriv, k_unsym_val, k_unsym_deriv, n_p

    def _solve_irrep_ad(
        self,
        params: Mapping[str, float],
        *,
        temp_k: float,
        irrep: str = "A1g",
        deg_tol: float = 1e-3,
    ) -> dict[str, Any]:
        k_val, k_deriv, ku_val, ku_deriv, n_p = self.build_bilayer_kernel_dual(
            params, temp_k=temp_k, irrep=irrep
        )
        q_sub = self._basis_a1g if irrep == "A1g" else self._basis_b1g
        with threadpool_limits(limits=1):
            k_blk = 0.5 * (q_sub.T @ k_val @ q_sub + (q_sub.T @ k_val @ q_sub).T)
            evals, evecs = np.linalg.eigh(k_blk)
            top = int(np.argmax(evals))
            lam1 = float(evals[top])
            lam2 = float(evals[top - 1]) if len(evals) > 1 else float("-inf")
            deg_gap = max(lam1 - lam2, 0.0)
            u_top = q_sub @ evecs[:, top]
            # Project onto subspace top-2 vectors if near-degenerate
            sub_k = 2 if (deg_gap < deg_tol and len(evals) > 1) else 1
            u_sub = q_sub @ evecs[:, -sub_k:]

            # Check non-Hermitian left/right eigenvectors in same subspace
            ku_blk = q_sub.T @ ku_val @ q_sub
            w_eig, vl, vr = None, None, None
            from scipy.linalg import eig as sp_eig

            w_eig, vl, vr = sp_eig(ku_blk, left=True, right=True)
            top_nh = int(np.argmax(w_eig.real))
            lam_nh = float(w_eig[top_nh].real)
            vl_vec = q_sub @ vl[:, top_nh]
            vr_vec = q_sub @ vr[:, top_nh]
            denom_lr = complex(np.vdot(vl_vec, vr_vec))

        grads: dict[str, float] = {}
        sub_grads: dict[str, float] = {}
        nh_max_err = 0.0
        for p_idx, pname in enumerate(self.PARAM_NAMES):
            dk = k_deriv[..., p_idx]
            d_lam = float(u_top.T @ dk @ u_top)
            grads[pname] = d_lam
            # Gauge-invariant subspace trace average gradient: (1/m) Tr(U_sub^T dK U_sub)
            sub_grads[pname] = float(np.trace(u_sub.T @ dk @ u_sub) / float(sub_k))
            if abs(denom_lr) > 1e-12:
                dku = ku_deriv[..., p_idx]
                d_lam_nh = float(np.real(np.vdot(vl_vec, dku @ vr_vec) / denom_lr))
                nh_max_err = max(nh_max_err, abs(d_lam_nh - d_lam) / max(abs(d_lam), 1e-6))

        return {
            "lambda_pair": lam1,
            "lambda_nonhermitian": lam_nh,
            "degeneracy_gap": deg_gap,
            "gradients": grads,
            "subspace_trace_gradient": sub_grads,
            "nonhermitian_lr_err": nh_max_err,
            "k_val": k_val,
        }

    def solve_bilayer_ad(
        self,
        *,
        model_id: str = "La3Ni2O7_bilayer_ad",
        params: Mapping[str, float] | None = None,
        irrep: str = "A1g",
        temps_k: Sequence[float] = (15.0, 35.0, 65.0, 100.0, 145.0),
        pressure_path: Mapping[str, float] | None = None,
        fd_step: float = 1e-5,
    ) -> PairingADReport:
        """Evaluate AD gradients, finite-difference parity, dT_pair/dtheta, pressure path, and FP32 check."""
        p_use = dict(self.ARCHIVED_LA3NI2O7_DEFAULTS if params is None else params)
        ts = tuple(sorted(float(t) for t in temps_k))

        def eval_lam_at(t: float) -> float:
            k_v, _, _, _, _ = self.build_bilayer_kernel_dual(p_use, temp_k=t, irrep=irrep)
            q_sub = self._basis_a1g if irrep == "A1g" else self._basis_b1g
            with threadpool_limits(limits=1):
                return float(
                    np.max(np.linalg.eigvalsh(0.5 * (q_sub.T @ k_v @ q_sub + (q_sub.T @ k_v @ q_sub).T)))
                )

        lam_scan = [eval_lam_at(t) for t in ts]
        t_pair = None
        for i in range(len(ts) - 1):
            if (lam_scan[i] - 1.0) * (lam_scan[i + 1] - 1.0) <= 0.0 and lam_scan[i] != lam_scan[i + 1]:
                t_pair = float(
                    brentq(lambda t: eval_lam_at(t) - 1.0, ts[i], ts[i + 1], xtol=5e-2, maxiter=16)
                )
                break

        t_eval = t_pair if t_pair is not None else 60.0
        sol = self._solve_irrep_ad(p_use, temp_k=t_eval, irrep=irrep)

        # Verify ALL gradients against central finite differences
        max_rel_fd = 0.0
        fd_grads: dict[str, float] = {}
        for pname in self.PARAM_NAMES:
            h = fd_step * max(abs(p_use[pname]), 0.1)
            pp = dict(p_use)
            pm = dict(p_use)
            pp[pname] = p_use[pname] + h
            pm[pname] = p_use[pname] - h
            kp, _, _, _, _ = self.build_bilayer_kernel_dual(pp, temp_k=t_eval, irrep=irrep)
            km, _, _, _, _ = self.build_bilayer_kernel_dual(pm, temp_k=t_eval, irrep=irrep)
            q_sub = self._basis_a1g if irrep == "A1g" else self._basis_b1g
            with threadpool_limits(limits=1):
                lp = float(
                    np.max(np.linalg.eigvalsh(0.5 * (q_sub.T @ kp @ q_sub + (q_sub.T @ kp @ q_sub).T)))
                )
                km_sub = q_sub.T @ km @ q_sub
                lm = float(np.max(np.linalg.eigvalsh(0.5 * (km_sub + km_sub.T))))
            df = (lp - lm) / (2.0 * h)
            fd_grads[pname] = df
            ad_g = sol["gradients"][pname]
            if max(abs(ad_g), abs(df)) > 1e-6:
                max_rel_fd = max(max_rel_fd, abs(ad_g - df) / max(abs(ad_g), abs(df), 1e-9))

        # Implicit dT_pair / dtheta = - (d_theta lambda) / (d_T lambda) with flat-slope guard
        dlam_dt = 0.0
        dtp_dtheta: dict[str, float] = {}
        if t_pair is not None:
            dt = 0.25
            dlam_dt = (eval_lam_at(t_pair + dt) - eval_lam_at(max(t_pair - dt, 2.0))) / (2.0 * dt)
            if abs(dlam_dt) > 1e-5:
                for pname, gval in sol["gradients"].items():
                    dtp_dtheta[pname] = float(-gval / dlam_dt)

        if t_pair is None:
            status = "no_crossing"
        elif sol["degeneracy_gap"] < 1e-3:
            status = "near_degenerate_subspace"
        elif abs(dlam_dt) <= 1e-5:
            status = "flat_slope_guarded"
        else:
            status = "isolated_simple_crossing"

        # Physical pressure path derivative sum_j (d_lam / dtheta_j) * (dtheta_j / dP)
        p_path = dict(self.LA3NI2O7_PRESSURE_PATH if pressure_path is None else pressure_path)
        press_grad = sum(sol["gradients"].get(k, 0.0) * float(v) for k, v in p_path.items())

        # Mixed-precision FP32 vs FP64 check on kernel eigenvalue & competing channel ordering
        q_a1g = self._basis_a1g.astype(np.float32)
        q_b1g = self._basis_b1g.astype(np.float32)
        k_a1g_64, _, _, _, _ = self.build_bilayer_kernel_dual(p_use, temp_k=t_eval, irrep="A1g")
        k_b1g_64, _, _, _, _ = self.build_bilayer_kernel_dual(p_use, temp_k=t_eval, irrep="B1g")
        with threadpool_limits(limits=1):
            l_a1g_64 = float(np.max(np.linalg.eigvalsh(self._basis_a1g.T @ k_a1g_64 @ self._basis_a1g)))
            l_b1g_64 = float(np.max(np.linalg.eigvalsh(self._basis_b1g.T @ k_b1g_64 @ self._basis_b1g)))
            k_a32 = q_a1g.T @ k_a1g_64.astype(np.float32) @ q_a1g
            k_b32 = q_b1g.T @ k_b1g_64.astype(np.float32) @ q_b1g
            l_a1g_32 = float(np.max(np.linalg.eigvalsh((0.5 * (k_a32 + k_a32.T)).astype(np.float64))))
            l_b1g_32 = float(np.max(np.linalg.eigvalsh((0.5 * (k_b32 + k_b32.T)).astype(np.float64))))
        fp32_err = max(abs(l_a1g_32 - l_a1g_64), abs(l_b1g_32 - l_b1g_64))
        ordering_preserved = (l_a1g_64 > l_b1g_64) == (l_a1g_32 > l_b1g_32)

        return PairingADReport(
            model_id=model_id,
            channel_irrep=irrep,
            temperature_k=t_eval,
            lambda_pair=float(sol["lambda_pair"]),
            gradients=sol["gradients"],
            dt_pair_dtheta=dtp_dtheta,
            t_pair_k=t_pair,
            degeneracy_gap=float(sol["degeneracy_gap"]),
            subspace_trace_gradient=sol["subspace_trace_gradient"],
            ad_vs_fd_max_rel_err=max_rel_fd,
            nonhermitian_lr_err=float(sol["nonhermitian_lr_err"]),
            fp32_vs_fp64_check={
                "lambda_a1g_fp64": l_a1g_64,
                "lambda_b1g_fp64": l_b1g_64,
                "fp32_max_abs_err": fp32_err,
                "channel_ordering_preserved": bool(ordering_preserved),
            },
            physical_pressure_path_grad=float(press_grad),
            status=status,  # type: ignore[arg-type]
            notes=f"d_lambda/dT = {dlam_dt:.6f} K^-1; fixed-filling implicit mu(theta) enabled.",
        )

    def analytic_separable_bcs_ad_check(self, *, v0_ev: float = 0.45, temp_k: float = 40.0) -> dict[str, Any]:
        """Exact closed-form AD check on separable B1g kernel K_ij = v0 * sqrt(w_i)*f_i * sqrt(w_j)*f_j."""
        duals, n_p = self._pack_duals(self.ARCHIVED_LA3NI2O7_DEFAULTS)
        xi_b, _, _ = self._bilayer_bands_and_mu(duals, temp_k)
        w = _dual_pairing_weight(xi_b, temp_k)
        f_k = np.cos(2.0 * math.pi * self.k_frac[:, 0]) - np.cos(2.0 * math.pi * self.k_frac[:, 1])
        f_sq = f_k**2
        lam_exact = float(v0_ev * np.mean(w.val * f_sq))
        grad_analytic = {
            pname: float(v0_ev * np.mean(w.deriv[:, i] * f_sq))
            for i, pname in enumerate(self.PARAM_NAMES[:3])
        }
        # Compare against 1D rank-1 matrix derivative via Hellmann-Feynman
        h = 1e-6
        grad_fd: dict[str, float] = {}
        max_err = 0.0
        for pname in self.PARAM_NAMES[:3]:
            pp = dict(self.ARCHIVED_LA3NI2O7_DEFAULTS)
            pm = dict(self.ARCHIVED_LA3NI2O7_DEFAULTS)
            pp[pname] += h
            pm[pname] -= h
            xp, _, _ = self._bilayer_bands_and_mu(self._pack_duals(pp)[0], temp_k)
            xm, _, _ = self._bilayer_bands_and_mu(self._pack_duals(pm)[0], temp_k)
            lp = float(v0_ev * np.mean(_dual_pairing_weight(xp, temp_k).val * f_sq))
            lm = float(v0_ev * np.mean(_dual_pairing_weight(xm, temp_k).val * f_sq))
            grad_fd[pname] = (lp - lm) / (2.0 * h)
            max_err = max(
                max_err, abs(grad_analytic[pname] - grad_fd[pname]) / max(abs(grad_analytic[pname]), 1e-9)
            )
        return {
            "lambda_bcs": lam_exact,
            "analytic_ad_gradients": grad_analytic,
            "fd_gradients": grad_fd,
            "max_rel_err": max_err,
        }
