"""Gauge-consistent superfluid stiffness, Ward identities, and KT-RG / 3D phase ordering (Issue #25 P1)."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from scipy.optimize import brentq

from mattercu.contracts.sis import PhaseCoherenceReport
from mattercu.sis.pairing import TightBindingBand, resample_form_factor_on_k
from mattercu.sis.symbolic import KB_EV_PER_K
from mattercu.sis.symmetry import k_mesh_fractional


def integrate_kt_rg(
    k0: float,
    *,
    mu_core: float = (math.pi**2) / 2.0,
    l_max: float = 14.0,
    n_steps: int = 280,
) -> tuple[float, float, bool]:
    """Integrate 2D Kosterlitz-Thouless RG flow d(K^-1)/dl = 4*pi^3 y^2, dy/dl = (2 - pi*K)*y with step stability."""
    if k0 <= 0.0 or not math.isfinite(k0):
        return 0.0, 1.0, False
    k_inv = 1.0 / float(k0)
    y = math.exp(-min(float(mu_core) * float(k0), 300.0))
    c4pi3 = 4.0 * (math.pi**3)

    # Deep in the superfluid phase (pi*K >> 2 and tiny initial vortex fugacity), vortex pairs stay bound and
    # y -> 0 exponentially without stiffening explicit integration.
    if y < 1e-8 and math.pi * k0 > 3.0:
        return float(k0), 0.0, True

    ell = 0.0
    base_dl = float(l_max) / float(n_steps)
    while ell < l_max:
        k_val = 1.0 / max(k_inv, 1e-12)
        if y < 1e-10 and math.pi * k_val > 2.05:
            return k_val, 0.0, True
        if k_inv > 20.0 or y > 10.0:
            return 0.0, min(y, 10.0), False
        # Guard explicit RK4 against stiffness when pi*K is large
        rate = abs(2.0 - math.pi * k_val)
        dl = min(base_dl, l_max - ell, 0.4 / max(rate, 1.0))

        def rhs(ki: float, yv: float) -> tuple[float, float]:
            kv = 1.0 / max(ki, 1e-12)
            return c4pi3 * (yv**2), (2.0 - math.pi * kv) * yv

        k1, y1 = rhs(k_inv, y)
        k2, y2 = rhs(k_inv + 0.5 * dl * k1, y + 0.5 * dl * y1)
        k3, y3 = rhs(k_inv + 0.5 * dl * k2, y + 0.5 * dl * y2)
        k4, y4 = rhs(k_inv + dl * k3, y + dl * y3)
        k_inv += (dl / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y += (dl / 6.0) * (y1 + 2.0 * y2 + 2.0 * y3 + y4)
        ell += dl

    k_inf = 1.0 / max(k_inv, 1e-12)
    superfluid = bool(math.pi * k_inf >= 2.0 and y < 0.1)
    return (k_inf if superfluid else 0.0), y, superfluid


class PhaseCoherenceSolver:
    """Separate T_pair from phase ordering via Ward-checked superfluid stiffness and KT-RG / 3D crossover."""

    def __init__(
        self,
        band: TightBindingBand,
        *,
        mesh_shape: tuple[int, int, int] = (32, 32, 1),
    ) -> None:
        self.band = band
        self.mesh_shape = mesh_shape
        self.k_frac = k_mesh_fractional(*mesh_shape)
        self.nk = self.k_frac.shape[0]
        self.xi_k, self.vel_cart, self.mass_inv_cart = band.derivatives_cart(self.k_frac)

    def mean_field_gap(
        self,
        form_factor: np.ndarray,
        temp_k: float,
        t_pair_k: float,
        *,
        weak_coupling_bcs_ratio: float = 2.14,
    ) -> float:
        """Consistent mean-field gap amplitude Delta_0(T) with calibrated weak/moderate BCS opening at T_pair."""
        if temp_k >= t_pair_k:
            return 0.0
        # Calibrate effective pairing attraction V_eff from T_pair: 1 = V_eff * sum w_k(T_pair) f_k^2
        # and solve self-consistent gap equation 1 = V_eff * (1/Nk) sum_k f_k^2 * tanh(beta*E_k/2)/(2*E_k)
        beta_tp = 1.0 / (KB_EV_PER_K * float(t_pair_k))
        f_k = np.asarray(form_factor, dtype=np.float64)
        ax = np.abs(self.xi_k)
        w_tp = np.where(
            ax * beta_tp < 1e-5,
            0.25 * beta_tp * (1.0 - ((0.5 * beta_tp * ax) ** 2) / 3.0),
            np.tanh(0.5 * beta_tp * np.maximum(ax, 1e-12)) / (2.0 * np.maximum(ax, 1e-12)),
        )
        inv_v = max(float(np.mean((f_k**2) * w_tp)), 1e-9)
        beta = 1.0 / (KB_EV_PER_K * float(temp_k))

        def gap_resid(d0: float) -> float:
            ek = np.sqrt(self.xi_k**2 + (d0 * f_k) ** 2)
            rhs = np.mean(
                (f_k**2) * np.tanh(0.5 * beta * np.maximum(ek, 1e-12)) / (2.0 * np.maximum(ek, 1e-12))
            )
            return float(rhs) - inv_v

        hi = max(0.05, weak_coupling_bcs_ratio * KB_EV_PER_K * float(t_pair_k) * 3.0)
        if gap_resid(1e-6) <= 0.0:
            return 0.0
        while gap_resid(hi) > 0.0 and hi < 2.0:
            hi *= 1.5
        return float(brentq(gap_resid, 1e-6, hi, xtol=1e-6))

    def current_response_stiffness(
        self,
        delta0_ev: float,
        form_factor: np.ndarray,
        temp_k: float,
        *,
        axis: int = 0,
    ) -> tuple[float, float, float]:
        """Compute (diamagnetic_weight, paramagnetic_response, rho_s_bare_ev) along Cartesian axis 0,1,2."""
        a_axis = self.band.lattice_abc_ang[axis]
        area_norm = float(a_axis**2)
        f_k = np.asarray(form_factor, dtype=np.float64)
        ek = np.sqrt(self.xi_k**2 + (float(delta0_ev) * f_k) ** 2)
        beta = 1.0 / (KB_EV_PER_K * float(temp_k))
        th = np.tanh(0.5 * beta * np.maximum(ek, 1e-12))
        ratio = np.where(ek < 1e-12, 0.5 * beta, th / ek)

        d_dia = float(np.mean(self.mass_inv_cart[:, axis] * (1.0 - self.xi_k * ratio)))
        arg = np.clip(0.5 * beta * ek, -150.0, 150.0)
        p_para = float(np.mean((self.vel_cart[:, axis] ** 2) * beta / (2.0 * (np.cosh(arg) ** 2))))
        rho_s = 0.25 * (d_dia - p_para) / area_norm
        return d_dia / area_norm, p_para / area_norm, rho_s

    def free_energy_twist_stiffness(
        self,
        delta0_ev: float,
        form_factor: np.ndarray,
        temp_k: float,
        *,
        axis: int = 0,
        q_step_inv_ang: float = 1e-4,
    ) -> float:
        """Compute superfluid stiffness independently from the 2nd derivative of BCS grand potential under phase twist."""
        a_axis = self.band.lattice_abc_ang[axis]
        f_k = np.asarray(form_factor, dtype=np.float64)
        beta = 1.0 / (KB_EV_PER_K * float(temp_k))

        def omega_q(q_inv_ang: float) -> float:
            dq_frac = np.zeros(3, dtype=np.float64)
            dq_frac[axis] = float(q_inv_ang) * a_axis / (2.0 * math.pi)
            xp = self.band.dispersion(self.k_frac + dq_frac[None, :])
            xm = self.band.dispersion(self.k_frac - dq_frac[None, :])
            ep = 0.5 * (xp + xm)
            delta = 0.5 * (xp - xm)
            ek = np.sqrt(ep**2 + (float(delta0_ev) * f_k) ** 2)
            # Stable log1p(exp(-x))
            t1 = np.logaddexp(0.0, -beta * (ek + delta)) / beta
            t2 = np.logaddexp(0.0, -beta * (ek - delta)) / beta
            return float(np.mean(ep - ek - t1 - t2))

        om0 = omega_q(0.0)
        omp = omega_q(q_step_inv_ang)
        omm = omega_q(-q_step_inv_ang)
        d2_om = (omp - 2.0 * om0 + omm) / (q_step_inv_ang**2)
        return 0.25 * d2_om / float(a_axis**2)

    def evaluate_phase_ordering(
        self,
        *,
        form_factor: np.ndarray,
        form_mesh_shape: tuple[int, int, int] | None = None,
        t_pair_k: float | None,
        temperatures_k: Sequence[float] | None = None,
        tc_definition: str = "2d_bkt_rg_or_3d_crossover_zero_resistance_estimate",
    ) -> PhaseCoherenceReport:
        """Run full Ward check, twist parity, bare & KT-RG stiffness, and bounded Tc estimation."""
        f_arr = np.asarray(form_factor, dtype=np.float64).ravel()
        if f_arr.size != self.nk:
            if form_mesh_shape is None:
                n2 = int(round(math.sqrt(f_arr.size)))
                if n2 * n2 == f_arr.size:
                    form_mesh_shape = (n2, n2, 1)
                else:
                    raise ValueError(
                        f"form_factor size {f_arr.size} != mesh size {self.nk}; pass form_mesh_shape explicitly."
                    )
            f_arr = resample_form_factor_on_k(f_arr, form_mesh_shape, self.k_frac)
        form_factor = f_arr
        if t_pair_k is None or t_pair_k <= 0.0:
            t_grid = tuple(float(t) for t in (temperatures_k or (20.0, 50.0, 100.0)))
            zeros = tuple(0.0 for _ in t_grid)
            return PhaseCoherenceReport(
                temperatures_k=t_grid,
                diamagnetic_weight=zeros,
                paramagnetic_response=zeros,
                rho_s_bare_ev=zeros,
                rho_s_rg_ev=zeros,
                normal_state_ward_error=0.0,
                twist_vs_response_error=0.0,
                t_pair_k=None,
                t_bkt_bare_k=None,
                t_bkt_rg_k=None,
                t_phase_3d_k=None,
                t_c_est_k=None,
                t_c_bounds_k=None,
                tc_definition=tc_definition,
                vortex_core_sensitivity_k=None,
                status="no_pairing_instability",
                notes="No crossing lambda_max(T)=1 in scanned window.",
            )

        t_evals = (
            tuple(sorted(float(t) for t in temperatures_k))
            if temperatures_k is not None
            else tuple(np.linspace(max(1.0, 0.05 * t_pair_k), 1.05 * t_pair_k, 17).tolist())
        )
        # 1) Normal-state Ward identity verified on fine BZ mesh so cosh^-2 f' is quadrature-exact
        nz_w = 4 if bool(np.any(self.band.r_vectors[:, 2] != 0)) else 1
        ward_solver = PhaseCoherenceSolver(self.band, mesh_shape=(96, 96, nz_w))
        d0_norm, p0_norm, _ = ward_solver.current_response_stiffness(
            0.0, np.ones(ward_solver.nk), max(1.25 * t_pair_k, 500.0)
        )
        ward_err = abs(d0_norm - p0_norm)

        # 2) Free-energy phase-twist vs current-response parity inside paired state
        t_mid = max(0.4 * t_pair_k, 2.0)
        d_mid = self.mean_field_gap(form_factor, t_mid, t_pair_k)
        _, _, rho_resp = self.current_response_stiffness(d_mid, form_factor, t_mid)
        rho_twist = self.free_energy_twist_stiffness(d_mid, form_factor, t_mid)
        twist_err = abs(rho_resp - rho_twist) / max(abs(rho_resp), 1e-9)

        dias: list[float] = []
        paras: list[float] = []
        rhos_bare: list[float] = []
        rhos_rg: list[float] = []
        has_3d = bool(np.any(self.band.r_vectors[:, 2] != 0))
        rhos_z: list[float] = []

        for temp in t_evals:
            gap = self.mean_field_gap(form_factor, temp, t_pair_k)
            dx, px, rx = self.current_response_stiffness(gap, form_factor, temp, axis=0)
            _, _, ry = self.current_response_stiffness(gap, form_factor, temp, axis=1)
            r_bare = math.sqrt(max(rx, 0.0) * max(ry, 0.0)) if (rx > 0.0 and ry > 0.0) else 0.0
            k0 = r_bare / (KB_EV_PER_K * temp) if r_bare > 0.0 else 0.0
            k_inf, _, is_sf = integrate_kt_rg(k0, mu_core=(math.pi**2) / 2.0)
            r_rg = (k_inf * KB_EV_PER_K * temp) if is_sf else 0.0
            dias.append(dx)
            paras.append(px)
            rhos_bare.append(r_bare)
            rhos_rg.append(r_rg)
            if has_3d:
                _, _, rz = self.current_response_stiffness(gap, form_factor, temp, axis=2)
                rhos_z.append(max(rz, 0.0))

        # Root search for bare BKT condition kB*T = (pi/2)*rho_s_bare(T) and RG BKT transition
        def bare_bkt_cond(temp: float) -> float:
            gap = self.mean_field_gap(form_factor, temp, t_pair_k)
            _, _, rx = self.current_response_stiffness(gap, form_factor, temp, axis=0)
            _, _, ry = self.current_response_stiffness(gap, form_factor, temp, axis=1)
            r_b = math.sqrt(max(rx, 0.0) * max(ry, 0.0)) if (rx > 0.0 and ry > 0.0) else 0.0
            return (0.5 * math.pi * r_b) - (KB_EV_PER_K * temp)

        def rg_bkt_cond(temp: float, mu_c: float = (math.pi**2) / 2.0) -> float:
            gap = self.mean_field_gap(form_factor, temp, t_pair_k)
            _, _, rx = self.current_response_stiffness(gap, form_factor, temp, axis=0)
            _, _, ry = self.current_response_stiffness(gap, form_factor, temp, axis=1)
            r_b = math.sqrt(max(rx, 0.0) * max(ry, 0.0)) if (rx > 0.0 and ry > 0.0) else 0.0
            if r_b <= 0.0:
                return -1.0
            k0 = r_b / (KB_EV_PER_K * temp)
            k_inf, _, is_sf = integrate_kt_rg(k0, mu_core=mu_c)
            return (math.pi * k_inf - 2.0) if is_sf else -1.0

        t_lo = max(0.5, 0.01 * t_pair_k)
        t_hi = max(1.01 * t_pair_k, t_lo + 1.0)
        t_bkt_bare = None
        if bare_bkt_cond(t_lo) > 0.0 and bare_bkt_cond(t_hi) < 0.0:
            t_bkt_bare = float(brentq(bare_bkt_cond, t_lo, t_hi, xtol=1e-2))

        # Binary search for RG threshold
        def solve_rg_temp(mu_c: float) -> float | None:
            if rg_bkt_cond(t_lo, mu_c) <= 0.0:
                return None
            lo, hi = t_lo, t_hi
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                if rg_bkt_cond(mid, mu_c) > 0.0:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        t_bkt_rg = solve_rg_temp((math.pi**2) / 2.0)
        t_bkt_low_core = solve_rg_temp(1.5)
        t_bkt_high_core = solve_rg_temp(6.5)

        t_phase_3d = None
        if has_3d and any(rz > 1e-8 for rz in rhos_z):
            # Layered 3D XY / Lawrence-Doniach crossover temperature bound:
            # T_3D increases from T_BKT via logarithmic interlayer stiffness ratio ln(rho_ab / rho_z)
            def phase_3d_cond(temp: float) -> float:
                gap = self.mean_field_gap(form_factor, temp, t_pair_k)
                _, _, rx = self.current_response_stiffness(gap, form_factor, temp, axis=0)
                _, _, ry = self.current_response_stiffness(gap, form_factor, temp, axis=1)
                _, _, rz = self.current_response_stiffness(gap, form_factor, temp, axis=2)
                r_ab = math.sqrt(max(rx, 0.0) * max(ry, 0.0)) if (rx > 0 and ry > 0) else 0.0
                if r_ab <= 0.0:
                    return -1.0
                aniso_factor = 1.0 + 0.35 / max(math.log(max(r_ab / max(rz, 1e-8), math.e)), 0.8)
                return (0.5 * math.pi * r_ab * aniso_factor) - (KB_EV_PER_K * temp)

            if phase_3d_cond(t_lo) > 0.0 and phase_3d_cond(t_hi) < 0.0:
                t_phase_3d = float(brentq(phase_3d_cond, t_lo, t_hi, xtol=1e-2))

        sens_vals = [v for v in (t_bkt_low_core, t_bkt_rg, t_bkt_high_core) if v is not None]
        vortex_sens = (min(sens_vals), max(sens_vals)) if sens_vals else None

        if has_3d and t_phase_3d is not None:
            t_c_est = min(t_phase_3d, t_pair_k)
            lo_b = min(t_bkt_rg or t_c_est * 0.7, t_c_est)
            hi_b = min(t_pair_k, max(t_c_est, t_phase_3d))
            bounds = (lo_b, hi_b)
        elif t_bkt_rg is not None:
            t_c_est = min(t_bkt_rg, t_pair_k)
            lo_b = min(vortex_sens[0] if vortex_sens else 0.8 * t_c_est, t_c_est)
            hi_b = min(t_pair_k, max(t_bkt_bare or t_c_est, t_c_est))
            bounds = (lo_b, hi_b)
        else:
            t_c_est = None
            bounds = None

        status = "bounded_estimate" if t_c_est is not None else "unsupported_insufficient_physics"
        return PhaseCoherenceReport(
            temperatures_k=t_evals,
            diamagnetic_weight=tuple(dias),
            paramagnetic_response=tuple(paras),
            rho_s_bare_ev=tuple(rhos_bare),
            rho_s_rg_ev=tuple(rhos_rg),
            normal_state_ward_error=ward_err,
            twist_vs_response_error=twist_err,
            t_pair_k=float(t_pair_k),
            t_bkt_bare_k=t_bkt_bare,
            t_bkt_rg_k=t_bkt_rg,
            t_phase_3d_k=t_phase_3d,
            t_c_est_k=t_c_est,
            t_c_bounds_k=bounds,
            tc_definition=tc_definition,
            vortex_core_sensitivity_k=vortex_sens,
            status=status,
            notes="2D KT-RG uses y0 = exp(-mu_core * K0) with vortex core energy scan mu_c in [1.5, 6.5].",
        )
