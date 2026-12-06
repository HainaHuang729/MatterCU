"""DSL0 finite-temperature BCS self-consistent gap, linearized Tc, and independent cross-checks."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from mattercu.constants import KB_MEV_PER_K

EULER_GAMMA: float = 0.5772156649015329
WEAK_COUPLING_TC_PREFACTOR: float = 2.0 * math.exp(EULER_GAMMA) / math.pi
WEAK_COUPLING_RATIO: float = 2.0 * math.pi * math.exp(-EULER_GAMMA)


@lru_cache(maxsize=16)
def _leggauss_cached(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    x_gl, w_gl = np.polynomial.legendre.leggauss(int(n_quad))
    return x_gl, w_gl


def _sinh_gl_nodes(
    cutoff_mev: float,
    scale_mev: float,
    n_quad: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Gauss-Legendre nodes/weights clustered exponentially near xi=0 via xi ~ sinh(u)."""
    x_gl, w_gl = _leggauss_cached(int(n_quad))
    u_max = math.asinh(float(cutoff_mev) / max(float(scale_mev), 1e-6 * float(cutoff_mev)))
    u = 0.5 * u_max * (x_gl + 1.0)
    du_dx = 0.5 * u_max
    denom = math.sinh(u_max)
    xi = float(cutoff_mev) * np.sinh(u) / denom
    dxi = (float(cutoff_mev) * np.cosh(u) / denom) * du_dx * w_gl
    return xi, dxi


def _bcs_kernel_sum_gl(delta_mev: float, temp_k: float, cutoff_mev: float, n_quad: int = 256) -> float:
    """Compute int_0^{cutoff} tanh(E / (2 kB T)) / E dxi via clustered Gauss-Legendre."""
    kbt = KB_MEV_PER_K * float(temp_k)
    if kbt <= 0.0:
        if delta_mev <= 0.0:
            return float("inf")
        return math.asinh(float(cutoff_mev) / float(delta_mev))
    scale = max(float(delta_mev), 2.0 * kbt, 1e-6 * float(cutoff_mev))
    xi, w = _sinh_gl_nodes(cutoff_mev, scale, n_quad)
    e = np.hypot(xi, float(delta_mev))
    arg = 0.5 * e / kbt
    ratio = np.where(arg < 1e-5, 0.5 / kbt * (1.0 - (arg**2) / 3.0), np.tanh(arg) / np.maximum(e, 1e-18))
    return float(np.dot(w, ratio))


def _bcs_kernel_sum_quad(delta_mev: float, temp_k: float, cutoff_mev: float) -> float:
    """Independent adaptive scipy.integrate.quad evaluation of the BCS kernel integral."""
    kbt = KB_MEV_PER_K * float(temp_k)
    if kbt <= 0.0:
        if delta_mev <= 0.0:
            return float("inf")
        return math.asinh(float(cutoff_mev) / float(delta_mev))

    def integrand(xi: float) -> float:
        e = math.hypot(xi, float(delta_mev))
        arg = 0.5 * e / kbt
        if arg < 1e-5:
            return (0.5 / kbt) * (1.0 - (arg**2) / 3.0)
        return math.tanh(arg) / max(e, 1e-18)

    pts = [0.0, min(float(cutoff_mev), max(2.0 * kbt, float(delta_mev), 1e-4 * float(cutoff_mev)))]
    val, _ = quad(integrand, 0.0, float(cutoff_mev), points=pts, epsabs=1e-13, epsrel=1e-12, limit=400)
    return float(val)


def _solve_tc_mf(
    coupling_lambda: float,
    cutoff_mev: float,
    *,
    method: str = "gl",
    n_quad: int = 256,
) -> tuple[float, float]:
    """Solve linearized BCS Tc equation 1/lambda = K(0, Tc) returning (Tc_K, residual)."""
    lam = float(coupling_lambda)
    if lam <= 0.0:
        return 0.0, 0.0
    inv_lam = 1.0 / lam

    def resid(t_k: float) -> float:
        kval = (
            _bcs_kernel_sum_gl(0.0, t_k, cutoff_mev, n_quad=n_quad)
            if method == "gl"
            else _bcs_kernel_sum_quad(0.0, t_k, cutoff_mev)
        )
        return kval - inv_lam

    t_wc = (WEAK_COUPLING_TC_PREFACTOR * float(cutoff_mev) * math.exp(-inv_lam)) / KB_MEV_PER_K
    lo = max(1e-7, 0.05 * t_wc)
    hi = max(lo * 10.0, 4.0 * t_wc, 1.0)
    while resid(lo) < 0.0 and lo > 1e-12:
        lo *= 0.2
    while resid(hi) > 0.0 and hi < 1e6:
        hi *= 2.5
    tc_k = float(brentq(resid, lo, hi, xtol=1e-13, rtol=1e-13))
    return tc_k, abs(float(resid(tc_k)))


def _solve_gap_at_t(
    coupling_lambda: float,
    cutoff_mev: float,
    temp_k: float,
    tc_k: float,
    *,
    method: str = "gl",
    n_quad: int = 256,
) -> tuple[float, float]:
    """Solve self-consistent BCS gap equation at temp_k returning (Delta_meV, residual)."""
    lam = float(coupling_lambda)
    if lam <= 0.0 or tc_k <= 0.0 or temp_k >= tc_k:
        return 0.0, 0.0
    delta0 = float(cutoff_mev) / math.sinh(1.0 / lam)
    if temp_k <= 0.0:
        k0 = (
            _bcs_kernel_sum_gl(delta0, 0.0, cutoff_mev, n_quad=n_quad)
            if method == "gl"
            else _bcs_kernel_sum_quad(delta0, 0.0, cutoff_mev)
        )
        return delta0, abs(k0 - 1.0 / lam)

    inv_lam = 1.0 / lam

    def resid(d_mev: float) -> float:
        kval = (
            _bcs_kernel_sum_gl(d_mev, temp_k, cutoff_mev, n_quad=n_quad)
            if method == "gl"
            else _bcs_kernel_sum_quad(d_mev, temp_k, cutoff_mev)
        )
        return kval - inv_lam

    if resid(0.0) <= 0.0:
        return 0.0, 0.0
    hi = delta0 * 1.15
    d_val = float(brentq(resid, 0.0, hi, xtol=1e-13, rtol=1e-13))
    return d_val, abs(float(resid(d_val)))


def _condensation_free_energy_per_n0(
    delta_mev: float,
    coupling_lambda: float,
    cutoff_mev: float,
    temp_k: float,
    n_quad: int = 256,
) -> float:
    """Compute (F_S(Delta, T) - F_N(0, T)) / N(0) [meV^2]; < 0 confirms paired thermodynamic stability."""
    d = float(delta_mev)
    if d <= 0.0 or coupling_lambda <= 0.0:
        return 0.0
    kbt = KB_MEV_PER_K * float(temp_k)
    if kbt <= 1e-12:
        wc = float(cutoff_mev)
        # Exact T=0 condensation energy for constant DOS in [-wc, +wc]:
        # d^2/lam - 2 * [0.5*(wc*sqrt(wc^2+d^2) - wc^2 + d^2*asinh(wc/d))]
        # Use stable algebraic form: wc*(wc - sqrt(wc^2 + d^2)) + d^2*(1/lam - asinh(wc/d))
        return float(
            -(wc * (d**2)) / (wc + math.hypot(wc, d))
            + (d**2) * (1.0 / float(coupling_lambda) - math.asinh(wc / d))
        )
    xi, w = _sinh_gl_nodes(cutoff_mev, max(d, 2.0 * kbt), n_quad)
    e = np.hypot(xi, d)
    beta = 1.0 / kbt
    # log(1 + exp(-x)) = logaddexp(0, -x)
    ent_s = 2.0 * kbt * np.logaddexp(0.0, -beta * e)
    ent_n = 2.0 * kbt * np.logaddexp(0.0, -beta * xi)
    integrand = (e - xi) + (ent_s - ent_n)
    return float((d**2) / float(coupling_lambda) - 2.0 * np.dot(w, integrand))


def solve_bcs_benchmark(
    coupling_lambda: float = 0.3,
    cutoff_mev: float = 40.0,
    n_temps: int = 41,
) -> dict[str, Any]:
    """Compute bounded finite-T BCS benchmark, weak-coupling limit, quadrature ladder & stability checks."""
    lam = float(coupling_lambda)
    wc = float(cutoff_mev)

    tc_gl, tc_resid_gl = _solve_tc_mf(lam, wc, method="gl", n_quad=256)
    tc_quad, tc_resid_quad = _solve_tc_mf(lam, wc, method="quad")
    delta0_exact = wc / math.sinh(1.0 / lam)
    delta0_num, d0_resid = _solve_gap_at_t(lam, wc, 0.0, tc_gl, method="gl", n_quad=256)
    bcs_ratio = (2.0 * delta0_exact) / (KB_MEV_PER_K * tc_gl)
    tc_wc_mev = WEAK_COUPLING_TC_PREFACTOR * wc * math.exp(-1.0 / lam)
    tc_wc_k = tc_wc_mev / KB_MEV_PER_K

    temps_k = np.linspace(0.0, 1.15 * tc_gl, int(n_temps))
    deltas_mev = np.zeros(len(temps_k), dtype=np.float64)
    delta_f_n0 = np.zeros(len(temps_k), dtype=np.float64)
    max_gap_resid = 0.0
    max_quad_gap_diff = 0.0

    quad_check_indices = {int(len(temps_k) // 4), int(len(temps_k) // 2), int((3 * len(temps_k)) // 4)}
    for idx, t_k in enumerate(temps_k):
        d_gl, r_gl = _solve_gap_at_t(lam, wc, float(t_k), tc_gl, method="gl", n_quad=256)
        deltas_mev[idx] = d_gl
        max_gap_resid = max(max_gap_resid, r_gl)
        if idx in quad_check_indices:
            d_q, _ = _solve_gap_at_t(lam, wc, float(t_k), tc_quad, method="quad")
            max_quad_gap_diff = max(max_quad_gap_diff, abs(d_gl - d_q))
        delta_f_n0[idx] = _condensation_free_energy_per_n0(d_gl, lam, wc, float(t_k), n_quad=256)

    # Quadrature convergence ladder
    quad_ladder = []
    for nq in (64, 128, 256):
        tc_nq, res_nq = _solve_tc_mf(lam, wc, method="gl", n_quad=nq)
        d_half, _ = _solve_gap_at_t(lam, wc, 0.5 * tc_nq, tc_nq, method="gl", n_quad=nq)
        quad_ladder.append(
            {
                "n_quad": int(nq),
                "tc_mf_k": float(tc_nq),
                "delta_at_half_tc_mev": float(d_half),
                "tc_root_residual": float(res_nq),
                "abs_diff_vs_scipy_quad_k": float(abs(tc_nq - tc_quad)),
            }
        )

    # Weak-coupling asymptotic sweep
    weak_sweep = []
    for lam_w in (0.10, 0.15, 0.20, 0.30, 0.50):
        tc_w, _ = _solve_tc_mf(lam_w, wc, method="gl", n_quad=256)
        d0_w = wc / math.sinh(1.0 / lam_w)
        tc_w_asym = (WEAK_COUPLING_TC_PREFACTOR * wc * math.exp(-1.0 / lam_w)) / KB_MEV_PER_K
        ratio_w = (2.0 * d0_w) / (KB_MEV_PER_K * tc_w)
        weak_sweep.append(
            {
                "lambda": float(lam_w),
                "tc_mf_k": float(tc_w),
                "tc_weak_asymptotic_k": float(tc_w_asym),
                "tc_ratio_to_asymptotic": float(tc_w / tc_w_asym),
                "bcs_ratio_2delta0_over_kbtc": float(ratio_w),
                "ratio_abs_err_from_weak_limit": float(abs(ratio_w - WEAK_COUPLING_RATIO)),
            }
        )

    # Multi-start fixed-point convergence from 3 initial guesses at T = 0.5 * Tc
    t_half = 0.5 * tc_gl
    d_ref_half, _ = _solve_gap_at_t(lam, wc, t_half, tc_gl, method="gl", n_quad=256)
    multistart_max_diff = 0.0
    multistart_vals: list[float] = []
    for factor in (0.05, 0.50, 2.50):
        d_cur = max(factor * delta0_exact, 1e-6)
        for _ in range(160):
            d_next = lam * d_cur * _bcs_kernel_sum_gl(d_cur, t_half, wc, n_quad=256)
            if abs(d_next - d_cur) < 1e-13:
                d_cur = d_next
                break
            d_cur = d_next
        multistart_vals.append(float(d_cur))
        multistart_max_diff = max(multistart_max_diff, abs(d_cur - d_ref_half))

    # Zero-coupling and repulsive controls
    tc_zero, _ = _solve_tc_mf(0.0, wc)
    d_zero, _ = _solve_gap_at_t(0.0, wc, 1.0, tc_zero)
    tc_rep, _ = _solve_tc_mf(-0.3, wc)
    d_rep, _ = _solve_gap_at_t(-0.3, wc, 1.0, tc_rep)

    # Exact T=0 condensation energy check: -(omega_c*sqrt(omega_c^2+d0^2)-omega_c^2)
    df0_exact = wc * wc - wc * math.hypot(wc, delta0_exact)
    df0_err = abs(float(delta_f_n0[0]) - df0_exact)
    sub_tc_mask = (temps_k > 0.0) & (temps_k < 0.99 * tc_gl)
    max_sub_tc_df = float(np.max(delta_f_n0[sub_tc_mask])) if np.any(sub_tc_mask) else 0.0

    return {
        "evidence_tier": "B_microscopic_emergence",
        "observable_claim_level": "mean_field_instability",
        "guardrail_note": (
            "BCS/BdG is an effective mean-field theory assuming an attractive channel N(0)|V|; it does NOT "
            "derive the microscopic origin of attraction and gap opening alone does NOT establish experimental "
            "zero resistance or Meissner effect."
        ),
        "parameters": {
            "coupling_lambda": lam,
            "cutoff_mev": wc,
            "kB_mev_per_k": KB_MEV_PER_K,
            "analytic_weak_coupling_ratio": WEAK_COUPLING_RATIO,
        },
        "summary": {
            "delta0_exact_mev": float(delta0_exact),
            "delta0_numeric_mev": float(delta0_num),
            "delta0_parity_err_mev": float(abs(delta0_exact - delta0_num)),
            "tc_mf_gl_k": float(tc_gl),
            "tc_mf_scipy_quad_k": float(tc_quad),
            "tc_quadrature_parity_k": float(abs(tc_gl - tc_quad)),
            "tc_weak_coupling_asymptotic_k": float(tc_wc_k),
            "bcs_ratio_2delta0_over_kbtc": float(bcs_ratio),
            "tc_root_residual_gl": float(tc_resid_gl),
            "tc_root_residual_quad": float(tc_resid_quad),
            "max_gap_root_residual": float(max_gap_resid),
            "max_curve_quad_diff_mev": float(max_quad_gap_diff),
            "df0_exact_err_mev2": float(df0_err),
            "max_sub_tc_free_energy_diff_per_n0": float(max_sub_tc_df),
            "multistart_half_tc_max_diff_mev": float(multistart_max_diff),
            "multistart_converged_mev": multistart_vals,
            "zero_coupling_control": {"tc_k": float(tc_zero), "delta_mev": float(d_zero)},
            "repulsive_control": {"tc_k": float(tc_rep), "delta_mev": float(d_rep)},
        },
        "quadrature_convergence": quad_ladder,
        "weak_coupling_asymptotics": weak_sweep,
        "arrays": {
            "temperatures_k": [float(x) for x in temps_k],
            "t_over_tc": [float(x / tc_gl) for x in temps_k],
            "delta_mev": [float(x) for x in deltas_mev],
            "condensation_free_energy_per_n0_mev2": [float(x) for x in delta_f_n0],
        },
    }
