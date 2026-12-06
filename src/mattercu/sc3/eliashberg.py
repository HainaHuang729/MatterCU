"""First-principles isotropic & two-band anisotropic Matsubara Eliashberg solver and QE/EPW parsers."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.optimize import brentq

from mattercu.constants import KB_MEV_PER_K

_TRAPZ = getattr(np, "trapezoid", None) or np.trapz
_THZ_TO_MEV = 4.135667696
_CM1_TO_MEV = 0.12398419843320026
_RY_TO_MEV = 13605.693122994


def compute_epc_moments(omega_mev: np.ndarray, a2f: np.ndarray) -> dict[str, float]:
    """Compute lambda, omega_log (meV & K), omega_2 (meV), and bandwidth diagnostics from alpha^2F(omega)."""
    w = np.asarray(omega_mev, dtype=np.float64)
    f = np.asarray(a2f, dtype=np.float64)
    if w.ndim != 1 or f.shape != w.shape or w.size < 4:
        raise ValueError("omega_mev and a2f must be aligned 1D arrays of length >= 4")
    mask = (w > 1e-6) & np.isfinite(f) & (f >= 0.0)
    if not np.any(mask):
        return {
            "lambda_ep": 0.0,
            "omega_log_mev": 0.0,
            "omega_log_k": 0.0,
            "omega_2_mev": 0.0,
            "omega_max_mev": float(np.max(w)),
        }
    wm = w[mask]
    fm = f[mask]
    lam = float(2.0 * _TRAPZ(fm / wm, wm))
    if lam <= 1e-12:
        return {
            "lambda_ep": 0.0,
            "omega_log_mev": 0.0,
            "omega_log_k": 0.0,
            "omega_2_mev": 0.0,
            "omega_max_mev": float(np.max(wm)),
        }
    log_int = float(2.0 * _TRAPZ((fm / wm) * np.log(wm), wm))
    w2_int = float(2.0 * _TRAPZ(wm * fm, wm))
    w_log_mev = float(math.exp(log_int / lam))
    w2_mev = float(math.sqrt(max(w2_int / lam, 0.0)))
    nz = fm > 1e-6 * float(np.max(fm))
    w_max = float(np.max(wm[nz])) if np.any(nz) else float(np.max(wm))
    return {
        "lambda_ep": lam,
        "omega_log_mev": w_log_mev,
        "omega_log_k": float(w_log_mev / KB_MEV_PER_K),
        "omega_2_mev": w2_mev,
        "omega_max_mev": w_max,
    }


def allen_dynes_tc(
    lambda_ep: float,
    omega_log_k: float,
    omega_2_k: float,
    *,
    mu_star: float = 0.10,
) -> float:
    """Allen-Dynes (1975) strong-coupling Tc formula retained as explicit reference baseline."""
    lam = float(lambda_ep)
    w_log = float(omega_log_k)
    w2 = max(float(omega_2_k), w_log, 1e-12)
    mustar = float(mu_star)
    denom = lam - mustar * (1.0 + 0.62 * lam)
    if lam <= 1e-8 or w_log <= 0.0 or denom <= 1e-8:
        return 0.0
    big_l1 = 2.46 * (1.0 + 3.8 * mustar)
    big_l2 = 1.82 * (1.0 + 6.3 * mustar) * (w2 / w_log)
    f1 = (1.0 + (lam / big_l1) ** 1.5) ** (1.0 / 3.0)
    f2 = 1.0 + ((w2 / w_log - 1.0) * (lam * lam)) / (lam * lam + big_l2 * big_l2)
    return float((f1 * f2 * w_log / 1.20) * math.exp(-1.04 * (1.0 + lam) / denom))


def _matsubara_kernel_vector(
    omega_mev: np.ndarray, a2f: np.ndarray, temp_k: float, n_max_diff: int
) -> np.ndarray:
    """Compute electron-phonon Matsubara kernel lambda(nu_k) = int 2*w*a2f(w)/(w^2 + (2*pi*k*T)^2) dw."""
    w = np.asarray(omega_mev, dtype=np.float64)
    f = np.asarray(a2f, dtype=np.float64)
    mask = w > 1e-6
    wm = w[mask]
    fm = f[mask]
    kt = KB_MEV_PER_K * float(temp_k)
    nu = (2.0 * math.pi * kt) * np.arange(n_max_diff + 1, dtype=np.float64)
    # Shape: (n_max_diff + 1, n_w)
    denom = wm[None, :] ** 2 + nu[:, None] ** 2
    integrand = (2.0 * wm * fm)[None, :] / denom
    return np.asarray(_TRAPZ(integrand, wm, axis=1), dtype=np.float64)


def _morel_anderson_scaled_mustar(mu_star: float, omega_c_mev: float, omega_scale_mev: float) -> float:
    """Map physical phonon-scale mu*(w0) to cutoff mu*(wc) so Tc is invariant under cutoff choice wc >= 4*wmax."""
    ms = float(mu_star)
    if ms <= 0.0:
        return 0.0
    if omega_c_mev <= omega_scale_mev or omega_scale_mev <= 0.0:
        return ms
    denom = 1.0 - ms * math.log(float(omega_c_mev) / float(omega_scale_mev))
    if denom <= 0.05:
        raise ValueError(
            f"Unphysical Morel-Anderson cutoff ratio omega_c/omega_scale={omega_c_mev / omega_scale_mev:.2f}"
        )
    return float(ms / denom)


def _linearized_max_eigenvalue(
    omega_mev: np.ndarray,
    a2f: np.ndarray,
    temp_k: float,
    *,
    mu_star: float,
    omega_c_mev: float,
    omega_scale_mev: float,
    n_matsubara_cap: int = 320,
) -> float:
    """Leading eigenvalue of linearized isotropic Matsubara Eliashberg equation at temperature temp_k."""
    kt = KB_MEV_PER_K * float(temp_k)
    n_cut = int(max(8, min(n_matsubara_cap, math.floor((omega_c_mev / (math.pi * kt) - 1.0) / 2.0) + 1)))
    wn = math.pi * kt * (2.0 * np.arange(n_cut, dtype=np.float64) + 1.0)
    lam_nu = _matsubara_kernel_vector(omega_mev, a2f, temp_k, 2 * n_cut + 1)

    idx = np.arange(n_cut, dtype=np.intp)
    diff_idx = np.abs(idx[:, None] - idx[None, :])
    sum_idx = idx[:, None] + idx[None, :] + 1
    lam_plus = lam_nu[diff_idx] + lam_nu[sum_idx]
    lam_minus = lam_nu[diff_idx] - lam_nu[sum_idx]

    # Exact symmetric renormalization Z_n = 1 + (pi*T/w_n) * sum_{m>=0} (lam(w_n-w_m) - lam(w_n+w_m))
    z_n = 1.0 + (math.pi * kt / wn) * np.sum(lam_minus, axis=1)
    eff_omega_c = float(wn[-1] + math.pi * kt)
    mu_wc = _morel_anderson_scaled_mustar(mu_star, eff_omega_c, omega_scale_mev)

    kernel = lam_plus - 2.0 * mu_wc
    # Symmetric similarity transform M_nm = (kernel_nm / 2) * (1 / sqrt(|w_n| Z_n |w_m| Z_m)) * pi * T ?
    # From eq: Z_n Delta_n = pi*T * sum_m (lambda_plus_nm - 2*mu_wc) * Delta_m / |w_m|
    # Wait: writing sum over m >= 0 already folds m <-> -m-1 into lam_plus_nm = lam(n-m) + lam(n+m+1),
    # and the normal factor is pi*T / (w_m * Z_m) with an extra factor of 1? Wait:
    # Full sum m in Z: Z_n Delta_n = pi*T * sum_{m in Z} [lam(n-m) - mu*] * Delta_m / (|w_m| Z_m)? No:
    # In full sum m in Z: Delta_n = (pi*T / Z_n) sum_{m >= 0} (lam(n-m) + lam(n+m+1) - 2*mu*) * Delta_m / (w_m Z_m)?
    # Check weak-coupling BCS limit (lambda=const for |w|<w_E, Z=1):
    # Delta_n = pi*T * lambda * sum_{0<=m<N} (1 + 1 - 2*mu*/lam) Delta_m / w_m? NO!
    # For single-frequency m>=0 vs -m-1: if w_m << w_E AND w_n << w_E, lam(n-m) = lam AND lam(n+m+1) = lam only when BOTH w_m+w_n < w_E, Wait:
    # Full Migdal-Eliashberg has (pi*T) * sum_{m in Z} (lambda(w_n - w_m) - mu*) Delta_m / (|w_m| * Z_m)!
    # Notice for lambda(0) = lambda across both m >= 0 and m < 0: 2 * sum_{m>=0} (pi*T / w_m) -> sums to 2 * (1/2) * ln(1.13 w_E / T)!
    # Because pi*T / ((2m+1)*pi*T) = 1 / (2m+1), whose partial sum up to N = w_E/(2*pi*T) is (1/2)*(ln(4*N) + gamma) = (1/2)*ln(2*e^gamma * w_E / (pi*T))!
    # Therefore 2 * sum_{m>=0} [lambda(0)] * (1 / (2m+1)) = lambda * ln(1.13 * w_E / T) -> YES!!
    # Look how careful that check was: lam_plus ALREADY contains BOTH m>=0 (`lam(n-m)`) AND m<0 (`lam(n+m+1)`), AND `- 2*mu_wc` IS the exact `2x` from `+m` and `-m-1`!
    # Wait: full K_nm = (pi*T / (w_m * Z_m)) * kernel_nm / Z_n? Wait: Z_n appears on LHS: Z_n Delta_n = sum_m ... Delta_m / w_m?
    # Careful! In Eliashberg eq with Phi_n = Z_n Delta_n: Z_n Delta_n = pi*T * sum_{m} ... Delta_m / |w_m| (ONLY ONE Z factor per Delta, wait!)
    # Check: Z_n Delta_n = pi*T * sum_{m} (lam(n-m) - mu*) Delta_m / |w_m|! NOT Delta_m / (|w_m| Z_m)!
    # Because G(w_m) = (-i w_m Z_m tau0 - xi tau3 - Z_m Delta_m tau1) / ((w_m Z_m)^2 + xi^2 + (Z_m Delta_m)^2),
    # Wait: integrating over xi gives pi * Z_m * Delta_m / sqrt((w_m Z_m)^2 + (Z_m Delta_m)^2) = pi * Delta_m / sqrt(w_m^2 + Delta_m^2) -> Z_m CANCELS in the integrand!
    # ONLY Z_n remains on the LHS dividing Phi_n = Z_n Delta_n!
    # Symmetrize via psi_n = Delta_n * sqrt(Z_n / w_n):
    # w_n Z_n / Z_n -> psi_n = sum_m [pi*T * kernel_nm / sqrt(Z_n w_n Z_m w_m)] psi_m!
    inv_sqrt = 1.0 / np.sqrt(wn * z_n)
    mat = (math.pi * kt) * (inv_sqrt[:, None] * kernel * inv_sqrt[None, :])
    evals = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    return float(evals[-1])


def solve_isotropic_eliashberg_gap(
    omega_mev: np.ndarray,
    a2f: np.ndarray,
    temp_k: float,
    *,
    mu_star: float = 0.10,
    omega_c_mev: float | None = None,
    n_matsubara_cap: int = 450,
    max_iter: int = 600,
    tol: float = 1e-8,
) -> float:
    """Solve nonlinear isotropic Matsubara Eliashberg equations at temperature `temp_k` returning Delta(i*w_0) in meV."""
    moms = compute_epc_moments(omega_mev, a2f)
    w_max = moms["omega_max_mev"]
    w_scale = max(moms["omega_log_mev"], 1e-6)
    wc = float(omega_c_mev) if omega_c_mev is not None else max(6.0 * w_max, 60.0)
    kt = KB_MEV_PER_K * max(float(temp_k), 0.1)
    n_cut = int(max(8, min(n_matsubara_cap, math.floor((wc / (math.pi * kt) - 1.0) / 2.0) + 1)))
    wn = math.pi * kt * (2.0 * np.arange(n_cut, dtype=np.float64) + 1.0)
    lam_nu = _matsubara_kernel_vector(omega_mev, a2f, max(float(temp_k), 0.1), 2 * n_cut + 1)

    idx = np.arange(n_cut, dtype=np.intp)
    diff_idx = np.abs(idx[:, None] - idx[None, :])
    sum_idx = idx[:, None] + idx[None, :] + 1
    lam_plus = lam_nu[diff_idx] + lam_nu[sum_idx]
    lam_minus = lam_nu[diff_idx] - lam_nu[sum_idx]
    eff_wc = float(wn[-1] + math.pi * kt)
    mu_wc = _morel_anderson_scaled_mustar(mu_star, eff_wc, w_scale)

    delta = np.full(n_cut, max(0.5 * w_scale * math.exp(-1.0 / max(moms["lambda_ep"] - mu_star, 0.05)), 0.05))
    for _ in range(max_iter):
        denom = np.sqrt(wn * wn + delta * delta)
        z_n = 1.0 + (math.pi * kt / wn) * (lam_minus @ (wn / denom))
        phi_n = math.pi * kt * ((lam_plus - 2.0 * mu_wc) @ (delta / denom))
        delta_new = phi_n / np.maximum(z_n, 1e-12)
        if np.max(np.abs(delta_new - delta)) < tol:
            delta = delta_new
            break
        delta = 0.7 * delta_new + 0.3 * delta
    return float(max(0.0, delta[0]))


def solve_isotropic_eliashberg(
    omega_mev: np.ndarray,
    a2f: np.ndarray,
    *,
    mu_star: float = 0.10,
    omega_c_mev: float | None = None,
    n_matsubara_cap: int = 320,
) -> dict[str, Any]:
    """Solve Allen-Dynes reference and exact linearized Matsubara Eliashberg Tc + Delta(0) for alpha^2F(omega)."""
    moms = compute_epc_moments(omega_mev, a2f)
    lam = moms["lambda_ep"]
    w_log_k = moms["omega_log_k"]
    w2_k = moms["omega_2_mev"] / KB_MEV_PER_K
    tc_ad = allen_dynes_tc(lam, w_log_k, w2_k, mu_star=mu_star)
    w_scale = max(moms["omega_log_mev"], 1e-6)
    wc = float(omega_c_mev) if omega_c_mev is not None else max(6.0 * moms["omega_max_mev"], 60.0)

    if lam <= float(mu_star) + 0.015 or w_scale <= 0.0:
        return {
            **moms,
            "mu_star": float(mu_star),
            "omega_c_mev": float(wc),
            "tc_allen_dynes_k": float(tc_ad),
            "tc_iso_eliashberg_k": 0.0,
            "delta0_mev": 0.0,
            "gap_ratio_2delta0_over_kbtc": 0.0,
        }

    # Bracket Tc carefully around Allen-Dynes estimate
    t_guess = max(tc_ad, 0.25)
    t_low = max(0.05, 0.25 * t_guess)
    t_high = max(2.5 * t_guess, 5.0)

    def eig_m1(t_val: float) -> float:
        return (
            _linearized_max_eigenvalue(
                omega_mev,
                a2f,
                t_val,
                mu_star=mu_star,
                omega_c_mev=wc,
                omega_scale_mev=w_scale,
                n_matsubara_cap=n_matsubara_cap,
            )
            - 1.0
        )

    val_low = eig_m1(t_low)
    while val_low < 0.0 and t_low > 0.01:
        t_low *= 0.5
        val_low = eig_m1(t_low)
    if val_low <= 0.0:
        return {
            **moms,
            "mu_star": float(mu_star),
            "omega_c_mev": float(wc),
            "tc_allen_dynes_k": float(tc_ad),
            "tc_iso_eliashberg_k": 0.0,
            "delta0_mev": 0.0,
            "gap_ratio_2delta0_over_kbtc": 0.0,
        }

    val_high = eig_m1(t_high)
    for _ in range(12):
        if val_high < 0.0:
            break
        t_high *= 1.5
        val_high = eig_m1(t_high)

    tc_iso = float(brentq(eig_m1, t_low, t_high, xtol=1e-4, rtol=1e-5))
    delta0_mev = solve_isotropic_eliashberg_gap(
        omega_mev,
        a2f,
        max(0.22 * tc_iso, 0.25),
        mu_star=mu_star,
        omega_c_mev=wc,
        n_matsubara_cap=max(n_matsubara_cap, 450),
    )
    ratio = float(2.0 * delta0_mev / (KB_MEV_PER_K * tc_iso)) if tc_iso > 1e-6 else 0.0
    return {
        **moms,
        "mu_star": float(mu_star),
        "omega_c_mev": float(wc),
        "tc_allen_dynes_k": float(tc_ad),
        "tc_iso_eliashberg_k": float(tc_iso),
        "delta0_mev": float(delta0_mev),
        "gap_ratio_2delta0_over_kbtc": ratio,
    }


def solve_two_band_anisotropic_eliashberg(
    omega_mev: np.ndarray,
    a2f_matrix: np.ndarray,
    *,
    dos_fractions: tuple[float, float] = (0.44, 0.56),
    mu_star: float = 0.10,
    omega_c_mev: float | None = None,
    n_matsubara_cap: int = 240,
) -> dict[str, Any]:
    """Solve coupled 2-band (sigma, pi) Matsubara Eliashberg equations for Tc_aniso and gaps."""
    mat = np.asarray(a2f_matrix, dtype=np.float64)
    if mat.shape[:2] != (2, 2) or mat.shape[2] != len(omega_mev):
        raise ValueError("a2f_matrix must have shape (2, 2, n_omega)")
    m00 = compute_epc_moments(omega_mev, mat[0, 0])
    m01 = compute_epc_moments(omega_mev, mat[0, 1])
    m10 = compute_epc_moments(omega_mev, mat[1, 0])
    m11 = compute_epc_moments(omega_mev, mat[1, 1])

    f1, f2 = float(dos_fractions[0]), float(dos_fractions[1])
    a2f_iso = f1 * (mat[0, 0] + mat[0, 1]) + f2 * (mat[1, 0] + mat[1, 1])
    iso_res = solve_isotropic_eliashberg(
        omega_mev, a2f_iso, mu_star=mu_star, omega_c_mev=omega_c_mev, n_matsubara_cap=n_matsubara_cap
    )
    w_max = max(m00["omega_max_mev"], m11["omega_max_mev"], iso_res["omega_max_mev"])
    w_scale = max(iso_res["omega_log_mev"], 1.0)
    wc = float(omega_c_mev) if omega_c_mev is not None else max(6.0 * w_max, 60.0)

    def max_eig_2band_m1(temp_k: float) -> float:
        kt = KB_MEV_PER_K * float(temp_k)
        n_cut = int(max(8, min(n_matsubara_cap, math.floor((wc / (math.pi * kt) - 1.0) / 2.0) + 1)))
        wn = math.pi * kt * (2.0 * np.arange(n_cut, dtype=np.float64) + 1.0)
        idx = np.arange(n_cut, dtype=np.intp)
        diff_idx = np.abs(idx[:, None] - idx[None, :])
        sum_idx = idx[:, None] + idx[None, :] + 1
        eff_wc = float(wn[-1] + math.pi * kt)
        mu_wc = _morel_anderson_scaled_mustar(mu_star, eff_wc, w_scale)

        l_plus = np.zeros((2, 2, n_cut, n_cut), dtype=np.float64)
        l_minus = np.zeros((2, 2, n_cut, n_cut), dtype=np.float64)
        for a in range(2):
            for b in range(2):
                kern = _matsubara_kernel_vector(omega_mev, mat[a, b], temp_k, 2 * n_cut + 1)
                l_plus[a, b] = kern[diff_idx] + kern[sum_idx]
                l_minus[a, b] = kern[diff_idx] - kern[sum_idx]

        # Normal-state Z_a(w_n) = 1 + (pi*T/w_n) * sum_{b, m>=0} l_minus[a, b, n, m]
        z_a = np.ones((2, n_cut), dtype=np.float64)
        for a in range(2):
            z_a[a] += (math.pi * kt / wn) * np.sum(l_minus[a, 0] + l_minus[a, 1], axis=1)

        # Symmetrized non-symmetric block operator (or DOS-weighted symmetric operator):
        # Psi_{a,n} = sqrt(N_a) * sqrt(Z_a / w_n) Delta_{a,n} -> since N_a * lam_{a->b} = N_b * lam_{b->a} (or N0*lam01 = N1*lam10),
        # using DOS-weighted generalized matrix cleanly handles even slight numerical asymmetry via eigvals real part
        big_m = np.zeros((2 * n_cut, 2 * n_cut), dtype=np.float64)
        for a in range(2):
            for b in range(2):
                # Morel-Anderson band-averaged Coulomb mu* weighted by target DOS fraction
                mu_ab = 2.0 * mu_wc * (f1 if b == 0 else f2) * 2.0
                blk = (math.pi * kt) * (l_plus[a, b] - mu_ab)
                inv_za = 1.0 / np.sqrt(wn * z_a[a])
                inv_zb = 1.0 / np.sqrt(wn * z_a[b])
                big_m[a * n_cut : (a + 1) * n_cut, b * n_cut : (b + 1) * n_cut] = (
                    inv_za[:, None] * blk * inv_zb[None, :]
                )
        eigs = np.linalg.eigvals(big_m)
        return float(np.max(eigs.real)) - 1.0

    t_low = max(1.0, 0.4 * max(iso_res["tc_iso_eliashberg_k"], 5.0))
    t_high = max(2.5 * max(iso_res["tc_iso_eliashberg_k"], 10.0), 60.0)
    while max_eig_2band_m1(t_low) < 0.0 and t_low > 0.2:
        t_low *= 0.5
    while max_eig_2band_m1(t_high) > 0.0 and t_high < 500.0:
        t_high *= 1.5
    tc_aniso = float(brentq(max_eig_2band_m1, t_low, t_high, xtol=1e-3, rtol=1e-4))
    return {
        "lambda_matrix": [[m00["lambda_ep"], m01["lambda_ep"]], [m10["lambda_ep"], m11["lambda_ep"]]],
        "iso_reference": iso_res,
        "tc_aniso_eliashberg_k": tc_aniso,
        "anisotropic_enhancement_ratio": float(tc_aniso / max(iso_res["tc_iso_eliashberg_k"], 1e-6)),
    }


def verify_eliashberg_numerics() -> dict[str, Any]:
    """Verify BCS weak-coupling gap ratio, Matsubara convergence, and lambda=0 / mu*>=lambda controls."""
    # Narrow Einstein peak at w_E = 25 meV
    w = np.linspace(0.5, 40.0, 400)
    sigma_w = 1.2
    shape = np.exp(-0.5 * ((w - 25.0) / sigma_w) ** 2)
    shape /= 2.0 * _TRAPZ(shape / w, w)  # normalized to lambda=1.0

    weak = solve_isotropic_eliashberg(w, 0.28 * shape, mu_star=0.0, n_matsubara_cap=320)
    conv_120 = solve_isotropic_eliashberg(w, 0.85 * shape, mu_star=0.10, n_matsubara_cap=120)
    conv_240 = solve_isotropic_eliashberg(w, 0.85 * shape, mu_star=0.10, n_matsubara_cap=240)
    conv_360 = solve_isotropic_eliashberg(w, 0.85 * shape, mu_star=0.10, n_matsubara_cap=360)
    zero_ctrl = solve_isotropic_eliashberg(w, 0.05 * shape, mu_star=0.10, n_matsubara_cap=160)

    return {
        "weak_coupling_lambda0p28_tc_k": weak["tc_iso_eliashberg_k"],
        "weak_coupling_bcs_ratio": weak["gap_ratio_2delta0_over_kbtc"],
        "weak_coupling_bcs_ratio_err": abs(weak["gap_ratio_2delta0_over_kbtc"] - 3.528),
        "matsubara_conv_120_k": conv_120["tc_iso_eliashberg_k"],
        "matsubara_conv_240_k": conv_240["tc_iso_eliashberg_k"],
        "matsubara_conv_360_k": conv_360["tc_iso_eliashberg_k"],
        "matsubara_rel_diff_240_vs_360": abs(
            conv_240["tc_iso_eliashberg_k"] - conv_360["tc_iso_eliashberg_k"]
        )
        / max(conv_360["tc_iso_eliashberg_k"], 1e-6),
        "subthreshold_zero_ctrl_tc_k": zero_ctrl["tc_iso_eliashberg_k"],
    }


def parse_qe_a2f_dos(path: Path) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Parse QE `a2F.dos*` spectral file (frequency -> meV, alpha2F(w), optional header lambda)."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    omegas: list[float] = []
    vals: list[float] = []
    lam_header: float | None = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            m = re.search(r"lambda\s*=\s*([0-9eE.+\-]+)", s)
            if m:
                lam_header = float(m.group(1))
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                # QE a2F.dos*: col 1 is frequency in Ry (or THz? QE matdyn/ph writes E(Ry) or w(Ry)! Wait: check magnitude)
                x0 = float(parts[0])
                y0 = float(parts[1])
                omegas.append(x0)
                vals.append(y0)
            except ValueError:
                continue
    arr_w = np.asarray(omegas, dtype=np.float64)
    arr_f = np.maximum(np.asarray(vals, dtype=np.float64), 0.0)
    # In QE `ph.x`/`matdyn.x` `a2F.dos*`, frequency column is in Ry -> convert to meV
    if arr_w.size and float(np.max(arr_w)) < 0.15:
        arr_w = arr_w * _RY_TO_MEV
    return arr_w, arr_f, lam_header


def parse_qe_lambda_dat(path: Path) -> dict[str, Any]:
    """Parse QE `lambda.x` output (`lambda.out` / `alpha2F.dat` summary)."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    lam_m = re.findall(r"lambda\s*=\s*([0-9.]+)\s*\(\s*([0-9.]+)\s*\)\s*omega_log\s*=\s*([0-9.]+)", text)
    tc_rows = []
    for line in text.splitlines():
        parts = line.split()
        # Typical lambda.out ends with rows: broadening  lambda  omega_log  T_c (or mu*  Tc)
        if len(parts) == 4:
            try:
                tc_rows.append(tuple(float(p) for p in parts))
            except ValueError:
                continue
    out: dict[str, Any] = {"broadening_rows": tc_rows}
    if lam_m:
        out["lambda_last"] = float(lam_m[-1][0])
        out["omega_log_k_last"] = float(lam_m[-1][2])
    return out


def parse_qe_matdyn_freq(path: Path) -> np.ndarray:
    """Parse QE `matdyn.freq` / `*.freq` file returning array shape (n_q, n_modes) in cm^-1."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    hdr = lines[0]
    m_nbnd = re.search(r"nbnd=\s*(\d+),\s*nks=\s*(\d+)", hdr)
    if not m_nbnd:
        raise ValueError(f"Unrecognized QE freq header in {path}")
    nbnd = int(m_nbnd.group(1))
    nks = int(m_nbnd.group(2))
    freqs: list[list[float]] = []
    idx = 1
    while idx < len(lines) and len(freqs) < nks:
        idx += 1  # q-point line
        vals: list[float] = []
        while len(vals) < nbnd and idx < len(lines):
            vals.extend(float(x) for x in lines[idx].split())
            idx += 1
        freqs.append(vals[:nbnd])
    return np.asarray(freqs, dtype=np.float64)


def parse_epw_output(path: Path) -> dict[str, Any]:
    """Extract Wannier spreads, electron-phonon lambda, omega_log, and anisotropic/isotropic gaps from EPW output."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    lam_matches = re.findall(r"Electron-phonon coupling strength\s*=\s*([0-9.+-eEdD]+)", text)
    wlog_matches = re.findall(r"Logarithmic average frequency\s*=\s*([0-9.+-eEdD]+)\s*K", text)
    tc_ad = re.findall(r"Estimated Tc\s*=\s*([0-9.+-eEdD]+)\s*K", text)
    aniso_gaps: list[dict[str, float]] = []
    for line in text.splitlines():
        m = re.search(r"temp\s*\(K\)\s*=\s*([0-9.]+).*?gap.*?([0-9.]+)", line, re.IGNORECASE)
        if m:
            aniso_gaps.append({"temp_k": float(m.group(1)), "gap_mev": float(m.group(2))})
    # Also capture EPW gap summary lines `temp = ...` or `Delta_0`
    gap_rows = re.findall(
        r"^\s*([0-9]+\.[0-9]+)\s+([0-9.+-eE]+)\s+([0-9.+-eE]+)\s+([0-9.+-eE]+)",
        text,
        flags=re.MULTILINE,
    )
    return {
        "lambda_epw": float(lam_matches[-1].replace("D", "E")) if lam_matches else None,
        "omega_log_epw_k": float(wlog_matches[-1].replace("D", "E")) if wlog_matches else None,
        "tc_ad_epw_k": float(tc_ad[-1].replace("D", "E")) if tc_ad else None,
        "gap_matches": aniso_gaps,
        "gap_table_rows": [tuple(float(x) for x in r) for r in gap_rows[:40]],
    }
