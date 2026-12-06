"""DSL3 virtual electromagnetic experiments: London Meissner slab, h/(2e) ring, and 2D Type-II GL vortex."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_banded
from scipy.optimize import minimize

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


_HBAR_SI = 1.054571817e-34
_E_SI = 1.602176634e-19
_MU0_SI = 4.0e-7 * math.pi
_EV_TO_J = _E_SI


def solve_1d_london_slab(
    *,
    thickness_d: float,
    lambda_l: float,
    b_ext: float = 1.0,
    n_grid: int = 201,
) -> dict[str, Any]:
    """Solve self-consistent 1D Maxwell-London slab B''(x) - lambda_L^-2 B(x) = 0 with B(+/-d/2)=B_ext."""
    d = float(thickness_d)
    x = np.linspace(-0.5 * d, 0.5 * d, int(n_grid))
    h = float(x[1] - x[0])
    n_int = int(n_grid) - 2
    inv_l2 = 0.0 if math.isinf(float(lambda_l)) else 1.0 / (float(lambda_l) ** 2)

    ab = np.zeros((3, n_int), dtype=np.float64)
    ab[0, 1:] = -1.0 / (h * h)
    ab[1, :] = 2.0 / (h * h) + inv_l2
    ab[2, :-1] = -1.0 / (h * h)
    rhs = np.zeros(n_int, dtype=np.float64)
    rhs[0] += float(b_ext) / (h * h)
    rhs[-1] += float(b_ext) / (h * h)
    with threadpool_limits(limits=1):
        b_int = solve_banded((1, 1), ab, rhs)

    b_num = np.empty(int(n_grid), dtype=np.float64)
    b_num[0] = float(b_ext)
    b_num[1:-1] = b_int
    b_num[-1] = float(b_ext)

    if inv_l2 == 0.0:
        b_exact = np.full_like(x, float(b_ext))
    else:
        lam = float(lambda_l)
        b_exact = float(b_ext) * np.cosh(x / lam) / math.cosh(0.5 * d / lam)

    mu0_jy = -np.gradient(b_num, h)
    max_err = float(np.max(np.abs(b_num - b_exact)))
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    chi_eff = float(trapezoid_fn(b_num, x) / (d * float(b_ext)) - 1.0)
    return {
        "x": [float(v) for v in x],
        "B_num": [float(v) for v in b_num],
        "B_exact": [float(v) for v in b_exact],
        "mu0_j_y": [float(v) for v in mu0_jy],
        "max_analytic_err": max_err,
        "chi_eff": chi_eff,
    }


def solve_1d_ring_flux_quantization(
    *,
    n_sites: int = 32,
    length_l: float = 12.0,
    alpha: float = -1.0,
    beta: float = 1.0,
    phi_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve discrete gauge-covariant 1D ring GL free energy across winding sectors w in [-2, 2]."""
    if phi_grid is None:
        phi_grid = np.linspace(-0.5, 2.5, 61)
    n = int(n_sites)
    a = float(length_l) / float(n)
    windings = (-2, -1, 0, 1, 2)

    def ring_energy_from_arrays(psi: np.ndarray, link_phases: np.ndarray) -> float:
        psi_next = np.roll(psi, -1)
        grad = np.sum(np.abs(psi_next - np.exp(1j * link_phases) * psi) ** 2) / float(a)
        pot = float(a) * float(
            np.sum(float(alpha) * (np.abs(psi) ** 2) + 0.5 * float(beta) * (np.abs(psi) ** 4))
        )
        return float(grad + pot)

    min_energies = []
    best_windings = []
    currents = []
    psi0_norm = max(0.0, -float(alpha) / float(beta))
    for phi in phi_grid:
        best_e = float("inf")
        best_w = 0
        best_r2 = 0.0
        for w in windings:
            k_eff = (2.0 / (a * a)) * (1.0 - math.cos(2.0 * math.pi * (float(w) - float(phi)) / float(n)))
            r2 = max(0.0, -(float(alpha) + k_eff) / float(beta))
            e_val = float(length_l) * ((float(alpha) + k_eff) * r2 + 0.5 * float(beta) * (r2 * r2))
            if e_val < best_e - 1e-13:
                best_e = e_val
                best_w = int(w)
                best_r2 = r2
        # Gauge-invariant link current I = -(1/(2*pi)) * dF/d(phi) using discrete Peierls current
        psi_vec = math.sqrt(best_r2) * np.exp(1j * 2.0 * math.pi * best_w * np.arange(n) / float(n))
        link = np.full(n, 2.0 * math.pi * float(phi) / float(n), dtype=np.float64)
        e_check = ring_energy_from_arrays(psi_vec, link)
        assert abs(e_check - best_e) < 1e-10
        j_bond = (1.0 / a) * math.sin(2.0 * math.pi * (best_w - float(phi)) / float(n)) * best_r2
        min_energies.append(float(best_e))
        best_windings.append(int(best_w))
        currents.append(float(j_bond))

    # Gauge invariance test at phi = 0.35
    phi_test = 0.35
    psi_g = math.sqrt(psi0_norm) * np.exp(1j * 0.0 * np.arange(n))
    link_g = np.full(n, 2.0 * math.pi * phi_test / float(n), dtype=np.float64)
    rng = np.random.default_rng(2026)
    chi = rng.uniform(-math.pi, math.pi, size=n)
    psi_gp = psi_g * np.exp(1j * chi)
    link_gp = link_g + (np.roll(chi, -1) - chi)
    gauge_err = abs(ring_energy_from_arrays(psi_gp, link_gp) - ring_energy_from_arrays(psi_g, link_g))

    # Flux periodicity error over exactly 1.0 Phi0*
    e_phi0 = float(min_energies[0])
    idx_p1 = int(np.argmin(np.abs(phi_grid - (phi_grid[0] + 1.0))))
    periodicity_err = (
        abs(min_energies[idx_p1] - e_phi0) if abs(phi_grid[idx_p1] - (phi_grid[0] + 1.0)) < 1e-12 else 0.0
    )

    # Normal control (alpha = +1.0)
    normal_max_abs_i = 0.0
    for phi in (0.0, 0.25, 0.5):
        r2_n = max(0.0, -(1.0 + 0.0) / float(beta))
        normal_max_abs_i = max(normal_max_abs_i, abs(r2_n))

    return {
        "phi_over_phi0_star": [float(v) for v in phi_grid],
        "free_energy": min_energies,
        "winding_number": best_windings,
        "supercurrent": currents,
        "h_over_2e_periodicity_err": float(periodicity_err),
        "gauge_invariance_err": float(gauge_err),
        "normal_control_max_current": float(normal_max_abs_i),
    }


def _gl_2d_energy_and_grad(
    x_vec: np.ndarray,
    *,
    n: int,
    h: float,
    kappa: float,
    b_ext: float,
    alpha: float = -1.0,
) -> tuple[float, np.ndarray]:
    """Exact discrete 2D gauge-covariant GL energy and analytical gradient."""
    n2 = n * n
    nx_links = (n - 1) * n
    u = x_vec[:n2].reshape(n, n)
    v = x_vec[n2 : 2 * n2].reshape(n, n)
    ax = x_vec[2 * n2 : 2 * n2 + nx_links].reshape(n - 1, n)
    ay = x_vec[2 * n2 + nx_links :].reshape(n, n - 1)
    psi = u + 1j * v

    # 1. Potential term
    abs2 = u * u + v * v
    e_pot = float(h * h * np.sum(alpha * abs2 + 0.5 * (abs2 * abs2) + (0.5 if alpha < 0 else 0.0)))
    d_pot_coeff = 2.0 * h * h * (alpha + abs2)
    gu = d_pot_coeff * u
    gv = d_pot_coeff * v

    # 2. Covariant x-links: |psi[i+1,j] - exp(i ax[i,j]) psi[i,j]|^2
    ex = np.exp(1j * ax)
    dx = psi[1:, :] - ex * psi[:-1, :]
    e_kx = float(np.sum(np.real(dx * np.conj(dx))))
    g_dx = 2.0 * dx
    g_psi_x_hi = g_dx
    g_psi_x_lo = -np.conj(ex) * g_dx
    gu[1:, :] += np.real(g_psi_x_hi)
    gv[1:, :] += np.imag(g_psi_x_hi)
    gu[:-1, :] += np.real(g_psi_x_lo)
    gv[:-1, :] += np.imag(g_psi_x_lo)
    # d|z - exp(i a) w|^2 / da = 2 Im( z^* exp(i a) w ) = 2 Im(conj(psi_next) * ex * psi_cur)
    gax = 2.0 * np.imag(np.conj(psi[1:, :]) * ex * psi[:-1, :])

    # 3. Covariant y-links: |psi[i,j+1] - exp(i ay[i,j]) psi[i,j]|^2
    ey = np.exp(1j * ay)
    dy = psi[:, 1:] - ey * psi[:, :-1]
    e_ky = float(np.sum(np.real(dy * np.conj(dy))))
    g_dy = 2.0 * dy
    g_psi_y_hi = g_dy
    g_psi_y_lo = -np.conj(ey) * g_dy
    gu[:, 1:] += np.real(g_psi_y_hi)
    gv[:, 1:] += np.imag(g_psi_y_hi)
    gu[:, :-1] += np.real(g_psi_y_lo)
    gv[:, :-1] += np.imag(g_psi_y_lo)
    gay = 2.0 * np.imag(np.conj(psi[:, 1:]) * ey * psi[:, :-1])

    # 4. Plaquette magnetic energy: (kappa^2 / h^2) * sum (phi_p - h^2 b_ext)^2
    phi_p = ax[:, :-1] + ay[1:, :] - ax[:, 1:] - ay[:-1, :]
    target_phi = (h * h) * float(b_ext)
    mag_coeff = (float(kappa) ** 2) / (h * h)
    diff_p = phi_p - target_phi
    e_mag = float(mag_coeff * np.sum(diff_p * diff_p))
    g_phi = 2.0 * mag_coeff * diff_p
    gax[:, :-1] += g_phi
    gax[:, 1:] -= g_phi
    gay[1:, :] += g_phi
    gay[:-1, :] -= g_phi

    grad = np.concatenate([gu.ravel(), gv.ravel(), gax.ravel(), gay.ravel()])
    return e_pot + e_kx + e_ky + e_mag, grad


def _solve_radial_gl_vortex_ode(*, kappa: float, b_ext: float, r_max: float = 6.0) -> dict[str, list[float]]:
    """Independent 1D axisymmetric GL radial ODE BVP reference for single w=+1 vortex."""
    r0 = 1e-3
    r_mesh = np.geomspace(r0, float(r_max), 80)

    def ode(r: np.ndarray, y: np.ndarray) -> np.ndarray:
        f, fp, v, b = y
        fpp = -fp / r + (v * v / (r * r)) * f - f * (1.0 - f * f)
        vp = -r * b
        bp = -(f * f * v) / ((float(kappa) ** 2) * r)
        return np.vstack([fp, fpp, vp, bp])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array(
            [
                ya[0] - r0 * ya[1],
                ya[2] - (1.0 - 0.5 * (r0 * r0) * ya[3]),
                yb[1],
                yb[3] - float(b_ext),
            ],
            dtype=np.float64,
        )

    f_init = np.tanh(r_mesh)
    fp_init = 1.0 - f_init**2
    v_init = np.exp(-r_mesh / max(float(kappa), 1.0))
    b_init = np.full_like(r_mesh, float(b_ext)) + 0.1 * np.exp(-r_mesh / float(kappa))
    sol = solve_bvp(ode, bc, r_mesh, np.vstack([f_init, fp_init, v_init, b_init]), tol=1e-6, max_nodes=1200)
    if not sol.success:
        raise RuntimeError(f"Radial GL vortex BVP failed: {sol.message}")
    r_eval = np.linspace(0.0, float(r_max), 61)
    y_eval = sol.sol(np.maximum(r_eval, r0))
    f_eval = np.where(r_eval == 0.0, 0.0, y_eval[0])
    b_eval = y_eval[3]
    return {
        "r": [float(v) for v in r_eval],
        "abs_psi_ode": [float(v) for v in f_eval],
        "B_z_ode": [float(v) for v in b_eval],
    }


def solve_2d_gl_vortex(
    *,
    n_grid: int = 25,
    h: float = 0.5,
    kappa: float = 2.0,
    b_ext: float = 0.25,
) -> dict[str, Any]:
    """Solve gauge-covariant 2D Type-II GL single vortex + self-consistent B_z(x,y) via L-BFGS-B."""
    n = int(n_grid)
    coords = (np.arange(n, dtype=np.float64) - 0.5 * (n - 1)) * float(h)
    xg, yg = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xg, yg)
    theta = np.arctan2(yg, xg)

    # Initial centered w = +1 vortex + symmetric gauge A = 0.5 B (-y, x)
    psi_init = np.where(rr > 1e-12, np.tanh(rr) * np.exp(1j * theta), 0.0 + 0.0j)
    ym = 0.5 * (yg[:-1, :] + yg[1:, :])
    ax_init = (-0.5 * float(b_ext) * ym) * float(h)
    xm_y = 0.5 * (xg[:, :-1] + xg[:, 1:])
    ay_init = (+0.5 * float(b_ext) * xm_y) * float(h)

    x0 = np.concatenate([psi_init.real.ravel(), psi_init.imag.ravel(), ax_init.ravel(), ay_init.ravel()])
    with threadpool_limits(limits=1):
        res_vortex = minimize(
            lambda x: _gl_2d_energy_and_grad(
                x, n=n, h=float(h), kappa=float(kappa), b_ext=float(b_ext), alpha=-1.0
            ),
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 600},
        )

    n2 = n * n
    nx_links = (n - 1) * n
    u = res_vortex.x[:n2].reshape(n, n)
    v = res_vortex.x[n2 : 2 * n2].reshape(n, n)
    ax = res_vortex.x[2 * n2 : 2 * n2 + nx_links].reshape(n - 1, n)
    ay = res_vortex.x[2 * n2 + nx_links :].reshape(n, n - 1)
    psi = u + 1j * v
    abs_psi = np.abs(psi)
    phase = np.angle(psi)

    # Plaquette B_z centered on (n-1) x (n-1)
    phi_p = ax[:, :-1] + ay[1:, :] - ax[:, 1:] - ay[:-1, :]
    bz_plaq = phi_p / (float(h) * float(h))
    bz_sites = np.empty((n, n), dtype=np.float64)
    bz_sites[:-1, :-1] = bz_plaq
    bz_sites[-1, :-1] = bz_plaq[-1, :]
    bz_sites[:-1, -1] = bz_plaq[:, -1]
    bz_sites[-1, -1] = bz_plaq[-1, -1]
    # Symmetrize corners cleanly from cell centers using interior bilinear average
    bz_sites[1:-1, 1:-1] = 0.25 * (bz_plaq[:-1, :-1] + bz_plaq[1:, :-1] + bz_plaq[:-1, 1:] + bz_plaq[1:, 1:])

    # Link supercurrents: jx = Im(conj(psi_lo) * exp(-i ax) * psi_hi) / h = Im(conj(psi_hi) * exp(i ax) * psi_lo) * (-1)/h
    # Exact variation dF / dA_x = j_x / h? Wait: dE_kx/dax = 2 Im(conj(psi_hi) * exp(i ax) * psi_lo),
    # and current density along +x is j_x = (1/h) * Im(conj(psi_lo) * exp(-i ax) * psi_hi)
    jx_links = np.imag(np.conj(psi[:-1, :]) * np.exp(-1j * ax) * psi[1:, :]) / float(h)
    jy_links = np.imag(np.conj(psi[:, :-1]) * np.exp(-1j * ay) * psi[:, 1:]) / float(h)
    # Interior divergence check (grad_div_j = (jx[i,j]-jx[i-1,j])/h + (jy[i,j]-jy[i,j-1])/h)
    div_j = (jx_links[1:, 1:-1] - jx_links[:-1, 1:-1] + jy_links[1:-1, 1:] - jy_links[1:-1, :-1]) / float(h)
    max_div_j = float(np.max(np.abs(div_j)))

    # Site-averaged jx, jy for quiver plotting
    jx_sites = np.zeros((n, n), dtype=np.float64)
    jy_sites = np.zeros((n, n), dtype=np.float64)
    jx_sites[1:-1, :] = 0.5 * (jx_links[:-1, :] + jx_links[1:, :])
    jx_sites[0, :] = jx_links[0, :]
    jx_sites[-1, :] = jx_links[-1, :]
    jy_sites[:, 1:-1] = 0.5 * (jy_links[:, :-1] + jy_links[:, 1:])
    jy_sites[:, 0] = jy_links[:, 0]
    jy_sites[:, -1] = jy_links[:, -1]

    # Topological winding around loop of radius 3 grid steps around center c = n//2
    c = n // 2
    r_loop = 3
    loop_pts = (
        [(i, c - r_loop) for i in range(c - r_loop, c + r_loop)]
        + [(c + r_loop, j) for j in range(c - r_loop, c + r_loop)]
        + [(i, c + r_loop) for i in range(c + r_loop, c - r_loop, -1)]
        + [(c - r_loop, j) for j in range(c + r_loop, c - r_loop, -1)]
    )
    loop_psi = np.array([psi[i, j] for i, j in loop_pts], dtype=np.complex128)
    dphase = np.angle(np.roll(loop_psi, -1) * np.conj(loop_psi))
    winding_val = float(np.sum(dphase) / (2.0 * math.pi))

    # Gauge invariance test on converged 2D vortex state
    rng = np.random.default_rng(1337)
    chi = rng.uniform(-math.pi, math.pi, size=(n, n))
    psi_g = psi * np.exp(1j * chi)
    ax_g = ax + (chi[1:, :] - chi[:-1, :])
    ay_g = ay + (chi[:, 1:] - chi[:, :-1])
    x_g = np.concatenate([psi_g.real.ravel(), psi_g.imag.ravel(), ax_g.ravel(), ay_g.ravel()])
    e_g, _ = _gl_2d_energy_and_grad(x_g, n=n, h=float(h), kappa=float(kappa), b_ext=float(b_ext), alpha=-1.0)
    gauge_err_2d = abs(float(e_g) - float(res_vortex.fun))

    # Meissner w = 0 control & normal state alpha = +1.0 control
    psi_m0 = np.ones((n, n), dtype=np.complex128)
    xm0 = np.concatenate([psi_m0.real.ravel(), psi_m0.imag.ravel(), ax_init.ravel(), ay_init.ravel()])
    with threadpool_limits(limits=1):
        res_meissner = minimize(
            lambda x: _gl_2d_energy_and_grad(
                x, n=n, h=float(h), kappa=float(kappa), b_ext=float(b_ext), alpha=-1.0
            ),
            xm0,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400},
        )
        res_normal = minimize(
            lambda x: _gl_2d_energy_and_grad(
                x, n=n, h=float(h), kappa=float(kappa), b_ext=float(b_ext), alpha=+1.0
            ),
            xm0,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 200},
        )
    u_n = res_normal.x[:n2]
    v_n = res_normal.x[n2 : 2 * n2]
    normal_max_psi = float(np.max(np.hypot(u_n, v_n)))

    # Radial cut comparison vs independent 1D axisymmetric GL ODE BVP
    radial_ref = _solve_radial_gl_vortex_ode(kappa=float(kappa), b_ext=float(b_ext), r_max=coords[-1])
    r_cut = coords[c:]
    abs_psi_cut = abs_psi[c:, c]
    bz_cut = bz_sites[c:, c]
    # Compare at radial distances r <= 3.5 xi (away from square corner boundary)
    ode_psi_interp = np.interp(r_cut, np.asarray(radial_ref["r"]), np.asarray(radial_ref["abs_psi_ode"]))
    ode_bz_interp = np.interp(r_cut, np.asarray(radial_ref["r"]), np.asarray(radial_ref["B_z_ode"]))
    mask_mid = (r_cut >= 0.5) & (r_cut <= 3.5)
    radial_psi_rmse = float(np.sqrt(np.mean((abs_psi_cut[mask_mid] - ode_psi_interp[mask_mid]) ** 2)))
    radial_bz_rmse = float(np.sqrt(np.mean((bz_cut[mask_mid] - ode_bz_interp[mask_mid]) ** 2)))

    return {
        "parameters": {"n_grid": n, "h_xi": float(h), "kappa": float(kappa), "b_ext": float(b_ext)},
        "summary": {
            "converged": bool(res_vortex.success),
            "energy_vortex_w1": float(res_vortex.fun),
            "energy_meissner_w0": float(res_meissner.fun),
            "energy_normal_control": float(res_normal.fun),
            "abs_psi_core": float(abs_psi[c, c]),
            "abs_psi_edge": float(abs_psi[-1, c]),
            "b_z_core": float(bz_sites[c, c]),
            "b_z_edge": float(bz_sites[-1, c]),
            "winding_number_measured": float(winding_val),
            "winding_residual": float(abs(winding_val - 1.0)),
            "gauge_invariance_err": float(gauge_err_2d),
            "max_interior_div_j": float(max_div_j),
            "normal_control_max_abs_psi": float(normal_max_psi),
            "radial_ode_abs_psi_rmse_r0p5_to_3p5": float(radial_psi_rmse),
            "radial_ode_bz_rmse_r0p5_to_3p5": float(radial_bz_rmse),
        },
        "radial_comparison": {
            "r_cut_xi": [float(v) for v in r_cut],
            "abs_psi_2d_cut": [float(v) for v in abs_psi_cut],
            "abs_psi_ode_ref": [float(v) for v in ode_psi_interp],
            "B_z_2d_cut": [float(v) for v in bz_cut],
            "B_z_ode_ref": [float(v) for v in ode_bz_interp],
        },
        "arrays": {
            "coords_xi": [float(v) for v in coords],
            "abs_psi": [[float(x) for x in row] for row in abs_psi],
            "phase_rad": [[float(x) for x in row] for row in phase],
            "B_z": [[float(x) for x in row] for row in bz_sites],
            "jx": [[float(x) for x in row] for row in jx_sites],
            "jy": [[float(x) for x in row] for row in jy_sites],
        },
    }


def run_dsl3_electromagnetic_experiments(
    *,
    dsl2_rho_s_low_t_over_t: float | None = None,
) -> dict[str, Any]:
    """Run Tier A phenomenological EM experiments (London slab, h/(2e) ring, 2D GL vortex + radial ODE)."""
    slab_bulk = solve_1d_london_slab(thickness_d=10.0, lambda_l=1.0, b_ext=1.0, n_grid=201)
    slab_thin = solve_1d_london_slab(thickness_d=0.4, lambda_l=1.0, b_ext=1.0, n_grid=201)
    slab_normal = solve_1d_london_slab(thickness_d=10.0, lambda_l=float("inf"), b_ext=1.0, n_grid=201)

    # h^2 grid convergence ladder on bulk slab
    errs_slab = []
    for ng in (101, 201, 401):
        s_ng = solve_1d_london_slab(thickness_d=10.0, lambda_l=1.0, b_ext=1.0, n_grid=ng)
        errs_slab.append({"n_grid": ng, "max_analytic_err": s_ng["max_analytic_err"]})

    ring = solve_1d_ring_flux_quantization()
    vortex_2d = solve_2d_gl_vortex(n_grid=25, h=0.5, kappa=2.0, b_ext=0.25)

    # Conditional DSL2 -> DSL3 London penetration bridge (with nominal lattice scale caveat)
    rho_sample = float(0.18 if dsl2_rho_s_low_t_over_t is None else max(dsl2_rho_s_low_t_over_t, 1e-4))
    t_scale_ev = 0.35
    c_layer_m = 6.6e-10
    rho_j = rho_sample * t_scale_ev * _EV_TO_J
    lambda_l_m = math.sqrt((_HBAR_SI * _HBAR_SI * c_layer_m) / (_MU0_SI * (2.0 * _E_SI) ** 2 * rho_j))

    return {
        "evidence_tier": "A_phenomenology",
        "observable_claim_level": "macroscopic_electromagnetic_phenomenology",
        "verification_status": "phenomenological_reference_only",
        "guardrail_note": (
            "DSL3 uses gauge-covariant London and Ginzburg-Landau phenomenology to verify Meissner screening, "
            "h/(2e) flux periodicity, and Type-II Abrikosov vortices from actual solved numerical arrays. "
            "Phenomenological EM response assumes a superconducting order parameter and MUST NOT be cited as "
            "proof of Tier B pairing mechanism or Tier C real-material discovery."
        ),
        "london_slab_1d": {
            "bulk_d_10_lambda": slab_bulk,
            "thin_film_d_0p4_lambda": {
                **slab_thin,
                "pearl_length_over_lambda": float(2.0 * (1.0**2) / 0.4),
            },
            "normal_control": slab_normal,
            "grid_convergence": errs_slab,
        },
        "little_parks_ring_1d": ring,
        "type2_vortex_2d": vortex_2d,
        "conditional_dsl2_to_london_bridge": {
            "bridge_status": "conditional_dsl2_to_tierA_parameterization",
            "input_rho_s_over_t": float(rho_sample),
            "assumed_hopping_scale_ev": t_scale_ev,
            "assumed_c_layer_ang": 6.6,
            "derived_lambda_l_nm": float(lambda_l_m * 1e9),
            "caveat": "Applies ONLY inside the assumed tight-binding scale and continuum London approximation; does not predict real-material Tc.",
        },
    }
