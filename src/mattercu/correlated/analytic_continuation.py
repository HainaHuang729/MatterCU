"""Scalar fermionic continuation with conditional, pointwise uncertainty.

The ED convention is A = -Im G^R / pi. The dispersion kernel -w_j/[pi(z-e_j)]
acts on Im G^R. Acting on the normalized density A, it is w_j/(z-e_j).
All reported sum rules and reconstruction residuals use the displayed spectrum
on the finite energy window, including its requested retarded broadening.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from mattercu.contracts.correlated import AnalyticContinuationReport, FrequencyGrid, GreensFunctionContract
from mattercu.contracts.records import ProvenanceRecord


@dataclass(frozen=True)
class ContinuationResult:
    """RMS Matsubara error and finite-window weight accompany the retarded estimate.

    uncertainty_std has the units of the spectral function. The Slice 7A
    report field uncertainty_ev stores its arithmetic mean over grid points.
    real_gf_samples retains correlations between energies for forward models.
    """

    grid: FrequencyGrid
    spectral_function: np.ndarray
    uncertainty_std: np.ndarray
    report: AnalyticContinuationReport
    matsubara_residual: float
    sum_rule: float
    real_gf: np.ndarray
    real_gf_samples: np.ndarray
    diagnostics: dict


def _quadrature_weights(x):
    steps = np.diff(x)
    return (np.r_[steps, 0.0] + np.r_[0.0, steps]) / 2


def _inputs(omega_n_ev, g_iw, real_grid, static_offset_ev):
    w = np.asarray(omega_n_ev)
    g = np.asarray(g_iw, dtype=complex)
    if real_grid.kind != "real" or len(real_grid.values_ev) < 2:
        raise ValueError("Continuation requires a real grid with at least two energies")
    if (
        w.ndim != 1
        or np.iscomplexobj(w)
        or len(w) < 2
        or g.shape != w.shape
        or not np.all(np.isfinite(w))
        or not np.all(np.isfinite(g))
        or np.any(w == 0)
        or np.any(np.diff(w) <= 0)
    ):
        raise ValueError("Supply finite scalar G(iw) at distinct ascending nonzero Matsubara frequencies")
    if not np.isrealobj(static_offset_ev) or not np.isfinite(static_offset_ev):
        raise ValueError("The high-frequency static offset must be finite and real")
    weights = _quadrature_weights(real_grid.values_ev)
    kernel = weights / (1j * w[:, None] - real_grid.values_ev)
    return w, g - static_offset_ev, weights, kernel


def _result(
    grid,
    central,
    samples,
    offset,
    kernel,
    data,
    weights,
    method,
    regularizer,
    uncertainty,
    provenance,
    diagnostics,
    ddof,
):
    a = -central.imag / np.pi
    std = np.std(-samples.imag / np.pi, axis=0, ddof=ddof)
    report = AnalyticContinuationReport(
        method,
        provenance or ProvenanceRecord("unverified_prediction", "Supplied Matsubara data"),
        regularizer,
        uncertainty,
        float(std.mean()),
    )
    return ContinuationResult(
        grid,
        a,
        std,
        report,
        float(np.linalg.norm(kernel @ a - data) / np.sqrt(len(data))),
        float(weights @ a),
        central + offset,
        samples + offset,
        diagnostics,
    )


def _fraction(nodes, coeff, z):
    denominator = np.ones_like(z, dtype=complex)
    for i in range(len(coeff) - 1, 0, -1):
        denominator = 1 + (z - nodes[i - 1]) * coeff[i] / denominator
    return coeff[0] / denominator


def _vidberg_serene(nodes, data, z):
    """Thiele reciprocal differences, stopping at an exact lower-degree interpolant."""
    row = data.copy()
    coeff = []
    for i in range(len(nodes)):
        coeff.append(row[0])
        if i + 1 == len(nodes):
            break
        rest = nodes[i + 1 :]
        predicted = _fraction(nodes, coeff, rest)
        if np.allclose(predicted, data[i + 1 :], rtol=2e-13, atol=2e-15 * np.max(abs(data))):
            break
        row = (row[0] - row[1:]) / ((rest - nodes[i]) * row[1:])
    return _fraction(nodes, coeff, z), len(coeff)


def _dispersion_real(energies, density):
    """Principal value for piecewise constant spectral cells on the finite window."""
    midpoints = (energies[1:] + energies[:-1]) / 2
    edges = np.r_[2 * energies[0] - midpoints[0], midpoints, 2 * energies[-1] - midpoints[-1]]
    real = np.empty_like(energies)
    for start in range(0, len(energies), 128):
        sl = slice(start, start + 128)
        log_dist = np.log(abs(energies[sl, None] - edges))
        real[sl] = -np.diff(log_dist, axis=1) @ density
    return real


def pade_continue(omega_n_ev, g_iw, real_grid, *, orders=None, provenance=None, static_offset_ev=0.0):
    """Median of Vidberg–Serene orders, evaluated at omega + i eta.

    Orders count Matsubara samples. Positive frequencies are preferred and
    a negative-only branch is reflected. The ensemble spread measures order
    sensitivity. Rejected branches and any causal projection are recorded.
    A known real Hartree term can be passed as static_offset_ev for Sigma.
    """
    w, g, weights, kernel = _inputs(omega_n_ev, g_iw, real_grid, static_offset_ev)
    upper = w > 0
    if np.count_nonzero(upper) >= 2:
        wn, values = w[upper], g[upper]
    else:
        wn, values = -w[~upper][::-1], g[~upper][::-1].conj()
    n = len(wn)
    if n < 2:
        raise ValueError("Padé requires at least two frequencies on one Matsubara branch")
    if orders is None:
        end = min(n, 32)
        orders = [max(2, end - delta) for delta in (4, 2, 0)]
    orders = tuple(orders)
    if not orders or any(
        isinstance(p, bool) or not isinstance(p, (int, np.integer)) or p < 2 for p in orders
    ):
        raise ValueError("Padé orders must be integers >= 2")
    orders = tuple(dict.fromkeys(min(p, n) for p in orders))
    finite, noncausal, failed, degrees = {}, [], [], {}
    for p in orders:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            curve, degrees[p] = _vidberg_serene(1j * wn[:p], values[:p], real_grid.complex_frequencies)
        if not np.all(np.isfinite(curve)):
            failed.append(p)
            continue
        finite[p] = curve
        if np.max(curve.imag / np.pi) > 1e-12:
            noncausal.append(p)
    if not finite:
        raise ValueError("Every Padé order produced a singular continued fraction")
    accepted = tuple(p for p in finite if p not in noncausal)
    used = accepted or tuple(finite)
    samples = np.array([finite[p] for p in used])
    densities = np.maximum(-samples.imag / np.pi, 0)
    projected = bool(np.any(samples.imag > 0))
    for i, p in enumerate(used):
        if p in noncausal:
            samples[i].real = _dispersion_real(real_grid.values_ev, densities[i])
    samples.imag = -np.pi * densities
    median = np.median(densities, axis=0)
    # Preserve the analytic wings of the mean. Only the difference between
    # the median and mean densities needs a finite-window dispersion integral.
    correction = median - densities.mean(axis=0)
    re = samples.real.mean(axis=0)
    if np.any(correction):
        re += _dispersion_real(real_grid.values_ev, correction)
    return _result(
        real_grid,
        re - 1j * np.pi * median,
        samples,
        static_offset_ev,
        kernel,
        g,
        weights,
        "pade",
        "finite-order Vidberg–Serene fractions with retarded causality screening",
        "pointwise standard deviation across retained Padé orders",
        provenance,
        dict(
            orders=orders,
            effective_orders=degrees,
            used_orders=used,
            noncausal_orders=tuple(noncausal),
            singular_orders=tuple(failed),
            order_spread_resolved=len(used) > 1,
            causal_projection=projected,
            all_branches_noncausal=not accepted,
        ),
        ddof=0,
    )


def tikhonov_mem_continue(
    omega_n_ev,
    g_iw,
    real_grid,
    *,
    alpha=None,
    n_bootstrap=8,
    noise_std=1e-4,
    rng_seed=0,
    provenance=None,
    spectral_weight=1.0,
    static_offset_ev=0.0,
):
    """Positive Tikhonov inversion with a first-derivative penalty and parametric bootstrap.

    noise_std is the standard deviation of each independent real and imaginary
    measurement. Automatic selection uses Morozov's discrepancy principle.
    spectral_weight is a soft zeroth-moment constraint (use None for unknown
    self-energy weight). The bootstrap is conditional on the chosen alpha.
    """
    _, g, weights, kernel = _inputs(omega_n_ev, g_iw, real_grid, static_offset_ev)
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 2:
        raise ValueError("At least two bootstrap samples are required for a standard deviation")
    if alpha is not None and (not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("alpha must be finite and positive")
    e = real_grid.values_ev
    op = np.vstack((kernel.real, kernel.imag))
    target = np.r_[g.real, g.imag]
    n_data = len(target)
    if spectral_weight is not None:
        if not np.isfinite(spectral_weight) or spectral_weight < 0:
            raise ValueError("spectral_weight must be finite and nonnegative")
        op = np.vstack((op, weights))
        target = np.r_[target, spectral_weight]
    derivative = np.diff(np.eye(len(e)), axis=0) / np.sqrt(np.diff(e))[:, None]
    rhs = np.r_[target, np.zeros(len(e) - 1)]
    automatic = alpha is None
    if automatic:
        scale = np.linalg.norm(op) ** 2 / np.linalg.norm(derivative) ** 2
        candidates = scale * np.logspace(3, -13, 17)
    else:
        candidates = [alpha]
    discrepancy = max(noise_std * np.sqrt(n_data), 1e-9 * np.linalg.norm(target))
    for alpha in candidates:
        system = np.vstack((op, np.sqrt(alpha) * derivative))
        density, _ = nnls(system, rhs, maxiter=10 * len(e))
        fit_error = np.linalg.norm((op @ density - target)[:n_data])
        if fit_error <= discrepancy:
            break
    draws = np.broadcast_to(density, (n_bootstrap, len(e))).copy()
    if noise_std:
        rng = np.random.default_rng(rng_seed)
        for i in range(n_bootstrap):
            noisy = rhs.copy()
            noisy[:n_data] += rng.normal(0, noise_std, n_data)
            draws[i], _ = nnls(system, noisy, maxiter=10 * len(e))
    # Evaluate the inferred pole weights at the requested retarded broadening.
    densities = np.vstack((density, draws))
    curves = np.empty((len(densities), len(e)), complex)
    for start in range(0, len(e), 128):
        sl = slice(start, start + 128)
        retarded = weights / (real_grid.complex_frequencies[sl, None] - e)
        curves[:, sl] = densities @ retarded.T
    selection = "discrepancy principle" if automatic else "fixed alpha"
    return _result(
        real_grid,
        curves[0],
        curves[1:],
        static_offset_ev,
        kernel,
        g,
        weights,
        "tikhonov_mem",
        f"positive first-derivative Tikhonov NNLS, {selection}, alpha={alpha:.6g}",
        f"parametric Gaussian bootstrap, {n_bootstrap} draws, component noise_std={noise_std:g}",
        provenance,
        dict(
            alpha=float(alpha),
            alpha_selection=selection,
            discrepancy_target=discrepancy,
            discrepancy_met=bool(fit_error <= discrepancy),
            fit_matsubara_residual=float(fit_error / np.sqrt(len(g))),
            n_bootstrap=n_bootstrap,
            noise_std=noise_std,
            rng_seed=rng_seed,
        ),
        ddof=1,
    )


def continue_contract(
    gf_matsubara: GreensFunctionContract, real_grid: FrequencyGrid, method="tikhonov_mem", **kwargs
):
    """Return diagonal orbital spectra (Nw, M) and their individual continuation reports."""
    if gf_matsubara.grid.kind != "matsubara_fermionic":
        raise ValueError("Expected a fermionic Matsubara Green function")
    methods = {"pade": pade_continue, "tikhonov_mem": tikhonov_mem_continue}
    if method not in methods:
        raise ValueError(f"Unknown continuation method {method!r}")
    results = [
        methods[method](gf_matsubara.grid.values_ev, diagonal, real_grid, **kwargs)
        for diagonal in gf_matsubara.local_G.diagonal(axis1=1, axis2=2).T
    ]
    return np.column_stack([r.spectral_function for r in results]), tuple(r.report for r in results)
