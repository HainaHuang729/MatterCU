"""Statistical mechanics estimators: Madras-Sokal autocorrelation, jackknife errors, and Binder crossings."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def integrated_autocorrelation_time(series: np.ndarray, c: float = 5.0) -> float:
    """Estimate integrated autocorrelation time tau_int via Madras-Sokal automatic windowing.

    tau_int = 0.5 + sum_{t=1}^{W} rho(t), where W is the smallest lag >= c * tau_int(W).
    Returns >= 0.5.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 8:
        return 0.5
    dx = x - np.mean(x)
    var = float(np.dot(dx, dx) / n)
    if var < 1e-24:
        return 0.5

    # FFT autocorrelation
    n_pad = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(dx, n=n_pad)
    acf = np.fft.irfft(f * np.conj(f), n=n_pad)[:n]
    acf /= np.arange(n, 0, -1, dtype=np.float64) * var

    tau = 0.5
    max_w = max(1, n // 3)
    for t in range(1, max_w):
        if acf[t] <= 0.0:
            break
        tau += float(acf[t])
        if t >= c * tau:
            break
    return max(tau, 0.5)


def blocking_error(series: np.ndarray, n_blocks: int = 20) -> float:
    """Standard error of the mean via non-overlapping block averaging."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    k = min(n_blocks, max(2, n // 4))
    block_size = n // k
    if block_size < 1:
        return float(np.std(x, ddof=1) / np.sqrt(max(n, 1)))
    trimmed = x[: k * block_size].reshape(k, block_size)
    block_means = np.mean(trimmed, axis=1)
    return float(np.std(block_means, ddof=1) / np.sqrt(k))


def jackknife_error(
    samples: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_blocks: int = 20,
) -> tuple[float, float]:
    """Compute `(estimate, jackknife_std_err)` over blocked leave-one-out jackknife samples."""
    arr = np.asarray(samples, dtype=np.float64)
    n = arr.shape[0]
    full_val = float(statistic(arr))
    k = min(n_blocks, max(4, n // 4))
    block_size = n // k
    if block_size < 1 or k < 2:
        return full_val, 0.0

    usable = k * block_size
    arr_u = arr[:usable]
    jk_vals = np.zeros(k, dtype=np.float64)
    for b in range(k):
        start, end = b * block_size, (b + 1) * block_size
        loo = np.concatenate([arr_u[:start], arr_u[end:]], axis=0)
        jk_vals[b] = float(statistic(loo))

    mean_jk = float(np.mean(jk_vals))
    err = float(np.sqrt(((k - 1.0) / k) * np.sum((jk_vals - mean_jk) ** 2)))
    return full_val, err


def binder_cumulant(m_samples: np.ndarray, n_components: int | None = None) -> float:
    """Binder fourth-order cumulant U4.

    - 1D scalar order parameter (`n_components=1`): U4 = 1 - <m^4> / (3 <m^2>^2) in [0, 2/3]
    - 3D vector order parameter (`n_components=3`): U4 = 1 - (3/5) <m^4> / <m^2>^2 in [0, 2/5]
    """
    arr = np.asarray(m_samples, dtype=np.float64)
    if arr.ndim == 1:
        m2 = arr ** 2
        comp = 1 if n_components is None else n_components
    elif arr.ndim == 2:
        m2 = np.sum(arr ** 2, axis=1)
        comp = arr.shape[1] if n_components is None else n_components
    else:
        raise ValueError(f"m_samples must be 1D or 2D, got shape {arr.shape}")

    mean_m2 = float(np.mean(m2))
    if mean_m2 < 1e-24:
        return 0.0
    mean_m4 = float(np.mean(m2 ** 2))
    coeff = comp / (comp + 2.0)
    return 1.0 - coeff * (mean_m4 / (mean_m2 ** 2))


def estimate_tc_binder_crossing(
    temperatures: np.ndarray,
    binder_by_L: dict[int, np.ndarray],
    binder_err_by_L: dict[int, np.ndarray] | None = None,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> tuple[float, float, list[tuple[int, int, float]]]:
    """Estimate critical temperature T_c from pairwise Binder cumulant crossings.

    Returns `(tc_mean, tc_err, [(L1, L2, T_cross), ...])`.
    """
    temps = np.asarray(temperatures, dtype=np.float64)
    if np.any(np.diff(temps) <= 0):
        order = np.argsort(temps)
        temps = temps[order]
        binder_by_L = {L: np.asarray(v, dtype=np.float64)[order] for L, v in binder_by_L.items()}
        if binder_err_by_L is not None:
            binder_err_by_L = {L: np.asarray(v, dtype=np.float64)[order] for L, v in binder_err_by_L.items()}

    sizes = sorted(binder_by_L.keys())
    if len(sizes) < 2:
        raise ValueError("Need at least two system sizes to find Binder crossings.")

    def _find_crossing(u1: np.ndarray, u2: np.ndarray) -> float | None:
        diff = u2 - u1
        # Look for sign change where the larger system drops faster across Tc
        for i in range(len(temps) - 1):
            if diff[i] == 0.0:
                return float(temps[i])
            if diff[i] * diff[i + 1] < 0.0:
                frac = -diff[i] / (diff[i + 1] - diff[i])
                return float(temps[i] + frac * (temps[i + 1] - temps[i]))
        return None

    crossings: list[tuple[int, int, float]] = []
    for idx_i in range(len(sizes)):
        for idx_j in range(idx_i + 1, len(sizes)):
            L1, L2 = sizes[idx_i], sizes[idx_j]
            tc = _find_crossing(np.asarray(binder_by_L[L1]), np.asarray(binder_by_L[L2]))
            if tc is not None:
                crossings.append((L1, L2, tc))

    if not crossings:
        raise RuntimeError("No Binder cumulant crossing found in the scanned temperature range.")

    tc_vals = np.array([c[2] for c in crossings], dtype=np.float64)
    tc_mean = float(np.mean(tc_vals))

    # Bootstrap error combining Monte Carlo statistical error bars & finite-size spread
    if binder_err_by_L is not None and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boot_tcs: list[float] = []
        for _ in range(n_bootstrap):
            pert = {
                L: np.asarray(binder_by_L[L]) + rng.normal(0.0, np.asarray(binder_err_by_L[L]))
                for L in sizes
            }
            sample_crossings = []
            for idx_i in range(len(sizes)):
                for idx_j in range(idx_i + 1, len(sizes)):
                    L1, L2 = sizes[idx_i], sizes[idx_j]
                    tc = _find_crossing(pert[L1], pert[L2])
                    if tc is not None:
                        sample_crossings.append(tc)
            if sample_crossings:
                boot_tcs.append(float(np.mean(sample_crossings)))
        stat_err = float(np.std(boot_tcs, ddof=1)) if len(boot_tcs) > 1 else 0.0
    else:
        stat_err = 0.0

    spread_err = float(np.std(tc_vals, ddof=1) / np.sqrt(len(tc_vals))) if len(tc_vals) > 1 else 0.0
    total_err = float(np.hypot(stat_err, spread_err))
    return tc_mean, total_err, crossings
