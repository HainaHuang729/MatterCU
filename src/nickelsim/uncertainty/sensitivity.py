"""Global Sobol variance-based sensitivity analysis and Monte Carlo uncertainty propagation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats.qmc import Sobol


@dataclass
class SobolResult:
    """First-order (S_i) and total-effect (S_{Ti}) Sobol sensitivity indices."""

    param_names: tuple[str, ...]
    first_order: np.ndarray
    total_order: np.ndarray
    n_base: int
    total_evaluations: int


def sobol_sensitivity_analysis(
    func: Callable[[np.ndarray], float],
    bounds: Sequence[tuple[float, float]] | np.ndarray,
    param_names: Sequence[str] | None = None,
    n_base: int = 256,
    seed: int = 42,
) -> SobolResult:
    """Compute Saltelli / Jansen first-order and total-effect Sobol sensitivity indices.

    Uses quasi-random Sobol low-discrepancy sequences for fast convergence.
    """
    b_arr = np.asarray(bounds, dtype=np.float64)
    d = b_arr.shape[0]
    lo, hi = b_arr[:, 0], b_arr[:, 1]
    names = tuple(param_names) if param_names is not None else tuple(f"x{i}" for i in range(d))

    # Draw 2*d quasi-random uniform columns and split into A (N, d) and B (N, d)
    n = int(n_base)
    sampler = Sobol(d=2 * d, scramble=True, seed=seed)
    u = sampler.random(n=n)
    A = lo[None, :] + u[:, :d] * (hi - lo)[None, :]
    B = lo[None, :] + u[:, d:] * (hi - lo)[None, :]

    y_A = np.array([float(func(x)) for x in A], dtype=np.float64)
    y_B = np.array([float(func(x)) for x in B], dtype=np.float64)

    var_y = float(np.var(np.concatenate([y_A, y_B]), ddof=1))
    if var_y < 1e-18:
        return SobolResult(
            param_names=names,
            first_order=np.zeros(d, dtype=np.float64),
            total_order=np.zeros(d, dtype=np.float64),
            n_base=n,
            total_evaluations=2 * n,
        )

    s1 = np.zeros(d, dtype=np.float64)
    st = np.zeros(d, dtype=np.float64)
    for i in range(d):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        y_AB_i = np.array([float(func(x)) for x in AB_i], dtype=np.float64)
        # Saltelli (2010) S1 and Jansen (1999) ST estimators
        s1[i] = float(np.mean(y_B * (y_AB_i - y_A))) / var_y
        st[i] = 0.5 * float(np.mean((y_A - y_AB_i) ** 2)) / var_y

    return SobolResult(
        param_names=names,
        first_order=s1,
        total_order=st,
        n_base=n,
        total_evaluations=(d + 2) * n,
    )


@dataclass
class PropagationResult:
    """Monte Carlo parameter uncertainty propagation summary statistics."""

    samples: np.ndarray
    mean: float
    std: float
    p025: float
    p16: float
    p50: float
    p84: float
    p975: float


def propagate_parameter_uncertainty(
    func: Callable[[np.ndarray], float],
    param_means: Sequence[float] | np.ndarray,
    param_stds: Sequence[float] | np.ndarray,
    n_samples: int = 200,
    seed: int = 42,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> PropagationResult:
    """Propagate Gaussian parameter uncertainties through a physical model."""
    means = np.asarray(param_means, dtype=np.float64)
    stds = np.asarray(param_stds, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = means[None, :] + rng.normal(0.0, 1.0, size=(int(n_samples), len(means))) * stds[None, :]
    if bounds is not None:
        b_arr = np.asarray(bounds, dtype=np.float64)
        draws = np.clip(draws, b_arr[:, 0][None, :], b_arr[:, 1][None, :])

    vals = np.array([float(func(x)) for x in draws], dtype=np.float64)
    q = np.percentile(vals, [2.5, 16.0, 50.0, 84.0, 97.5])
    return PropagationResult(
        samples=vals,
        mean=float(np.mean(vals)),
        std=float(np.std(vals, ddof=1)),
        p025=float(q[0]),
        p16=float(q[1]),
        p50=float(q[2]),
        p84=float(q[3]),
        p975=float(q[4]),
    )
