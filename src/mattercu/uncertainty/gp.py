"""Gaussian Process surrogate modeling and Bayesian optimization (pure NumPy/SciPy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats.qmc import LatinHypercube


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


class GaussianProcessSurrogate:
    """Gaussian Process surrogate with ARD Matérn-5/2 or RBF kernel and Cholesky LML optimization."""

    def __init__(
        self,
        kernel: str = "matern52",
        noise_variance: float = 1e-6,
        normalize_y: bool = True,
    ) -> None:
        if kernel not in ("matern52", "rbf"):
            raise ValueError(f"Unsupported kernel '{kernel}'. Expected 'matern52' or 'rbf'.")
        self.kernel = kernel
        self.noise_variance = float(noise_variance)
        self.normalize_y = bool(normalize_y)

        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._x_min: np.ndarray | None = None
        self._x_scale: np.ndarray | None = None
        self.signal_variance: float = 1.0
        self.lengthscales: np.ndarray | None = None
        self.noise_fit: float = float(noise_variance)
        self._L_fac: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None

    def _scale_x(self, X: np.ndarray) -> np.ndarray:
        x_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        assert self._x_min is not None and self._x_scale is not None
        return (x_arr - self._x_min[None, :]) / self._x_scale[None, :]

    def _kernel_matrix(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        signal_var: float,
        lengthscales: np.ndarray,
    ) -> np.ndarray:
        diff = (X1[:, None, :] - X2[None, :, :]) / lengthscales[None, None, :]
        r2 = np.sum(diff ** 2, axis=-1)
        if self.kernel == "rbf":
            return signal_var * np.exp(-0.5 * r2)
        # Matérn 5/2
        r = np.sqrt(np.maximum(r2, 0.0))
        s5r = np.sqrt(5.0) * r
        return signal_var * (1.0 + s5r + (5.0 / 3.0) * r2) * np.exp(-s5r)

    def _nlml(self, log_theta: np.ndarray, X_s: np.ndarray, y_norm: np.ndarray) -> float:
        d = X_s.shape[1]
        signal_var = float(np.exp(log_theta[0]))
        lengthscales = np.exp(log_theta[1 : 1 + d])
        noise_var = max(float(np.exp(log_theta[-1])), 1e-10)
        K = self._kernel_matrix(X_s, X_s, signal_var, lengthscales)
        K[np.diag_indices_from(K)] += noise_var + 1e-9
        try:
            c, lower = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = cho_solve((c, lower), y_norm)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
        n = len(y_norm)
        return 0.5 * float(y_norm @ alpha) + 0.5 * logdet + 0.5 * n * np.log(2.0 * np.pi)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        optimize: bool = True,
        n_restarts: int = 3,
        seed: int = 42,
    ) -> GaussianProcessSurrogate:
        """Fit GP hyperparameters by maximizing log marginal likelihood."""
        x_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X rows ({x_arr.shape[0]}) != y length ({y_arr.shape[0]})")

        self.X_train = x_arr.copy()
        self.y_train = y_arr.copy()
        self._x_min = np.min(x_arr, axis=0)
        span = np.max(x_arr, axis=0) - self._x_min
        self._x_scale = np.where(span > 1e-12, span, 1.0)
        X_s = self._scale_x(x_arr)

        if self.normalize_y:
            self._y_mean = float(np.mean(y_arr))
            std = float(np.std(y_arr))
            self._y_std = std if std > 1e-12 else 1.0
        else:
            self._y_mean = 0.0
            self._y_std = 1.0
        y_norm = (y_arr - self._y_mean) / self._y_std

        d = X_s.shape[1]
        best_theta = np.concatenate([[0.0], np.full(d, -0.5), [np.log(max(self.noise_variance, 1e-8))]])
        if optimize and len(y_arr) >= d + 2:
            rng = np.random.default_rng(seed)
            bounds = [(-6.0, 6.0)] + [(-4.0, 4.0)] * d + [(np.log(1e-9), np.log(1.0))]
            best_val = np.inf
            starts = [best_theta]
            for _ in range(max(n_restarts - 1, 0)):
                starts.append(
                    np.concatenate(
                        [
                            [rng.uniform(-1.0, 1.0)],
                            rng.uniform(-2.0, 1.5, size=d),
                            [rng.uniform(np.log(1e-7), np.log(1e-2))],
                        ]
                    )
                )
            for theta0 in starts:
                res = minimize(
                    self._nlml,
                    x0=np.clip(theta0, [b[0] for b in bounds], [b[1] for b in bounds]),
                    args=(X_s, y_norm),
                    method="L-BFGS-B",
                    bounds=bounds,
                )
                if res.fun < best_val:
                    best_val = float(res.fun)
                    best_theta = res.x.copy()

        self.signal_variance = float(np.exp(best_theta[0]))
        self.lengthscales = np.exp(best_theta[1 : 1 + d])
        self.noise_fit = max(float(np.exp(best_theta[-1])), 1e-10)

        K = self._kernel_matrix(X_s, X_s, self.signal_variance, self.lengthscales)
        K[np.diag_indices_from(K)] += self.noise_fit + 1e-9
        self._L_fac = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._L_fac, y_norm)
        return self

    def predict(self, X_test: np.ndarray, return_std: bool = True) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict posterior mean (and optional standard deviation) at `X_test`."""
        if self.X_train is None or self.lengthscales is None or self._L_fac is None or self._alpha is None:
            raise RuntimeError("GaussianProcessSurrogate must be fitted before calling predict().")

        X_tr_s = self._scale_x(self.X_train)
        X_te_s = self._scale_x(X_test)
        K_s = self._kernel_matrix(X_te_s, X_tr_s, self.signal_variance, self.lengthscales)
        mean_norm = K_s @ self._alpha
        mean = self._y_mean + self._y_std * mean_norm
        if not return_std:
            return mean

        v = cho_solve(self._L_fac, K_s.T)
        var_norm = np.maximum(self.signal_variance - np.sum(K_s * v.T, axis=1), 0.0)
        std = self._y_std * np.sqrt(var_norm + 1e-12)
        return mean, std

    def expected_improvement(
        self,
        X_cand: np.ndarray,
        y_best: float,
        minimize: bool = True,
        xi: float = 0.01,
    ) -> np.ndarray:
        """Compute Expected Improvement (EI) acquisition value across candidate points."""
        mu, sigma = self.predict(X_cand, return_std=True)
        imp = (y_best - mu - xi) if minimize else (mu - y_best - xi)
        z = np.where(sigma > 1e-12, imp / sigma, 0.0)
        ei = np.where(sigma > 1e-12, imp * _normal_cdf(z) + sigma * _normal_pdf(z), np.maximum(imp, 0.0))
        return np.maximum(ei, 0.0)

    def upper_confidence_bound(
        self,
        X_cand: np.ndarray,
        minimize: bool = True,
        kappa: float = 2.0,
    ) -> np.ndarray:
        """Compute LCB/UCB acquisition score (larger is better)."""
        mu, sigma = self.predict(X_cand, return_std=True)
        return (-mu + float(kappa) * sigma) if minimize else (mu + float(kappa) * sigma)


@dataclass
class BayesianOptimizationResult:
    """Output of a sequential GP-based Bayesian optimization loop."""

    best_x: np.ndarray
    best_y: float
    X_history: np.ndarray
    y_history: np.ndarray
    surrogate: GaussianProcessSurrogate
    param_names: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


class BayesianOptimizer:
    """Sequential black-box Bayesian Optimizer using `GaussianProcessSurrogate`."""

    def __init__(
        self,
        func: Callable[[np.ndarray], float],
        bounds: Sequence[tuple[float, float]] | np.ndarray,
        param_names: Sequence[str] | None = None,
        minimize: bool = True,
        acquisition: str = "ei",
        kernel: str = "matern52",
        seed: int = 42,
    ) -> None:
        self.func = func
        self.bounds = np.asarray(bounds, dtype=np.float64)
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError(f"bounds must have shape (d, 2), got {self.bounds.shape}")
        self.dim = self.bounds.shape[0]
        self.param_names = (
            tuple(param_names) if param_names is not None else tuple(f"x{i}" for i in range(self.dim))
        )
        self.minimize = bool(minimize)
        self.acquisition = acquisition
        self.kernel = kernel
        self.seed = int(seed)

    def run(
        self,
        n_init: int = 6,
        n_iter: int = 15,
        n_candidates: int = 256,
    ) -> BayesianOptimizationResult:
        """Evaluate `n_init` LHS samples followed by `n_iter` adaptive GP-acquisition queries."""
        rng = np.random.default_rng(self.seed)
        lo = self.bounds[:, 0]
        hi = self.bounds[:, 1]
        lhs = LatinHypercube(d=self.dim, seed=self.seed).random(n=max(int(n_init), 2))
        X_hist = [lo + row * (hi - lo) for row in lhs]
        y_hist = [float(self.func(x)) for x in X_hist]

        gp = GaussianProcessSurrogate(kernel=self.kernel, normalize_y=True)
        for _step in range(int(n_iter)):
            X_arr = np.vstack(X_hist)
            y_arr = np.asarray(y_hist, dtype=np.float64)
            gp.fit(X_arr, y_arr, optimize=True, n_restarts=2, seed=self.seed + _step)
            y_best = float(np.min(y_arr) if self.minimize else np.max(y_arr))

            cand = lo[None, :] + rng.random((int(n_candidates), self.dim)) * (hi - lo)[None, :]
            if self.acquisition == "ei":
                acq = gp.expected_improvement(cand, y_best=y_best, minimize=self.minimize)
            elif self.acquisition == "ucb":
                acq = gp.upper_confidence_bound(cand, minimize=self.minimize)
            else:
                raise ValueError(f"Unknown acquisition '{self.acquisition}'. Expected 'ei' or 'ucb'.")

            x_next = cand[int(np.argmax(acq))]
            # Polish best acquisition candidate locally with L-BFGS-B
            def neg_acq(x):
                return -(
                    float(gp.expected_improvement(x[None, :], y_best=y_best, minimize=self.minimize)[0])
                    if self.acquisition == "ei"
                    else float(gp.upper_confidence_bound(x[None, :], minimize=self.minimize)[0])
                )
            opt = minimize(neg_acq, x0=x_next, method="L-BFGS-B", bounds=[tuple(b) for b in self.bounds])
            if opt.success:
                x_next = np.clip(opt.x, lo, hi)
            X_hist.append(x_next)
            y_hist.append(float(self.func(x_next)))

        X_final = np.vstack(X_hist)
        y_final = np.asarray(y_hist, dtype=np.float64)
        gp.fit(X_final, y_final, optimize=True, n_restarts=2, seed=self.seed + 99)
        best_idx = int(np.argmin(y_final) if self.minimize else np.argmax(y_final))
        return BayesianOptimizationResult(
            best_x=X_final[best_idx].copy(),
            best_y=float(y_final[best_idx]),
            X_history=X_final,
            y_history=y_final,
            surrogate=gp,
            param_names=self.param_names,
            metadata={"acquisition": self.acquisition, "kernel": self.kernel, "minimize": self.minimize},
        )
