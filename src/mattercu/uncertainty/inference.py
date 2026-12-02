"""Bayesian MCMC parameter inference (Affine-Invariant Ensemble) & Simulation-Based Inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


def compute_split_rhat(chains: np.ndarray) -> np.ndarray:
    """Compute split-chain Gelman-Rubin R-hat diagnostic for chains `(n_chains, n_steps, n_dim)`."""
    n_c, n_s, n_d = chains.shape
    half = n_s // 2
    if half < 4 or n_c < 2:
        return np.ones(n_d, dtype=np.float64)
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)  # (2*n_c, half, n_d)
    m = split.shape[0]
    n = float(half)
    chain_means = np.mean(split, axis=1)  # (m, n_d)
    grand_mean = np.mean(chain_means, axis=0)
    B = (n / float(m - 1)) * np.sum((chain_means - grand_mean[None, :]) ** 2, axis=0)
    W = np.mean(np.var(split, axis=1, ddof=1), axis=0)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return np.sqrt(np.where(W > 1e-18, var_hat / W, 1.0))


@dataclass
class MCMCResult:
    """Output container for Goodman-Weare affine-invariant ensemble MCMC."""

    samples: np.ndarray         # (N_post, d) flattened post-burn-in samples
    chains: np.ndarray          # (n_walkers, n_keep, d)
    log_prob: np.ndarray        # (n_walkers, n_keep)
    param_names: tuple[str, ...]
    acceptance_rate: float
    r_hat: np.ndarray           # (d,)
    posterior_mean: np.ndarray  # (d,)
    posterior_std: np.ndarray   # (d,)
    credible_68: np.ndarray     # (d, 2)
    credible_95: np.ndarray     # (d, 2)


class AffineInvariantMCMC:
    """Goodman-Weare stretch-move ensemble MCMC sampler."""

    def __init__(
        self,
        log_prob_fn: Callable[[np.ndarray], float],
        n_dim: int,
        n_walkers: int | None = None,
        a: float = 2.0,
        seed: int = 42,
    ) -> None:
        self.log_prob_fn = log_prob_fn
        self.n_dim = int(n_dim)
        self.n_walkers = int(n_walkers) if n_walkers is not None else max(2 * self.n_dim + 4, 16)
        if self.n_walkers % 2 != 0:
            self.n_walkers += 1
        if self.n_walkers < 2 * self.n_dim:
            raise ValueError(f"n_walkers ({self.n_walkers}) must be >= 2 * n_dim ({2 * self.n_dim}).")
        self.a = float(a)
        self.seed = int(seed)

    def _draw_z(self, rng: np.random.Generator, size: int) -> np.ndarray:
        u = rng.random(size)
        return ((self.a - 1.0) * u + 1.0) ** 2 / self.a

    def run(
        self,
        initial_state: np.ndarray,
        n_steps: int = 400,
        burn_in: int = 150,
        param_names: Sequence[str] | None = None,
    ) -> MCMCResult:
        """Run `n_steps` Goodman-Weare updates and discard `burn_in` steps."""
        state = np.asarray(initial_state, dtype=np.float64).copy()
        if state.shape != (self.n_walkers, self.n_dim):
            raise ValueError(
                f"Expected initial_state shape ({self.n_walkers}, {self.n_dim}), got {state.shape}"
            )
        lp = np.array([float(self.log_prob_fn(w)) for w in state], dtype=np.float64)
        rng = np.random.default_rng(self.seed)

        chain = np.zeros((self.n_walkers, int(n_steps), self.n_dim), dtype=np.float64)
        chain_lp = np.zeros((self.n_walkers, int(n_steps)), dtype=np.float64)
        half = self.n_walkers // 2
        n_accept = 0
        n_total = 0

        for step in range(int(n_steps)):
            for grp_idx, comp_idx in ((np.arange(0, half), np.arange(half, self.n_walkers)),
                                      (np.arange(half, self.n_walkers), np.arange(0, half))):
                partners = rng.choice(comp_idx, size=half, replace=True)
                z = self._draw_z(rng, half)
                props = state[partners] + z[:, None] * (state[grp_idx] - state[partners])
                log_z = (self.n_dim - 1.0) * np.log(z)
                for k, wi in enumerate(grp_idx):
                    n_total += 1
                    lp_prop = float(self.log_prob_fn(props[k]))
                    if not np.isfinite(lp_prop):
                        continue
                    log_acc = log_z[k] + lp_prop - lp[wi]
                    if log_acc >= 0.0 or np.log(rng.random()) < log_acc:
                        state[wi] = props[k]
                        lp[wi] = lp_prop
                        n_accept += 1
            chain[:, step, :] = state
            chain_lp[:, step] = lp

        bi = min(max(int(burn_in), 0), int(n_steps) - 4)
        kept = chain[:, bi:, :]
        kept_lp = chain_lp[:, bi:]
        samples = kept.reshape(-1, self.n_dim)
        names = tuple(param_names) if param_names is not None else tuple(f"p{i}" for i in range(self.n_dim))

        return MCMCResult(
            samples=samples,
            chains=kept,
            log_prob=kept_lp,
            param_names=names,
            acceptance_rate=float(n_accept) / float(max(n_total, 1)),
            r_hat=compute_split_rhat(kept),
            posterior_mean=np.mean(samples, axis=0),
            posterior_std=np.std(samples, axis=0, ddof=1),
            credible_68=np.percentile(samples, [16.0, 84.0], axis=0).T,
            credible_95=np.percentile(samples, [2.5, 97.5], axis=0).T,
        )


def infer_hamiltonian_parameters(
    forward_model: Callable[[np.ndarray], np.ndarray],
    y_obs: np.ndarray,
    y_sigma: np.ndarray | float,
    bounds: Sequence[tuple[float, float]] | np.ndarray,
    param_names: Sequence[str] | None = None,
    n_walkers: int | None = None,
    n_steps: int = 350,
    burn_in: int = 120,
    seed: int = 42,
) -> MCMCResult:
    """Infer Hamiltonian parameters from experimental spectra/observables with Gaussian likelihood."""
    b_arr = np.asarray(bounds, dtype=np.float64)
    n_dim = b_arr.shape[0]
    y_arr = np.asarray(y_obs, dtype=np.float64).ravel()
    sig_arr = np.broadcast_to(np.asarray(y_sigma, dtype=np.float64), y_arr.shape)
    lo, hi = b_arr[:, 0], b_arr[:, 1]

    def log_prob(theta: np.ndarray) -> float:
        if np.any(theta < lo) or np.any(theta > hi):
            return -np.inf
        pred = np.asarray(forward_model(theta), dtype=np.float64).ravel()
        resid = (pred - y_arr) / sig_arr
        return -0.5 * float(np.sum(resid ** 2))

    nw = int(n_walkers) if n_walkers is not None else max(2 * n_dim + 8, 20)
    rng = np.random.default_rng(seed)
    center = 0.5 * (lo + hi)
    spread = 0.25 * (hi - lo)
    init = np.clip(center[None, :] + rng.normal(0.0, 1.0, size=(nw, n_dim)) * spread[None, :], lo + 1e-6, hi - 1e-6)
    sampler = AffineInvariantMCMC(log_prob, n_dim=n_dim, n_walkers=nw, seed=seed)
    return sampler.run(init, n_steps=n_steps, burn_in=burn_in, param_names=param_names)


@dataclass
class SBIResult:
    """Output of likelihood-free Simulation-Based Inference (ABC + local-linear adjustment)."""

    accepted_params: np.ndarray
    adjusted_params: np.ndarray
    distances: np.ndarray
    epsilon: float
    param_names: tuple[str, ...]
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    credible_68: np.ndarray


class SimulationBasedInference:
    """Likelihood-free rejection Approximate Bayesian Computation with Beaumont regression adjustment."""

    def __init__(
        self,
        simulator_summary: Callable[[np.ndarray], np.ndarray],
        bounds: Sequence[tuple[float, float]] | np.ndarray,
        param_names: Sequence[str] | None = None,
    ) -> None:
        self.simulator_summary = simulator_summary
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.dim = self.bounds.shape[0]
        self.param_names = (
            tuple(param_names) if param_names is not None else tuple(f"p{i}" for i in range(self.dim))
        )

    def run(
        self,
        obs_summary: np.ndarray,
        n_simulations: int = 800,
        accept_fraction: float = 0.1,
        seed: int = 42,
    ) -> SBIResult:
        """Simulate prior draws, retain closest `accept_fraction`, and apply local-linear adjustment."""
        obs = np.asarray(obs_summary, dtype=np.float64).ravel()
        rng = np.random.default_rng(seed)
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        thetas = lo[None, :] + rng.random((int(n_simulations), self.dim)) * (hi - lo)[None, :]
        summaries = np.vstack([np.asarray(self.simulator_summary(th), dtype=np.float64).ravel() for th in thetas])

        s_std = np.std(summaries, axis=0)
        s_scale = np.where(s_std > 1e-12, s_std, 1.0)
        dists = np.linalg.norm((summaries - obs[None, :]) / s_scale[None, :], axis=1)

        n_acc = max(int(round(float(accept_fraction) * n_simulations)), self.dim + 4)
        order = np.argsort(dists)[:n_acc]
        acc_theta = thetas[order]
        acc_sum = summaries[order]
        acc_dist = dists[order]
        eps = float(acc_dist[-1])

        # Epanechnikov weights + weighted ridge local-linear adjustment (Beaumont et al. 2002)
        u = np.minimum(acc_dist / max(eps, 1e-12), 1.0)
        w = np.maximum(0.75 * (1.0 - u ** 2), 1e-4)
        X = np.column_stack([np.ones(n_acc), (acc_sum - obs[None, :]) / s_scale[None, :]])
        W_sqrt = np.sqrt(w)[:, None]
        Xw = X * W_sqrt
        Yw = acc_theta * W_sqrt
        reg = 1e-6 * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ Yw)  # (1 + n_sum, d)
        residuals = acc_theta - X @ beta
        adjusted = np.clip(beta[0][None, :] + residuals, lo[None, :], hi[None, :])

        return SBIResult(
            accepted_params=acc_theta,
            adjusted_params=adjusted,
            distances=acc_dist,
            epsilon=eps,
            param_names=self.param_names,
            posterior_mean=np.mean(adjusted, axis=0),
            posterior_std=np.std(adjusted, axis=0, ddof=1),
            credible_68=np.percentile(adjusted, [16.0, 84.0], axis=0).T,
        )
