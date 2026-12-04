"""Least-squares discretization of a continuous Anderson hybridization."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class BathParameters:
    energies_ev: np.ndarray
    hybridizations_ev: np.ndarray  # (orbital, bath site)
    residual_ev: float  # frequency-weighted RMS, Frobenius norm per frequency

    def __post_init__(self):
        if np.iscomplexobj(self.energies_ev):
            raise ValueError("Fitted bath energies must be real")
        e = np.array(self.energies_ev, dtype=float, copy=True)
        v = np.array(self.hybridizations_ev, copy=True)
        if (
            e.ndim != 1
            or v.ndim != 2
            or v.shape[1] != len(e)
            or not np.all(np.isfinite(e))
            or not np.all(np.isfinite(v))
            or not (np.isfinite(self.residual_ev) and self.residual_ev >= 0)
        ):
            raise ValueError("Invalid bath energies, hybridizations, or fit residual")
        e.setflags(write=False)
        v.setflags(write=False)
        object.__setattr__(self, "energies_ev", e)
        object.__setattr__(self, "hybridizations_ev", v)


def _scalar_fit(target, z, weights, n_bath, scale, width, initial):
    symmetric = np.max(np.abs(target.real)) < 1e-12
    if initial is None:
        energy = np.linspace(-0.8, 0.8, n_bath) * width if n_bath > 1 else np.zeros(1)
        strength = np.full(n_bath, scale / n_bath)
    else:
        order = np.argsort(initial.energies_ev)
        energy = initial.energies_ev[order]
        strength = abs(initial.hybridizations_ev[0, order]) ** 2
    if symmetric:
        pairs = n_bath // 2
        energy = (energy[n_bath - pairs :] - energy[:pairs][::-1]) / 2
        strength = (strength + strength[::-1])[pairs:] / 2
    n_energy = len(energy)

    def poles(x):
        e, s = x[:n_energy], x[n_energy:]
        if symmetric:
            e = np.r_[-e[::-1], np.zeros(n_bath % 2), e]
            s = np.r_[s[-pairs:][::-1], s] if pairs else s
        return e, s

    def residual(x):
        e, s = poles(x)
        diff = weights * (np.sum(s / (z[:, None] - e), axis=1) - target)
        return np.r_[diff.real, diff.imag]

    def jac(x):
        e, s = poles(x)
        ds = 1 / (z[:, None] - e)
        de = s * ds**2
        if symmetric:
            de = de[:, n_bath - pairs :] - de[:, :pairs][:, ::-1]
            ds = ds[:, pairs:].copy()
            if pairs:
                ds[:, -pairs:] += 1 / (z[:, None] - e[:pairs][::-1])
        j = weights[:, None] * np.column_stack((de, ds))
        return np.vstack((j.real, j.imag))

    lower = np.r_[np.full(n_energy, 0.0 if symmetric else -np.inf), np.zeros(len(strength))]
    fit = least_squares(
        residual,
        np.r_[energy, strength],
        jac=jac,
        bounds=(lower, np.inf),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-13,
        max_nfev=300,
    )
    e, s = poles(fit.x)
    return e, np.sqrt(s)[None, :]


def _matrix_fit(target, z, weights, n_bath, width, initial):
    m = target.shape[-1]
    if initial is None or not np.any(initial.hybridizations_ev):
        moment = z[-1] * target[-1]
        values, rotation = np.linalg.eigh((moment + moment.conj().T) / 2)
        channel = np.arange(n_bath) % m
        counts = np.bincount(channel, minlength=m)
        v = rotation[:, channel] * np.sqrt(np.maximum(values[channel], 1e-12) / counts[channel])
        e = width * np.linspace(-0.7, 0.7, n_bath)
    else:
        e, v = initial.energies_ev, initial.hybridizations_ev

    def unpack(x):
        a, b = np.split(x[n_bath:], 2)
        return x[:n_bath], (a + 1j * b).reshape(m, n_bath)

    def residual(x):
        e, v = unpack(x)
        delta = np.einsum("ak,nk,bk->nab", v, 1 / (z[:, None] - e), v.conj())
        diff = (weights[:, None, None] * (delta - target)).ravel()
        return np.r_[diff.real, diff.imag]

    fit = least_squares(
        residual, np.r_[e, v.real.ravel(), v.imag.ravel()], ftol=1e-11, xtol=1e-11, gtol=1e-12, max_nfev=300
    )
    return unpack(fit.x)


def fit_bath_parameters(
    target_G0_inv_or_Delta,
    omega_n_ev,
    n_bath=3,
    *,
    target_kind="delta",
    eps_d_ev=0.0,
    mu_ev=0.0,
    initial: BathParameters | None = None,
) -> BathParameters:
    """Fit Delta = sum_k V[:,k] V[:,k]†/(iw-e[k]) with residual weights 1/(n+1).

    For target_kind='weiss_inverse' first subtract G0 inverse from
    (iw+mu)I-H_imp. Bath pole energies are relative to the chemical potential.
    """
    w = np.asarray(omega_n_ev, dtype=float)
    target = np.asarray(target_G0_inv_or_Delta, dtype=complex)
    if target.ndim == 1:
        target = target[:, None, None]
    if (
        w.ndim != 1
        or not len(w)
        or not np.all(np.isfinite(w))
        or np.any(w <= 0)
        or np.any(np.diff(w) <= 0)
        or target.ndim != 3
        or target.shape[0] != len(w)
        or target.shape[1] != target.shape[2]
        or not np.all(np.isfinite(target))
    ):
        raise ValueError("Fit a finite square matrix on an increasing positive frequency grid")
    if not isinstance(n_bath, (int, np.integer)) or n_bath < 0:
        raise ValueError("n_bath must be a nonnegative integer")
    m = target.shape[1]
    z = 1j * w
    if target_kind == "weiss_inverse":
        h = np.asarray(eps_d_ev)
        if h.ndim <= 1:
            h = h * np.eye(m)
        if h.shape != (m, m):
            raise ValueError("eps_d_ev must match the Weiss field")
        target = (z + mu_ev)[:, None, None] * np.eye(m) - h - target
    elif target_kind != "delta":
        raise ValueError("target_kind must be 'delta' or 'weiss_inverse'")
    if initial is not None and (
        initial.energies_ev.shape != (n_bath,) or initial.hybridizations_ev.shape != (m, n_bath)
    ):
        raise ValueError("Initial bath dimensions disagree with the fit")
    weights = 1 / np.arange(1, len(w) + 1)
    scale = max(1e-12, float(-w[-1] * target[-1].trace().imag / m))
    width = max(w[0], 2 * np.sqrt(scale))
    if n_bath == 0 or not np.any(target):
        e, v = np.zeros(n_bath), np.zeros((m, n_bath))
    elif m == 1:
        e, v = _scalar_fit(target[:, 0, 0], z, weights, n_bath, scale, width, initial)
    else:
        e, v = _matrix_fit(target, z, weights, n_bath, width, initial)
    order = np.argsort(e)
    delta = np.einsum("ak,nk,bk->nab", v, 1 / (z[:, None] - e), v.conj())
    residual = np.linalg.norm(weights[:, None, None] * (delta - target)) / np.linalg.norm(weights)
    return BathParameters(e[order], v[:, order], float(residual))
