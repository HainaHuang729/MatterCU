"""Neutron scattering and RIXS cross-section observables."""

from __future__ import annotations

import warnings
import numpy as np

# International Tables for Crystallography Vol. C <j0(s)> coefficients:
# f(s) = A*exp(-a*s^2) + B*exp(-b*s^2) + C*exp(-c*s^2) + D, where s = Q / (4 * pi) [A^-1]
_FORM_FACTOR_J0: dict[str, tuple[float, float, float, float, float, float, float]] = {
    "Cu2+": (0.0232, 34.9686, 0.4023, 11.5640, 0.5882, 3.8428, -0.0137),
    "Ni2+": (0.0163, 35.8826, 0.3916, 13.2233, 0.6052, 4.3388, -0.0133),
    "Ni3+": (0.0114, 34.5570, 0.3698, 12.6900, 0.6305, 4.1000, -0.0117),
    # Ni1+ (3d9 configuration, approximated via Cu2+/Ni2+ radial 3d9-like ITC expansion)
    "Ni1+": (0.0232, 34.9686, 0.4023, 11.5640, 0.5882, 3.8428, -0.0137),
    "Fe3+": (0.3972, 13.2442, 0.6295, 4.9034, -0.0314, 0.3496, 0.0044),
    "Eu2+": (0.0480, 24.4960, 0.4408, 9.7540, 0.5313, 3.1280, -0.0201),
}


def magnetic_form_factor(Q_inv_ang: np.ndarray, ion: str | None = None) -> np.ndarray:
    """Dipole magnetic form factor f(Q) = <j0(Q / 4pi)> from ITC Vol. C."""
    q_arr = np.asarray(Q_inv_ang, dtype=np.float64)
    if ion is None or ion.lower() == "none":
        return np.ones_like(q_arr, dtype=np.float64)
    if ion not in _FORM_FACTOR_J0:
        raise ValueError(
            f"Unknown ion '{ion}' for magnetic form factor. Available: {list(_FORM_FACTOR_J0)} or 'none'."
        )
    A, a, B, b, C, c, D = _FORM_FACTOR_J0[ion]
    s_sq = (q_arr / (4.0 * np.pi)) ** 2
    return A * np.exp(-a * s_sq) + B * np.exp(-b * s_sq) + C * np.exp(-c * s_sq) + D


def ins_intensity(
    s_alpha_beta: np.ndarray,
    q_rlu: np.ndarray,
    reciprocal_lattice: np.ndarray,
    ion: str | None = None,
) -> np.ndarray:
    """Compute unpolarized inelastic neutron scattering intensity:

        I(Q, w) = |f(Q)|^2 * sum_{a,b} (delta_{ab} - Qhat_a Qhat_b) S^{ab}(Q, w)

    Supports `s_alpha_beta` of shape `(Nq, ..., 3, 3)`.
    """
    s_arr = np.asarray(s_alpha_beta)
    q_arr = np.asarray(q_rlu, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    Q_cart = q_arr @ np.asarray(reciprocal_lattice, dtype=np.float64)
    Q_norm = np.linalg.norm(Q_cart, axis=-1)

    Q_hat = np.zeros_like(Q_cart)
    nonzero = Q_norm > 1e-12
    Q_hat[nonzero] = Q_cart[nonzero] / Q_norm[nonzero, None]

    # Polarization projector P_{ab} = delta_{ab} - Qhat_a Qhat_b
    eye = np.eye(3, dtype=np.float64)[None, :, :]
    proj = eye - np.einsum("qi,qj->qij", Q_hat, Q_hat)
    # At Q = 0, average isotropic factor is 2/3
    proj[~nonzero] = (2.0 / 3.0) * np.eye(3, dtype=np.float64)

    f_q = magnetic_form_factor(Q_norm, ion=ion)
    f_sq = f_q ** 2

    if s_arr.ndim == 3:  # (Nq, 3, 3)
        pol_s = np.real(np.einsum("qij,qij->q", proj, s_arr))
        return f_sq * pol_s
    if s_arr.ndim == 4:  # (Nq, N_extra, 3, 3)
        pol_s = np.real(np.einsum("qij,qnij->qn", proj, s_arr))
        return f_sq[:, None] * pol_s
    raise ValueError(f"s_alpha_beta must have shape (Nq, 3, 3) or (Nq, N_extra, 3, 3), got {s_arr.shape}")


def convolve_resolution(
    omega_grid: np.ndarray,
    spectrum: np.ndarray,
    fwhm_mev: float,
    kernel: str = "gaussian",
) -> np.ndarray:
    """Convolve `spectrum` along the last (energy) axis with an area-normalized resolution kernel."""
    w = np.asarray(omega_grid, dtype=np.float64)
    spec = np.asarray(spectrum, dtype=np.float64)
    if fwhm_mev <= 0.0:
        return spec.copy()

    # Build discrete normalized kernel on symmetric energy offsets
    dw = float(np.mean(np.diff(w)))
    half_width = max(5.0 * fwhm_mev, 10.0 * dw)
    n_half = int(np.ceil(half_width / dw))
    offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * dw

    if kernel == "gaussian":
        sigma = fwhm_mev / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        kern = np.exp(-0.5 * (offsets / sigma) ** 2)
    elif kernel == "lorentzian":
        gamma = 0.5 * fwhm_mev
        kern = 1.0 / (offsets ** 2 + gamma ** 2)
    else:
        raise ValueError(f"Unknown resolution kernel '{kernel}'")
    kern /= np.sum(kern)

    out = np.apply_along_axis(lambda row: np.convolve(row, kern, mode="same"), axis=-1, arr=spec)
    return out


def rixs_sqw_approximation(
    s_alpha_beta: np.ndarray,
    polarization_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Fast-collision dynamical structure factor approximation for magnetic RIXS.

    WARNING: This returns a polarization-weighted spin dynamical structure factor
    (fast-collision limit). Full resonant Kramers-Heisenberg RIXS cross-sections
    including core-hole lifetime and multiplet matrix elements require EDRIXS
    integration (scheduled for Phase 3).
    """
    warnings.warn(
        "rixs_sqw_approximation uses the fast-collision S(q, w) limit; "
        "full Kramers-Heisenberg RIXS cross-sections require Phase 3 EDRIXS integration.",
        UserWarning,
        stacklevel=2,
    )
    w = np.asarray(polarization_weights, dtype=np.float64)
    s_arr = np.asarray(s_alpha_beta)
    diag = np.real(np.diagonal(s_arr, axis1=-2, axis2=-1))
    return np.sum(diag * w[tuple([None] * (diag.ndim - 1) + [slice(None)])], axis=-1)
