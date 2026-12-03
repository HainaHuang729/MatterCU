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
    *,
    bin_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Redistribute bin mass with a unit-area kernel on a zero-padded energy axis.

    The returned density spans exactly the input bins. Probability scattered beyond
    the window stays outside it. All axis coordinates and the FWHM use the same unit.
    """
    from scipy.special import ndtr
    from mattercu.contracts.rixs_channels import bin_edges_from_centers

    w = np.asarray(omega_grid, float)
    spec = np.asarray(spectrum, float)
    if (w.ndim != 1 or spec.shape[-1:] != w.shape or not np.isfinite(w).all()
            or not len(w) or np.any(np.diff(w) <= 0)):
        raise ValueError("Spectrum needs one bin per increasing, finite energy")
    if fwhm_mev < 0 or not np.isfinite(fwhm_mev):
        raise ValueError("Resolution FWHM must be finite and nonnegative")
    if fwhm_mev == 0:
        return spec.copy()
    edges = bin_edges_from_centers(w) if bin_edges is None else np.asarray(bin_edges, float)
    widths = np.diff(edges)
    if (widths.shape != w.shape or not np.isfinite(edges).all() or
            np.any(w <= edges[:-1]) or np.any(w >= edges[1:])):
        raise ValueError("Resolution bins must enclose their energy centers")

    def cdf(x):
        if kernel == "gaussian":
            return ndtr(x * (np.sqrt(8*np.log(2)) / fwhm_mev))
        if kernel == "lorentzian":
            return 0.5 + np.arctan(x * (2/fwhm_mev)) / np.pi
        raise ValueError(f"Unknown resolution kernel '{kernel}'")

    if np.allclose(widths, widths[0], rtol=1e-10, atol=0) and np.allclose(
            w - edges[:-1], widths[0]/2, rtol=1e-10, atol=0):
        n = len(w)
        offsets = (np.arange(2*n) - n + 0.5) * widths[0]
        weights = np.diff(cdf(offsets))
        return np.apply_along_axis(
            lambda row: np.convolve(row, weights, mode="full")[n-1:2*n-1], -1, spec)
    mass = spec * widths
    result = np.empty_like(spec)
    for first in range(0, len(w), 256):
        stop = min(first+256, len(w))
        weights = np.diff(cdf(edges[first:stop+1, None] - w), axis=0)
        result[..., first:stop] = mass @ weights.T / widths[first:stop]
    return result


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
