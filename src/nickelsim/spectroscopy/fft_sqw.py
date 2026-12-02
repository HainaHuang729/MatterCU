"""FFT static and dynamical structure factor computation with exact Parseval normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nickelsim.constants import HBAR_MEV_PS
from nickelsim.structure.crystal import Material


@dataclass
class DynamicalStructureFactorResult:
    """Result of FFT dynamical structure factor S^{ab}(q, omega)."""

    q_rlu: np.ndarray                # (Nq, 3)
    energies_mev: np.ndarray         # (N_omega,) positive/symmetric energy axis
    s_alpha_beta: np.ndarray         # (Nq, N_omega, 3, 3) complex
    s_trace: np.ndarray              # (Nq, N_omega) real trace
    delta_e_mev: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _window_weights(n_t: int, window: str) -> np.ndarray:
    """Return L2-normalized window w[n] satisfying sum(w^2) == n_t."""
    if window == "boxcar" or window is None:
        return np.ones(n_t, dtype=np.float64)
    if window == "hann":
        w = np.hanning(n_t)
    elif window == "hamming":
        w = np.hamming(n_t)
    else:
        raise ValueError(f"Unknown temporal window '{window}'")
    norm = np.sqrt(n_t / np.sum(w ** 2))
    return w * norm


def compute_spatial_fourier_spins(
    spins: np.ndarray,
    material: Material,
    q_rlu: np.ndarray,
) -> np.ndarray:
    """Compute S(q, ...) = 1/sqrt(N_cell * N_sub) sum_{R, m} e^{-i 2pi q.(R+f_m)} S_{R, m}.

    Supports `spins` of shape `(Lx, Ly, Lz, N_sub, 3)` or `(Nt, Lx, Ly, Lz, N_sub, 3)`.
    Uses O(N log N) 3D FFT when `q_rlu` lies on the discrete supercell grid `(nx/Lx, ny/Ly, nz/Lz)`
    (extended zone shifts `G in Z^3` are handled exactly via the sublattice phase `f_m`).
    """
    arr = np.asarray(spins, dtype=np.float64)
    has_time = arr.ndim == 6
    if not has_time:
        arr = arr[None, ...]
    nt, lx, ly, lz, n_sub, _ = arr.shape
    q_arr = np.asarray(q_rlu, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    nq = q_arr.shape[0]

    frac_mag = material.magnetic_frac_coords()
    if frac_mag.shape[0] != n_sub:
        raise ValueError(f"Expected {n_sub} magnetic sites in material, got {frac_mag.shape[0]}")

    # Check if all q points lie on the integer supercell FFT grid (mod 1)
    q_scaled = q_arr * np.array([lx, ly, lz], dtype=np.float64)[None, :]
    q_int = np.round(q_scaled).astype(int)
    on_grid = bool(np.allclose(q_scaled, q_int, atol=1e-8))

    out = np.zeros((nt, nq, 3), dtype=np.complex128)
    norm_factor = 1.0 / np.sqrt(lx * ly * lz * n_sub)

    if on_grid:
        s_cell_fft = np.fft.fftn(arr, axes=(1, 2, 3))  # (Nt, Lx, Ly, Lz, N_sub, 3)
        ix = np.mod(q_int[:, 0], lx)
        iy = np.mod(q_int[:, 1], ly)
        iz = np.mod(q_int[:, 2], lz)
        # Gather grid points: (Nt, Nq, N_sub, 3)
        s_q_sub = s_cell_fft[:, ix, iy, iz, :, :]
        # Exact sublattice phases e^{-i 2pi q . f_m} using UNWRAPPED q_arr (captures extended zone!)
        phases = np.exp(-1j * 2.0 * np.pi * (q_arr @ frac_mag.T))  # (Nq, N_sub)
        out = norm_factor * np.einsum("qm,tqma->tqa", phases, s_q_sub)
    else:
        # Direct evaluation for arbitrary off-grid wavevectors
        rx = np.arange(lx, dtype=np.float64)[:, None, None]
        ry = np.arange(ly, dtype=np.float64)[None, :, None]
        rz = np.arange(lz, dtype=np.float64)[None, None, :]
        for iq, q in enumerate(q_arr):
            cell_phase = np.exp(-1j * 2.0 * np.pi * (q[0] * rx + q[1] * ry + q[2] * rz))
            sub_phase = np.exp(-1j * 2.0 * np.pi * (frac_mag @ q))
            # (Lx, Ly, Lz, N_sub)
            full_phase = cell_phase[..., None] * sub_phase[None, None, None, :]
            out[:, iq, :] = norm_factor * np.einsum("xyzm,txyzma->ta", full_phase, arr)

    return out if has_time else out[0]


def compute_static_structure_factor(
    spins: np.ndarray,
    material: Material,
    q_rlu: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equal-time static structure factor S^{ab}(q) = <S^a(q) (S^b(q))^*>.

    If `spins` has time axis `(Nt, Lx, Ly, Lz, N_sub, 3)`, averages over time.
    If `q_rlu` is None, returns the full first-BZ grid of shape `(Lx*Ly*Lz, 3)`.
    Returns `(q_rlu, s_ab)` where `s_ab` has shape `(Nq, 3, 3)`.
    """
    arr = np.asarray(spins, dtype=np.float64)
    if arr.ndim == 5:
        arr = arr[None, ...]
    _, lx, ly, lz, _, _ = arr.shape
    if q_rlu is None:
        gx, gy, gz = np.meshgrid(
            np.arange(lx) / lx,
            np.arange(ly) / ly,
            np.arange(lz) / lz,
            indexing="ij",
        )
        q_rlu = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    else:
        q_rlu = np.asarray(q_rlu, dtype=np.float64)
        if q_rlu.ndim == 1:
            q_rlu = q_rlu[None, :]

    sq_t = compute_spatial_fourier_spins(arr, material, q_rlu)  # (Nt, Nq, 3)
    s_ab = np.mean(np.einsum("tqa,tqb->tqab", sq_t, sq_t.conj()), axis=0)
    return q_rlu, s_ab


def compute_dynamical_structure_factor(
    trajectory: np.ndarray,
    dt_samp_ps: float,
    material: Material,
    q_rlu: np.ndarray,
    window: str = "hann",
    positive_only: bool = True,
    subtract_static_mean: bool = True,
) -> DynamicalStructureFactorResult:
    """Compute Parseval-normalized dynamical structure factor S^{ab}(q, omega) via FFT.

    Satisfies the discrete Parseval sum rule:
        sum_{k=0}^{Nt-1} S^{ab}(q, E_k) * dE == S_static^{ab}(q) (exact for boxcar window).
    """
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim != 6:
        raise ValueError(f"trajectory must have shape (Nt, Lx, Ly, Lz, N_sub, 3), got {traj.shape}")
    nt = traj.shape[0]
    q_arr = np.asarray(q_rlu, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]

    sq_t = compute_spatial_fourier_spins(traj, material, q_arr)  # (Nt, Nq, 3)
    if subtract_static_mean:
        sq_t = sq_t - np.mean(sq_t, axis=0, keepdims=True)

    w = _window_weights(nt, window)
    sq_w_t = w[:, None, None] * sq_t

    # Time convention exp(+i omega t): N_t * ifft along axis=0
    sq_omega = nt * np.fft.ifft(sq_w_t, axis=0)  # (Nt, Nq, 3)

    d_omega = 2.0 * np.pi / (nt * dt_samp_ps)
    d_e = HBAR_MEV_PS * d_omega
    # Energies in [0, 2*pi*hbar/dt): k * d_e
    freqs_k = np.arange(nt, dtype=np.float64)
    energies_full = freqs_k * d_e

    # S^{ab}(q, E_k) = dt_samp / (2*pi*hbar*Nt) * S^a(q, w_k) S^{b*}(q, w_k)
    pref = dt_samp_ps / (2.0 * np.pi * HBAR_MEV_PS * nt)
    s_ab_full = pref * np.einsum("kqa,kqb->qkab", sq_omega, sq_omega.conj())

    if positive_only:
        # Keep non-negative frequencies up to Nyquist (0 .. Nt//2)
        n_pos = nt // 2 + 1
        energies = energies_full[:n_pos]
        s_ab = s_ab_full[:, :n_pos, :, :]
    else:
        energies = np.fft.fftshift(np.fft.fftfreq(nt, d=dt_samp_ps) * 2.0 * np.pi * HBAR_MEV_PS)
        s_ab = np.fft.fftshift(s_ab_full, axes=1)

    s_trace = np.real(np.trace(s_ab, axis1=-2, axis2=-1))
    return DynamicalStructureFactorResult(
        q_rlu=q_arr,
        energies_mev=energies,
        s_alpha_beta=s_ab,
        s_trace=s_trace,
        delta_e_mev=float(d_e),
        metadata={
            "solver": "fft_dynamical_structure_factor",
            "window": window,
            "n_t": nt,
            "dt_samp_ps": float(dt_samp_ps),
            "positive_only": positive_only,
            "subtract_static_mean": subtract_static_mean,
        },
    )
