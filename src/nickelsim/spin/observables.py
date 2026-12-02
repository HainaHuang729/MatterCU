"""Spin observables and real-space correlation diagnostics."""

from __future__ import annotations

import numpy as np

from nickelsim.hamiltonian.spin import SpinHamiltonian


def magnetization(spins: np.ndarray) -> np.ndarray:
    """Mean spin vector per magnetic site, shape `(3,)`."""
    return np.mean(spins, axis=(0, 1, 2, 3))


def staggered_magnetization(
    spins: np.ndarray,
    hamiltonian: SpinHamiltonian | None = None,
    sublattice_signs: np.ndarray | None = None,
) -> np.ndarray:
    """Staggered magnetization vector per magnetic site, shape `(3,)`."""
    lx, ly, lz, n_sub, _ = spins.shape
    if sublattice_signs is not None:
        s_arr = np.asarray(sublattice_signs, dtype=np.float64)
    elif hamiltonian is not None and n_sub == 1:
        ix = np.arange(lx)[:, None, None]
        iy = np.arange(ly)[None, :, None]
        iz = np.arange(lz)[None, None, :]
        signs = np.where((ix + iy + iz) % 2 == 0, 1.0, -1.0)
        return np.mean(spins * signs[..., None, None], axis=(0, 1, 2, 3))
    else:
        s_arr = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_sub)], dtype=np.float64)
    return np.mean(spins * s_arr[None, None, None, :, None], axis=(0, 1, 2, 3))


def spin_length_drift(spins: np.ndarray, target_lengths: np.ndarray) -> float:
    """Maximum absolute deviation ||S_i| - S_i| across the entire lattice."""
    norms = np.linalg.norm(spins, axis=-1)
    return float(np.max(np.abs(norms - target_lengths[None, None, None, :])))


def equal_time_correlation(spins: np.ndarray) -> np.ndarray:
    """Equal-time periodic real-space spin correlation C(dR) = <S(R) . S(R + dR)>_{R, sub}."""
    lx, ly, lz, n_sub, _ = spins.shape
    f_q = np.fft.fftn(spins, axes=(0, 1, 2))
    power = np.sum(np.abs(f_q) ** 2, axis=(-2, -1))
    corr = np.real(np.fft.ifftn(power, axes=(0, 1, 2))) / (lx * ly * lz * n_sub)
    return corr
