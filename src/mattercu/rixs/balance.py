"""Signed energy-transfer DHO response for quasi-equilibrium spin spectroscopy.

Positive loss means energy transferred to the sample. Assume reciprocity of
opposite momenta and equivalent magnetic matrix elements over the narrow
energy window. The balance condition is applied to the unbroadened magnetic
response, never to the elastic component, detector background or measured bins.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtr

from mattercu.constants import KB_MEV_PER_K
from .counting import _W, _G


def thermal_factor(energy_mev, temperature_k, mode="balance"):
    """Odd susceptibility numerator times the Bose factor, with a finite zero limit."""
    x = np.asarray(energy_mev, float)
    if (
        not np.isfinite(x).all()
        or not 0 <= temperature_k <= 400
        or mode not in ("balance", "no_gain", "cold")
    ):
        raise ValueError("Expected finite energies, 0–400 K and balance, no_gain or cold.")
    kt = temperature_k * KB_MEV_PER_K
    if mode == "cold" or kt == 0:
        return np.maximum(x, 0.0)
    value = np.divide(np.abs(x), -np.expm1(-np.abs(x) / kt), out=np.full_like(x, kt), where=x != 0)
    if mode == "no_gain":
        return np.where(x < 0, 0.0, np.where(x == 0, 0.5 * kt, value))
    return value * np.exp(np.minimum(x, 0.0) / kt)


@lru_cache(maxsize=6)
def _signed_bank(resolution, temperature, mode):
    if not 25 <= resolution <= 100:
        raise ValueError("Use 25–100 meV FWHM.")
    x = np.arange(-640.0, 901.0, 0.5)
    sigma = resolution / np.sqrt(8 * np.log(2))
    n = int(np.ceil(8 * sigma / 0.5))
    kernel = np.exp(-0.5 * (np.arange(-n, n + 1) * 0.5 / sigma) ** 2)
    factor = thermal_factor(x, temperature, mode)
    g = _G[:, None]
    shapes = []
    for w in _W:
        raw = 2 * g * factor / ((x * x - w * w) ** 2 + (2 * g * x) ** 2)
        v = fftconvolve(raw, (kernel / kernel.sum())[None, :], mode="same", axes=1)[:, 780:2281:2]
        shapes.append(v / v.max(axis=1, keepdims=True))
    grid = np.maximum(0.0, np.asarray(shapes))
    loss = grid[:, :, 250:]
    i = np.argmax(loss, axis=-1)

    def at(k):
        return np.take_along_axis(loss, (i + k)[..., None], axis=-1)[..., 0]

    a, b, c = at(-1), at(0), at(1)
    peaks = i + 0.5 * (a - c) / (a - 2 * b + c)
    grid.setflags(write=False)
    peaks.setflags(write=False)
    return grid, peaks


def _sample(bank, x):
    x = np.asarray(x, float)
    if (
        x.ndim != 1
        or x.size < 2
        or not np.isfinite(x).all()
        or x[0] < -250
        or x[-1] > 500
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("Use ordered, finite signed losses within −250 to 500 meV.")
    e = x + 250.0
    i = np.minimum(e.astype(int), 749)
    return bank[..., i] + (e - i) * (bank[..., i + 1] - bank[..., i])


def _basis(x, res, temperature, ph):
    # Flat detector floor and a positive ramp smoothed by the Gaussian instrument.
    sig = res / np.sqrt(8 * np.log(2))
    u = (x * ndtr(x / sig) + sig * np.exp(-0.5 * (x / sig) ** 2) / np.sqrt(2 * np.pi)) / 500.0
    cols = [1.0 - u, u]
    if ph is not None:
        ratio = 0.0 if temperature == 0 else np.exp(-ph / (temperature * KB_MEV_PER_K))
        cols.append(np.exp(-0.5 * ((x - ph) / sig) ** 2) + ratio * np.exp(-0.5 * ((x + ph) / sig) ** 2))
    return np.column_stack(cols)


def invert_balanced_line(
    coordinates,
    energies,
    intensities,
    *,
    resolution_mev,
    temperature_k,
    predict_at=None,
    pooled=True,
    phonon_mev=None,
    mode="balance",
):
    """Profile a line with measured gain bins, or positive-only inputs for a control.

    See invert_unpaired_line for result fields. Use a single temperature and
    resolution per ordered trajectory. An optional shoulder has an externally
    supplied fixed energy. Diagnostic modes suppress the magnetic gain branch
    or use a zero-temperature oscillator. These modes leave the nuisance
    parameters and optional shoulder model unchanged.
    """
    from .unpaired import invert_unpaired_line

    if mode not in ("balance", "no_gain", "cold"):
        raise ValueError("Unknown thermal mode.")
    return invert_unpaired_line(
        coordinates,
        energies,
        intensities,
        resolution_mev=resolution_mev,
        temperature_k=temperature_k,
        predict_at=predict_at,
        pooled=pooled,
        order=1,
        phonon_mev=phonon_mev,
        _signed_mode=mode,
    )
