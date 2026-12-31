"""Signed energy-transfer DHO response for quasi-equilibrium spin spectroscopy.

Positive loss means energy transferred to the sample. Assume reciprocity of
opposite momenta and equivalent magnetic matrix elements over the narrow
energy window. The balance condition is applied to the unbroadened magnetic
response, never to the elastic component, detector background or measured bins.
"""
from __future__ import annotations

from ._thermal_bank import _basis, _sample, _signed_bank, thermal_factor

__all__ = ["thermal_factor", "invert_balanced_line", "_signed_bank", "_sample", "_basis"]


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
