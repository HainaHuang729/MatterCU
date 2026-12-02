"""Module F: Spectroscopy (LSWT, FFT S(q,w), INS, and RIXS Approximations)."""

from nickelsim.spectroscopy.fft_sqw import (
    DynamicalStructureFactorResult,
    compute_dynamical_structure_factor,
    compute_spatial_fourier_spins,
    compute_static_structure_factor,
)
from nickelsim.spectroscopy.kpath import KPath, square_2d_path
from nickelsim.spectroscopy.lswt import (
    LSWTResult,
    LSWTSolver,
    UnstableMagneticStateError,
    altermagnetic_magnon_chirality,
)
from nickelsim.spectroscopy.scattering import (
    convolve_resolution,
    ins_intensity,
    magnetic_form_factor,
    rixs_sqw_approximation,
)

__all__ = [
    "KPath",
    "square_2d_path",
    "LSWTSolver",
    "LSWTResult",
    "UnstableMagneticStateError",
    "altermagnetic_magnon_chirality",
    "compute_spatial_fourier_spins",
    "compute_static_structure_factor",
    "compute_dynamical_structure_factor",
    "DynamicalStructureFactorResult",
    "magnetic_form_factor",
    "ins_intensity",
    "convolve_resolution",
    "rixs_sqw_approximation",
]
