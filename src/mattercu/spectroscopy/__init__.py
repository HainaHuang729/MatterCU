"""Module F: Spectroscopy (LSWT, FFT S(q,w), INS, and RIXS Approximations)."""

from mattercu.spectroscopy.fft_sqw import (
    DynamicalStructureFactorResult,
    compute_dynamical_structure_factor,
    compute_spatial_fourier_spins,
    compute_static_structure_factor,
)
from mattercu.spectroscopy.kpath import KPath, square_2d_path
from mattercu.spectroscopy.lswt import (
    BogoliubovModes,
    LSWTResult,
    LSWTSolver,
    UnstableMagneticStateError,
    altermagnetic_magnon_chirality,
)
from mattercu.spectroscopy.square_magnon import SquareMagnons, hubbard_magnons, square_magnons
from mattercu.spectroscopy.two_magnon import compare_pair_to_ed, pair_response
from mattercu.spectroscopy.scattering import (
    convolve_resolution,
    ins_intensity,
    magnetic_form_factor,
    rixs_sqw_approximation,
)

__all__ = [
    "SquareMagnons",
    "square_magnons",
    "hubbard_magnons",
    "KPath",
    "square_2d_path",
    "LSWTSolver",
    "BogoliubovModes",
    "pair_response",
    "compare_pair_to_ed",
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
