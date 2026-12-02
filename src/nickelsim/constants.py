"""Physical constants (CODATA 2018) and provenance conventions for NickelSim.

All internal quantities follow a single coherent unit system:
- Energy: meV
- Length: Angstrom (A)
- Time: picosecond (ps)
- Temperature: Kelvin (K)
- Magnetic field: Tesla (T)
"""

from __future__ import annotations

from typing import Literal

# CODATA 2018 physical constants in NickelSim internal units
KB_MEV_PER_K: float = 0.08617333262       # Boltzmann constant [meV / K]
HBAR_MEV_PS: float = 0.6582119569         # Reduced Planck constant [meV * ps]
MU_B_MEV_PER_T: float = 0.057883818060    # Bohr magneton [meV / T]
DEFAULT_G_FACTOR: float = 2.0             # Free-electron spin g-factor

# Explicit scientific provenance categories (Section 8)
DataCategory = Literal[
    "analytical_benchmark",
    "synthetic",
    "published_experiment",
    "dft_computed",
    "unverified_prediction",
]

VALID_DATA_CATEGORIES: tuple[str, ...] = (
    "analytical_benchmark",
    "synthetic",
    "published_experiment",
    "dft_computed",
    "unverified_prediction",
)


def validate_data_category(category: str) -> str:
    """Validate that a provenance tag belongs to the five allowed categories."""
    if category not in VALID_DATA_CATEGORIES:
        raise ValueError(
            f"Invalid data_category '{category}'. Must be one of {VALID_DATA_CATEGORIES}."
        )
    return category
