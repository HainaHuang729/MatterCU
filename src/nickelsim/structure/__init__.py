"""Module A: Crystal Structure Engine."""

from nickelsim.structure.crystal import Crystal, Material, NeighborBond, Site
from nickelsim.structure.presets import (
    alpha_fe2o3,
    bilayer_square_lattice,
    chain_1d,
    eual4,
    la2cuo4,
    la3ni2o7,
    la4ni3o10,
    ndnio2,
    prnio2,
    simple_cubic_3d,
    smnio2,
    square_lattice_2d,
    trilayer_square_lattice,
)

__all__ = [
    "Crystal",
    "Material",
    "NeighborBond",
    "Site",
    "chain_1d",
    "square_lattice_2d",
    "bilayer_square_lattice",
    "trilayer_square_lattice",
    "simple_cubic_3d",
    "la2cuo4",
    "la3ni2o7",
    "ndnio2",
    "prnio2",
    "smnio2",
    "la4ni3o10",
    "alpha_fe2o3",
    "eual4",
]
