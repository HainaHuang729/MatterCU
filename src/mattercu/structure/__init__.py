"""Module A: Crystal Structure Engine."""

from mattercu.structure.crystal import Crystal, Material, NeighborBond, Site
from mattercu.structure.presets import (
    alpha_fe2o3,
    bilayer_square_lattice,
    chain_1d,
    eual4,
    la2cuo4,
    la3ni2o7,
    la3ni2o7_i4mmm_primitive,
    la4ni3o10,
    ndnio2,
    prnio2,
    simple_cubic_3d,
    slco,
    smnio2,
    square_lattice_2d,
    srcuo2,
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
    "la3ni2o7_i4mmm_primitive",
    "ndnio2",
    "prnio2",
    "smnio2",
    "srcuo2",
    "slco",
    "la4ni3o10",
    "alpha_fe2o3",
    "eual4",
]
