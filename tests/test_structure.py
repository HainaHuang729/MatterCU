"""Tests for Module A: Crystal Structure Engine."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import nickelsim as ns
from nickelsim.structure import (
    alpha_fe2o3,
    bilayer_square_lattice,
    la2cuo4,
    la3ni2o7,
    la4ni3o10,
    ndnio2,
    simple_cubic_3d,
    square_lattice_2d,
)


def test_reciprocal_orthogonality_and_volume() -> None:
    mat = alpha_fe2o3()
    prod = mat.lattice @ mat.reciprocal_lattice.T
    assert np.allclose(prod, 2.0 * np.pi * np.eye(3), atol=1e-12)
    # Hexagonal volume = a^2 * c * sin(120 deg)
    expected_vol = (5.035 ** 2) * 13.747 * np.sin(np.deg2rad(120.0))
    assert np.isclose(mat.volume, expected_vol, rtol=1e-6)


def test_cif_poscar_xyz_roundtrip(tmp_path: Path) -> None:
    mat = la3ni2o7()
    cif_p = tmp_path / "out.cif"
    pos_p = tmp_path / "POSCAR"
    xyz_p = tmp_path / "out.xyz"

    mat.to_cif(cif_p)
    mat2 = ns.Material.from_cif(cif_p)
    assert np.allclose(mat2.lattice, mat.lattice, atol=1e-5)
    assert len(mat2.sites) == len(mat.sites)
    assert mat2.n_magnetic == mat.n_magnetic

    mat.to_poscar(pos_p)
    mat3 = ns.Material.from_poscar(pos_p)
    assert np.allclose(mat3.lattice, mat.lattice, atol=1e-6)
    assert len(mat3.sites) == len(mat.sites)

    mat.to_xyz(xyz_p)
    mat4 = ns.Material.from_xyz(xyz_p)
    assert np.allclose(mat4.lattice, mat.lattice, atol=1e-6)
    assert len(mat4.sites) == len(mat.sites)


def test_supercell_strain_doping_vacancy() -> None:
    sq = square_lattice_2d(a=3.8, c=13.0, magnetic_cell="primitive")
    sc = sq.make_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]))
    assert sc.n_magnetic == 2
    assert np.isclose(sc.volume, 2.0 * sq.volume, rtol=1e-10)

    strained = sq.apply_strain([0.02, -0.01, 0.0])
    assert np.isclose(np.linalg.norm(strained.lattice[0]), 3.8 * 1.02, rtol=1e-12)
    assert np.isclose(np.linalg.norm(strained.lattice[1]), 3.8 * 0.99, rtol=1e-12)

    doped = sq.make_supercell((2, 2, 1)).substitute_species("M", "Fe", fraction=0.5, new_spin=2.5)
    assert sum(1 for s in doped.sites if s.species == "Fe") == 2

    vac = la2cuo4().create_vacancy([6])
    assert len(vac.sites) == len(la2cuo4().sites) - 1


def test_periodic_neighbor_shell_counts() -> None:
    sq = square_lattice_2d(a=3.8, c=13.0, magnetic_cell="primitive")
    nn_sq = sq.find_neighbors(3.7, 3.9, magnetic_only=True, unique_undirected=False)
    assert len(nn_sq) == 4
    nn_sq_undir = sq.find_neighbors(3.7, 3.9, magnetic_only=True, unique_undirected=True)
    assert len(nn_sq_undir) == 2

    cub = simple_cubic_3d(a=4.0)
    assert len(cub.find_neighbors(3.9, 4.1, unique_undirected=False)) == 6
    assert len(cub.find_neighbors(3.9, 4.1, unique_undirected=True)) == 3

    bi = bilayer_square_lattice(a=3.83, d_perp=3.87, c=20.5, magnetic_cell="primitive")
    # 4 in-plane + 1 apical per site = 5 directed neighbors per site (10 total for 2 sites)
    assert len(bi.find_neighbors(3.7, 4.0, unique_undirected=False)) == 10

    # Check all bundled presets load cleanly
    for fn in (la2cuo4, la3ni2o7, ndnio2, la4ni3o10, alpha_fe2o3):
        m = fn()
        assert m.n_magnetic > 0
        assert m.metadata["data_category"] == "published_experiment"
