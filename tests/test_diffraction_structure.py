"""CIF expansion and the explicit-site contract for powder diffraction."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mattercu.diffraction.structure import PowderStructure
from mattercu.structure import Material

_REFERENCE = Path(__file__).resolve().parents[1] / "data" / "structures" / "NdNiO2.cif"
_CIF = """# data_category: synthetic
data_example
_cell_length_a 4.00(1)
_cell_length_b 5
_cell_length_c 6
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_space_group_name_H-M_alt 'P -1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni2+ 0 0 0 1 0
O1 O 0.25 0.125 0.4 0.8 0.01
"""


def test_explicit_sites_are_copied_and_validated() -> None:
    material = Material.from_cif(_REFERENCE)
    cell = PowderStructure.from_material(material)
    assert cell.species == ("Ni", "Nd", "O", "O")
    assert cell.data_category == "published_experiment"
    np.testing.assert_array_equal(cell.occupancies, np.ones(4))
    np.testing.assert_array_equal(cell.b_iso, np.zeros(4))
    material.lattice[0, 0] = 9
    assert cell.lattice[0, 0] == pytest.approx(3.92)
    with pytest.raises(ValueError):
        cell.lattice[0, 0] = 9
    for kwargs in (
        {"lattice": np.zeros((3, 3))},
        {"b_iso": [0, -1, 0, 0]},
        {"occupancies": [1, 1]},
        {"occupancies": [0, 0, 0, 0]},
        {"frac_coords": np.full((4, 3), np.nan)},
        {"data_category": "measured"},
    ):
        with pytest.raises(ValueError):
            replace(cell, **kwargs)


def test_periodic_mixed_site_occupancies() -> None:
    mixed = PowderStructure(np.eye(3), [[0, 0, 0], [1, 0, 0]], ("Sr", "La"), [0.9, 0.1], [0, 0])
    np.testing.assert_array_equal(mixed.frac_coords, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="summed occupancies"):
        replace(mixed, occupancies=[1, 0.1])


def test_cif_no_symmetry_means_explicit_sites() -> None:
    pytest.importorskip("gemmi")
    direct = PowderStructure.from_cif(_REFERENCE)
    material = PowderStructure.from_material(Material.from_cif(_REFERENCE))
    assert direct.species == material.species
    assert direct.data_category == "published_experiment"
    np.testing.assert_allclose(direct.lattice, material.lattice, atol=1e-14)
    np.testing.assert_allclose(direct.frac_coords, material.frac_coords)


@pytest.mark.parametrize("adp", ["U", "B"])
def test_cif_expands_inversion_except_at_special_site(tmp_path, adp) -> None:
    pytest.importorskip("gemmi")
    path = tmp_path / "inversion.cif"
    path.write_text(_CIF.replace("_U_iso", "_" + adp + "_iso"))
    cell = PowderStructure.from_cif(path, data_category="analytical_benchmark")
    assert cell.name == "example"
    assert cell.data_category == "analytical_benchmark"
    assert cell.species == ("Ni", "O", "O")
    np.testing.assert_allclose(cell.lattice[1], [-2.5, 2.5 * np.sqrt(3), 0], atol=1e-14)
    np.testing.assert_allclose(cell.frac_coords[2], [0.75, 0.875, 0.6])
    np.testing.assert_allclose(cell.occupancies, [1, 0.8, 0.8])
    factor = 8 * np.pi**2 if adp == "U" else 1
    np.testing.assert_allclose(cell.b_iso, [0, factor * 0.01, factor * 0.01])


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("0.8 0.01", "? 0.01", "occupancy"),
        ("0.8 0.01", "0.8 .", "U_iso"),
        ("_cell_angle_beta 90", "", "_cell_angle_beta"),
        ("_atom_site_fract_y", "_atom_site_Cartn_y", "fractional coordinates"),
        ("P -1", "P invalid", "symmetry"),
        ("'P -1'", "?", "symmetry"),
        ("P -1", "P 4", "incompatible"),
    ],
)
def test_cif_rejects_missing_or_inconsistent_inputs(tmp_path, old, new, error) -> None:
    pytest.importorskip("gemmi")
    path = tmp_path / "bad.cif"
    path.write_text(_CIF.replace(old, new))
    with pytest.raises(ValueError, match=error):
        PowderStructure.from_cif(path)


def test_cif_explicitly_rejects_anisotropic_sites(tmp_path) -> None:
    pytest.importorskip("gemmi")
    path = tmp_path / "aniso.cif"
    path.write_text(_CIF + "\nloop_\n_atom_site_aniso_label\n_atom_site_aniso_U_11\nO1 0.1\n")
    with pytest.raises(NotImplementedError, match="Anisotropic"):
        PowderStructure.from_cif(path)


def test_cif_symmetry_number_and_multiplicity(tmp_path) -> None:
    pytest.importorskip("gemmi")
    path = tmp_path / "number.cif"
    text = _CIF.replace("_space_group_name_H-M_alt 'P -1'", "_space_group_IT_number 2")
    text = text.replace(
        "_atom_site_type_symbol", "_atom_site_symmetry_multiplicity\n_atom_site_type_symbol"
    )
    text = text.replace("O1 O", "O1 2 O").replace("Ni1 Ni", "Ni1 1 Ni")
    path.write_text(text)
    assert PowderStructure.from_cif(path).species == ("Ni", "O", "O")
    path.write_text(text.replace("O1 2 O", "O1 1 O"))
    with pytest.raises(ValueError, match="multiplicity"):
        PowderStructure.from_cif(path)
    path.write_text(text.replace("IT_number 2", "IT_number 0"))
    with pytest.raises(ValueError, match="space group number"):
        PowderStructure.from_cif(path)


def test_cif_no_silent_merging_of_close_split_sites(tmp_path) -> None:
    pytest.importorskip("gemmi")
    path = tmp_path / "split.cif"
    path.write_text(_CIF.replace("0.25 0.125 0.4 0.8", "0.02 0 0 0.5"))
    with pytest.raises(ValueError, match="Ambiguous symmetry expansion"):
        PowderStructure.from_cif(path)


def test_cif_accepts_subscript_underscore_hm_symbols_and_rejects_invalid(tmp_path) -> None:
    pytest.importorskip("gemmi")
    p21c = """# data_category: synthetic
data_p21c_example
_symmetry_space_group_name_H-M   P2_1/c
_symmetry_Int_Tables_number      14
_cell_length_a   5.40
_cell_length_b   6.20
_cell_length_c   7.10
_cell_angle_alpha 90
_cell_angle_beta  98.5
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 0.21 0.14 0.33 1.0 0.006
"""
    path = tmp_path / "p21c.cif"
    path.write_text(p21c)
    cell = PowderStructure.from_cif(path)
    assert len(cell.species) == 4
    assert cell.species == ("Si", "Si", "Si", "Si")
    assert cell.data_category == "synthetic"

    # Subscript symbol must also parse cleanly when IT number is omitted.
    no_it = tmp_path / "p21c_no_it.cif"
    no_it.write_text(p21c.replace("_symmetry_Int_Tables_number      14\n", ""))
    cell_no_it = PowderStructure.from_cif(no_it)
    assert len(cell_no_it.species) == 4
    assert cell_no_it.species == ("Si", "Si", "Si", "Si")

    # Truly invalid underscore symbol must still be rejected.
    bad = tmp_path / "bad_hm.cif"
    bad.write_text(p21c.replace("P2_1/c", "P2_1/z"))
    with pytest.raises(ValueError, match="symmetry"):
        PowderStructure.from_cif(bad)

    # Mismatched IT number vs H-M symbol must still be rejected.
    mismatch = tmp_path / "mismatch_hm.cif"
    mismatch.write_text(
        p21c.replace("_symmetry_Int_Tables_number      14", "_symmetry_Int_Tables_number      2")
    )
    with pytest.raises(ValueError, match="symmetry"):
        PowderStructure.from_cif(mismatch)
