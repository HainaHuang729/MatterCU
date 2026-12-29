"""Independent Bragg, structure-factor and geometry checks for powder lines."""

import sys
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from mattercu.diffraction.forward import powder_reflections
from mattercu.diffraction.structure import PowderStructure


@pytest.fixture
def gemmi():
    return pytest.importorskip("gemmi")


@pytest.fixture
def cubic():
    return PowderStructure(np.eye(3) * 4, [[0, 0, 0]], ("Si",), [1], [0])


def test_simple_cubic_bragg_multiplicity_occupancy_and_b(gemmi, cubic):
    sample = replace(cubic, occupancies=[0.6], b_iso=[1.7])
    lines = powder_reflections(sample, wavelength=1.0, two_theta_range=(0, 26))
    assert [line.multiplicity for line in lines] == [6, 12, 8]
    assert set(lines[0].hkls) == {
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    }
    for n, line in enumerate(lines, 1):
        d = 4 / np.sqrt(n)
        theta = np.arcsin(1 / (2 * d))
        assert line.d_spacing == pytest.approx(d)
        assert line.two_theta == pytest.approx(2 * np.rad2deg(theta))
        s2 = 1 / (4 * d**2)
        f0 = gemmi.Element("Si").it92.calculate_sf(s2)
        lp = (1 + np.cos(2 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))
        expected = line.multiplicity * lp * (0.6 * f0 * np.exp(-1.7 * s2)) ** 2
        assert line.intensity == pytest.approx(expected, rel=1e-6)


def test_bcc_iron_extinctions_and_closed_window(gemmi):
    fe = PowderStructure(2.8665 * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], ("Fe", "Fe"), [1, 1], [0, 0])
    lines = powder_reflections(fe)
    assert [line.multiplicity for line in lines] == [12, 6, 24]
    assert all(sum(hkl) % 2 == 0 for line in lines for hkl in line.hkls)
    assert lines[0].two_theta == pytest.approx(44.67, abs=0.02)
    limits = lines[0].two_theta, lines[1].two_theta
    assert powder_reflections(fe, two_theta_range=limits) == lines[:2]
    assert powder_reflections(fe, two_theta_range=(0, 40)) == []
    assert powder_reflections(fe, two_theta_range=(0, 1)) == []


def test_skew_cell_recovers_indices_beyond_reciprocal_axis_bounds(gemmi, cubic):
    # Long direct vectors at a narrow angle give (330) even though (100)
    # and (010) are both beyond the angular range.
    cell = gemmi.UnitCell(4, 4, 3, 90, 90, 6)
    sample = replace(cubic, lattice=np.asarray(cell.orth.mat).T)
    lines = powder_reflections(sample, two_theta_range=(0, 75))
    expected = {}
    for hkl in product(range(-4, 5), repeat=3):
        if hkl != (0, 0, 0):
            d = cell.calculate_d(hkl)
            if 1.5406 / (2 * d) <= np.sin(np.deg2rad(75 / 2)):
                expected[hkl] = d
    assert (3, 3, 0) in expected and (1, 0, 0) not in expected
    actual = {hkl: line.d_spacing for line in lines for hkl in line.hkls}
    assert actual == pytest.approx(expected, rel=1e-11)


def test_coincident_reflections_sum_individual_gemmi_structure_factors(gemmi):
    # Cubic metric with a low-symmetry basis. Intensities within the first
    # shell differ, so multiplying any one of them by six would be incorrect.
    sample = PowderStructure(
        4 * np.eye(3), [[0, 0, 0], [0.13, 0.28, 0.48]], ("Ni", "O"), [1, 0.8], [0.2, 1.1]
    )
    ref = gemmi.SmallStructure()
    ref.cell = gemmi.UnitCell(4, 4, 4, 90, 90, 90)
    ref.spacegroup_hm = "P 1"
    for xyz, element, occ, b in zip(
        sample.frac_coords, sample.species, sample.occupancies, sample.b_iso
    ):
        site = gemmi.SmallStructure.Site()
        site.element = gemmi.Element(element)
        site.fract = gemmi.Fractional(*xyz)
        site.occ = occ
        site.u_iso = b / (8 * np.pi**2)
        ref.add_site(site)
    calculator = gemmi.StructureFactorCalculatorX(ref.cell)
    (line,) = powder_reflections(sample, two_theta_range=(10, 30))
    theta = np.deg2rad(line.two_theta / 2)
    lp = (1 + np.cos(2 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))
    expected = sum(abs(calculator.calculate_sf_from_small_structure(ref, h)) ** 2 for h in line.hkls)
    assert line.intensity / lp == pytest.approx(expected, rel=1e-6)

    strained = replace(sample, lattice=np.diag([4, 4, 4.0000001]))
    pair = powder_reflections(strained, two_theta_range=(10, 30))
    assert [reflection.multiplicity for reflection in pair] == [2, 4]
    assert sum(r.intensity for r in pair) == pytest.approx(line.intensity, rel=1e-7)


@pytest.mark.parametrize("symbol", ["X", "Es"])
def test_unsupported_symbols_never_use_surrogate_form_factors(gemmi, cubic, symbol):
    with pytest.raises(ValueError, match="IT92"):
        powder_reflections(replace(cubic, species=(symbol,)))


def test_reject_excessive_search_before_grid_allocation(gemmi, cubic):
    with pytest.raises(ValueError, match="search too large"):
        powder_reflections(replace(cubic, lattice=np.eye(3) * 5000))


def test_missing_gemmi_has_install_hint(monkeypatch, cubic):
    monkeypatch.setitem(sys.modules, "gemmi", None)
    with pytest.raises(ImportError, match=r"mattercu\[diffraction\]"):
        powder_reflections(cubic)


def test_wavelength_and_angle_validation(cubic):
    for wavelength in (0, -1, np.nan, np.inf, 0.1):
        with pytest.raises(ValueError, match="wavelength"):
            powder_reflections(cubic, wavelength=wavelength)
    for limits in ((0, 180), (-1, 20), (10, 10), (90, 20), (10, np.nan)):
        with pytest.raises(ValueError, match="two_theta_range"):
            powder_reflections(cubic, two_theta_range=limits)


def test_silicon_640g_line_positions(gemmi):
    # NIST SRM 640g certificate, Tables 1 and A1. Table A1 reports calculated
    # positions to 0.001°, not an experimental scan or certified intensities.
    # https://tsapps.nist.gov/srmext/certificates/640g.pdf
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    silicon = PowderStructure(
        5.431109 * np.eye(3),
        np.vstack([fcc, fcc + 0.25]),
        ("Si",) * 8,
        np.ones(8),
        np.zeros(8),
        name="SRM 640g",
        data_category="analytical_benchmark",
    )
    lines = powder_reflections(silicon, wavelength=1.5405929, two_theta_range=(10, 140))
    reference = [
        28.441,
        47.301,
        56.120,
        69.127,
        76.373,
        88.026,
        94.948,
        106.703,
        114.086,
        127.537,
        136.883,
    ]
    np.testing.assert_allclose([line.two_theta for line in lines], reference, rtol=0, atol=0.0005)
    assert (5, 1, 1) in lines[6].hkls and (3, 3, 3) in lines[6].hkls
