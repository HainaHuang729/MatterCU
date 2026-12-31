"""Synthetic mixture recovery, interference and negative controls for issue #34."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import cauchy, norm

from mattercu.diffraction import (
    PowderPattern,
    PowderStructure,
    powder_reflections,
    simulate_pattern,
)
from mattercu.diffraction.phase_analysis import fit_phase_mixture

pytest.importorskip("gemmi")
_CIFS = Path(__file__).resolve().parents[1] / "data" / "structures"


@pytest.fixture(scope="module")
def mixture():
    # Fixed synthetic test weights. These three models have 1, 2 and 1 formula
    # units per cell, so the second phase would be badly biased if Z were lost.
    names = ("NdNiO2", "La2CuO4", "SrCuO2")
    cells = {n: PowderStructure.from_cif(_CIFS / f"{n}.cif") for n in names}
    x = np.linspace(10, 90, 4001)
    u = np.linspace(-1, 1, len(x))
    y = 40 + 3 * u + 2 * (2 * u**2 - 1)
    for cell, scale in zip(
        cells.values(), (0.00223730382, 0.000100505585, 0.000824516644)
    ):
        y += simulate_pattern(
            cell, x, zero_deg=0.095, fwhm_deg=0.184, scale=scale
        ).intensity
    sigma = np.linspace(1, 2, len(x))
    noise = np.random.default_rng(23).normal(size=len(x)) * sigma
    return cells, PowderPattern(x, y + noise, sigma)


def test_known_ternary_mixture_with_absent_candidate(mixture):
    cells, scan = mixture
    library = {**cells, "EuAl4": PowderStructure.from_cif(_CIFS / "EuAl4.cif")}
    fit = fit_phase_mixture(library, scan)
    assert fit.warnings == ("unsupported_candidate",)
    assert fit.zero_deg == pytest.approx(0.095, abs=1e-4)
    assert fit.fwhm_deg == pytest.approx(0.184, abs=1e-4)
    assert fit.background_coefficients == pytest.approx([40, 3, 2], abs=0.2)
    assert fit.rwp_percent < 0.3
    np.testing.assert_allclose(
        fit.calculated, fit.background + sum(fit.components.values())
    )
    np.testing.assert_allclose(fit.residual, scan.intensity - fit.calculated)
    assert [p.name for p in fit.phases if p.supported] == list(cells)
    assert [p.mass_fraction for p in fit.phases[:3]] == pytest.approx(
        [0.53, 0.31, 0.16], abs=1e-4
    )
    assert sum(p.intensity_fraction for p in fit.phases) == pytest.approx(1.0)
    assert fit.phases[2].intensity_fraction == pytest.approx(0.108, abs=0.001)
    assert fit.phases[-1].mass_fraction is None and fit.phases[-1].omission_snr < 5


def test_omitted_phase_withholds_quantification(mixture):
    cells, scan = mixture
    fit = fit_phase_mixture({k: v for k, v in cells.items() if k != "SrCuO2"}, scan)
    assert "unexplained_positive_residual" in fit.warnings
    assert any(abs(angle - 34.76) < 0.04 for angle in fit.residual_peaks_deg)
    assert all(
        p.mass_fraction is None and p.mass_fraction_sd is None for p in fit.phases
    )
    assert sum(p.conditional_mass_fraction for p in fit.phases) == pytest.approx(1)


def test_absolute_sigma_and_units(mixture):
    cells, scan = mixture
    fit = fit_phase_mixture(cells, scan)
    assert not fit.warnings
    small = fit_phase_mixture(
        cells, PowderPattern(scan.two_theta, 1e-10 * scan.intensity, 2e-10 * scan.sigma)
    )
    for before, after in zip(fit.phases, small.phases):
        assert before.mass_fraction_sd > 0
        assert after.scale / before.scale == pytest.approx(1e-10, abs=1e-17)
        assert after.mass_fraction == pytest.approx(before.mass_fraction)
        assert after.mass_fraction_sd == pytest.approx(
            2 * before.mass_fraction_sd, rel=1e-5
        )


def test_duplicate_and_nearly_identical_profiles(mixture):
    cells, scan = mixture
    c = cells["NdNiO2"]
    for multiplier in (1, 1.00001):
        fit = fit_phase_mixture(
            {**cells, "duplicate": replace(c, lattice=c.lattice * multiplier)}, scan
        )
        assert "indistinguishable_candidates" in fit.warnings
        assert fit.phases[0].ambiguous_with == ("duplicate",)
        assert not fit.phases[0].supported and not fit.phases[-1].supported
        assert all(
            p.mass_fraction is None and p.conditional_mass_fraction is None
            for p in fit.phases
        )


def test_independently_broadened_doublet_and_partial_occupancy():
    cell = PowderStructure(np.eye(3) * 4, [[0, 0, 0]], ("Cu",), [0.75], [0.2])
    x = np.arange(15, 80, 0.01)
    y = np.full_like(x, 12)
    # Construct the Gaussian and Cauchy shapes independently of the fitter.
    for lam, weight in ((1.5406, 2 / 3), (1.5444, 1 / 3)):
        for line in powder_reflections(cell, wavelength=lam, two_theta_range=(7, 88)):
            offset = x - line.two_theta + 0.186
            g = norm.pdf(offset, scale=0.127 / np.sqrt(8 * np.log(2)))
            lorentz = cauchy.pdf(offset, scale=0.127 / 2)
            y += 0.004 * line.intensity * weight * (0.65 * g + 0.35 * lorentz)
    result = fit_phase_mixture(
        {"Cu": cell},
        PowderPattern(x, y),
        secondary_wavelength=1.5444,
        lorentz_fraction=0.35,
        background_degree=0,
    )
    assert result.zero_deg == pytest.approx(-0.186, abs=1e-5)
    assert result.fwhm_deg == pytest.approx(0.127, abs=1e-5)
    assert result.phases[0].scale == pytest.approx(0.004, rel=1e-4)
    assert result.phases[0].cell_mass_u == pytest.approx(0.75 * 63.546, rel=1e-4)
    assert result.phases[0].cell_volume_a3 == pytest.approx(64)


def test_one_doublet_is_insufficient_for_phase_support():
    cell = PowderStructure(np.eye(3) * 2, [[0, 0, 0]], ("Cu",), [1], [0])
    x = np.arange(44, 47, 0.005)
    y = sum(
        simulate_pattern(cell, x, wavelength=lam, fwhm_deg=0.04, scale=s).intensity
        for lam, s in [(1.5406, 1), (1.5444, 0.5)]
    )
    fit = fit_phase_mixture(
        {"Cu": cell}, PowderPattern(x, y), secondary_wavelength=1.5444, fwhm_deg=0.04
    )
    assert fit.rwp_percent < 1e-4
    (phase,) = fit.phases
    assert len(phase.corroborated_peaks_deg) == 1
    assert not phase.supported and phase.mass_fraction is None


def test_mixture_cells_expand_to_correct_stoichiometry():
    root = _CIFS.parents[1] / "examples" / "diffraction"
    formulas = {
        "corundum": {"Al": 12, "O": 18},
        "fluorite": {"Ca": 4, "F": 8},
        "zincite": {"Zn": 2, "O": 2},
    }
    for name, composition in formulas.items():
        cell = PowderStructure.from_cif(root / f"{name}.cif")
        assert Counter(cell.species) == composition
        assert cell.data_category == "published_experiment"


def test_integrated_residual_flags_weak_line_between_modeled_peaks(mixture):
    cells, _ = mixture
    x = np.linspace(10, 80, 7001)
    y = simulate_pattern(cells["NdNiO2"], x, scale=0.0001, background=10).intensity
    # No individual channel exceeds three nominal noise units.
    residual = 2.9 * np.exp(-4 * np.log(2) * ((x - 17.5) / 0.15) ** 2)
    scan = PowderPattern(x, y + residual, np.ones_like(x))
    fit = fit_phase_mixture({"Nd": cells["NdNiO2"]}, scan)
    assert fit.residual_peaks_deg == pytest.approx((17.5,))
    assert fit.phases[0].mass_fraction is None


def test_no_fraction_when_candidate_is_invisible_or_bound_limited(mixture):
    cells, scan = mixture
    silent = PowderStructure(0.8 * np.eye(3), [[0, 0, 0]], ("Cu",), [1], [0])
    fit = fit_phase_mixture({**cells, "no lines": silent}, scan)
    assert "candidate_without_signal" in fit.warnings
    assert all(
        p.conditional_mass_fraction is None and p.mass_fraction is None
        for p in fit.phases
    )
    clipped = simulate_pattern(cells["NdNiO2"], scan.two_theta, zero_deg=0.52)
    fit = fit_phase_mixture({"Nd": cells["NdNiO2"]}, clipped)
    assert "profile_parameter_at_bound" in fit.warnings
    assert fit.phases[0].mass_fraction is None


def test_invalid_inputs_and_featureless_scans(mixture):
    cells, scan = mixture
    for args in (
        {"fwhm_deg": 0},
        {"background_degree": -1},
        {"lorentz_fraction": 1.1},
        {"secondary_wavelength": 1.2},
        {"secondary_wavelength": 1.55, "secondary_ratio": 0},
    ):
        with pytest.raises(ValueError):
            fit_phase_mixture(cells, scan, **args)
    with pytest.raises(ValueError, match="candidate"):
        fit_phase_mixture({}, scan)
    with pytest.raises(ValueError, match="nonconstant"):
        fit_phase_mixture(
            cells, PowderPattern(scan.two_theta, np.ones_like(scan.two_theta))
        )
    x = np.linspace(2, 4, 101)
    with pytest.raises(ValueError, match="No positive"):
        fit_phase_mixture({"Nd": cells["NdNiO2"]}, PowderPattern(x, np.sin(x)))


def test_quantify_cli(mixture, tmp_path):
    import json

    from mattercu.cli import main

    cells, scan = mixture
    path = tmp_path / "mixture.xye"
    out = tmp_path / "result"
    scan.write(path)
    cifs = [str(_CIFS / f"{name}.cif") for name in cells]
    assert (
        main(["xrd", "quantify", str(path), "--cif", *cifs, "--out-dir", str(out)]) == 0
    )
    report = json.loads((out / "summary.json").read_text())
    assert report["weights"] == "inverse_variance"
    assert report["observation"]["data_category"] == "synthetic"
    assert [p["mass_fraction"] for p in report["phases"]] == pytest.approx(
        [0.53, 0.31, 0.16], abs=1e-4
    )
    table = np.loadtxt(out / "fit.tsv")
    np.testing.assert_allclose(table[:, 2], table[:, 4:].sum(axis=1))
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "xrd",
                "quantify",
                str(path),
                "--cif",
                cifs[0],
                cifs[0],
                "--out-dir",
                str(out / "bad"),
            ]
        )
