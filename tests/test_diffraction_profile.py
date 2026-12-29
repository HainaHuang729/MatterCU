"""Single-phase synthetic recovery, negative controls and CLI replay for #34."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from mattercu.cli import main
from mattercu.diffraction import (
    PowderPattern,
    PowderStructure,
    fit_profile,
    powder_reflections,
    simulate_pattern,
)

_CIF = Path(__file__).resolve().parents[1] / "data" / "structures" / "NdNiO2.cif"


@pytest.fixture
def nd():
    pytest.importorskip("gemmi")
    return PowderStructure.from_cif(_CIF)


def test_integrated_area_and_scan_edge(nd):
    line = powder_reflections(nd, two_theta_range=(21, 25))[0]
    x = np.linspace(line.two_theta - 1, line.two_theta + 1, 2001)
    curve = simulate_pattern(nd, x, fwhm_deg=0.15)
    assert curve.data_category == "synthetic"
    assert trapezoid(curve.intensity, x) == pytest.approx(line.intensity, rel=1e-10)
    right = simulate_pattern(nd, x[1030:], fwhm_deg=0.15)
    assert right.intensity[0] > 0
    np.testing.assert_allclose(right.intensity, curve.intensity[1030:])
    with pytest.raises(ValueError, match="FWHM"):
        simulate_pattern(nd, x, fwhm_deg=0)


@pytest.mark.parametrize("mode, value", [("zero_deg", 0.143), ("lattice_scale", 1.003)])
def test_noisy_nickelate_recovery(nd, mode, value):
    truth = replace(nd, lattice=nd.lattice * value) if mode == "lattice_scale" else nd
    shift = value if mode == "zero_deg" else 0.0
    x = np.linspace(10.0, 90.0, 4001)
    expected = simulate_pattern(truth, x, zero_deg=shift, scale=0.001, background=17, fwhm_deg=0.178)
    sigma = np.linspace(1, 2, len(x))
    noise = np.random.default_rng(134).normal(size=len(x)) * sigma
    y = expected.intensity + noise
    result = fit_profile(nd, PowderPattern(x, y, sigma), refine=mode)
    assert not result.warnings
    assert result.parameters == pytest.approx(
        {"scale": 0.001, "background": 17, mode: value, "fwhm_deg": 0.178}, rel=0.003
    )
    assert result.parameters[mode] == pytest.approx(value, abs=5e-5)
    assert all(stage.accepted for stage in result.stages)
    assert result.stages[-1].rwp_percent < result.stages[0].rwp_percent
    np.testing.assert_allclose(result.lattice, truth.lattice, atol=1e-5)
    np.testing.assert_allclose(result.residual, y - result.calculated)
    assert result.rwp_percent == pytest.approx(
        100 * np.linalg.norm(result.residual / sigma) / np.linalg.norm(y / sigma)
    )
    assert np.linalg.eigvalsh(result.covariance).min() > 0
    np.testing.assert_allclose(np.diag(result.correlation), 1)
    # Absolute errors are known. Doubling them must quadruple covariance.
    doubled = fit_profile(nd, PowderPattern(x, y, 2 * sigma), refine=mode)
    np.testing.assert_allclose(doubled.covariance, result.covariance * 4, rtol=1e-4, atol=1e-13)


def test_unexplained_peak_even_with_lower_rwp(nd):
    x = np.linspace(10, 90, 4001)
    y = simulate_pattern(nd, x, zero_deg=-0.097, scale=0.001, background=5).intensity
    extra = 35 * np.exp(-0.5 * ((x - 17.5) / 0.08) ** 2)
    fit = fit_profile(nd, PowderPattern(x, y + extra, np.ones_like(x)))
    assert fit.rwp_percent < 2
    assert "unexplained_positive_residual" in fit.warnings
    assert fit.residual_peaks_deg == pytest.approx((17.5,))


def test_no_uncertainties_for_boundary_solution(nd):
    x = np.linspace(10, 80, 3501)
    profile = simulate_pattern(nd, x, zero_deg=0.525)
    fit = fit_profile(nd, profile)
    assert fit.parameters["zero_deg"] == pytest.approx(0.5)
    assert "incomplete_or_bound_limited_fit" in fit.warnings
    assert fit.covariance is None and fit.correlation is None


def test_invalid_fits_rejected(nd):
    x = np.linspace(5, 10, 251)
    with pytest.raises(ValueError, match="nonconstant"):
        fit_profile(nd, PowderPattern(x, np.zeros_like(x)))
    no_lines = PowderPattern(x, np.ones_like(x) + x)
    with pytest.raises(ValueError, match="No positive"):
        fit_profile(nd, no_lines)
    with pytest.raises(ValueError, match="never both"):
        fit_profile(nd, no_lines, refine="both")


@pytest.mark.parametrize("sigma", [None, [1.0, 2.0, 3.0]])
def test_xy_and_xye(tmp_path, sigma):
    pattern = PowderPattern([10, 11, 11.5], [1, -2, 3], sigma, "analytical_benchmark")
    path = tmp_path / "pattern.dat"
    pattern.write(path)
    loaded = PowderPattern.read(path)
    assert loaded.data_category == "analytical_benchmark"
    np.testing.assert_array_equal(loaded.intensity, pattern.intensity)
    np.testing.assert_array_equal(loaded.sigma, sigma)


@pytest.mark.parametrize("text", ["4 1 0\n5 3 0", "4 3\n4 6", "1 1\n2 nan", "1 1 2 3\n2 3 4 5"])
def test_invalid_xy(tmp_path, text):
    path = tmp_path / "invalid.xy"
    path.write_text(text)
    with pytest.raises(ValueError):
        PowderPattern.read(path)


def test_simulate_and_fit_cli(nd, tmp_path, capsys):
    sim, fit = tmp_path / "sim", tmp_path / "fit"
    args = ["xrd", "simulate", str(_CIF), "--out-dir", str(sim), "--zero", "0.11"]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["points"] == 4001 and summary["data_category"] == "synthetic"
    lines = json.loads((sim / "reflections.json").read_text())
    assert lines[0]["multiplicity"] == len(lines[0]["hkls"])
    assert lines[0]["center_deg"] == pytest.approx(lines[0]["two_theta_deg"] + 0.11)
    assert main(["xrd", "fit", str(_CIF), str(sim / "pattern.xy"), "--out-dir", str(fit)]) == 0
    result = json.loads((fit / "summary.json").read_text())
    assert result["observation"]["data_category"] == "synthetic"
    assert result["parameters"]["zero_deg"] == pytest.approx(0.11)
    assert np.loadtxt(fit / "fit.tsv").shape == (4001, 4)
    with pytest.raises(SystemExit, match="2"):
        main(args)  # Don't overwrite existing records.


def test_scale_and_uncertainties_independent_of_intensity_units(nd):
    x = np.linspace(10, 90, 4001)
    signal = simulate_pattern(nd, x, zero_deg=-0.04, fwhm_deg=0.12, background=30)
    y = signal.intensity + np.random.default_rng(55).normal(size=len(x))
    fit = fit_profile(nd, PowderPattern(x, y, np.ones_like(x)))
    factor = 1e-10
    tiny = fit_profile(nd, PowderPattern(x, y * factor, np.full_like(x, factor)))
    assert tiny.warnings == fit.warnings == ()
    assert tiny.parameters["scale"] == pytest.approx(fit.parameters["scale"] * factor, abs=1e-16)
    assert tiny.parameters["zero_deg"] == pytest.approx(fit.parameters["zero_deg"])
    units = np.array([factor, factor, 1, 1])
    np.testing.assert_allclose(
        tiny.covariance, fit.covariance * np.outer(units, units), rtol=1e-3, atol=1e-23
    )


def test_narrow_high_angle_lattice_shift(nd):
    x = np.arange(155.0, 160.0, 0.005)
    scale = 1 + 1 / 6000
    truth = replace(nd, lattice=nd.lattice * scale)
    data = simulate_pattern(truth, x, scale=0.001, background=3.0)
    fit = fit_profile(nd, data, refine="lattice_scale")
    assert fit.parameters["lattice_scale"] == pytest.approx(scale, abs=1e-8)
    assert fit.rwp_percent < 1e-4


def test_short_wavelength_limits_width_instead_of_extrapolating():
    pytest.importorskip("gemmi")
    cell = PowderStructure(1.8 * np.eye(3), [[0, 0, 0]], ("Cu",), [1], [0])
    x = np.arange(10, 45, 0.02)
    y = simulate_pattern(cell, x, wavelength=0.20, zero_deg=0.07)
    fit = fit_profile(cell, y, wavelength=0.20)
    assert fit.parameters["zero_deg"] == pytest.approx(0.07)
    assert 0.15 < fit.bounds["fwhm_deg"][1] < 2.0
    with pytest.raises(ValueError, match="IT92"):
        fit_profile(cell, y, wavelength=0.18)


def test_observation_provenance_cannot_override_header(tmp_path):
    file = tmp_path / "synthetic.xy"
    PowderPattern([10, 11], [0, 1]).write(file)
    with pytest.raises(ValueError, match="conflicts"):
        PowderPattern.read(file, data_category="published_experiment")
