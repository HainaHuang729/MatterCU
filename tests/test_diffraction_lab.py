"""Laboratory line shapes, independent response calibration and failure controls."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import cauchy, norm

from mattercu.cli import main
from mattercu.diffraction import (
    PhaseResponseCalibration,
    PowderPattern,
    PowderStructure,
    fit_bragg_brentano,
    powder_reflections,
)

gemmi = pytest.importorskip("gemmi")
CIFS = Path(__file__).resolve().parents[1] / "examples" / "diffraction"
LAB = {
    "wavelength": 1.54056,
    "secondary_wavelength": 1.54439,
    "monochromator_two_theta_deg": 26.6,
    "instrument_id": "test-A",
}


def test_signed_anomalous_scattering_with_occupancy_and_b():
    # Only ±100 occur here. Unlike f0 alone, the complex amplitudes can
    # give different intensities at the two members of the Friedel pair.
    a = 5.0
    cell = PowderStructure(
        np.diag([a, 3.0, 2.0]),
        np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]),
        ("Zn", "O"),
        np.array([0.65, 1.0]),
        np.array([0.1, 0.25]),
    )
    wl = 1.54056
    (line,) = powder_reflections(
        cell,
        wavelength=wl,
        two_theta_range=(15.0, 20.0),
        anomalous=True,
        monochromator_two_theta_deg=26.6,
    )
    s2 = 0.25 / a**2
    f = []
    for element in map(gemmi.Element, cell.species):
        fp, fpp = gemmi.cromer_liberman(element.atomic_number, 12398.41984332 / wl)
        f.append(element.it92.calculate_sf(s2) + fp + 1j * fpp)
    f *= cell.occupancies * np.exp(-s2 * cell.b_iso)
    mates = [abs(f[0] + sign * 1j * f[1]) ** 2 for sign in (-1, 1)]
    assert abs(mates[0] - mates[1]) > 1.0
    t = np.arcsin(wl / (2 * a))
    lp = (1 + np.cos(np.deg2rad(26.6)) ** 2 * np.cos(2 * t) ** 2) / (
        np.sin(t) ** 2 * np.cos(t)
    )
    assert line.intensity == pytest.approx(lp * sum(mates), rel=1e-6)
    with pytest.raises(ValueError, match="Monochromator"):
        powder_reflections(cell, monochromator_two_theta_deg=181.0)


def _lab_pattern(cells):
    x = np.linspace(10, 140, 6501)
    y = 20 + 0.12 * x + 100 / x
    for i, (cell, mass) in enumerate(zip(cells.values(), (0.63, 0.37))):
        scale = (
            125
            * mass
            / (
                np.linalg.det(cell.lattice)
                * sum(gemmi.Element(e).weight for e in cell.species)
            )
        )
        for wl, ratio in ((1.54056, 2 / 3), (1.54439, 1 / 3)):
            for line in powder_reflections(
                cell,
                wavelength=wl,
                two_theta_range=(6.0, 144.0),
                anomalous=True,
                monochromator_two_theta_deg=26.6,
            ):
                t = np.deg2rad(line.two_theta / 2)
                width = np.hypot(0.12 * np.tan(t) - 0.05, 0.13 + i * 0.02)
                eta = 1 / (1 + np.exp(-1.5 * (np.sin(t) - 0.5)))
                delta = x - line.two_theta - 0.04
                skew = -0.03 + 0.023 / np.tan(t)
                arg = delta / (1 - np.sign(delta) * skew)
                profile = (1 - eta) * norm.pdf(
                    arg, scale=width / np.sqrt(8 * np.log(2))
                ) + eta * cauchy.pdf(arg, scale=width / 2)
                profile[abs(x - line.two_theta) >= 4] = 0.0
                dw = np.exp(-0.5 * (0.45 + i * 0.1) / line.d_spacing**2)
                y += profile * scale * line.intensity * ratio * dw
    sd = np.full_like(x, 0.05)
    return PowderPattern(x, y + np.random.default_rng(12).normal(size=len(y)) * sd, sd)


@pytest.fixture(scope="module")
def laboratory():
    cells = {
        s: PowderStructure.from_cif(CIFS / f"{s}.cif") for s in ("fluorite", "zincite")
    }
    obs = _lab_pattern(cells)
    return cells, obs, fit_bragg_brentano(cells, obs, **LAB)


def test_lab_recovery_and_local_uncertainty(laboratory):
    _, scan, fit = laboratory
    assert not fit.warnings
    assert [p.mass_fraction for p in fit.phases] == pytest.approx(
        [0.63, 0.37], abs=0.0005
    )
    assert all(0 < p.mass_fraction_sd < 0.002 for p in fit.phases)
    assert fit.profile_parameters["secondary_ratio"] == pytest.approx(0.5, abs=0.001)
    assert fit.profile_parameters["lorentz_logit_slope"] == pytest.approx(1.5, abs=0.04)
    assert fit.zero_deg == pytest.approx(0.04, abs=0.003)
    np.testing.assert_allclose(
        fit.calculated, sum(fit.components.values()) + fit.background
    )
    np.testing.assert_allclose(fit.residual, scan.intensity - fit.calculated)


def test_lab_missing_phase_and_duplicate(laboratory):
    cells, scan, _ = laboratory
    one = cells["fluorite"]
    with pytest.raises(ValueError, match="Indistinguishable"):
        fit_bragg_brentano({"F": one, "copy": one}, scan, **LAB)
    missing = fit_bragg_brentano({"F": one}, scan, **LAB)
    assert missing.residual_peaks_deg and missing.phases[0].mass_fraction is None


def _standards(fit):
    def mock(name, share):
        raw = np.array([share, 1 - share])
        true = raw * [1.0, 1.25]
        true /= true.sum()
        phases = tuple(
            replace(p, mass_fraction=v, conditional_mass_fraction=v)
            for p, v in zip(fit.phases, raw)
        )
        return replace(fit, phases=phases, scan_id=name), dict(
            zip(("fluorite", "zincite"), true)
        )

    return {name: mock(name, w) for name, w in (("a", 0.2), ("b", 0.5), ("c", 0.8))}


def test_phase_response_and_withholding(laboratory):
    _, _, fit = laboratory
    standards = _standards(fit)
    cal = PhaseResponseCalibration.from_standards(standards)
    assert cal.factors == pytest.approx([1.0, 1.25], abs=1e-6)
    result = cal.apply(fit, sample_id="test")
    assert result.mass_fractions["fluorite"] == pytest.approx(
        0.63 / (0.63 + 0.37 * 1.25), abs=0.0006
    )
    assert sum(result.mass_fractions.values()) == pytest.approx(1.0)
    assert max(result.calibration_jackknife_sd.values()) < 1e-6
    flagged = replace(
        fit,
        phases=tuple(replace(p, mass_fraction=None) for p in fit.phases),
        warnings=("unexplained_positive_residual",),
    )
    guarded = cal.apply(flagged, sample_id="test")
    assert guarded.mass_fractions is None and guarded.warnings == flagged.warnings
    assert guarded.conditional_mass_fractions == result.mass_fractions
    with pytest.raises(ValueError, match="Withheld"):
        PhaseResponseCalibration.from_standards(
            {**standards, "flag": (flagged, standards["a"][1])}
        )


def test_reject_leakage_mismatched_instrument_and_invalid_references(laboratory):
    _, _, fit = laboratory
    standards = _standards(fit)
    cal = PhaseResponseCalibration.from_standards(standards)
    with pytest.raises(ValueError, match="independent"):
        cal.apply(fit, sample_id=" A ")
    with pytest.raises(ValueError, match="independent"):
        cal.apply(standards["b"][0], sample_id="renamed")
    with pytest.raises(ValueError, match="Incompatible"):
        cal.apply(replace(fit, response_id="test-B"), sample_id="other")
    with pytest.raises(ValueError, match="Duplicate"):
        PhaseResponseCalibration.from_standards({**standards, "again": standards["a"]})
    with pytest.raises(ValueError, match="sum to one"):
        PhaseResponseCalibration.from_standards(
            {**standards, "more": (fit, {"fluorite": 40.0, "zincite": 60.0})}
        )
    with pytest.raises(ValueError, match="at least two"):
        PhaseResponseCalibration.from_standards({"a": standards["a"]})
    with pytest.raises(ValueError, match="instrument ID"):
        cal.apply(replace(fit, response_id=None), sample_id="other")


@pytest.mark.parametrize(
    "bad",
    [
        {"secondary_wavelength": 1.5},
        {"secondary_ratio": -1.0},
        {"satellite_wavelength": 2.0},
        {"fwhm_deg": 0.01},
        {"wavelength": np.nan},
        {"instrument_id": " "},
        {"background_degree": 7},
    ],
)
def test_lab_validation(laboratory, bad):
    cells, scan, _ = laboratory
    with pytest.raises(ValueError):
        fit_bragg_brentano(cells, scan, **{**LAB, **bad})


def test_lab_cli(laboratory, tmp_path):
    cells, scan, _ = laboratory
    path = tmp_path / "lab.xye"
    scan.write(path)
    out = tmp_path / "out"
    args = [
        "xrd",
        "quantify",
        str(path),
        "--cif",
        *[str(CIFS / f"{n}.cif") for n in cells],
        "--out-dir",
        str(out),
        "--wavelength",
        "1.54056",
        "--secondary-wavelength",
        "1.54439",
        "--profile",
        "bragg-brentano",
        "--monochromator-two-theta",
        "26.6",
    ]
    assert main(args) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["phases"][0]["mass_fraction"] == pytest.approx(0.63, abs=0.0005)
    assert summary["profile_parameters"]["secondary_ratio"] == pytest.approx(
        0.5, abs=0.001
    )
    assert summary["data_category"] == "unverified_prediction"


def test_calibrated_mixture_command(tmp_path, laboratory, capsys):
    cells, scan, _ = laboratory
    scan.write(tmp_path / "target.xye")
    rows = []
    for i, name in enumerate(("one", "two")):
        y = scan.intensity + np.random.default_rng(i).normal(
            scale=0.003, size=len(scan.intensity)
        )
        replace(scan, intensity=y).write(tmp_path / f"{name}.xye")
        rows.append(
            {
                "id": name,
                "patterns": [f"{name}.xye"],
                "mass_fractions": {"fluorite": 0.55, "zincite": 0.45},
            }
        )
    file = tmp_path / "standards.json"
    file.write_text(json.dumps({"instrument_id": "lab1", "standards": rows}))
    out = tmp_path / "cal"
    args = [
        "xrd",
        "quantify",
        str(tmp_path / "target.xye"),
        "--cif",
        *[str(CIFS / f"{n}.cif") for n in cells],
        "--out-dir",
        str(out),
        "--wavelength",
        "1.54056",
        "--secondary-wavelength",
        "1.54439",
        "--profile",
        "bragg-brentano",
        "--monochromator-two-theta",
        "26.6",
        "--standards",
        str(file),
        "--sample-id",
        "target",
        "--instrument-id",
    ]
    with pytest.raises(SystemExit):
        main([*args, "lab2"])
    assert "same instrument_id" in capsys.readouterr().err
    assert not out.exists()
    assert main([*args, "lab1"]) == 0
    record = json.loads((out / "summary.json").read_text())
    assert record["calibration"]["result"]["mass_fractions"][
        "fluorite"
    ] == pytest.approx(0.55, abs=0.001)
    assert record["phases"][0]["mass_fraction"] == pytest.approx(0.63, abs=0.001)


def test_lab_configurable_max_dilation_recovers_perturbed_cell(laboratory):
    cells, _, _ = laboratory
    true_cell = cells["fluorite"]
    perturbed = replace(true_cell, lattice=true_cell.lattice * 0.985)  # -1.5% perturbed start
    x = np.linspace(20, 110, 4501)
    y = np.full_like(x, 15.0)
    for line in powder_reflections(true_cell, wavelength=1.54056, two_theta_range=(18.0, 112.0)):
        sigma = 0.14 / np.sqrt(8 * np.log(2))
        y += 8.0 * line.intensity * np.exp(-0.5 * ((x - line.two_theta) / sigma) ** 2) / (
            np.sqrt(2 * np.pi) * sigma
        )
    obs = PowderPattern(x, y, np.sqrt(np.maximum(y, 1.0)))
    tight = fit_bragg_brentano({"F": perturbed}, obs, wavelength=1.54056)
    wide = fit_bragg_brentano({"F": perturbed}, obs, wavelength=1.54056, max_dilation=0.025)
    assert wide.rwp_percent < 0.3 * tight.rwp_percent
    assert wide.profile_parameters["dilation/F"] == pytest.approx(1.0 / 0.985 - 1.0, abs=0.001)
    for bad_dil in (0.0, -0.01, 0.08, np.nan):
        with pytest.raises(ValueError, match="max_dilation"):
            fit_bragg_brentano({"F": perturbed}, obs, wavelength=1.54056, max_dilation=bad_dil)


def test_lab_wide_dilation_keeps_high_angle_support_envelope(laboratory):
    """At 2theta ~ 120 deg, +3% dilation shifts peaks > 5 deg; support envelope must cover it."""
    cells, _, _ = laboratory
    base_cell = cells["fluorite"]
    dilated_cell = replace(base_cell, lattice=base_cell.lattice * 1.03)
    x = np.linspace(80.0, 125.0, 2251)
    y = np.full_like(x, 12.0)
    for line in powder_reflections(dilated_cell, wavelength=1.54056, two_theta_range=(78.0, 127.0)):
        sigma = 0.16 / np.sqrt(8 * np.log(2))
        y += 10.0 * line.intensity * np.exp(-0.5 * ((x - line.two_theta) / sigma) ** 2) / (
            np.sqrt(2 * np.pi) * sigma
        )
    obs = PowderPattern(x, y, np.sqrt(np.maximum(y, 1.0)))
    fit = fit_bragg_brentano(
        {"F": base_cell}, obs, wavelength=1.54056, max_dilation=0.04, init_mode="baseline"
    )
    assert fit.profile_parameters["dilation/F"] == pytest.approx(0.03, abs=0.001)
    assert fit.rwp_percent < 5.0
