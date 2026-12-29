"""Wavelength-aware indexing and known-cell line refinement."""

import json
from dataclasses import replace

import numpy as np
import pytest

from mattercu.cli import main
from mattercu.diffraction import (
    CubicScaleCalibration,
    DetectedPeak,
    PowderPattern,
    check_cubic_scale,
    group_wavelength_peaks,
    refine_cubic,
)

KA, KA2, KB = 1.5406, 1.54439, 1.39222


def _peak(t, h):
    return DetectedPeak(t, h, h, 0.09, False)


def test_corrected_doublet_and_satellite_grouping_is_conservative():
    zero, primary = 0.28, 66.0

    def angle(lam):
        return zero + 2 * np.rad2deg(
            np.arcsin(lam * np.sin(np.deg2rad(primary / 2)) / KA)
        )

    peaks = [
        _peak(angle(KA2), 40),
        _peak(34.0, 20),
        _peak(angle(KB), 2),
        _peak(primary + zero, 100),
    ]
    args = {
        "wavelength": KA,
        "secondary_wavelength": KA2,
        "satellite_wavelength": KB,
        "zero_deg": zero,
    }
    keep, matches = group_wavelength_peaks(peaks, **args)
    assert keep == (peaks[1], peaks[3])
    assert {m.wavelength for m in matches} == {KA2, KB}
    assert all(abs(m.predicted_deg - m.observed_deg) < 1e-10 for m in matches)
    # A strong lower-angle line and a close pair of possible Kα2
    # companions cannot be removed unambiguously.
    ambiguous = [
        peaks[0],
        _peak(peaks[0].two_theta + 0.01, 20),
        _peak(angle(KB), 15),
        peaks[3],
    ]
    assert len(group_wavelength_peaks(ambiguous, **args)[0]) == 4
    with pytest.raises(ValueError, match="Secondary"):
        group_wavelength_peaks(peaks, wavelength=KA, secondary_wavelength=KA)
    with pytest.raises(ValueError, match="shorter"):
        group_wavelength_peaks(peaks, wavelength=KA, satellite_wavelength=KA2)


def _sample(
    a=4.18, shift=0.0, axial=0.0, doublet=True, missing=None, zero=0.0, jitter=0.0
):
    x = np.arange(12.0, 111.0, 0.01)
    y = 30 + 0.05 * x
    for n in range(1, 23):
        if n in (7, 15, missing):
            continue
        t = np.arcsin(KA * np.sqrt(n) / (2 * a))
        pos = (
            2 * np.rad2deg(t)
            + shift * np.cos(t)
            + axial / np.tan(2 * t)
            + zero
            + jitter * (-1) ** n
        )
        for lam, h in [(KA, 1200.0), (KA2, 600.0)] if doublet else [(KA, 1200.0)]:
            center = 2 * np.rad2deg(np.arcsin(lam / KA * np.sin(np.deg2rad(pos / 2))))
            delta = x - center
            u = (delta / (0.105 * (1 - 0.08 * np.sign(delta)))) ** 2
            y += h * (0.6 * np.exp(-4 * np.log(2) * u) + 0.4 / (1 + 4 * u))
    obs = y + np.random.default_rng(92).normal(size=x.size)
    return PowderPattern(x, obs, np.ones_like(obs))


def test_cubic_angular_terms_and_missing_line():
    pattern = _sample(shift=-0.075, axial=-0.003, missing=5)
    settings = {"a_start": 4.18, "wavelength": KA, "secondary_wavelength": KA2}
    raw = refine_cubic(pattern, **settings)
    fit = refine_cubic(pattern, **settings, displacement=True, axial=True)
    assert abs(raw.a_angstrom - 4.18) > 0.001
    assert fit.a_angstrom == pytest.approx(4.18, abs=5e-5)
    assert fit.displacement_deg == pytest.approx(-0.075, abs=0.0008)
    assert fit.axial_deg == pytest.approx(-0.003, abs=0.0005)
    assert fit.rms_deg < 0.001
    assert fit.jackknife_sd_angstrom > 0 and fit.local_sd_angstrom > 0
    assert 5 in fit.rejected_shells and "rejected_shells" in fit.warnings
    assert all(p.shell not in (5, 7, 15) for p in fit.lines)
    with pytest.raises(ValueError, match="shared"):
        check_cubic_scale(
            fit, calibration_shells=[1, 2], reference_a=4.18, reference_sd=0.0001
        )


def test_crossfit_disjoint_lines_and_uncertainty():
    scan = _sample(a=4.179, doublet=False)
    fit = refine_cubic(scan, a_start=4.18, wavelength=KA)
    assert fit.a_angstrom == pytest.approx(4.179, abs=0.00002)
    selected = [r.shell for r in fit.lines[::2]]
    settings = {
        "calibration_shells": selected,
        "reference_a": 4.18,
        "reference_sd": 0.0001,
    }
    transfer = check_cubic_scale(fit, **settings)
    assert not set(transfer.test_shells) & set(transfer.calibration_shells)
    assert transfer.test_a_before == pytest.approx(4.179, abs=0.00002)
    assert transfer.test_a_after == pytest.approx(4.18, abs=0.00002)
    assert transfer.propagated_sd >= 0.000099
    # Deliberately change a test spacing. No dependence of the correction
    # scale on the held-out measurements is allowed.
    lines = list(fit.lines)
    lines[1] = replace(lines[1], apparent_a_angstrom=4.175)
    check = check_cubic_scale(replace(fit, lines=tuple(lines)), **settings)
    assert check.scale == transfer.scale and check.test_a_after != transfer.test_a_after
    for invalid in ([1], [1, 1, 2], [1, 999], [p.shell for p in fit.lines]):
        with pytest.raises(ValueError, match="disjoint"):
            check_cubic_scale(fit, **{**settings, "calibration_shells": invalid})


def test_invalid_and_featureless_scans():
    x = np.linspace(12.0, 80.0, 3500)
    pattern = PowderPattern(x, np.zeros_like(x))
    for bad in [
        {"a_start": -1, "wavelength": KA},
        {"a_start": 4.0, "wavelength": np.inf},
        {"a_start": 4.0, "wavelength": KA, "secondary_wavelength": KA},
    ]:
        with pytest.raises(ValueError):
            refine_cubic(pattern, **bad)
    with pytest.raises(ValueError, match="Insufficient independent"):
        refine_cubic(pattern, a_start=4.0, wavelength=KA)


def test_cubic_and_index_commands(tmp_path):
    scan = _sample()
    path = tmp_path / "input.xye"
    scan.write(path)
    args = [str(path), "--wavelength", str(KA), "--secondary-wavelength", str(KA2)]
    out = tmp_path / "cell"
    assert (
        main(["xrd", "cubic", *args, "--a-start", "4.18", "--out-dir", str(out)]) == 0
    )
    payload = json.loads((out / "summary.json").read_text())
    assert payload["a_angstrom"] == pytest.approx(4.18, abs=0.00002)
    assert payload["observation"]["data_category"] == "synthetic"
    out = tmp_path / "index"
    assert (
        main(["xrd", "index", *args, "--out-dir", str(out), "--systems", "cubic"]) == 0
    )
    payload = json.loads((out / "summary.json").read_text())
    assert payload["possible_companions"] and payload["unfiltered_peaks"]
    assert payload["candidates"][0]["a"] == pytest.approx(4.18, abs=0.001)


def test_extra_angular_scatter_and_intercept():
    settings = {"a_start": 4.18, "wavelength": KA, "refine_zero": True, "axial": True}
    scan = _sample(doublet=False, zero=0.03, axial=0.005, jitter=0.002)
    local = refine_cubic(scan, **settings)
    fit = refine_cubic(scan, **settings, estimate_scatter=True)
    assert local.outlier_shells and len(fit.lines) == len(local.lines)
    assert fit.a_angstrom == pytest.approx(4.18, abs=0.0003)
    assert fit.zero_deg == pytest.approx(0.03, abs=0.004)
    assert fit.axial_deg == pytest.approx(0.005, abs=0.002)
    assert fit.displacement_deg == 0.0 and 0.001 < fit.angular_scatter_deg < 0.005
    assert fit.rms_deg < 0.003 and not fit.outlier_shells
    with pytest.raises(ValueError, match="constant zero"):
        refine_cubic(scan, **settings, displacement=True)
    with pytest.raises(ValueError, match="shared"):
        check_cubic_scale(
            fit, calibration_shells=[1, 2], reference_a=4.18, reference_sd=0.0001
        )


def test_transfer_respects_sample_groups_and_optics():
    def get(a, instrument="setup1"):
        return refine_cubic(
            _sample(a=a, doublet=False),
            a_start=4.18,
            wavelength=KA,
            instrument_id=instrument,
        )

    train = {"one": [get(4.178), get(4.179)], "two": [get(4.18)]}
    ref = {"reference_a": 4.18, "reference_sd": 0.00004}
    cal = CubicScaleCalibration.from_standards(train, **ref)
    target = get(4.181)
    assert cal.group_means_angstrom == pytest.approx([4.1785, 4.18], abs=0.00002)
    result = cal.apply(target, sample_id="three")
    assert result.a_angstrom == pytest.approx(4.181 * 4.18 / 4.17925, abs=0.00003)
    assert result.propagated_sd_angstrom > 0.0007
    assert result.standard_ids == ("one", "two")
    assert result.warnings == target.warnings
    with pytest.raises(ValueError, match="independent"):
        cal.apply(target, sample_id=" One ")
    with pytest.raises(ValueError, match="independent"):
        cal.apply(train["one"][1], sample_id="renamed")
    with pytest.raises(ValueError, match="Incompatible"):
        cal.apply(get(4.182, "setup2"), sample_id="other")
    for bad in (
        {"one": train["one"]},
        {**train, "new": []},
        {**train, "new": [train["two"][0]]},
        {**train, "two": [get(4.1782, None)]},
        {**train, "two": [get(4.1787, "other")]},
    ):
        with pytest.raises(ValueError):
            CubicScaleCalibration.from_standards(bad, **ref)
    with pytest.raises(ValueError, match="nonempty"):
        get(4.18, " ")


def test_cubic_external_calibration_cli(tmp_path, capsys):
    for label, a in [("A", 4.178), ("B", 4.179), ("C", 4.181)]:
        _sample(a=a, doublet=False).write(tmp_path / f"{label}.xye")
    file = tmp_path / "scales.json"
    file.write_text(
        json.dumps(
            {
                "instrument_id": "instrument1",
                "a_start": 4.18,
                "reference_a": 4.18,
                "reference_sd": 0.00004,
                "standards": [{"id": s, "patterns": [f"{s}.xye"]} for s in ("A", "B")],
            }
        )
    )
    args = [
        "xrd",
        "cubic",
        str(tmp_path / "C.xye"),
        "--wavelength",
        str(KA),
        "--a-start",
        "4.18",
        "--out-dir",
        str(tmp_path / "calibrated"),
        "--standards",
        str(file),
    ]
    with pytest.raises(SystemExit):
        main(args)
    assert "together" in capsys.readouterr().err
    args.extend(["--instrument-id", "instrument1", "--sample-id", "C"])
    assert main(args) == 0
    result = json.loads((tmp_path / "calibrated/summary.json").read_text())
    assert result["calibration"]["result"]["a_angstrom"] == pytest.approx(
        4.1825, abs=0.00004
    )
    assert set(result["calibration"]["sources"]) == {"A", "B"}
    assert result["a_angstrom"] == pytest.approx(4.181, abs=0.00003)
