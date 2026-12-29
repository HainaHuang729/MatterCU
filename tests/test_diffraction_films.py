"""Film cell inference, paired transfer controls and optional public-data replay."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from mattercu.diffraction import PowderPattern, fit_film_reflection

# The replays live outside the installed package. Keep the path change local
# so the console pytest entry point and python -m pytest see the same modules.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.diffraction import (
        joint_nickelate,
        oxygen_sensitivity,
        oxygen_series,
        prnio2,
        prnio2_cluster,
        strained_films,
    )
    from benchmarks.diffraction.nickelate_curves import (
        GRID,
        SAMPLES,
        SampleProbes,
        normalized_rixs,
    )


def test_film_peak_and_angular_floor():
    c = 20.8
    pos = 2 * np.rad2deg(np.arcsin(3 * 1.5406 / c)) + 0.04
    x = np.linspace(23, 28, 501)
    y = 37.0 - 3 * (x - 25.0) + 83 * np.exp(-4 * np.log(2) * ((x - pos) / 0.58) ** 2)
    curve = PowderPattern(x, y, np.full_like(x, 0.8))
    settings = {
        "order": 6,
        "window_deg": (24, 27),
        "wavelength": 1.5406,
        "source_id": "film",
        "zero_deg": 0.04,
    }
    best = fit_film_reflection(curve, **settings, angle_floor_deg=0.02)
    assert best.center_deg == pytest.approx(pos, abs=1e-6)
    assert best.cell.values[0] == pytest.approx(c, abs=1e-6)
    assert best.fwhm_deg == pytest.approx(0.58, abs=1e-5)
    assert (
        best.cell.data_category == "unverified_prediction"
        and best.input_category == "synthetic"
    )
    assert best.cell.names == ("c",)
    sd = c * np.deg2rad(0.02) / (2 * np.tan(np.deg2rad((pos - 0.04) / 2)))
    assert np.sqrt(best.cell.covariance[0, 0]) == pytest.approx(sd, rel=0.01)
    for bad in [
        {"angle_floor_deg": 0.0},
        {"order": 0},
        {"window_deg": (25, 25.01)},
        {"order": 2.5},
    ]:
        with pytest.raises(ValueError):
            fit_film_reflection(curve, **{**settings, "angle_floor_deg": 0.02, **bad})


def test_film_rejects_truncated_peak_and_gaps():
    x = np.linspace(23.0, 27.0, 201)
    y = np.exp(-(((x - 25) / 0.3) ** 2))
    for mask in (x < 25.05, abs(x - 25) > 0.3):
        with pytest.raises(ValueError, match="truncated|Gaps"):
            fit_film_reflection(
                PowderPattern(x[mask], y[mask]),
                order=6,
                window_deg=(23.0, 27.0),
                wavelength=1.54,
                source_id="one",
                angle_floor_deg=0.02,
            )


def _probes():
    return {
        label: SampleProbes(label, 20.4 + 0.1 * i, 0.015, 852.5 + 0.03 * i)
        for i, label in enumerate(SAMPLES)
    }


def _curves():
    return {
        label: np.column_stack([GRID, np.exp(-(((GRID - 1.0 - i * 0.09) / 0.2) ** 2))])
        for i, label in enumerate(SAMPLES)
    }


def test_entire_withheld_film_and_identity_invariance(tmp_path):
    probes, curves = _probes(), _curves()
    a = joint_nickelate.evaluate(probes, curves, output=tmp_path)
    for label, row in a["folds"].items():
        assert set(row["training"]) == set(SAMPLES) - {label}
        check = row["mode_c_check"]
        assert check["xas"]["xrd_source_id"] is None
        assert check["joint"]["xrd_source_id"] == label + "/Fig3f"
        assert (
            check["xas"]["independent_source_ids"]
            == check["joint"]["independent_source_ids"]
        )
        assert abs(check["joint"]["quadrature_difference"]) < 0.02
    # Arbitrarily changing all target intensities may affect the score but
    # cannot change either arm's predicted curve or its reference weights.
    target = SAMPLES[0]
    before = np.loadtxt(
        tmp_path / f"{target}-predictions.csv", delimiter=",", skiprows=1
    )
    curves[target][:, 1] = np.linspace(1.0, 5.0, len(GRID))
    b = joint_nickelate.evaluate(probes, curves, output=tmp_path)
    after = np.loadtxt(
        tmp_path / f"{target}-predictions.csv", delimiter=",", skiprows=1
    )
    np.testing.assert_array_equal(before[:, 2:], after[:, 2:])
    assert a["folds"][target]["scores"] != b["folds"][target]["scores"]
    with pytest.raises(ValueError, match="identifier"):
        joint_nickelate.evaluate({**probes, target: probes[SAMPLES[1]]}, curves)
    with pytest.raises(ValueError, match="excluding"):
        joint_nickelate.predict(
            probes[target], {s: (probes[s], curves[s]) for s in SAMPLES[:2]}
        )


def test_equal_cells_and_mismatched_or_missing_probes():
    first, second, target = [replace(v, c=20.0) for v in _probes().values()]
    weights, _ = joint_nickelate._weights(
        target, first, second, xas_sd=0.10, cell_floor=0.05
    )
    assert weights["xas"] == pytest.approx(weights["joint"])
    assert weights["xrd"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="same available"):
        joint_nickelate._weights(
            replace(target, xas_centroid=None),
            first,
            second,
            xas_sd=0.10,
            cell_floor=0.05,
        )
    with pytest.raises(ValueError, match="different film IDs"):
        joint_nickelate._weights(first, first, second, xas_sd=0.10, cell_floor=0.05)


def test_spectral_support_and_normalization():
    curve = _curves()["SC2"]
    assert trapezoid(normalized_rixs(curve), GRID) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="support"):
        normalized_rixs(curve[1:])
    with pytest.raises(ValueError, match="nonnegative"):
        normalized_rixs(curve * [1.0, -1.0])
    x = np.arange(-500.0, 1000.0, 5.0)
    intensity = np.exp(-0.5 * ((x - 170.0) / 45) ** 2)
    grid = np.arange(110, 351, 5.0)
    scaled = prnio2._shape(x, intensity, grid, 1.1, 34.0, 40.0)
    assert trapezoid(scaled, grid / 1000) == pytest.approx(1.0)
    assert grid[np.argmax(scaled)] == pytest.approx(187, abs=2.5)
    with pytest.raises(ValueError, match="resolution"):
        prnio2._shape(x, intensity, grid, 1.3, 34.0, 40.0)
    with pytest.raises(ValueError, match="support"):
        prnio2._shape(x, intensity, x, 1.0, 34.0, 40.0)


def test_hypothesis_control_and_cross_sample_isolation():
    spectra = np.arange(-500.0, 1000.0, 5.0)
    signal = np.exp(-0.5 * ((spectra - 170.0) / 45) ** 2)
    f = prnio2._scale(1.0, 1.0)
    assert set(f.values()) == {1.0}
    f = prnio2._scale(0.99, 0.991)
    assert 1 < f["half_transferred"] < f["inverse_tenth"]
    scan = (spectra, signal)
    _, a = prnio2._test(scan, scan, f, (110, 350))
    _, b = prnio2._test(scan, (spectra, signal[::-1]), f, (110, 350))
    np.testing.assert_array_equal(a[:, 2:], b[:, 2:])
    assert not np.allclose(a[:, 1], b[:, 1])
    # With J2=0 the two zone boundaries have the same spin-wave energy.
    assert prnio2._spin_wave(65.0, 0.0)[11] == pytest.approx(2 * 1.18 * 65.0)


def test_frozen_cluster_responds_only_to_cell_and_geometry():
    hits = {
        "substrate_001": {"spacing_a": 3.92},
        "substrate_002": {"spacing_a": 3.92},
        "film_001": {"apparent_c_a": 3.281},
        "film_002": {"apparent_c_a": 3.281, "local_sd_a": 0.003},
    }
    checks = [{"q": (0.31, 0.0), "header": "h0_Th41"}]
    ref, spread, meta = prnio2_cluster.predict(hits, checks)
    np.testing.assert_allclose(ref["unchanged"], ref["volume"], atol=1e-11)
    np.testing.assert_allclose(
        ref["centered_marginal"], ref["volume_marginal"], atol=1e-11
    )
    assert meta["working_sd_log_length"] > 0 and np.max(spread) > 0
    hits["film_002"]["apparent_c_a"] = 3.311
    updated, _, _ = prnio2_cluster.predict(hits, checks)
    for key, y in updated.items():
        np.testing.assert_allclose(trapezoid(y, prnio2_cluster.LOSS, axis=-1), 1.0)
        if key in ("in_plane", "unchanged", "order_001"):
            np.testing.assert_allclose(y, ref[key], rtol=1e-12, atol=1e-13)
    assert not np.allclose(updated["volume"], ref["volume"])
    with pytest.raises(ValueError, match="incidence"):
        prnio2_cluster.predict(hits, [{"q": (0.3, 0.3), "header": "unknown"}])


def test_no_implicit_public_data_downloads(tmp_path):
    wrong = tmp_path / "other.pdf"
    wrong.write_bytes(b"other version")
    with pytest.raises(ValueError, match="Expected"):
        prnio2.run(wrong, wrong, tmp_path / "no")
    for module in (joint_nickelate, strained_films, oxygen_series):
        with pytest.raises(ValueError, match="Expected"):
            module.run(wrong, tmp_path / "no")
    assert not (tmp_path / "no").exists()


@pytest.mark.skipif(
    not os.getenv("MATTERCU_FILM_DATA"),
    reason="set MATTERCU_FILM_DATA to pinned source files",
)
def test_published_film_replays(tmp_path):
    data = Path(os.environ["MATTERCU_FILM_DATA"])
    a = joint_nickelate.run(data / "lpno.pdf", tmp_path / "lpno")
    assert len(a["folds"]) == 3 and len(a["xrd_label_permutations"]) == 6
    assert a["aggregate"]["joint"]["mean_rmse_per_eV"] == pytest.approx(
        0.07932, abs=0.0001
    )
    b = strained_films.run(data / "la214.pdf", tmp_path / "la214")
    assert b["mean_rmse_per_eV"]["xrd"] == pytest.approx(0.73394, abs=0.0001)
    c = prnio2.run(data / "pno.zip", data / "pr-diamond.pdf", tmp_path / "prno")
    assert len(c["column_checks"]) == 32 and c[
        "substrate_strain_percent"
    ] == pytest.approx(-0.893, abs=0.002)
    assert (
        c["author_spin_wave_mae_meV"]["no_shift"]
        < c["author_spin_wave_mae_meV"]["inverse_tenth"]
    )
    dd = c["local_cluster_dd"]["mean"]
    assert dd["volume"]["mean_rmse_per_eV"] == pytest.approx(0.80273, abs=0.0001)
    assert dd["unchanged"]["centroid_mae_meV"] == pytest.approx(174.31, abs=0.1)
    assert (
        len((tmp_path / "prno" / "matched_rixs.csv").read_text().splitlines()) == 21486
    )
    d = oxygen_series.run(data / "oxygen.pdf", tmp_path / "oxygen")
    assert d["settings"]["orders"] == [6, 10, 12] and set(d["films"]) == {"#1", "#2"}
    assert d["delta_c_2_minus_1_a"] == pytest.approx(0.01242, abs=0.0001)
    assert d["working_sd_delta_a"] > abs(d["delta_c_2_minus_1_a"])
    for label, row in d["films"].items():
        assert d["folds"][label]["training"] != label and row["dd_marker_points"] == 17
        assert abs(row["dd_fit"]["area"] - row["fig_2h_approximate_area"]) < 0.3

    sensitivity = oxygen_sensitivity.run(tmp_path / "oxygen")
    independent, moderate, shared = sensitivity["correlations"]
    assert independent["spin"]["point"] == pytest.approx(
        d["mean"]["c_scaled"]["spin_rmse_per_eV"]
    )
    assert independent["dd"]["point"] == pytest.approx(
        d["mean"]["c_scaled"]["dd_rmse_arb"]
    )
    assert independent["spin"]["scenario_fraction_lower_error"] == pytest.approx(
        0.391, abs=0.002
    )
    assert independent["spin"]["matched_spread_change_percent"] == pytest.approx(
        -2.07, abs=0.01
    )
    assert independent["dd"]["matched_spread_change_percent"] > 2
    assert (
        independent["log_ratio_sd"] > moderate["log_ratio_sd"] > shared["log_ratio_sd"]
    )
    assert shared["spin"]["scenario_fraction_lower_error"] > 0.75
    with pytest.raises(ValueError, match="numbered-film"):
        oxygen_sensitivity.run(tmp_path / "la214")
