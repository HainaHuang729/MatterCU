"""Independent checks of calibration, error propagation and causal CLI use."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from mattercu.cli import main
from mattercu.rixs import (
    PairCalibration,
    calibrate_pair,
    combine_references,
    fit_joint_pairs,
    magnetic_shapes,
    pilot_review,
    pilot_target,
)


def make_reference(z=0.0, c=2.0, gain=1.05):
    x = np.arange(-160.0, 161.0, 4.0)

    def counts(mu, n):
        y = np.exp(-4 * np.log(2) * ((x - mu) / 67.0) ** 2)
        return np.rint(y * n / y.sum())

    return x, counts(z, 1.0e5), counts(c, gain * 1.0e5)


def standard(**kwargs):
    return calibrate_pair(*make_reference(**kwargs), resolution_mev=67.0)


def sample(c=2.0, gain=1.05):
    x = np.arange(1.0, 405.0, 10.0)
    s = magnetic_shapes(105.0, 100.0, 67.0, 30.0, x)[0]
    y = 3000.0 * (0.08 + 0.8 * np.exp(-4 * np.log(2.0) * (x / 67.0) ** 2) + 0.0002 * x)
    return x, np.rint(1400 * s + y), np.rint(gain * np.interp(x - c, x, y))


@pytest.mark.parametrize("c,gain", [(2.0, 1.05), (-2.0, 0.95), (0.0, 1.0)])
def test_joint_recovers_sign_and_scale(c, gain):
    ref = standard(c=c, gain=gain)
    assert abs(float(ref.control_zero_mev[0]) - c) < 0.02
    assert abs(float(ref.ratio[0]) - gain) < 0.001
    for free in (False, True):
        f = fit_joint_pairs(*sample(c, gain), ref, resolution_mev=67, temperature_k=30.0, free_ratio=free)
        assert f.valid[0] and abs(f.ratio[0] - gain) < 0.002
        assert abs(f.pole_mev[0] - 105) < 0.35 and abs(f.gamma_mev[0] - 100) < 0.5
        assert 0 < f.calibration_se_mev[0] < f.peak_se_mev[0]
        assert 0 < f.calibration_shape_se[0] < f.shape_se[0]


def test_external_uncertainty_and_weak_data():
    x, a, b = sample()
    ref = standard()
    f = fit_joint_pairs(x, [a, 9 * a], [b, 9 * b], ref, resolution_mev=67, temperature_k=30)
    assert f.peak_se_mev[0] > f.peak_se_mev[1] > f.peak_se_mev[0] / 3.0
    none = np.zeros_like(a)
    assert not fit_joint_pairs(x, none, none, ref, resolution_mev=67, temperature_k=30).valid[0]
    assert not fit_joint_pairs(x, a, none, ref, resolution_mev=67, temperature_k=30).valid[0]


@pytest.mark.parametrize("failure", ["flat", "low", "asymmetric", "missing", "fraction", "wing", "gain"])
def test_bad_reference_rejected(failure):
    x, a, b = make_reference()
    if failure == "flat":
        a[:] = 100.0
    if failure == "low":
        a = np.floor(a / 100.0)
    if failure == "asymmetric":
        b[40:] += 100.0
    if failure == "missing":
        b = b[1:]
    if failure == "fraction":
        a[4] = 0.2
    if failure == "wing":
        x = x[40:]
        a = a[40:]
        b = b[40:]
    if failure == "gain":
        b *= 2
    with pytest.raises(ValueError):
        calibrate_pair(x, a, b, resolution_mev=67)


def test_combine_current_references():
    a, b = standard(), standard(c=4.0)
    r = combine_references([a, b], [3, 9])
    assert abs(r.control_zero_mev[0] - 3.5) < 0.03
    assert r.zero_se_mev[0] < a.zero_se_mev[0]
    with pytest.raises(ValueError):
        combine_references([a, b], [0.0, 3.0])
    with pytest.raises(ValueError):
        combine_references([a, standard(c=-3.0)], [1, 1])
    with pytest.raises(ValueError):
        fit_joint_pairs(
            *sample(), PairCalibration(1, 8, 0.1, 0.1, 1, 0.01), temperature_k=30, resolution_mev=67
        )


def test_pilot_stopping_review_and_limits():
    assert pilot_target(3, 5, 0.02, 3, 0.01, True, allocation=0.6) == 5
    assert pilot_target(3, 15, 0.02, 3, 0.01, False, allocation=0.6) == 3
    assert pilot_target(3, 15, 0.02, 3, 0.01, False, allocation=0.6, on_invalid="cap") == 12
    assert pilot_review(40, 3, 0.02, True, 90, 2, True)
    assert not pilot_review(50, 3, 0.02, True, 51, 2, True)
    with pytest.raises(ValueError):
        pilot_target(3, 15, 0.02, 3, 0.01, False, allocation=0.6, on_invalid="unknown")
    with pytest.raises(ValueError):
        pilot_target(3, 2, 0.02, 3, 0.01, True, allocation=0.6)
    with pytest.raises(ValueError):
        pilot_target(12, 2, 0.02, 1, 0.01, True, allocation=0.6)


def test_invalid_pilot_stops_instead_of_burning_cap(tmp_path):
    targets_stop = pilot_target(
        3, [5.0, 15.0], [0.02, 0.02], [3.0, 3.0], [0.01, 0.01], [True, False], allocation=0.6
    )
    np.testing.assert_array_equal(targets_stop, [5, 3])
    targets_cap = pilot_target(
        3, [5.0, 15.0], [0.02, 0.02], [3.0, 3.0], [0.01, 0.01], [True, False], allocation=0.6, on_invalid="cap"
    )
    np.testing.assert_array_equal(targets_cap, [5, 12])

    # Invalid rows with NaN/Inf uncertainties must not crash under on_invalid="stop"
    nan_stop = pilot_target(
        3, [np.nan], [np.inf], [0.1], [0.01], [False], allocation=0.6, on_invalid="stop"
    )
    np.testing.assert_array_equal(nan_stop, [3])
    mixed_stop = pilot_target(
        3,
        [5.0, np.nan],
        [0.02, np.inf],
        [3.0, np.nan],
        [0.01, np.inf],
        [True, False],
        allocation=0.6,
        on_invalid="stop",
    )
    np.testing.assert_array_equal(mixed_stop, [5, 3])
    with pytest.raises(ValueError):
        pilot_target(3, [np.nan], [0.02], [0.1], [0.01], [True], allocation=0.6, on_invalid="stop")
    with pytest.raises(ValueError):
        pilot_target(3, [np.nan], [np.inf], [0.1], [0.01], [False], allocation=0.6, on_invalid="cap")

    # End-to-end CLI pilot mode: dead/zero-count pilot must stop at pair 3 for review, not burn max_pairs=12
    with open(fixture_path("pilot"), encoding="utf-8") as h:
        pilot_rows = list(csv.DictReader(h))
    dead_pilot = tmp_path / "dead_pilot.csv"
    with dead_pilot.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(pilot_rows[0]))
        w.writeheader()
        w.writerows([dict(r, counts=0, control_counts=0) for r in pilot_rows])
    out = tmp_path / "dead_out"
    cmd = [
        "rixs-scan",
        "next",
        fixture_path("line"),
        "--mode",
        "pilot",
        "--pilot-pairs",
        "3",
        "--allocation",
        "0.55",
        "--standards",
        fixture_path("standard"),
        "--frames",
        str(dead_pilot),
        "--out",
        str(out),
    ]
    assert main(cmd) == 0
    decision = json.loads((out / "decision.json").read_text())
    first_id = pilot_rows[0]["scan_id"]
    assert first_id in decision["review"]
    assert decision["scan_id"] != first_id  # Did not schedule more pairs on the broken spot
    with (out / "measurements.csv").open(encoding="utf-8-sig") as h:
        meas = {r["scan_id"]: r for r in csv.DictReader(h)}
    assert meas[first_id]["state"] == "review"
    assert int(meas[first_id]["through_pair"]) == 3


def fixture_path(name):
    return str(Path(__file__).resolve().parents[1] / "examples" / ("rixs_joint_" + name + ".csv"))


def test_pilot_next_reference_and_causal_prefix(tmp_path):
    def step(name, *extra):
        out = tmp_path / name
        cmd = [
            "rixs-scan",
            "next",
            fixture_path("line"),
            "--mode",
            "pilot",
            "--pilot-pairs",
            "3",
            "--allocation",
            "0.55",
            *extra,
            "--out",
            str(out),
        ]
        assert main(cmd) == 0
        return json.loads((out / "decision.json").read_text())

    d = step("first")
    assert d["action"] == "reference" and d["additional_pairs"] == 0
    ref = ["--standards", fixture_path("standard")]
    frames = ["--frames", fixture_path("pilot")]
    assert step("start", *ref)["additional_pairs"] == 3
    d = step("second", *ref, *frames)
    assert d["through_pair"] == 4 and d["additional_pairs"] == 1
    assert d["live_seconds_each_channel"] == 30
    shift = step("request", *ref, *frames, "--refresh")
    assert shift["action"] == "reference" and shift["reference_before_pair"] == 4
    assert shift["additional_pairs"] == 0
    r = tmp_path / "new.csv"
    with open(ref[1], encoding="utf-8") as h:
        records = list(csv.DictReader(h))
    with r.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=[*records[0], "first_pair"])
        w.writeheader()
        for j in (1, 4):
            w.writerows([dict(row, first_pair=j) for row in records])
    newer = step("ready", "--standards", str(r), *frames, "--refresh")
    assert newer["action"] == "expose" and newer["through_pair"] == d["through_pair"]
    assert (tmp_path / "ready/measurements.csv").read_bytes() == (
        tmp_path / "second/measurements.csv"
    ).read_bytes()
    with pytest.raises(SystemExit):
        step("bad", *frames)
    with pytest.raises(SystemExit):
        step("omit", *ref, "--line-tolerance-mev", "5")
    with pytest.raises(SystemExit):
        step("wrong", *ref, *frames, "--pilot-pairs", "4")
