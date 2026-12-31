"""Counting, causal exposure, motion accounting and offline partial histories."""
import csv
import json
import numpy as np
import pytest
from mattercu.cli import main
from mattercu.rixs import (
    fit_count_pairs,
    ExposureRule,
    LineObservation,
    next_line_point,
    next_look,
    stop_mask,
    TimeCosts,
    compute_dynamical_magnetic_rixs,
)


def pair(w=110.0, g=95.0, resolution=67.0):
    x = np.linspace(3.0, 410.0, 40)
    mag = compute_dynamical_magnetic_rixs(
        x * 0.001, w, g, temperature_k=30.0, instrument_fwhm_ev=resolution * 0.001
    )["convolved_intensity"]
    mag /= mag.max()
    ctrl = np.rint(5.0e3 * (0.2 + x / 800 + np.exp(-4 * np.log(2) * (x / resolution) ** 2)))
    signal = np.rint(mag * 2800)
    return x, ctrl + signal, ctrl


@pytest.mark.parametrize("w,g,res", [(75, 120, 67), (110, 95, 67), (137, 79, 46), (84, 58, 52)])
def test_paired_estimator_against_full_mattercu(w, g, res):
    x, a, b = pair(w, g, res)
    ans = fit_count_pairs(x, [a, 4 * a], [b, 4 * b], resolution_mev=res, temperature_k=30.0)
    assert np.all(ans.valid)
    np.testing.assert_allclose(ans.pole_mev, w, atol=0.35)
    np.testing.assert_allclose(ans.gamma_mev, g, atol=0.6)
    np.testing.assert_allclose(ans.peak_se_mev[0], 2 * ans.peak_se_mev[1], rtol=0.01)
    np.testing.assert_allclose(ans.shape_se[0], 2 * ans.shape_se[1], rtol=0.01)
    axis = np.arange(0.0, 400.0, 0.1)
    ref = compute_dynamical_magnetic_rixs(
        axis * 0.001, w, g, temperature_k=30.0, instrument_fwhm_ev=res * 0.001
    )["convolved_intensity"]
    np.testing.assert_allclose(ans.peak_mev, axis[ref.argmax()], atol=0.3)
    np.testing.assert_allclose(ans.shape(res, 30.0, x)[0], (a - b) / (a - b).max(), atol=0.0015)


@pytest.mark.parametrize("fault", ["negative", "fraction", "nan", "reversed", "short", "unequal", "too_hot"])
def test_bad_counts(fault):
    x, a, b = pair()
    if fault == "negative":
        a[3] = -1.0
    if fault == "fraction":
        b[2] += 0.1
    if fault == "nan":
        b[2] = np.nan
    if fault == "reversed":
        x = x[::-1]
    if fault == "unequal":
        a = a[1:]
    if fault == "short":
        x, a, b = x[:11], a[:11], b[:11]
    with pytest.raises(ValueError):
        fit_count_pairs(x, a, b, resolution_mev=67.0, temperature_k=451.0 if fault == "too_hot" else 30.0)


def test_background_only_never_ready():
    x, _, b = pair()
    q = fit_count_pairs(x, b, b, resolution_mev=67.0, temperature_k=30.0)
    assert not q.valid[0]


def test_no_future_or_uncertain_stops():
    rule = ExposureRule(4.0, 0.028)
    pk = np.array([72.0, 74.0, 75.0, 74.0, 73.0, 73.0, 90.0])
    se = np.array([5.0, 3.0, 3.0, 3.0, 1.0, 2.0, 1.0])
    ss = np.full(7, 0.02)
    v = np.array([1, 1, 0, 1, 1, 1, 1])
    change = np.array([0, 0.01, 0.01, 0.01, 0.10, 0.01, 0.01])
    stop = stop_mask(pk, se, ss, v, change, rule)
    assert np.where(stop)[0].tolist() == [5]
    for n in range(1, 8):
        t = stop_mask(pk[:n], se[:n], ss[:n], v[:n], change[:n], rule)
        np.testing.assert_array_equal(t, stop[:n])
    assert next_look(1, 25, 0.01, True, rule) == 4
    assert next_look(2, 5, 0.01, True, rule) == 4
    assert next_look(3, 20, 0.05, False, rule) == 4
    assert next_look(12, 5, 0.08, True, rule) == 12


def test_probe_and_anomaly():
    h = np.arange(1, 10) * 0.04
    r = LineObservation(90.0, np.array([0.2, 1.0, 0.5]))
    observed = {}

    def take(**kw):
        return next_line_point(h, observed, tolerance_mev=5, **kw)

    for i in range(0, 9, 2):
        assert take() == (i, "forward")
        observed[i] = r
    probe, reason = take()
    assert reason == "blind_check" and probe not in observed
    observed[probe] = r
    assert take() == (None, "interpolate")
    assert take(required=(7,)) == (7, "required")
    observed[probe] = LineObservation(110.0, r.shape)
    assert take()[1] == "fallback"
    observed[probe] = LineObservation(90.0, r.shape, False)
    assert take()[1] == "fallback"


def test_costs_hand_check():
    c = TimeCosts()
    t = c.seconds(pairs=8, reads=4, points=3, degrees=11.0, reversals=1, decisions=5, samples=1, lines=2)
    assert t == 8 * 60 + 4 * 10 + 3 * 20 + 5.5 + 15 + 5 + 600 + 120 + 2 * 60
    with pytest.raises(ValueError):
        TimeCosts(reversal_s=-1)
    with pytest.raises(ValueError):
        next_line_point([0, 0, 1], {})


def test_time_costs_alignment_and_beamline_realistic():
    base = TimeCosts()
    assert base.align_per_point_s == 0.0
    with_align = TimeCosts(align_per_point_s=900.0)
    kw = dict(pairs=8, reads=4, points=3, degrees=11.0, reversals=1, decisions=5, samples=1, lines=2)
    assert with_align.seconds(**kw) == base.seconds(**kw) + 3 * 900.0

    # Vectorized point counts
    pts = np.array([2, 5])
    np.testing.assert_allclose(
        with_align.seconds(**{**kw, "points": pts}),
        base.seconds(**{**kw, "points": pts}) + pts * 900.0,
    )

    real = TimeCosts.beamline_realistic()
    assert real.align_per_point_s == 15.0 * 60.0
    assert real.change_line_s == 20.0 * 60.0
    assert real.live_pair_s == 2.0 * 60.0
    expected = (
        8 * 120.0
        + 4 * 10.0
        + 3 * (20.0 + 900.0)
        + 5.5
        + 15.0
        + 5.0
        + 600.0
        + 1200.0
        + 2 * 60.0
    )
    assert real.seconds(**kw) == pytest.approx(expected)

    custom = TimeCosts.beamline_realistic(align_min=10.0, arm_move_min=25.0, frame_s=30.0)
    assert custom.align_per_point_s == 600.0
    assert custom.change_line_s == 1500.0
    assert custom.live_pair_s == 60.0

    with pytest.raises(ValueError):
        TimeCosts(align_per_point_s=-1.0)
    with pytest.raises(ValueError):
        TimeCosts.beamline_realistic(align_min=-5.0)
    with pytest.raises(ValueError):
        TimeCosts.beamline_realistic(arm_move_min=-1.0)
    with pytest.raises(ValueError):
        TimeCosts.beamline_realistic(frame_s=0.0)


def save(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def demo(tmp_path):
    p = tmp_path / "points.csv"
    save(
        p,
        [
            dict(
                scan_id=f"Q{i}",
                H=0.1 + i * 0.02,
                K=0,
                L=0.3,
                sample="test",
                series_id="path",
                temperature_k=30,
                resolution_mev=67,
            )
            for i in range(6)
        ],
    )
    return p


def test_cli_partial_recommendations(tmp_path):
    base = ["rixs-scan", "next", str(demo(tmp_path)), "--line-tolerance-mev", "5"]

    def invoke(name, *opts):
        out = tmp_path / name
        assert main([*base, *opts, "--out", str(out)]) == 0
        return json.loads((out / "decision.json").read_text())

    assert invoke("first")["scan_id"] == "Q0"
    x, a, b = pair()
    src = tmp_path / "frames.csv"
    data = []
    for n in (1, 2):
        data.extend(
            dict(scan_id="Q0", pair=n, loss_mev=u, counts=s, control_counts=t) for u, s, t in zip(x, a, b)
        )
        save(src, data)
        decision = invoke(f"at{n}", "--frames", str(src))
        assert decision["scan_id"] == ("Q0" if n == 1 else "Q2")
        assert decision["live_seconds_each_channel"] == 30.0
    with pytest.raises(SystemExit):
        invoke("first")
    with pytest.raises(SystemExit):
        invoke("bad", "--fixed-pairs", "3")
    with pytest.raises(SystemExit):
        invoke("unknown", "--required", "Q9")


def test_cli_invalid_at_cap_is_not_accepted(tmp_path):
    path = demo(tmp_path)
    x, _, b = pair()
    rows = [
        dict(scan_id=f"Q{i}", pair=12, loss_mev=u, counts=t, control_counts=t)
        for i in range(6)
        for u, t in zip(x, b)
    ]
    src = tmp_path / "null.csv"
    save(src, rows)
    out = tmp_path / "result"
    assert main(["rixs-scan", "next", str(path), "--frames", str(src), "--out", str(out)]) == 0
    result = json.loads((out / "decision.json").read_text())
    assert result["action"] == "review" and len(result["review"]) == 6
    assert result["interpolated"] == [] and result["additional_pairs"] == 0
