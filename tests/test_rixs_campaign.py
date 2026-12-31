"""Gain-side physics, independence of held bins and chronological advisory commands."""
from pathlib import Path
import csv
import json
import numpy as np
import pytest
from mattercu.rixs import (
    thermal_factor,
    invert_balanced_line,
    fit_signed_counts,
    CampaignRule,
    replay_campaign,
    exposure_ticks,
    next_campaign_action,
    after_campaign_pilot,
    LineObservation,
)
from mattercu.rixs.scan.balance import _signed_bank, _sample
from mattercu.rixs.scan.counting import _bank
from mattercu.cli import main
from mattercu.constants import KB_MEV_PER_K

examples = Path(__file__).resolve().parents[1] / "examples"


def packet():
    return json.loads((examples / "rixs_campaign.json").read_text())


@pytest.mark.parametrize("temp,res", [(16, 46), (30, 67), (300, 60), (0, 60)])
def test_intrinsic_reciprocity_and_positive_loss_limit(temp, res):
    e = np.array([0.01, 1.0, 3.0, 10.0, 150.0, 300.0])
    if temp:
        kt = temp * KB_MEV_PER_K
        assert thermal_factor(0.0, temp) == pytest.approx(kt)
        assert np.allclose(thermal_factor(-e, temp), np.exp(-e / kt) * thermal_factor(e, temp))
    else:
        assert np.all(thermal_factor(-e, 0.0) == 0)
    assert np.all(thermal_factor(-e, temp, "no_gain") == 0.0)
    a, p = _signed_bank(res, temp, "balance")
    b, q = _bank(res, temp)
    assert np.allclose(a[:, :, 250:], b, rtol=1e-10, atol=1e-11)
    assert np.allclose(p, q)
    assert a[10, 15, 245] > 0.01


def test_exact_interpolation_and_invalid_inputs():
    a, _ = _signed_bank(67.0, 30.0, "balance")
    assert np.allclose(_sample(a, [-250, 0, 500]), a[:, :, [0, 250, 750]])
    for bad in ([-251, 0], [-1, -1, 30], [1.0, np.nan], [0.0, 501.0]):
        with pytest.raises(ValueError):
            _sample(a, bad)
    with pytest.raises(ValueError):
        thermal_factor([2], -1.0)
    with pytest.raises(ValueError):
        thermal_factor([2], 30.0, "bad")


def test_signed_and_masked_fit():
    with (examples / "rixs_balance.csv").open() as reader:
        rows = [r for r in csv.DictReader(reader) if r["scan_id"] == "demo0"]
    x, y = np.array([(float(r["loss_mev"]), float(r["intensity"])) for r in rows]).T

    def estimate(use, pred):
        return invert_balanced_line(
            [0.1], [x[use]], [y[use]], resolution_mev=60.0, temperature_k=30.0, predict_at=[pred]
        )[0]

    f = estimate(x > -300, x)
    assert abs(f.pole_mev - 116) < 4
    assert f.total.shape == y.shape and f.magnetic[x < 0].max() > 0.0
    keep = (x < 85) | (x >= 145)
    u = estimate(keep, x)
    y[~keep] += 300
    v = estimate(keep, x[keep])
    assert np.allclose(u.total[keep], v.total) and u.peak_mev == v.peak_mev


def test_count_fit_and_guard():
    doc = packet()
    row = doc["events"][0]
    kw = dict(resolution_mev=67, temperature_k=30)
    x = np.array(doc["loss_mev"])
    a = np.array(row["pilot_counts"])
    single = fit_signed_counts(x, a, **kw)
    batch = fit_signed_counts(x, np.array([a, a]), elastic_factor=[1.0, 1.0], **kw)
    assert np.allclose(batch.peak_mev, single.peak_mev[0])
    assert np.allclose(batch.shape.max(axis=1), 1.0)
    assert not fit_signed_counts(x, 0 * a, **kw).valid[0]
    for bad in (a + 0.3, -a, a[:3], a * np.nan):
        with pytest.raises(ValueError):
            fit_signed_counts(x, bad, **kw)
    with pytest.raises(ValueError):
        fit_signed_counts(x, a, **kw, axis_shift_mev=24)
    with pytest.raises(ValueError):
        fit_signed_counts(x, a, **kw, phonon_mev=-1)


def test_adaptive_exposure():
    rule = CampaignRule()
    assert exposure_ticks(rule, 0.0, 0.01, True) == rule.pilot_ticks
    assert exposure_ticks(rule, 75.0, 0.10, True) == rule.max_ticks
    assert exposure_ticks(rule, 0.0, 0.0, False) == rule.pilot_ticks
    assert exposure_ticks(rule, 0.0, 0.0, False, stop_on_invalid=False) == rule.max_ticks
    np.testing.assert_array_equal(
        exposure_ticks(rule, [np.nan], [np.inf], [False]),
        [rule.pilot_ticks],
    )
    np.testing.assert_array_equal(
        exposure_ticks(rule, [75.0, np.nan], [0.10, np.inf], [True, False]),
        [rule.max_ticks, rule.pilot_ticks],
    )
    with pytest.raises(ValueError):
        CampaignRule(pilot_ticks=0)
    with pytest.raises(ValueError):
        CampaignRule(gap_tolerance_mev=-1)
    with pytest.raises(ValueError):
        exposure_ticks(rule, 1.0, np.nan, True)
    with pytest.raises(ValueError):
        exposure_ticks(rule, np.inf, 0.01, True)
    with pytest.raises(ValueError):
        exposure_ticks(rule, [np.nan], [0.01], [False], stop_on_invalid=False)


def test_invalid_campaign_pilot_stops_for_review(tmp_path):
    d = packet()
    rule = CampaignRule(**d["rule"])
    h = np.array([p["H"] for p in d["points"]])
    row = d["events"][0]
    x = np.array(d["loss_mev"])
    pilot_act = next_campaign_action(
        h,
        {},
        rule=rule,
        monitor_mev=row["monitor_mev"],
        monitor_se_mev=row["monitor_se_mev"],
        reference_mev=row["reference_mev"],
        reference_se_mev=row["reference_se_mev"],
    )
    assert pilot_act.action == "pilot"
    dead_counts = np.zeros(len(x), dtype=int)

    # Default stop_on_invalid=True stops with 0 extra ticks and flags operator review
    stop_act, stop_fit = after_campaign_pilot(
        pilot_act,
        x,
        dead_counts,
        resolution_mev=d["resolution_mev"],
        temperature_k=d["temperature_k"],
        rule=rule,
    )
    assert not stop_fit.valid[0]
    assert stop_act.action == "review"
    assert stop_act.reason == "invalid_pilot_review"
    assert stop_act.ticks == 0

    # Opt-in stop_on_invalid=False preserves legacy cap extension
    cap_act, _ = after_campaign_pilot(
        pilot_act,
        x,
        dead_counts,
        resolution_mev=d["resolution_mev"],
        temperature_k=d["temperature_k"],
        rule=rule,
        stop_on_invalid=False,
    )
    assert cap_act.action == "top_up"
    assert cap_act.reason == "uncertain"
    assert cap_act.ticks == rule.max_ticks - rule.pilot_ticks

    # replay_campaign on a broken/zero-count pilot must not request a top-up to max_ticks
    dead_doc = packet()
    dead_doc["events"][0]["pilot_counts"] = [0] * len(x)
    visits, next_step = replay_campaign(dead_doc)
    first_scan_id = dead_doc["points"][0]["scan_id"]
    assert len(visits) == 1
    assert visits[0]["scan_id"] == first_scan_id
    assert visits[0]["status"] == "review"
    assert visits[0]["seconds"] == 30 * rule.pilot_ticks
    assert visits[0]["peak_mev"] is None
    assert visits[0]["peak_se_mev"] is None
    assert visits[0]["raw_peak_mev"] is not None and np.isfinite(visits[0]["raw_peak_mev"])
    assert visits[0]["raw_peak_se_mev"] is not None and np.isfinite(visits[0]["raw_peak_se_mev"])
    assert next_step["action"] != "top_up"

    # CLI replay on all-zero pilot must report review_count, valid_completed == 0, and blank/null peak_mev
    dead_path = tmp_path / "dead_campaign.json"
    dead_path.write_text(json.dumps(dead_doc), encoding="utf-8")
    dead_out = tmp_path / "dead_campaign_out"
    assert main(["rixs-scan", "campaign", str(dead_path), "--out", str(dead_out)]) == 0
    run_meta = json.loads((dead_out / "run.json").read_text(encoding="utf-8"))
    assert run_meta["completed"] == 1
    assert run_meta["valid_completed"] == 0
    assert run_meta["review_count"] == 1
    assert run_meta["review_ids"] == [first_scan_id]
    review_doc = json.loads((dead_out / "review.json").read_text(encoding="utf-8"))
    rev_visit = review_doc["tables"]["visits.csv"][0]
    assert rev_visit["status"] == "review"
    assert rev_visit["peak_mev"] is None
    assert rev_visit["peak_se_mev"] is None
    assert np.isfinite(rev_visit["raw_peak_mev"]) and np.isfinite(rev_visit["raw_peak_se_mev"])
    with (dead_out / "visits.csv").open(encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 1
    assert csv_rows[0]["peak_mev"] == ""
    assert csv_rows[0]["peak_se_mev"] == ""
    assert float(csv_rows[0]["raw_peak_mev"]) == pytest.approx(visits[0]["raw_peak_mev"])
    assert float(csv_rows[0]["raw_peak_se_mev"]) == pytest.approx(visits[0]["raw_peak_se_mev"])

    dead_doc["stop_on_invalid"] = False
    visits, step = replay_campaign(dead_doc)
    assert not visits and step["action"] == "top_up"
    assert step["additional_seconds"] == 30 * (rule.max_ticks - rule.pilot_ticks)
    dead_doc["stop_on_invalid"] = "false"
    with pytest.raises(ValueError, match="JSON boolean"):
        replay_campaign(dead_doc)


def test_advisory_prefix_and_cumulative_checks():
    d = packet()
    assert replay_campaign({**d, "events": []})[1]["action"] == "inspect"
    step = replay_campaign(d)[1]
    assert step["action"] == "top_up" and step["additional_seconds"] == 240
    assert replay_campaign({**d, "events": d["events"] + [{"scan_id": "bogus"}]})[1] == step
    first = d["events"][0]
    first.update(total_seconds=330, cumulative_counts=[0] * len(d["loss_mev"]))
    with pytest.raises(ValueError):
        replay_campaign(d)
    first["reference_mev"] = first["reference_se_mev"] = None
    assert replay_campaign(d)[1]["action"] == "reference"
    first["scan_id"] = "wrong"
    with pytest.raises(ValueError):
        replay_campaign(d)


def test_gap_check_and_required_return():
    h = np.arange(8) * 0.03
    item = LineObservation(95.0, np.array([0.2, 1.0, 0.5]))
    complete = {i: item for i in (0, 2, 4, 6, 7)}
    action = next_campaign_action(h, complete)
    assert action.index == 3 and action.reason == "blind_check" and action.action == "reference"
    complete[3] = item
    assert next_campaign_action(h, complete).action == "done"
    assert next_campaign_action(h, complete, required=[1]).index == 1
    complete[3] = LineObservation(122.0, item.shape)
    assert next_campaign_action(h, complete).reason == "fallback"


def test_cli_commands(tmp_path):
    out = tmp_path / "check"
    args = ["rixs-scan", "campaign", str(examples / "rixs_campaign.json"), "--out", str(out)]
    assert main(args) == 0
    assert json.loads((out / "run.json").read_text())["next_step"]["action"] == "top_up"
    with pytest.raises(SystemExit):
        main(args)
    b = tmp_path / "balanced"
    assert (
        main(
            [
                "rixs-scan",
                "invert",
                str(examples / "rixs_balance.csv"),
                "--model",
                "balanced",
                "--out",
                str(b),
            ]
        )
        == 0
    )
    with (b / "sensitivity.csv").open(encoding="utf-8-sig") as f:
        assert {r["model"] for r in csv.DictReader(f)} == {"positive_only", "no_gain"}
    with pytest.raises(SystemExit):
        main(
            [
                "rixs-scan",
                "invert",
                str(examples / "rixs_unpaired.csv"),
                "--model",
                "balanced",
                "--out",
                str(b.parent / "bad"),
            ]
        )
