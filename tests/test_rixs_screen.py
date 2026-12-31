"""Screenshots, status gates and the independent-frame policy. No network or device."""
import io
from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pytest
from mattercu.rixs import inspect_screen, advise_screens
from mattercu.rixs.scan.screen_read import captions
from mattercu.rixs.scan.screen_policy import policy, choose_next
from mattercu.rixs.scan.cli.alignment import run_screen


def tokens(*rows):
    return [
        dict(text=v, box=[0.05, i * 0.06, 0.85, i * 0.06 + 0.04], score=1)
        for i, v in enumerate(rows)
    ]


def shot(theta, idx, n=12000, s=90):
    f = dict(
        th=theta,
        frame=idx,
        counts=n,
        seconds=s,
        complete=True,
        independent=True,
        running=False,
        mean_i0=1,
        window="w",
    )
    return dict(theta=theta, kind="raw", fields=f, flags=[], usable=True, sha=str(idx))


def png():
    image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    image.new("RGB", (450, 560)).save(buf, "PNG")
    return buf.getvalue()


def scan():
    return [
        shot(t, j, n)
        for j, (t, n) in enumerate(
            zip([12, 12, 18, 18, 12, 18], [12150, 12200, 4810, 4890, 12300, 4840])
        )
    ]


def lines(t):
    return tokens(
        t,
        "Frame = 51",
        "ROI counts = 16204",
        "Exposure = 90 s",
        "Status = Complete",
        "Independent frame",
        "Mean I0 = 0.94",
        "Window ID = W4",
    )


def test_experimental_layout():
    ts = tokens(
        "TPS blue magpie V4b",
        "AGS: 913.998 eV, tth = 150.0 °",
        "x = -0.785 mm, y = -0.618 mm, z = 2.880 mm, th offset = -5.5°",
        "th = 87.14°, T = 269.9 K",
        "lo = 5.76e-08 Amp, Iph = -7.59e-07 Amp",
        "Taking RIXS data ... 5/6 ; remaining time = 5 mins 55 secs",
        "macro line [40] : rixs 300 6",
    )
    e = inspect_screen(png(), 87.14, tokens=ts)
    f = e["fields"]
    assert (f["th"], f["tth"], f["x"], f["y"], f["z"], f["offset"], f["i0_A"]) == (
        87.14,
        150,
        -0.785,
        -0.618,
        2.88,
        -5.5,
        5.76e-8,
    )
    assert "seconds" not in f and "counts" not in f and "mean_i0" not in f
    assert advise_screens([e])["action"] == "wait"


@pytest.mark.parametrize(
    "label", ["2 θ", "2th", "tth", "two theta", "2 theta", "2θ", "th offset"]
)
def test_no_theta(label):
    assert "th" not in captions(tokens(label + " = 54.5°"))[0]


@pytest.mark.parametrize(
    "t", ["tth=120", "th=-12", "th = 12°, th = 21°", "Theta offset: 12°"]
)
def test_angle(t):
    assert not inspect_screen(png(), 12, tokens=lines(t))["usable"]


def test_accept_cli(tmp_path):
    im = tmp_path / "test.png"
    im.write_bytes(png())
    j = tmp_path / "test.json"
    j.write_text(json.dumps(lines("Theta: -12.4°")))
    out = tmp_path / "read"
    run_screen(
        SimpleNamespace(input=im, state=None, serve=False, theta=-12.4, ocr=j, out=out)
    )
    assert json.loads((out / "decision.json").read_text())["action"] == "repeat"
    r = json.loads((out / "record.json").read_text())
    assert r["fields"]["counts"] == 16204 and r["fields"]["mean_i0"] == 0.94


@pytest.mark.parametrize(
    "t",
    [
        "Rate = 51 cps",
        "ROI counts = 187.2",
        "Net counts = 42",
        "ROI counts = 1,000",
        "ROI counts = 5 cps",
        "ROI counts = 4e7",
        "ROI counts = 4000 /s",
        "raw counts=15.03",
    ],
)
def test_not_counts(t):
    assert "counts" not in captions(tokens(t))[0]


@pytest.mark.parametrize(
    "t",
    [
        "cumulative",
        "running",
        "aborted",
        "shutter closed",
        "saturated",
        "mean I0 = 0",
        "Frame = 17",
    ],
)
def test_reject(t):
    assert not inspect_screen(
        png(),
        12,
        tokens=lines("th=12") + [dict(text=t, box=[0.02, 0.87, 0.7, 0.94], score=1)],
    )["usable"]


def test_bracket():
    seq = scan()
    actions = [advise_screens(seq[:i], {"plan": [12, 18]}) for i in range(1, 7)]
    assert [a["action"] for a in actions] == [
        "repeat",
        "next",
        "repeat",
        "reference",
        "return",
        "review",
    ]
    assert actions[3]["target"] == 12 and actions[4]["target"] == 18
    assert actions[5]["reason"] == "scale_confounded"
    assert not any(
        a["spatially_verified"] or a["precision_verified"] or a["seconds"]
        for a in actions
    )
    assert advise_screens(seq[:4] + [seq[5]])["reason"] == "wrong_reference"
    seq[-1]["site_checked"] = True
    assert advise_screens(seq)["reason"] == "site_checked"


def test_coordinates_same_angle_only():
    seq = scan()
    for r in seq:
        r["fields"].update(x=r["theta"], y=0, z=0)
    assert advise_screens(seq[:4])["action"] == "reference"
    seq[3]["fields"]["y"] = 0.06
    assert advise_screens(seq)["reason"] == "readback_changed"


def test_drift_versus_local():
    seq = scan()
    seq[4]["fields"]["counts"] = 5000
    assert advise_screens(seq)["reason"] == "reference_changed"
    seq = scan()
    seq[-1]["fields"]["counts"] = 10000
    assert advise_screens(seq)["reason"] == "local_unstable"


def test_flux():
    a, b = shot(12, 1), shot(12, 2, 4800)
    b["fields"]["mean_i0"] = 0.4
    assert advise_screens([a, b])["reason"] == "flux_corrected"


def test_duplicate_and_units():
    a, b = scan()[:2]
    assert advise_screens([a, a])["reason"] == "stale"
    b["fields"]["window"] = "elsewhere"
    assert advise_screens([a, b])["reason"] == "settings"


def test_stat_locks():
    a = shot(12, 1)
    c = policy([12, 18], calibrated=True, tunable=True)
    assert advise_screens([a], c)["seconds"] == 120
    assert advise_screens([a], dict(c, tunable=False))["seconds"] is None
    assert advise_screens([shot(12, 1, 12000, 360)])["action"] == "review"
    del a["fields"]["mean_i0"]
    assert advise_screens([a], c)["reason"] == "not_calibrated"
    assert advise_screens([shot(12, 1, 0), shot(12, 2, 0)])["action"] == "review"


@pytest.mark.parametrize("plan", [[1, 1], [1, 1.05], [np.nan], [500], ["20"]])
def test_lock_plan(plan):
    with pytest.raises(ValueError):
        policy(plan)


def test_only_allowed():
    assert advise_screens(scan()[:2])["target"] is None
    assert choose_next([12, 15, 18], {12: 123}, 12) in [15, 18]
    assert advise_screens(scan()[:2], dict(plan=[11, 14]))["reason"] == "off_plan"


def test_chart_cannot_enable_counts():
    a, b = scan()[:2]
    for z in (a, b):
        z["kind"] = "curve"
        z["trace"] = dict(unit="display", x=list(range(80)), y=np.arange(80).tolist())
        del z["fields"]["counts"]
    assert advise_screens([a, b])["action"] == "record"
    assert advise_screens([a, b], dict(calibrated=True))["action"] == "check"
    c = deepcopy(b)
    c["trace"]["unit"] = "meV"
    assert advise_screens([a, c])["reason"] == "settings"
