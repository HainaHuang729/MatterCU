"""No matched control, held energy grids, and pre-exposure causality."""
import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize import nnls
from mattercu.cli import main
from mattercu.rixs import DriftConfig, DriftState, invert_unpaired_line, monitor_zero
from mattercu.rixs.scan.unpaired import _background, _elastic, _profile

examples = Path(__file__).resolve().parents[1] / "examples"


def read(f):
    with f.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sample():
    rows = read(examples / "rixs_unpaired.csv")
    return tuple(
        np.asarray([float(r[key]) for r in rows if r["scan_id"] == "s0"]) for key in ("loss_mev", "intensity")
    )


def fit(x, y, **kw):
    return invert_unpaired_line([0.1], [x], [y], temperature_k=20.0, resolution_mev=60.0, **kw)[0]


def test_profile_scores_against_active_set_solver():
    x, y = sample()
    m = np.exp(-(((x[None, :] - np.array([102.0, 125.0, 146.0])[:, None]) / 63.0) ** 2))
    e, penalty = _elastic(x, 60.0)
    b = _background(x, 2)
    u = np.array([0.28, 0.62, 1.1])
    sd = np.array([0.42, 0.48, 0.6])
    sigma = 0.025
    cost, parameters, null = _profile(x, y, m, 60.0, u, sd, sigma)
    for k in (0, 1, 2):
        i = np.argmin(cost[:, k])
        design = np.column_stack([e[i], b, m[k]])
        penalty_matrix = np.diag([0.0, *list(1 / sd), 0.0])
        p, r = nnls(np.vstack([design / sigma, penalty_matrix]), np.r_[y / sigma, 0, u / sd, 0])
        assert p[0] > 0
        assert np.allclose(p, parameters[i, k])
        assert cost[i, k] == pytest.approx(r**2 + penalty[i], abs=1.0e-7)
    assert cost.min() < null


def test_scale_and_held_grid():
    x, y = sample()
    a = fit(x, y)
    b = fit(x, 3.0 * y)
    assert a.status == "candidate" and abs(a.peak_mev - 104.0) < 4.0
    assert np.allclose(3 * a.total, b.total)
    keep = (x < 85) | (x >= 145)
    u = fit(x[keep], y[keep])
    v = fit(x[keep], y[keep], predict_at=[x])
    assert np.allclose(u.total, v.total[keep])
    assert np.isfinite(v.total).all() and u.peak_mev == v.peak_mev


def test_null_and_shoulder():
    x, y = sample()
    blank = 0.3 + 0.0005 * x + np.exp(-4 * np.log(2.0) * (x / 60.0) ** 2)
    assert fit(x, blank).status == "unresolved"
    z = fit(
        x,
        y + 0.4 * np.exp(-4 * np.log(2.0) * ((x - 65.0) / 60.0) ** 2),
        order=2,
        extended=True,
        phonon_mev=65.0,
    )
    assert z.phonon.max() > 0.05 and min(z.magnetic) >= 0.0
    with pytest.raises(ValueError):
        fit(x, y, phonon_mev=65.0)


def test_domain_bounds():
    x, y = sample()
    for a, b in [(x[8:], y[8:]), (x, -y), (x + np.nan, y), (x, y + np.inf), (x[::-1], y), (x[:17], y[:17])]:
        with pytest.raises(ValueError):
            fit(a, b)
    with pytest.raises(ValueError):
        invert_unpaired_line([0.2, 0.2], [x, x], [y, y], resolution_mev=60.0, temperature_k=20.0)


def test_drift_actions_and_quality():
    assert monitor_zero(None).action == "request_reference"
    s = monitor_zero(None, reference_mev=1.1, reference_se_mev=0.2).state
    assert monitor_zero(s, 1.15, 0.34).state.zero_mev == 1.1
    for m, se, reason in [
        (4.0, 0.25, "jump"),
        (1.0, 0.6, "monitor_unusable"),
        (None, None, "monitor_unusable"),
        (np.nan, 0.2, "monitor_unusable"),
    ]:
        a = monitor_zero(s, m, se)
        assert a.reason == reason and a.state is None
    b = monitor_zero(s, -2.0, 0.34, reference_mev=-1.83, reference_se_mev=0.19)
    assert b.state == DriftState(-1.83, 0.19)
    with pytest.raises(ValueError):
        monitor_zero(s, reference_mev=1.0)
    with pytest.raises(ValueError):
        monitor_zero(s, reference_mev=1.0, reference_se_mev=0.35)
    for v in [0, -1, False, 3.2]:
        with pytest.raises(ValueError):
            DriftConfig(max_interval=v)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_persistent_drift_and_expiration(sign):
    s = DriftState(0.0, 0.2)
    for _ in range(3):
        a = monitor_zero(s, sign * 1.35, 0.34)
        s = a.state
    assert a.reason == "persistent" and a.action == "request_reference"
    s = DriftState(0.0, 0.20)
    for _ in range(4):
        s = monitor_zero(s, 0.0, 0.34).state
    assert s.age == 4
    assert monitor_zero(s, 0.0, 0.34).reason == "interval"


def test_causal_log_pending_and_reset(tmp_path):
    src = examples / "rixs_drift.csv"
    out = tmp_path / "early"

    def run(src, dest):
        assert main(["rixs-scan", "drift", str(src), "--out", str(dest)]) == 0
        return read(dest / "decisions.csv")

    rows = run(src, out)
    assert rows[-1]["action"] == "request_reference" and rows[-1]["zero_offset_mev"] == ""
    assert json.loads((out / "run.json").read_text())["pending"] == "OP16"
    f = tmp_path / "history.csv"
    f.write_text(src.read_text() + "late,not_used,bad,row,,\n")
    assert run(f, tmp_path / "other") == rows
    f.write_text(src.read_text().rstrip()[:-1] + "-.22,.16\nnext,new,0,.2,,\n")
    newer = run(f, tmp_path / "fixed")
    assert newer[:2] == rows[:2] and newer[2]["action"] == "refresh"
    assert newer[3]["reason"] == "start"


def test_cli_decomposition_and_outputs(tmp_path):
    dest = tmp_path / "inv"
    cmd = [
        "rixs-scan",
        "invert",
        str(examples / "rixs_unpaired.csv"),
        "--out",
        str(dest),
        "--check-phonon-mev",
        "65",
        "75",
    ]
    assert main(cmd) == 0
    assert len(read(dest / "fits.csv")) == 3
    assert len(read(dest / "sensitivity.csv")) == 9
    rows = read(dest / "components.csv")
    assert len(rows) == 123
    for r in rows:
        assert sum(
            float(r[k]) for k in ("elastic", "magnetic", "continuum", "phonon", "residual")
        ) == pytest.approx(float(r["observed"]))
    with pytest.raises(SystemExit):
        main(cmd)
