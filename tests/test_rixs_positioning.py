"""Offline phase 8. Marker and film coordinates exist only in the receiver."""
from argparse import Namespace
import json
from pathlib import Path
import numpy as np
import pytest

from mattercu.rixs import RIXSLocator, calibrate_rixs_pivot, replay_location
from mattercu.rixs.scan.positioning import Pivot, Review, rotation, assess_witness
from mattercu.rixs.scan.cli.alignment import run_locate


def reference(frame="co"):
    gt = Pivot(frame, (0.11, 0.04, 0.01), (0.2, -0.13, 0.0), (-60, 60), 0.0, 0.0)
    a = []
    for angle in [-60, -35, 0, 35, 60, 45, -45]:
        a.append(
            [
                angle,
                *gt.reference(angle),
                *gt.target(angle, [0, 0.4, 0.09]),
                int(abs(angle) == 45),
            ]
        )
    return np.array(a)


def base(frame="co"):
    return dict(
        mount_id="test",
        target_id="a",
        category="synthetic",
        reference=reference(frame).tolist(),
        angles_deg=[32, -8],
        packets=[],
        focus_sigma_mm=0.035,
        limits_mm=[[-3.0] * 3, [3.0] * 3],
    )


def generate(frame="co", bad=None):
    doc = base(frame)
    r = calibrate_rixs_pivot(doc["reference"])
    point = np.array([0.143, -0.714, 0.525])
    index = -1

    def receive(packet):
        t = packet.theta_deg
        xyz = packet.xyz_mm
        residual = xyz - r.reference(t)
        if frame == "co":
            residual = residual @ rotation(t).T
        residual += rotation(t) @ point
        dx, dy, dz = residual.T
        cosine = rotation(t)[0, 0]
        film = (abs(dy / cosine) < 0.18) & (abs(dz) < 0.14)
        if bad == "duplicate":
            film |= (abs(dy / cosine + 0.96) < 0.18) & (abs(dz - 0.6) < 0.14)
        if bad == "blank":
            film[:] = False
        if packet.focus:
            depth = dx + dy * np.tan(np.deg2rad(t))
            focus = 100 + 800 * film * np.exp(-0.5 * (depth / 0.035) ** 2)
            raw = np.rint(focus[:, None])
            if bad == "flat":
                raw[:] = 150
        else:
            raw = np.c_[80 + 300 * film, np.full(len(dy), 100), np.full(len(dy), 0.8)]
        doc["packets"].append(
            dict(
                name=packet.name,
                index=index,
                mount_id="test",
                theta_deg=t,
                seconds=packet.seconds,
                counts=raw.tolist(),
                xyz_mm=xyz.tolist(),
            )
        )
        return raw

    loc = RIXSLocator(r, doc["limits_mm"], 0.035, receive)
    loc.register()
    assert np.linalg.norm(loc.point - point) < 0.012
    for index, t in enumerate(doc["angles_deg"]):
        result = loc.recover(t)
        assert np.linalg.norm(r.target(t, point) - result["xyz_mm"]) < 0.012
    return doc


@pytest.mark.parametrize("frame", ["co", "lab"])
def test_zero_seed_replay(frame):
    doc = generate(frame)
    out, rows, todo = replay_location(doc)
    assert out["calibration"]["frame"] == frame
    assert np.allclose(out["calibration"]["center_mm"], [0.11, 0.04, 0.01])
    assert out["counts"]["candidate"] == len(rows) == 2 and todo == []
    doc["packets"].pop()
    out, rows, todo = replay_location(doc)
    assert (
        out["batch"] == "verify"
        and out["index"] == 1
        and len(todo) == 1
        and len(rows) == 1
    )


@pytest.mark.parametrize("case", ["duplicate", "blank", "flat"])
def test_unsupported_signals(case):
    with pytest.raises(Review):
        generate(bad=case)


@pytest.mark.parametrize(
    "fault", ["reverse", "axial", "narrow", "missing", "nonfinite", "zero"]
)
def test_reject_reference(fault):
    a = reference()
    if fault == "reverse":
        a[-1, 1] += 0.04
    if fault == "axial":
        a[:, 4:6] = a[:, 1:3]
    if fault == "narrow":
        a[:, 0] *= 0.1
    if fault == "missing":
        a = a[:-2]
    if fault == "nonfinite":
        a[-1, 1] = np.nan
    if fault == "zero":
        a[:, 0] = 0
    with pytest.raises(ValueError):
        calibrate_rixs_pivot(a)


def test_no_permission_to_extrapolate():
    p = calibrate_rixs_pivot(reference())
    with pytest.raises(Review):
        p.target(61, np.zeros(3))
    d = base()
    d["limits_mm"] = [[-0.03] * 3, [0.03] * 3]
    state, rows, todo = replay_location(d)
    assert state["status"] == "review" and not rows and not todo


@pytest.mark.parametrize(
    "fault",
    [
        "readback",
        "negative",
        "wrong_mount",
        "missing_packet",
        "surplus",
        "fractional",
        "invalid_ratio",
        "future",
    ],
)
def test_validate_packets(fault):
    d = generate()
    p = d["packets"][0]
    if fault == "readback":
        p["xyz_mm"][0][1] += 0.03
    if fault == "negative":
        p["counts"][0][0] = -2
    if fault == "wrong_mount":
        p["mount_id"] = "old"
    if fault == "missing_packet":
        d["packets"].pop(1)
    if fault == "surplus":
        d["packets"].append(p)
    if fault == "fractional":
        p["counts"][0][0] = 1.25
    if fault == "invalid_ratio":
        p["counts"][0][2] = 0.0
    if fault == "future":
        d["witnesses"] = {"0": {}}
        d["packets"] = []
    with pytest.raises(ValueError):
        replay_location(d)


def test_independent_check():
    pred = dict(status="candidate", theta_deg=10.0)
    meta = dict(mount_id="m", target_id="film", index=1)
    obs = dict(
        **meta,
        residual_um=[8.0, -5.0, -2.0],
        bound_um=4.0,
        independent=True,
        theta_deg=10.0,
    )
    assert assess_witness(pred, None, **meta) == "candidate"
    assert assess_witness(pred, obs, **meta) == "corroborated"
    for patch in [
        dict(residual_um=[15, 16, 0]),
        dict(residual_um=[0, 0, -22]),
        dict(index=0),
        dict(target_id="wrong"),
        dict(independent=False),
        dict(theta_deg=-10),
    ]:
        assert assess_witness(pred, {**obs, **patch}, **meta) == "review"


def test_example_cli(tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / "rixs_location.json"
    args = Namespace(input=path, out=tmp_path / "results", action="locate")
    assert run_locate(args) == 0
    state = json.loads((args.out / "run.json").read_text())
    assert (
        state["status"] == "pending"
        and state["n"] == 2401
        and state["advisory"] is True
    )
    with pytest.raises(ValueError):
        run_locate(args)


@pytest.mark.parametrize(
    "fault", ["clean", "half", "corner", "multi", "old", "clipped", "coarse"]
)
def test_independent_outline(fault):
    doc = generate()
    v = np.linspace(-1.2, 1.2, 241)
    y, z = np.meshgrid(v + 0.714, v - 0.525)
    mask = (abs(y) < 0.18) & (abs(z) < 0.14)
    if fault == "half":
        mask[y > 0] = False
    if fault == "corner":
        mask[(y > 0.02) & (z > 0.01)] = False
    if fault == "multi":
        mask[160:180, 180:200] = True
    obs = dict(
        mount_id="old" if fault == "old" else "test",
        target_id="a",
        independent=True,
        origin_yz_mm=[-1.2, -1.2] if fault != "clipped" else [0.0, 0.0],
        pixel_um=25 if fault == "coarse" else 10,
        bound_um=10,
        mask=mask.astype(int).tolist(),
    )
    doc["outline"] = obs
    if fault != "clean":
        doc["packets"] = [p for p in doc["packets"] if p["index"] == -1]
    if fault == "coarse":
        with pytest.raises(ValueError):
            replay_location(doc)
    else:
        state, rows, requested = replay_location(doc)
        if fault == "clean":
            assert len(rows) == 2 and state["outline"]["center_residual_um"] < 10
        else:
            assert state["status"] == "review" and not rows and not requested
