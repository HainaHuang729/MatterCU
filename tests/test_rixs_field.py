"""RIXS phase 9 manual feedback, camera identifiability and signs."""
import json
from argparse import Namespace
from pathlib import Path
import numpy as np
import pytest
from scipy.ndimage import shift

from mattercu.rixs import (
    advise_angle,
    segment_stripe,
    segment_bands,
    fit_camera,
    register_views,
    subpixel_shift,
)
from mattercu.rixs.scan.cli.alignment import run_guide, run_stripe
from mattercu.rixs.scan.positioning import Pivot, Review, Locator
from mattercu.rixs.scan.stripe import (
    View,
    check_camera_origin,
    find_mark,
    stripe_correction,
    check_return,
)


def count(t, n, **kwargs):
    return dict(theta_deg=t, kind="counts", value=n, **kwargs)


def test_cannot_infer_motors():
    doc = dict(events=[count(-13.0, 25)], plan_deg=[-13.0, 4.0, 9.0], matched=True)
    out = advise_angle(doc)
    assert out["action"] == "repeat" and out["theta_deg"] == -13.0
    assert (
        out["position_claim"] == "unobservable" and out["spatially_verified"] is False
    )
    assert "xyz_mm" not in out


def test_review_before_unknown_step():
    d = dict(events=[], plan_deg=[0, 30], matched=True)
    assert advise_angle(d)["theta_deg"] == 0
    d["events"] = [count(0, 130), count(0, 118)]
    assert advise_angle(d)["theta_deg"] == 30
    d["events"].extend([count(30, 0), count(30, 0)])
    assert advise_angle(d)["action"] == "reference"
    d["events"].append(count(0, 114))
    assert advise_angle(d)["reason"] == "reference_stable"
    d["events"][-1]["value"] = 1
    assert advise_angle(d)["reason"] == "reference_unresolved"


def test_exposure_flux_and_incidence_not_pooled():
    d = dict(
        events=[count(-4, 40, seconds=10, flux=1), count(-4, 160, seconds=20, flux=2)]
    )
    assert advise_angle(d)["action"] == "record"
    d["events"][-1]["theta_deg"] = 4
    assert advise_angle(d)["action"] == "repeat"
    d["events"][-1]["theta_deg"] = -4
    del d["events"][-1]["flux"]
    assert advise_angle(d)["action"] == "check_scale"


def test_relative_requires_matching():
    d = dict(events=[dict(theta_deg=3, kind="signal", value=1.4)] * 2)
    assert advise_angle(d)["action"] == "check_scale"
    assert advise_angle(dict(d, matched=True))["action"] == "record"
    d = dict(events=[count(10, 17)] * 3, matched=True)
    assert advise_angle(d)["action"] == "review"


def test_spectral_overlap_and_centroid():
    def spec(arr):
        return dict(theta_deg=1, kind="spectrum", spectrum=list(enumerate(arr)))

    a = np.ones(24)
    b = a.copy()
    b[-1] = 5
    d = dict(matched=True, events=[spec(a), spec(b)])
    out = advise_angle(d)
    assert (
        out["overlap"] > 0.8 and out["shift_bins"] > 1.25 and out["action"] == "repeat"
    )
    d["events"][1] = spec(a * 1.2)
    assert advise_angle(d)["action"] == "record"
    d["events"][1] = spec(a[:-1])
    assert advise_angle(d)["action"] == "check_scale"


@pytest.mark.parametrize(
    "invalid",
    [
        count(None, 20),
        count(-5, -1),
        count(5, 1.1),
        count(np.nan, 1),
        count(0, 20, seconds=-1),
        count(0, 20, flux=2),
        dict(theta_deg=0, kind="spectrum", spectrum=[[0, 0]] * 7),
    ],
)
def test_invalid_inputs(invalid):
    with pytest.raises(ValueError):
        advise_angle(dict(events=[invalid]))


def test_guide_cli(tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / "rixs_guide.json"
    args = Namespace(input=path, out=tmp_path / "check", action="guide")
    assert run_guide(args) == 0
    out = json.loads((args.out / "run.json").read_text())
    assert (
        out["next_step"]["theta_deg"] == 18 and out["next_step"]["action"] == "repeat"
    )
    with pytest.raises(ValueError):
        run_guide(args)


def rgb():
    a = np.full((140, 180, 3), 56, np.uint8)
    a[30:110, 45:75] = [200, 50, 60]
    a[30:110, 75:105] = [50, 210, 57]
    a[30:110, 105:135] = [50, 70, 206]
    return a


def test_outline_and_band():
    a = rgb()
    b, labels = segment_bands(a)
    assert b.sum() > 7000 and set(np.unique(labels)) == {0, 1, 3, 5}
    f = segment_stripe(a, "green")
    assert np.allclose(f.centre, [89.5, 69.5])
    assert f.target.sum() == 2400
    a[40:105, 52:61] = [50, 210, 57]
    with pytest.raises(Review):
        segment_stripe(a, "green")


@pytest.mark.parametrize("bad", ["blank", "clipped", "small", "twin"])
def test_reject_ambiguous_photo(bad):
    a = rgb()
    if bad == "blank":
        a[:] = 10
    if bad == "clipped":
        a = a[:, 50:]
    if bad == "small":
        a[30:110, 75:103] = [200, 50, 60]
    if bad == "twin":
        a[15:75, :40] = a[30:90, 50:90]
    with pytest.raises(Review):
        segment_stripe(a)


def test_calibration_marker():
    a = np.full((100, 100, 3), 40)
    a[42:47, 22:27] = 212
    assert np.allclose(find_mark(a), [24, 44])
    a[12:17, 62:67] = 210
    with pytest.raises(Review):
        find_mark(a)


def calibration(frame="lab", fault=None):
    p = Pivot(frame, (0.05, 0.1, -0.01), (0.04, -0.1, 0), (-60, 60), 0, 0)
    rng = np.random.default_rng(148)
    a = np.array([[2.0, 100.0, 0.0], [1.0, 0.0, -100.0]])
    rows = []
    for i, d in enumerate(
        np.vstack(
            [
                np.indices((2, 2, 2)).reshape(3, -1).T * 2.0 - 1.0,
                rng.uniform(-0.6, 0.6, (4, 3)),
            ]
        )
    ):
        if fault == "planar":
            d[0] = 0
        if fault == "no_depth":
            d[1] = 0
        xy = a @ d + [89.5, 69.5]
        if fault == "held" and i == 10:
            xy += 4
        rows.append(
            dict(theta_deg=15, xyz_mm=p.to_motor(15, d), uv_px=xy, withheld=i >= 8)
        )
    return p, fit_camera(p, rows)


@pytest.mark.parametrize("problem", ["planar", "no_depth", "held"])
def test_singular_or_failed_calibration(problem):
    with pytest.raises(Review):
        calibration(fault=problem)


@pytest.mark.parametrize("frame", ["co", "lab"])
def test_camera_xyz(frame):
    p, c = calibration(frame)
    q = np.array([0.125, 0.3, -0.41])
    strip = segment_stripe(rgb())

    def view(t):
        return View(t, p.target(t, q), strip)

    reg = register_views(p, c, [view(-35), view(35), view(0)])
    assert np.allclose(reg.point, q)
    with pytest.raises(Review):
        register_views(p, c, [view(0), view(0), view(20)])
    with pytest.raises(Review):
        register_views(p, c, [view(0)])
    with pytest.raises(Review):
        register_views(
            p,
            c,
            [view(-30), view(30), View(0, p.target(0, q) + [0.0, 0.02, 0.0], strip)],
        )
    assert check_camera_origin(c, [89.5, 69.5]) < 1.0e-6
    with pytest.raises(Review):
        check_camera_origin(c, [94, 69.5])


def test_subpixel_sign_and_range():
    pytest.importorskip("skimage")
    y, x = np.mgrid[:60, :60]
    a = np.exp(-((x - 28) ** 2 + (y - 33) ** 2) / 32)
    b = shift(a, (2.4, -3.3), order=3)
    assert np.allclose(subpixel_shift(a, b), [-2.4, 3.3], atol=0.15)
    with pytest.raises(Review):
        subpixel_shift(a, b, max_shift_px=1)
    with pytest.raises(Review):
        subpixel_shift(a, np.zeros_like(a))


def test_status_and_witness():
    pytest.importorskip("skimage")
    p, c = calibration()

    def view(t, dx=0):
        return View(t, p.reference(t), segment_stripe(np.roll(rgb(), dx, axis=1)))

    reg = register_views(p, c, [view(-30), view(30), view(0)])
    obs = stripe_correction(p, c, reg, view(0, 3))
    assert not obs["depth_verified"] and np.allclose(
        obs["delta_lab_um"], [0, -30, 0], atol=0.1
    )
    assert (
        check_return(p, c, reg, view(0), depth_residual_um=1, bound_um=9)["status"]
        == "witness_consistent"
    )
    with pytest.raises(Review):
        check_return(p, c, reg, view(0), depth_residual_um=17, bound_um=9)


def test_output_masks(tmp_path):
    Image = pytest.importorskip("PIL.Image")

    path = tmp_path / "source.png"
    Image.fromarray(rgb()).save(path)
    for target in (None, "green"):
        dest = tmp_path / str(target)
        args = Namespace(input=path, out=dest, target=target, action="stripe")
        run_stripe(args)
        assert (dest / "outline.png").exists() and (dest / "bands.png").exists()
        assert (dest / "target.png").exists() == bool(target)
        with pytest.raises(ValueError):
            run_stripe(args)


def test_unknown_edge_method():
    p, _ = calibration()
    with pytest.raises(ValueError):
        Locator(p, [[-1] * 3, [1] * 3], 0.035, None, edge_method="other")
