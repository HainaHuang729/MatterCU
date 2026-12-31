"""Reference guidance cannot use the withheld spectrum and cannot extrapolate."""
from dataclasses import replace
import csv
import numpy as np
import pytest
from numpy.testing import assert_allclose
from mattercu.rixs.scan.scan_anchors import suggest_scan_anchors, interpolate_scan_anchors
from mattercu.rixs import MagnonScan, compute_dynamical_magnetic_rixs
from mattercu.cli import main


def make():
    scans = []
    table = []
    x = np.arange(0.0, 351.0, 5.0)
    for i in range(9):
        h = 0.05 * (i + 1)
        y = np.exp(-(((x - (60 + 5 * i)) / 30.0) ** 2))
        name = f"p{i}"
        meta = dict(
            scan_id=name,
            H=h,
            K=0,
            L=0.35,
            sample="filmA",
            temperature_k=30,
            resolution_mev=67,
            polarization="pi",
            two_theta_deg=150,
        )
        scans.append((meta, MagnonScan((h, 0, 0.35), x, y, 67, 30), name))
        if i in (1, 7):
            table.extend(dict(scan_id=name, loss_mev=w, magnetic=v) for w, v in zip(x, y))
    return scans, table


def test_nested_decisions_and_no_spectrum_leakage():
    scans, table = make()

    def ids(n):
        return [a["scan_id"] for a in suggest_scan_anchors(scans, n)]

    assert ids(3) == ["p0", "p8", "p4"]
    assert ids(5) == ["p0", "p8", "p4", "p2", "p6"]
    checks, curves = interpolate_scan_anchors(scans, table)
    assert checks[0]["role"] == checks[-1]["role"] == "unbracketed"
    assert checks[4]["anchor_peak_mev"] == pytest.approx(80.0)
    assert checks[4]["left_id"] == "p1" and checks[4]["right_id"] == "p7"
    assert_allclose(max(r["relative_magnetic"] for r in curves), 1.0)
    m, s, key = scans[4]
    scans[4] = m, replace(s, intensity=np.ones_like(s.intensity) * 1e10), key
    assert (checks, curves) == interpolate_scan_anchors(scans, table)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample", "filmB"),
        ("polarization", "sigma"),
        ("temperature_k", 12),
        ("two_theta_deg", 90),
        ("K", 0.25),
        ("series_id", "other"),
    ],
)
def test_mismatched_path_has_no_estimate(field, value):
    scans, table = make()
    scans[4][0][field] = value
    assert interpolate_scan_anchors(scans, table)[0][4]["role"] == "unbracketed"


def test_duplicate_or_unresolved_anchor_fails():
    scans, table = make()
    scans[2] = (scans[2][0], scans[2][1], scans[1][2])
    with pytest.raises(ValueError, match="duplicate"):
        interpolate_scan_anchors(scans, table)
    scans, table = make()
    table[0]["magnetic"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        interpolate_scan_anchors(scans, table)


def test_cli_guide_preserves_fit(tmp_path):
    scans, table = make()
    rows = []
    for m, s, _ in scans:
        x = s.loss_mev
        y = compute_dynamical_magnetic_rixs(
            x * 0.001,
            140 + float(m["H"]) * 20,
            72.0,
            temperature_k=30.0,
            instrument_fwhm_ev=0.067,
        )["convolved_intensity"]
        rows.extend(dict(**m, loss_mev=u, intensity=v) for u, v in zip(x, y))
    for name, rs in [("scans", rows), ("anchors", table)]:
        with (tmp_path / name).open("w", newline="") as f:
            w = csv.DictWriter(f, list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    args = [
        "rixs-scan",
        "fit",
        str(tmp_path / "scans"),
        "--subtracted",
        "--background-order",
        "-1",
        "--data-category",
        "synthetic",
        "--out",
    ]
    assert main([*args, str(tmp_path / "base")]) == 0
    assert (
        main(
            [
                *args,
                str(tmp_path / "with"),
                "--anchor-spectra",
                str(tmp_path / "anchors"),
                "--suggest-anchors",
                "3",
            ]
        )
        == 0
    )

    def get(d):
        with (tmp_path / d / "fits.csv").open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    old, new = get("base"), get("with")
    for a, b in zip(old, new):
        for k in ["peak_mev", "area", "omega0_mev", "gamma_mev"]:
            assert a[k] == b[k]
    assert "anchor_disagreement" in new[4]["issues"]
    assert (tmp_path / "with" / "suggested_anchors.csv").is_file()

    with (tmp_path / "with" / "review_queue.csv").open(encoding="utf-8-sig") as f:
        queue = list(csv.DictReader(f))
    assert len(queue) == 5 and queue[0]["anchor_rank"] == "1"
    gaps = [abs(float(r["peak_minus_anchor_mev"])) for r in queue]
    assert gaps == sorted(gaps, reverse=True)
