"""Offline synthetic tests, with two analytical checks on SECNO scattering geometry."""

from dataclasses import replace
import csv
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import voigt_profile

from mattercu.cli import main
from mattercu.rixs import (
    MagnonScan,
    ScanCandidate,
    compute_dynamical_magnetic_rixs,
    fit_directional_magnons,
    fit_magnon_spectra,
    plan_rixs_scans,
    predict_scan_values,
    scan_geometry,
)


def signal(x, w, g):
    return compute_dynamical_magnetic_rixs(x * 0.001, w, g, temperature_k=30, instrument_fwhm_ev=0.067)[
        "convolved_intensity"
    ]


def scan(q=(0.16, 0, 0.31), w=110.0, g=40.0, scale=1.0):
    x = np.linspace(-120, 400, 131)
    y = signal(x, w, g)
    return MagnonScan(q, x, scale * y / y.max(), 67.0, 30.0, sigma=0.01)


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def test_hkl_poles_and_area_covariance():
    s1 = scan()
    s2 = scan((0.16, 0, 0.43), 145.0, 60.0)
    s3 = scan(scale=0.6)
    kwargs = dict(
        model="free", initial=[120.0, 130.0], damping="per_q", elastic_hwhm_mev=None, background_order=-1
    )
    fit = fit_magnon_spectra([s1, s2, s3], **kwargs)
    assert not fit.issues
    assert_allclose(fit.omega0_mev, [110.0, 145.0, 110.0], atol=1e-5)
    assert_allclose(fit.gamma_mev, [40.0, 60.0, 40.0], atol=1e-5)
    cov = fit.line_covariance
    assert cov.shape == (9, 9)
    assert np.linalg.eigvalsh(cov).min() > -1.0e-8
    assert_allclose(np.diag(cov)[:3], fit.omega0_stderr_mev**2)
    assert_allclose(np.diag(cov)[3:6], fit.gamma_stderr_mev**2)
    assert_allclose(cov[0], cov[2])
    assert abs(cov[0, 6]) > 1e-6 and abs(cov[0, 7]) < 1e-7
    assert np.all(cov.diagonal()[6:] > 0)
    w = np.diff(s1.loss_mev)
    assert_allclose(fit.magnetic_area[0], w @ (s1.intensity[1:] + s1.intensity[:-1]) / 2, rtol=1e-6)
    assert_allclose(fit.magnetic_area[2], 0.6 * fit.magnetic_area[0])
    doubled = fit_magnon_spectra([replace(s, sigma=0.02) for s in [s1, s2, s3]], **kwargs)
    assert_allclose(doubled.line_covariance, 4 * cov, atol=1.0e-7)
    with pytest.raises(ValueError, match="3D"):
        fit_magnon_spectra([s1, s2], model="j1j2", initial=(50, -1))


def test_template_phonon_background_and_bounds():
    s = scan(w=165.0, g=23.0)
    x = s.loss_mev
    tpl = np.exp(-0.5 * ((x - 310) / 46) ** 2)
    phonon = voigt_profile(x - 70, 67 / np.sqrt(8 * np.log(2)), 0) * 25
    measured = replace(s, continuum=tpl, phonon_mev=70, intensity=s.intensity + 0.12 * tpl + phonon + 0.11)
    opts = dict(model="free", initial=135, background_order=0, elastic_hwhm_mev=None)
    f = fit_magnon_spectra([measured], **opts)
    assert not f.issues and f.dof == len(x) - 6
    assert_allclose([f.omega0_mev[0], f.gamma_mev[0]], [165.0, 23.0], atol=1e-5)
    parts = f.spectra[0]
    assert_allclose(parts.continuum, 0.12 * tpl, atol=1e-6)
    assert_allclose(parts.phonon, phonon, atol=1e-6)
    assert_allclose(parts.magnetic, s.intensity, atol=1e-6)
    assert_allclose(parts.elastic, 0)
    assert_allclose(parts.background, 0.11, atol=1e-6)
    bad = fit_magnon_spectra([measured], omega_bounds_mev=(70.0, 145.0), **opts)
    assert bad.issues and np.isnan(bad.line_covariance).all()
    with pytest.raises(ValueError, match="bounds"):
        fit_magnon_spectra([measured], gamma_bounds_mev=(20.0, 10.0), **opts)
    for change in (dict(continuum=-tpl), dict(continuum=np.ones(3)), dict(phonon_mev=-20)):
        with pytest.raises(ValueError):
            fit_magnon_spectra([replace(measured, **change)], **opts)


def test_directional_recovery_and_duplicate_guard():
    hk = np.array([[0.1, 0], [0.25, 0], [0.38, 0], [0.12, 0.12], [0.19, 0.19], [0.25, 0.25]])
    bare = np.array([60, 90, 116, 78, 97, 111])
    a, b = np.sin(np.pi * hk.T) ** 2
    f = (a + b) / 2
    angle = (a * a - 6 * a * b + b * b) / ((a + b) ** 2 + 0.05**2)
    e = np.sqrt(75**2 + 0.56 * bare**2 + 1800 * f * angle)
    g = 80 * (1 - f) + 108 * f - 10 * (1 - f) * angle
    scans = [replace(scan(tuple(q), w, ga), sigma=None) for q, w, ga in zip(hk, e, g)]
    labels = np.column_stack([e, np.ones(len(e)), g, np.ones(len(e))])
    fit = fit_directional_magnons(scans, bare, dho_constraints=labels)
    assert not fit.issues
    assert_allclose(fit.predict(hk, bare), [e, g], atol=0.03)
    assert_allclose([fit.real_mev2, fit.imag_mev], [1800, -10], rtol=0.002)
    shape = fit_directional_magnons(scans, bare)
    assert_allclose(shape.predict(hk, bare), [e, g], atol=0.2)
    with pytest.raises(ValueError, match="Identical"):
        fit_directional_magnons([*scans[:-1], replace(scans[0], q_rlu=tuple(hk[-1]))], bare)
    with pytest.raises(ValueError, match="temperature"):
        fit_directional_magnons([replace(scans[0], temperature_k=16), *scans[1:]], bare)
    with pytest.raises(ValueError, match="coverage"):
        fit_directional_magnons([replace(s, q_rlu=(0.2, 0.2)) for s in scans], bare)
    with pytest.raises(ValueError, match="positive"):
        fit_directional_magnons(scans, bare, dho_constraints=labels * 0)


@pytest.mark.parametrize("grazing_exit", [False, True])
def test_scattering_geometry_branches_and_sign(grazing_exit):
    kw = dict(a_ang=3.86, c_ang=3.27, energy_ev=847.5, two_theta_deg=150, grazing_exit=grazing_exit)
    g = scan_geometry(0.05, 0, **kw)
    assert g.abs_l_rlu == pytest.approx(0.4297, abs=0.0001)
    assert g.geometry.theta_deg == pytest.approx(80.63 if grazing_exit else 69.37, abs=0.01)
    a = scan_geometry(0.35, 0.29, **kw)
    assert a.grazing_deg == pytest.approx(11.91, abs=0.01)
    assert_allclose(
        a.geometry.q_cart * np.array([3.86, 3.86, 3.27]) / (2 * np.pi), [0.35, 0.29, -a.abs_l_rlu], atol=1e-12
    )
    assert scan_geometry(0.34, 0.33, **kw).grazing_deg < 10
    with pytest.raises(ValueError):
        scan_geometry(0.5, 0.5, **kw)
    with pytest.raises(ValueError):
        scan_geometry(0.2, 0, **{**kw, "two_theta_deg": 60})


def test_budget_conditioning_and_forecast():
    pts = [
        ScanCandidate("A", 0.1, 0, 0.4, setup="a"),
        ScanCandidate("B", 0.31, 0, 0.3, setup="a"),
        ScanCandidate("C", 0.25, 0.25, 0.25, setup="b"),
        ScanCandidate("D", 0.1, 0, 0.4, setup="a"),
    ]
    rows = plan_rixs_scans(pts, 2, completed=["A"], change_cost=4)
    assert [s.scan_id for s in rows] == ["B", "D"]
    assert 0 < rows[1].remaining_variance < rows[0].remaining_variance < 1
    assert rows[-1].cumulative == 2
    assert plan_rixs_scans(pts, 2, completed=["A"], required=["C"], change_cost=1)[0].cost == 2
    assert not plan_rixs_scans(pts, 0.01)
    assert_allclose(list(predict_scan_values(pts, {"A": 90}).values()), 90)
    for kw in [
        dict(completed=["X"]),
        dict(required=["A", "A"]),
        dict(completed=["A"], required=["A"]),
        dict(required=["A", "C"], change_cost=2),
        dict(strategy="uniform"),
    ]:
        with pytest.raises(ValueError):
            plan_rixs_scans(pts, 2, **kw)
    with pytest.raises(ValueError):
        plan_rixs_scans(pts + [pts[1]], 2)
    with pytest.raises(ValueError):
        plan_rixs_scans([replace(pts[0], noise=0)], 2)
    uniform = plan_rixs_scans([replace(t, setup="") for t in pts], 3, strategy="uniform")
    assert len(uniform) == 3 and "C" in {s.scan_id for s in uniform}


def test_cli_geometry_and_exclusions(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("scan_id,H,K,two_theta_deg\na,.05,0,150\nb,.35,.29,150\nc,.34,.33,150\nd,.5,.5,150\n")
    out = tmp_path / "planner"
    args = [
        "rixs-scan",
        "plan",
        str(f),
        "--out",
        str(out),
        "--a-ang",
        "3.86",
        "--c-ang",
        "3.27",
        "--energy-ev",
        "847.5",
        "--budget",
        "1",
        "--required",
        "b",
    ]
    assert main(args) == 0
    assert read(out / "plan.csv")[0]["scan_id"] == "b"
    assert [r["status"] for r in read(out / "geometry.csv")] == [
        "available",
        "required",
        "excluded",
        "excluded",
    ]
    with pytest.raises(SystemExit, match="fresh"):
        main(args)
    with pytest.raises(SystemExit, match="known IDs"):
        main(args[:-1] + ["c"])


def test_cli_calibration_and_duplicate_quarantine(tmp_path):
    f = tmp_path / "trace.csv"
    s = scan()
    with f.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "scan_id sample H K L polarization temperature_k resolution_mev loss_mev intensity sigma monitor transmission zero_offset_mev".split()
        )
        for name, h in [("a", 0.05), ("b", 0.32)]:
            for x, y in zip(s.loss_mev, s.intensity):
                writer.writerow([name, "test", h, 0, 0.3, "pi", 30, 67, x + 2, y * 5, 0.05, 10, 0.5, 2])
    out = tmp_path / "fit"
    assert (
        main(
            [
                "rixs-scan",
                "fit",
                str(f),
                "--out",
                str(out),
                "--data-category",
                "synthetic",
                "--subtracted",
                "--background-order",
                "-1",
                "--compare-phonon-mev",
                "70",
            ]
        )
        == 0
    )
    meta = json.loads((out / "run.json").read_text())
    assert meta["quarantine"] == 2 and meta["transmission_corrected"] and meta["monitor_corrected"]
    rows = read(out / "fits.csv")
    assert [r["same_trace_as"] for r in rows] == ["b", "a"]
    assert rows[0]["status"] == "quarantine"
    assert float(rows[0]["omega0_mev"]) == pytest.approx(110.0, abs=1.0e-5)
    assert_allclose(
        [float(v["magnetic"]) for v in read(out / "components.csv")[: len(s.loss_mev)]],
        s.intensity,
        atol=1.0e-6,
    )
    f.write_text(f.read_text().replace(",10,0.5,2", ",0,0.5,2"))
    with pytest.raises(SystemExit, match="monitor"):
        main(["rixs-scan", "fit", str(f), "--out", str(tmp_path / "bad")])
