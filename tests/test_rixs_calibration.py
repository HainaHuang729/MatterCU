"""Noisy references, analytic depth integrals, and wrong-calibration regressions."""
import csv
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad
from mattercu.rixs import (
    fit_elastic_reference,
    film_transmission,
    compute_dynamical_magnetic_rixs,
)
from mattercu.rixs.scan_workflow import _load_scans
from mattercu.cli import main


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("scale", [1.0, 0.002, 1e4])
def test_registration_and_rescaling(scale):
    rng = np.random.default_rng(943)
    x = np.linspace(-151, 147, 89) + rng.uniform(-0.4, 0.4, 89)
    sigma = np.linspace(0.004, 0.014, len(x))
    y = 2 * np.exp(-4 * np.log(2) * ((x - 8.3) / 65) ** 2) + 0.12 - 0.00031 * x + rng.normal(0, sigma)
    y[42] += 2.0
    fit = fit_elastic_reference(x, y * scale, 67, sigma=sigma * scale)
    assert abs(fit.offset_mev - 8.3) < 0.3 and abs(fit.fwhm_mev - 65) < 0.6
    assert 0 < fit.se_mev < 0.5


@pytest.mark.parametrize(
    "problem",
    [
        "absent",
        "one_side",
        "wrong_width",
        "nonfinite",
        "reversed",
        "poor_snr",
        "double",
    ],
)
def test_unusable_standards(problem):
    x = np.linspace(-145.0, 145.0, 81)
    y = np.exp(-4 * np.log(2) * (x / 67) ** 2)
    sigma = 0.002
    if problem == "absent":
        y[:] = 1
    if problem == "one_side":
        x = x[40:]
        y = y[40:]
    if problem == "wrong_width":
        y = y**0.25
    if problem == "nonfinite":
        x[6] = np.inf
    if problem == "reversed":
        x = x[::-1]
    if problem == "poor_snr":
        sigma = 0.3
    if problem == "double":
        y += np.exp(-4 * np.log(2) * ((x + 83) / 67) ** 2)
    with pytest.raises(ValueError):
        fit_elastic_reference(x, y, 67, sigma=sigma)


def test_depth_integration_and_thin_limit():
    for d in (0.0, 1.0e-11, 9.0, 2000.0):
        mu = np.array([0.008, 0.011, 0.014])
        t = film_transmission(d, 0.01, mu, 120.0, 150.0)
        expect = [
            quad(
                lambda u: np.exp(-d * u * (0.01 / np.sin(np.pi * 2 / 3) + v / 0.5)),
                0,
                1,
            )[0]
            for v in mu
        ]
        assert_allclose(t, expect, rtol=1e-11)
        assert 0 < t.min() <= t.max() <= 1.0
        assert_allclose(t, film_transmission(d, mu, 0.01, 30.0, 150.0))
    assert film_transmission(1.0, 0.0, 0.0, 30.0, 90.0) == 1.0
    for values in (
        (2, 0.01, 0.02, 150, 150),
        (-2, 0.01, 0.01, 20, 80),
        (1, -0.003, 0, 32, 90),
        (1, 0.01, np.inf, 20, 50),
    ):
        with pytest.raises(ValueError):
            film_transmission(*values)


def standard_rows():
    out = []
    for name, t, dx in [("before", 0.0, -4.0), ("after", 300.0, 8.0)]:
        for x in np.linspace(-145.0, 145.0, 71):
            out.append(
                dict(
                    scan_id=name,
                    calibration_id="Ni-L",
                    resolution_mev=67.0,
                    time_s=t,
                    loss_mev=x,
                    intensity=2 * np.exp(-4 * np.log(2) * ((x - dx) / 67) ** 2) + 0.1 + 0.0001 * x,
                    sigma=0.002,
                )
            )
    return out


def sample_rows():
    x = np.linspace(-130, 375, 91)
    y = compute_dynamical_magnetic_rixs(x * 0.001, 105.0, 65.0, temperature_k=30.0, instrument_fwhm_ev=0.067)[
        "convolved_intensity"
    ]
    y = y / y.max()
    mu = 0.01 + 0.006 * np.cos(x / 94.0)
    scale = film_transmission(20.0, 0.014, mu, 120.0, 150.0) * 2
    rows = [
        dict(
            scan_id="sample",
            sample="A",
            calibration_id="Ni-L",
            time_s=225.0,
            loss_mev=w + 5.0,
            intensity=v,
            monitor=2.0,
            temperature_k=30.0,
            resolution_mev=67.0,
            H=0.2,
            K=0,
            L=0.34,
            polarization="pi",
            thickness_nm=20.0,
            alpha_deg=120.0,
            two_theta_deg=150.0,
            mu_in_nm_inv=0.014,
            mu_out_nm_inv=m,
            sigma=0.01 * f,
        )
        for w, v, m, f in zip(x, y * scale, mu, scale)
    ]
    return rows, x, y


def invoke(tmp_path, samples, refs, gap=400):
    write(tmp_path / "refs.csv", refs)
    write(tmp_path / "scan.csv", samples)
    return main(
        [
            "rixs-scan",
            "fit",
            str(tmp_path / "scan.csv"),
            "--references",
            str(tmp_path / "refs.csv"),
            "--out",
            str(tmp_path / "out"),
            "--film-attenuation",
            "--max-reference-gap-s",
            str(gap),
            "--subtracted",
            "--background-order",
            "-1",
            "--data-category",
            "synthetic",
        ]
    )


def test_registration_cli(tmp_path):
    samples, x, y = sample_rows()
    assert invoke(tmp_path, samples, standard_rows()) == 0
    out = tmp_path / "out"
    assert len(read(out / "reference_fits.csv")) == 2
    r = read(out / "fits.csv")[0]
    assert r["reference_left"] == "before" and r["reference_right"] == "after"
    assert_allclose(
        [
            float(r[k])
            for k in [
                "zero_offset_mev",
                "reference_weight_right",
                "omega0_mev",
                "gamma_mev",
            ]
        ],
        [5.0, 0.75, 105.0, 65.0],
        atol=1.0e-3,
    )
    cs = read(out / "components.csv")
    for name, arr in [("loss_mev", x), ("intensity", y)]:
        assert_allclose([float(v[name]) for v in cs], arr, atol=1.0e-5)
    _, scan, _ = next(_load_scans(tmp_path / "scan.csv", film=True))
    assert_allclose(scan.sigma, 0.01)


@pytest.mark.parametrize(
    "problem",
    [
        "double_zero",
        "double_film",
        "extrapolate",
        "settings",
        "mismatch",
        "gap",
        "replica",
        "time",
    ],
)
def test_invalid_corrections_are_not_published(tmp_path, problem):
    samples, _, _ = sample_rows()
    refs = standard_rows()
    for row in samples:
        if problem == "double_zero":
            row["zero_offset_mev"] = 5.0
        if problem == "double_film":
            row["transmission"] = 0.92
        if problem == "extrapolate":
            row["time_s"] = 301.0
        if problem == "settings":
            row["calibration_id"] = "other"
        if problem == "mismatch":
            row["resolution_mev"] = 50.0
    if problem == "replica":
        for a, b in zip(refs[:71], refs[71:]):
            b["intensity"] = a["intensity"]
    if problem == "time":
        for a in refs:
            a["time_s"] = 0.0
    with pytest.raises(SystemExit):
        invoke(tmp_path, samples, refs, gap=100 if problem == "gap" else 400)
    assert not (tmp_path / "out").exists()


def test_mid_bracket_jump(tmp_path):
    samples, _, _ = sample_rows()
    refs = standard_rows()
    for x in np.linspace(-145.0, 145.0, 71):
        refs.append(
            dict(
                scan_id="middle",
                calibration_id="Ni-L",
                resolution_mev=67.0,
                time_s=150.0,
                loss_mev=x,
                intensity=2 * np.exp(-4 * np.log(2) * ((x - 7.0) / 67) ** 2) + 0.1,
                sigma=0.002,
            )
        )
    assert invoke(tmp_path, samples, refs) == 0
    out = tmp_path / "out"
    m = read(out / "reference_fits.csv")[1]
    assert float(m["midpoint_error_mev"]) == pytest.approx(5.0, abs=0.01)
    r = read(out / "fits.csv")[0]
    assert r["status"] == "review" and "nonlinear_reference_drift" in r["issues"]


def test_clipped_core():
    x = np.linspace(-150, 150, 91)
    y = np.minimum(0.85, np.exp(-4 * np.log(2) * (x / 67) ** 2))
    with pytest.raises(ValueError, match="clipped"):
        fit_elastic_reference(x, y, 67)
