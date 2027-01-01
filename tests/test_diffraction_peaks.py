"""TDD tests for multi-peak pseudo-Voigt deconvolution and Scherrer/Williamson-Hall analysis."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mattercu.diffraction import (
    PowderPattern,
    analyze_broadening,
    fit_peaks,
)


def _pseudo_voigt(x: np.ndarray, center: float, fwhm: float, eta: float, area: float) -> np.ndarray:
    sigma = fwhm / math.sqrt(8.0 * math.log(2.0))
    gamma = fwhm / 2.0
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)
    lor = (gamma / math.pi) / ((x - center) ** 2 + gamma**2)
    return area * ((1.0 - eta) * g + eta * lor)


def test_fit_peaks_deconvolves_overlapping_doublet_and_resists_noise() -> None:
    x = np.linspace(20.0, 60.0, 2001)
    rng = np.random.default_rng(42)
    # Sloping background + 1 isolated peak + 1 overlapping pair (0.30 deg apart)
    truth = [
        (25.40, 0.22, 0.35, 180.0),
        (38.10, 0.26, 0.40, 140.0),
        (38.42, 0.28, 0.30, 95.0),
        (51.80, 0.32, 0.50, 110.0),
    ]
    y = 30.0 + 0.15 * (x - 20.0)
    for pos, fwhm, eta, area in truth:
        y += _pseudo_voigt(x, pos, fwhm, eta, area)
    sigma = np.sqrt(np.maximum(y, 1.0)) * 0.15
    y_noisy = y + rng.normal(0.0, sigma)
    pat = PowderPattern(x, y_noisy, sigma)

    result = fit_peaks(pat, min_separation_deg=0.12)
    assert len(result.peaks) == 4
    assert result.nrmse < 0.015
    for fitted, (pos, fwhm, _, area) in zip(result.peaks, truth):
        assert fitted.position_deg == pytest.approx(pos, abs=0.015)
        assert fitted.fwhm_deg == pytest.approx(fwhm, rel=0.10)
        assert fitted.integrated_intensity == pytest.approx(area, rel=0.12)
        assert fitted.position_sd_deg is None or fitted.position_sd_deg > 0
    # The overlapping pair at 38.10 & 38.42 should be marked unresolved
    assert result.peaks[1].unresolved and result.peaks[2].unresolved
    assert not result.peaks[0].unresolved


def test_analyze_broadening_recovers_size_and_microstrain_from_wh() -> None:
    wavelength = 1.54056
    k_factor = 0.9
    d_true_nm = 25.0  # 250 A
    eps_true = 0.0025
    # Caglioti instrumental profile: fwhm_inst^2 = U tan^2(theta) + V tan(theta) + W (deg^2)
    u, v, w = 0.002, -0.002, 0.005

    angles = [22.0, 31.5, 42.0, 53.0, 65.0, 78.0]
    x = np.linspace(18.0, 84.0, 3301)
    y = np.full_like(x, 20.0)
    for tt in angles:
        th = math.radians(tt / 2.0)
        fwhm_inst = math.sqrt(max(u * math.tan(th) ** 2 + v * math.tan(th) + w, 1e-8))
        beta_rad = (k_factor * wavelength / (d_true_nm * 10.0) + 4.0 * eps_true * math.sin(th)) / math.cos(th)
        fwhm_sample = math.degrees(beta_rad)
        fwhm_obs = math.hypot(fwhm_inst, fwhm_sample)
        y += _pseudo_voigt(x, tt, fwhm_obs, 0.0, 120.0)

    pat = PowderPattern(x, y, np.full_like(x, 0.5))
    fit = fit_peaks(pat)
    wh = analyze_broadening(
        fit.peaks,
        wavelength=wavelength,
        caglioti_uvw=(u, v, w),
        shape_factor=k_factor,
    )
    assert wh.n_peaks_used == len(angles)
    assert wh.crystallite_size_nm == pytest.approx(d_true_nm, rel=0.06)
    assert wh.microstrain == pytest.approx(eps_true, rel=0.06)
    assert wh.r_squared > 0.99
    assert not wh.warnings


def test_analyze_broadening_flags_instrument_limited_and_negative_slope() -> None:
    # Peaks narrower than declared instrument width -> instrument_limited warning
    from mattercu.diffraction.peaks import FittedPeak

    narrow = [
        FittedPeak(25.0, 0.001, 0.05, 0.002, 0.2, 100.0, 1500.0, False, 0),
        FittedPeak(45.0, 0.001, 0.06, 0.002, 0.2, 80.0, 1000.0, False, 1),
        FittedPeak(65.0, 0.001, 0.07, 0.002, 0.2, 60.0, 700.0, False, 2),
    ]
    res = analyze_broadening(narrow, wavelength=1.54056, instrument_fwhm_deg=0.10)
    assert "instrument_limited" in res.warnings
    assert res.crystallite_size_nm is None

    # Decreasing width with angle -> negative Williamson-Hall slope warning
    decreasing = [
        FittedPeak(25.0, 0.001, 0.60, 0.01, 0.2, 100.0, 150.0, False, 0),
        FittedPeak(45.0, 0.001, 0.45, 0.01, 0.2, 80.0, 120.0, False, 1),
        FittedPeak(65.0, 0.001, 0.35, 0.01, 0.2, 60.0, 100.0, False, 2),
    ]
    res2 = analyze_broadening(decreasing, wavelength=1.54056, instrument_fwhm_deg=0.05)
    assert "negative_wh_slope" in res2.warnings


def test_fit_peaks_preserves_moderate_peaks_on_dense_low_symmetry_pattern() -> None:
    """Dense multi-peak spectra have steep local slopes that must not inflate noise floor."""
    x = np.linspace(20.0, 50.0, 1501)
    rng = np.random.default_rng(7)
    # 15 closely spaced peaks with a 15:1 dynamic range + modest counting noise
    centers = np.linspace(22.0, 47.0, 15)
    areas = [400.0 if i == 5 else (35.0 + 12.0 * (i % 4)) for i in range(15)]
    y = np.full_like(x, 120.0)
    for c, a in zip(centers, areas):
        y += _pseudo_voigt(x, float(c), 0.25, 0.3, float(a))
    sigma = np.sqrt(np.maximum(y, 1.0))
    y_noisy = y + rng.normal(0.0, sigma * 0.5)
    pat = PowderPattern(x, y_noisy, sigma)

    fit = fit_peaks(pat, min_separation_deg=0.12)
    assert len(fit.peaks) >= 13
    assert all(pk.fwhm_deg < 1.2 for pk in fit.peaks)
    assert fit.nrmse < 0.03


def test_fit_peaks_resolves_synchrotron_sub_centidegree_fwhm() -> None:
    """High-resolution synchrotron patterns (step ~ 0.001 deg) can have FWHM < 0.01 deg."""
    x = np.linspace(5.0, 12.0, 7001)  # step = 0.001 deg
    y = np.full_like(x, 100.0)
    truth = [(6.113, 0.006, 0.4, 250.0), (8.147, 0.007, 0.3, 180.0), (10.502, 0.008, 0.5, 140.0)]
    for pos, fwhm, eta, area in truth:
        y += _pseudo_voigt(x, pos, fwhm, eta, area)
    pat = PowderPattern(x, y, np.sqrt(np.maximum(y, 1.0)))

    fit = fit_peaks(pat, min_separation_deg=0.02)
    assert len(fit.peaks) == 3
    for fitted, (pos, fwhm, _, _) in zip(fit.peaks, truth):
        assert fitted.position_deg == pytest.approx(pos, abs=0.001)
        assert fitted.fwhm_deg == pytest.approx(fwhm, rel=0.10)


def test_fit_peaks_doublet_reconstructs_both_components_and_deduplicates() -> None:
    """High-angle Cu Ka1/Ka2 doublet (120 / 120.495 deg) must fit as 1 doublet with low Rwp."""
    lam1, lam2, ratio = 1.54056, 1.54439, 0.5
    pos1 = 120.0
    pos2 = 2.0 * math.degrees(math.asin((lam2 / lam1) * math.sin(math.radians(pos1 / 2.0))))
    x = np.linspace(118.5, 122.0, 3501)
    f1 = 1.0 / (1.0 + ratio)
    area_true = 100.0
    y = (
        20.0
        + area_true * f1 * _pseudo_voigt(x, pos1, 0.04, 0.3, 1.0)
        + area_true * (1.0 - f1) * _pseudo_voigt(x, pos2, 0.04, 0.3, 1.0)
    )
    pat = PowderPattern(x, y, np.full_like(x, 0.5))
    fit = fit_peaks(
        pat,
        wavelength=lam1,
        secondary_wavelength=lam2,
        secondary_ratio=ratio,
        min_separation_deg=0.05,
    )
    assert len(fit.peaks) == 1
    assert fit.rwp_percent < 1.0
    assert fit.peaks[0].position_deg == pytest.approx(pos1, abs=0.002)
    assert fit.peaks[0].integrated_intensity == pytest.approx(area_true, rel=0.03)


def test_fit_peaks_merges_intersecting_windows_without_background_contamination() -> None:
    """Adjacent peaks separated by 0.82 deg (FWHM 0.22) must not contaminate each other."""
    x = np.linspace(25.0, 35.0, 1001)
    y = 15.0 + _pseudo_voigt(x, 30.00, 0.22, 0.35, 100.0) + _pseudo_voigt(x, 30.82, 0.22, 0.35, 100.0)
    pat = PowderPattern(x, y, np.full_like(x, 0.2))
    fit = fit_peaks(pat, min_separation_deg=0.1)
    assert len(fit.peaks) == 2
    assert fit.rwp_percent < 1.0
    for pk in fit.peaks:
        assert pk.integrated_intensity == pytest.approx(100.0, rel=0.03)


def test_analyze_broadening_rank_check_validation_and_error_propagation() -> None:
    from mattercu.diffraction.peaks import FittedPeak

    # Empty peak list -> "no_peaks" (distinct from "instrument_limited").
    empty = analyze_broadening([], wavelength=1.54056, instrument_fwhm_deg=0.05)
    assert "no_peaks" in empty.warnings and "instrument_limited" not in empty.warnings

    # Three identical angles -> collinear_angles warning, no fabricated microstrain/R^2.
    same_angle = [
        FittedPeak(40.0, 0.001, 0.30, 0.01, 0.3, 100.0, 300.0, False, 0),
        FittedPeak(40.0, 0.001, 0.32, 0.01, 0.3, 100.0, 280.0, False, 1),
        FittedPeak(40.0, 0.001, 0.31, 0.01, 0.3, 100.0, 290.0, False, 2),
    ]
    res_col = analyze_broadening(same_angle, wavelength=1.54056, instrument_fwhm_deg=0.05)
    assert "collinear_angles" in res_col.warnings
    assert res_col.microstrain is None and res_col.r_squared is None

    # Invalid inputs raise ValueError cleanly (no NaN R^2=1).
    with pytest.raises(ValueError):
        analyze_broadening(same_angle, wavelength=1.54056, instrument_fwhm_deg=float("nan"))
    with pytest.raises(ValueError):
        analyze_broadening(
            [FittedPeak(40.0, 0.001, -0.2, 0.01, 0.3, 100.0, 300.0, False, 0)],
            wavelength=1.54056,
        )

    # Propagating fwhm_sd_deg: 100x larger peak width SD must yield ~100x larger size SD.
    def _make(sd: float):
        return [
            FittedPeak(25.0, 0.001, 0.35, sd, 0.2, 100.0, 250.0, False, 0),
            FittedPeak(45.0, 0.001, 0.42, sd, 0.2, 100.0, 200.0, False, 1),
            FittedPeak(70.0, 0.001, 0.56, sd, 0.2, 100.0, 150.0, False, 2),
        ]

    small_sd = analyze_broadening(_make(0.001), wavelength=1.54056, instrument_fwhm_deg=0.05)
    large_sd = analyze_broadening(_make(0.100), wavelength=1.54056, instrument_fwhm_deg=0.05)
    assert small_sd.crystallite_size_sd_nm is not None
    assert large_sd.crystallite_size_sd_nm is not None
    assert large_sd.crystallite_size_sd_nm > 10.0 * small_sd.crystallite_size_sd_nm
