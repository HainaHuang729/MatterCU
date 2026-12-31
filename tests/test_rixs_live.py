"""Tests for fast beamline live QC & triage: xas-qc, emap, and live single-polarization triage."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.signal import fftconvolve

from mattercu.constants import KB_MEV_PER_K
from mattercu.rixs.scan.cli.triage import add_live_parsers, run_emap, run_live, run_xas_qc
from mattercu.rixs.scan.live_triage import (
    EMapScanInput,
    LiveFrameInput,
    XASSpotInput,
    analyze_incident_energy_map,
    render_live_report_html,
    screen_xas_spots,
    triage_live_frames,
)


def _synth_xas(
    energy_ev: np.ndarray,
    *,
    peak_ev: float = 847.8,
    height: float = 1.0,
    fwhm_ev: float = 1.3,
    shoulder_amp: float = 0.08,
    shoulder_offset_ev: float = 1.55,
    shoulder_fwhm_ev: float = 1.2,
    post_step: float = 0.14,
    pre_base: float = 0.5,
    pre_slope: float = 0.002,
    noise_std: float = 0.004,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = 0.5 * fwhm_ev
    main = height * (g * g) / ((energy_ev - peak_ev) ** 2 + g * g)
    gs = 0.5 * shoulder_fwhm_ev
    shoulder = (height * shoulder_amp) * (gs * gs) / (
        (energy_ev - (peak_ev + shoulder_offset_ev)) ** 2 + gs * gs
    )
    step = height * post_step * (0.5 + np.arctan((energy_ev - peak_ev) / 0.6) / np.pi)
    baseline = pre_base + pre_slope * (energy_ev - energy_ev[0])
    noise = rng.normal(0.0, noise_std, size=energy_ev.size) if noise_std > 0 else 0.0
    return baseline + main + shoulder + step + noise


def _synth_dho_spectrum(
    loss_mev: np.ndarray,
    *,
    omega0_mev: float = 120.0,
    gamma_mev: float = 55.0,
    mag_height: float = 80.0,
    elastic_height: float = 250.0,
    elastic_shift_mev: float = 0.0,
    bg_const: float = 12.0,
    bg_slope_per_300mev: float = 6.0,
    resolution_mev: float = 50.0,
    temperature_k: float = 20.0,
) -> np.ndarray:
    sigma = resolution_mev / np.sqrt(8.0 * np.log(2.0))
    xf = np.arange(loss_mev[0] - 200.0, loss_mev[-1] + 200.5, 1.0)
    kbt = temperature_k * KB_MEV_PER_K
    if kbt <= 0.0:
        b = np.maximum(xf, 0.0)
    else:
        abs_x = np.abs(xf)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            b = np.where(abs_x > 1e-9, abs_x / (-np.expm1(-np.minimum(abs_x / kbt, 700.0))), kbt)
            b = b * np.exp(np.maximum(np.minimum(xf, 0.0) / kbt, -700.0))
    raw = 2.0 * gamma_mev * b / ((xf * xf - omega0_mev**2) ** 2 + (2.0 * gamma_mev * xf) ** 2)
    n_k = int(np.ceil(5.0 * sigma))
    kx = np.arange(-n_k, n_k + 1, dtype=float)
    kern = np.exp(-0.5 * (kx / sigma) ** 2)
    kern /= kern.sum()
    conv = fftconvolve(raw, kern, mode="same")
    conv /= max(float(np.max(conv)), 1e-18)
    mag = mag_height * np.interp(loss_mev, xf, conv)
    elastic = elastic_height * np.exp(-0.5 * ((loss_mev - elastic_shift_mev) / sigma) ** 2)
    bg = bg_const + bg_slope_per_300mev * np.maximum(loss_mev, 0.0) / 300.0
    return elastic + bg + mag


# ---------------------------------------------------------------------------
# 1. XAS Pre-Screen Scorer (xas-qc)
# ---------------------------------------------------------------------------


def test_xas_qc_screening_and_reference_ranking():
    e = np.linspace(840.0, 856.0, 161)
    i0_good = np.full_like(e, 100.0)

    good_raw = _synth_xas(e, shoulder_amp=0.06, noise_std=0.003, seed=1) * i0_good
    under_reduced_raw = _synth_xas(e, shoulder_amp=0.72, noise_std=0.003, seed=2) * i0_good
    saturated_raw = np.minimum(good_raw, 125.0)  # flat clipped top
    collapsed_raw = (0.5 + np.random.default_rng(3).normal(0.0, 0.005, size=e.size)) * i0_good
    bad_i0 = i0_good.copy()
    bad_i0[60:65] = 0.0

    spots = [
        XASSpotInput("spot_collapsed", e, collapsed_raw, i0=i0_good, mode="tey"),
        XASSpotInput("spot_under_reduced", e, under_reduced_raw, i0=i0_good, mode="tey"),
        XASSpotInput("spot_saturated", e, saturated_raw, i0=i0_good, mode="tfy"),
        XASSpotInput("spot_good", e, good_raw, i0=i0_good, mode="tey"),
        XASSpotInput("spot_bad_i0", e, good_raw, i0=bad_i0, mode="tey"),
    ]

    ref_y = _synth_xas(e, shoulder_amp=0.06, noise_std=0.001, seed=99)
    scores = screen_xas_spots(
        spots,
        reference_energy_ev=e,
        reference_intensity=ref_y,
    )
    by_id = {s.spot_id: s for s in scores}

    assert scores[0].spot_id == "spot_good"
    assert scores[0].rank == 1
    assert by_id["spot_good"].status == "PASS"
    assert by_id["spot_good"].edge_jump_ratio > 50.0
    assert by_id["spot_good"].reference_cosine_similarity is not None
    assert by_id["spot_good"].reference_cosine_similarity > 0.99
    assert abs(by_id["spot_good"].peak_shift_ev or 0.0) < 0.1

    assert by_id["spot_under_reduced"].status in ("MARGINAL", "REJECT")
    assert (by_id["spot_under_reduced"].shoulder_ratio or 0.0) > (by_id["spot_good"].shoulder_ratio or 0.0) + 0.20
    assert (by_id["spot_under_reduced"].shoulder_delta or 0.0) > 0.20

    assert by_id["spot_saturated"].status == "REJECT"
    assert "saturated" in by_id["spot_saturated"].anomalies

    assert by_id["spot_collapsed"].status == "REJECT"
    assert "collapsed_edge" in by_id["spot_collapsed"].anomalies

    assert by_id["spot_bad_i0"].status == "REJECT"
    assert "i0_nonpositive" in by_id["spot_bad_i0"].anomalies


def test_xas_qc_nan_spike_and_collapsed_i0():
    e = np.linspace(840.0, 856.0, 121)
    clean = _synth_xas(e, shoulder_amp=0.06, noise_std=0.003, seed=5)
    with_nan = clean.copy()
    with_nan[50] = np.nan
    with_spike = clean.copy()
    with_spike[20] += 0.9
    i0_drop = np.full_like(e, 100.0)
    i0_drop[70:75] = 10.0  # collapsed to 10% of median

    scores = screen_xas_spots(
        [
            XASSpotInput("s_nan", e, with_nan),
            XASSpotInput("s_spike", e, with_spike),
            XASSpotInput("s_i0_collapse", e, clean * i0_drop, i0=i0_drop),
        ]
    )
    by_id = {s.spot_id: s for s in scores}
    assert by_id["s_nan"].status == "REJECT"
    assert "nonfinite_values" in by_id["s_nan"].anomalies
    assert by_id["s_i0_collapse"].status == "REJECT"
    assert "i0_collapsed" in by_id["s_i0_collapse"].anomalies
    assert by_id["s_spike"].status == "MARGINAL"
    assert "spike_outlier" in by_id["s_spike"].anomalies
    assert abs((by_id["s_spike"].peak_ev or 0.0) - 847.8) < 0.2


def test_xas_qc_on_published_secno_benchmark():
    bench = Path(__file__).resolve().parents[1] / "data/benchmarks/secno_ccby_xas_fig1cd.csv"
    if not bench.is_file():
        pytest.skip("Benchmark XAS CSV not present.")
    with bench.open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(line for line in f if not line.startswith("#"))
            if r["panel"] == "Figure1c" and float(r["incident_energy_ev"]) <= 858.0
        ]
    e = np.array([float(r["incident_energy_ev"]) for r in rows])
    y = np.array([float(r["intensity_au"]) for r in rows])
    res = screen_xas_spots([XASSpotInput("OP_SECNO_L3", e, y, mode="tey")])
    assert len(res) == 1
    assert res[0].status == "PASS"
    assert 847.4 <= (res[0].peak_ev or 0.0) <= 848.2
    assert res[0].anomalies == ()


# ---------------------------------------------------------------------------
# 2. Incident-Energy RIXS Map Fast Analyzer (emap)
# ---------------------------------------------------------------------------


def test_emap_raman_classification_and_optimal_ei_selection():
    rng = np.random.default_rng(42)
    loss = np.linspace(-80.0, 360.0, 111)
    energies = [846.5, 847.0, 847.5, 848.0, 848.5]
    # Resonance envelope peaking sharply at 847.5 eV
    amplitudes = [35.0, 85.0, 190.0, 110.0, 45.0]
    scans = []
    for k, (ei, amp) in enumerate(zip(energies, amplitudes)):
        mu = _synth_dho_spectrum(
            loss,
            omega0_mev=110.0,
            gamma_mev=35.0,
            mag_height=amp,
            elastic_height=300.0,
            bg_const=15.0,
            bg_slope_per_300mev=5.0,
            resolution_mev=50.0,
        )
        counts = rng.poisson(np.maximum(mu, 1.0)).astype(float)
        scans.append(EMapScanInput(f"ei_{k}", ei, loss, counts, exposure_s=60.0))

    result = analyze_incident_energy_map(scans, target_window_mev=(40.0, 260.0), resolution_mev=50.0)
    assert result.classification == "RAMAN_LIKE"
    assert result.slope is not None and abs(result.slope) <= 0.30
    assert result.median_peak_loss_mev is not None and abs(result.median_peak_loss_mev - 110.0) < 12.0
    assert result.best_incident_ev == pytest.approx(847.5)
    assert result.best_scan_id == "ei_2"
    assert result.points[0].incident_ev == pytest.approx(847.5)
    assert result.points[0].raman_consistent is True


def test_emap_fluorescence_classification():
    rng = np.random.default_rng(7)
    loss = np.linspace(-80.0, 450.0, 133)
    # 5 incident energies spaced by 0.04 eV (= 40 meV) so fixed emission shifts cleanly across [80, 240] meV
    energies = [847.00, 847.04, 847.08, 847.12, 847.16]
    sigma_fl = 24.0
    scans = []
    for k, ei in enumerate(energies):
        fl_center = 85.0 + 1000.0 * (ei - energies[0])  # exact slope = 1.0
        el = 220.0 * np.exp(-0.5 * (loss / 21.0) ** 2)
        fl = 140.0 * np.exp(-0.5 * ((loss - fl_center) / sigma_fl) ** 2)
        mu = 12.0 + el + fl
        counts = rng.poisson(np.maximum(mu, 1.0)).astype(float)
        scans.append(EMapScanInput(f"fl_{k}", ei, loss, counts, exposure_s=60.0))

    result = analyze_incident_energy_map(scans, target_window_mev=(40.0, 300.0), resolution_mev=50.0)
    assert result.classification == "FLUORESCENCE_LIKE"
    assert result.slope is not None and abs(result.slope - 1.0) <= 0.35
    assert result.correlation_r is not None and result.correlation_r >= 0.90
    assert result.best_incident_ev is None
    assert "FLUORESCENCE" in result.recommendation


def test_emap_skips_saturated_energy_unequal_exposure_and_noisy_uncertain():
    rng = np.random.default_rng(11)
    loss = np.linspace(-80.0, 360.0, 111)
    energies = [846.5, 847.0, 847.5, 848.0, 848.5]

    # Case A: 847.5 eV is strongest but saturated -> must skip it and pick 848.0 eV
    # Also test unequal exposure: 847.0 has longer exposure (180 s) vs 848.0 (60 s),
    # while 848.0 has higher true SNR/sqrt(min)!
    amps = [40.0, 75.0, 220.0, 130.0, 50.0]
    exps = [60.0, 180.0, 60.0, 60.0, 60.0]
    scans_sat = []
    for k, (ei, amp, exp) in enumerate(zip(energies, amps, exps)):
        scale = exp / 60.0
        mu = _synth_dho_spectrum(
            loss,
            omega0_mev=110.0,
            gamma_mev=35.0,
            mag_height=amp * scale,
            elastic_height=200.0 * scale,
            bg_const=15.0 * scale,
        )
        counts = rng.poisson(np.maximum(mu, 1.0)).astype(float)
        if k == 2:
            # Flat clipped detector ceiling at 847.5 eV
            counts = np.minimum(counts, 180.0)
        scans_sat.append(EMapScanInput(f"s_{k}", ei, loss, counts, exposure_s=exp))

    res_sat = analyze_incident_energy_map(scans_sat, target_window_mev=(40.0, 260.0), resolution_mev=50.0)
    by_id = {p.scan_id: p for p in res_sat.points}
    assert by_id["s_2"].saturated is True
    assert res_sat.classification == "RAMAN_LIKE"
    assert res_sat.best_incident_ev == pytest.approx(848.0)

    # Case B: Pure noise map -> NO_INELASTIC_SIGNAL
    noisy_scans = [
        EMapScanInput(f"n_{k}", ei, loss, rng.poisson(20.0, size=loss.size).astype(float), exposure_s=30.0)
        for k, ei in enumerate(energies)
    ]
    res_noisy = analyze_incident_energy_map(noisy_scans, target_window_mev=(40.0, 260.0), resolution_mev=50.0)
    assert res_noisy.classification == "NO_INELASTIC_SIGNAL"
    assert res_noisy.best_incident_ev is None

    # Case B2: Significant inelastic peaks with non-Raman / non-fluorescence erratic shifts -> MIXED_OR_UNCERTAIN
    erratic_centers = [85.0, 210.0, 95.0, 225.0, 105.0]
    mixed_scans = []
    for k, (ei, ctr) in enumerate(zip(energies, erratic_centers)):
        mu_m = (
            12.0
            + 200.0 * np.exp(-0.5 * (loss / 21.0) ** 2)
            + 130.0 * np.exp(-0.5 * ((loss - ctr) / 24.0) ** 2)
        )
        mixed_scans.append(EMapScanInput(f"m_{k}", ei, loss, rng.poisson(mu_m).astype(float), exposure_s=60.0))
    res_mixed = analyze_incident_energy_map(mixed_scans, target_window_mev=(40.0, 260.0), resolution_mev=50.0)
    assert res_mixed.classification == "MIXED_OR_UNCERTAIN"
    assert res_mixed.best_incident_ev is None

    # Case C: High-energy dd excitation window (no elastic peak inside window)
    loss_dd = np.linspace(800.0, 2400.0, 161)
    scans_dd = []
    for k, (ei, amp) in enumerate(zip(energies, [40.0, 90.0, 160.0, 100.0, 50.0])):
        dd = amp * np.exp(-0.5 * ((loss_dd - 1550.0) / 85.0) ** 2) + 12.0
        scans_dd.append(EMapScanInput(f"dd_{k}", ei, loss_dd, rng.poisson(dd).astype(float), exposure_s=30.0))
    res_dd = analyze_incident_energy_map(scans_dd, target_window_mev=(1100.0, 2100.0), resolution_mev=50.0)
    assert res_dd.classification == "RAMAN_LIKE"
    assert res_dd.best_incident_ev == pytest.approx(847.5)
    assert res_dd.points[0].elastic_wing_ratio is None


# ---------------------------------------------------------------------------
# 3. Live Single-Polarization Frame Triage (live)
# ---------------------------------------------------------------------------


def test_live_duplicate_frame_exclusion_and_no_double_counting():
    rng = np.random.default_rng(101)
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(loss, omega0_mev=118.0, gamma_mev=48.0, mag_height=70.0, elastic_height=220.0)
    f1 = rng.poisson(mu).astype(float)
    f2 = rng.poisson(mu).astype(float)
    f3 = rng.poisson(mu).astype(float)

    frames = [
        LiveFrameInput("f01", loss, f1, exposure_s=60.0, i0=1000.0),
        LiveFrameInput("f02", loss, f2, exposure_s=60.0, i0=1002.0),
        LiveFrameInput("f03_dup", loss, f2.copy(), exposure_s=60.0, i0=1001.0),
        LiveFrameInput("f04", loss, f3, exposure_s=60.0, i0=998.0),
    ]
    res = triage_live_frames(frames, resolution_mev=50.0, temperature_k=20.0, frame_mode="auto")

    assert res.n_duplicates_skipped == 1
    assert res.n_frames_valid == 3
    assert "DUPLICATE_FRAME" in res.hygiene_flags
    assert res.decision == "CHECK_INSTRUMENT"
    assert res.frames[2].is_duplicate is True
    assert res.frames[2].duplicate_of == "f02"
    assert res.frames[2].excluded is True
    assert res.elapsed_s == pytest.approx(180.0)
    np.testing.assert_allclose(res.cumulative_intensity, f1 + f2 + f3)


def test_live_cumulative_vs_incremental_auto_detection_identical():
    rng = np.random.default_rng(202)
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(loss, omega0_mev=125.0, gamma_mev=50.0, mag_height=85.0, elastic_height=240.0)
    inc = [rng.poisson(mu).astype(float) for _ in range(4)]
    cum = list(np.cumsum(inc, axis=0))

    inc_frames = [
        LiveFrameInput(f"f{k + 1}", loss, inc[k], elapsed_s=60.0 * (k + 1), i0=1000.0)
        for k in range(4)
    ]
    cum_frames = [
        LiveFrameInput(f"f{k + 1}", loss, cum[k], elapsed_s=60.0 * (k + 1), i0=1000.0)
        for k in range(4)
    ]

    r_inc = triage_live_frames(inc_frames, resolution_mev=50.0, temperature_k=20.0, frame_mode="auto")
    r_cum = triage_live_frames(cum_frames, resolution_mev=50.0, temperature_k=20.0, frame_mode="auto")

    assert r_inc.detected_frame_mode == "incremental"
    assert r_cum.detected_frame_mode == "cumulative"
    np.testing.assert_allclose(r_inc.cumulative_intensity, r_cum.cumulative_intensity)
    assert r_inc.elapsed_s == pytest.approx(r_cum.elapsed_s)
    assert r_inc.latest_peak_mev == pytest.approx(r_cum.latest_peak_mev, abs=1e-6)
    assert r_inc.latest_peak_se_mev == pytest.approx(r_cum.latest_peak_se_mev, abs=1e-6)
    assert r_inc.latest_snr == pytest.approx(r_cum.latest_snr, rel=1e-6)
    assert r_inc.decision == r_cum.decision


def test_live_strong_signal_stop_enough_and_minutes_saved():
    rng = np.random.default_rng(303)
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(
        loss,
        omega0_mev=120.0,
        gamma_mev=45.0,
        mag_height=140.0,
        elastic_height=260.0,
        bg_const=10.0,
    )
    frames = [
        LiveFrameInput(f"f{k + 1}", loss, rng.poisson(mu).astype(float), exposure_s=60.0, i0=1000.0)
        for k in range(4)
    ]
    res = triage_live_frames(
        frames,
        resolution_mev=50.0,
        temperature_k=20.0,
        target_se_mev=4.0,
        planned_minutes=30.0,
    )
    assert res.decision == "STOP_ENOUGH"
    assert res.minutes_saved == pytest.approx(26.0)
    assert res.minutes_saved > 0.0
    assert res.estimated_remaining_min == pytest.approx(0.0)
    assert res.latest_peak_mev is not None and abs(res.latest_peak_mev - 118.0) < 8.0
    assert res.latest_peak_se_mev is not None and res.latest_peak_se_mev <= 4.0
    assert res.latest_snr >= 5.0


def test_live_weak_signal_continue_with_finite_remaining_min():
    rng = np.random.default_rng(404)
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(
        loss,
        omega0_mev=125.0,
        gamma_mev=55.0,
        mag_height=14.0,
        elastic_height=140.0,
        bg_const=18.0,
    )
    frames = [
        LiveFrameInput(f"f{k + 1}", loss, rng.poisson(mu).astype(float), exposure_s=60.0, i0=1000.0)
        for k in range(3)
    ]
    res = triage_live_frames(
        frames,
        resolution_mev=50.0,
        temperature_k=20.0,
        target_se_mev=3.0,
        max_budget_min=60.0,
        planned_minutes=30.0,
    )
    assert res.decision == "CONTINUE"
    assert res.estimated_remaining_min is not None
    assert 0.0 < res.estimated_remaining_min <= 60.0
    assert res.minutes_saved == 0.0


def test_live_flux_drop_and_zero_drift_trigger_check_instrument():
    rng = np.random.default_rng(505)
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(loss, omega0_mev=115.0, gamma_mev=45.0, mag_height=90.0, elastic_height=300.0)

    # Case A: Flux drop > 20%
    flux_frames = [
        LiveFrameInput("f1", loss, rng.poisson(mu).astype(float), exposure_s=60.0, i0=1000.0),
        LiveFrameInput("f2", loss, rng.poisson(mu).astype(float), exposure_s=60.0, i0=990.0),
        LiveFrameInput("f3", loss, rng.poisson(0.65 * mu).astype(float), exposure_s=60.0, i0=650.0),
    ]
    r_flux = triage_live_frames(flux_frames, resolution_mev=50.0, temperature_k=20.0)
    assert r_flux.decision == "CHECK_INSTRUMENT"
    assert "FLUX_DROP" in r_flux.hygiene_flags

    # Case B: Zero-energy drift > 3.0 meV on latest frame
    mu_shifted = _synth_dho_spectrum(
        loss,
        omega0_mev=115.0,
        gamma_mev=45.0,
        mag_height=90.0,
        elastic_height=320.0,
        elastic_shift_mev=6.5,
    )
    drift_frames = [
        LiveFrameInput("d1", loss, rng.poisson(mu).astype(float), exposure_s=60.0, i0=1000.0),
        LiveFrameInput("d2", loss, rng.poisson(mu).astype(float), exposure_s=60.0, i0=1000.0),
        LiveFrameInput("d3", loss, rng.poisson(mu_shifted).astype(float), exposure_s=60.0, i0=1000.0),
    ]
    r_drift = triage_live_frames(drift_frames, resolution_mev=50.0, temperature_k=20.0, max_zero_drift_mev=3.0)
    assert r_drift.decision == "CHECK_INSTRUMENT"
    assert "ZERO_DRIFT" in r_drift.hygiene_flags
    assert r_drift.latest_zero_shift_mev is not None and abs(r_drift.latest_zero_shift_mev) > 3.0


def test_live_switch_spot_or_energy_and_physical_dispersion_caveat():
    rng = np.random.default_rng(606)
    loss = np.linspace(-120.0, 360.0, 97)

    # Case A: Elastic-swamped spot (massive elastic peak, tiny magnetic peak)
    mu_swamped = _synth_dho_spectrum(
        loss,
        omega0_mev=115.0,
        gamma_mev=55.0,
        mag_height=8.0,
        elastic_height=6000.0,
        bg_const=15.0,
    )
    swamped_frames = [
        LiveFrameInput(f"s{k + 1}", loss, rng.poisson(mu_swamped).astype(float), exposure_s=60.0, i0=1000.0)
        for k in range(4)
    ]
    r_swamp = triage_live_frames(
        swamped_frames,
        resolution_mev=50.0,
        temperature_k=20.0,
        min_triage_s=180.0,
        max_elastic_ratio=40.0,
    )
    assert r_swamp.decision == "SWITCH_SPOT_OR_ENERGY"
    assert r_swamp.physical_dispersion_caveat
    assert "dispersion" in r_swamp.physical_dispersion_caveat.lower()
    assert any("dispersion" in r.lower() for r in r_swamp.reasons)

    # Case B: Hopeless ultra-weak / empty magnetic region after min_triage_s
    mu_empty = _synth_dho_spectrum(
        loss,
        omega0_mev=120.0,
        gamma_mev=55.0,
        mag_height=0.0,
        elastic_height=180.0,
        bg_const=16.0,
    )
    empty_frames = [
        LiveFrameInput(f"e{k + 1}", loss, rng.poisson(mu_empty).astype(float), exposure_s=60.0, i0=1000.0)
        for k in range(4)
    ]
    r_empty = triage_live_frames(
        empty_frames,
        resolution_mev=50.0,
        temperature_k=20.0,
        min_triage_s=180.0,
        max_budget_min=60.0,
    )
    assert r_empty.decision == "SWITCH_SPOT_OR_ENERGY"
    assert r_empty.physical_dispersion_caveat

    # Case C: --different-q protects weak valid signal from same-geometry reference rejection while keeping caveat
    mu_mod = _synth_dho_spectrum(
        loss,
        omega0_mev=125.0,
        gamma_mev=55.0,
        mag_height=14.0,
        elastic_height=140.0,
        bg_const=18.0,
    )
    mod_frames = [
        LiveFrameInput(f"m{k + 1}", loss, rng.poisson(mu_mod).astype(float), exposure_s=60.0, i0=1000.0)
        for k in range(3)
    ]
    r_same_q = triage_live_frames(
        mod_frames,
        resolution_mev=50.0,
        temperature_k=20.0,
        target_se_mev=3.0,
        min_triage_s=180.0,
        reference_snr_per_sqrt_min=40.0,
        different_q=False,
    )
    r_diff_q = triage_live_frames(
        mod_frames,
        resolution_mev=50.0,
        temperature_k=20.0,
        target_se_mev=3.0,
        min_triage_s=180.0,
        reference_snr_per_sqrt_min=40.0,
        different_q=True,
    )
    assert r_same_q.decision == "SWITCH_SPOT_OR_ENERGY"
    assert r_diff_q.decision == "CONTINUE"
    assert r_diff_q.physical_dispersion_caveat


def test_live_10_frames_runtime_under_one_second():
    rng = np.random.default_rng(707)
    loss = np.linspace(-120.0, 360.0, 121)
    mu = _synth_dho_spectrum(loss, omega0_mev=118.0, gamma_mev=52.0, mag_height=50.0, elastic_height=220.0)
    frames = [
        LiveFrameInput(f"t{k + 1:02d}", loss, rng.poisson(mu).astype(float), exposure_s=30.0, i0=1000.0)
        for k in range(10)
    ]
    t0 = time.perf_counter()
    res = triage_live_frames(frames, resolution_mev=50.0, temperature_k=20.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"10-frame live triage took {elapsed:.3f}s (must be < 1.0s)"
    assert res.n_frames_valid == 10
    assert res.latest_peak_mev is not None and abs(res.latest_peak_mev - 118.0) < 8.0
    assert res.sqrt_time_exponent is not None and 0.25 <= res.sqrt_time_exponent <= 0.85


def test_live_positive_only_grid_and_nan_saturated_hygiene():
    rng = np.random.default_rng(909)
    # Positive-only loss grid (0..360 meV, no gain side)
    loss_pos = np.linspace(0.0, 360.0, 91)
    mu = _synth_dho_spectrum(loss_pos, omega0_mev=120.0, gamma_mev=45.0, mag_height=130.0, elastic_height=220.0)
    pos_frames = [
        LiveFrameInput(f"p{k + 1}", loss_pos, rng.poisson(mu).astype(float), exposure_s=60.0, i0=1000.0)
        for k in range(4)
    ]
    r_pos = triage_live_frames(pos_frames, resolution_mev=50.0, temperature_k=20.0, target_se_mev=4.5)
    assert r_pos.decision == "STOP_ENOUGH"
    assert r_pos.latest_zero_shift_mev is None  # honest: no gain side to measure zero shift

    # NaN frame excluded + triggers CHECK_INSTRUMENT
    bad_y = rng.poisson(mu).astype(float)
    bad_y[10] = np.nan
    nan_frames = [
        LiveFrameInput("n1", loss_pos, rng.poisson(mu).astype(float), exposure_s=60.0),
        LiveFrameInput("n2_bad", loss_pos, bad_y, exposure_s=60.0),
        LiveFrameInput("n3", loss_pos, rng.poisson(mu).astype(float), exposure_s=60.0),
    ]
    r_nan = triage_live_frames(nan_frames, resolution_mev=50.0, temperature_k=20.0)
    assert r_nan.decision == "CHECK_INSTRUMENT"
    assert "NONFINITE_DATA" in r_nan.hygiene_flags
    assert r_nan.n_frames_valid == 2
    assert np.isfinite(r_nan.cumulative_intensity).all()

    # Saturated frame triggers CHECK_INSTRUMENT
    sat_y = np.minimum(rng.poisson(mu).astype(float), 140.0)
    sat_frames = [
        LiveFrameInput("sat1", loss_pos, rng.poisson(mu).astype(float), exposure_s=60.0),
        LiveFrameInput("sat2", loss_pos, sat_y, exposure_s=60.0),
    ]
    r_sat = triage_live_frames(sat_frames, resolution_mev=50.0, temperature_k=20.0)
    assert r_sat.decision == "CHECK_INSTRUMENT"
    assert "SATURATED" in r_sat.hygiene_flags


# ---------------------------------------------------------------------------
# 4. End-to-End CLI Smoke Tests (xas-qc, emap, live CSV & directory + HTML)
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mattercu rixs-scan")
    actions = parser.add_subparsers(dest="action", required=True)
    add_live_parsers(actions)
    return parser


def test_cli_end_to_end_xas_emap_and_live_outputs(tmp_path: Path, capsys):
    parser = _build_parser()
    rng = np.random.default_rng(808)

    # 1) xas-qc CLI
    e = np.linspace(840.0, 856.0, 121)
    xas_csv = tmp_path / "xas_spots.csv"
    ref_csv = tmp_path / "xas_ref.csv"
    good = _synth_xas(e, shoulder_amp=0.07, noise_std=0.003, seed=10)
    bad = _synth_xas(e, shoulder_amp=0.80, noise_std=0.003, seed=11)
    with xas_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, ["spot_id", "energy_ev", "intensity", "i0", "mode"])
        w.writeheader()
        for sid, y in (("good_spot", good), ("bad_spot", bad)):
            for ev, iv in zip(e, y):
                w.writerow(dict(spot_id=sid, energy_ev=f"{ev:.4f}", intensity=f"{iv * 100:.6f}", i0="100.0", mode="tey"))
    with ref_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, ["energy_ev", "intensity"])
        w.writeheader()
        for ev, iv in zip(e, _synth_xas(e, shoulder_amp=0.07, noise_std=0.001, seed=12)):
            w.writerow(dict(energy_ev=f"{ev:.4f}", intensity=f"{iv:.6f}"))

    out_xas = tmp_path / "out_xas"
    args_xas = parser.parse_args(["xas-qc", str(xas_csv), "--reference", str(ref_csv), "--out", str(out_xas)])
    assert run_xas_qc(args_xas) == 0
    summary_xas = json.loads(capsys.readouterr().out)
    assert summary_xas["best_spot_id"] == "good_spot"
    assert (out_xas / "xas_scores.csv").is_file()
    assert (out_xas / "run.json").is_file()
    assert (out_xas / "review.json").is_file()
    # Reusing the same output directory must fail safely
    with pytest.raises(ValueError, match="fresh output directory"):
        run_xas_qc(args_xas)

    # 2) emap CLI
    loss = np.linspace(-80.0, 340.0, 106)
    emap_csv = tmp_path / "emap.csv"
    with emap_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, ["scan_id", "incident_ev", "loss_mev", "intensity", "exposure_s"])
        w.writeheader()
        for k, (ei, amp) in enumerate(zip([846.5, 847.0, 847.5, 848.0, 848.5], [30, 80, 180, 95, 40])):
            mu = _synth_dho_spectrum(loss, omega0_mev=110.0, gamma_mev=35.0, mag_height=amp, elastic_height=250.0)
            y = rng.poisson(np.maximum(mu, 1.0))
            for lv, iv in zip(loss, y):
                w.writerow(dict(scan_id=f"e{k}", incident_ev=ei, loss_mev=f"{lv:.3f}", intensity=iv, exposure_s=60.0))

    out_emap = tmp_path / "out_emap"
    args_emap = parser.parse_args(
        ["emap", str(emap_csv), "--target-window", "40", "260", "--resolution-mev", "50", "--out", str(out_emap)]
    )
    assert run_emap(args_emap) == 0
    summary_emap = json.loads(capsys.readouterr().out)
    assert summary_emap["classification"] == "RAMAN_LIKE"
    assert summary_emap["best_incident_ev"] == pytest.approx(847.5)
    assert (out_emap / "emap_scores.csv").is_file()
    assert (out_emap / "run.json").is_file()

    # 3) live CLI (directory of per-frame CSVs + offline zero-CDN HTML report)
    frame_dir = tmp_path / "live_frames"
    frame_dir.mkdir()
    mu_live = _synth_dho_spectrum(loss, omega0_mev=120.0, gamma_mev=45.0, mag_height=135.0, elastic_height=250.0)
    for k in range(4):
        y = rng.poisson(np.maximum(mu_live, 1.0))
        with (frame_dir / f"frame_{k + 1:02d}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, ["loss_mev", "intensity", "exposure_s", "i0"])
            w.writeheader()
            for lv, iv in zip(loss, y):
                w.writerow(dict(loss_mev=f"{lv:.3f}", intensity=iv, exposure_s=60.0, i0=1000.0))

    out_live = tmp_path / "out_live"
    args_live = parser.parse_args(
        [
            "live",
            str(frame_dir),
            "--resolution-mev",
            "50",
            "--temperature-k",
            "20",
            "--target-se-mev",
            "4.0",
            "--planned-min",
            "30",
            "--out",
            str(out_live),
        ]
    )
    assert run_live(args_live) == 0
    summary_live = json.loads(capsys.readouterr().out)
    assert summary_live["decision"] == "STOP_ENOUGH"
    assert summary_live["minutes_saved"] == pytest.approx(26.0)
    assert (out_live / "frames.csv").is_file()
    assert (out_live / "latest_fit.csv").is_file()
    assert (out_live / "run.json").is_file()
    assert (out_live / "review.json").is_file()
    html_path = out_live / "live_report.html"
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "STOP_ENOUGH" in html_text
    assert "<svg" in html_text
    assert "http://" not in html_text and "https://" not in html_text

    # Also verify single multi-frame CSV input for live CLI
    single_csv = tmp_path / "live_single.csv"
    with single_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, ["frame_id", "loss_mev", "intensity", "exposure_s", "i0", "resolution_mev"])
        w.writeheader()
        for k in range(3):
            y = rng.poisson(np.maximum(mu_live, 1.0))
            for lv, iv in zip(loss, y):
                w.writerow(
                    dict(
                        frame_id=f"s{k + 1}",
                        loss_mev=f"{lv:.3f}",
                        intensity=iv,
                        exposure_s=60.0,
                        i0=1000.0,
                        resolution_mev=50.0,
                    )
                )
    out_live_single = tmp_path / "out_live_single"
    args_single = parser.parse_args(["live", str(single_csv), "--out", str(out_live_single)])
    assert run_live(args_single) == 0
    _ = json.loads(capsys.readouterr().out)
    assert (out_live_single / "live_report.html").is_file()

    # Direct HTML render sanity check on SWITCH_SPOT_OR_ENERGY caveat rendering
    empty_frames = [
        LiveFrameInput(f"x{k}", loss, np.full_like(loss, 10.0), exposure_s=100.0)
        for k in range(3)
    ]
    r_sw = triage_live_frames(empty_frames, resolution_mev=50.0, temperature_k=20.0)
    html_sw = render_live_report_html(r_sw)
    assert "Physical-Dispersion Guard" in html_sw
    assert "http://" not in html_sw and "https://" not in html_sw


# ---------------------------------------------------------------------------
# 5. Adversarial Audit Regression Tests (B1-B6, I5, I7)
# ---------------------------------------------------------------------------


def test_b1_scale_invariant_svd_covariance_and_rank_deficiency():
    """B1: Intensity rescaling (1e-6 vs 1.25e-7) must yield matching peak_se_mev and decision."""
    from mattercu.rixs.scan.live_triage import _svd_covariance

    rng = np.random.default_rng(1)
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(
        loss,
        omega0_mev=120.0,
        gamma_mev=50.0,
        mag_height=15.0,
        elastic_height=160.0,
        bg_const=18.0,
    )
    raw_frames = [rng.poisson(mu).astype(float) for _ in range(3)]

    r_hi = triage_live_frames(
        [LiveFrameInput(f"f{i}", loss, y * 1e-6, exposure_s=60.0) for i, y in enumerate(raw_frames)],
        resolution_mev=50.0,
        temperature_k=20.0,
    )
    r_lo = triage_live_frames(
        [LiveFrameInput(f"f{i}", loss, y * 1.25e-7, exposure_s=60.0) for i, y in enumerate(raw_frames)],
        resolution_mev=50.0,
        temperature_k=20.0,
    )

    assert r_hi.cov_valid is True and r_lo.cov_valid is True
    assert r_hi.latest_peak_se_mev is not None and r_lo.latest_peak_se_mev is not None
    assert r_hi.decision == "CONTINUE"
    assert r_lo.decision == "CONTINUE"
    assert r_lo.latest_peak_se_mev == pytest.approx(r_hi.latest_peak_se_mev, rel=0.01)

    # Explicitly verify rank-deficient Jacobian is rejected by _svd_covariance.
    j_rank_def = np.array([[1.0, 2.0, 2.0], [3.0, 4.0, 4.0], [5.0, 6.0, 6.0], [7.0, 8.0, 8.0]])
    cov_bad, ok_bad = _svd_covariance(j_rank_def, sigma2=1.0)
    assert ok_bad is False
    assert cov_bad is None


def test_b2_refuse_mismatched_metadata_and_no_fake_minutes_saved(tmp_path: Path, capsys):
    """B2: Refuse merging distinct momenta/settings and never fabricate minutes_saved without timing."""
    parser = _build_parser()
    unpaired = Path(__file__).resolve().parents[1] / "examples/rixs_unpaired.csv"
    assert unpaired.is_file()

    # Running live CLI on examples/rixs_unpaired.csv (H=0.20, 0.25, 0.30) must fail cleanly.
    args_bad = parser.parse_args(["live", str(unpaired), "--out", str(tmp_path / "out_unpaired")])
    with pytest.raises(ValueError, match=r"mismatched momentum \(H, K, L\)"):
        run_live(args_bad)

    # Direct API metadata mismatch checks (polarization, sample, incident_ev, two_theta_deg).
    loss = np.linspace(-120.0, 360.0, 97)
    mu = _synth_dho_spectrum(loss, omega0_mev=120.0, gamma_mev=45.0, mag_height=120.0, elastic_height=220.0)
    rng = np.random.default_rng(22)
    f1, f2 = rng.poisson(mu).astype(float), rng.poisson(mu).astype(float)

    with pytest.raises(ValueError, match="mismatched polarization"):
        triage_live_frames(
            [
                LiveFrameInput("p1", loss, f1, exposure_s=60.0, polarization="pi"),
                LiveFrameInput("p2", loss, f2, exposure_s=60.0, polarization="sigma"),
            ],
            resolution_mev=50.0,
            temperature_k=20.0,
        )
    with pytest.raises(ValueError, match="mismatched incident_ev"):
        triage_live_frames(
            [
                LiveFrameInput("e1", loss, f1, exposure_s=60.0, incident_ev=847.5),
                LiveFrameInput("e2", loss, f2, exposure_s=60.0, incident_ev=848.0),
            ],
            resolution_mev=50.0,
            temperature_k=20.0,
        )

    # Running without timing columns (and without --frame-exposure-s) must set has_timing=False and minutes_saved=None.
    no_timing_csv = tmp_path / "no_timing.csv"
    with no_timing_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, ["frame_id", "H", "K", "L", "resolution_mev", "temperature_k", "loss_mev", "intensity"])
        w.writeheader()
        for k in range(3):
            y = rng.poisson(mu)
            for lv, iv in zip(loss, y):
                w.writerow(
                    dict(
                        frame_id=f"f{k + 1}",
                        H=0.20,
                        K=0.00,
                        L=0.40,
                        resolution_mev=50.0,
                        temperature_k=25.0,
                        loss_mev=f"{lv:.3f}",
                        intensity=iv,
                    )
                )

    out_nt = tmp_path / "out_no_timing"
    args_nt = parser.parse_args(["live", str(no_timing_csv), "--out", str(out_nt)])
    assert run_live(args_nt) == 0
    summary_nt = json.loads(capsys.readouterr().out)
    assert summary_nt["has_timing"] is False
    assert summary_nt["elapsed_s"] is None
    assert summary_nt["elapsed_min"] is None
    assert summary_nt["minutes_saved"] is None
    assert summary_nt["estimated_remaining_min"] is None
    assert (out_nt / "live_report.html").is_file()

    # Providing explicit --frame-exposure-s restores honest timing.
    out_exp = tmp_path / "out_explicit_exp"
    args_exp = parser.parse_args(["live", str(no_timing_csv), "--frame-exposure-s", "90", "--out", str(out_exp)])
    assert run_live(args_exp) == 0
    summary_exp = json.loads(capsys.readouterr().out)
    assert summary_exp["has_timing"] is True
    assert summary_exp["elapsed_s"] == pytest.approx(270.0)
    assert summary_exp["minutes_saved"] is not None


def test_b3_cumulative_10_1_1_low_count_and_non_monotonic_timestamps():
    """B3: [10, 1, 1] min cumulative frames must not triple-count; low-count & bad timestamps handled safely."""
    loss = np.linspace(-120.0, 360.0, 97)
    mu_1min = _synth_dho_spectrum(
        loss,
        omega0_mev=120.0,
        gamma_mev=45.0,
        mag_height=60.0,
        elastic_height=200.0,
        bg_const=12.0,
    )

    # Exact [10, 1, 1] min cumulative counterexample (+20% total growth) across seeds, with & without timing.
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        f10 = rng.poisson(10.0 * mu_1min).astype(float)
        f11 = f10 + rng.poisson(1.0 * mu_1min).astype(float)
        f12 = f11 + rng.poisson(1.0 * mu_1min).astype(float)

        for with_time in (True, False):
            frames = [
                LiveFrameInput("f1", loss, f10, elapsed_s=600.0 if with_time else None),
                LiveFrameInput("f2", loss, f11, elapsed_s=660.0 if with_time else None),
                LiveFrameInput("f3", loss, f12, elapsed_s=720.0 if with_time else None),
            ]
            res = triage_live_frames(frames, resolution_mev=50.0, temperature_k=20.0, frame_mode="auto")
            assert res.detected_frame_mode == "cumulative"
            np.testing.assert_allclose(res.cumulative_intensity, f12)

    # Ultra-low-count 0.05/bin across 25 seeds: zero false STOP_ENOUGH and zero double-counting.
    for seed in range(25):
        rng = np.random.default_rng(2000 + seed)
        f1 = rng.poisson(0.05, size=loss.size).astype(float)
        f2 = f1 + rng.poisson(0.005, size=loss.size).astype(float)
        f3 = f2 + rng.poisson(0.005, size=loss.size).astype(float)
        res_lc = triage_live_frames(
            [
                LiveFrameInput("lc1", loss, f1, elapsed_s=600.0),
                LiveFrameInput("lc2", loss, f2, elapsed_s=660.0),
                LiveFrameInput("lc3", loss, f3, elapsed_s=720.0),
            ],
            resolution_mev=50.0,
            temperature_k=20.0,
            frame_mode="auto",
        )
        assert res_lc.decision != "STOP_ENOUGH"
        assert float(np.sum(res_lc.cumulative_intensity)) <= float(np.sum(f3)) + 1e-6

    # Non-monotonic timestamps must trigger NON_MONOTONIC_TIMESTAMPS -> CHECK_INSTRUMENT.
    rng = np.random.default_rng(333)
    bad_ts_frames = [
        LiveFrameInput("t1", loss, rng.poisson(mu_1min).astype(float), elapsed_s=60.0),
        LiveFrameInput("t2", loss, rng.poisson(mu_1min).astype(float), elapsed_s=180.0),
        LiveFrameInput("t3", loss, rng.poisson(mu_1min).astype(float), elapsed_s=120.0),
    ]
    res_ts = triage_live_frames(bad_ts_frames, resolution_mev=50.0, temperature_k=20.0)
    assert res_ts.decision == "CHECK_INSTRUMENT"
    assert "NON_MONOTONIC_TIMESTAMPS" in res_ts.hygiene_flags

    # Explicit frame_mode always takes absolute priority.
    res_explicit = triage_live_frames(
        [
            LiveFrameInput("e1", loss, f10, elapsed_s=600.0),
            LiveFrameInput("e2", loss, f11, elapsed_s=660.0),
            LiveFrameInput("e3", loss, f12, elapsed_s=720.0),
        ],
        resolution_mev=50.0,
        temperature_k=20.0,
        frame_mode="cumulative",
    )
    assert res_explicit.detected_frame_mode == "cumulative"
    assert "AMBIGUOUS_FRAME_MODE" not in res_explicit.hygiene_flags


def test_b4_competing_phonon_shoulder_blocks_false_stop_enough():
    """B4: Weak 108 meV magnon + 65 meV shoulder must yield 0/20 wrong STOP_ENOUGH while clean control stops."""
    loss = np.linspace(-120.0, 360.0, 97)
    mu_phonon_trap = (
        _synth_dho_spectrum(
            loss,
            omega0_mev=110.0,
            gamma_mev=40.0,
            mag_height=10.0,
            elastic_height=1000.0,
            bg_const=12.0,
            resolution_mev=50.0,
        )
        + 80.0 * np.exp(-0.5 * ((loss - 65.0) / 24.0) ** 2)
    )

    wrong_stops = 0
    flagged = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        frames = [
            LiveFrameInput(f"f{k + 1}", loss, rng.poisson(mu_phonon_trap).astype(float), exposure_s=60.0)
            for k in range(4)
        ]
        res = triage_live_frames(frames, resolution_mev=50.0, temperature_k=20.0)
        if res.decision == "STOP_ENOUGH":
            wrong_stops += 1
        if "PHONON_AMBIGUITY" in res.hygiene_flags:
            flagged += 1
            assert res.latest_model_shift_mev is not None and res.latest_model_shift_mev > 8.0

    assert wrong_stops == 0
    assert flagged >= 18

    # Clean strong magnon control without phonon shoulder still cleanly triggers STOP_ENOUGH.
    rng_ctrl = np.random.default_rng(4242)
    mu_clean = _synth_dho_spectrum(
        loss,
        omega0_mev=120.0,
        gamma_mev=45.0,
        mag_height=140.0,
        elastic_height=260.0,
        bg_const=10.0,
        resolution_mev=50.0,
    )
    ctrl_frames = [
        LiveFrameInput(f"c{k + 1}", loss, rng_ctrl.poisson(mu_clean).astype(float), exposure_s=60.0)
        for k in range(4)
    ]
    res_ctrl = triage_live_frames(ctrl_frames, resolution_mev=50.0, temperature_k=20.0, target_se_mev=4.0)
    assert res_ctrl.decision == "STOP_ENOUGH"
    assert "PHONON_AMBIGUITY" not in res_ctrl.hygiene_flags


def test_b5_emap_pure_elastic_null_and_demo_csv_resolution_inheritance(tmp_path: Path, capsys):
    """B5: Pure elastic peak (0 inelastic) must give 0/30 RAMAN_LIKE; demo CSV inherits 67 meV & picks 847.5 eV."""
    loss = np.linspace(-150.0, 350.0, 101)
    energies = [846.5, 847.0, 847.5, 848.0, 848.5]
    mu_el = 12.0 + 10000.0 * np.exp(-4.0 * np.log(2.0) * (loss / 67.0) ** 2)

    fp_67 = 0
    fp_50 = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        scans = [
            EMapScanInput(f"el_{k}", ei, loss, rng.poisson(mu_el).astype(float), exposure_s=60.0)
            for k, ei in enumerate(energies)
        ]
        r67 = analyze_incident_energy_map(scans, resolution_mev=67.0)
        r50 = analyze_incident_energy_map(scans, resolution_mev=50.0)
        if r67.classification == "RAMAN_LIKE":
            fp_67 += 1
        if r50.classification == "RAMAN_LIKE":
            fp_50 += 1
        assert r67.classification == "NO_INELASTIC_SIGNAL"
        assert r67.best_incident_ev is None
        assert "elastic-only null model" in r67.recommendation.lower()
        assert r50.classification == "NO_INELASTIC_SIGNAL"
        assert r50.best_incident_ev is None

    assert fp_67 == 0
    assert fp_50 == 0

    # examples/rixs_emap_demo.csv via CLI without --resolution-mev inherits 67.0 meV and picks 847.5 eV.
    demo_emap = Path(__file__).resolve().parents[1] / "examples/rixs_emap_demo.csv"
    assert demo_emap.is_file()
    parser = _build_parser()
    out_emap = tmp_path / "out_emap_demo"
    args_e = parser.parse_args(["emap", str(demo_emap), "--out", str(out_emap)])
    assert run_emap(args_e) == 0
    summary_e = json.loads(capsys.readouterr().out)
    run_e = json.loads((out_emap / "run.json").read_text(encoding="utf-8"))
    assert summary_e["classification"] == "RAMAN_LIKE"
    assert summary_e["best_incident_ev"] == pytest.approx(847.5)
    assert run_e["resolution_mev"] == pytest.approx(67.0)


def test_b6_xas_truncated_scan_guard_and_secno_panel_splitting(tmp_path: Path, capsys):
    """B6 & I7: Truncated SECNO XAS must be INCOMPLETE (never PASS/100); benchmark CSV splits panels cleanly."""
    bench = Path(__file__).resolve().parents[1] / "data/benchmarks/secno_ccby_xas_fig1cd.csv"
    if not bench.is_file():
        pytest.skip("Benchmark XAS CSV not present.")
    with bench.open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(line for line in f if not line.startswith("#"))
            if r["panel"] == "Figure1c" and float(r["incident_energy_ev"]) <= 858.0
        ]
    e_full = np.array([float(r["incident_energy_ev"]) for r in rows])
    y_full = np.array([float(r["intensity_au"]) for r in rows])
    mask_trunc = e_full <= 847.1
    mask_no_sh = e_full <= 849.0

    scores = screen_xas_spots(
        [
            XASSpotInput("secno_trunc_847p1", e_full[mask_trunc], y_full[mask_trunc], mode="tey"),
            XASSpotInput("secno_no_shoulder_849", e_full[mask_no_sh], y_full[mask_no_sh], mode="tey"),
            XASSpotInput("secno_full", e_full, y_full, mode="tey"),
        ]
    )
    by_id = {s.spot_id: s for s in scores}

    assert scores[0].spot_id == "secno_full"
    assert scores[0].status == "PASS"
    assert by_id["secno_trunc_847p1"].status == "INCOMPLETE"
    assert by_id["secno_trunc_847p1"].quality_score <= 40.0
    assert by_id["secno_trunc_847p1"].rank > by_id["secno_full"].rank
    assert "TRUNCATED_SCAN" in by_id["secno_trunc_847p1"].anomalies
    assert "MISSING_SHOULDER_COVERAGE" in by_id["secno_trunc_847p1"].anomalies

    assert by_id["secno_no_shoulder_849"].status == "INCOMPLETE"
    assert by_id["secno_no_shoulder_849"].shoulder_ratio is None
    assert "MISSING_SHOULDER_COVERAGE" in by_id["secno_no_shoulder_849"].anomalies

    # Running xas-qc CLI directly on secno_ccby_xas_fig1cd.csv splits Figure1c & Figure1d without error.
    parser = _build_parser()
    out_xas = tmp_path / "out_secno_xas"
    args_x = parser.parse_args(["xas-qc", str(bench), "--out", str(out_xas)])
    assert run_xas_qc(args_x) == 0
    summary_x = json.loads(capsys.readouterr().out)
    assert summary_x["spots"] == 2
    assert summary_x["passed"] == 2
    assert summary_x["best_spot_id"] in ("OP_SECNO:Figure1c", "OP_SECNO:Figure1d")


def test_i5_i7_strong_elastic_frame1_secno_zero_drift_and_metadata_recording(tmp_path: Path, capsys):
    """I5 & I7: Strong elastic frame-1 CONTINUE guard, pre-subtracted zero-drift UNAVAILABLE, CLI run.json values."""
    # I5a: Frame 1 with strong elastic wing (>40) AND well-resolved magnetic peak returns CONTINUE (not SWITCH).
    rng = np.random.default_rng(77)
    loss = np.linspace(-120.0, 360.0, 97)
    mu_strong_el = _synth_dho_spectrum(
        loss,
        omega0_mev=125.0,
        gamma_mev=42.0,
        mag_height=200.0,
        elastic_height=12000.0,
        bg_const=12.0,
        resolution_mev=50.0,
    )
    res_f1 = triage_live_frames(
        [LiveFrameInput("f1", loss, rng.poisson(mu_strong_el).astype(float), exposure_s=300.0)],
        resolution_mev=50.0,
        temperature_k=20.0,
        min_triage_s=180.0,
        max_elastic_ratio=40.0,
        target_se_mev=4.0,
        min_snr=5.0,
    )
    assert res_f1.latest_elastic_to_target_ratio is not None and res_f1.latest_elastic_to_target_ratio > 40.0
    assert res_f1.latest_peak_se_mev is not None and res_f1.latest_peak_se_mev <= 4.0
    assert res_f1.latest_snr >= 5.0
    assert res_f1.decision == "CONTINUE"

    # I5b: Pre-subtracted SECNO Fig. 2c spectrum (no elastic peak near 0) must set zero_shift_status=UNAVAILABLE.
    fig2c = Path(__file__).resolve().parents[1] / "data/benchmarks/secno_op_fig2c.csv"
    if fig2c.is_file():
        with fig2c.open(encoding="utf-8-sig") as f:
            rows2c = [
                r
                for r in csv.DictReader(line for line in f if not line.startswith("#"))
                if r["direction"] == "h0" and r["h_fig2c_rlu"] == "0.05"
            ]
        x2c = np.array([float(r["loss_mev"]) for r in rows2c])
        y2c = np.array([float(r["intensity_au"]) for r in rows2c])
        res_2c = triage_live_frames(
            [LiveFrameInput("secno_2c", x2c, y2c, exposure_s=60.0)],
            resolution_mev=67.0,
            temperature_k=30.0,
        )
        assert res_2c.zero_shift_status == "UNAVAILABLE"
        assert res_2c.latest_zero_shift_mev is None
        assert "ZERO_DRIFT" not in res_2c.hygiene_flags
        assert res_2c.decision != "CHECK_INSTRUMENT"

    # I7: live CLI inherits resolution_mev & temperature_k from CSV and writes actual finite values into run.json.
    demo_live = Path(__file__).resolve().parents[1] / "examples/rixs_live_frames_demo.csv"
    assert demo_live.is_file()
    parser = _build_parser()
    out_live = tmp_path / "out_live_demo"
    args_l = parser.parse_args(["live", str(demo_live), "--out", str(out_live)])
    assert run_live(args_l) == 0
    _ = json.loads(capsys.readouterr().out)
    run_j = json.loads((out_live / "run.json").read_text(encoding="utf-8"))
    assert run_j["resolution_mev"] == pytest.approx(67.0)
    assert run_j["temperature_k"] == pytest.approx(30.0)
    assert run_j["has_timing"] is True
