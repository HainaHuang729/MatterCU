"""Tests for Issue #8: SCO/SLCO presets, rxis Excel/JSON loader, Cu L3 q-scan, and virtual-spectrometer inversion."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from mattercu.rixs import (
    CuL3QScanModel,
    CuL3VirtualSpectrometerInverter,
    ProvenanceViolationError,
    create_synthetic_rxis_qscan_fixture,
    load_rxis_qscan_dataset,
    load_rxis_v5_baseline_csv,
)
from mattercu.structure import slco, srcuo2


def test_srcuo2_and_slco_presets() -> None:
    s_mat = srcuo2()
    l_mat = slco()
    assert s_mat.name == "SrCuO2"
    assert l_mat.name == "SLCO"
    assert s_mat.n_magnetic == 1
    assert l_mat.n_magnetic == 1
    assert s_mat.sites[0].ion_type == "Cu2+"


def test_rxis_loader_stdlib_xml_openpyxl_and_anti_leakage(tmp_path: Path) -> None:
    cfg_p, xlsx_p = create_synthetic_rxis_qscan_fixture(tmp_path, seed=42)

    # Anti-leakage: Mode A blind prediction strictly forbidden from reading experimental .xlsx targets
    with pytest.raises(ProvenanceViolationError, match="Mode A"):
        load_rxis_qscan_dataset(cfg_p, workbook_path=xlsx_p, mode_guard="ab_initio")

    ds_xml = load_rxis_qscan_dataset(cfg_p, workbook_path=xlsx_p, exclude_h_values=(0.035,), use_stdlib_xml=True)
    ds_ox = load_rxis_qscan_dataset(cfg_p, workbook_path=xlsx_p, exclude_h_values=(0.035,), use_stdlib_xml=False)
    assert len(ds_xml.benchmarks) == 8
    assert len(ds_ox.benchmarks) == 8
    assert ds_xml.polarization == "sigma"
    assert ds_xml.resolution_fwhm_mev == pytest.approx(104.0, abs=1e-6)
    for b_xml, b_ox in zip(ds_xml.benchmarks, ds_ox.benchmarks):
        assert b_xml.already_instrument_broadened is True
        assert b_xml.exp_resolution_fwhm_mev == pytest.approx(104.0, abs=1e-6)
        assert b_xml.eloss_ev is not None and b_ox.eloss_ev is not None
        assert np.allclose(b_xml.eloss_ev, b_ox.eloss_ev, atol=1e-9)
        assert np.allclose(b_xml.intensity, b_ox.intensity, atol=1e-9)

    # Verify v5 CSV baseline loader on synthetic CSV
    csv_p = tmp_path / "v5_sample.csv"
    csv_p.write_text(
        "H,scan_id,reported_magnon_peak_eV,magnon_w0_eV,magnon_gamma_eV\n"
        "0.07,syn_scan_2,0.138,0.151,0.115\n",
        encoding="utf-8",
    )
    rows = load_rxis_v5_baseline_csv(csv_p)
    assert len(rows) == 1
    assert rows[0]["H"] == pytest.approx(0.07)
    assert rows[0]["reported_magnon_peak_eV"] == pytest.approx(0.138)


def test_cu_l3_qscan_model_speed_and_inversion_recovery(tmp_path: Path) -> None:
    pred = CuL3QScanModel("srcuo2", j1_mev=145.0, j2_mev=-6.0).predict(pol_in="sigma")
    assert pred.wall_time_s < 5.0
    assert pred.magnon_q_map.shape[0] == 9
    assert pred.magnon_dispersion_mev[-1] > pred.magnon_dispersion_mev[0]
    assert len(pred.dd_peaks_ev) >= 1 and 1.1 <= pred.dd_peaks_ev[0] <= 2.1

    cfg_p, xlsx_p = create_synthetic_rxis_qscan_fixture(
        tmp_path, j1_true_mev=148.0, j2_true_mev=-6.0, include_continuum=True, seed=7
    )
    ds = load_rxis_qscan_dataset(cfg_p, workbook_path=xlsx_p, exclude_h_values=(0.035,))
    inv = CuL3VirtualSpectrometerInverter(resolution_fwhm_mev=104.0, temperature_k=32.0).fit_dataset(ds)

    assert inv.evaluation_class == "reproduction_or_calibration"
    assert inv.provenance_components["high_energy_continuum"] == "phenomenological_continuum_approximation"
    assert abs(inv.lswt_fit_j1_mev - 148.0) < 18.0
    # Verify negative result: single-magnon without phenomenological continuum misses 0.35-0.75 eV weight
    assert inv.single_magnon_only_high_window_rmse > inv.continuum_full_model_high_window_rmse
