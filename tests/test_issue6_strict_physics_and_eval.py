"""Tests for Issue #6 P0: DOI/provenance hardening, strict_physics mode, UQ budget, and full-spectrum eval."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from mattercu.electronic.abinitio_params import MissingMicroscopicParameterError
from mattercu.rixs import (
    FrozenExperimentalBenchmark,
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
    UnifiedRIXSPredictor,
    evaluate_prediction_blind,
    validate_prediction_config,
)
from mattercu.rixs.literature_library import DEFAULT_LITERATURE_ENTRIES


def test_chen2024_doi_erratum_and_ndnio2_yaml_honesty() -> None:
    chen = DEFAULT_LITERATURE_ENTRIES["chen2024_la3ni2o7_l3"]
    assert chen.doi == "10.1038/s41467-024-53863-5"
    assert chen.metadata["erratum_doi"] == "10.1038/s41467-024-54993-6"
    assert chen.metadata["zenodo_doi"] == "10.5281/zenodo.13955595"

    srcuo2_ref = DEFAULT_LITERATURE_ENTRIES["srcuo2_cu_l3_ref"]
    assert srcuo2_ref.edge == "Cu_L3"

    nd_yaml = Path(__file__).resolve().parents[1] / "examples" / "configs" / "ndnio2_abinitio.yaml"
    cfg = PredictionConfig.from_yaml(nd_yaml)
    assert cfg.parameters["U_dd_ev"].origin == "explicit_assumption"
    assert cfg.parameters["U_dd_ev"].is_assumption is True


def test_strict_physics_blocks_heuristics_and_missing_slater() -> None:
    # 1. Rejects dry_run under strict_physics
    cfg_dry = PredictionConfig(material="NdNiO2", mode="ab_initio", dry_run=True, strict_physics=True)
    with pytest.raises(ProvenanceViolationError, match="dry_run"):
        validate_prediction_config(cfg_dry)

    # 2. Rejects unsubstantiated ab_initio_crpa
    cfg_crpa = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        strict_physics=True,
        parameters={
            "U_dd_ev": ParameterSpec(5.0, "eV", origin="ab_initio_crpa"),
            "crystal_field_hole_diag_ev": ParameterSpec([1.4, 2.0, 2.0, 0.0, 1.8], "eV", origin="ab_initio_dft"),
        },
    )
    with pytest.raises(ProvenanceViolationError, match="ab_initio_crpa"):
        validate_prediction_config(cfg_crpa)

    # 3. Rejects approximate 160 GPa pressure scaling without explicit bulk_modulus_gpa or structure_path
    cfg_p = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        pressure_gpa=10.0,
        strict_physics=True,
        parameters={
            "U_dd_ev": ParameterSpec(5.0, "eV", origin="ab_initio_lr", notes="QE hp.x"),
            "crystal_field_hole_diag_ev": ParameterSpec([1.4, 2.0, 2.0, 0.0, 1.8], "eV", origin="ab_initio_dft"),
        },
    )
    with pytest.raises(ProvenanceViolationError, match="bulk_modulus_gpa"):
        validate_prediction_config(cfg_p)

    # 4. Rejects allow_heuristic_channel_scaling=True under strict_physics
    cfg_heur = PredictionConfig(material="NdNiO2", mode="ab_initio", strict_physics=True)
    cfg_heur.channels.allow_heuristic_channel_scaling = True
    with pytest.raises(ProvenanceViolationError, match="allow_heuristic_channel_scaling"):
        validate_prediction_config(cfg_heur)

    # 5. Forbids silent 0.75 * HF Slater fallback when strict_physics=True
    cfg_noslater = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        strict_physics=True,
        parameters={
            "U_dd_ev": ParameterSpec(5.0, "eV", origin="ab_initio_lr", notes="QE hp.x"),
            "crystal_field_hole_diag_ev": ParameterSpec([1.4, 2.0, 2.0, 0.0, 1.8], "eV", origin="ab_initio_dft"),
        },
    )
    with pytest.raises(MissingMicroscopicParameterError, match="0.75\\*HF"):
        UnifiedRIXSPredictor().predict(cfg_noslater)


def test_strict_physics_prediction_uq_above_24_and_full_spectrum_eval() -> None:
    params = {
        "crystal_field_hole_diag_ev": ParameterSpec([1.40, 2.00, 2.00, 0.0, 1.80], "eV", origin="ab_initio_dft", uncertainty=0.08),
        "U_dd_ev": ParameterSpec(5.0, "eV", origin="ab_initio_crpa", uncertainty=0.4, notes="cRPA verified", version="respack-2026"),
        "F0_dp_ev": ParameterSpec(6.0, "eV", origin="ab_initio_crpa", uncertainty=0.4, notes="cRPA verified"),
        "F2_dd_ev": ParameterSpec(9.1, "eV", origin="ab_initio_crpa", uncertainty=0.3, notes="cRPA verified"),
        "F4_dd_ev": ParameterSpec(5.7, "eV", origin="ab_initio_crpa", uncertainty=0.2, notes="cRPA verified"),
        "F2_dp_ev": ParameterSpec(5.8, "eV", origin="ab_initio_crpa", uncertainty=0.3, notes="cRPA verified"),
        "G1_dp_ev": ParameterSpec(4.3, "eV", origin="ab_initio_crpa", uncertainty=0.2, notes="cRPA verified"),
        "G3_dp_ev": ParameterSpec(2.5, "eV", origin="ab_initio_crpa", uncertainty=0.2, notes="cRPA verified"),
        "j_exch_mev": ParameterSpec(63.6, "meV", origin="ab_initio_lr", uncertainty=6.0, notes="TB2J"),
    }
    cfg = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        edge="Ni_L3",
        temperature_k=20.0,
        strict_physics=True,
        parameters=params,
    )
    cfg.geometry.ominc_ev = [852.6, 853.0, 853.4]
    cfg.geometry.eloss_ev = np.linspace(-0.05, 2.45, 101).tolist()
    cfg.channels.local_model_type = "nio6_3d9_ct"
    cfg.uncertainty.n_mc_samples = 30
    cfg.uncertainty.max_mc_samples = 40
    cfg.uncertainty.mcse_tol_mev = 0.0  # force full 30 samples (> old 24 cap)

    res = UnifiedRIXSPredictor().predict(cfg)
    assert res.channel_breakdown["strict_physics"] is True
    assert res.channel_breakdown["heuristic_channel_scaling"] is False
    assert "collective_to_local_absolute_ratio_uncalibrated" in res.missing_channels
    assert res.uq_bands["n_mc_executed"] == 30
    assert res.uq_bands["peak_mcse_mev"] >= 0.0

    # Evaluate against synthetic experimental spectrum with missing + extra peak check and weighted chi2
    res_om = sorted(res.fixed_ein_slices.keys())[1]
    base_slice = res.fixed_ein_slices[res_om]
    eloss = res.eloss_ev
    bench = FrozenExperimentalBenchmark(
        dataset_id="ndnio2_full_eval_check",
        material="NdNiO2",
        edge="Ni_L3",
        doi="10.1126/science.abd7726",
        exp_resolution_fwhm_mev=37.0,
        peak_positions_ev=[float(p["energy_ev"]) for p in res.peak_table[:2]] + [2.85],  # inject unmatched missing peak
        eloss_ev=eloss,
        intensity=base_slice,
        intensity_err=np.full_like(eloss, 0.05),
        already_instrument_broadened=True,
    )
    ev = evaluate_prediction_blind(res, bench, peak_match_tol_ev=0.15)
    assert ev.is_valid_blind_evaluation is True
    assert ev.peak_error_mev_rms is not None and ev.peak_error_mev_rms < 1.0
    assert 2.85 in ev.missing_peaks_ev
    assert ev.full_spectrum_residual_max is not None and ev.full_spectrum_residual_max < 1e-10
    assert ev.weighted_chi2_red is not None and ev.weighted_chi2_red < 1e-10
