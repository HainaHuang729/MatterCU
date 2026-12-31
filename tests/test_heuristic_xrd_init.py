"""Tests for Track A2: Powder XRD explicit feature selection, phase pre-screening,
and profile inversion initialization (zero-DL, strict family-disjoint holdout).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mattercu.diffraction import (
    PowderPattern,
    PowderStructure,
    fit_bragg_brentano,
    fit_phase_mixture,
)
from mattercu.diffraction.bragg_brentano import _design as _bb_design
from mattercu.diffraction.heuristic_init import (
    XRDHeuristicModels,
    XRD_HOLDOUT_FAMILIES,
    XRD_PRESCREEN_FEATURE_NAMES,
    XRD_PROFILE_FEATURE_NAMES,
    XRD_PROFILE_TARGETS,
    XRD_STRUCTURE_FAMILIES,
    XRD_TRAIN_FAMILIES,
    default_xrd_heuristic_models,
    estimate_xrd_initial_params,
    extract_xrd_profile_features,
    generate_synthetic_xrd_pattern,
    prescreen_phase_candidates,
    project_bragg_brentano_shift,
    train_xrd_heuristic_models,
)
from mattercu.inference.heuristic_selector import assert_group_disjoint

pytest.importorskip("gemmi")

REPO_ROOT = Path(__file__).resolve().parents[1]
STRUCTURES_DIR = REPO_ROOT / "data" / "structures"
SUMMARY_PATH = REPO_ROOT / "benchmarks" / "results" / "heuristic_a2_xrd_init_summary.json"


@pytest.fixture(scope="module")
def all_cif_structures() -> dict[str, PowderStructure]:
    return {
        p.stem: PowderStructure.from_cif(p) for p in sorted(STRUCTURES_DIR.glob("*.cif"))
    }


def test_structure_family_split_is_complete_and_strictly_disjoint(all_cif_structures) -> None:
    assert len(all_cif_structures) == 11
    assert set(all_cif_structures) == set(XRD_STRUCTURE_FAMILIES)
    assert len(XRD_PROFILE_FEATURE_NAMES) <= 16
    assert len(XRD_PRESCREEN_FEATURE_NAMES) <= 16

    train_names = [k for k, fam in XRD_STRUCTURE_FAMILIES.items() if fam in XRD_TRAIN_FAMILIES]
    holdout_names = [k for k, fam in XRD_STRUCTURE_FAMILIES.items() if fam in XRD_HOLDOUT_FAMILIES]
    assert len(train_names) == 7
    assert len(holdout_names) == 4
    assert_group_disjoint(XRD_TRAIN_FAMILIES, XRD_HOLDOUT_FAMILIES, label="structure_families")
    assert_group_disjoint(train_names, holdout_names, label="cif_structures")

    # Anti-leakage guard inside train_xrd_heuristic_models must reject overlapping families.
    train_cells = {k: all_cif_structures[k] for k in train_names}
    with pytest.raises(ValueError, match="Leakage detected"):
        train_xrd_heuristic_models(
            train_cells,
            XRD_STRUCTURE_FAMILIES,
            holdout_families=(*XRD_HOLDOUT_FAMILIES, "t_cuprate"),
            samples_per_family=4,
        )


def test_default_frozen_models_pruning_provenance_and_serialization() -> None:
    models = default_xrd_heuristic_models()
    assert models.data_category == "unverified_prediction"
    assert_group_disjoint(models.train_families, XRD_HOLDOUT_FAMILIES)

    for target in XRD_PROFILE_TARGETS:
        mdl = models.profile_models[target]
        scr = models.profile_screenings[target]
        assert 1 <= len(mdl.feature_names) <= 6
        assert mdl.feature_names == scr.selected_features
        assert scr.pruning_rule == "1se"
        assert scr.cv_rmse <= scr.cv_trace[0]["cv_rmse"] + 1e-12
        assert mdl.data_category == "unverified_prediction"

    assert 1 <= len(models.prescreen_model.feature_names) <= 6
    assert models.prescreen_tree.max_depth <= 3
    rules = models.prescreen_tree.export_rules()
    assert len(rules) >= 2 and all(r.startswith("IF ") for r in rules)

    # Full JSON round-trip preserves predictions identically.
    restored = XRDHeuristicModels.from_dict(models.to_dict())
    assert restored.train_families == models.train_families
    assert restored.prescreen_model.coef_ == models.prescreen_model.coef_
    assert restored.prescreen_tree.export_rules() == rules


def test_profile_features_are_scale_and_offset_invariant(all_cif_structures) -> None:
    x = np.linspace(15.0, 75.0, 2401)
    cell = all_cif_structures["EuAl4"]
    pat, _ = generate_synthetic_xrd_pattern(
        {"EuAl4": cell},
        x,
        zero_deg=0.28,
        fwhm_deg=0.14,
        lorentz_fraction=0.55,
        skew=0.10,
        bg_level=90.0,
        bg_linear=25.0,
        bg_inv_x=220.0,
        noise_scale=0.4,
        rng=np.random.default_rng(11),
    )
    assert pat.data_category == "synthetic"
    f_base = extract_xrd_profile_features(pat, candidates={"EuAl4": cell})
    assert all(np.isfinite(v) for v in f_base.values())

    # Multiply intensity & sigma by 37.5 and add a large constant offset +1200.0.
    scaled = PowderPattern(
        pat.two_theta,
        37.5 * pat.intensity + 1200.0,
        37.5 * pat.sigma,
        data_category="synthetic",
    )
    f_scaled = extract_xrd_profile_features(scaled, candidates={"EuAl4": cell})
    for name in XRD_PROFILE_FEATURE_NAMES:
        assert f_scaled[name] == pytest.approx(f_base[name], rel=1e-4, abs=1e-4), name


def test_profile_initializer_physics_signs_accuracy_and_speed(all_cif_structures) -> None:
    x = np.linspace(15.0, 75.0, 2401)
    rng = np.random.default_rng(42)
    cell = all_cif_structures["EuAl4"]  # Held-out structure family!

    # 1. Positive vs negative zero shift and narrow vs wide FWHM.
    pat_pos_narrow, _ = generate_synthetic_xrd_pattern(
        {"EuAl4": cell},
        x,
        zero_deg=0.35,
        fwhm_deg=0.055,
        lorentz_fraction=0.08,
        skew=0.14,
        noise_scale=0.3,
        rng=rng,
    )
    pat_neg_wide, _ = generate_synthetic_xrd_pattern(
        {"EuAl4": cell},
        x,
        zero_deg=-0.34,
        fwhm_deg=0.44,
        lorentz_fraction=0.90,
        skew=-0.14,
        noise_scale=0.3,
        rng=rng,
    )
    est_pn = estimate_xrd_initial_params(pat_pos_narrow, candidates={"EuAl4": cell})
    est_nw = estimate_xrd_initial_params(pat_neg_wide, candidates={"EuAl4": cell})

    assert est_pn.data_category == "unverified_prediction"
    assert est_pn.effective_zero_deg == pytest.approx(0.35, abs=0.025)
    assert est_nw.effective_zero_deg == pytest.approx(-0.34, abs=0.03)
    assert est_pn.fwhm_deg < 0.11
    assert est_nw.fwhm_deg > 0.34
    assert est_nw.lorentz_fraction > est_pn.lorentz_fraction + 0.15
    assert est_pn.skew > 0.0 and est_nw.skew < 0.0

    # Warm latency check (median well under 10 ms; typically 2-4 ms).
    times = [
        estimate_xrd_initial_params(pat_pos_narrow, candidates={"EuAl4": cell}).elapsed_ms
        for _ in range(7)
    ]
    assert float(np.median(times)) < 12.0

    # 2. Bragg-Brentano projection preserves total shift inside bounds.
    z_p, d_p = project_bragg_brentano_shift(0.30, 0.12, 0.42, x, zero_bound=0.24, disp_bound=0.28)
    cos_mid = float(np.cos(np.deg2rad(0.25 * (x[0] + x[-1]))))
    assert -0.24 <= z_p <= 0.24 and -0.28 <= d_p <= 0.28
    assert z_p + cos_mid * d_p == pytest.approx(0.42, abs=1e-4)

    # 3. Blind (candidates=None) and flat-scan safety (finite outputs, no crash).
    est_blind = estimate_xrd_initial_params(pat_pos_narrow, candidates=None)
    assert np.isfinite(est_blind.fwhm_deg) and est_blind.fwhm_deg > 0.02
    flat = PowderPattern(x, np.full_like(x, 42.0), data_category="synthetic")
    est_flat = estimate_xrd_initial_params(flat, candidates={"EuAl4": cell})
    assert all(np.isfinite(v) for v in est_flat.features.values())


def test_prescreen_phase_candidates_on_held_out_families_over_11_cifs(
    all_cif_structures,
) -> None:
    x = np.linspace(15.0, 75.0, 2401)
    rng = np.random.default_rng(1234)

    # Single-phase held-out EuAl4 with large shift + narrow peaks.
    pat_single, _ = generate_synthetic_xrd_pattern(
        {"EuAl4": all_cif_structures["EuAl4"]},
        x,
        zero_deg=0.38,
        fwhm_deg=0.06,
        lorentz_fraction=0.2,
        noise_scale=0.5,
        rng=rng,
    )
    res_s = prescreen_phase_candidates(pat_single, all_cif_structures, top_k=4)
    assert res_s.data_category == "unverified_prediction"
    assert res_s.ranked[0].name == "EuAl4"
    assert "EuAl4" in res_s.shortlist
    assert res_s.consensus_lag_deg == pytest.approx(0.38, abs=0.03)
    assert all(
        res_s.ranked[i].score >= res_s.ranked[i + 1].score - 1e-12
        for i in range(len(res_s.ranked) - 1)
    )

    # Two-phase held-out La3Ni2O7 + EuAl4 with joint zero + displacement shift.
    pat_mix, _ = generate_synthetic_xrd_pattern(
        {
            "La3Ni2O7": all_cif_structures["La3Ni2O7"],
            "EuAl4": all_cif_structures["EuAl4"],
        },
        x,
        zero_deg=-0.20,
        displacement_deg=-0.20,
        fwhm_deg=0.10,
        slope_deg=0.12,
        lorentz_fraction=0.5,
        phase_peak_heights=[320.0, 180.0],
        noise_scale=0.5,
        rng=rng,
    )
    res_m = prescreen_phase_candidates(pat_mix, all_cif_structures, top_k=4)
    assert {"La3Ni2O7", "EuAl4"}.issubset(set(res_m.shortlist))
    assert len(res_m.tree_rules) >= 2

    with pytest.raises(ValueError):
        prescreen_phase_candidates(pat_single, {})
    with pytest.raises(ValueError):
        prescreen_phase_candidates(pat_single, all_cif_structures, top_k=0)


def test_train_xrd_heuristic_models_live_fast_smoke(all_cif_structures) -> None:
    train_cells = {
        k: v for k, v in all_cif_structures.items() if XRD_STRUCTURE_FAMILIES[k] in XRD_TRAIN_FAMILIES
    }
    fresh = train_xrd_heuristic_models(
        train_cells,
        XRD_STRUCTURE_FAMILIES,
        holdout_families=XRD_HOLDOUT_FAMILIES,
        samples_per_family=6,
        max_features=6,
        seed=7,
    )
    assert set(fresh.train_families) == set(XRD_TRAIN_FAMILIES)
    for target in XRD_PROFILE_TARGETS:
        assert 1 <= len(fresh.profile_models[target].feature_names) <= 6
    assert 1 <= len(fresh.prescreen_model.feature_names) <= 6


def test_phase_mixture_init_modes_and_backward_compatibility(all_cif_structures) -> None:
    x = np.linspace(15.0, 75.0, 2401)
    sub = {
        "La3Ni2O7": all_cif_structures["La3Ni2O7"],
        "EuAl4": all_cif_structures["EuAl4"],
    }
    pat, _ = generate_synthetic_xrd_pattern(
        sub,
        x,
        zero_deg=-0.36,
        fwhm_deg=0.065,
        lorentz_fraction=0.35,
        phase_peak_heights=[300.0, 200.0],
        bg_inv_x=0.0,
        noise_scale=0.4,
        rng=np.random.default_rng(77),
    )
    fit_default = fit_phase_mixture(sub, pat, lorentz_fraction=0.35)
    fit_base = fit_phase_mixture(sub, pat, lorentz_fraction=0.35, init_mode="baseline")
    fit_heur = fit_phase_mixture(sub, pat, lorentz_fraction=0.35, init_mode="heuristic")
    fit_safe = fit_phase_mixture(sub, pat, lorentz_fraction=0.35, init_mode="safe_heuristic")

    # Default and explicit baseline must be bit-for-bit identical.
    assert fit_default.rwp_percent == fit_base.rwp_percent
    assert fit_default.zero_deg == fit_base.zero_deg
    assert fit_default.fwhm_deg == fit_base.fwhm_deg

    # Heuristic & safe_heuristic recover true zero/FWHM and safe_heuristic <= baseline Rwp.
    assert fit_heur.zero_deg == pytest.approx(-0.36, abs=0.005)
    assert fit_heur.fwhm_deg == pytest.approx(0.065, abs=0.005)
    assert fit_safe.rwp_percent <= fit_base.rwp_percent + 1e-6

    with pytest.raises(ValueError, match="init_mode"):
        fit_phase_mixture(sub, pat, init_mode="invalid_mode")


def test_bragg_brentano_init_modes_and_local_minimum_escape(all_cif_structures) -> None:
    x = np.linspace(15.0, 75.0, 2401)
    sub = {"La4Ni3O10": all_cif_structures["La4Ni3O10"]}
    curves = _bb_design(sub, x, [1.5406], 0.0)
    # Challenging shifted, narrow, skewed laboratory scan where baseline struggles.
    z0, d0, fl, sl, sk, et = 0.20, 0.23, 0.055, 0.035, -0.10, 0.10
    p_true = np.array([z0, d0, sl, 0.01, sk, 0.02, 0.5, fl, et, 0.3, 0.0])
    prof = curves(p_true)[:, 0]
    scale = 280.0 / float(np.max(prof))
    u = 2.0 * (x - x[0]) / float(np.ptp(x)) - 1.0
    y_clean = 100.0 + 30.0 * u + 400.0 / x + scale * prof
    sigma = np.sqrt(np.maximum(y_clean, 1.0))
    obs = PowderPattern(
        x, y_clean + np.random.default_rng(2026).normal(0.0, sigma), sigma, data_category="synthetic"
    )

    fit_heur = fit_bragg_brentano(sub, obs, init_mode="heuristic")
    fit_safe = fit_bragg_brentano(sub, obs, init_mode="safe_heuristic")
    assert fit_heur.rwp_percent < 10.5
    assert fit_safe.rwp_percent < 10.5
    assert abs(fit_safe.fwhm_deg - fl) < 0.02

    # Check backward compatibility on an easier scan where default and baseline both converge.
    p_easy = np.array([0.08, 0.05, 0.12, 0.04, 0.02, 0.02, 0.5, 0.12, 0.45, 0.3, 0.0])
    prof_e = curves(p_easy)[:, 0]
    y_e = 90.0 + 300.0 / x + (260.0 / float(np.max(prof_e))) * prof_e
    sig_e = np.sqrt(np.maximum(y_e, 1.0))
    obs_e = PowderPattern(
        x, y_e + np.random.default_rng(13).normal(0.0, sig_e), sig_e, data_category="synthetic"
    )
    f_def = fit_bragg_brentano(sub, obs_e)
    f_base = fit_bragg_brentano(sub, obs_e, init_mode="baseline")
    f_safe_e = fit_bragg_brentano(sub, obs_e, init_mode="safe_heuristic")
    assert f_def.rwp_percent == f_base.rwp_percent
    assert f_def.zero_deg == f_base.zero_deg
    assert f_safe_e.rwp_percent <= f_base.rwp_percent + 1e-6

    with pytest.raises(ValueError, match="init_mode"):
        fit_bragg_brentano(sub, obs_e, init_mode="not_a_mode")


def test_frozen_benchmark_summary_artifact_integrity() -> None:
    assert SUMMARY_PATH.is_file(), f"Missing frozen benchmark summary: {SUMMARY_PATH}"
    report = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert report["data_category"] == "synthetic"
    assert report["heuristic_model_data_category"] == "unverified_prediction"
    assert report["anti_leakage_audit"]["group_disjoint_verified"] is True
    assert_group_disjoint(
        report["anti_leakage_audit"]["train_families"],
        report["anti_leakage_audit"]["holdout_families"],
    )
    assert report["feature_selection"]["profile_candidate_pool_size"] <= 16
    assert report["feature_selection"]["prescreen_candidate_pool_size"] <= 16
    for info in report["feature_selection"]["profile_targets"].values():
        assert 1 <= info["n_selected"] <= 6
    assert 1 <= report["feature_selection"]["phase_prescreener"]["n_selected"] <= 6
    assert report["standalone_profile_initializer_holdout"]["median_elapsed_ms"] < 5.0
    assert report["phase_prescreening_holdout_11cif"]["top_4_recall"] >= 0.90
    assert report["phase_mixture_paired_holdout"]["safe_heuristic_vs_baseline"][
        "rwp_strictly_le_baseline_rate"
    ] == pytest.approx(1.0)
    assert report["bragg_brentano_paired_holdout"]["safe_heuristic_vs_baseline"][
        "rwp_strictly_le_baseline_rate"
    ] == pytest.approx(1.0)


def test_cli_xrd_quantify_init_mode_end_to_end(tmp_path: Path, all_cif_structures) -> None:
    from mattercu.cli import main

    x = np.linspace(15.0, 75.0, 1201)
    sub = {"EuAl4": all_cif_structures["EuAl4"]}
    pat, _ = generate_synthetic_xrd_pattern(
        sub,
        x,
        zero_deg=-0.30,
        fwhm_deg=0.075,
        lorentz_fraction=0.25,
        phase_peak_heights=[260.0],
        bg_inv_x=0.0,
        noise_scale=0.4,
        rng=np.random.default_rng(19),
    )
    pat_path = tmp_path / "eual4.xy"
    pat.write(pat_path)
    out_dir = tmp_path / "out_safe"
    cif_path = Path(__file__).resolve().parents[1] / "data" / "structures" / "EuAl4.cif"
    rc = main(
        [
            "xrd",
            "quantify",
            str(pat_path),
            "--cif",
            str(cif_path),
            "--lorentz-fraction",
            "0.25",
            "--init-mode",
            "safe_heuristic",
            "--data-category",
            "synthetic",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["initial"]["init_mode"] == "safe_heuristic"
    assert summary["zero_deg"] == pytest.approx(-0.30, abs=0.01)
    assert summary["rwp_percent"] < 8.0
