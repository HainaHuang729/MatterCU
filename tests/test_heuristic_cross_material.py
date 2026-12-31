"""Comprehensive tests for Track B: SC3 conservative mismatch calibration &
leakage-proof cross-material low-cost physical observable pre-screening.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from mattercu.sc3.conventional import (
    default_sc3_material_specs,
    evaluate_conventional_epc_predictions,
    predict_conventional_epc_blind,
)
from mattercu.sc3.mismatch_calibration import (
    assess_sc3_mismatch_risk,
    classify_sc3_physical_mismatch_flags,
    evaluate_sc3_lofo_calibration,
    extract_sc3_physical_descriptors,
    resolve_sc3_material_family,
)
from mattercu.screening.heuristic_prescreen import (
    build_sc0_sc1_atlas_dataset,
    evaluate_lomo_prescreening,
    evaluate_multifidelity_screening_pareto,
    evaluate_s8_cross_material_lofo,
    fit_cross_material_prescreener,
    score_unlabeled_sc0_sc1_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_SUMMARY_PATH = REPO_ROOT / "benchmarks" / "results" / "heuristic_b_cross_material_summary.json"


@pytest.fixture(scope="module")
def sc3_blind_payload() -> dict:
    return predict_conventional_epc_blind()


# ---------------------------------------------------------------------------
# Part 1: Conservative SC3 Physical Mismatch-Risk & LOFO Calibration Tests
# ---------------------------------------------------------------------------


def test_sc3_family_grouping_collapses_h3s_d3s_isotopes() -> None:
    assert resolve_sc3_material_family("h3s_im3m_200gpa") == "h3s_hydride"
    assert resolve_sc3_material_family("d3s_im3m_200gpa") == "h3s_hydride"
    assert resolve_sc3_material_family("pb_fcc_0gpa") != resolve_sc3_material_family("al_fcc_0gpa")
    assert resolve_sc3_material_family("nb_bcc_0gpa") != resolve_sc3_material_family("mgb2_p6mmm_0gpa")


def test_sc3_physical_descriptors_and_flags_are_target_blind(sc3_blind_payload: dict) -> None:
    manifest = json.loads((REPO_ROOT / "data/sc3_epc/sc3_epc_manifest.json").read_text(encoding="utf-8"))
    spectra = json.loads((REPO_ROOT / "data/sc3_epc/a2f_spectra.json").read_text(encoding="utf-8"))

    flags_by_id: dict[str, dict[str, bool]] = {}
    for mid, pred in sc3_blind_payload["predictions"].items():
        desc = extract_sc3_physical_descriptors(
            mid,
            manifest["materials"][mid],
            spectra.get(mid),
            uses_empirical_projection=bool(pred["uses_empirical_projection"]),
        )
        assert all(np.isfinite(v) for v in desc.values()), mid
        flags, rules = classify_sc3_physical_mismatch_flags(desc)
        flags_by_id[mid] = flags
        if any(flags.values()):
            assert len(rules) >= 1

    # Physical flags match known omitted-physics channels without fitting experimental Tc.
    assert flags_by_id["pb_fcc_0gpa"]["missing_soc_risk"] is True
    assert flags_by_id["nb_bcc_0gpa"]["spin_fluctuation_or_soft_mode_risk"] is True
    assert flags_by_id["h3s_im3m_200gpa"]["spin_fluctuation_or_soft_mode_risk"] is True
    assert flags_by_id["d3s_im3m_200gpa"]["spin_fluctuation_or_soft_mode_risk"] is True
    assert flags_by_id["mgb2_p6mmm_0gpa"]["multiband_anisotropy_risk"] is True
    assert flags_by_id["lah10_fm3m_170gpa"]["spin_fluctuation_or_soft_mode_risk"] is True

    # Well-behaved simple sp-metals / non-SC negative control stay unflagged.
    assert not any(flags_by_id["al_fcc_0gpa"].values())
    assert not any(flags_by_id["cu_fcc_0gpa"].values())

    # Perturbing experimental Tc specs leaves blind assessment & flags bit-identical.
    ass_a = assess_sc3_mismatch_risk(sc3_blind_payload)
    perturbed_specs = tuple(
        replace(sp, tc_exp_k=(99.9 if sp.material_id == "pb_fcc_0gpa" else sp.tc_exp_k))
        for sp in default_sc3_material_specs()
    )
    ev_perturbed = evaluate_conventional_epc_predictions(sc3_blind_payload, specs=perturbed_specs)
    ass_b = assess_sc3_mismatch_risk(sc3_blind_payload)
    assert ass_a["blind_prediction_sha256"] == sc3_blind_payload["blind_prediction_sha256"]
    assert ev_perturbed["blind_prediction_sha256"] == ass_a["blind_prediction_sha256"]
    assert ass_a == ass_b


def test_sc3_lofo_calibration_invariance_honesty_and_coverage(sc3_blind_payload: dict) -> None:
    lofo = evaluate_sc3_lofo_calibration(sc3_blind_payload)
    assert lofo["data_category"] == "unverified_prediction"
    assert lofo["source_descriptor_data_category"] == "dft_computed"
    assert lofo["experimental_reference_data_category"] == "published_experiment"

    # Strict invariance of blind Tc point predictions, SHA-256, and SC3 promotion gates.
    inv = lofo["invariance_checks"]
    assert inv["tc_primary_k_unchanged"] is True
    assert inv["blind_prediction_sha256_unchanged"] is True
    assert inv["promotion_gates_unchanged"] is True
    assert lofo["blind_prediction_sha256"] == sc3_blind_payload["blind_prediction_sha256"]

    anti = lofo["anti_overclaim_flags"]
    assert anti["modifies_blind_tc_primary"] is False
    assert anti["modifies_sc3_promotion_gates"] is False
    assert anti["trains_tc_correction_model"] is False
    assert anti["claims_synthetic_or_fitted_tc_as_blind_validation"] is False
    assert anti["claims_rpa_or_proxy_as_experimental_tc"] is False

    # Verify strict LOFO grouping: H3S and D3S are ALWAYS held out together, never split.
    folds = {f["held_out_family"]: f for f in lofo["fold_audits"]}
    assert len(folds) == 5
    assert folds["h3s_hydride"]["held_out_materials"] == ["d3s_im3m_200gpa", "h3s_im3m_200gpa"]
    for fam, fold in folds.items():
        assert fam not in fold["train_families"]
        assert fold["n_train_families"] == 4

    # Verify material records: Cu stays [0, 0], LaH10 stays (None, None), all tc_primary_k untouched.
    recs = {r["material_id"]: r for r in lofo["material_records"]}
    for mid, rec in recs.items():
        assert rec["tc_primary_k"] == sc3_blind_payload["predictions"][mid]["tc_primary_k"]
        assert rec["data_category"] == "unverified_prediction"
    assert recs["cu_fcc_0gpa"]["tc_env_low_k"] == 0.0
    assert recs["cu_fcc_0gpa"]["tc_env_high_k"] == 0.0
    assert recs["lah10_fm3m_170gpa"]["tc_env_low_k"] is None
    assert recs["lah10_fm3m_170gpa"]["tc_env_high_k"] is None

    # Honest LOFO coverage improvement while acknowledging small-sample n=5 limit (Pb remains uncovered).
    sm = lofo["summary_metrics"]
    assert sm["n_independent_sc_families"] == 5
    assert sm["baseline_holdout_coverage"] == pytest.approx(0.40)
    assert sm["lofo_holdout_coverage"] == pytest.approx(0.80)
    assert sm["lofo_holdout_family_coverage"] == pytest.approx(0.75)
    assert sm["lofo_uncovered_materials"] == ["pb_fcc_0gpa"]
    assert "n_independent_sc_families=5" in lofo["small_sample_limitation_note"]


# ---------------------------------------------------------------------------
# Part 2: Leakage-Proof Cross-Material Pre-Screening & Pareto Preservation Tests
# ---------------------------------------------------------------------------


def test_prescreener_rejects_group_leakage_empirical_tc_and_excess_features() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 7))
    y = 2.0 * x[:, 0] - 0.5 * x[:, 1] + 0.1 * rng.normal(size=16)
    fnames = [f"phys_feat_{i}" for i in range(7)]
    groups = ["P1"] * 4 + ["P2"] * 4 + ["P3"] * 4 + ["P4"] * 4

    # Red line: empirical Tc target names MUST be rejected.
    for bad_target in ("tc_k", "tc_exp_k", "empirical_tc", "critical_temperature", "t_c"):
        with pytest.raises(ValueError, match="prohibited"):
            fit_cross_material_prescreener(
                x, y, feature_names=fnames, groups=groups, target_name=bad_target
            )

    # Red line: max_features > 5 MUST be rejected.
    with pytest.raises(ValueError, match="max_features"):
        fit_cross_material_prescreener(
            x, y, feature_names=fnames, groups=groups, target_name="mag_zb_magnon_mev", max_features=6
        )

    # Red line: overlapping parent/family between train and holdout MUST raise ValueError.
    with pytest.raises(ValueError, match="Leakage detected"):
        fit_cross_material_prescreener(
            x,
            y,
            feature_names=fnames,
            groups=groups,
            target_name="mag_zb_magnon_mev",
            holdout_groups=["P2", "P5"],
        )

    model = fit_cross_material_prescreener(
        x[:12],
        y[:12],
        feature_names=fnames,
        groups=groups[:12],
        target_name="mag_zb_magnon_mev",
        max_features=5,
        holdout_groups=groups[12:],
    )
    assert model.data_category == "unverified_prediction"
    assert 1 <= len(model.selected_features) <= 5
    assert model.to_dict()["data_category"] == "unverified_prediction"

    # Overlapping query group rejected when enforce_disjoint_groups=True.
    with pytest.raises(ValueError, match="Leakage detected"):
        model.predict(x[12:], query_groups=["P1", "P4", "P4", "P4"], enforce_disjoint_groups=True)

    # Disjoint query group succeeds and returns calibrated uncertainty + OOD distance.
    out = model.predict(x[12:], query_groups=groups[12:], enforce_disjoint_groups=True)
    assert out["data_category"] == "unverified_prediction"
    assert out["gp_std"].shape == (4,)
    assert np.all(out["gp_std"] > 0.0)
    assert np.all(out["ood_distance"] >= 0.0)


def test_sc0_sc1_pilot_atlas_lomo_and_unlabeled_ood_prioritization() -> None:
    ds = build_sc0_sc1_atlas_dataset(target_observable="mag_zb_magnon_mev", include_l1_exchange=True)
    assert ds["total_experimental_conditions"] == 15
    assert ds["total_independent_parents"] == 9
    assert ds["excluded_virtual_condition_ids"] == ["srcuo2_virtual_strain_m1pct"]
    assert ds["source_data_category"] == "dft_computed"
    assert len(ds["y"]) == 9
    assert len(set(ds["groups"])) == 5

    res = evaluate_lomo_prescreening(
        ds["x"],
        ds["y"],
        feature_names=ds["feature_names"],
        groups=ds["groups"],
        target_name="mag_zb_magnon_mev",
        max_features=5,
        pruning_rule="1se",
        ood_threshold=2.5,
        top_k=3,
        group_label="parent_compound",
        item_ids=ds["condition_ids"],
    )
    assert res["data_category"] == "unverified_prediction"
    assert res["empirical_tc_used"] is False
    assert res["n_groups"] == 5

    m_ols = res["models"]["all_features_ols"]
    m_ridge = res["models"]["pruned_1se_ridge"]
    m_gp = res["models"]["pruned_1se_rbf_gp"]
    assert m_ridge["rmse"] < m_ols["rmse"]
    assert m_gp["rmse"] < m_ols["rmse"]
    assert m_gp["top_k_recall"] == pytest.approx(1.0)
    assert res["feature_selection_frequency"].get("mag_j1_mev", 0) == 5
    for fold in res["fold_records"]:
        assert 1 <= fold["n_selected_features"] <= 5

    # Out-of-sample L0 prioritization of unresolved experimental conditions + OOD flagging.
    unlabeled = score_unlabeled_sc0_sc1_candidates(target_observable="mag_zb_magnon_mev")
    assert unlabeled["data_category"] == "unverified_prediction"
    assert unlabeled["empirical_tc_used"] is False
    ood_ctrl_ids = {c["condition_id"] for c in unlabeled["out_of_domain_controls"]}
    assert "eual4_cdw_control_0gpa" in ood_ctrl_ids
    scored_by_id = {c["condition_id"]: c for c in unlabeled["scored_unlabeled_conditions"]}
    assert "la4ni3o10_hp_69gpa" in scored_by_id
    assert scored_by_id["la4ni3o10_hp_69gpa"]["is_ood"] is True


def test_multifidelity_lswt_lomo_lofo_and_pareto_ranks_preserved() -> None:
    mf = evaluate_multifidelity_screening_pareto(
        pressures_gpa=(0.0, 5.0, 12.0),
        strains=(-0.015, 0.0, 0.015),
        ood_threshold=2.5,
        max_features=5,
        lswt_n_q=10,
    )
    assert mf["data_category"] == "unverified_prediction"
    assert mf["n_candidates"] == 54
    assert mf["n_independent_parents"] == 6
    assert mf["n_independent_families"] == 2

    lomo_m = mf["lomo_parent_grouped"]["models"]
    assert lomo_m["pruned_1se_ridge"]["rmse"] < 0.25 * lomo_m["all_features_ols"]["rmse"]
    assert lomo_m["pruned_1se_rbf_gp"]["rmse"] < lomo_m["all_features_ols"]["rmse"]
    assert lomo_m["pruned_1se_ridge"]["spearman_rho"] > 0.95
    assert lomo_m["pruned_1se_rbf_gp"]["coverage_95"] >= 0.75

    # Under cross-family LOFO (cuprate <-> nickelate), stationary RBF-GP flags 100% OOD!
    lofo_m = mf["lofo_family_grouped"]["models"]
    assert lofo_m["pruned_1se_ridge"]["rmse"] < lofo_m["all_features_ols"]["rmse"]
    assert lofo_m["pruned_1se_rbf_gp"]["ood_flag_rate"] == pytest.approx(1.0)

    # Multi-objective Pareto ranking stays strictly intact (NEVER collapsed to empirical Tc).
    pp = mf["pareto_preservation"]
    assert pp["pareto_ranks_preserved_intact"] is True
    assert pp["empirical_tc_ranking_used"] is False
    assert pp["pruned_1se_ridge"]["front_recall"] == pytest.approx(1.0)
    assert pp["pruned_1se_rbf_gp"]["front_recall"] == pytest.approx(1.0)


def test_s8_cross_material_lofo_three_families() -> None:
    s8_l1 = evaluate_s8_cross_material_lofo(
        target_observable="magnon_zone_boundary_mev",
        include_l1_j1=True,
        ood_threshold=2.5,
        max_features=5,
    )
    assert s8_l1["data_category"] == "unverified_prediction"
    assert s8_l1["n_members"] == 36
    assert s8_l1["n_compositions"] == 6
    assert s8_l1["n_families"] == 3
    # Under S=1/2 -> S=5/2 (altermagnet Fe2O3) extrapolation, linear models blow up while
    # bounded RBF-GP cuts RMSE >3x and explicitly flags Fe2O3 as massive OOD (>20 sigma).
    lofo_l1 = s8_l1["lofo_family_grouped"]
    assert lofo_l1["models"]["pruned_1se_rbf_gp"]["rmse"] < 0.35 * lofo_l1["models"]["all_features_ols"]["rmse"]
    alt_fold = next(f for f in lofo_l1["fold_records"] if f["held_out_group"] == "altermagnet")
    assert alt_fold["mean_ood_distance"] > 20.0
    assert alt_fold["ood_flag_rate"] == pytest.approx(1.0)

    s8_l0 = evaluate_s8_cross_material_lofo(
        target_observable="magnon_zone_boundary_mev",
        include_l1_j1=False,
        ood_threshold=2.5,
        max_features=5,
    )
    lomo_l0 = s8_l0["lomo_composition_grouped"]["models"]
    assert lomo_l0["pruned_1se_ridge"]["rmse"] < 0.10 * lomo_l0["all_features_ols"]["rmse"]
    assert lomo_l0["pruned_1se_rbf_gp"]["rmse"] < 0.10 * lomo_l0["all_features_ols"]["rmse"]


def test_frozen_track_b_benchmark_summary_exists_and_compliant() -> None:
    assert FROZEN_SUMMARY_PATH.is_file(), f"Missing frozen report {FROZEN_SUMMARY_PATH}"
    payload = json.loads(FROZEN_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert payload["data_category"] == "unverified_prediction"
    comp = payload["anti_overclaim_compliance"]
    assert comp["zero_deep_learning"] is True
    assert comp["zero_gradient_descent"] is True
    assert comp["modifies_sc3_tc_primary_k"] is False
    assert comp["modifies_sc3_blind_prediction_sha256"] is False
    assert comp["modifies_sc3_promotion_gates"] is False
    assert comp["claims_synthetic_or_fitted_tc_as_blind_validation"] is False
    assert comp["claims_rpa_or_proxy_as_experimental_tc"] is False
    assert comp["assigns_empirical_tc_scores"] is False
    assert comp["collapses_pareto_non_dominated_ranks"] is False
    assert payload["runtime_telemetry"]["total_wall_s"] < 45.0
