"""Reproducible Track B paired benchmark: SC3 conservative LOFO mismatch calibration &
leakage-proof cross-material low-cost physical observable pre-screening.

Generates frozen summary JSON:
    benchmarks/results/heuristic_b_cross_material_summary.json
"""

# ruff: noqa: E402
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

# Pin single-threaded BLAS before numerical imports for deterministic, fast execution.
os.environ.update(
    VECLIB_MAXIMUM_THREADS="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mattercu.contracts.hashing import canonical_hash
from mattercu.sc.factory import FingerprintFactory
from mattercu.sc3.conventional import predict_conventional_epc_blind
from mattercu.sc3.mismatch_calibration import (
    assess_sc3_mismatch_risk,
    evaluate_sc3_lofo_calibration,
)
from mattercu.screening.heuristic_prescreen import (
    build_sc0_sc1_atlas_dataset,
    evaluate_lomo_prescreening,
    evaluate_multifidelity_screening_pareto,
    evaluate_s8_cross_material_lofo,
    score_unlabeled_sc0_sc1_candidates,
)

OUTPUT_PATH = ROOT / "benchmarks" / "results" / "heuristic_b_cross_material_summary.json"


def run_track_b_benchmark(*, out_path: Path | None = OUTPUT_PATH) -> dict[str, Any]:
    """Execute full Track B paired benchmark and optionally write the frozen JSON summary."""
    t_total = perf_counter()

    # --- Part 1: Conservative SC3 Physical Mismatch-Risk & LOFO Uncertainty Calibration ---
    t0 = perf_counter()
    blind_payload = predict_conventional_epc_blind()
    sc3_lofo = evaluate_sc3_lofo_calibration(blind_payload)
    sc3_assessment = assess_sc3_mismatch_risk(
        blind_payload,
        risk_inflation_fraction=sc3_lofo["summary_metrics"]["full_corpus_q_flagged_reference"],
    )
    t_sc3 = perf_counter() - t0

    # --- Part 2A: SC0/SC1 Pilot Atlas LOMO Pre-Screening (15 experimental conditions, 9 parents) ---
    t1 = perf_counter()
    factory = FingerprintFactory()

    ds_mag_l01 = build_sc0_sc1_atlas_dataset(
        target_observable="mag_zb_magnon_mev",
        include_l1_exchange=True,
        factory=factory,
    )
    lomo_mag_l01 = evaluate_lomo_prescreening(
        ds_mag_l01["x"],
        ds_mag_l01["y"],
        feature_names=ds_mag_l01["feature_names"],
        groups=ds_mag_l01["groups"],
        target_name="mag_zb_magnon_mev",
        max_features=5,
        pruning_rule="1se",
        ood_threshold=2.5,
        top_k=3,
        group_label="parent_compound",
        item_ids=ds_mag_l01["condition_ids"],
    )

    ds_mag_l0 = build_sc0_sc1_atlas_dataset(
        target_observable="mag_zb_magnon_mev",
        include_l1_exchange=False,
        factory=factory,
    )
    lomo_mag_l0 = evaluate_lomo_prescreening(
        ds_mag_l0["x"],
        ds_mag_l0["y"],
        feature_names=ds_mag_l0["feature_names"],
        groups=ds_mag_l0["groups"],
        target_name="mag_zb_magnon_mev",
        max_features=5,
        pruning_rule="1se",
        ood_threshold=2.5,
        top_k=3,
        group_label="parent_compound",
        item_ids=ds_mag_l0["condition_ids"],
    )
    sc1_unlabeled_prioritization = score_unlabeled_sc0_sc1_candidates(
        target_observable="mag_zb_magnon_mev",
        max_features=5,
        ood_threshold=2.5,
        factory=factory,
    )

    ds_nl_l0 = build_sc0_sc1_atlas_dataset(
        target_observable="corr_ligand_hole_nl",
        include_l1_exchange=False,
        factory=factory,
    )
    lomo_nl_l0 = evaluate_lomo_prescreening(
        ds_nl_l0["x"],
        ds_nl_l0["y"],
        feature_names=ds_nl_l0["feature_names"],
        groups=ds_nl_l0["groups"],
        target_name="corr_ligand_hole_nl",
        max_features=5,
        pruning_rule="1se",
        ood_threshold=2.5,
        top_k=2,
        group_label="parent_compound",
        item_ids=ds_nl_l0["condition_ids"],
    )
    t_sc1 = perf_counter() - t1

    # --- Part 2B: Multi-Fidelity Physical-Parameter Surrogate Screening & Pareto Preservation ---
    t2 = perf_counter()
    mf_lswt_pareto = evaluate_multifidelity_screening_pareto(
        pressures_gpa=(0.0, 5.0, 12.0),
        strains=(-0.015, 0.0, 0.015),
        ood_threshold=2.5,
        max_features=5,
        lswt_n_q=10,
    )
    s8_cross_l1 = evaluate_s8_cross_material_lofo(
        target_observable="magnon_zone_boundary_mev",
        include_l1_j1=True,
        ood_threshold=2.5,
        max_features=5,
    )
    s8_cross_l0 = evaluate_s8_cross_material_lofo(
        target_observable="magnon_zone_boundary_mev",
        include_l1_j1=False,
        ood_threshold=2.5,
        max_features=5,
    )
    t_mf = perf_counter() - t2
    t_all = perf_counter() - t_total

    scientific_payload = {
        "schema": "mattercu.heuristic_b_cross_material_benchmark.v1",
        "track": "Track B: Few-Shot Cross-Material Pre-Screening & Conservative SC3 Mismatch-Uncertainty Calibration",
        "data_category": "unverified_prediction",
        "anti_overclaim_compliance": {
            "zero_deep_learning": True,
            "zero_gradient_descent": True,
            "zero_new_dependencies": True,
            "modifies_sc3_tc_primary_k": False,
            "modifies_sc3_blind_prediction_sha256": False,
            "modifies_sc3_promotion_gates": False,
            "claims_synthetic_or_fitted_tc_as_blind_validation": False,
            "claims_rpa_or_proxy_as_experimental_tc": False,
            "assigns_empirical_tc_scores": False,
            "collapses_pareto_non_dominated_ranks": False,
        },
        "part1_sc3_mismatch_calibration": {
            "lofo_calibration": sc3_lofo,
            "readonly_assessment_summary": {
                "blind_prediction_sha256": sc3_assessment["blind_prediction_sha256"],
                "data_category": sc3_assessment["data_category"],
                "risk_inflation_fraction": sc3_assessment["risk_inflation_fraction"],
                "flagged_materials": sorted(
                    mid
                    for mid, rec in sc3_assessment["assessments"].items()
                    if rec["any_mismatch_risk"]
                ),
                "unflagged_materials": sorted(
                    mid
                    for mid, rec in sc3_assessment["assessments"].items()
                    if not rec["any_mismatch_risk"]
                ),
            },
        },
        "part2a_sc0_sc1_pilot_atlas_lomo": {
            "atlas_inventory": {
                "total_experimental_conditions": ds_mag_l01["total_experimental_conditions"],
                "total_independent_parents": ds_mag_l01["total_independent_parents"],
                "all_independent_parents": ds_mag_l01["all_independent_parents"],
                "excluded_virtual_condition_ids": ds_mag_l01["excluded_virtual_condition_ids"],
                "source_data_category": ds_mag_l01["source_data_category"],
            },
            "l0_plus_l1_to_mag_zb_magnon_mev": lomo_mag_l01,
            "l0_only_to_mag_zb_magnon_mev": lomo_mag_l0,
            "l0_only_to_corr_ligand_hole_nl": lomo_nl_l0,
            "unlabeled_experimental_prioritization": sc1_unlabeled_prioritization,
        },
        "part2b_multifidelity_surrogate_screening": {
            "live_lswt_candidate_pareto_screening": mf_lswt_pareto,
            "s8_oxide_archive_l1_to_magnon_zb": s8_cross_l1,
            "s8_oxide_archive_l0_to_magnon_zb": s8_cross_l0,
        },
    }

    report = {
        **scientific_payload,
        "scientific_payload_sha256": canonical_hash(scientific_payload),
        "runtime_telemetry": {
            "sc3_calibration_s": round(float(t_sc3), 3),
            "sc0_sc1_atlas_lomo_s": round(float(t_sc1), 3),
            "multifidelity_screening_s": round(float(t_mf), 3),
            "total_wall_s": round(float(t_all), 3),
        },
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def _print_summary(report: dict[str, Any]) -> None:
    sc3 = report["part1_sc3_mismatch_calibration"]["lofo_calibration"]
    s3m = sc3["summary_metrics"]
    print("=== Track B Benchmark Summary ===")
    print(
        f"Part 1 SC3 LOFO (n_families={s3m['n_independent_sc_families']}, "
        f"sha={sc3['blind_prediction_sha256'][:12]}): "
        f"holdout cov {s3m['baseline_holdout_coverage']:.1%} -> {s3m['lofo_holdout_coverage']:.1%} | "
        f"holdout-family cov {s3m['baseline_holdout_family_coverage']:.1%} -> {s3m['lofo_holdout_family_coverage']:.1%} | "
        f"all-eval cov {s3m['baseline_all_evaluated_coverage']:.1%} -> {s3m['lofo_all_evaluated_coverage']:.1%} | "
        f"uncovered={s3m['lofo_uncovered_materials']}"
    )

    p2a = report["part2a_sc0_sc1_pilot_atlas_lomo"]
    for label, block in (
        ("SC1 L0+L1 -> mag_zb_magnon_mev", p2a["l0_plus_l1_to_mag_zb_magnon_mev"]),
        ("SC1 L0    -> mag_zb_magnon_mev", p2a["l0_only_to_mag_zb_magnon_mev"]),
        ("SC1 L0    -> corr_ligand_hole_nl", p2a["l0_only_to_corr_ligand_hole_nl"]),
    ):
        m = block["models"]
        print(
            f"Part 2A {label}: "
            f"OLS RMSE={m['all_features_ols']['rmse']:.3f} | "
            f"Ridge RMSE={m['pruned_1se_ridge']['rmse']:.3f} (rho={m['pruned_1se_ridge']['spearman_rho']:+.3f}) | "
            f"GP RMSE={m['pruned_1se_rbf_gp']['rmse']:.3f} (rho={m['pruned_1se_rbf_gp']['spearman_rho']:+.3f}, "
            f"cov95={m['pruned_1se_rbf_gp']['coverage_95']:.2f}, ood={m['pruned_1se_rbf_gp']['ood_flag_rate']:.2f})"
        )

    mf = report["part2b_multifidelity_surrogate_screening"]["live_lswt_candidate_pareto_screening"]
    for label, block in (
        ("Live LSWT LOMO (6 parents)", mf["lomo_parent_grouped"]),
        ("Live LSWT LOFO (2 families)", mf["lofo_family_grouped"]),
    ):
        m = block["models"]
        print(
            f"Part 2B {label}: "
            f"OLS RMSE={m['all_features_ols']['rmse']:.2f} | "
            f"Ridge RMSE={m['pruned_1se_ridge']['rmse']:.2f} (rho={m['pruned_1se_ridge']['spearman_rho']:+.3f}) | "
            f"GP RMSE={m['pruned_1se_rbf_gp']['rmse']:.2f} (rho={m['pruned_1se_rbf_gp']['spearman_rho']:+.3f}, "
            f"cov95={m['pruned_1se_rbf_gp']['coverage_95']:.2f}, ood={m['pruned_1se_rbf_gp']['ood_flag_rate']:.2f})"
        )
    pp = mf["pareto_preservation"]
    print(
        f"Part 2B Pareto Preservation: true_front={pp['n_true_pareto_front']} | "
        f"Ridge front recall={pp['pruned_1se_ridge']['front_recall']:.2f} | "
        f"GP front recall={pp['pruned_1se_rbf_gp']['front_recall']:.2f}"
    )

    s8 = report["part2b_multifidelity_surrogate_screening"]["s8_oxide_archive_l1_to_magnon_zb"]
    for label, block in (
        ("S8 L1+L0 LOMO (6 comps)", s8["lomo_composition_grouped"]),
        ("S8 L1+L0 LOFO (3 fams)", s8["lofo_family_grouped"]),
    ):
        m = block["models"]
        print(
            f"Part 2B {label}: "
            f"OLS RMSE={m['all_features_ols']['rmse']:.2f} | "
            f"Ridge RMSE={m['pruned_1se_ridge']['rmse']:.2f} (rho={m['pruned_1se_ridge']['spearman_rho']:+.3f}) | "
            f"GP RMSE={m['pruned_1se_rbf_gp']['rmse']:.2f} (rho={m['pruned_1se_rbf_gp']['spearman_rho']:+.3f}, "
            f"cov95={m['pruned_1se_rbf_gp']['coverage_95']:.2f}, ood={m['pruned_1se_rbf_gp']['ood_flag_rate']:.2f})"
        )
    rt = report["runtime_telemetry"]
    print(
        f"Runtime: total={rt['total_wall_s']:.2f}s "
        f"(SC3={rt['sc3_calibration_s']:.2f}s, SC1={rt['sc0_sc1_atlas_lomo_s']:.2f}s, MF={rt['multifidelity_screening_s']:.2f}s)"
    )


def main() -> None:
    report = run_track_b_benchmark(out_path=OUTPUT_PATH)
    _print_summary(report)
    print(f"Wrote frozen benchmark summary to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
