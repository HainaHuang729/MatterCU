"""Issue #27 test suite: MatterCU-EPI epistemic physics inference (EPI0-EPI5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mattercu.contracts.epi import (
    ConsistencyCheckResult,
    ErrorComponent,
    SourceLineageRecord,
)
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.epi import (
    DiagnosticAcquisition,
    DiscrepancyInferenceEngine,
    EvidenceDependencyDAG,
    PhysicsConsistencySuite,
    benjamini_hochberg,
    build_default_estimands,
    build_secno_source_lineage,
    classify_epistemic_status,
    evaluate_new_physics_gate,
    matched_method_registry,
    run_issue27_epi_pilot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_epi0_contracts_comparability_and_unknown_error_guards() -> None:
    """Reject unit/convention mismatch, Gaussian error on unknown_unquantified, and blind quadrature."""
    ests = {e.estimand_id: e for e in build_default_estimands()}
    ok_rpa_ed, reasons_rpa_ed = ests["la3ni2o7_lambda_pair_rpa"].check_comparable(
        ests["la3ni2o7_dimer_pair_binding"]
    )
    assert ok_rpa_ed is False
    assert any("unit_mismatch" in r for r in reasons_rpa_ed)

    with pytest.raises(ValueError, match="unknown_unquantified"):
        ErrorComponent(
            error_class="physical_model_discrepancy",
            uncertainty_kind="unknown_unquantified",
            label="bad_gauss",
            magnitude=1.0,
            units="meV",
        )

    bud = DiscrepancyInferenceEngine.build_error_budget(
        estimand_id="e1",
        model_id="m1",
        units="meV",
        numerical_err=0.1,
        implementation_err=0.0,
        physical_discrepancy=None,
        parameter_mismatch=2.0,
        experimental_err=1.5,
        inference_bias=0.5,
        physical_unknown=True,
    )
    assert len(bud.required_classes_present) >= 6
    assert bud.can_quadrature_combine is False

    with pytest.raises(ValueError, match="never physical truth"):
        ConsistencyCheckResult(
            check_id="bad",
            law_name="herm",
            solver_reused="s",
            regime_valid=True,
            passed=True,
            residual_value=0.0,
            tolerance=1e-12,
            bug_injection_detected=True,
            counterexample_residual=1.0,
            conditional_interpretation="bad",
            establishes_physical_truth=True,
        )


def test_epi0_evidence_dag_cycle_and_double_counting() -> None:
    """Detect DAG cycles and penalize effective N_eff when sources share specimen/upstream parents."""
    n1 = SourceLineageRecord(
        source_id="a",
        source_kind="computational",
        data_category="synthetic",
        evaluation_role="frozen_blind_validation",
        measurement_origin="theoretical_intrinsic",
        parent_ids=("b",),
        implementation_id="i1",
        numerical_method="m1",
        physical_assumptions_id="p1",
        sample_id="s1",
        modality_id="mod1",
    )
    n2 = SourceLineageRecord(
        source_id="b",
        source_kind="computational",
        data_category="synthetic",
        evaluation_role="frozen_blind_validation",
        measurement_origin="theoretical_intrinsic",
        parent_ids=("a",),
        implementation_id="i2",
        numerical_method="m2",
        physical_assumptions_id="p2",
        sample_id="s2",
        modality_id="mod2",
    )
    with pytest.raises(ValueError, match="Cycle"):
        EvidenceDependencyDAG((n1, n2))

    dag = EvidenceDependencyDAG(build_secno_source_lineage())
    eff = dag.effective_sample_size()
    assert eff["n_raw"] == 6
    assert eff["n_effective"] < eff["n_raw"]
    indep = dag.independence_report("src_paper_lswt_fit", "src_mattercu_mode_c")
    assert indep["is_genuinely_independent_evidence"] is False
    assert indep["shared_data_reuse_group"] == "op_secno_fig1f_fig2c_specimen"


def test_epi1_consistency_suite_and_registry() -> None:
    """All 7 EPI1 checks pass conditionally and detect injected bugs / out-of-regime counterexamples."""
    checks = PhysicsConsistencySuite.run_all_checks()
    assert len(checks) == 7
    for c in checks:
        assert c.passed is True, f"{c.check_id} failed: res={c.residual_value}"
        assert c.bug_injection_detected is True, f"{c.check_id} missed bug injection"
        assert c.establishes_physical_truth is False

    reg = matched_method_registry()
    assert len(reg) >= 8


def test_epi3_discrepancy_controls_identifiability_shared_and_outliers() -> None:
    """Single pairs return non_identifiable; multi-modality identifies; DAG covariance & Student-t work."""
    syn = DiscrepancyInferenceEngine.run_synthetic_validation_controls(seed=27)
    single = syn["single_pair_nonidentifiable_control"]
    assert single["status"] == "non_identifiable"
    assert single["identifiable_rank"] == 1
    assert len(single["null_directions"]) == 1

    multi = syn["multi_modality_identifiable_control"]
    assert multi["fit"]["is_identifiable"] is True
    assert multi["recovery_rmse"] < 1.0

    shared = syn["shared_source_double_counting_control"]
    assert shared["dag_cov_corrected_std"] > shared["naive_indep_std"]

    rob = syn["outlier_robustness_control"]
    assert rob["robust_improved"] is True
    assert syn["null_and_multiple_testing_control"]["null_rejects_spurious_claim"] is True
    adj = benjamini_hochberg(np.array([0.008, 0.04, 0.25]))
    assert np.all(adj >= np.array([0.008, 0.04, 0.25]))


def test_epi4_acquisition_status_and_new_physics_gate() -> None:
    """DiagnosticAcquisition prefers cheap discriminating runs and New-Physics gate rejects lone residuals."""
    ranked = DiagnosticAcquisition.score_candidates(
        [
            {
                "action_id": "expensive_hpc",
                "action_kind": "hpc",
                "target_hypotheses": ["H1"],
                "discriminating_snr": 5.0,
                "estimated_cost_units": 50.0,
                "rationale": "slow",
            },
            {
                "action_id": "cheap_strain_check",
                "action_kind": "dft",
                "target_hypotheses": ["H1"],
                "discriminating_snr": 5.0,
                "estimated_cost_units": 4.0,
                "rationale": "fast",
            },
        ]
    )
    assert ranked[0].action_id == "cheap_strain_check"

    gate_fail = evaluate_new_physics_gate(
        repeatable_across_runs=True,
        conventions_verified=True,
        numerical_verified=True,
        independent_external_data_checked=False,
        multiple_testing_adjusted=True,
        testable_novel_prediction_specified=True,
    )
    assert gate_fail["new_physics_candidate_accepted"] is False
    assert (
        classify_epistemic_status(
            numerically_verified=True,
            identifiable=True,
            sufficient_data=True,
            in_domain=True,
            supported_model=False,
        )
        == "unsupported_model"
    )


def test_epi5_secno_pairing_blind_guard_and_warm_cache(tmp_path: Path) -> None:
    """Verify blind guard, SECNO real archive audit, Pairing Pilot B deferred EPC & warm SHA replay."""
    with pytest.raises(ProvenanceViolationError, match="blind_mode=True"):
        run_issue27_epi_pilot(blind_mode=False)

    cold = run_issue27_epi_pilot(cache_dir=tmp_path / "epi_cache", blind_mode=True)
    warm = run_issue27_epi_pilot(cache_dir=tmp_path / "epi_cache", blind_mode=True)
    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert all(v is False for v in cold.runtime_telemetry["stage_cache_hits"].values())
    assert all(v is True for v in warm.runtime_telemetry["stage_cache_hits"].values())

    pa = cold.pilot_a_secno
    assert abs(pa["archived_j1_comparison"]["arithmetic_gap_p018_minus_paper_mev"] - 34.355) < 1e-3
    assert pa["archived_j1_comparison"]["tb2j_minus8x_convention_verified"] is True
    assert pa["recommended_single_next_computation"] == "diag_2_strain_only_p0_supercell"

    pb = cold.pilot_b_pairing
    assert pb["comparability_rpa_vs_cluster_ed"]["comparable"] is False
    assert pb["finite_cluster_kanamori_ed"]["macroscopic_tc_inference_allowed"] is False
    assert pb["conventional_mgb2_epc_eliashberg"]["status"] == "insufficient_data"
    assert pb["blind_mode_target_tc_held_out"] is True


def test_cli_epi_audit_compare_and_diagnose(tmp_path: Path) -> None:
    """Verify `mattercu epi audit|compare|diagnose` and same-host `--compare-scientific` replay."""
    aud = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "epi", "audit", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(aud.stdout)["evidence_dag"]["n_raw"] == 6

    cmp_p = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "epi", "compare", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(json.loads(cmp_p.stdout)["consistency_checks"]) == 7

    run1_json = tmp_path / "epi_run1.json"
    run2_json = tmp_path / "epi_run2.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mattercu.cli",
            "epi",
            "diagnose",
            "--checkpoint-dir",
            str(tmp_path / "cli_cache"),
            "--out-json",
            str(run1_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    run2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "mattercu.cli",
            "epi",
            "diagnose",
            "--out-json",
            str(run2_json),
            "--compare-scientific",
            str(run1_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "replay_match=True" in run2.stdout


def test_sealed_issue27_archive_and_figure_integrity() -> None:
    """Verify committed Issue #27 JSON archive & Fig 25 match a fresh pilot run within cross-OS tol."""
    archive_path = REPO_ROOT / "benchmarks/results/issue27_epi_pilot_summary.json"
    fig_path = REPO_ROOT / "benchmarks/results/fig25_issue27_epi_summary.png"
    assert archive_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 20_000

    arch = json.loads(archive_path.read_text(encoding="utf-8"))
    assert len(arch["scientific_payload_sha256"]) == 64

    fresh = run_issue27_epi_pilot(blind_mode=True).to_dict()
    assert np.isclose(
        fresh["evidence_dag_summary"]["n_effective"],
        arch["evidence_dag_summary"]["n_effective"],
        atol=1e-8,
    )
    assert np.isclose(
        fresh["pilot_a_secno"]["archived_j1_comparison"]["arithmetic_gap_p018_minus_paper_mev"],
        arch["pilot_a_secno"]["archived_j1_comparison"]["arithmetic_gap_p018_minus_paper_mev"],
        atol=1e-8,
    )
    assert np.isclose(
        fresh["pilot_b_pairing"]["separable_bcs_reference"]["max_rel_err"],
        arch["pilot_b_pairing"]["separable_bcs_reference"]["max_rel_err"],
        atol=1e-8,
    )


@pytest.mark.skipif(
    os.environ.get("MATTERCU_LIVE_HPC") != "1",
    reason="Live HPC strain-only SECNO & cRPA/EPW diagnostic runs require MATTERCU_LIVE_HPC=1.",
)
def test_live_hpc_epi_diagnostic_opt_in() -> None:
    """Placeholder gate ensuring no unauthorized live CHPC submissions run during CI."""
    assert os.environ.get("MATTERCU_LIVE_HPC") == "1"
