"""Issue #31 test suite: MatterCU SC3 closed-loop predictive superconductivity validation."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import h5py
import pytest

from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.sc3 import (
    SC3StageCheck,
    SC3ValidationReport,
    compute_sc3_scientific_hash,
)
from mattercu.sc3 import (
    audit_sc3_capabilities,
    compute_pareto_ranks,
    default_sc3_material_specs,
    evaluate_conventional_epc_predictions,
    evaluate_promotion_gate,
    predict_conventional_epc_blind,
    run_dqmc_stiffness_and_fss_benchmark,
    run_issue31_sc3_validation_pilot,
    run_track_b_dynamical_screening_bse,
    verify_eliashberg_numerics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sc3_contracts_zero_numpy_and_anti_overclaim_guards() -> None:
    """Ensure contracts/sc3.py stays Layer-0 pure, enforces 4 overclaim guards, and strips timing keys."""
    contract_path = REPO_ROOT / "src" / "mattercu" / "contracts" / "sc3.py"
    tree = ast.parse(contract_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint({"numpy", "scipy", "matplotlib", "h5py"})

    base_kwargs = dict(
        experiment_id="issue31_sc3_predictive_loop_v1",
        code_commit="test",
        input_spec_sha256="abc123",
        audit_sc3={},
        p0a_conventional_epc={},
        p0b_manybody_validation={},
        p1_promotion_gates={},
        checks=(
            SC3StageCheck(
                check_id="c0",
                stage_id="P0-A",
                validation_level="numerical_verified",
                description="ok",
                passed=True,
                tolerance=1e-6,
                residual=0.0,
            ),
        ),
        validation_matrix={"eliashberg_solver_numerics": "numerical_verified"},
    )
    with pytest.raises(ProvenanceViolationError, match="blind DFPT/EPW"):
        SC3ValidationReport(**base_kwargs, claims_synthetic_or_fitted_tc_as_blind_validation=True)
    with pytest.raises(ProvenanceViolationError, match="966.7 K proxy"):
        SC3ValidationReport(**base_kwargs, claims_rpa_or_proxy_as_experimental_tc=True)
    with pytest.raises(ProvenanceViolationError, match="fermionic QMC"):
        SC3ValidationReport(**base_kwargs, claims_classical_spin_mc_as_fermionic_qmc=True)
    with pytest.raises(ProvenanceViolationError, match="ambient room-temperature"):
        SC3ValidationReport(**base_kwargs, claims_unverified_ambient_rt_discovery=True)

    rep_a = SC3ValidationReport(**base_kwargs, runtime_telemetry={"wall_time_s": 1.2, "peak_rss_mb": 100.0})
    rep_b = SC3ValidationReport(
        **{**base_kwargs, "p0b_manybody_validation": {"elapsed_s": 99.0}},
        runtime_telemetry={"wall_time_s": 88.8, "peak_rss_mb": 512.0},
    )
    assert rep_a.scientific_payload_sha256 == rep_b.scientific_payload_sha256


def test_sc3_eliashberg_bcs_and_matsubara_convergence() -> None:
    """Verify Eliashberg weak-coupling BCS ratio, Matsubara convergence, and zero-Tc control."""
    num = verify_eliashberg_numerics()
    assert abs(num["weak_coupling_bcs_ratio"] - 3.6) <= 0.25
    assert num["matsubara_rel_diff_240_vs_360"] <= 1e-4
    assert num["subthreshold_zero_ctrl_tc_k"] == 0.0

    specs = default_sc3_material_specs()
    cal = {s.material_id for s in specs if s.split == "calibration"}
    hold = {s.material_id for s in specs if s.split == "sealed_holdout"}
    assert cal.isdisjoint(hold)
    assert "cu_fcc_0gpa" in cal
    assert {"pb_fcc_0gpa", "nb_bcc_0gpa", "mgb2_p6mmm_0gpa", "h3s_im3m_200gpa"}.issubset(hold)


def test_sc3_blind_prediction_decoupled_and_strict_gates() -> None:
    """Verify decoupled blind EPC predictions, strict stability/projection gates, and split metrics."""
    blind = predict_conventional_epc_blind()
    for mid, pred in blind["predictions"].items():
        assert "experimental_tc_k" not in pred, mid
        assert "abs_err_k" not in pred and "rel_err" not in pred, mid

    ev = evaluate_conventional_epc_predictions(blind)
    assert ev["status"] == "model_validated"
    s = ev["summary_metrics"]
    assert s["material_blind_validated_count"] == 0
    assert s["calibration_interval_coverage_rate"] == pytest.approx(1.0)
    assert s["holdout_interval_coverage_rate"] == pytest.approx(0.40)
    assert s["interval_coverage_rate"] == pytest.approx(0.40)
    assert s["all_interval_coverage_rate"] == pytest.approx(4.0 / 7.0)
    assert s["non_hydride_holdout_mre"] > 0.40

    recs = {r["spec"]["material_id"]: r for r in ev["material_records"]}
    assert recs["h3s_im3m_200gpa"]["is_dynamically_stable"] is False
    assert recs["h3s_im3m_200gpa"]["validation_level"] == "model_validated"
    assert recs["d3s_im3m_200gpa"]["is_dynamically_stable"] is False
    assert recs["mgb2_p6mmm_0gpa"]["uses_empirical_projection"] is True
    assert recs["mgb2_p6mmm_0gpa"]["validation_level"] == "model_validated"

    # Perturbing experimental targets in spec must leave blind predictions bit-identical
    perturbed_specs = tuple(
        type(sp)(
            **{
                **sp.__dict__,
                "tc_exp_k": (99.0 if sp.material_id == "pb_fcc_0gpa" else sp.tc_exp_k),
            }
        )
        for sp in default_sc3_material_specs()
    )
    ev2 = evaluate_conventional_epc_predictions(blind, specs=perturbed_specs)
    recs2 = {r["spec"]["material_id"]: r for r in ev2["material_records"]}
    assert ev2["blind_prediction_sha256"] == ev["blind_prediction_sha256"]
    assert recs2["pb_fcc_0gpa"]["tc_primary_k"] == recs["pb_fcc_0gpa"]["tc_primary_k"]


def test_sc3_track_b_filling_dqmc_disclosures_and_p1_discriminators() -> None:
    """Verify filling-constrained Track B mu, honest DQMC disclosures, Pareto ranking & P1 controls."""
    tb = run_track_b_dynamical_screening_bse()
    assert tb["status"] == "numerical_verified"
    assert tb["is_material_specific_crpa"] is False
    assert tb["has_momentum_orbital_pairing_vertex"] is False
    assert tb["retardation_ratio_is_g_independent"] is True
    for row in tb["static_rpa_vs_dynamical_bse"]:
        assert abs(row["achieved_electrons"] - row["target_electrons"]) < 1e-6
    assert tb["unconstrained_median_shift_audit"]["legacy_over_d9_bse_ratio"] > 5.0

    fss = run_dqmc_stiffness_and_fss_benchmark()
    assert fss["bkt_transition_crossed"] is False
    assert fss["trotter_extrapolation_performed"] is False
    assert fss["autocorrelation_ess_computed"] is False

    ranks = compute_pareto_ranks([(10.0, 0.0, 0), (5.0, 0.0, 0), (10.0, 0.0, 1)])
    assert ranks == [1, 2, 2]
    assert (
        evaluate_promotion_gate(
            tc_definition="onset",
            predicted_tc_k=150.0,
            is_known_experimental=True,
            is_dynamically_stable=True,
            missing_or_pending_fields=(),
            validation_level="model_validated",
            has_coherence_evidence=True,
            competing_phase_clear=True,
        )
        == "experimental_verification_required"
    )
    assert (
        evaluate_promotion_gate(
            tc_definition="onset",
            predicted_tc_k=285.0,
            is_known_experimental=False,
            is_dynamically_stable=True,
            missing_or_pending_fields=(),
            validation_level="material_blind_validated",
            has_coherence_evidence=True,
            competing_phase_clear=True,
        )
        == "computational_candidate"
    )


def test_sc3_pilot_cache_h5_cli_replay_and_sealed_archive(tmp_path: Path) -> None:
    """Verify full SC3 pilot (P0-A/B & P1), TaskStore replay, HDF5, CLI, and sealed archive parity."""
    single_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }

    audit = audit_sc3_capabilities()
    assert audit["remote_qe_dfpt_manifest_present"] is True

    cli_audit = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc3", "audit", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_audit.stdout)["audit_version"] == "sc3_v1"

    cli_dry = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc3", "run", "--dry-run", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_dry.stdout)["mode"] == "dry_run"

    h5_path = tmp_path / "sc3_raw.h5"
    cold = run_issue31_sc3_validation_pilot(cache_dir=tmp_path / "sc3_cache", out_h5=h5_path)
    warm = run_issue31_sc3_validation_pilot(cache_dir=tmp_path / "sc3_cache")
    assert len(cold.checks) == 6
    check_map = {c.check_id: c for c in cold.checks}
    assert sum(1 for c in cold.checks if c.passed) == 5
    assert check_map["p0a_sealed_holdout_physical_adequacy"].passed is False
    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert cold.runtime_telemetry["all_stages_cached"] is False
    assert warm.runtime_telemetry["all_stages_cached"] is True

    # Content-addressed TaskStore invalidation: mutating spectra input must miss cache
    mut_manifest = tmp_path / "manifest.json"
    mut_spectra = tmp_path / "spectra.json"
    mut_manifest.write_text(
        (REPO_ROOT / "data/sc3_epc/sc3_epc_manifest.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    spec_data = json.loads((REPO_ROOT / "data/sc3_epc/a2f_spectra.json").read_text(encoding="utf-8"))
    spec_data["al_fcc_0gpa"]["a2f"] = [1.05 * v for v in spec_data["al_fcc_0gpa"]["a2f"]]
    mut_spectra.write_text(json.dumps(spec_data), encoding="utf-8")
    mutated = run_issue31_sc3_validation_pilot(
        cache_dir=tmp_path / "sc3_cache",
        manifest_path=mut_manifest,
        spectra_path=mut_spectra,
    )
    assert mutated.runtime_telemetry["all_stages_cached"] is False
    assert mutated.scientific_payload_sha256 != cold.scientific_payload_sha256

    # Verify P0-A blind validation integrity & Cu negative control
    recs = {r["spec"]["material_id"]: r for r in cold.p0a_conventional_epc["material_records"]}
    assert recs["cu_fcc_0gpa"]["tc_primary_k"] == 0.0
    assert recs["al_fcc_0gpa"]["has_real_dfpt_epw_data"] is True
    assert recs["lah10_fm3m_170gpa"]["validation_level"] == "pending"
    assert cold.p0a_conventional_epc["summary_metrics"]["material_blind_validated_count"] == 0

    # Verify P0-B Ward identity & domain counterexamples & P1 zero RT promotions + discriminators
    max_ward = max(
        r["ward_residual_mean"] for r in cold.p0b_manybody_validation["dqmc_fss"]["attractive_fss_stiffness"]
    )
    assert max_ward <= 0.01
    assert cold.p1_promotion_gates["ambient_room_temp_candidates_promoted"] == 0
    assert cold.p1_promotion_gates["gate_discriminator_controls"]["all_discriminator_controls_passed"] is True

    with h5py.File(h5_path, "r") as f:
        assert f.attrs["scientific_payload_sha256"] == cold.scientific_payload_sha256
        assert "p0a_parity/tc_primary_k" in f
        assert "p0b_dqmc_fss/ds_over_pi_mean" in f

    sub1_json = tmp_path / "cli_sub1_sc3.json"
    subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc3", "run", "--out-json", str(sub1_json)],
        cwd=REPO_ROOT,
        env=single_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rep = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc3", "run", "--compare-scientific", str(sub1_json)],
        cwd=REPO_ROOT,
        env=single_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "replay_match=True" in rep.stdout
    sub1 = json.loads(sub1_json.read_text(encoding="utf-8"))
    assert math.isclose(
        sub1["p0a_conventional_epc"]["summary_metrics"]["mae_holdout_k"],
        cold.p0a_conventional_epc["summary_metrics"]["mae_holdout_k"],
        abs_tol=1e-10,
    )
    assert math.isclose(
        sub1["p0b_manybody_validation"]["dqmc_fss"]["attractive_fss_stiffness"][0]["ds_over_pi_mean"],
        cold.p0b_manybody_validation["dqmc_fss"]["attractive_fss_stiffness"][0]["ds_over_pi_mean"],
        abs_tol=1e-10,
    )

    # Sealed archive cross-check (tolerant across macOS Accelerate vs Linux OpenBLAS)
    arch_path = REPO_ROOT / "benchmarks" / "results" / "issue31_sc3_validation_summary.json"
    fig_path = REPO_ROOT / "benchmarks" / "results" / "fig29_issue31_sc3_predictive_loop.png"
    assert arch_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    assert len(arch["checks"]) == 6
    arch_checks = {c["check_id"]: c for c in arch["checks"]}
    assert sum(1 for c in arch["checks"] if c["passed"]) == 5
    assert arch_checks["p0a_sealed_holdout_physical_adequacy"]["passed"] is False
    assert compute_sc3_scientific_hash(arch) == arch["scientific_payload_sha256"]
    assert arch["claims_synthetic_or_fitted_tc_as_blind_validation"] is False
    assert arch["claims_unverified_ambient_rt_discovery"] is False
    assert math.isclose(
        arch["p0a_conventional_epc"]["summary_metrics"]["mae_holdout_k"],
        cold.p0a_conventional_epc["summary_metrics"]["mae_holdout_k"],
        abs_tol=1e-4,
    )
    assert math.isclose(
        arch["p0b_manybody_validation"]["dqmc_fss"]["attractive_fss_stiffness"][0]["ds_over_pi_mean"],
        cold.p0b_manybody_validation["dqmc_fss"]["attractive_fss_stiffness"][0]["ds_over_pi_mean"],
        abs_tol=1e-4,
    )
