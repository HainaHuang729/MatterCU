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
    default_sc3_material_specs,
    run_issue31_sc3_validation_pilot,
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
    assert all(c.passed for c in cold.checks)
    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert cold.runtime_telemetry["all_stages_cached"] is False
    assert warm.runtime_telemetry["all_stages_cached"] is True

    # Verify P0-A blind validation integrity & Cu negative control
    recs = {r["spec"]["material_id"]: r for r in cold.p0a_conventional_epc["material_records"]}
    assert recs["cu_fcc_0gpa"]["tc_primary_k"] == 0.0
    assert recs["al_fcc_0gpa"]["has_real_dfpt_epw_data"] is True
    assert recs["lah10_fm3m_170gpa"]["validation_level"] == "pending"

    # Verify P0-B Ward identity & domain counterexamples & P1 zero RT promotions
    max_ward = max(
        r["ward_residual_mean"] for r in cold.p0b_manybody_validation["dqmc_fss"]["attractive_fss_stiffness"]
    )
    assert max_ward <= 0.01
    assert cold.p1_promotion_gates["ambient_room_temp_candidates_promoted"] == 0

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
    assert all(c["passed"] for c in arch["checks"])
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
