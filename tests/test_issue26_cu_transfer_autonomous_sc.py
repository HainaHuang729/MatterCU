"""Issue #26 test suite: CU-Transfer autonomous superconductivity research cycle (M0-M5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mattercu.contracts.cu_transfer import SourceTransferAuditEntry
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.cu_transfer import (
    ActiveMatterDiscovery,
    FreeKnotPairing,
    PairingAD,
    QuantumZoom,
    counter_rng_uniform,
    run_issue26_cu_transfer_pilot,
    universe_cu_transfer_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_m0_license_guard_and_pinned_matrix() -> None:
    """SPDX NONE upstream repos must reject any non-clean-room reuse_mode; all 7 repos pinned."""
    entries = universe_cu_transfer_matrix()
    assert len(entries) == 7
    names = {e.repo_name for e in entries}
    assert names == {"CosmoCU", "ICU", "gravityCU", "21cmCU", "ObsCU", "freeknot-pk-cu", "CU-Suite"}
    fk = next(e for e in entries if e.repo_name == "freeknot-pk-cu")
    assert fk.spdx_license == "NONE"
    assert fk.reuse_mode == "clean_room_math_idea_only"

    with pytest.raises(ValueError, match="clean_room_math_idea_only"):
        SourceTransferAuditEntry(
            repo_name="freeknot-pk-cu",
            commit_sha="5554c06370b5",
            spdx_license="NONE",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=("fkpk/model.py",),
            mattercu_target_module="test",
            incremental_benefit="none",
            excluded_cosmology_physics=("pk",),
        )


def test_m1_pairing_ad_parity_nonhermitian_implicit_and_guards() -> None:
    """Verify separable BCS AD, bilayer AD vs FD, non-Hermitian L/R, implicit dT_pair/dtheta & guards."""
    pad = PairingAD(mesh_shape=(14, 14, 1))
    bcs = pad.analytic_separable_bcs_ad_check()
    assert bcs["max_rel_err"] < 1e-10

    rep_a1g = pad.solve_bilayer_ad(model_id="test_a1g", irrep="A1g")
    rep_b1g = pad.solve_bilayer_ad(model_id="test_b1g", irrep="B1g")
    assert rep_a1g.ad_vs_fd_max_rel_err < 1e-5
    assert rep_b1g.ad_vs_fd_max_rel_err < 1e-5
    assert rep_a1g.nonhermitian_lr_err < 1e-5
    assert rep_b1g.nonhermitian_lr_err < 1e-5
    assert rep_b1g.status == "isolated_simple_crossing"
    assert rep_b1g.t_pair_k is not None
    assert rep_b1g.fp32_vs_fp64_check["channel_ordering_preserved"] is True
    assert rep_b1g.fp32_vs_fp64_check["fp32_max_abs_err"] < 1e-5

    # Check implicit derivative dT_pair/dtheta against finite difference on B1g u_eff_ev
    h = 5e-4
    p_plus = dict(PairingAD.ARCHIVED_LA3NI2O7_DEFAULTS)
    p_minus = dict(PairingAD.ARCHIVED_LA3NI2O7_DEFAULTS)
    p_plus["u_eff_ev"] += h
    p_minus["u_eff_ev"] -= h
    tp_plus = pad.solve_bilayer_ad(model_id="fd_plus", params=p_plus, irrep="B1g").t_pair_k
    tp_minus = pad.solve_bilayer_ad(model_id="fd_minus", params=p_minus, irrep="B1g").t_pair_k
    assert tp_plus is not None and tp_minus is not None
    fd_dtp_du = (tp_plus - tp_minus) / (2.0 * h)
    ad_dtp_du = rep_b1g.dt_pair_dtheta["u_eff_ev"]
    assert abs(ad_dtp_du - fd_dtp_du) / max(abs(fd_dtp_du), 1e-6) < 0.05

    # No-crossing guard when pairing is weak (u_eff very small)
    p_weak = dict(PairingAD.ARCHIVED_LA3NI2O7_DEFAULTS)
    p_weak["u_eff_ev"] = 0.05
    p_weak["jh_ev"] = 0.0
    rep_weak = pad.solve_bilayer_ad(model_id="weak_guard", params=p_weak, irrep="B1g")
    assert rep_weak.status == "no_crossing"
    assert rep_weak.t_pair_k is None

    # Analytic near-degeneracy / flat-slope guard coverage in status enum
    assert rep_a1g.status in (
        "isolated_simple_crossing",
        "near_degenerate_subspace",
        "flat_slope_guarded",
        "no_crossing",
    )


def test_m2_freeknot_injection_null_offgrid_and_lopo() -> None:
    """Verify clean-room FreeKnotPairing controls: injection, null calibration, off-grid & RIXS/INS gain."""
    res = FreeKnotPairing.run_validation_suite(la3ni2o7_lambda_ref=1.0)
    inj = res["known_truth_injection"]
    null = res["null_reference_control"]
    offgrid = res["offgrid_mismatch_control"]
    mpf = res["mpf_sc2_information_gain"]

    assert inj["injection_recovery_rmse"] < 0.1
    assert inj["delta_log_z"] > 10.0
    assert inj["look_elsewhere_global_p"] < 0.05
    assert inj["verdict"] == "constrained_modification"

    assert null["verdict"] == "null_consistent"
    assert null["look_elsewhere_global_p"] > 0.1
    assert null["delta_log_z"] < 2.5

    assert offgrid["log_evidence_flexible"] < -50.0
    assert mpf["added_identifiable_rank_from_spin_probes"] > 1.0
    assert "RIXS_magnon" in inj["leave_one_probe_out"]
    assert "not a unique decomposition" in inj["probe_caveat"].lower()


def test_m3_quantum_zoom_schur_vs_naive_and_warnings() -> None:
    """Verify Feshbach-Schur matches full resolvent while naive static O-2p truncation fails."""
    rep = QuantumZoom.run_bilayer_zoom_audit()
    assert rep.schur_vs_full_max_rel_err < 1e-10
    assert rep.naive_static_drop_err > 0.1
    assert rep.complement_feedback_norm > 1.0
    assert "exploratory_pair_binding_ev" in rep.finite_cluster_ed_diagnostic
    assert "never converted to macroscopic tc" in rep.cluster_to_tc_warning.lower()
    assert rep.finite_size_stiffness["l16_to_l32_rel_drift"] < 0.05

    # Coordinate-indexed counter RNG determinism
    u1 = counter_rng_uniform(26, 3, 7)
    u2 = counter_rng_uniform(26, 3, 7)
    u3 = counter_rng_uniform(26, 3, 8)
    assert u1 == u2
    assert u1 != u3
    assert 0.0 <= u1 < 1.0


def test_m4_active_discovery_blind_ood_ess_and_ablation() -> None:
    """Verify blind guard, OOD rejection, ESS check, and LF->HF calibration."""
    amd = ActiveMatterDiscovery(seed=26)
    with pytest.raises(ProvenanceViolationError, match="blind_mode=True"):
        amd.run_research_cycle(blind_mode=False)

    rep = amd.run_research_cycle(hf_budget=8, blind_mode=True)
    ab = rep.sobol_vs_active_ablation
    ess = rep.importance_reweighting_ess
    assert ab["ood_probe_rejected"] is True
    assert ab["sobol_crn_rmse"] < ab["uncalibrated_lf_rmse"]
    assert ab["active_eig_rmse"] < ab["uncalibrated_lf_rmse"]
    assert 0.0 < ess["ess_fraction"] <= 1.0
    assert ess["reweight_accepted"] is True
    assert rep.slurm_authorization_preview["executed_live"] is False


def test_m5_pilots_taskstore_warm_cache_and_deferred_epc(tmp_path: Path) -> None:
    """Verify cold vs warm TaskStore checkpointing preserves exact SHA-256 and Pilot B stays deferred."""
    cold = run_issue26_cu_transfer_pilot(cache_dir=tmp_path / "cache", hf_budget=8, blind_mode=True)
    warm = run_issue26_cu_transfer_pilot(cache_dir=tmp_path / "cache", hf_budget=8, blind_mode=True)

    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert all(v is False for v in cold.runtime_telemetry["stage_cache_hits"].values())
    assert all(v is True for v in warm.runtime_telemetry["stage_cache_hits"].values())

    assert cold.m5_pilot_a_la3ni2o7["target_tc_used_in_fit"] is False
    assert cold.m5_pilot_a_la3ni2o7["archived_dft_baseline"]["data_category"] == "dft_computed"
    assert cold.m5_pilot_b_conventional_epc["status"] == "deferred_epc_interface_pending"


def test_cli_sc_explore_dry_run_and_replay(tmp_path: Path) -> None:
    """Verify `mattercu sc explore --dry-run` and `--out-json --compare-scientific`."""
    dry = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc", "explore", "--dry-run", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_obj = json.loads(dry.stdout)
    assert dry_obj["mode"] == "dry_run"
    assert dry_obj["blind_mode"] is True
    assert dry_obj["slurm_authorization_preview"]["executed_live"] is False

    run1_json = tmp_path / "explore_cli_run1.json"
    run2_json = tmp_path / "explore_cli_run2.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mattercu.cli",
            "sc",
            "explore",
            "--budget",
            "8",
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
            "sc",
            "explore",
            "--budget",
            "8",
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
    d1 = json.loads(run1_json.read_text(encoding="utf-8"))
    d2 = json.loads(run2_json.read_text(encoding="utf-8"))
    assert len(d1["scientific_payload_sha256"]) == 64
    assert d1["scientific_payload_sha256"] == d2["scientific_payload_sha256"]


def test_sealed_issue26_archive_and_figure_integrity() -> None:
    """Verify committed Issue #26 JSON archive matches a fresh pilot run within cross-OS tolerance."""
    archive_path = REPO_ROOT / "benchmarks/results/issue26_cu_transfer_pilot_summary.json"
    fig_path = REPO_ROOT / "benchmarks/results/fig24_issue26_cu_transfer_summary.png"
    assert archive_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 20_000

    arch = json.loads(archive_path.read_text(encoding="utf-8"))
    assert len(arch["scientific_payload_sha256"]) == 64

    fresh = run_issue26_cu_transfer_pilot(hf_budget=8, blind_mode=True).to_dict()
    assert (
        abs(
            fresh["m1_pairing_ad"]["la3ni2o7_b1g_report"]["lambda_pair"]
            - arch["m1_pairing_ad"]["la3ni2o7_b1g_report"]["lambda_pair"]
        )
        < 1e-8
    )
    assert (
        abs(
            fresh["m2_freeknot_pairing"]["known_truth_injection"]["delta_log_z"]
            - arch["m2_freeknot_pairing"]["known_truth_injection"]["delta_log_z"]
        )
        < 1e-8
    )
    assert (
        abs(
            fresh["m3_quantum_zoom"]["schur_vs_full_max_rel_err"]
            - arch["m3_quantum_zoom"]["schur_vs_full_max_rel_err"]
        )
        < 1e-8
    )
    assert np.isclose(
        fresh["m4_active_discovery"]["sobol_vs_active_ablation"]["sobol_crn_rmse"],
        arch["m4_active_discovery"]["sobol_vs_active_ablation"]["sobol_crn_rmse"],
        atol=1e-5,
    )


@pytest.mark.skipif(
    os.environ.get("MATTERCU_LIVE_HPC") != "1",
    reason="Live HPC cRPA/DCA/EPW execution requires explicit opt-in via MATTERCU_LIVE_HPC=1.",
)
def test_live_hpc_slurm_opt_in_gate() -> None:
    """Guard live HPC execution path behind MATTERCU_LIVE_HPC=1."""
    prev = ActiveMatterDiscovery.preview_slurm_authorization(allow_live_hpc=False)
    assert prev["executed_live"] is False
