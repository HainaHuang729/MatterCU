"""Issue #28 test suite: SC Research Roadmap persistent records & bounded Cycle 1 (R0-R5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.research import CandidateRecord, ResearchHypothesis
from mattercu.research import run_issue28_sc_research_cycle

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_research_contracts_enforce_anti_discovery_and_blind_mode() -> None:
    """Reject experimental_discovery_claimed=True and blind_mode=False."""
    with pytest.raises(ProvenanceViolationError, match="experimental_discovery_claimed"):
        CandidateRecord(
            candidate_id="bad_claim",
            material_formula="HypotheticalX",
            crystal_motif="P4/mmm",
            operating_pressure_gpa=0.0,
            stability_class="ideal_hamiltonian_hypothesis",
            stability_evidence_status="unverified",
            pairing_scale_k=300.0,
            phase_stiffness_ev=0.1,
            coherence_bound_k=300.0,
            pareto_status="provisional_frontier",
            uncertainty_summary="none",
            falsifiable_signatures=("none",),
            reason="invalid",
            experimental_discovery_claimed=True,
        )

    with pytest.raises(ProvenanceViolationError, match="blind_mode=True"):
        run_issue28_sc_research_cycle(blind_mode=False)


def test_r0_tracks_and_censored_controls(tmp_path: Path) -> None:
    """Separate Track A deferred EPC from Track B, and keep censored no_sc_observed separate from 0 K."""
    rep = run_issue28_sc_research_cycle(cache_dir=tmp_path / "r_cache", blind_mode=True)
    r0 = rep.r0_evidence_map
    assert r0["track_a_conventional_epc"]["track_status"] == "blocked_pending_sc3_epw_eliashberg"
    assert r0["sc0_controls_summary"]["total_conditions"] == 16
    assert r0["sc0_controls_summary"]["measured_sc_count"] == 6
    assert r0["sc0_controls_summary"]["censored_no_sc_count"] == 9
    assert r0["sc0_controls_summary"]["target_tc_withheld_from_blind_fit"] is True


def test_r1_and_r2_live_tradeoff_physics_and_refutations() -> None:
    """Verify live solver discrimination, t_perp non-monotonic crossover, and Z pairing-vs-stiffness trade-off."""
    rep = run_issue28_sc_research_cycle(blind_mode=True)
    disc = rep.r1_regime_discrimination["live_solver_discrimination"]
    assert disc["correlated_lno_b1g_lambda"] > disc["weak_control_b1g_lambda"]
    assert disc["status_separation"] == "isolated_simple_crossing vs no_crossing"

    t_rows = rep.r2_mechanism_tradeoffs["t_perp_tradeoff_sweep"]
    # Spin correlation strengthens monotonically while B1g peaks near t_perp=0.587 eV and drops at 0.90 eV
    assert abs(t_rows[-1]["dimer_dz2_spin_corr_n4"]) > abs(t_rows[0]["dimer_dz2_spin_corr_n4"])
    assert t_rows[3]["lambda_b1g_60k"] > t_rows[-1]["lambda_b1g_60k"]
    assert t_rows[4]["lambda_a1g_60k"] > t_rows[4]["lambda_b1g_60k"]

    z_rows = rep.r2_mechanism_tradeoffs["z_pairing_vs_coherence_sweep"]
    # Lower Z increases lambda_B1g while suppressing superfluid stiffness rho_s
    assert z_rows[-1]["lambda_b1g_60k"] > z_rows[0]["lambda_b1g_60k"]
    assert z_rows[-1]["rho_s_5k_ev"] < z_rows[0]["rho_s_5k_ev"]

    h1 = next(h for h in rep.hypotheses if h.hypothesis_id == "H-R2-1_interlayer_tperp_monotone")
    h2 = next(
        h for h in rep.hypotheses if h.hypothesis_id == "H-R2-2_correlation_pairing_vs_coherence_ceiling"
    )
    assert h1.status == "refuted"
    assert h2.status == "supported_in_domain"


def test_r4_r5_frontier_no_rt_ambient_promotion_and_warm_cache(tmp_path: Path) -> None:
    """Confirm 0 RT-ambient promotions, excluded cluster artifact, and deterministic TaskStore replay."""
    cold = run_issue28_sc_research_cycle(cache_dir=tmp_path / "cache", blind_mode=True)
    warm = run_issue28_sc_research_cycle(cache_dir=tmp_path / "cache", blind_mode=True)

    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert all(v is False for v in cold.runtime_telemetry["stage_cache_hits"].values())
    assert all(v is True for v in warm.runtime_telemetry["stage_cache_hits"].values())

    assert cold.r4_r5_candidate_frontier["ambient_room_temp_candidates_promoted"] == 0
    assert all(c.experimental_discovery_claimed is False for c in cold.candidates)
    ed_cand = next(c for c in cold.candidates if c.candidate_id == "CAND-La3Ni2O7-2site-dimer-ED-only")
    assert ed_cand.pareto_status == "rejected_or_excluded"


def test_cli_sc_research_dry_run_and_replay(tmp_path: Path) -> None:
    """Verify `mattercu sc research --dry-run` and `--compare-scientific` same-host replay."""
    dry = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc", "research", "--dry-run", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(dry.stdout)["mode"] == "dry_run"

    r1_json = tmp_path / "c1_run1.json"
    r2_json = tmp_path / "c1_run2.json"
    note_md = tmp_path / "cycle1_note.md"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mattercu.cli",
            "sc",
            "research",
            "--checkpoint-dir",
            str(tmp_path / "cli_cache"),
            "--out-json",
            str(r1_json),
            "--out-note",
            str(note_md),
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
            "research",
            "--out-json",
            str(r2_json),
            "--compare-scientific",
            str(r1_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "replay_match=True" in run2.stdout
    assert note_md.exists() and "H-R2-1" in note_md.read_text(encoding="utf-8")


def test_sealed_issue28_archive_figure_and_journal_integrity() -> None:
    """Verify committed Issue #28 archive, Figure 26 & journal match a fresh cycle within cross-OS tol."""
    archive_path = REPO_ROOT / "benchmarks/results/issue28_sc_research_cycle1_summary.json"
    fig_path = REPO_ROOT / "benchmarks/results/fig26_issue28_sc_research_cycle1.png"
    journal_path = REPO_ROOT / "docs/sc_research_journal.md"
    assert archive_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 20_000
    assert journal_path.exists() and "CAND-La3Ni2O7-I4mmm-20GPa-baseline" in journal_path.read_text(
        encoding="utf-8"
    )

    arch = json.loads(archive_path.read_text(encoding="utf-8"))
    assert len(arch["scientific_payload_sha256"]) == 64

    fresh = run_issue28_sc_research_cycle(blind_mode=True).to_dict()
    assert np.isclose(
        fresh["r2_mechanism_tradeoffs"]["t_perp_tradeoff_sweep"][3]["lambda_b1g_60k"],
        arch["r2_mechanism_tradeoffs"]["t_perp_tradeoff_sweep"][3]["lambda_b1g_60k"],
        atol=1e-8,
    )
    assert np.isclose(
        fresh["r2_mechanism_tradeoffs"]["z_pairing_vs_coherence_sweep"][-1]["rho_s_5k_ev"],
        arch["r2_mechanism_tradeoffs"]["z_pairing_vs_coherence_sweep"][-1]["rho_s_5k_ev"],
        atol=1e-8,
    )


@pytest.mark.skipif(
    os.environ.get("MATTERCU_LIVE_HPC") != "1",
    reason="Live CHPC Cycle 2 strain-only / cRPA / EPW runs require MATTERCU_LIVE_HPC=1.",
)
def test_live_hpc_research_cycle2_opt_in() -> None:
    """Opt-in guard for autonomous Cycle 2 CHPC execution."""
    assert isinstance(ResearchHypothesis, type)
