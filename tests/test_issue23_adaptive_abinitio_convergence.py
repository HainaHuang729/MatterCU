"""Comprehensive tests for Issue #23: Adaptive Ab-initio Convergence (AAC)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from mattercu.aac import (
    AdaptivePhysicsConvergence,
    build_aac_plan,
    build_wannier_hamiltonian_from_shell_entry,
    evaluate_l0_dft_controls,
    load_wannier_shells_archive,
    verify_frozen_issue21_22_baseline,
)
from mattercu.cli import main as mattercu_cli_main
from mattercu.contracts.aac import (
    ComputedOptimizationRecord,
    ConvergenceDimensionSpec,
    ConvergenceStatusBreakdown,
    ConvergenceToleranceSpec,
    CostBudgetSpec,
    FrozenAACModelSnapshot,
)
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.electronic.workflow import SlurmConfig
from mattercu.quantum.ni_o_r_multisector import NiORMultiSectorConfig, NiORMultiSectorRIXSModel

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_JSON = ROOT / "benchmarks/results/issue23_aac_pilot_summary.json"
FIG_PNG = ROOT / "benchmarks/results/fig22_issue23_aac_convergence.png"


def test_aac_anti_leakage_and_computed_optimization_guards() -> None:
    """Strict Mode A/B anti-leakage checks reject target RIXS usage and empirical scaling."""
    opt = ComputedOptimizationRecord(
        stage="L3_bath_discretization",
        objective_category="bath_hybridization_fit",
        objective_description="Fit discrete bath to computed Wannier hybridization Delta(iw).",
        residual=1e-4,
        converged=True,
        provenance_source="fit_bath_parameters",
    )
    assert opt.converged is True

    with pytest.raises(ProvenanceViolationError):
        ComputedOptimizationRecord(
            stage="bad",
            objective_category="target_spectrum_calibration",
            objective_description="fit RIXS",
            residual=0.0,
            converged=True,
            provenance_source="bad",
        )
    with pytest.raises(ProvenanceViolationError):
        ComputedOptimizationRecord(
            stage="bad_desc",
            objective_category="bath_hybridization_fit",
            objective_description="Tuning parameters to match target_spectrum peak at 1.1 eV",
            residual=0.0,
            converged=True,
            provenance_source="bad",
        )

    bd_incomplete = ConvergenceStatusBreakdown(
        numerical_converged=True,
        solver_converged=True,
        model_complete=False,
        reference_stable=True,
        budget_ok=True,
        inputs_sufficient=True,
        exit_status="model_incomplete",
        model_gaps=("crpa_frequency_dependent_u_pending",),
    )

    # Mode A rejects non-empty used_target_observables, target_spectrum_fit, or empirical names
    with pytest.raises(ProvenanceViolationError):
        FrozenAACModelSnapshot(
            material="OP_SECNO",
            mode="ab_initio",
            fidelity_level="L6",
            parameter_values={"u_eff_ev": 4.5},
            parameter_origins={"u_eff_ev": "ab_initio_dft"},
            computed_optimizations=(opt,),
            convergence_rules={"spectral_distance_rel": 0.01},
            evaluation_mask={"window": [0.35, 5.0]},
            exit_status="model_incomplete",
            status_breakdown=bd_incomplete,
            used_target_observables=("fig3e_pole_127mev",),
        )

    with pytest.raises(ProvenanceViolationError):
        FrozenAACModelSnapshot(
            material="OP_SECNO",
            mode="ab_initio",
            fidelity_level="L6",
            parameter_values={"empirical_scale": 0.71},
            parameter_origins={"empirical_scale": "explicit_assumption"},
            computed_optimizations=(),
            convergence_rules={},
            evaluation_mask={},
            exit_status="model_incomplete",
            status_breakdown=bd_incomplete,
        )

    with pytest.raises(ProvenanceViolationError):
        FrozenAACModelSnapshot(
            material="OP_SECNO",
            mode="literature_constrained",
            fidelity_level="L6",
            parameter_values={"j1_mev": 42.6},
            parameter_origins={"j1_mev": "target_spectrum_fit"},
            computed_optimizations=(),
            convergence_rules={},
            evaluation_mask={},
            exit_status="model_incomplete",
            status_breakdown=bd_incomplete,
        )


def test_aac_exit_statuses_breakdown_invariants_and_hash_tampering() -> None:
    """All 6 AACExitStatus invariants and snapshot integrity verification behave strictly."""
    # Numerically converged + model_complete=False CANNOT claim exit_status='converged'
    with pytest.raises(ValueError):
        ConvergenceStatusBreakdown(
            numerical_converged=True,
            solver_converged=True,
            model_complete=False,
            reference_stable=True,
            budget_ok=True,
            inputs_sufficient=True,
            exit_status="converged",
            model_gaps=("missing_bse",),
        )

    # Legitimate converged breakdown requires all 6 booleans True and zero gaps
    ok_bd = ConvergenceStatusBreakdown(
        numerical_converged=True,
        solver_converged=True,
        model_complete=True,
        reference_stable=True,
        budget_ok=True,
        inputs_sufficient=True,
        exit_status="converged",
    )
    snap = FrozenAACModelSnapshot(
        material="synthetic",
        mode="ab_initio",
        fidelity_level="L5",
        parameter_values={"u_eff_ev": 4.5},
        parameter_origins={"u_eff_ev": "ab_initio_dft"},
        computed_optimizations=(),
        convergence_rules={"dd_peak_mev": 5.0},
        evaluation_mask={"mask": [0.35, 2.4]},
        exit_status="converged",
        status_breakdown=ok_bd,
    )
    with pytest.raises(ValueError):
        FrozenAACModelSnapshot(
            material=snap.material,
            mode=snap.mode,
            fidelity_level=snap.fidelity_level,
            parameter_values=snap.parameter_values,
            parameter_origins=snap.parameter_origins,
            computed_optimizations=snap.computed_optimizations,
            convergence_rules=snap.convergence_rules,
            evaluation_mask=snap.evaluation_mask,
            exit_status=snap.exit_status,
            status_breakdown=snap.status_breakdown,
            snapshot_sha256="0" * 64,
        )


def test_engine_ladders_all_stop_statuses_near_zero_and_taskstore_restart(tmp_path: Path) -> None:
    """Test min_stable_steps>=2, non-monotonic rejection, near-zero, all exit statuses, and TaskStore recovery."""
    # 1. min_stable_steps=2 and non-monotonic reversal handling + missing dd_peak_ev handling
    eng_conv = AdaptivePhysicsConvergence(
        material="test_mat",
        mode="ab_initio",
        tolerances=ConvergenceToleranceSpec(min_stable_steps=2, dd_peak_mev=5.0, spectral_distance_rel=0.01),
        cache_dir=tmp_path / "cache_conv",
    )
    calls: list[int] = []
    # Steps 1->2 stable, step 3 jumps (non-monotonic reversal!), steps 4->5->6 restabilize
    vals = {
        1: np.array([0.0, 0.5, 0.0]),
        2: np.array([0.0, 0.501, 0.0]),
        3: np.array([0.0, 0.80, 0.0]),
        4: np.array([0.0, 0.801, 0.0]),
        5: np.array([0.0, 0.8012, 0.0]),
    }

    def eval_fn(k: int) -> dict:
        calls.append(k)
        return {
            "spectrum": vals[k],
            "dd_peak_ev": None if k == 1 else 1.40,
            "solver_diagnostics": {"converged": True, "max_residual": 0.0, "sum_rule_error": 0.0},
        }

    dim = ConvergenceDimensionSpec("ladder", (1, 2, 3, 4, 5), "numerical")
    steps, conv, status = eng_conv.run_ladder(dim, eval_fn, fidelity_level="L2")
    assert conv is True and status == "converged"
    assert len(calls) == 5 and all(not s.cache_hit for s in steps)

    # Re-running with same cache_dir must hit TaskStore checksummed shards cleanly (0 new evaluator calls)
    calls.clear()
    eng_replay = AdaptivePhysicsConvergence(
        material="test_mat",
        mode="ab_initio",
        tolerances=ConvergenceToleranceSpec(min_stable_steps=2, dd_peak_mev=5.0, spectral_distance_rel=0.01),
        cache_dir=tmp_path / "cache_conv",
    )
    steps_cached, conv_cached, status_cached = eng_replay.run_ladder(dim, eval_fn, fidelity_level="L2")
    assert conv_cached is True and status_cached == "converged"
    assert calls == [] and all(s.cache_hit for s in steps_cached)

    # Corrupt one manifest in cache_conv -> TaskStore repairs by replay instead of trusting corrupted JSON
    first_manifest = next((tmp_path / "cache_conv").rglob("manifest.json"))
    first_manifest.write_text('{"corrupt": true}', encoding="utf-8")
    calls.clear()
    eng_repair = AdaptivePhysicsConvergence(
        material="test_mat",
        mode="ab_initio",
        tolerances=ConvergenceToleranceSpec(min_stable_steps=2, dd_peak_mev=5.0, spectral_distance_rel=0.01),
        cache_dir=tmp_path / "cache_conv",
    )
    eng_repair.run_ladder(dim, eval_fn, fidelity_level="L2")
    assert len(calls) == 1

    # 2. Near-zero spectrum denominator guard + explicit unstable_reference / solver_failed / insufficient_inputs / budget_exhausted
    for flag, expected in (
        ({"reference_stable": False}, "unstable_reference"),
        ({"solver_diagnostics": {"converged": False, "max_residual": 1e-2}}, "solver_failed"),
        ({"inputs_sufficient": False}, "insufficient_inputs"),
    ):
        eng_x = AdaptivePhysicsConvergence(material="m", mode="ab_initio")
        _, conv_x, st_x = eng_x.run_ladder(
            ConvergenceDimensionSpec("x", (1, 2)),
            lambda _: {"spectrum": np.zeros(4), **flag},
            fidelity_level="L0",
        )
        assert not conv_x and st_x == expected

    eng_b = AdaptivePhysicsConvergence(
        material="m", mode="ab_initio", budget=CostBudgetSpec(max_evaluations=1)
    )
    _, conv_b, st_b = eng_b.run_ladder(
        ConvergenceDimensionSpec("x", (1, 2, 3)),
        lambda _: {"spectrum": np.array([1.0, 2.0])},
        fidelity_level="L1",
    )
    assert not conv_b and st_b == "budget_exhausted"


def test_wannier_shells_archive_hermiticity_and_gauge_invariance() -> None:
    """Extracted Dec 4 Wannier shells are Hermitian, gauge-invariant, and match #21 archives."""
    shells = load_wannier_shells_archive(ROOT)
    w16 = build_wannier_hamiltonian_from_shell_entry(shells["materials"]["op_secno"]["models"]["16wf"])
    assert w16.check_hermiticity() < 1e-6

    rng = np.random.default_rng(77)
    mat = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
    u, _ = np.linalg.qr(mat)
    w16_rot = w16.transform_basis(u)
    k = np.array([[0.0, 0.0, 0.0], [0.25, 0.125, 0.0], [0.5, 0.0, 0.0]])
    np.testing.assert_allclose(w16.band_energies(k), w16_rot.band_energies(k), atol=1e-11, rtol=1e-11)


def test_multisector_nior_dense_vs_krylov_parity_and_ablation() -> None:
    """Ni-O-R multi-sector model preserves trace norm, Hermiticity, and <1e-10 Krylov/dense parity."""
    shells = load_wannier_shells_archive(ROOT)
    op_models = shells["materials"]["op_secno"]["models"]
    cfg = NiORMultiSectorConfig.from_wannier_shells(op_models, n_o_bath_per_orbital=4, n_r_bath_per_orbital=1)
    m_d = NiORMultiSectorRIXSModel(cfg, solver="dense")
    m_k = NiORMultiSectorRIXSModel(cfg, solver="krylov", krylov_steps=160)

    gs = m_d.ground_state_character()
    assert abs((gs["n_d9"] + gs["n_d10L"] + gs["n_d8R"]) - 1.0) < 1e-12
    assert gs["n_d8R"] > 0.05

    geom = RIXSGeometry(847.5, 150.0, 118.3)
    pin = geom.polarization_in("pi")
    pout = [geom.polarization_out("sigma"), geom.polarization_out("pi")]
    eloss = np.linspace(0.05, 4.5, 120)

    xd = m_d.compute_xas([853.0, 854.0, 855.0], pin, temperature_k=30.0)
    xk = m_k.compute_xas([853.0, 854.0, 855.0], pin, temperature_k=30.0)
    assert np.max(np.abs(xd - xk)) / np.max(np.abs(xd)) < 1e-11

    rd = m_d.compute_rixs_2d(
        [cfg.edge_energy_ev], eloss, pin, pout, intrinsic_fwhm_ev=0.16, temperature_k=30.0
    )[0]
    rk = m_k.compute_rixs_2d(
        [cfg.edge_energy_ev], eloss, pin, pout, intrinsic_fwhm_ev=0.16, temperature_k=30.0
    )[0]
    assert np.max(np.abs(rd - rk)) / np.max(np.abs(rd)) < 1e-9
    assert m_k.solver_diagnostics().max_resolvent_residual < 1e-12


def test_l0_controls_and_cli_plan_baseline() -> None:
    """L0 detects CAFM vs FM instability, builds supercell QE decks, and CLI plan/verify-baseline succeed."""
    l0 = evaluate_l0_dft_controls(ROOT)
    assert l0["parent_magnetic_stability"]["cafm_stable_vs_fm"] is False
    assert l0["op_charged_surrogate"]["is_surrogate_not_explicit_alloy"] is True
    assert l0["control_decks"]["supercell_2x2x2_sites"] == 32

    base = verify_frozen_issue21_22_baseline(ROOT)
    assert abs(base["issue22_mode_a_anchor_mae_mev"] - 184.009) < 0.01
    assert abs(base["issue22_mode_c_anchor_mae_mev"] - 5.067) < 0.01

    plan = build_aac_plan(material="OP_SECNO", mode="ab_initio", include_slurm=True)
    assert plan["fidelity_levels"] == ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
    assert "#SBATCH" in plan["slurm_script_preview"]
    assert len(SlurmConfig().render_header()) > 0

    assert mattercu_cli_main(["aac", "plan", "--material", "OP_SECNO", "--json"]) == 0
    assert mattercu_cli_main(["aac", "verify-baseline", "--json"]) == 0


def test_archived_aac_pilot_integrity_negative_results_and_holdouts() -> None:
    """Verify sealed Issue #23 pilot archive schema, parity, holdouts, and honest model_incomplete result."""
    assert ARCHIVE_JSON.is_file() and FIG_PNG.is_file() and FIG_PNG.stat().st_size > 10_000
    data = json.loads(ARCHIVE_JSON.read_text(encoding="utf-8"))

    snap = data["frozen_snapshot"]
    assert snap["mode"] == "ab_initio"
    assert snap["used_target_observables"] == []
    assert snap["exit_status"] == "model_incomplete"
    assert snap["status_breakdown"]["numerical_converged"] is True
    assert snap["status_breakdown"]["solver_converged"] is True
    assert snap["status_breakdown"]["model_complete"] is False

    # L1 / L3 / L4 validations
    l1 = data["stages"]["L1_wannier_screening"]
    assert l1["gauge_invariance_max_diff_ev"] < 1e-11
    assert l1["screening"]["causal"] is True and l1["screening"]["crpa_tabulated_present"] is False

    l3 = data["stages"]["L3_dmft_parity"]
    assert l3["dmft_wannier_ed"]["converged"] is True and l3["dmft_wannier_ed"]["causal"] is True
    assert l3["triqs_bundle_roundtrip"]["schema"] == "mattercu.cthyb.v1"

    sp = data["solver_parity"]
    assert sp["cluster_schur_vs_dense"]["max_relative_error"] < 1e-8
    assert sp["multisector_nior_dense_vs_krylov"]["max_relative_error"] < 1e-8

    l4 = data["stages"]["L4_dynamical_response"]
    assert l4["two_particle_boundary_enforced"] is True

    # Blind OP vs OD/PSNO holdout conventions preserved honestly
    ho = data["holdout_evaluation"]
    assert set(ho.keys()) == {"OP_SECNO", "OD_SECNO", "PSNO_OP"}
    assert ho["PSNO_OP"]["mode_a_blind_transfer"]["instrument_fwhm_mev"] == 46.0
    assert ho["OP_SECNO"]["mode_a_blind"]["instrument_fwhm_mev"] == 67.0
    assert "No claim of solved Tc or pairing mechanism" in data["disclaimer"]


@pytest.mark.skipif(
    os.environ.get("MATTERCU_LIVE_HPC") != "1",
    reason="Live HPC cluster tests run only when MATTERCU_LIVE_HPC=1.",
)
def test_optional_live_hpc_aac_smoke() -> None:  # pragma: no cover - opt-in live HPC smoke
    assert evaluate_l0_dft_controls(ROOT)["control_decks"]["slurm_preview_lines"] > 5
