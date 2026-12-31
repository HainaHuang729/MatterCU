"""Comprehensive test suite for Track C: DQMC & Parallel Tempering Adaptive Heuristics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.gqmc import compute_gqmc_scientific_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.gqmc.adaptive_rules import (
    DQMC_FEATURE_NAMES,
    MAX_ALLOWED_GREEN_DRIFT,
    DQMCAdaptivePolicy,
    build_adaptive_dqmc_solver,
    compute_safe_n_wrap,
    default_dqmc_adaptive_policy,
    extract_dqmc_features,
    fit_dqmc_adaptive_policy,
    recommend_dqmc_numerical_params,
    run_dqmc_microbenchmark_sweep,
    verify_dqmc_2x2_ed_and_ward_parity,
    verify_dqmc_rng_locked_parity,
)
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.montecarlo.adaptive_ladder import (
    ONSAGER_2D_ISING_KBT_C,
    benchmark_pt_adaptive_vs_geometric,
    katzgraber_swap_equalization_step,
    optimize_pt_temperature_ladder,
    run_adaptive_parallel_tempering,
    swap_uniformity_metrics,
    verify_2d_ising_equilibrium_unbiasedness,
)
from mattercu.montecarlo.parallel_tempering import geometric_temperature_ladder

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Part 1: DQMC Adaptive Numerical Parameter Rules
# ---------------------------------------------------------------------------


def test_dqmc_feature_extraction_and_validation() -> None:
    feats = extract_dqmc_features(6, 8, t=1.0, U=-4.0, mu=-2.5, beta=3.0, dtau=0.05)
    assert feats.n_sites == 48
    assert np.isclose(feats.sqrt_n_sites, np.sqrt(48.0))
    assert np.isclose(feats.beta_abs_u, 12.0)
    assert feats.n_slices == 60
    assert feats.is_attractive == 1.0
    assert feats.alpha_hs > 0.0
    assert feats.gamma_slice > 0.0
    vec = feats.as_feature_vector()
    assert vec.shape == (len(DQMC_FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))

    feats_rep = extract_dqmc_features(4, 4, U=+8.0, beta=2.0, dtau=0.05)
    assert feats_rep.is_attractive == 0.0
    assert np.isclose(feats_rep.beta_abs_u, 16.0)

    feats_u0 = extract_dqmc_features(4, 4, U=0.0, beta=2.0, dtau=0.05)
    assert feats_u0.alpha_hs == 0.0

    with pytest.raises(ValueError, match="integer multiple"):
        extract_dqmc_features(4, 4, beta=1.03, dtau=0.05)
    with pytest.raises(ValueError, match="> 0"):
        extract_dqmc_features(4, 4, beta=-1.0, dtau=0.05)
    with pytest.raises(ValueError, match=">= 1"):
        extract_dqmc_features(0, 4)


def test_dqmc_default_policy_strategy_crossover_and_roundtrip() -> None:
    policy = default_dqmc_adaptive_policy()
    assert policy.strategy_tree.max_depth <= 3
    rules = policy.export_rules()
    assert any(r.startswith("IF ") for r in rules)
    assert any("STABILITY GUARD" in r for r in rules)

    # Small lattices -> Sherman-Morrison rank-1
    for L in (2, 4):
        rec = recommend_dqmc_numerical_params(L, L, U=-4.0, beta=2.0, dtau=0.05, policy=policy)
        assert rec.update_strategy == "sherman_morrison_rank1"
        assert rec.delay_k == 1
        assert 1 <= rec.n_wrap <= rec.n_wrap_stability_cap

    # Medium lattices -> Woodbury delayed GEMM (k=8)
    for L in (6, 8):
        rec = recommend_dqmc_numerical_params(L, L, U=-4.0, beta=2.0, dtau=0.05, policy=policy)
        assert rec.update_strategy == "woodbury_delayed_gemm"
        assert rec.delay_k == 8

    # Larger lattices -> Woodbury delayed GEMM (k=16)
    for L in (10, 12):
        rec = recommend_dqmc_numerical_params(L, L, U=-4.0, beta=2.0, dtau=0.05, policy=policy)
        assert rec.update_strategy == "woodbury_delayed_gemm"
        assert rec.delay_k == 16

    # Serialization round-trip
    restored = DQMCAdaptivePolicy.from_dict(policy.to_dict())
    for L in (2, 4, 6, 8, 10, 12):
        r1 = recommend_dqmc_numerical_params(L, L, U=-4.0, beta=2.0, dtau=0.05, policy=policy)
        r2 = recommend_dqmc_numerical_params(L, L, U=-4.0, beta=2.0, dtau=0.05, policy=restored)
        assert r1 == r2


def test_dqmc_n_wrap_stability_envelope_monotonicity_and_live_drift() -> None:
    # Monotone tightening with |U|, dtau, beta, and repulsive channel
    w_weak, _ = compute_safe_n_wrap(extract_dqmc_features(6, 6, U=-2.0, beta=2.0, dtau=0.05))
    w_mid, _ = compute_safe_n_wrap(extract_dqmc_features(6, 6, U=-4.0, beta=2.0, dtau=0.05))
    w_strong, _ = compute_safe_n_wrap(extract_dqmc_features(6, 6, U=-6.0, beta=4.0, dtau=0.05))
    w_coarse, _ = compute_safe_n_wrap(extract_dqmc_features(6, 6, U=-4.0, beta=4.0, dtau=0.10))
    w_rep_u6, _ = compute_safe_n_wrap(extract_dqmc_features(6, 6, U=+6.0, beta=2.0, dtau=0.05))
    w_rep_u8, _ = compute_safe_n_wrap(extract_dqmc_features(6, 6, U=+8.0, beta=4.0, dtau=0.05))

    assert w_weak >= w_mid >= w_strong
    assert w_mid > w_coarse
    assert w_mid > w_rep_u6 >= w_rep_u8 >= 1

    # Verify actual live max_green_drift stays well below 1e-9 across stress regimes
    for L, U, mu, beta, dtau in (
        (4, -4.0, -2.5, 2.0, 0.05),
        (4, -6.0, -3.5, 4.0, 0.05),
        (4, -4.0, -2.5, 4.0, 0.10),
        (4, +8.0, +2.0, 4.0, 0.05),
    ):
        solver, rec = build_adaptive_dqmc_solver(L, L, U=U, mu=mu, beta=beta, dtau=dtau)
        mc = solver.run_multichain(
            seeds=(101,),
            n_warmup_sweeps=2,
            n_meas_sweeps=4,
            update_strategy=rec.update_strategy,
            delay_k=rec.delay_k,
        )
        assert mc["max_green_drift"] < MAX_ALLOWED_GREEN_DRIFT, (
            f"Drift exceeded 1e-9 for L={L}, U={U}, beta={beta}, dtau={dtau}: {mc['max_green_drift']}"
        )


def test_dqmc_anti_overclaim_and_provenance_guards() -> None:
    base = default_dqmc_adaptive_policy()
    with pytest.raises(ProvenanceViolationError, match="sign problem"):
        DQMCAdaptivePolicy(
            strategy_tree=base.strategy_tree,
            claims_fmm_or_gpu_eliminates_sign_problem=True,
        )
    with pytest.raises(ProvenanceViolationError, match="Tc"):
        DQMCAdaptivePolicy(
            strategy_tree=base.strategy_tree,
            claims_toy_model_solves_real_material_tc=True,
        )
    with pytest.raises(ValueError, match="Invalid data_category"):
        DQMCAdaptivePolicy(
            strategy_tree=base.strategy_tree,
            data_category="made_up_category",
        )


def test_dqmc_rng_locked_0e00_equivalence_and_drift() -> None:
    parity = verify_dqmc_rng_locked_parity(
        lx=4,
        ly=4,
        U=-4.0,
        mu=-2.6,
        beta=2.0,
        dtau=0.05,
        n_wrap=5,
        delay_k=8,
        seed=17,
        n_warmup_sweeps=2,
        n_meas_sweeps=4,
    )
    assert parity["passed"] is True
    assert parity["fields_bit_identical"] is True
    assert parity["max_green_diff"] == 0.0
    assert parity["max_drift_rank1"] < MAX_ALLOWED_GREEN_DRIFT
    assert parity["max_drift_delayed"] < MAX_ALLOWED_GREEN_DRIFT


def test_dqmc_2x2_ed_and_ward_zero_regression() -> None:
    res = verify_dqmc_2x2_ed_and_ward_parity(
        seeds=(101, 202, 303, 404),
        n_warmup_sweeps=25,
        n_meas_sweeps=70,
    )
    assert res["passed"] is True
    assert res["doped_within_budget_all"] is True
    assert res["half_filling_within_budget_all"] is True
    assert res["half_filling_shiba_ward_passed"] is True
    assert res["free_fermion_u0_beta20_err"] <= 1e-12
    assert res["max_green_drift"] < MAX_ALLOWED_GREEN_DRIFT


def test_dqmc_calibration_pipeline_and_group_disjoint_guard() -> None:
    mini_strat = (
        {"lx": 2, "ly": 2, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
        {"lx": 3, "ly": 3, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
        {"lx": 5, "ly": 6, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
        {"lx": 7, "ly": 8, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    )
    mini_drift = (
        {"lx": 2, "ly": 2, "U": -2.0, "mu": -1.0, "beta": 2.0, "dtau": 0.05, "n_wraps": (3, 5, 10)},
        {"lx": 2, "ly": 2, "U": -6.0, "mu": -3.5, "beta": 2.0, "dtau": 0.05, "n_wraps": (3, 5, 10)},
        {"lx": 3, "ly": 3, "U": +6.0, "mu": +1.5, "beta": 2.0, "dtau": 0.05, "n_wraps": (3, 5, 10)},
    )
    sweep = run_dqmc_microbenchmark_sweep(
        strategy_configs=mini_strat,
        drift_configs=mini_drift,
        seed=101,
        n_timing_repeats=1,
    )
    policy = fit_dqmc_adaptive_policy(
        sweep,
        max_depth=2,
        min_samples_leaf=1,
        holdout_lattice_groups=("4x4", "6x6", "8x8"),
    )
    assert policy.strategy_tree.max_depth <= 2
    assert policy.drift_screening is not None
    assert len(policy.drift_screening["selected_features"]) >= 1
    assert policy.calibration_metadata["holdout_disjoint_verified"] is True

    # Overlapping holdout group must raise leakage error
    with pytest.raises(ValueError, match="Leakage detected"):
        fit_dqmc_adaptive_policy(
            sweep,
            max_depth=2,
            min_samples_leaf=1,
            holdout_lattice_groups=("3x3", "6x6"),
        )


# ---------------------------------------------------------------------------
# Part 2: Parallel Tempering Warmup-Only Adaptive Temperature Ladder
# ---------------------------------------------------------------------------


def test_katzgraber_update_step_invariants_and_fixed_point() -> None:
    t0 = geometric_temperature_ladder(10.0, 50.0, 8)

    # 1. Exact fixed point under uniform swap acceptance rates
    t_eq = katzgraber_swap_equalization_step(t0, np.full(7, 0.35), damping=0.70, min_spacing_frac=0.25)
    assert np.allclose(t_eq, t0, rtol=1e-12, atol=1e-12)
    assert t_eq[0] == t0[0] and t_eq[-1] == t0[-1]

    # 2. Extreme bottleneck in middle interval shrinks that interval while preserving monotonicity & min spacing
    bottleneck_rates = np.array([0.80, 0.70, 0.60, 0.02, 0.60, 0.70, 0.80])
    t_new = katzgraber_swap_equalization_step(t0, bottleneck_rates, damping=0.70, min_spacing_frac=0.25)
    assert t_new[0] == t0[0]
    assert t_new[-1] == t0[-1]
    assert np.all(np.diff(t_new) > 0.0)
    # Gap containing the bottleneck must strictly shrink
    assert (np.log(t_new[4]) - np.log(t_new[3])) < (np.log(t0[4]) - np.log(t0[3]))
    # Minimum spacing guard honored
    min_gap = 0.25 * (np.log(t0[-1]) - np.log(t0[0])) / 7.0
    assert np.all(np.diff(np.log(t_new)) >= min_gap - 1e-12)

    # 3. 2-replica trivial ladder returns unchanged endpoints
    t2 = np.array([10.0, 50.0])
    assert np.array_equal(katzgraber_swap_equalization_step(t2, np.array([0.2])), t2)

    # 4. Input validation
    with pytest.raises(ValueError, match="Expected 7"):
        katzgraber_swap_equalization_step(t0, np.array([0.3, 0.3]))
    with pytest.raises(ValueError, match="strictly increasing"):
        katzgraber_swap_equalization_step(np.array([10.0, 30.0, 20.0]), np.array([0.3, 0.3]))


def test_pt_warmup_only_adaptation_freeze_and_matched_budget() -> None:
    ham = SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    t_min = 1.4 / KB_MEV_PER_K
    t_max = 3.8 / KB_MEV_PER_K

    report = optimize_pt_temperature_ladder(
        ham,
        t_min=t_min,
        t_max=t_max,
        n_replicas=6,
        supercell_size=(8, 8, 1),
        spin_type="ising",
        seed=11,
        n_adapt_rounds=2,
        sweeps_per_round=40,
    )
    assert report.ladder_frozen_before_measurement is True
    assert len(report.rounds) == 2
    assert report.adapted_temperatures_K[0] == pytest.approx(t_min)
    assert report.adapted_temperatures_K[-1] == pytest.approx(t_max)
    assert np.all(np.diff(report.adapted_temperatures_K) > 0.0)

    res = run_adaptive_parallel_tempering(
        ham,
        t_min=t_min,
        t_max=t_max,
        n_replicas=6,
        supercell_size=(8, 8, 1),
        spin_type="ising",
        seed=11,
        n_therm_total=200,
        n_measure=300,
        n_adapt_rounds=2,
        sweeps_per_round=40,
    )
    assert res.frozen_ladder_verified is True
    assert res.total_sweeps_per_replica == 500
    assert res.pilot_sweeps_per_replica == 80
    assert res.post_freeze_therm_sweeps == 120
    assert res.measurement_sweeps == 300
    sm = swap_uniformity_metrics(res.pt_result.swap_acceptance_rates)
    assert sm["min_swap_rate"] > 0.0


def test_pt_2d_ising_zero_bias_and_bottleneck_relief() -> None:
    unbiased = verify_2d_ising_equilibrium_unbiasedness(
        L=12,
        n_replicas=8,
        kbt_min=1.4,
        kbt_max=3.8,
        seed=42,
        n_therm_total=400,
        n_measure=800,
        n_adapt_rounds=3,
        sweeps_per_round=80,
    )
    assert unbiased["passed"] is True
    assert unbiased["frozen_ladder_verified"] is True
    assert unbiased["data_category"] == "analytical_benchmark"
    assert np.isclose(unbiased["onsager_kBT_c"], ONSAGER_2D_ISING_KBT_C)
    assert unbiased["near_tc_unbiased_check"]["energy_within_mcse"] is True
    assert unbiased["near_tc_unbiased_check"]["magnetization_within_mcse"] is True

    ham = SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    paired = benchmark_pt_adaptive_vs_geometric(
        [
            {
                "name": "2D_ising_12x12_M8",
                "hamiltonian": ham,
                "supercell_size": (12, 12, 1),
                "spin_type": "ising",
                "n_replicas": 8,
                "kbt_min": 1.4,
                "kbt_max": 3.8,
                "n_therm_total": 400,
                "n_measure": 800,
                "data_category": "analytical_benchmark",
            }
        ],
        seed=42,
        swap_interval=2,
        n_adapt_rounds=3,
        sweeps_per_round=80,
    )
    row = paired["rows"][0]
    assert row["sweep_budget_matched"] is True
    assert row["frozen_ladder_verified"] is True
    assert row["adaptive_min_swap_rate"] > row["static_min_swap_rate"]
    assert row["adaptive_cv_swap_rate"] < row["static_cv_swap_rate"]
    assert row["adaptive_round_trips"] >= row["static_round_trips"]


# ---------------------------------------------------------------------------
# Part 3: Frozen Benchmark Summary Integrity
# ---------------------------------------------------------------------------


def test_frozen_benchmark_summary_schema_gates_and_provenance() -> None:
    summary_path = REPO_ROOT / "benchmarks" / "results" / "heuristic_c_solver_rules_summary.json"
    assert summary_path.is_file(), f"Missing frozen Track C benchmark summary: {summary_path}"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["benchmark_id"] == "heuristic_c_solver_rules_v1"
    assert data["data_category"] == "synthetic"
    assert data["hard_invariant_gates"]["all_passed"] is True

    guard = data["anti_overclaim_guardrails"]
    assert guard["claims_fmm_or_gpu_eliminates_sign_problem"] is False
    assert guard["claims_imaginary_or_hmc_time_is_real_dynamics"] is False
    assert guard["claims_toy_model_solves_real_material_tc"] is False

    # Verify scientific payload hash strips telemetry cleanly and matches
    assert compute_gqmc_scientific_hash(data) == data["scientific_payload_sha256"]

    # Verify DQMC 0.00e+00 parity and held-out drift bounds
    p1 = data["part1_dqmc_adaptive_rules"]
    for key in ("4x4_nwrap5", "4x4_nwrap10"):
        chk = p1["rng_locked_parity_checks"][key]
        assert chk["fields_bit_identical"] is True
        assert chk["max_green_diff"] == 0.0
    assert p1["ed_2x2_and_ward_parity"]["passed"] is True
    assert p1["paired_heldout_benchmark"]["summary"]["max_adaptive_green_drift"] < MAX_ALLOWED_GREEN_DRIFT
    assert p1["paired_heldout_benchmark"]["summary"]["all_drift_gates_passed"] is True

    # Verify PT analytical benchmark tagging, zero bias, and bottleneck relief
    p2 = data["part2_pt_adaptive_ladder"]
    assert p2["ising_2d_equilibrium_unbiasedness"]["data_category"] == "analytical_benchmark"
    assert p2["ising_2d_equilibrium_unbiasedness"]["passed"] is True
    pt_sum = p2["paired_efficiency_benchmark"]["summary"]
    assert pt_sum["all_budgets_matched"] is True
    assert pt_sum["all_ladders_frozen"] is True
    assert pt_sum["all_bottlenecks_relieved"] is True
    assert pt_sum["all_cv_reduced"] is True
    assert pt_sum["total_adaptive_round_trips"] > pt_sum["total_static_round_trips"]
