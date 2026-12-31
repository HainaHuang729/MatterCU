"""Track C Reproducible Benchmark: Many-Body DQMC & Parallel Tempering Adaptive Heuristics.

Generates frozen paired benchmark summary at:
    benchmarks/results/heuristic_c_solver_rules_summary.json

Scope & Provenance Guardrails:
- Zero deep learning, zero gradient descent, NumPy/SciPy only.
- DQMC adaptive update/wrap heuristics accelerate dense linear-algebra updates and
  UDT stabilization cadence ONLY; they NEVER eliminate the fermionic sign problem
  or claim that toy Hubbard clusters solve real-material room-temperature Tc.
- Parallel Tempering ladder optimization runs strictly during warmup and freezes
  temperatures completely prior to measurement to preserve exact detailed balance.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

from mattercu.contracts.gqmc import compute_gqmc_scientific_hash
from mattercu.gqmc.adaptive_rules import (
    MAX_ALLOWED_GREEN_DRIFT,
    benchmark_dqmc_adaptive_vs_default,
    default_dqmc_adaptive_policy,
    fit_dqmc_adaptive_policy,
    run_dqmc_microbenchmark_sweep,
    verify_dqmc_2x2_ed_and_ward_parity,
    verify_dqmc_rng_locked_parity,
)
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.montecarlo.adaptive_ladder import (
    benchmark_pt_adaptive_vs_geometric,
    verify_2d_ising_equilibrium_unbiasedness,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "heuristic_c_solver_rules_summary.json"


def run_track_c_benchmark() -> dict[str, Any]:
    """Run all Track C calibration, invariant verification, and paired benchmark suites."""
    t_total_0 = perf_counter()

    # ------------------------------------------------------------------
    # Part 1: DQMC Adaptive (update_strategy, delay_k, n_wrap) Rules
    # ------------------------------------------------------------------
    t_p1_0 = perf_counter()

    holdout_dqmc_configs: list[dict[str, Any]] = [
        {"lx": 4, "ly": 4, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05, "n_warmup_sweeps": 10, "n_meas_sweeps": 24},
        {"lx": 6, "ly": 6, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05, "n_warmup_sweeps": 4, "n_meas_sweeps": 12},
        {"lx": 8, "ly": 8, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05, "n_warmup_sweeps": 3, "n_meas_sweeps": 8},
        {"lx": 10, "ly": 10, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05, "n_warmup_sweeps": 2, "n_meas_sweeps": 4},
        {"lx": 6, "ly": 6, "U": +6.0, "mu": +1.5, "beta": 2.0, "dtau": 0.05, "n_warmup_sweeps": 2, "n_meas_sweeps": 5},
        {"lx": 4, "ly": 4, "U": +8.0, "mu": +2.0, "beta": 4.0, "dtau": 0.05, "n_warmup_sweeps": 2, "n_meas_sweeps": 5},
    ]
    holdout_lattice_groups = sorted({f"{c['lx']}x{c['ly']}" for c in holdout_dqmc_configs})

    # 1a. Live micro-benchmark sweep + pruned ExplicitDecisionTree & 1-SE drift screening
    sweep_data = run_dqmc_microbenchmark_sweep(seed=101, n_timing_repeats=2)
    fitted_policy = fit_dqmc_adaptive_policy(
        sweep_data,
        max_depth=2,
        min_samples_leaf=1,
        holdout_lattice_groups=holdout_lattice_groups,
    )
    default_policy = default_dqmc_adaptive_policy()

    # 1b. Hard Gate: 0.00e+00 RNG-locked equivalence at identical (seed, n_wrap)
    rng_parity_4x4_w5 = verify_dqmc_rng_locked_parity(
        lx=4, ly=4, U=-4.0, mu=-2.6, beta=2.0, dtau=0.05, n_wrap=5, delay_k=8, seed=17, n_warmup_sweeps=2, n_meas_sweeps=4
    )
    rng_parity_4x4_w10 = verify_dqmc_rng_locked_parity(
        lx=4, ly=4, U=-4.0, mu=-2.5, beta=2.0, dtau=0.05, n_wrap=10, delay_k=8, seed=17, n_warmup_sweeps=2, n_meas_sweeps=4
    )

    # 1c. Hard Gate: 2x2 ED parity, Shiba SU(2) Ward identity, & U=0 beta=20 exact check
    ed_and_ward = verify_dqmc_2x2_ed_and_ward_parity(
        policy=default_policy,
        seeds=(101, 202, 303, 404),
        n_warmup_sweeps=30,
        n_meas_sweeps=80,
    )

    # 1d. Paired held-out throughput & ESS/s benchmark (default vs adaptive rule)
    dqmc_paired = benchmark_dqmc_adaptive_vs_default(
        holdout_dqmc_configs,
        policy=default_policy,
        seeds=(101, 202),
        default_strategy="sherman_morrison_rank1",
        default_delay_k=1,
        default_n_wrap=5,
        train_lattice_groups=sweep_data["train_lattice_groups"],
    )
    dqmc_wall_s = perf_counter() - t_p1_0

    # ------------------------------------------------------------------
    # Part 2: Parallel Tempering Warmup-Only Adaptive Temperature Ladder
    # ------------------------------------------------------------------
    t_p2_0 = perf_counter()

    ham_ising = SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    ham_2d_xxz = SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, xxz_delta=1.3, magnetic_cell="primitive")

    # 2a. Hard Gate: 2D Ising Onsager Tc analytical/equilibrium unbiasedness check
    ising_unbiased = verify_2d_ising_equilibrium_unbiasedness(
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

    # 2b. Paired efficiency benchmark at matched total sweep budget
    pt_scenarios = [
        {
            "name": "2D_ising_12x12_M8",
            "hamiltonian": ham_ising,
            "supercell_size": (12, 12, 1),
            "spin_type": "ising",
            "n_replicas": 8,
            "kbt_min": 1.4,
            "kbt_max": 3.8,
            "n_therm_total": 400,
            "n_measure": 800,
            "data_category": "analytical_benchmark",
        },
        {
            "name": "2D_ising_16x16_M8",
            "hamiltonian": ham_ising,
            "supercell_size": (16, 16, 1),
            "spin_type": "ising",
            "n_replicas": 8,
            "kbt_min": 1.4,
            "kbt_max": 3.8,
            "n_therm_total": 400,
            "n_measure": 800,
            "data_category": "analytical_benchmark",
        },
        {
            "name": "2D_xxz_heisenberg_10x10_M8",
            "hamiltonian": ham_2d_xxz,
            "supercell_size": (10, 10, 1),
            "spin_type": "heisenberg",
            "n_replicas": 8,
            "kbt_min": 0.7,
            "kbt_max": 2.5,
            "n_therm_total": 400,
            "n_measure": 800,
            "data_category": "synthetic",
        },
    ]
    pt_paired = benchmark_pt_adaptive_vs_geometric(
        pt_scenarios,
        seed=42,
        swap_interval=2,
        n_adapt_rounds=3,
        sweeps_per_round=80,
    )
    pt_wall_s = perf_counter() - t_p2_0
    total_wall_s = perf_counter() - t_total_0

    gates = {
        "dqmc_rng_locked_0e00_parity_4x4_nwrap5": bool(rng_parity_4x4_w5["passed"]),
        "dqmc_rng_locked_0e00_parity_4x4_nwrap10": bool(rng_parity_4x4_w10["passed"]),
        "dqmc_2x2_ed_and_ward_zero_regression": bool(ed_and_ward["passed"]),
        "dqmc_all_heldout_drift_below_1e9": bool(dqmc_paired["summary"]["all_drift_gates_passed"]),
        "dqmc_group_disjoint_verified": bool(fitted_policy.calibration_metadata["holdout_disjoint_verified"]),
        "pt_2d_ising_equilibrium_zero_bias": bool(ising_unbiased["passed"]),
        "pt_all_ladders_frozen_before_measurement": bool(pt_paired["summary"]["all_ladders_frozen"]),
        "pt_all_sweep_budgets_matched": bool(pt_paired["summary"]["all_budgets_matched"]),
        "pt_all_bottlenecks_relieved": bool(pt_paired["summary"]["all_bottlenecks_relieved"]),
        "pt_all_swap_cv_reduced": bool(pt_paired["summary"]["all_cv_reduced"]),
    }
    gates["all_passed"] = bool(all(gates.values()))

    payload: dict[str, Any] = {
        "benchmark_id": "heuristic_c_solver_rules_v1",
        "data_category": "synthetic",
        "anti_overclaim_guardrails": {
            "claims_fmm_or_gpu_eliminates_sign_problem": False,
            "claims_imaginary_or_hmc_time_is_real_dynamics": False,
            "claims_toy_model_solves_real_material_tc": False,
            "max_allowed_green_drift": MAX_ALLOWED_GREEN_DRIFT,
            "scope_note": (
                "Adaptive DQMC update/wrap rules optimize dense linear-algebra throughput while enforcing "
                "max_green_drift < 1e-9; they do NOT solve the fermionic sign problem or real-material Tc. "
                "Parallel Tempering temperature adaptation runs strictly during warmup and freezes before "
                "measurement to guarantee exact detailed balance."
            ),
        },
        "hard_invariant_gates": gates,
        "part1_dqmc_adaptive_rules": {
            "default_policy": default_policy.to_dict(),
            "live_calibrated_policy": fitted_policy.to_dict(),
            "calibration_sweep_summary": {
                "train_lattice_groups": sweep_data["train_lattice_groups"],
                "holdout_lattice_groups": holdout_lattice_groups,
                "strategy_records": sweep_data["strategy_records"],
                "n_drift_points": len(sweep_data["drift_records"]),
            },
            "rng_locked_parity_checks": {
                "4x4_nwrap5": rng_parity_4x4_w5,
                "4x4_nwrap10": rng_parity_4x4_w10,
            },
            "ed_2x2_and_ward_parity": ed_and_ward,
            "paired_heldout_benchmark": dqmc_paired,
        },
        "part2_pt_adaptive_ladder": {
            "ising_2d_equilibrium_unbiasedness": ising_unbiased,
            "paired_efficiency_benchmark": pt_paired,
        },
        "runtime_telemetry": {
            "part1_dqmc_wall_s": round(float(dqmc_wall_s), 3),
            "part2_pt_wall_s": round(float(pt_wall_s), 3),
            "total_wall_s": round(float(total_wall_s), 3),
        },
    }
    payload["scientific_payload_sha256"] = compute_gqmc_scientific_hash(payload)
    return payload


def main() -> None:
    report = run_track_c_benchmark()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    gates = report["hard_invariant_gates"]
    dqmc_sum = report["part1_dqmc_adaptive_rules"]["paired_heldout_benchmark"]["summary"]
    pt_sum = report["part2_pt_adaptive_ladder"]["paired_efficiency_benchmark"]["summary"]
    rt = report["runtime_telemetry"]
    print(f"Wrote {OUT_JSON}")
    print(f"All hard invariant gates passed: {gates['all_passed']}")
    print(
        f"DQMC held-out summary: attractive_geo_speedup={dqmc_sum['attractive_geo_sweep_speedup']}x, "
        f"all_geo_speedup={dqmc_sum['geometric_mean_sweep_speedup']}x, "
        f"max_sweep_speedup={dqmc_sum['max_sweep_speedup']}x, "
        f"attractive_geo_ess_speedup={dqmc_sum['attractive_geo_ess_speedup']}x, "
        f"max_drift={dqmc_sum['max_adaptive_green_drift']:.3e}"
    )
    print(
        f"PT paired summary: mean_min_swap_gain={pt_sum['mean_min_swap_gain_ratio']}x, "
        f"mean_cv_reduction={pt_sum['mean_cv_reduction_pct']}%, "
        f"round_trips={pt_sum['total_static_round_trips']}->{pt_sum['total_adaptive_round_trips']}"
    )
    print(f"Wall time: total={rt['total_wall_s']}s (DQMC={rt['part1_dqmc_wall_s']}s, PT={rt['part2_pt_wall_s']}s)")
    if not gates["all_passed"]:
        failed = [k for k, v in gates.items() if not v]
        raise SystemExit(f"FAILED hard invariant gates: {failed}")


if __name__ == "__main__":
    main()
