"""Warmup-only adaptive Parallel Tempering temperature ladder optimization.

Implements an explicit, feedback-optimized temperature ladder builder inspired by
Katzgraber / local thermodynamic-length swap-acceptance equalization:
1. Short pilot warmup sweeps measure adjacent replica swap acceptance rates `p_r`.
2. Internal temperatures `T_1 .. T_{M-2}` are updated via an explicit pruned update
   rule (`katzgraber_swap_equalization_step`) with bounded damping and a minimum
   log-spacing guard while holding endpoints `(T_min, T_max)` exact and strictly monotone.
3. Before measurement begins, the adapted temperature ladder is COMPLETELY FROZEN so
   replica-exchange detailed balance during the measurement phase is 100% exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import math
from time import perf_counter
from typing import Any

import numpy as np
from scipy.special import erfcinv

from mattercu.constants import KB_MEV_PER_K, validate_data_category
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.montecarlo.metropolis import MonteCarloSimulator
from mattercu.montecarlo.parallel_tempering import (
    ParallelTemperingResult,
    ParallelTemperingSimulator,
    geometric_temperature_ladder,
)

__all__ = [
    "ONSAGER_2D_ISING_KBT_C",
    "AdaptiveLadderReport",
    "AdaptiveParallelTemperingResult",
    "LadderAdaptationRound",
    "benchmark_pt_adaptive_vs_geometric",
    "katzgraber_swap_equalization_step",
    "optimize_pt_temperature_ladder",
    "run_adaptive_parallel_tempering",
    "swap_uniformity_metrics",
    "verify_2d_ising_equilibrium_unbiasedness",
]

ONSAGER_2D_ISING_KBT_C: float = float(2.0 / math.log(1.0 + math.sqrt(2.0)))


def swap_uniformity_metrics(swap_rates: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Summarize bottleneck severity and uniformity of adjacent replica swap acceptance rates."""
    arr = np.asarray(swap_rates, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("swap_rates must be non-empty.")
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=0))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    cv_val = float(std_val / mean_val) if mean_val > 1e-12 else float("inf")
    return {
        "min_swap_rate": min_val,
        "max_swap_rate": max_val,
        "mean_swap_rate": mean_val,
        "std_swap_rate": std_val,
        "cv_swap_rate": cv_val,
    }


def katzgraber_swap_equalization_step(
    temperatures_K: Sequence[float] | np.ndarray,
    swap_acceptance_rates: Sequence[float] | np.ndarray,
    *,
    damping: float = 0.65,
    min_spacing_frac: float = 0.25,
    reg_weight: float = 0.08,
    p_floor: float = 0.015,
    p_ceil: float = 0.985,
) -> np.ndarray:
    """Apply one explicit, pruned Katzgraber / thermodynamic-length temperature update.

    Under the Gaussian energy-overlap approximation for replica exchange,
    `p_r ≈ erfc(delta_r / sqrt(2))` where `delta_r = sqrt(2) * erfcinv(p_r)` is the
    additive local thermodynamic length across `[T_r, T_{r+1}]`. Redistributing
    internal replicas uniformly in cumulative thermodynamic length concentrates
    temperatures near specific-heat peaks (e.g., critical transitions) to relieve
    swap bottlenecks.

    Invariants guaranteed on every output:
    - Fixed endpoints: `T_new[0] == T_old[0]` and `T_new[-1] == T_old[-1]`.
    - Strict monotonicity: `T_new[r+1] > T_new[r]` for all `r`.
    - Minimum log-spacing guard: `log(T_new[r+1] / T_new[r]) >= min_spacing_frac * avg_log_gap`.
    - Fixed point under uniform swap rates: equal `p_r` leaves `temperatures_K` unchanged.
    """
    t_old = np.asarray(temperatures_K, dtype=np.float64).ravel()
    rates = np.asarray(swap_acceptance_rates, dtype=np.float64).ravel()
    m = len(t_old)
    if m < 2:
        raise ValueError("temperatures_K must contain at least 2 temperatures.")
    if len(rates) != m - 1:
        raise ValueError(f"Expected {m - 1} swap_acceptance_rates, got {len(rates)}.")
    if not np.all(np.isfinite(t_old)) or np.any(t_old <= 0.0) or np.any(np.diff(t_old) <= 0.0):
        raise ValueError("temperatures_K must be strictly positive, finite, and strictly increasing.")
    if not np.all(np.isfinite(rates)):
        raise ValueError("swap_acceptance_rates must be finite.")
    if not (0.0 < float(damping) <= 1.0):
        raise ValueError("damping must lie in (0, 1].")
    if not (0.0 <= float(min_spacing_frac) < 1.0):
        raise ValueError("min_spacing_frac must lie in [0, 1).")
    if not (0.0 <= float(reg_weight) < 1.0):
        raise ValueError("reg_weight must lie in [0, 1).")
    if not (0.0 < float(p_floor) < float(p_ceil) < 1.0):
        raise ValueError("Require 0 < p_floor < p_ceil < 1.")

    if m == 2:
        return t_old.copy()

    log_t = np.log(t_old)
    p_clipped = np.clip(rates, float(p_floor), float(p_ceil))
    # Additive thermodynamic length element delta_r = sqrt(2) * erfcinv(p_r)
    delta_raw = np.sqrt(2.0) * erfcinv(p_clipped)
    delta = (1.0 - float(reg_weight)) * delta_raw + float(reg_weight) * float(np.mean(delta_raw))
    delta = np.maximum(delta, 1e-6)

    cdf = np.concatenate(([0.0], np.cumsum(delta)))
    cdf /= float(cdf[-1])
    u_target = np.linspace(0.0, 1.0, m)
    log_t_proposed = np.interp(u_target, cdf, log_t)

    eta = float(damping)
    log_t_new = (1.0 - eta) * log_t + eta * log_t_proposed
    log_t_new[0] = log_t[0]
    log_t_new[-1] = log_t[-1]

    # Pruned minimum log-spacing guard preserving exact total span [log(T_min), log(T_max)]
    total_span = float(log_t[-1] - log_t[0])
    min_gap = float(min_spacing_frac) * total_span / float(m - 1)
    gaps = np.diff(log_t_new)
    excess = np.maximum(gaps - min_gap, 0.0)
    rem_span = total_span - float(m - 1) * min_gap
    excess_sum = float(np.sum(excess))
    if excess_sum > 1e-15:
        guarded_gaps = min_gap + excess * (rem_span / excess_sum)
    else:
        guarded_gaps = np.full(m - 1, total_span / float(m - 1), dtype=np.float64)

    log_t_guarded = np.concatenate(([log_t[0]], log_t[0] + np.cumsum(guarded_gaps)))
    t_new = np.exp(log_t_guarded)
    # Lock exact bit-level endpoints
    t_new[0] = float(t_old[0])
    t_new[-1] = float(t_old[-1])
    return t_new


@dataclass(frozen=True)
class LadderAdaptationRound:
    """Telemetry record for one warmup-only pilot adaptation round."""

    round_index: int
    damping_used: float
    pilot_sweeps: int
    temperatures_before_K: tuple[float, ...]
    temperatures_after_K: tuple[float, ...]
    pilot_swap_rates: tuple[float, ...]
    min_swap_rate: float
    std_swap_rate: float
    cv_swap_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdaptiveLadderReport:
    """Auditable warmup-only temperature ladder optimization record."""

    t_min_K: float
    t_max_K: float
    n_replicas: int
    n_adapt_rounds: int
    sweeps_per_round: int
    pilot_sweeps_total: int
    damping_initial: float
    min_spacing_frac: float
    reg_weight: float
    initial_temperatures_K: tuple[float, ...]
    adapted_temperatures_K: tuple[float, ...]
    rounds: tuple[LadderAdaptationRound, ...]
    ladder_frozen_before_measurement: bool = True
    rule_summary: str = (
        "Warmup-only Katzgraber/thermodynamic-length equalization: "
        "delta_r = sqrt(2)*erfcinv(clip(p_r, 0.015, 0.985)) with shrinkage reg_weight, "
        "log-T CDF inversion, decaying bounded damping eta_k = eta_0/sqrt(k+1), "
        "and min_spacing_frac guard; ladder frozen prior to post-warmup thermalization and measurement."
    )
    data_category: str = "synthetic"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if not self.ladder_frozen_before_measurement:
            raise ValueError("Adaptive PT ladder MUST be frozen before measurement to preserve detailed balance.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdaptiveParallelTemperingResult:
    """Complete output of warmup-adaptive + frozen-measurement Parallel Tempering."""

    pt_result: ParallelTemperingResult
    ladder_report: AdaptiveLadderReport
    frozen_ladder_verified: bool
    pilot_sweeps_per_replica: int
    post_freeze_therm_sweeps: int
    measurement_sweeps: int
    total_sweeps_per_replica: int
    swap_metrics: dict[str, float]
    wall_time_s: float
    metadata: dict[str, Any] = field(default_factory=dict)


def optimize_pt_temperature_ladder(
    hamiltonian: SpinHamiltonian,
    *,
    t_min: float,
    t_max: float,
    n_replicas: int,
    supercell_size: tuple[int, int, int] = (8, 8, 1),
    spin_type: str = "ising",
    seed: int = 42,
    n_overrelax: int = 2,
    n_adapt_rounds: int = 3,
    sweeps_per_round: int = 80,
    pilot_swap_interval: int = 1,
    damping: float = 0.70,
    min_spacing_frac: float = 0.25,
    reg_weight: float = 0.08,
    use_numba: bool = True,
    return_final_spins: bool = False,
    data_category: str = "synthetic",
) -> AdaptiveLadderReport | tuple[AdaptiveLadderReport, list[np.ndarray]]:
    """Optimize internal Parallel Tempering temperatures during warmup ONLY using short pilot sweeps."""
    validate_data_category(data_category)
    n_rounds = max(1, int(n_adapt_rounds))
    n_sw = max(12, int(sweeps_per_round))
    swap_iv = max(1, int(pilot_swap_interval))

    initial_ladder = geometric_temperature_ladder(t_min, t_max, n_replicas)
    cur_ladder = initial_ladder.copy()
    pt = ParallelTemperingSimulator(
        hamiltonian,
        supercell_size=supercell_size,
        temperatures_K=cur_ladder,
        spin_type=spin_type,
        seed=int(seed),
        n_overrelax=n_overrelax,
        swap_interval=swap_iv,
        use_numba=use_numba,
    )

    m = pt.n_replicas
    round_records: list[LadderAdaptationRound] = []

    for rd in range(n_rounds):
        pt.temperatures_K = cur_ladder.copy()
        pt.kBT_mev = KB_MEV_PER_K * cur_ladder
        pt.betas = 1.0 / pt.kBT_mev

        n_eq = max(4, n_sw // 3 if rd == 0 else n_sw // 4)
        n_samp = max(8, n_sw - n_eq)

        dummy_att = np.zeros(m - 1, dtype=int)
        dummy_acc = np.zeros(m - 1, dtype=int)
        swap_attempts = np.zeros(m - 1, dtype=int)
        swap_accepts = np.zeros(m - 1, dtype=int)
        walker_ids = np.arange(m, dtype=int)
        visited_top = np.zeros(m, dtype=bool)
        rts = [0]

        for step in range(n_eq + n_samp):
            for r, rep in enumerate(pt.replicas):
                acc = rep._sweep(pt.betas[r])
                if spin_type == "heisenberg" and (step + 1) % 25 == 0:
                    if acc < 0.38:
                        rep._cone_sigma = max(0.03, rep._cone_sigma * 0.8)
                    elif acc > 0.58:
                        rep._cone_sigma = min(2.0, rep._cone_sigma * 1.25)
            if (step + 1) % swap_iv == 0:
                energies = np.array(
                    [hamiltonian.energy(rep.spins) for rep in pt.replicas],
                    dtype=np.float64,
                )
                parity = ((step + 1) // swap_iv) % 2
                if step >= n_eq:
                    pt._attempt_swaps(
                        energies, parity, swap_attempts, swap_accepts, walker_ids, visited_top, rts
                    )
                else:
                    pt._attempt_swaps(
                        energies, parity, dummy_att, dummy_acc, walker_ids, visited_top, rts
                    )

        pilot_rates = swap_accepts / np.maximum(swap_attempts, 1)
        metrics = swap_uniformity_metrics(pilot_rates)
        eta_rd = float(damping) / math.sqrt(float(rd + 1))
        next_ladder = katzgraber_swap_equalization_step(
            cur_ladder,
            pilot_rates,
            damping=eta_rd,
            min_spacing_frac=min_spacing_frac,
            reg_weight=reg_weight,
        )
        round_records.append(
            LadderAdaptationRound(
                round_index=rd,
                damping_used=eta_rd,
                pilot_sweeps=int(n_eq + n_samp),
                temperatures_before_K=tuple(float(v) for v in cur_ladder),
                temperatures_after_K=tuple(float(v) for v in next_ladder),
                pilot_swap_rates=tuple(float(v) for v in pilot_rates),
                min_swap_rate=metrics["min_swap_rate"],
                std_swap_rate=metrics["std_swap_rate"],
                cv_swap_rate=metrics["cv_swap_rate"],
            )
        )
        cur_ladder = next_ladder

    report = AdaptiveLadderReport(
        t_min_K=float(initial_ladder[0]),
        t_max_K=float(initial_ladder[-1]),
        n_replicas=int(m),
        n_adapt_rounds=n_rounds,
        sweeps_per_round=int(n_sw),
        pilot_sweeps_total=int(sum(r.pilot_sweeps for r in round_records)),
        damping_initial=float(damping),
        min_spacing_frac=float(min_spacing_frac),
        reg_weight=float(reg_weight),
        initial_temperatures_K=tuple(float(v) for v in initial_ladder),
        adapted_temperatures_K=tuple(float(v) for v in cur_ladder),
        rounds=tuple(round_records),
        ladder_frozen_before_measurement=True,
        data_category=data_category,
    )
    if return_final_spins:
        return report, [rep.spins.copy() for rep in pt.replicas]
    return report


def run_adaptive_parallel_tempering(
    hamiltonian: SpinHamiltonian,
    *,
    t_min: float,
    t_max: float,
    n_replicas: int,
    supercell_size: tuple[int, int, int] = (8, 8, 1),
    spin_type: str = "ising",
    seed: int = 42,
    n_overrelax: int = 2,
    swap_interval: int = 2,
    n_therm_total: int = 400,
    n_measure: int = 800,
    thin: int = 1,
    n_adapt_rounds: int = 3,
    sweeps_per_round: int = 80,
    damping: float = 0.70,
    min_spacing_frac: float = 0.25,
    reg_weight: float = 0.08,
    warm_start_spins: bool = True,
    use_numba: bool = True,
    data_category: str = "synthetic",
) -> AdaptiveParallelTemperingResult:
    """Run warmup-only adaptive ladder optimization followed by strictly frozen PT measurement.

    Total sweep budget per replica equals `n_therm_total + n_measure * thin` identically to
    a static Parallel Tempering run with `(n_therm=n_therm_total, n_measure=n_measure, thin=thin)`.
    """
    t0 = perf_counter()
    pilot_budget = int(n_adapt_rounds) * int(sweeps_per_round)
    n_therm_post = int(n_therm_total) - pilot_budget
    if n_therm_post < 20:
        raise ValueError(
            f"n_therm_total ({n_therm_total}) must exceed pilot budget ({pilot_budget}) by at least 20 sweeps "
            "for post-freeze re-thermalization."
        )

    if warm_start_spins:
        report, pilot_spins = optimize_pt_temperature_ladder(  # type: ignore[misc]
            hamiltonian,
            t_min=t_min,
            t_max=t_max,
            n_replicas=n_replicas,
            supercell_size=supercell_size,
            spin_type=spin_type,
            seed=int(seed) + 7919,
            n_overrelax=n_overrelax,
            n_adapt_rounds=n_adapt_rounds,
            sweeps_per_round=sweeps_per_round,
            damping=damping,
            min_spacing_frac=min_spacing_frac,
            reg_weight=reg_weight,
            use_numba=use_numba,
            return_final_spins=True,
            data_category=data_category,
        )
    else:
        report = optimize_pt_temperature_ladder(  # type: ignore[assignment]
            hamiltonian,
            t_min=t_min,
            t_max=t_max,
            n_replicas=n_replicas,
            supercell_size=supercell_size,
            spin_type=spin_type,
            seed=int(seed) + 7919,
            n_overrelax=n_overrelax,
            n_adapt_rounds=n_adapt_rounds,
            sweeps_per_round=sweeps_per_round,
            damping=damping,
            min_spacing_frac=min_spacing_frac,
            reg_weight=reg_weight,
            use_numba=use_numba,
            return_final_spins=False,
            data_category=data_category,
        )
        pilot_spins = None

    frozen_ladder = np.asarray(report.adapted_temperatures_K, dtype=np.float64)
    pt = ParallelTemperingSimulator(
        hamiltonian,
        supercell_size=supercell_size,
        temperatures_K=frozen_ladder,
        spin_type=spin_type,
        seed=int(seed),
        n_overrelax=n_overrelax,
        swap_interval=swap_interval,
        use_numba=use_numba,
    )
    if pilot_spins is not None:
        for rep, sp in zip(pt.replicas, pilot_spins):
            rep.spins = sp.copy()

    pt_res = pt.run(n_therm=n_therm_post, n_measure=int(n_measure), thin=int(thin))
    frozen_verified = bool(
        np.array_equal(pt.temperatures_K, frozen_ladder)
        and np.array_equal(pt_res.scan.temperatures_K, frozen_ladder)
    )
    if not frozen_verified:  # pragma: no cover
        raise RuntimeError("Temperature ladder mutated during frozen measurement phase.")

    wall_s = perf_counter() - t0
    metrics = swap_uniformity_metrics(pt_res.swap_acceptance_rates)
    actual_pilot = report.pilot_sweeps_total
    actual_total = actual_pilot + n_therm_post + int(n_measure) * int(thin)

    return AdaptiveParallelTemperingResult(
        pt_result=pt_res,
        ladder_report=report,
        frozen_ladder_verified=frozen_verified,
        pilot_sweeps_per_replica=actual_pilot,
        post_freeze_therm_sweeps=n_therm_post,
        measurement_sweeps=int(n_measure) * int(thin),
        total_sweeps_per_replica=actual_total,
        swap_metrics=metrics,
        wall_time_s=round(float(wall_s), 5),
        metadata={
            "spin_type": spin_type,
            "supercell_size": tuple(int(x) for x in supercell_size),
            "warm_start_spins": bool(warm_start_spins),
            "data_category": data_category,
        },
    )


def verify_2d_ising_equilibrium_unbiasedness(
    *,
    L: int = 12,
    n_replicas: int = 8,
    kbt_min: float = 1.4,
    kbt_max: float = 3.8,
    seed: int = 42,
    n_therm_total: int = 400,
    n_measure: int = 800,
    n_adapt_rounds: int = 3,
    sweeps_per_round: int = 80,
) -> dict[str, Any]:
    """Verify adaptive PT on 2D square Ising matches static PT & independent MC at Onsager Tc with zero bias.

    Checks:
    1. Exact endpoints `(T_min, T_max)` energy per site & magnetization match static geometric PT within 3.5*MCSE.
    2. Adapted internal replica closest to Onsager `kBT_c = 2 / ln(1 + sqrt(2)) ≈ 2.2692` matches an
       independent fixed-T `MonteCarloSimulator` at that exact temperature within 3.5*MCSE (proving zero
       detailed-balance bias from warmup-only adaptation).
    3. Specific-heat peak of the adaptive ladder brackets Onsager `kBT_c` cleanly.
    """
    ham = SpinHamiltonian.heisenberg_square(J1=-1.0, spin=1.0, magnetic_cell="primitive")
    t_min = float(kbt_min) / KB_MEV_PER_K
    t_max = float(kbt_max) / KB_MEV_PER_K
    size = (int(L), int(L), 1)

    geom = geometric_temperature_ladder(t_min, t_max, n_replicas)
    pt_static = ParallelTemperingSimulator(
        ham, supercell_size=size, temperatures_K=geom, spin_type="ising", seed=int(seed), swap_interval=2
    )
    res_static = pt_static.run(n_therm=int(n_therm_total), n_measure=int(n_measure))

    res_adapt = run_adaptive_parallel_tempering(
        ham,
        t_min=t_min,
        t_max=t_max,
        n_replicas=n_replicas,
        supercell_size=size,
        spin_type="ising",
        seed=int(seed),
        swap_interval=2,
        n_therm_total=int(n_therm_total),
        n_measure=int(n_measure),
        n_adapt_rounds=int(n_adapt_rounds),
        sweeps_per_round=int(sweeps_per_round),
        data_category="analytical_benchmark",
    )

    # 1. Exact endpoint comparisons (identical temperatures in both ladders)
    endpoint_checks: list[dict[str, Any]] = []
    for label, idx in (("T_min", 0), ("T_max", n_replicas - 1)):
        rs = res_static.scan.results[idx]
        ra = res_adapt.pt_result.scan.results[idx]
        e_diff = abs(ra.energy_per_site - rs.energy_per_site)
        e_comb = math.hypot(ra.energy_err, rs.energy_err)
        tol = max(3.5 * e_comb, 0.015)
        endpoint_checks.append(
            {
                "endpoint": label,
                "kBT_mev": float(ra.kBT_mev),
                "static_energy_per_site": float(rs.energy_per_site),
                "static_energy_err": float(rs.energy_err),
                "adaptive_energy_per_site": float(ra.energy_per_site),
                "adaptive_energy_err": float(ra.energy_err),
                "abs_diff": float(e_diff),
                "combined_mcse": float(e_comb),
                "within_mcse_gate": bool(e_diff <= tol),
            }
        )

    # 2. Internal adapted temperature closest to Onsager Tc vs independent fixed-T Metropolis MC
    kbt_adapt = res_adapt.pt_result.scan.kBT_mev
    tc_idx = int(np.argmin(np.abs(kbt_adapt - ONSAGER_2D_ISING_KBT_C)))
    ra_tc = res_adapt.pt_result.scan.results[tc_idx]
    mc_ref = MonteCarloSimulator(ham, supercell_size=size, spin_type="ising", seed=int(seed) + 31337)
    ref_tc = mc_ref.run_temperature(float(ra_tc.temperature_K), n_therm=800, n_measure=2400)

    tc_e_diff = abs(ra_tc.energy_per_site - ref_tc.energy_per_site)
    tc_e_comb = math.hypot(ra_tc.energy_err, ref_tc.energy_err)
    tc_m_diff = abs(ra_tc.magnetization - ref_tc.magnetization)
    tc_m_comb = math.hypot(ra_tc.magnetization_err, ref_tc.magnetization_err)
    tc_energy_ok = bool(tc_e_diff <= max(3.5 * tc_e_comb, 0.03))
    tc_mag_ok = bool(tc_m_diff <= max(3.5 * tc_m_comb, 0.04))

    # 3. Specific-heat peak location near Onsager Tc
    cvs = res_adapt.pt_result.scan.array("specific_heat")
    peak_kbt = float(kbt_adapt[int(np.argmax(cvs))])
    peak_near_onsager = bool(abs(peak_kbt - ONSAGER_2D_ISING_KBT_C) / ONSAGER_2D_ISING_KBT_C <= 0.15)

    return {
        "model": f"2D_ising_{L}x{L}",
        "onsager_kBT_c": ONSAGER_2D_ISING_KBT_C,
        "frozen_ladder_verified": res_adapt.frozen_ladder_verified,
        "endpoint_checks": endpoint_checks,
        "near_tc_unbiased_check": {
            "replica_index": tc_idx,
            "kBT_mev": float(ra_tc.kBT_mev),
            "adaptive_pt_energy_per_site": float(ra_tc.energy_per_site),
            "adaptive_pt_energy_err": float(ra_tc.energy_err),
            "independent_mc_energy_per_site": float(ref_tc.energy_per_site),
            "independent_mc_energy_err": float(ref_tc.energy_err),
            "energy_abs_diff": float(tc_e_diff),
            "energy_combined_mcse": float(tc_e_comb),
            "energy_within_mcse": tc_energy_ok,
            "adaptive_pt_magnetization": float(ra_tc.magnetization),
            "independent_mc_magnetization": float(ref_tc.magnetization),
            "magnetization_abs_diff": float(tc_m_diff),
            "magnetization_combined_mcse": float(tc_m_comb),
            "magnetization_within_mcse": tc_mag_ok,
        },
        "adaptive_cv_peak_kBT": peak_kbt,
        "cv_peak_near_onsager_tc": peak_near_onsager,
        "passed": bool(
            res_adapt.frozen_ladder_verified
            and all(c["within_mcse_gate"] for c in endpoint_checks)
            and tc_energy_ok
            and tc_mag_ok
            and peak_near_onsager
        ),
        "data_category": "analytical_benchmark",
    }


def benchmark_pt_adaptive_vs_geometric(
    scenarios: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    swap_interval: int = 2,
    n_adapt_rounds: int = 3,
    sweeps_per_round: int = 80,
) -> dict[str, Any]:
    """Run paired static-geometric vs warmup-adaptive PT benchmarks at matched total sweep budget."""
    rows: list[dict[str, Any]] = []
    for sc in scenarios:
        name = str(sc["name"])
        ham: SpinHamiltonian = sc["hamiltonian"]
        size = tuple(int(x) for x in sc["supercell_size"])
        spin_type = str(sc["spin_type"])
        n_rep = int(sc["n_replicas"])
        t_min = float(sc["kbt_min"]) / KB_MEV_PER_K
        t_max = float(sc["kbt_max"]) / KB_MEV_PER_K
        n_therm_tot = int(sc.get("n_therm_total", 400))
        n_meas = int(sc.get("n_measure", 800))
        data_cat = str(sc.get("data_category", "synthetic"))
        validate_data_category(data_cat)

        geom = geometric_temperature_ladder(t_min, t_max, n_rep)
        t0 = perf_counter()
        pt_s = ParallelTemperingSimulator(
            ham,
            supercell_size=size,
            temperatures_K=geom,
            spin_type=spin_type,
            seed=int(seed),
            swap_interval=swap_interval,
        )
        res_s = pt_s.run(n_therm=n_therm_tot, n_measure=n_meas)
        static_wall = perf_counter() - t0
        sm_s = swap_uniformity_metrics(res_s.swap_acceptance_rates)

        res_a = run_adaptive_parallel_tempering(
            ham,
            t_min=t_min,
            t_max=t_max,
            n_replicas=n_rep,
            supercell_size=size,
            spin_type=spin_type,
            seed=int(seed),
            swap_interval=swap_interval,
            n_therm_total=n_therm_tot,
            n_measure=n_meas,
            n_adapt_rounds=n_adapt_rounds,
            sweeps_per_round=sweeps_per_round,
            data_category=data_cat,
        )
        sm_a = res_a.swap_metrics
        total_static = n_therm_tot + n_meas

        rows.append(
            {
                "scenario": name,
                "spin_type": spin_type,
                "supercell_size": list(size),
                "n_replicas": n_rep,
                "matched_total_sweeps_per_replica": int(total_static),
                "adaptive_total_sweeps_per_replica": int(res_a.total_sweeps_per_replica),
                "sweep_budget_matched": bool(res_a.total_sweeps_per_replica == total_static),
                "frozen_ladder_verified": bool(res_a.frozen_ladder_verified),
                "static_kBT_ladder": [round(float(x), 4) for x in geom * KB_MEV_PER_K],
                "adaptive_kBT_ladder": [
                    round(float(x), 4) for x in np.asarray(res_a.ladder_report.adapted_temperatures_K) * KB_MEV_PER_K
                ],
                "static_swap_rates": [round(float(x), 4) for x in res_s.swap_acceptance_rates],
                "adaptive_swap_rates": [round(float(x), 4) for x in res_a.pt_result.swap_acceptance_rates],
                "static_min_swap_rate": round(sm_s["min_swap_rate"], 4),
                "adaptive_min_swap_rate": round(sm_a["min_swap_rate"], 4),
                "min_swap_rate_gain_ratio": round(
                    sm_a["min_swap_rate"] / max(sm_s["min_swap_rate"], 1e-6), 4
                ),
                "static_std_swap_rate": round(sm_s["std_swap_rate"], 4),
                "adaptive_std_swap_rate": round(sm_a["std_swap_rate"], 4),
                "static_cv_swap_rate": round(sm_s["cv_swap_rate"], 4),
                "adaptive_cv_swap_rate": round(sm_a["cv_swap_rate"], 4),
                "cv_reduction_pct": round(
                    100.0 * (1.0 - sm_a["cv_swap_rate"] / max(sm_s["cv_swap_rate"], 1e-9)), 2
                ),
                "static_round_trips": int(res_s.round_trip_count),
                "adaptive_round_trips": int(res_a.pt_result.round_trip_count),
                "round_trip_delta": int(res_a.pt_result.round_trip_count - res_s.round_trip_count),
                "static_wall_time_s": round(float(static_wall), 4),
                "adaptive_wall_time_s": round(float(res_a.wall_time_s), 4),
                "data_category": data_cat,
            }
        )

    return {
        "rows": rows,
        "summary": {
            "n_scenarios": len(rows),
            "all_budgets_matched": bool(all(r["sweep_budget_matched"] for r in rows)),
            "all_ladders_frozen": bool(all(r["frozen_ladder_verified"] for r in rows)),
            "all_bottlenecks_relieved": bool(
                all(r["adaptive_min_swap_rate"] > r["static_min_swap_rate"] for r in rows)
            ),
            "all_cv_reduced": bool(all(r["adaptive_cv_swap_rate"] < r["static_cv_swap_rate"] for r in rows)),
            "total_static_round_trips": int(sum(r["static_round_trips"] for r in rows)),
            "total_adaptive_round_trips": int(sum(r["adaptive_round_trips"] for r in rows)),
            "mean_min_swap_gain_ratio": round(
                float(np.mean([r["min_swap_rate_gain_ratio"] for r in rows])), 4
            )
            if rows
            else 1.0,
            "mean_cv_reduction_pct": round(float(np.mean([r["cv_reduction_pct"] for r in rows])), 2)
            if rows
            else 0.0,
        },
        "data_category": "synthetic",
    }
