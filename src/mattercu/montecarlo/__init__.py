"""Module E: Statistical Physics & CPU Monte Carlo."""

from mattercu.montecarlo.adaptive_ladder import (
    AdaptiveLadderReport,
    AdaptiveParallelTemperingResult,
    katzgraber_swap_equalization_step,
    optimize_pt_temperature_ladder,
    run_adaptive_parallel_tempering,
    swap_uniformity_metrics,
)
from mattercu.montecarlo.analysis import (
    binder_cumulant,
    blocking_error,
    estimate_tc_binder_crossing,
    integrated_autocorrelation_time,
    jackknife_error,
)
from mattercu.montecarlo.metropolis import (
    MonteCarloResult,
    MonteCarloScanResult,
    MonteCarloSimulator,
)
from mattercu.montecarlo.parallel_tempering import (
    ParallelTemperingResult,
    ParallelTemperingSimulator,
    geometric_temperature_ladder,
)

__all__ = [
    "AdaptiveLadderReport",
    "AdaptiveParallelTemperingResult",
    "MonteCarloSimulator",
    "MonteCarloResult",
    "MonteCarloScanResult",
    "ParallelTemperingSimulator",
    "ParallelTemperingResult",
    "geometric_temperature_ladder",
    "katzgraber_swap_equalization_step",
    "optimize_pt_temperature_ladder",
    "run_adaptive_parallel_tempering",
    "swap_uniformity_metrics",
    "integrated_autocorrelation_time",
    "blocking_error",
    "jackknife_error",
    "binder_cumulant",
    "estimate_tc_binder_crossing",
]
