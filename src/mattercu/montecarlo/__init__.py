"""Module E: Statistical Physics & CPU Monte Carlo."""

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
    "MonteCarloSimulator",
    "MonteCarloResult",
    "MonteCarloScanResult",
    "ParallelTemperingSimulator",
    "ParallelTemperingResult",
    "geometric_temperature_ladder",
    "integrated_autocorrelation_time",
    "blocking_error",
    "jackknife_error",
    "binder_cumulant",
    "estimate_tc_binder_crossing",
]
