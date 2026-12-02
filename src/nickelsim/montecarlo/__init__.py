"""Module E: Statistical Physics & CPU Monte Carlo."""

from nickelsim.montecarlo.analysis import (
    binder_cumulant,
    blocking_error,
    estimate_tc_binder_crossing,
    integrated_autocorrelation_time,
    jackknife_error,
)
from nickelsim.montecarlo.metropolis import (
    MonteCarloResult,
    MonteCarloScanResult,
    MonteCarloSimulator,
)
from nickelsim.montecarlo.parallel_tempering import (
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
