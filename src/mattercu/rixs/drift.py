"""Point-by-point elastic-zero monitoring. Advisory only. No device interfaces."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DriftConfig:
    """Thresholds are dimensionless. Revalidate on a stationary trace for each setup."""

    jump: float = 3.8
    cumulative: float = 6.5
    allowance: float = 0.9
    transfer_se_mev: float = 0.10
    max_monitor_se_mev: float = 0.5
    max_reference_se_mev: float = 0.25
    max_interval: int | None = None

    def __post_init__(self):
        p = np.array(
            [self.jump, self.cumulative, self.allowance, self.max_monitor_se_mev, self.max_reference_se_mev]
        )
        if (
            not np.isfinite(p).all()
            or np.any(p <= 0)
            or not np.isfinite(self.transfer_se_mev)
            or self.transfer_se_mev < 0
        ):
            raise ValueError("Invalid drift threshold or uncertainty.")
        if self.max_interval is not None and (
            not isinstance(self.max_interval, int)
            or isinstance(self.max_interval, bool)
            or self.max_interval < 1
        ):
            raise ValueError("Reference interval must be a positive integer.")


@dataclass(frozen=True)
class DriftState:
    """Last accepted independent standard, signed accumulators and count since refresh."""

    zero_mev: float
    se_mev: float
    positive: float = 0.0
    negative: float = 0.0
    age: int = 0

    def __post_init__(self):
        if (
            not np.isfinite([self.zero_mev, self.se_mev, self.positive, self.negative]).all()
            or self.se_mev <= 0
            or min(self.positive, self.negative, self.age) < 0
            or not isinstance(self.age, int)
            or isinstance(self.age, bool)
        ):
            raise ValueError("Invalid monitoring state.")


@dataclass(frozen=True)
class DriftDecision:
    action: str
    reason: str
    z: float | None
    state: DriftState | None


def _detect(config, zero, ref_se, positive, negative, age, monitor, monitor_se):
    """Scalar or batched. Inputs are measurements available before this exposure."""
    invalid = (
        (~np.isfinite(monitor))
        | (~np.isfinite(monitor_se))
        | (monitor_se <= 0)
        | (monitor_se > config.max_monitor_se_mev)
    )
    se = np.sqrt(ref_se**2 + monitor_se**2 + config.transfer_se_mev**2)
    z = np.where(invalid, 0.0, (monitor - zero) / se)
    pos = np.maximum(0.0, positive + z - config.allowance)
    neg = np.maximum(0.0, negative - z - config.allowance)
    jump = np.abs(z) >= config.jump
    sustained = np.maximum(pos, neg) >= config.cumulative
    due = False if config.max_interval is None else (age + 1 >= config.max_interval)
    return invalid | jump | sustained | due, z, pos, neg, invalid, jump, sustained


def monitor_zero(
    state,
    monitor_mev=None,
    monitor_se_mev=None,
    *,
    reference_mev=None,
    reference_se_mev=None,
    config=DriftConfig(max_interval=5),
):
    """Decide before ONE exposure. Pass state=None on every new line or reconfiguration.

    If a reference is requested the exposure is pending. Resubmit that point
    with its standard before continuing. A monitor reading never shifts the
    reported energy zero. Missing or weak monitors fail closed.
    """
    if (reference_mev is None) != (reference_se_mev is None):
        raise ValueError("Supply a standard centroid together with its standard error.")
    z = None
    if state is None:
        reason = "start"
    else:
        if state.se_mev > config.max_reference_se_mev:
            raise ValueError("Stored reference is too weak.")

        def reading(x):
            return float(x) if x is not None else np.nan

        alarm, score, pos, neg, invalid, jump, sustained = _detect(
            config,
            state.zero_mev,
            state.se_mev,
            state.positive,
            state.negative,
            state.age,
            reading(monitor_mev),
            reading(monitor_se_mev),
        )
        if not invalid:
            z = float(score)
        reason = (
            "monitor_unusable"
            if invalid
            else "jump"
            if jump
            else "persistent"
            if sustained
            else "interval"
            if alarm
            else "hold"
        )
        if not alarm and reference_mev is None:
            updated = DriftState(state.zero_mev, state.se_mev, float(pos), float(neg), state.age + 1)
            return DriftDecision("hold", reason, z, updated)
    if reference_mev is None:
        return DriftDecision("request_reference", reason, z, None)
    updated = DriftState(float(reference_mev), float(reference_se_mev))
    if updated.se_mev > config.max_reference_se_mev:
        raise ValueError("Independent standard is too weak to refresh the zero.")
    return DriftDecision("refresh", "provided" if reason == "hold" else reason, z, updated)
