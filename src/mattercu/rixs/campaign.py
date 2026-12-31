"""Advisory, causal acquisition for one configured momentum trajectory."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .adaptive import next_line_point
from .drift import DriftConfig, DriftState, monitor_zero
from .signed_counts import fit_signed_counts


@dataclass(frozen=True)
class CampaignRule:
    """Thirty-second ticks and one optional top-up. Calibration interval is in visits."""

    pilot_ticks: int = 3
    max_ticks: int = 12
    target_mev: float = 4.05
    gap_tolerance_mev: float | None = 8.0
    max_interval: int = 4
    jump: float = 2.65

    def __post_init__(self):
        if (
            any(
                isinstance(v, bool) or not isinstance(v, int) or v < 1
                for v in (self.pilot_ticks, self.max_ticks, self.max_interval)
            )
            or not self.pilot_ticks <= self.max_ticks <= 120
        ):
            raise ValueError("Check pilot, cap and reference interval.")
        for v in [self.target_mev, self.jump] + (
            [] if self.gap_tolerance_mev is None else [self.gap_tolerance_mev]
        ):
            if not np.isfinite(v) or v <= 0:
                raise ValueError("Exposure and sampling tolerances must be positive.")


def exposure_ticks(rule, peak_se_mev, shape_se, valid, *, stop_on_invalid: bool = True):
    """Choose cumulative dwell from pilot precision, without using future counts.

    When `stop_on_invalid=True` (default), invalid pilots return `rule.pilot_ticks`
    (zero extra top-up ticks) so broken/dead spots stop for review rather than
    burning the full cap. Set `stop_on_invalid=False` for legacy cap behavior.
    """
    p, s, raw_ok = np.broadcast_arrays(
        np.asarray(peak_se_mev, float),
        np.asarray(shape_se, float),
        valid,
    )
    if not np.isin(raw_ok, [0, 1]).all():
        raise ValueError("Invalid pilot uncertainties.")
    ok = np.asarray(raw_ok, bool)
    check = ok if stop_on_invalid else np.ones_like(ok, dtype=bool)
    if (
        not np.isfinite(p[check]).all()
        or not np.isfinite(s[check]).all()
        or np.any(p[check] < 0)
        or np.any(s[check] < 0)
    ):
        raise ValueError("Invalid pilot uncertainties.")
    invalid_target = rule.pilot_ticks if stop_on_invalid else rule.max_ticks
    out = np.full(ok.shape, invalid_target, dtype=int)
    if np.any(ok):
        # Scale both error dimensions to meV-equivalent units. Partial shrinkage
        # toward a 180 s anchor limits overspending on noisy pilot estimates.
        uncertainty = np.maximum(p[ok], s[ok] / 0.008)
        relative = uncertainty * np.sqrt(rule.pilot_ticks / 6.0) / rule.target_mev
        target = np.ceil(6.0 * np.minimum(relative, 1.0e4) ** 0.83)
        out[ok] = np.clip(target, rule.pilot_ticks, rule.max_ticks).astype(int)
    return out


@dataclass(frozen=True)
class CampaignAction:
    action: str
    index: int | None
    reason: str
    ticks: int
    zero: DriftState | None
    calibration: str = ""


def next_campaign_action(
    h,
    observed,
    *,
    rule=CampaignRule(),
    required=(),
    state=None,
    monitor_mev=None,
    monitor_se_mev=None,
    reference_mev=None,
    reference_se_mev=None,
    force_reference=False,
):
    """Choose the next visit from finalized observations; stop until a required standard arrives.

    State is the last *completed* visit on this line. Reset on any setup change.
    Supply only readings at the proposed position. Persist the returned state
    once per visit, not once per frame.
    """
    point, why = next_line_point(h, observed, tolerance_mev=rule.gap_tolerance_mev, required=required)
    if point is None:
        return CampaignAction("done", None, why, 0, state)
    if force_reference and reference_mev is None:
        return CampaignAction("reference", point, why, 0, None, "required")
    decision = monitor_zero(
        state,
        monitor_mev,
        monitor_se_mev,
        reference_mev=reference_mev,
        reference_se_mev=reference_se_mev,
        config=DriftConfig(max_interval=rule.max_interval, jump=rule.jump),
    )
    if decision.state is None:
        return CampaignAction("reference", point, why, 0, None, decision.reason)
    return CampaignAction("pilot", point, why, rule.pilot_ticks, decision.state, decision.reason)


def after_campaign_pilot(
    action,
    loss_mev,
    counts,
    *,
    resolution_mev,
    temperature_k,
    rule=CampaignRule(),
    phonon_mev=None,
    elastic_factor=1.0,
    axis_shift_mev=0.0,
    stop_on_invalid: bool = True,
):
    """Return a bounded follow-up and pilot diagnostics for one calibrated count spectrum.

    Supply a grid already corrected with the accepted zero, or set the additive
    axis_shift_mev explicitly. Never apply both corrections.
    When `stop_on_invalid=True` (default), an invalid pilot returns a zero-tick
    `"review"` action (`reason="invalid_pilot_review"`) instead of topping up to the cap.
    """
    if (
        action.action != "pilot"
        or action.zero is None
        or action.ticks != rule.pilot_ticks
        or np.asarray(counts).ndim != 1
    ):
        raise ValueError("Expected one calibrated pilot using the active exposure rule.")
    result = fit_signed_counts(
        loss_mev,
        counts,
        resolution_mev=resolution_mev,
        temperature_k=temperature_k,
        phonon_mev=phonon_mev,
        elastic_factor=elastic_factor,
        axis_shift_mev=axis_shift_mev,
    )
    target = exposure_ticks(
        rule, result.peak_se_mev, result.shape_se, result.valid, stop_on_invalid=stop_on_invalid
    )
    ticks = int(target[0]) - action.ticks
    if not result.valid[0] and stop_on_invalid:
        return CampaignAction("review", action.index, "invalid_pilot_review", 0, action.zero), result
    why = "uncertain" if not result.valid[0] else "precision" if ticks else "sufficient"
    return CampaignAction("top_up" if ticks else "finish", action.index, why, ticks, action.zero), result
