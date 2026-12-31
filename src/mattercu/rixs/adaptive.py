"""Causal offline RIXS decisions. No motors, beamline API or background services."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ExposureRule:
    """Continue to the cap on an unresolved fit. SE thresholds are heuristics."""

    peak_se_mev: float
    shape_se: float
    stability_mev: float = 5.0
    stability_shape: float = 0.05
    max_pairs: int = 12

    def __post_init__(self):
        z = np.array([self.peak_se_mev, self.shape_se, self.stability_mev, self.stability_shape])
        if (
            not np.isfinite(z).all()
            or min(z) <= 0
            or not isinstance(self.max_pairs, int)
            or not 2 <= self.max_pairs <= 1000
        ):
            raise ValueError("Use positive finite tolerances and a cap of 2–1000 pairs.")


def stop_mask(peak, peak_se, shape_se, valid, shape_change, rule: ExposureRule):
    """Only the current and preceding estimates are consulted at each look.

    Last dimension is the number of completed, equal-duration pairs. shape_change
    is RMS difference from the previous normalized magnetic line (zero at look 1).
    """
    arrays = [np.asarray(a, float) for a in (peak, peak_se, shape_se, valid, shape_change)]
    p, se, ss, good, ds = arrays
    if (
        p.ndim < 1
        or not 1 <= p.shape[-1] <= rule.max_pairs
        or any(a.shape != p.shape for a in arrays)
        or not np.isfinite(arrays).all()
        or np.any((good != 0) & (good != 1))
        or np.any(se < 0)
        or np.any(ss < 0)
        or np.any(ds < 0)
    ):
        raise ValueError("Require aligned finite estimates for completed pairs.")
    passed = (good > 0) & (se <= rule.peak_se_mev) & (ss <= rule.shape_se)
    result = np.zeros_like(passed)
    result[..., 1:] = (
        passed[..., 1:]
        & passed[..., :-1]
        & (np.abs(np.diff(p, axis=-1)) <= rule.stability_mev)
        & (ds[..., 1:] <= rule.stability_shape)
    )
    return result


@dataclass(frozen=True)
class LineObservation:
    peak_mev: float
    shape: np.ndarray
    valid: bool = True


def _validate_h(h):
    h = np.asarray(h, float)
    if h.ndim != 1 or h.size < 2 or not np.isfinite(h).all() or np.any(np.diff(h) <= 0):
        raise ValueError("Use at least two strictly increasing finite scan coordinates.")
    return h


def coarse_positions(size):
    """One forward sweep, matched endpoints, at most one missing position per gap."""
    if size <= 5:
        return tuple(range(size))
    return tuple(sorted({*range(0, size, 2), size - 1}))


def _risks(h, coarse, p, z, ok, tolerance):
    """Vectorized across independent runs. Inputs contain the forward sweep only."""
    ids = np.asarray(coarse)
    mids = np.flatnonzero(np.diff(ids) == 2)
    gaps = np.diff(h[ids])
    slope = np.diff(p, axis=-1) / gaps
    jumps = np.abs(np.diff(slope, axis=-1))
    jump = np.zeros_like(slope)
    jump[..., 1:] = jumps
    jump[..., :-1] = np.maximum(jump[..., :-1], jumps)
    curvature = 0.25 * gaps * jump
    distance = np.sqrt(np.mean(np.diff(z, axis=-2) ** 2, axis=-1))
    risks = np.maximum(curvature / float(tolerance), distance / (0.012 * float(tolerance)))
    risks = np.where(ok[..., 1:] & ok[..., :-1], risks, np.inf)
    return ids[mids] + 1, risks[..., mids]


def _probe(h, coarse):
    remaining = sorted(set(range(len(h))) - set(coarse))
    return min(remaining, key=lambda i: (abs(h[i] - 0.5 * (h[0] + h[-1])), i))


def _probe_failed(h, i, left, right, mid, sl, sr, sm, good):
    f = (h[i] - h[i - 1]) / (h[i + 1] - h[i - 1])
    pred = (1 - f) * left + f * right
    v = (1 - f) * sl + f * sr
    normalized = v / np.maximum(v.max(axis=-1, keepdims=True), 1.0e-14)
    return (~good) | (np.abs(pred - mid) > 8.0) | (np.sqrt(np.mean((normalized - sm) ** 2, axis=-1)) > 0.055)


def next_line_point(
    h, observed: dict[int, LineObservation], *, tolerance_mev=None, required: Sequence[int] = ()
):
    """Return (index or None, reason). Measured values only. Never extrapolate.

    Default is a full ordered line. With a positive tolerance, visit alternating
    points outwards and check a central unsampled point before any omission.
    Large disagreement or an invalid fit forces full coverage. Remaining checks
    run on the return leg. A sharp mode between probes may still be missed.
    """
    h = _validate_h(h)
    n = h.size
    if any(not isinstance(k, (int, np.integer)) or k < 0 or k >= n for k in [*observed, *required]):
        raise ValueError("Unknown line position.")
    if tolerance_mev is not None and (not np.isfinite(tolerance_mev) or tolerance_mev <= 0):
        raise ValueError("Use a positive finite line tolerance.")
    length = None
    for v in observed.values():
        s = np.asarray(v.shape, float)
        if (
            not np.isfinite(v.peak_mev)
            or s.ndim != 1
            or s.size < 3
            or not np.isfinite(s).all()
            or s.min() < 0
            or not np.isclose(s.max(), 1.0)
            or (length is not None and len(s) != length)
        ):
            raise ValueError("Use finite peaks and aligned unit-maximum magnetic shapes.")
        length = len(s)
    coarse = coarse_positions(n) if tolerance_mev is not None else tuple(range(n))
    for i in coarse:
        if i not in observed:
            return i, "full" if len(coarse) == n else "forward"
    if len(observed) == n:
        return None, "complete"
    probe = _probe(h, coarse)
    if probe not in observed:
        return probe, "blind_check"
    a, b, c = (observed[j] for j in (probe - 1, probe + 1, probe))
    fallback = bool(
        _probe_failed(
            h,
            probe,
            a.peak_mev,
            b.peak_mev,
            c.peak_mev,
            np.asarray(a.shape),
            np.asarray(b.shape),
            np.asarray(c.shape),
            np.bool_(a.valid and b.valid and c.valid),
        )
    )
    if fallback or not all(x.valid for x in observed.values()):
        return max(set(range(n)) - set(observed)), "fallback"
    mid, risk = _risks(
        h,
        coarse,
        np.array([observed[i].peak_mev for i in coarse]),
        np.array([observed[i].shape for i in coarse]),
        np.array([observed[i].valid for i in coarse]),
        tolerance_mev,
    )
    for i, r in zip(mid[::-1], risk[::-1]):
        if i not in observed and (i in required or r > 1):
            return int(i), "required" if i in required else "curvature"
    return None, "interpolate"


@dataclass(frozen=True)
class TimeCosts:
    """Illustrative seconds, replace with station measurements. One pair has two frames."""

    live_pair_s: float = 60.0
    read_frame_s: float = 2.0
    exchange_frame_s: float = 3.0
    point_s: float = 20.0
    per_degree_s: float = 0.5
    reversal_s: float = 15.0
    decision_s: float = 1.0
    setup_s: float = 600.0
    change_line_s: float = 120.0
    reference_line_s: float = 60.0
    align_per_point_s: float = 0.0

    def __post_init__(self):
        v = np.array(list(vars(self).values()), float)
        if not np.isfinite(v).all() or min(v) < 0 or self.live_pair_s <= 0:
            raise ValueError("Require positive pair time and nonnegative finite overheads.")

    @classmethod
    def beamline_realistic(
        cls,
        align_min: float = 15.0,
        arm_move_min: float = 20.0,
        frame_s: float = 60.0,
        **kwargs,
    ) -> TimeCosts:
        """Realistic soft-X-ray RIXS beamline preset (one pair = two `frame_s` frames).

        Maps per-angle sample re-finding/alignment (`align_min`) to `align_per_point_s`
        and spectrometer-arm repositioning between lines (`arm_move_min`) to `change_line_s`.
        """
        return cls(
            live_pair_s=2.0 * float(frame_s),
            change_line_s=60.0 * float(arm_move_min),
            align_per_point_s=60.0 * float(align_min),
            **kwargs,
        )

    def seconds(self, *, pairs, reads, points, degrees, reversals, decisions, samples, lines):
        """reads counts paired readouts. A long uninterrupted exposure can use one pair."""
        for v in (pairs, reads, points, degrees, reversals, decisions, samples, lines):
            if not np.isfinite(v).all() or np.any(np.asarray(v) < 0):
                raise ValueError("Durations and event counts cannot be negative or nonfinite.")
        if np.any(np.asarray(lines) < samples):
            raise ValueError("Each sample requires at least one scan line.")
        return (
            pairs * self.live_pair_s
            + 2 * reads * (self.read_frame_s + self.exchange_frame_s)
            + points * (self.point_s + self.align_per_point_s)
            + degrees * self.per_degree_s
            + reversals * self.reversal_s
            + decisions * self.decision_s
            + samples * self.setup_s
            + (lines - samples) * self.change_line_s
            + lines * self.reference_line_s
        )


def next_look(pairs, peak_se, shape_se, valid, rule: ExposureRule):
    """Estimate the next cumulative count target with the Poisson square-root rule.

    Cap the growth factor at four so the schedule can react to changing flux.
    A failed look is checked again after one increment. A passing look needs
    an adjacent confirmation. Includes no information from future exposures.
    """
    n, e, s, v = np.broadcast_arrays(pairs, peak_se, shape_se, valid)
    if (
        not np.isin(v, [0, 1]).all()
        or np.any((n < 1) | (n > rule.max_pairs) | (n != np.floor(n)))
        or not np.isfinite(n).all()
        or not np.isfinite(e).all()
        or not np.isfinite(s).all()
        or np.any(e < 0)
        or np.any(s < 0)
    ):
        raise ValueError("Expected valid durations and finite SE estimates.")
    ratio = np.maximum(e / rule.peak_se_mev, s / rule.shape_se)
    forecast = np.ceil(n * np.minimum(2.0, ratio) ** 2)
    return np.minimum(rule.max_pairs, np.maximum(n + 1, np.where(v, forecast, n + 1))).astype(int)
