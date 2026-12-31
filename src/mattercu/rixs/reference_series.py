"""Elastic standards and time registration for RIXS. Never infer zero from a sample peak."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import numpy as np

from .calibration import fit_elastic_reference


@dataclass(frozen=True)
class TimedReference:
    scan_id: str
    calibration_id: str
    time_s: float
    resolution_mev: float
    zero_offset_mev: float
    zero_se_mev: float
    fwhm_mev: float
    snr: float
    midpoint_error_mev: float | str = ""
    drift_flag: bool = False


def prepare_references(rows):
    """One calibration_id per optical setting. Accept measured independent standards only."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scan_id"]].append(row)
    output = []
    seen = set()
    for name, data in grouped.items():
        head = data[0]
        fields = ("time_s", "calibration_id", "resolution_mev")
        if any(not head[k].strip() or any(r[k] != head[k] for r in data) for k in fields):
            raise ValueError(f"{name}: missing or changing calibration metadata.")
        time = float(head["time_s"])
        res = float(head["resolution_mev"])
        if not np.isfinite(time):
            raise ValueError(f"{name}: nonfinite reference time.")

        def values(k):
            return np.array([float(r[k]) for r in data])

        x, y = values("loss_mev"), values("intensity")
        signature = trace_hash(x, y)
        if signature in seen:
            raise ValueError(f"{name}: repeated identical elastic trace. Check reference IDs.")
        seen.add(signature)
        sigma = values("sigma") if "sigma" in head else None
        try:
            f = fit_elastic_reference(x, y, res, sigma=sigma)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        output.append(
            TimedReference(
                name,
                head["calibration_id"],
                time,
                res,
                f.offset_mev,
                f.se_mev,
                f.fwhm_mev,
                f.snr,
            )
        )
    output.sort(key=lambda r: (r.calibration_id, r.time_s))
    if len({(r.calibration_id, r.time_s) for r in output}) != len(output):
        raise ValueError("Duplicate reference times within one calibration series.")
    for j in range(1, len(output) - 1):
        a, b, c = output[j - 1 : j + 2]
        if not (a.calibration_id == b.calibration_id == c.calibration_id):
            continue
        u = (b.time_s - a.time_s) / (c.time_s - a.time_s)
        err = b.zero_offset_mev - ((1 - u) * a.zero_offset_mev + u * c.zero_offset_mev)
        se = np.linalg.norm([(1 - u) * a.zero_se_mev, b.zero_se_mev, u * c.zero_se_mev])
        output[j] = replace(b, midpoint_error_mev=err, drift_flag=bool(abs(err) > max(1.0, 3 * se)))
    return output, seen


def trace_hash(x, y):
    raw = np.stack([x, y]).astype(np.float64)
    raw[raw == 0] = 0.0
    return hashlib.sha256(raw.tobytes()).hexdigest()


def at_time(references, calibration_id, time_s, resolution_mev, *, max_gap_s=None):
    """Interpolate independent centroid errors only. There is no model for drift between standards."""
    series = [r for r in references if r.calibration_id == calibration_id]
    if not series or not np.isfinite(time_s):
        raise ValueError("Expected a matching calibration_id and finite sample time_s.")
    if any(not np.isclose(r.resolution_mev, resolution_mev, rtol=1e-6, atol=0) for r in series):
        raise ValueError("Resolution mismatch. Use separate calibration IDs for different settings.")
    if max_gap_s is not None and (not np.isfinite(max_gap_s) or max_gap_s <= 0):
        raise ValueError("max-reference-gap-s must be positive.")
    ts = np.array([r.time_s for r in series])
    j = int(np.searchsorted(ts, time_s))
    if j < len(ts) and ts[j] == time_s:
        a = b = series[j]
        t = 0.0
    else:
        if j == 0 or j == len(ts):
            raise ValueError("Sample time is outside the elastic reference interval. No extrapolation.")
        a, b = series[j - 1], series[j]
        if max_gap_s is not None and b.time_s - a.time_s > max_gap_s:
            raise ValueError("Elastic reference interval exceeds max-reference-gap-s.")
        t = (time_s - a.time_s) / (b.time_s - a.time_s)
    return dict(
        zero_offset_mev=float((1 - t) * a.zero_offset_mev + t * b.zero_offset_mev),
        zero_se_mev=float(np.hypot((1 - t) * a.zero_se_mev, t * b.zero_se_mev)),
        reference_left=a.scan_id,
        reference_right=b.scan_id,
        reference_weight_right=float(t),
        reference_gap_s=b.time_s - a.time_s,
        reference_drift_flag=a.drift_flag or b.drift_flag,
    )
