"""Interpolation of independently reviewed magnetic shapes along one measured line.

A reference curve is a consistency check, not a new fit to the target spectrum.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np


def _path(meta):
    if not (meta.get("series_id") or meta.get("two_theta_deg")):
        raise ValueError("Specify two_theta_deg or a fixed-setting series_id for reference checks.")
    if "two_theta_deg" in meta and not 0 < float(meta["two_theta_deg"]) <= 180:
        raise ValueError("Invalid scattering angle in reference series.")
    h, k = float(meta["H"]), float(meta["K"])
    if h <= 0 or not (np.isclose(k, 0, atol=1e-7) or np.isclose(k, h, atol=1e-7)):
        return None
    fields = (
        "sample",
        "temperature_k",
        "resolution_mev",
        "polarization",
        "two_theta_deg",
        "incident_ev",
        "calibration_id",
        "series_id",
    )
    return tuple(meta.get(k, "") for k in fields) + ("H0" if abs(k) < 1e-7 else "HH",)


def _peak(x, y):
    k = int(y.argmax())
    if k == 0 or k == len(x) - 1 or y[k] <= 0 or np.count_nonzero(y == y[k]) > 1:
        raise ValueError("A reference peak must be resolved inside its energy window.")
    p = slice(k - 1, k + 2)
    a, b, _ = np.polyfit(x[p] - x[k], y[p], 2)
    if a >= 0 or not np.isfinite([a, b]).all():
        raise ValueError("Ill-conditioned reference maximum.")
    return float(x[k] - b / (2 * a))


def interpolate_scan_anchors(scans, rows):
    """Accept (metadata, MagnonScan, raw digest) tuples and vetted scan_id/loss_mev/magnetic rows.

    Require identical acquisition setting and series labels within each line.
    Do not use the target intensity or extrapolate in H or energy.
    """
    known = {m["scan_id"]: (m, s, k) for m, s, k in scans}
    table = defaultdict(list)
    for r in rows:
        name = r["scan_id"]
        if name not in known:
            raise ValueError(f"Unknown reference scan {name}.")
        table[name].append((float(r["loss_mev"]), float(r["magnetic"])))
    by_path = defaultdict(list)
    raw = Counter(key for _, _, key in scans)
    seen = set()
    for name, data in table.items():
        meta, scan, key = known[name]
        if raw[key] > 1 or _path(meta) is None:
            raise ValueError(f"{name}: invalid line or duplicate raw reference.")
        x, y = np.asarray(data).T
        if (
            len(x) < 7
            or not np.isfinite(data).all()
            or np.any(np.diff(x) <= 0)
            or np.min(y) < 0
            or y.max() <= 0
            or x[0] < scan.loss_mev[0] - 1.0e-6
            or x[-1] > scan.loss_mev[-1] + 1.0e-6
        ):
            raise ValueError(
                f"{name}: need a nonnegative resolved magnetic component inside its calibrated window."
            )
        xy = (tuple(x), tuple(y))
        if xy in seen:
            raise ValueError("Repeated identical magnetic references.")
        seen.add(xy)
        peak = _peak(x, y)
        by_path[_path(meta)].append((float(meta["H"]), name, x, y / y.max(), peak))
    if not by_path:
        raise ValueError("Need reviewed magnetic references.")
    for refs in by_path.values():
        refs.sort(key=lambda r: r[0])
        if len(refs) < 2 or np.any(np.diff([r[0] for r in refs]) <= 0):
            raise ValueError(
                "Each line requires at least two distinct reference H values at the same settings."
            )
    checks, shapes = [], []
    for meta, s, key in scans:
        name = meta["scan_id"]
        line = _path(meta)
        h = float(meta["H"])
        row = dict(
            scan_id=name,
            role="unbracketed",
            left_id="",
            right_id="",
            weight_right="",
            anchor_peak_mev="",
            shape_peak_mev="",
            common_min_mev="",
            common_max_mev="",
        )
        checks.append(row)
        if raw[key] > 1:
            row.update(role="quarantine")
            continue
        if name in table:
            row.update(role="anchor")
            continue
        anchors = by_path.get(line, [])
        j = int(np.searchsorted([a[0] for a in anchors], h, side="left"))
        if j == 0 or j == len(anchors) or anchors[j][0] == h:
            continue
        ha, na, xa, ya, pa = anchors[j - 1]
        hb, nb, xb, yb, pb = anchors[j]
        w = (h - ha) / (hb - ha)
        x = s.loss_mev
        x = x[(x >= max(xa[0], xb[0])) & (x <= min(xa[-1], xb[-1]))]
        if len(x) < 7 or x[0] >= min(pa, pb) or x[-1] <= max(pa, pb):
            row.update(role="limited_window")
            continue
        y = (1 - w) * np.interp(x, xa, ya) + w * np.interp(x, xb, yb)
        if np.argmax(y) in (0, len(x) - 1):
            row.update(role="limited_window")
            continue
        y /= y.max()
        row.update(
            role="predicted",
            left_id=na,
            right_id=nb,
            weight_right=w,
            anchor_peak_mev=pa * (1 - w) + pb * w,
            shape_peak_mev=_peak(x, y),
            common_min_mev=x[0],
            common_max_mev=x[-1],
        )
        shapes.extend(
            dict(scan_id=name, loss_mev=energy, relative_magnetic=value) for energy, value in zip(x, y)
        )
    return checks, shapes


def suggest_scan_anchors(scans, per_line):
    """Nested geometric bisection of sorted scans, independent of spectral values.

    Start at the extremes and split the widest remaining index interval.
    Leave at least one independent check when a line contains three or more scans.
    """

    if not isinstance(per_line, int) or per_line < 2:
        raise ValueError("Select at least two reference spectra per line.")
    copies = Counter(k for _, _, k in scans)
    grouped = defaultdict(list)
    for m, _, key in scans:
        path = _path(m)
        if copies[key] == 1 and path is not None:
            grouped[path].append(m)
    selected = []
    for line, items in grouped.items():
        items = sorted(items, key=lambda m: float(m["H"]))
        if len(items) < 2:
            continue
        if len({float(m["H"]) for m in items}) != len(items):
            raise ValueError("Repeated H within a line. Separate repeats using series_id.")
        ids = [0, len(items) - 1]
        limit = min(per_line, max(2, len(items) - 1))
        while len(ids) < limit:
            order = sorted(ids)
            a, b = max(zip(order, order[1:]), key=lambda pair: pair[1] - pair[0])
            ids.append((a + b) // 2)
        for j, idx in enumerate(ids):
            m = items[idx]
            selected.append(
                dict(
                    scan_id=m["scan_id"],
                    sample=m["sample"],
                    line=line[-1],
                    H=m["H"],
                    K=m["K"],
                    L=m["L"],
                    series_id=m.get("series_id", ""),
                    priority=j + 1,
                    role="endpoint" if j < 2 else "interior",
                )
            )
    if not selected:
        raise ValueError("No line available for anchor selection.")
    return selected
