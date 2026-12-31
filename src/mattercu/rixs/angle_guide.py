"""Single-step quality advice for a human sending angle/result pairs.

No spatial inference, commands, energy calibration or hardware. One log is
one fixed sample, ROI, polarization and optical configuration. The caller
uses the station's exact signed sample angles, without geometric conversions.
"""
import math
import numpy as np


def _number(x, name):
    if (
        isinstance(x, (bool, str))
        or not isinstance(x, (int, float))
        or not math.isfinite(x)
    ):
        raise ValueError(f"invalid {name}")
    return float(x)


def _read(r):
    if not isinstance(r, dict):
        raise ValueError("expected a measurement")
    a = _number(r.get("theta_deg"), "theta_deg")
    mode = r.get("kind")
    y = x = None
    if mode == "spectrum":
        spec = np.asarray(r.get("spectrum"), float)
        if (
            spec.ndim != 2
            or spec.shape[1] != 2
            or len(spec) < 5
            or not np.isfinite(spec).all()
            or np.any(np.diff(spec[:, 0]) <= 0)
        ):
            raise ValueError(
                "spectrum needs >=5 increasing coordinate, intensity pairs"
            )
        x = spec[:, 0]
        y = np.maximum(0.0, spec[:, 1])
        total = float(y.sum())
    elif mode in ("counts", "signal"):
        total = _number(r.get("value"), "value")
        if total < 0 or (mode == "counts" and not total.is_integer()):
            raise ValueError("raw counts are nonnegative integers, signals nonnegative")
    else:
        raise ValueError("kind is counts, signal or spectrum")
    t = r.get("seconds")
    flux = r.get("flux")
    for j in (t, flux):
        if j is not None and _number(j, "exposure or mean I0") <= 0:
            raise ValueError("positive seconds and mean flux required")
    if flux is not None and (t is None or mode != "counts"):
        raise ValueError("only raw counts with exposure can use mean flux")
    weight = (t or 1.0) * (flux or 1.0) if mode == "counts" else 1.0
    if not math.isfinite(weight) or weight <= 0 or not math.isfinite(total / weight):
        raise ValueError("invalid normalization")
    return dict(
        theta=a,
        kind=mode,
        amount=total,
        seconds=t,
        flux=flux,
        weight=weight,
        level=total / weight,
        x=x,
        y=y,
    )


def _compare(a, b, matched):
    if a["kind"] != b["kind"]:
        return None
    if a["kind"] == "counts":
        if (a["seconds"] is None) != (b["seconds"] is None) or (a["flux"] is None) != (
            b["flux"] is None
        ):
            return None
        if a["seconds"] is None and not matched:
            return None
    elif not matched:
        return None
    overlap = shift = None
    if a["kind"] == "spectrum":
        if len(a["x"]) != len(b["x"]) or np.max(abs(a["x"] - b["x"])) > 1.0e-6:
            return None
        overlap = float(
            np.minimum(
                a["y"] / max(a["amount"], 1.0e-200), b["y"] / max(b["amount"], 1.0e-200)
            ).sum()
        )
        if min(a["amount"], b["amount"]) > 0:
            # Signed center of mass change in samples. It is not an energy-zero estimate.
            shift = float(
                np.arange(len(a["x"])) @ (b["y"] / b["amount"] - a["y"] / a["amount"])
            )
    ratio = min(a["level"], b["level"]) / max(a["level"], b["level"], 1.0e-200)
    return ratio, overlap, shift


def advise_angle(doc):
    """Return exactly one next step. Count precision refers only to the gross ROI."""
    if not isinstance(doc, dict) or not isinstance(doc.get("events"), list):
        raise ValueError("expected events list")
    matched = doc.get("matched", False)
    if not isinstance(matched, bool) or not isinstance(doc.get("plan_deg", []), list):
        raise ValueError("matched must be boolean and plan_deg a list")
    plan = [_number(v, "plan") for v in doc.get("plan_deg", [])]
    if len(plan) != len(set(plan)):
        raise ValueError("one unique target per plan entry")
    events = [_read(r) for r in doc["events"]]
    history = {}
    accepted = {}
    check = None

    def step(action, theta=None, why="", **kw):
        return dict(
            action=action, theta_deg=theta, reason=why, spatially_verified=False, **kw
        )

    out = step("measure", plan[0] if plan else None, "first_planned_angle")
    for e in events:
        t = e["theta"]
        if check is not None:
            target, anchor = check
            check = None
            if t == anchor:
                result = _compare(accepted[anchor], e, matched)
                same = (
                    result is not None
                    and result[0] >= 0.75
                    and (result[1] is None or result[1] >= 0.80)
                    and (result[2] is None or abs(result[2]) <= 1.25)
                )
                if e["kind"] == "counts" and e["amount"] < 50:
                    same = False
                out = step(
                    "review",
                    target,
                    "reference_stable" if same else "reference_unresolved",
                )
                continue
        block = history.setdefault(t, [])
        block.append(e)
        if t in accepted:
            del accepted[t]
        prev = block[0]
        comp = _compare(prev, e, matched) if len(block) > 1 else None
        if len(block) > 1 and comp is None:
            out = step("check_scale", t, "incomparable")
            continue
        n = sum(x["amount"] for x in block)
        raw = e["kind"] == "counts"
        weak = (raw and n < 100) or e["amount"] <= 0
        ratio, overlap, shift = comp if comp is not None else (None, None, None)
        bad = ratio is not None and (
            ratio < 0.70
            or (overlap is not None and overlap < 0.80)
            or (shift is not None and abs(shift) > 1.25)
        )
        if len(block) > 2:
            for old in block[1:-1]:
                pair = _compare(prev, old, matched)
                if (
                    pair is None
                    or pair[0] < 0.70
                    or (pair[1] is not None and pair[1] < 0.80)
                    or (pair[2] is not None and abs(pair[2]) > 1.25)
                ):
                    bad = True
        if len(block) == 1 or weak or bad:
            if len(block) >= 3 or (len(block) == 2 and n == 0):
                if accepted:
                    anchor = next(reversed(accepted))
                    check = (t, anchor)
                    out = step("reference", anchor, "check_previous", problem_deg=t)
                else:
                    out = step("review", t, "weak_or_inconsistent")
            else:
                out = step(
                    "repeat",
                    t,
                    "weak" if weak else "inconsistent" if bad else "first_read",
                )
        else:
            accepted[t] = e
            nxt = next((p for p in plan if p not in accepted), None)
            out = step("next" if nxt is not None else "record", nxt, "repeatable")
        out.update(
            rate_ratio=ratio,
            shift_bins=shift,
            overlap=overlap,
            gross_counts=n if raw else None,
        )
    out["observations"] = len(events)
    out["repeatable_deg"] = list(accepted)
    out["position_claim"] = "unobservable"
    return out
