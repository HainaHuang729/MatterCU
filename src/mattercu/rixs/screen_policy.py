"""Human-in-loop single step. The only spatial output is an explicit non-verification."""
from __future__ import annotations
import math
import numpy as np


def policy(
    plan=(), *, reorder=False, calibrated=False, tunable=False, goal=26000, cap=360
):
    if not isinstance(plan, (list, tuple)) or any(
        isinstance(v, bool)
        or not isinstance(v, (float, int))
        or not math.isfinite(v)
        or abs(v) > 360
        for v in plan
    ):
        raise ValueError("计划必须由有限的样品角组成。")
    if (
        len(set(plan)) != len(plan)
        or len(plan) > 300
        or any(b - a < 0.101 for a, b in zip(sorted(plan), sorted(plan)[1:]))
    ):
        raise ValueError("计划角度重复或相距太近。")
    if (
        not all(isinstance(flag, bool) for flag in (reorder, calibrated, tunable))
        or not isinstance(goal, int)
        or not 100 <= goal <= 10**8
        or not isinstance(cap, int)
        or not 120 <= cap <= 3600
    ):
        raise ValueError("检查计数阈值与曝光上限。")
    return dict(
        plan=list(plan),
        reorder=reorder,
        calibrated=calibrated,
        tunable=tunable,
        goal=goal,
        cap=cap,
    )


def choose_next(plan, done, current):
    """All points remain mandatory. Score span coverage and local gross contrast against travel."""
    left = [p for p in plan if p not in done]
    if not left or not done:
        return left[0] if left else None
    span = max(plan) - min(plan) or 1.0

    def score(p):
        near = sorted(done, key=lambda v: abs(v - p))
        novelty = abs(near[0] - p) / span
        edge = 0.0
        if len(near) > 1:
            a, b = (done[k] for k in near[:2])
            if a and b:
                edge = min(1.0, abs(math.log(a / b)))
        return (1 + 2 * novelty + 0.35 * edge) / (20 + abs(p - current) * 0.5)

    return max(left, key=score)


def topup(n, seconds, frame_seconds, reads, cfg):
    """Return additional seconds, or zero. Fixed mode always requests one equal frame."""
    remaining = cfg["cap"] - seconds
    if remaining <= 0:
        return 0
    if reads >= 8:
        return 0
    if reads >= 2 and (
        (cfg["calibrated"] and n >= cfg["goal"])
        or (not cfg["calibrated"] and n >= 100)
        or (not cfg["calibrated"] and reads >= 4)
    ):
        return 0
    if not (cfg["calibrated"] and cfg["tunable"]):
        return frame_seconds if frame_seconds <= remaining else 0
    if reads >= 2:
        return 0
    more = seconds * (cfg["goal"] / max(n, 1) - 1.0)
    return min(remaining, max(60, 30 * math.ceil(more / 30)))


def _step(action, why, target=None, seconds=None, **details):
    return dict(
        action=action,
        reason=why,
        target=target,
        seconds=seconds,
        spatially_verified=False,
        precision_verified=False,
        **details,
    )


def _rate(event):
    f = event["fields"]
    if event["kind"] != "raw":
        return None
    return f["counts"] / (f["seconds"] * f.get("mean_i0", 1.0))


def _agreement(a, b):
    """Compare display shape only on the common visible interval. No energy-zero fit."""
    x = a.get("trace")
    y = b.get("trace")
    if a["kind"] == "raw" and min(a["fields"]["counts"], b["fields"]["counts"]) < 400:
        return None
    if x is None or y is None or x["unit"] != y["unit"]:
        return None
    lo = max(x["x"][0], y["x"][0])
    hi = min(x["x"][-1], y["x"][-1])
    if hi - lo < 0.82 * max(x["x"][-1] - x["x"][0], y["x"][-1] - y["x"][0]):
        return None
    grid = np.linspace(lo, hi, 128)

    def norm(v):
        p = np.interp(grid, v["x"], v["y"])
        # Coarse integration reduces noise from digitisation and weak-shot bins.
        p = np.maximum(0.0, p).reshape(16, 8).sum(1)
        return p / max(1.0e-12, p.sum())

    return float(np.minimum(norm(x), norm(y)).sum())


def _delta(a, b):
    fa, fb = a["fields"], b["fields"]
    ratio = z = None
    overlap = _agreement(a, b)
    if a["kind"] == "raw":
        ta, tb = (
            fa["seconds"] * fa.get("mean_i0", 1.0),
            fb["seconds"] * fb.get("mean_i0", 1.0),
        )
        n, m = fa["counts"], fb["counts"]
        # Conditional on the pooled count under a common rate, N_a is Binomial.
        p = ta / (ta + tb)
        z = abs(n - (m + n) * p) / max(math.sqrt((m + n) * p * (1 - p)), 1e-12)
        ratio = min(n / ta, m / tb) / max(n / ta, m / tb, 1e-30)
    xyz = None
    if a["theta"] == b["theta"] and all(k in fa and k in fb for k in "xyz"):
        xyz = 1000 * math.sqrt(sum((fa[k] - fb[k]) ** 2 for k in "xyz"))
    change = bool(
        (z is not None and z >= 4 and ratio < 0.77)
        or (overlap is not None and overlap < 0.84)
        or (xyz is not None and xyz >= 20)
    )
    return dict(change=change, ratio=ratio, z=z, overlap=overlap, readback_um=xyz)


def _compatible(a, b):
    if a["kind"] != b["kind"]:
        return False
    fa, fb = a["fields"], b["fields"]
    for k, tol in [
        ("tth", 0.05),
        ("energy_ev", 0.05),
        ("temp_k", 2.0),
        ("offset", 0.05),
    ]:
        if (k in fa) != (k in fb) or (k in fa and abs(fa[k] - fb[k]) > tol):
            return False
    if any(fa.get(k) != fb.get(k) for k in ("pol", "window")) or ("mean_i0" in fa) != (
        "mean_i0" in fb
    ):
        return False
    return a["kind"] == "raw" or _agreement(a, b) is not None


def advise_screens(events, config=None):
    """Replay a single sample, line, ROI and instrument configuration in capture order."""
    cfg = policy(**(config or {}))
    plan = cfg["plan"]
    done = {}
    seen = set()
    store = {}
    trouble = None
    prior = None
    anchor = None
    out = _step("first", "start", plan[0] if plan else None)
    for i, e in enumerate(events):
        f = e["fields"]
        t = e["theta"]
        if not e["usable"] or e["flags"]:
            why = next(
                (
                    v
                    for v in ["angle_mismatch", "no_th", "acquiring", "unsafe_frame"]
                    if v in e["flags"]
                ),
                None,
            )
            return _step(
                "wait" if why == "acquiring" else "recapture",
                why or (e["flags"] or ["no_data"])[0],
                None,
                accepted=i,
            )
        if (
            not math.isfinite(t)
            or abs(t) > 360
            or not math.isfinite(f["th"])
            or abs(t - f["th"]) > 0.0500001
        ):
            return _step("recapture", "angle_mismatch", accepted=i)
        if plan and t not in plan:
            return _step("check", "off_plan", accepted=i)
        if e["sha"] in seen or (prior and f["frame"] <= prior["fields"]["frame"]):
            return _step("recapture", "stale", accepted=i)
        if (
            not f["complete"]
            or f["running"]
            or not f["independent"]
            or e["kind"] not in ("raw", "curve")
        ):
            return _step("recapture", "no_mode", accepted=i)
        if e["kind"] == "raw":
            if (
                not isinstance(f.get("counts"), int)
                or isinstance(f.get("counts"), bool)
                or f["counts"] < 0
                or not 0 < f["seconds"] < 1e6
                or not 1e-30 < f.get("mean_i0", 1) < 1e30
            ):
                return _step("recapture", "ambiguous_units", accepted=i)
        if prior and not _compatible(events[0], e):
            return _step("check", "settings", accepted=i)
        if cfg["calibrated"] and (
            e["kind"] != "raw" or not f.get("window") or not f.get("mean_i0")
        ):
            return _step("check", "not_calibrated", accepted=i)
        if trouble and t != trouble["expect"]:
            return _step("check", "wrong_reference", trouble["expect"], accepted=i)
        seen.add(e["sha"])
        prior = e

        def finish(reason, metrics=None):
            nonlocal anchor
            done[t] = _rate(e)
            anchor = e
            nxt = (
                choose_next(plan, done, t)
                if cfg["reorder"]
                else next((p for p in plan if p not in done), None)
            )
            return _step(
                "next" if nxt is not None else "record",
                reason,
                nxt,
                (
                    90
                    if nxt is not None and cfg["calibrated"] and cfg["tunable"]
                    else None
                ),
                metrics=metrics,
            )

        if trouble:
            old = trouble["target"]
            if trouble["stage"] == "anchor":
                cmp = _delta(anchor, e)
                if cmp["change"] or (e["kind"] == "raw" and f["counts"] < 100):
                    return _step(
                        "review", "reference_changed", metrics=cmp, accepted=i + 1
                    )
                trouble.update(stage="target", expect=old["theta"])
                out = _step(
                    "return",
                    "reference_ok",
                    old["theta"],
                    90 if cfg["calibrated"] and cfg["tunable"] else None,
                    metrics=cmp,
                )
                continue
            cmp = _delta(old, e)
            summary = trouble
            trouble = None
            if (cmp["readback_um"] or 0) >= 20:
                return _step("review", "readback_changed", metrics=cmp, accepted=i + 1)
            if (
                cmp["change"]
                or summary["unstable"]
                or (e["kind"] == "raw" and f["counts"] < 100)
            ):
                return _step("review", "local_unstable", metrics=cmp, accepted=i + 1)
            delta = _delta(anchor, e)
            shape = delta["overlap"] is not None and delta["overlap"] < 0.84
            if not shape and e.get("site_checked") is not True:
                return _step(
                    "review", "scale_confounded", metrics=delta, accepted=i + 1
                )
            out = finish("shape_repeats" if shape else "site_checked", delta)
            continue
        rows = store.setdefault(t, [])
        rows.append(e)
        raw = e["kind"] == "raw"
        total = sum(z["fields"]["counts"] for z in rows) if raw else None
        seconds = sum(z["fields"]["seconds"] for z in rows) if raw else None
        cmp = _delta(rows[0], e) if len(rows) > 1 else None
        if cmp and (cmp["readback_um"] or 0) >= 20:
            return _step("review", "readback_changed", metrics=cmp, accepted=i + 1)
        unstable = bool(cmp and cmp["change"]) or (len(rows) > 1 and total == 0)
        if not unstable:
            if raw:
                more = topup(total, seconds, f["seconds"], len(rows), cfg)
            else:
                more = int(len(rows) == 1)
            if more:
                out = _step(
                    "repeat",
                    "first_read" if len(rows) == 1 else "weak",
                    t,
                    more if (raw and cfg["calibrated"] and cfg["tunable"]) else None,
                    total=total,
                    metrics=cmp,
                )
                continue
            if len(rows) < 2 or (raw and total < 100):
                return _step("review", "limit", metrics=cmp, accepted=i + 1)
        contrast = None if anchor is None or anchor["theta"] == t else _delta(anchor, e)
        alert = contrast and (
            (
                contrast["z"] is not None
                and contrast["z"] >= 4
                and contrast["ratio"] < 0.45
                and _rate(e) < _rate(anchor)
            )
            or (contrast["overlap"] is not None and contrast["overlap"] < 0.84)
        )
        if unstable or alert:
            if anchor is None or anchor["theta"] == t:
                return _step("review", "no_anchor", metrics=cmp, accepted=i + 1)
            trouble = dict(
                target=e, expect=anchor["theta"], stage="anchor", unstable=unstable
            )
            out = _step(
                "reference",
                "same_angle_change" if unstable else "contrast",
                anchor["theta"],
                90 if cfg["calibrated"] and cfg["tunable"] else None,
                metrics=cmp if unstable else contrast,
            )
            continue
        fluxed = bool(
            raw
            and "mean_i0" in f
            and abs(math.log(f["mean_i0"] / rows[0]["fields"]["mean_i0"])) > 0.2
        )
        out = finish("flux_corrected" if fluxed else "repeatable", cmp)
        out.update(
            total=total,
            goal_met=bool(raw and cfg["calibrated"] and total >= cfg["goal"]),
        )
    out.update(accepted=len(events), finished=list(done))
    return out
