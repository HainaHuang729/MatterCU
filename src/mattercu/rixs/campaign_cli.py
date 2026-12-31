"""Replay one signed-count trajectory to the first pending decision."""
from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from mattercu.constants import VALID_DATA_CATEGORIES
from .adaptive import LineObservation, next_line_point
from .campaign import CampaignRule, next_campaign_action, after_campaign_pilot
from .signed_counts import fit_signed_counts
from .scan_workflow import _save


def _finite_or_none(value) -> float | None:
    v = float(value)
    return v if np.isfinite(v) else None


def add_campaign_parser(actions):
    p = actions.add_parser("campaign", help="Advise on a signed-count line from an ordered JSON log.")
    p.add_argument("input", type=Path, help="One line as documented in docs/rixs_campaign.md")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-category", choices=VALID_DATA_CATEGORIES, default="unverified_prediction")


def replay_campaign(doc):
    """Read actual cumulative counts and return one next step. Do not execute hardware actions."""
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object.")
    sites = doc.get("points")
    events = doc.get("events", [])
    if (
        not isinstance(sites, list)
        or not all(isinstance(p, dict) for p in sites)
        or not isinstance(events, list)
    ):
        raise ValueError("Supply ordered points and an event list.")
    names = [p.get("scan_id") for p in sites]
    if not all(isinstance(n, str) and n.strip() for n in names) or len(names) != len(set(names)):
        raise ValueError("Points require unique nonempty scan IDs.")
    h = np.array([float(p.get("H")) for p in sites])
    required = [i for i, p in enumerate(sites) if p.get("required", False)]
    rule = CampaignRule(**doc.get("rule", {}))
    x = np.array(doc.get("loss_mev"), float)
    cfg = dict(
        resolution_mev=float(doc.get("resolution_mev")),
        temperature_k=float(doc.get("temperature_k")),
        phonon_mev=doc.get("phonon_mev"),
        elastic_factor=float(doc.get("elastic_factor", 1.0)),
    )
    if not np.isfinite([cfg["resolution_mev"], cfg["temperature_k"], cfg["elastic_factor"]]).all():
        raise ValueError("Missing or invalid setup.")
    if (
        not 25 <= cfg["resolution_mev"] <= 100
        or not 0 <= cfg["temperature_k"] <= 400
        or not 0.85 <= cfg["elastic_factor"] <= 1.5
    ):
        raise ValueError("Unsupported configuration.")
    if cfg["phonon_mev"] is not None and not 35 <= cfg["phonon_mev"] <= 95:
        raise ValueError("Check shoulder energy.")
    if (
        x.ndim != 1
        or len(x) < 25
        or not np.isfinite(x).all()
        or x[0] > -75
        or x[0] < -225
        or x[-1] < 320
        or x[-1] > 475
        or not 1 <= x[1] - x[0] <= 17
        or not np.allclose(np.diff(x), x[1] - x[0], atol=1e-7, rtol=1e-7)
    ):
        raise ValueError("Supply calibrated uniform signed bin centers.")
    accepted = {}
    history = []
    state = None

    def finish(action, idx, why, ticks=0, **extra):
        next_step = dict(
            action=action,
            scan_id=names[idx] if idx is not None else None,
            reason=why,
            additional_seconds=int(30 * ticks),
            **extra,
        )
        return history, next_step

    for step in range(len(events) + 1):
        i, role = next_line_point(h, accepted, tolerance_mev=rule.gap_tolerance_mev, required=required)
        if i is None:
            if step != len(events):
                raise ValueError("History contains unexpected visits after completion.")
            for j, name in enumerate(names):
                if j in accepted:
                    continue
                frac = (h[j] - h[j - 1]) / (h[j + 1] - h[j - 1])
                a, b = accepted[j - 1], accepted[j + 1]
                history.append(
                    dict(
                        scan_id=name,
                        role="interpolated",
                        status="imputed",
                        seconds=0,
                        calibration="",
                        zero_mev=None,
                        peak_mev=(1 - frac) * a.peak_mev + frac * b.peak_mev,
                        peak_se_mev=None,
                        raw_peak_mev=None,
                        raw_peak_se_mev=None,
                        shape_se=None,
                        reduced_chi2=None,
                    )
                )
            return finish("done", None, role)
        if step == len(events):
            return finish("inspect", i, role)
        row = events[step]
        if not isinstance(row, dict) or row.get("scan_id") != names[i]:
            raise ValueError(f"Expected an observation for {names[i]}. Check ordering and rule.")
        act = next_campaign_action(
            h,
            accepted,
            rule=rule,
            required=required,
            state=state,
            monitor_mev=row.get("monitor_mev"),
            monitor_se_mev=row.get("monitor_se_mev"),
            reference_mev=row.get("reference_mev"),
            reference_se_mev=row.get("reference_se_mev"),
            force_reference=bool(sites[i].get("reference_required", False)),
        )
        if act.action == "reference":
            return finish("reference", i, act.calibration)
        state = act.zero
        if "pilot_counts" not in row:
            return finish("pilot", i, role, act.ticks, zero_mev=state.zero_mev)
        if row.get("pilot_seconds") != 30 * rule.pilot_ticks:
            raise ValueError("Pilot duration differs from the rule.")
        # The nominal bin centers plus a recorded detector-axis translation,
        # corrected once with the accepted standard.
        shift = float(row.get("axis_origin_mev", 0.0)) - state.zero_mev
        stop_on_invalid = doc.get("stop_on_invalid", True)
        if not isinstance(stop_on_invalid, bool):
            raise ValueError("stop_on_invalid must be a JSON boolean.")
        top, f = after_campaign_pilot(
            act,
            x,
            row["pilot_counts"],
            rule=rule,
            axis_shift_mev=shift,
            stop_on_invalid=stop_on_invalid,
            **cfg,
        )
        if top.ticks:
            if "cumulative_counts" not in row:
                return finish("top_up", i, top.reason, top.ticks, zero_mev=state.zero_mev)
            if row.get("total_seconds") != 30 * (act.ticks + top.ticks):
                raise ValueError("Expected a cumulative duration matching the requested top-up.")
            total = np.asarray(row["cumulative_counts"], float)
            if total.shape != x.shape or np.any(total < np.asarray(row["pilot_counts"], float)):
                raise ValueError("Cumulative counts must include every pilot bin.")
            origin = float(row.get("combined_origin_mev", row.get("axis_origin_mev", 0.0)))
            f = fit_signed_counts(x, total, axis_shift_mev=origin - state.zero_mev, **cfg)
        elif "cumulative_counts" in row:
            raise ValueError("Unexpected top-up for this pilot.")
        is_valid = bool(f.valid[0])
        raw_peak = _finite_or_none(f.peak_mev[0])
        raw_peak_se = _finite_or_none(f.peak_se_mev[0])
        accepted[i] = LineObservation(float(f.peak_mev[0]), f.shape[0], is_valid)
        history.append(
            dict(
                scan_id=names[i],
                role=role,
                status="candidate" if is_valid else "review",
                seconds=30 * (act.ticks + top.ticks),
                calibration=act.calibration,
                zero_mev=state.zero_mev,
                peak_mev=raw_peak if is_valid else None,
                peak_se_mev=raw_peak_se if is_valid else None,
                raw_peak_mev=raw_peak,
                raw_peak_se_mev=raw_peak_se,
                shape_se=_finite_or_none(f.shape_se[0]),
                reduced_chi2=_finite_or_none(f.reduced_chi2[0]),
            )
        )
    raise ValueError("Incomplete trajectory.")


def run_campaign(args):
    doc = json.loads(args.input.read_text(encoding="utf-8-sig"))
    visits, step = replay_campaign(doc)
    tables = {"action.csv": [step]}
    if visits:
        tables["visits.csv"] = visits
    review_ids = [v["scan_id"] for v in visits if v["status"] == "review"]
    return _save(
        args,
        tables,
        advisory=True,
        next_step=step,
        completed=sum(v["status"] != "imputed" for v in visits),
        valid_completed=sum(v["status"] == "candidate" for v in visits),
        review_count=len(review_ids),
        review_ids=review_ids,
        rule=asdict(CampaignRule(**doc.get("rule", {}))),
    )
