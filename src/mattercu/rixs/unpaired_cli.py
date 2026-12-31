"""Advisory no-control RIXS inversion and pointwise elastic-zero log."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from .drift import DriftConfig, monitor_zero
from .unpaired import invert_unpaired_line
from .scan_workflow import _load_scans, _save


def add_unpaired_parsers(actions):
    inv = actions.add_parser("invert", help="Compare nuisance models on unsubtracted RIXS lines.")
    monitor = actions.add_parser(
        "drift", help="Review pre-exposure elastic-zero readings in acquisition order."
    )
    for p in (inv, monitor):
        p.add_argument("input", type=Path, help="CSV as in docs/rixs_unpaired.md")
        p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
        p.add_argument("--data-category", choices=VALID_DATA_CATEGORIES, default="unverified_prediction")
    inv.add_argument("--model", choices=("linear", "quadratic", "extended", "balanced"), default="linear")
    inv.add_argument(
        "--phonon-mev", type=float, help="Fixed extra shoulder in the extended or balanced model"
    )
    inv.add_argument(
        "--check-phonon-mev",
        nargs="+",
        type=float,
        default=[],
        help="Additional centers in meV for model sensitivity only",
    )
    inv.add_argument("--max-peak-shift-mev", type=float, default=5.0)
    monitor.add_argument(
        "--max-interval", type=int, default=5, help="Maximum exposures per standard, default 5"
    )
    monitor.add_argument("--jump", type=float, default=DriftConfig.jump)
    monitor.add_argument("--cumulative", type=float, default=DriftConfig.cumulative)


def _key(meta):
    h, k = float(meta["H"]), float(meta["K"])
    if abs(k) < 1.0e-7:
        direction = "H0"
    elif abs(k - h) < 1.0e-7:
        direction = "HH"
    else:
        raise ValueError("Expected an (H,0) or (H,H) line.")
    return direction, tuple(
        meta.get(s, "")
        for s in (
            "sample",
            "series_id",
            "temperature_k",
            "resolution_mev",
            "polarization",
            "incident_ev",
            "two_theta_deg",
        )
    )


def run_invert(args):
    lines = defaultdict(list)
    seen = set()
    if not np.isfinite(args.max_peak_shift_mev) or args.max_peak_shift_mev < 0:
        raise ValueError("Need a finite nonnegative sensitivity threshold.")
    for m, s, trace in _load_scans(args.input):
        if trace in seen:
            raise ValueError("Repeated input spectrum. Do not pool duplicates.")
        seen.add(trace)
        if s.sigma is not None or s.continuum is not None:
            raise ValueError(
                "This estimator takes unweighted total spectra without supplied continua or sigmas."
            )
        lines[_key(m)].append((m, s))
    summary = []
    curves = []
    checks = []
    for (direction, _), rows in lines.items():
        rows.sort(key=lambda r: float(r[0]["H"]))
        coord = [float(m["H"]) for m, _ in rows]

        def evaluate(model, ph=None):
            if model in ("balanced", "positive_only", "no_gain"):
                from .balance import invert_balanced_line

                axes = [s.loss_mev for _, s in rows]
                if any(sum(x < 0) < 4 or x[0] > -55 for x in axes):
                    raise ValueError("Balanced CLI requires measured gain bins through at least -55 meV.")
                masks = [x >= 0 if model == "positive_only" else np.ones(x.size, bool) for x in axes]
                return invert_balanced_line(
                    coord,
                    [x[k] for x, k in zip(axes, masks)],
                    [s.intensity[k] for (_, s), k in zip(rows, masks)],
                    predict_at=axes,
                    resolution_mev=rows[0][1].resolution_fwhm_mev,
                    temperature_k=rows[0][1].temperature_k,
                    phonon_mev=ph,
                    mode="no_gain" if model == "no_gain" else "balance",
                )
            return invert_unpaired_line(
                coord,
                [s.loss_mev for m, s in rows],
                [s.intensity for m, s in rows],
                resolution_mev=rows[0][1].resolution_fwhm_mev,
                temperature_k=rows[0][1].temperature_k,
                order=1 if model == "linear" else 2,
                extended=model == "extended",
                phonon_mev=ph,
            )

        primary = evaluate(args.model, args.phonon_mev)
        alt = "quadratic" if args.model == "linear" else "linear"
        if args.model == "balanced":
            others = {
                (method, args.phonon_mev): evaluate(method, args.phonon_mev)
                for method in ("positive_only", "no_gain")
            }
        else:
            others = {(alt, None): evaluate(alt)}
        check = "balanced" if args.model == "balanced" else "extended"
        if args.phonon_mev is not None:
            others[check, None] = evaluate(check)
        for center in dict.fromkeys(args.check_phonon_mev):
            if center != args.phonon_mev:
                others[check, center] = evaluate(check, center)
        for i, ((meta, scan), fit) in enumerate(zip(rows, primary)):
            key = meta["scan_id"]
            issues = list(fit.issues)
            shifts = []
            for (model, ph), test in others.items():
                other = test[i]
                delta = abs(fit.peak_mev - other.peak_mev)
                shifts.append(delta)
                if other.status == "unresolved":
                    issues.append("alternative_unresolved")
                if delta > args.max_peak_shift_mev:
                    issues.append(
                        "gain_sensitive"
                        if model == "positive_only"
                        else "balance_sensitive"
                        if model == "no_gain"
                        else "phonon_sensitive"
                        if ph is not None or (args.phonon_mev and model in ("extended", "balanced"))
                        else "background_sensitive"
                    )
                checks.append(
                    dict(
                        scan_id=key,
                        model=model,
                        phonon_mev=ph,
                        trial_peak_mev=other.peak_mev,
                        abs_shift_mev=delta,
                        status=other.status,
                        flags="|".join(other.issues),
                    )
                )
            state = "unresolved" if fit.status == "unresolved" else "review" if issues else "candidate"
            total = fit.total
            delta = scan.intensity - total
            summary.append(
                dict(
                    **meta,
                    direction=direction,
                    status=state,
                    flags="|".join(dict.fromkeys(issues)),
                    peak_mev=None if state == "unresolved" else fit.peak_mev,
                    trial_peak_mev=fit.peak_mev,
                    pole_mev=fit.pole_mev,
                    gamma_mev=fit.gamma_mev,
                    spread_mev=fit.spread_mev,
                    support=fit.support,
                    max_shift_mev=max(shifts),
                    total_nrmse=float(np.sqrt(np.mean(delta**2)) / scan.intensity.max()),
                )
            )
            for j, x in enumerate(scan.loss_mev):
                curves.append(
                    dict(
                        scan_id=key,
                        loss_mev=x,
                        observed=scan.intensity[j],
                        total=total[j],
                        magnetic=fit.magnetic[j],
                        elastic=fit.elastic[j],
                        continuum=fit.background[j],
                        phonon=fit.phonon[j],
                        residual=delta[j],
                    )
                )
    return _save(
        args,
        {"fits.csv": summary, "components.csv": curves, "sensitivity.csv": checks},
        lines=len(lines),
        scans=len(summary),
        review=sum(r["status"] == "review" for r in summary),
        unresolved=sum(r["status"] == "unresolved" for r in summary),
        advisory=True,
    )


def run_drift(args):
    if args.max_interval < 1:
        raise ValueError("Use a positive maximum interval.")
    cfg = DriftConfig(jump=args.jump, cumulative=args.cumulative, max_interval=args.max_interval)
    records = []
    prior = None
    state = None
    names = set()
    fields = ["series_id", "scan_id", "monitor_mev", "monitor_se_mev", "reference_mev", "reference_se_mev"]
    with args.input.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if (
            not rows.fieldnames
            or not set(fields) <= set(rows.fieldnames)
            or len(set(rows.fieldnames)) != len(rows.fieldnames)
        ):
            raise ValueError("Expected unique headers including " + ", ".join(fields))
        for row in rows:
            if None in row or any(row[k] is None for k in fields):
                raise ValueError("Malformed monitoring log.")
            name = row["scan_id"].strip()
            group = row["series_id"].strip()
            if not group or not name or name in names:
                raise ValueError("Need a series and unique scan IDs.")
            names.add(name)
            if group != prior:
                state = None
                prior = group

            def number(key):
                return float(row[key]) if row[key].strip() else None

            decision = monitor_zero(
                state,
                number("monitor_mev"),
                number("monitor_se_mev"),
                reference_mev=number("reference_mev"),
                reference_se_mev=number("reference_se_mev"),
                config=cfg,
            )
            state = decision.state
            records.append(
                dict(
                    series_id=group,
                    scan_id=name,
                    action=decision.action,
                    reason=decision.reason,
                    z=decision.z,
                    zero_offset_mev=None if state is None else state.zero_mev,
                    reference_se_mev=None if state is None else state.se_mev,
                    age=None if state is None else state.age,
                )
            )
            if state is None:
                break
    if not records:
        raise ValueError("Need at least one monitor row.")
    return _save(
        args,
        {"decisions.csv": records},
        processed=len(records),
        advisory=True,
        refreshed=sum(r["action"] == "refresh" for r in records),
        pending=records[-1]["scan_id"] if state is None else None,
    )
