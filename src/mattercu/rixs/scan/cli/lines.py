"""Line-based RIXS CLI subcommands: ``next``, ``invert``, ``drift``, and ``campaign``."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from .._io import _load_scans, _read, _save, _write
from ..adaptive import ExposureRule, LineObservation, next_line_point, next_look, stop_mask
from ..campaign import CampaignRule, after_campaign_pilot, next_campaign_action
from ..counting import fit_count_pairs
from ..drift import DriftConfig, monitor_zero
from ..joint import (
    PairCalibration,
    calibrate_pair,
    combine_references,
    fit_joint_pairs,
    pilot_review,
    pilot_target,
)
from ..signed_counts import fit_signed_counts
from ..unpaired import invert_unpaired_line

__all__ = [
    "add_campaign_parser",
    "add_next_parser",
    "add_unpaired_parsers",
    "replay_campaign",
    "run_campaign",
    "run_drift",
    "run_invert",
    "run_next",
]


# ---------------------------------------------------------------------------
# Adaptive paired-exposure subcommand (`next`)
# ---------------------------------------------------------------------------


def add_next_parser(actions):
    p = actions.add_parser("next", help="Advise one matched-control exposure or move offline")
    p.add_argument("input", type=Path, help="One pre-cleared sorted line of candidate scans")
    p.add_argument("--frames", type=Path, help="Incremental counts at each completed paired read")
    p.add_argument("--out", type=Path, required=True, help="New decision directory")
    p.add_argument(
        "--mode",
        choices=["fixed", "batch", "each", "pilot"],
        default="batch",
        help="Fixed integration, forecast next read, inspect every pair or use a calibrated pilot",
    )
    p.add_argument("--fixed-pairs", type=int, help="Number of pair units per point in fixed mode")
    p.add_argument("--max-pairs", type=int, default=12)
    p.add_argument(
        "--pair-live-s", type=float, default=60.0, help="Combined live seconds of two equal frames"
    )
    p.add_argument("--target-se-mev", type=float, default=4.0)
    p.add_argument("--target-shape-se", type=float, help="Default 0.007 times the peak target in meV")
    p.add_argument("--line-tolerance-mev", type=float, help="Opt in to gap checks and possible omissions")
    p.add_argument("--standards", type=Path, help="Independent paired pre-exposure elastic count CSV")
    p.add_argument("--joint", action="store_true", help="Require a standard pair before each point")
    p.add_argument(
        "--free-ratio", action="store_true", help="Fit the background ratio without intensity transfer"
    )
    p.add_argument(
        "--refresh", action="store_true", help="Request an independent standard before every read block"
    )
    p.add_argument("--pilot-pairs", type=int, help="First integration in pilot mode")
    p.add_argument("--allocation", type=float, help="Pilot allocation in units per meV of one-unit noise")
    p.add_argument("--required", nargs="*", default=[], help="IDs never eligible for omission")


def _line(rows):
    names = [r["scan_id"] for r in rows]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Use a single line of at least two distinct candidates.")
    for key in (
        "sample",
        "series_id",
        "resolution_mev",
        "temperature_k",
        "polarization",
        "two_theta_deg",
        "incident_ev",
    ):
        settings = {str(r.get(key, "absent")).strip() for r in rows}
        if len(settings) != 1 or "" in settings:
            raise ValueError(f"Use one acquisition setting per line. Check {key}.")
    h, k, ell = np.array([[float(r[key]) for key in ("H", "K", "L")] for r in rows]).T
    if (
        not np.isfinite([h, k, ell]).all()
        or h[0] < 0
        or np.any(np.diff(h) <= 0)
        or not (np.allclose(k, 0) or np.allclose(k, h))
    ):
        raise ValueError("Expected sorted (H,0) or (H,H) coordinates on one fixed trajectory.")
    res, temp = float(rows[0]["resolution_mev"]), float(rows[0]["temperature_k"])
    if not (25 <= res <= 100 and 0 <= temp <= 400):
        raise ValueError("Check resolution and temperature against the supported counting grid.")
    return names, h, res, temp


def _history(records, names, cap):
    data = defaultdict(dict)
    for row in records:
        key = row["scan_id"]
        n = int(row["pair"])
        if key not in names or not 1 <= n <= cap:
            raise ValueError("Each frame must belong to a candidate and lie within the exposure cap.")
        seq = data[key]
        if seq and n < max(seq):
            raise ValueError("Pairs must be strictly chronological within a scan.")
        seq.setdefault(n, []).append([float(row[k]) for k in ("loss_mev", "counts", "control_counts")])
    return data


def _read_standards(rows, names, res, cap):
    series = defaultdict(dict)
    for row in rows:
        name = row["scan_id"]
        start = int(row.get("first_pair", 1))
        if name not in names or not 1 <= start <= cap:
            raise ValueError("Unknown reference point or exposure index.")
        series[name].setdefault(start, []).append(
            [float(row[k]) for k in ("loss_mev", "counts", "control_counts")]
        )
    refs = {}
    for name, records in series.items():
        if 1 not in records:
            raise ValueError("Use an initial elastic standard at first_pair=1.")
        refs[name] = {}
        for start, arr in records.items():
            x, a, b = np.asarray(arr).T
            refs[name][start] = calibrate_pair(x, a, b, resolution_mev=res)
    return refs


def _prefix_standards(name, indices, refs, refresh):
    starts = [1, *[int(i) + 1 for i in indices[:-1]]]
    if not refs or 1 not in refs:
        raise ValueError(f"{name}: missing pre-exposure elastic standard.")
    if refresh and not set(starts) <= set(refs):
        raise ValueError("Missing requested independent block standard.")
    if any(i <= indices[-1] and i not in starts for i in refs):
        raise ValueError("A new standard must precede a read block.")
    history = []
    for idx in indices:
        valid = sorted(i for i in refs if i <= idx)
        widths = np.diff([*valid, int(idx) + 1])
        history.append(combine_references([refs[j] for j in valid], widths))
    return PairCalibration(*[np.concatenate(t) for t in zip(*(vars(z).values() for z in history))])


def _inspect(name, seq, args, rule, res, temp, refs=None):
    x = None
    frames = []
    for rows in seq.values():
        grid, y, b = np.array(rows).T
        if x is not None and not np.array_equal(grid, x):
            raise ValueError(f"{name}: repeated reads require identical calibrated energy bins.")
        x = grid
        frames.append([y, b])
    f = np.array(frames)
    if not np.isfinite(f).all() or np.any(f < 0) or np.any(f != np.floor(f)):
        raise ValueError("Provide nonnegative integer increments, not pre-subtracted spectra.")
    a, b = np.cumsum(f, axis=0).transpose(1, 0, 2)
    if args.joint:
        cal = _prefix_standards(name, np.array(list(seq)), refs, args.refresh)
        fit = fit_joint_pairs(
            x, a, b, cal, resolution_mev=res, temperature_k=temp, free_ratio=args.free_ratio
        )
    else:
        fit = fit_count_pairs(x, a, b, resolution_mev=res, temperature_k=temp)
    z = fit.shape(res, temp, np.arange(0.0, 421.0, 5.0))
    indices = np.array(list(seq))
    count = int(indices[-1])
    change = np.r_[0.0, np.sqrt(np.mean(np.diff(z, axis=0) ** 2, axis=1))]
    mask = stop_mask(fit.peak_mev, fit.peak_se_mev, fit.shape_se, fit.valid, change, rule)
    confirmed = bool(mask[-1] and indices[-1] - indices[-2] == 1)
    target = count
    if args.mode == "fixed":
        if count > args.fixed_pairs:
            raise ValueError("Measured duration exceeds the specified fixed schedule.")
        target = args.fixed_pairs
    elif args.mode == "pilot":
        if indices[0] != args.pilot_pairs or len(seq) > 2:
            raise ValueError("Expected one pilot read followed by at most one final integration.")
        target = int(
            pilot_target(
                args.pilot_pairs,
                fit.peak_se_mev[0],
                fit.shape_se[0],
                fit.calibration_se_mev[0],
                fit.calibration_shape_se[0],
                fit.valid[0],
                allocation=args.allocation,
                max_pairs=rule.max_pairs,
            )
        )
        if len(seq) > 1 and count != target:
            raise ValueError("Actual second integration disagrees with the pilot plan.")
        confirmed = count == target and not bool(
            pilot_review(
                fit.peak_mev[-1],
                fit.peak_se_mev[-1],
                fit.shape_se[-1],
                fit.valid[-1],
                fit.peak_mev[0],
                fit.peak_se_mev[0],
                fit.valid[0],
            )
        )
    elif not confirmed:
        if args.mode == "batch":
            target = int(next_look(count, fit.peak_se_mev[-1], fit.shape_se[-1], fit.valid[-1], rule))
        else:
            target = min(rule.max_pairs, count + 1)
    state = (
        "continue"
        if target > count
        else "review"
        if not fit.valid[-1] or (args.mode != "fixed" and not confirmed)
        else "fixed_complete"
        if args.mode == "fixed"
        else "confirmed"
    )
    last = LineObservation(float(fit.peak_mev[-1]), z[-1], bool(fit.valid[-1]))
    info = dict(
        scan_id=name,
        state=state,
        through_pair=count,
        read_pairs=len(seq),
        valid=last.valid,
        peak_mev=last.peak_mev if last.valid else "",
        peak_se_mev=float(fit.peak_se_mev[-1]) if last.valid else "",
        shape_se=float(fit.shape_se[-1]) if last.valid else "",
        reduced_chi2=float(fit.reduced_chi2[-1]),
    )
    if args.joint:
        info.update(
            zero_mev=float(cal.zero_mev[-1]),
            control_zero_mev=float(cal.control_zero_mev[-1]),
            zero_se_mev=float(cal.zero_se_mev[-1]),
            control_zero_se_mev=float(cal.control_zero_se_mev[-1]),
            reference_ratio=float(cal.ratio[-1]),
            fitted_ratio=float(fit.ratio[-1]),
            ratio_se=float(fit.ratio_se[-1]) if last.valid else "",
            gain_pull=float(fit.gain_pull[-1]) if not args.free_ratio else "",
            calibration_se_mev=float(fit.calibration_se_mev[-1]) if last.valid else "",
            calibration_shape_se=float(fit.calibration_shape_se[-1]) if last.valid else "",
        )
    if args.mode == "pilot" and state == "confirmed":
        info["state"] = "pilot_complete"
    return last, info, target


def run_next(args):
    args.joint = bool(args.joint or args.standards or args.mode == "pilot" or args.refresh or args.free_ratio)
    if args.mode == "pilot":
        if (
            args.pilot_pairs is None
            or not 1 <= args.pilot_pairs < args.max_pairs
            or args.allocation is None
            or not np.isfinite(args.allocation)
            or args.allocation <= 0
        ):
            raise ValueError("Pilot mode needs --pilot-pairs below the cap and a positive --allocation.")
        if args.line_tolerance_mev is not None:
            raise ValueError("Pilot mode uses all planned positions. Omit the line tolerance.")
    elif args.pilot_pairs is not None or args.allocation is not None:
        raise ValueError("Pilot settings require --mode pilot.")

    if args.mode == "fixed":
        if args.fixed_pairs is None or not 1 <= args.fixed_pairs <= args.max_pairs:
            raise ValueError("Specify --fixed-pairs between one and the cap.")
    elif args.fixed_pairs is not None:
        raise ValueError("--fixed-pairs requires --mode fixed.")
    if not np.isfinite(args.pair_live_s) or args.pair_live_s <= 0:
        raise ValueError("Pair live duration must be positive.")
    shape = args.target_shape_se if args.target_shape_se is not None else 0.007 * args.target_se_mev
    rule = ExposureRule(args.target_se_mev, shape, max_pairs=args.max_pairs)
    candidates = _read(
        args.input, ["scan_id", "H", "K", "L", "sample", "series_id", "resolution_mev", "temperature_k"]
    )
    names, h, res, temp = _line(candidates)
    if not set(args.required) <= set(names):
        raise ValueError("Unknown required ID.")
    required = [names.index(k) for k in args.required]
    observed = {}
    records = []
    pending = []
    omitted = []
    frames = (
        _read(args.frames, ["scan_id", "pair", "loss_mev", "counts", "control_counts"]) if args.frames else []
    )
    histories = _history(frames, names, rule.max_pairs)
    refs = _read_standards(
        _read(args.standards, ["scan_id", "loss_mev", "counts", "control_counts"]) if args.standards else [],
        names,
        res,
        rule.max_pairs,
    )
    for name, seq in histories.items():
        r, info, target = _inspect(name, seq, args, rule, res, temp, refs.get(name))
        i = names.index(name)
        records.append(info)
        if target > info["through_pair"]:
            pending.append((i, info["through_pair"], target))
        else:
            observed[i] = r
    if len(pending) > 1:
        raise ValueError("Finish one in-progress point before starting a second.")
    index, reason = next_line_point(h, observed, tolerance_mev=args.line_tolerance_mev, required=required)
    start = 0
    target = args.fixed_pairs if args.mode == "fixed" else args.pilot_pairs if args.mode == "pilot" else 1
    if pending:
        index, start, target = pending[0]
        reason = "continue_current"
    if index is None:
        target = 0
        for j in sorted(set(range(len(names))) - set(observed)):
            if j == 0 or j + 1 == len(names) or j - 1 not in observed or j + 1 not in observed:
                raise ValueError("Unbracketed missing position.")
            f = (h[j] - h[j - 1]) / (h[j + 1] - h[j - 1])
            peak = (1 - f) * observed[j - 1].peak_mev + f * observed[j + 1].peak_mev
            omitted.append(
                dict(
                    scan_id=names[j],
                    left=names[j - 1],
                    right=names[j + 1],
                    interpolated_peak_mev=float(peak),
                    source="interpolation",
                )
            )
    review = [r["scan_id"] for r in records if r["state"] == "review"]
    action = "expose" if index is not None else "review" if review else "complete"
    if args.joint and index is not None:
        current = refs.get(names[index], {})
        if not current or (args.refresh and start + 1 not in current):
            action = "reference"
            reason = "pre_block_standard"
            target = start
    out = dict(
        format="mattercu.next.v1",
        action=action,
        reason=reason,
        scan_id=names[index] if index is not None else None,
        additional_pairs=target - start,
        through_pair=target,
        live_seconds_each_channel=(target - start) * args.pair_live_s / 2,
        mode=args.mode,
        reference_before_pair=start + 1 if action == "reference" else None,
        standard_pairs_supplied=sum(len(v) for v in refs.values()),
        review=review,
        interpolated=[r["scan_id"] for r in omitted],
        measured_live_s=sum(r["through_pair"] for r in records) * args.pair_live_s,
        settings={k: v for k, v in vars(args).items() if k not in ("input", "out", "frames", "standards")},
        files={
            kind: dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for kind, p in (
                ("candidates", args.input),
                ("frames", args.frames),
                ("standards", args.standards),
            )
            if p
        },
    )
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / n).exists() for n in ("decision.json", "measurements.csv", "interpolated.csv")):
        raise ValueError("Choose a fresh decision directory.")
    body = json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2)
    if records:
        _write(args.out / "measurements.csv", records)
    if omitted:
        _write(args.out / "interpolated.csv", omitted)
    with (args.out / "decision.json").open("x", encoding="utf-8") as stream:
        stream.write(body)
    print(body)
    return 0


# ---------------------------------------------------------------------------
# Unpaired inversion and zero-drift monitoring (`invert`, `drift`)
# ---------------------------------------------------------------------------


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
                from ..balance import invert_balanced_line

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


# ---------------------------------------------------------------------------
# Signed-count campaign replay (`campaign`)
# ---------------------------------------------------------------------------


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
