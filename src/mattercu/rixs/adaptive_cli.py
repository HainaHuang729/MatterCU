"""Offline command for the next paired exposure on one pre-cleared line."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from .adaptive import ExposureRule, LineObservation, next_line_point, next_look, stop_mask
from .counting import fit_count_pairs
from .joint import (
    PairCalibration,
    calibrate_pair,
    combine_references,
    fit_joint_pairs,
    pilot_target,
    pilot_review,
)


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
    from .scan_workflow import _read, _write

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
