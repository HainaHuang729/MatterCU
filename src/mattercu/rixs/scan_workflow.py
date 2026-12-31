"""Operator-facing CSV workflows for calibrated, one-dimensional magnetic RIXS data."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES


def _read(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(required) <= set(names):
            raise ValueError(f"Expected unique columns including {', '.join(required)}.")
        rows = list(reader)
    if not rows or any(
        None in row or not (row.get("scan_id") or "").strip() or any(v is None for v in row.values())
        for row in rows
    ):
        raise ValueError("Need nonempty scan IDs and well-formed CSV rows.")
    return rows


def _write(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(args, outputs, **summary):
    meta = {k: v for k, v in vars(args).items() if k not in ("input", "out", "references", "anchor_spectra")}
    if getattr(args, "anchor_spectra", None):
        meta["anchor_name"] = args.anchor_spectra.name
        meta["anchor_sha256"] = hashlib.sha256(args.anchor_spectra.read_bytes()).hexdigest()
    if getattr(args, "references", None):
        meta["reference_name"] = args.references.name
        meta["reference_sha256"] = hashlib.sha256(args.references.read_bytes()).hexdigest()
    meta.update(
        summary,
        input_name=args.input.name,
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    preview = json.dumps(
        {"format": "mattercu.scan.v1", "meta": meta, "tables": outputs},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    paths = [args.out / name for name in [*outputs, "run.json", "review.json"]]
    if any(path.exists() for path in paths):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")
    for name, rows in outputs.items():
        if rows:
            _write(args.out / name, rows)
    with (args.out / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, allow_nan=False, indent=2)
    with (args.out / "review.json").open("x", encoding="utf-8") as stream:
        stream.write(preview)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _positive(x, field):
    if not np.isfinite(x).all() or np.any(np.asarray(x) <= 0):
        raise ValueError(f"{field} must be finite and positive.")
    return x


def _load_scans(path, *, references=None, max_gap_s=None, film=False, factors=None):
    from .reference_series import at_time, trace_hash
    from .calibration import film_transmission

    fields = [
        "scan_id",
        "sample",
        "H",
        "K",
        "L",
        "temperature_k",
        "resolution_mev",
        "polarization",
    ]
    from mattercu.inference.magnon_fit import MagnonScan

    added = []
    if references is not None:
        added.extend(["calibration_id", "time_s"])
    if film:
        added.extend(["alpha_deg", "two_theta_deg", "thickness_nm", "mu_in_nm_inv"])
    required = [*fields, "loss_mev", "intensity", *added]
    if film:
        required.append("mu_out_nm_inv")
    groups = {}
    for row in _read(path, required):
        groups.setdefault(row["scan_id"], []).append(row)
    for name, rows in groups.items():

        def col(key):
            return np.array([float(row[key]) for row in rows])

        first = rows[0]
        if references is not None and "zero_offset_mev" in first:
            raise ValueError("Use reference spectra or a supplied zero_offset_mev, never both.")
        if film and "transmission" in first:
            raise ValueError("Use film attenuation or supplied transmission, never both.")
        meta = {key: first[key] for key in [*fields, *added]}
        for key in [
            "two_theta_deg",
            "alpha_deg",
            "incident_ev",
            "zero_offset_mev",
            "series_id",
        ]:
            if key in first:
                meta[key] = first[key]
        if any(not val.strip() or any(row[key] != val for row in rows) for key, val in meta.items()):
            raise ValueError(f"{name}: missing or changing scan metadata. Use unique scan IDs.")
        signature = trace_hash(col("loss_mev"), col("intensity"))
        if references is not None:
            if signature in references[1]:
                raise ValueError(f"{name}: sample trace is identical to a calibration standard.")
            meta.update(
                at_time(
                    references[0],
                    meta["calibration_id"],
                    float(meta["time_s"]),
                    float(meta["resolution_mev"]),
                    max_gap_s=max_gap_s,
                )
            )
        offset = float(meta.get("zero_offset_mev", 0))
        loss = col("loss_mev") - offset
        if not np.isfinite(loss).all() or np.any(np.diff(loss) <= 0):
            raise ValueError(f"{name}: provide a strictly increasing, finite calibrated energy grid.")
        correction = np.ones(len(rows))
        for key in ("monitor", "transmission"):
            if key in first:
                values = _positive(col(key), key)
                if key == "transmission" and np.any(values > 1):
                    raise ValueError("Use transmission in (0,1].")
                correction *= values
        if film:
            if float(meta["thickness_nm"]) <= 0:
                raise ValueError("Film thickness must be positive.")
            attenuation = film_transmission(
                float(meta["thickness_nm"]),
                float(meta["mu_in_nm_inv"]),
                col("mu_out_nm_inv"),
                float(meta["alpha_deg"]),
                float(meta["two_theta_deg"]),
            )
            correction *= attenuation
            meta.update(
                film_factor_min=float(attenuation.min()),
                film_factor_max=float(attenuation.max()),
            )
            if factors is not None:
                factors[name] = attenuation
        _positive(correction, "combined intensity factor")
        sigma = col("sigma") / correction if "sigma" in first else None
        continuum = col("continuum") / correction if "continuum" in first else None
        q = tuple(float(meta[v]) for v in ("H", "K", "L"))
        if not np.isfinite(q).all() or not np.isfinite(col("intensity")).all():
            raise ValueError(f"{name}: nonfinite HKL or intensity.")
        resolution = float(meta["resolution_mev"])
        temperature = float(meta["temperature_k"])
        _positive(resolution, "resolution_mev")
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Nonnegative finite temperature required.")
        if sigma is not None:
            _positive(sigma, "sigma")
        meta.update(
            monitor_corrected="monitor" in first,
            transmission_corrected="transmission" in first,
        )
        yield (
            meta,
            MagnonScan(
                q,
                loss,
                col("intensity") / correction,
                resolution,
                temperature,
                sigma=sigma,
                continuum=continuum,
            ),
            signature,
        )


def _estimate(s, args):
    from mattercu.inference.magnon_fit import fit_magnon_spectra
    from mattercu.rixs.secno_closure import compute_dynamical_magnetic_rixs

    fit = fit_magnon_spectra(
        [s],
        model="free",
        initial=args.initial_mev,
        gamma_mev=args.gamma_mev,
        omega_bounds_mev=args.omega_bounds,
        gamma_bounds_mev=args.gamma_bounds,
        background_order=args.background_order,
        elastic_hwhm_mev=None if args.subtracted else 0.0,
    )
    w, g, area = fit.omega0_mev[0], fit.gamma_mev[0], fit.magnetic_area[0]
    x = s.loss_mev
    grid = np.linspace(x[0], x[-1], min(8193, max(129, int(np.ceil(np.ptp(x) / 0.25)) + 1)))
    line = compute_dynamical_magnetic_rixs(
        grid / 1000,
        w,
        g,
        temperature_k=s.temperature_k,
        instrument_fwhm_ev=s.resolution_fwhm_mev / 1000,
    )["convolved_intensity"]
    pk = int(np.argmax(line))
    issues = list(fit.issues)
    if pk in (0, len(line) - 1):
        issues.append("truncated_peak")
    errors = np.sqrt(fit.line_covariance.diagonal())
    if not np.isfinite(errors).all():
        issues.append("uncertainty_unavailable")
    elif area <= 0 or np.any(errors > args.max_relative_error * np.array([w, g, area])):
        issues.append("weak_constraint")
    if s.sigma is not None and fit.rss / fit.dof > args.max_reduced_chi2:
        issues.append("large_residual")
    parts = fit.spectra[0]

    def value(x):
        return float(x) if np.isfinite(x) else ""

    mag_peak = value(grid[pk]) if np.max(parts.magnetic) > 0 else ""
    rms = np.sqrt(np.mean(parts.residual**2))
    result = dict(
        peak_mev=mag_peak,
        omega0_mev=w,
        gamma_mev=g,
        area=area,
        omega0_se=value(errors[0]),
        gamma_se=value(errors[1]),
        area_se=value(errors[2]),
        cov_omega_gamma=value(fit.line_covariance[0, 1]),
        cov_omega_area=value(fit.line_covariance[0, 2]),
        cov_gamma_area=value(fit.line_covariance[1, 2]),
        rms=rms,
        reduced_chi2=fit.rss / fit.dof if s.sigma is not None else "",
        bins=len(x),
        min_mev=x[0],
        max_mev=x[-1],
    )
    return result, issues, parts


def _fit(args):
    if args.subtracted and args.background_order != -1:
        raise ValueError("Subtracted data require --background-order -1.")
    _positive(
        [args.max_relative_error, args.max_peak_shift_mev, args.max_reduced_chi2],
        "QC thresholds",
    )
    for start, bounds in (
        (args.initial_mev, args.omega_bounds),
        (args.gamma_mev, args.gamma_bounds),
    ):
        _positive([start, *bounds], "fit bounds and initial parameters")
        if not bounds[0] <= start <= bounds[1] or bounds[0] == bounds[1]:
            raise ValueError("Provide increasing bounds containing the initial values.")
    if args.compare_phonon_mev is not None:
        _positive(args.compare_phonon_mev, "phonon energy")
    if args.max_reference_gap_s is not None and args.references is None:
        raise ValueError("--max-reference-gap-s requires --references.")
    references = None
    if args.references is not None:
        from .reference_series import prepare_references

        references = prepare_references(
            _read(
                args.references,
                [
                    "scan_id",
                    "calibration_id",
                    "time_s",
                    "resolution_mev",
                    "loss_mev",
                    "intensity",
                ],
            )
        )
    factors = {}
    scans = list(
        _load_scans(
            args.input,
            references=references,
            max_gap_s=args.max_reference_gap_s,
            film=args.film_attenuation,
            factors=factors,
        )
    )
    from .scan_anchors import interpolate_scan_anchors, suggest_scan_anchors

    guidance = {}
    additional = {}
    if args.suggest_anchors is not None:
        additional["suggested_anchors.csv"] = suggest_scan_anchors(scans, args.suggest_anchors)
    if args.anchor_spectra is not None:
        rows = _read(args.anchor_spectra, ["scan_id", "loss_mev", "magnetic"])
        checks, shapes = interpolate_scan_anchors(scans, rows)
        if not shapes:
            raise ValueError("No measured scan bracketed by compatible references.")
        additional["anchor_check.csv"] = checks
        additional["anchor_shapes.csv"] = shapes
        guidance = {v["scan_id"]: v for v in checks}
    duplicates = {}
    for meta, _, key in scans:
        duplicates.setdefault(key, []).append(meta["scan_id"])
    fits, curves = [], []
    for meta, s, trace_key in scans:
        base, issues, parts = _estimate(s, args)
        alt = {}
        if args.compare_phonon_mev is not None:
            trial = replace(s, phonon_mev=args.compare_phonon_mev)
            secondary, warnings, extra = _estimate(trial, args)
            alt.update(
                alt_peak_mev=secondary["peak_mev"],
                alt_omega0_mev=secondary["omega0_mev"],
                alt_gamma_mev=secondary["gamma_mev"],
                alt_area=secondary["area"],
                alt_rms=secondary["rms"],
                alt_issues=" | ".join(warnings),
            )
            if base["peak_mev"] == "" or secondary["peak_mev"] == "":
                issues.append("unresolved_model")
            elif abs(base["peak_mev"] - secondary["peak_mev"]) > args.max_peak_shift_mev:
                issues.append("peak_model_sensitive")
            for key in ("omega0_mev", "gamma_mev", "area"):
                if abs(base[key] - secondary[key]) > args.max_relative_error * base[key]:
                    issues.append("model_sensitive_" + key)
        if meta.get("reference_drift_flag", False):
            issues.append("nonlinear_reference_drift")
        if guidance:
            item = guidance[meta["scan_id"]]
            peak = item["anchor_peak_mev"]
            delta = float(base["peak_mev"] - peak) if peak != "" and base["peak_mev"] != "" else ""
            meta.update(
                anchor_role=item["role"],
                anchor_peak_mev=peak,
                peak_minus_anchor_mev=delta,
            )
            if delta != "" and abs(delta) > args.max_peak_shift_mev:
                issues.append("anchor_disagreement")
        copied = [other for other in duplicates[trace_key] if other != meta["scan_id"]]
        if copied:
            issues.append("identical_input")
        coverage = ""
        if not args.subtracted and s.loss_mev[0] > -s.resolution_fwhm_mev / 2:
            coverage = "limited_energy_gain_side"
        status = "quarantine" if copied else "review" if issues else "provisional" if coverage else "ok"
        fits.append(
            dict(
                **meta,
                **base,
                **alt,
                status=status,
                issues=" | ".join(issues),
                same_trace_as=" | ".join(copied),
                coverage=coverage,
            )
        )
        for i, x in enumerate(s.loss_mev):
            curve = dict(
                scan_id=meta["scan_id"],
                loss_mev=x,
                intensity=s.intensity[i],
                magnetic=parts.magnetic[i],
                elastic=parts.elastic[i],
                background=parts.background[i],
                continuum=parts.continuum[i] if parts.continuum is not None else 0.0,
                residual=parts.residual[i],
            )
            if alt:
                curve.update(
                    alt_magnetic=extra.magnetic[i],
                    alt_phonon=extra.phonon[i],
                    alt_residual=extra.residual[i],
                )
            if factors:
                curve.update(film_transmission=float(factors[meta["scan_id"]][i]))
            curves.append(curve)
    if guidance:
        queue = []
        for row in fits:
            row["anchor_rank"] = ""
            if row["anchor_role"] == "predicted":
                queue.append(row)
        # Unresolved magnetic peaks first, then the largest discrepancies.
        queue.sort(
            key=lambda r: -abs(r["peak_minus_anchor_mev"]) if r["peak_minus_anchor_mev"] != "" else -np.inf
        )
        for rank, row in enumerate(queue, 1):
            row["anchor_rank"] = rank
        fields = [
            "anchor_rank",
            "scan_id",
            "sample",
            "H",
            "K",
            "L",
            "peak_mev",
            "anchor_peak_mev",
            "peak_minus_anchor_mev",
            "status",
            "issues",
        ]
        additional["review_queue.csv"] = [{k: r[k] for k in fields} for r in queue]
    output = {"fits.csv": fits, "components.csv": curves, **additional}
    if references is not None:
        output["reference_fits.csv"] = [asdict(ref) for ref in references[0]]
    return _save(
        args,
        output,
        scans=len(fits),
        bins=len(curves),
        review=sum(v["status"] == "review" for v in fits),
        quarantine=sum(v["status"] == "quarantine" for v in fits),
        limited_energy_gain_side=sum(bool(v["coverage"]) for v in fits),
        monitor_corrected=fits[0]["monitor_corrected"],
        transmission_corrected=fits[0]["transmission_corrected"],
        damping_term="-2i gamma omega",
        area_definition="convolved magnetic integral over observed window",
    )


def _plan(args):
    from mattercu.rixs.scan_design import ScanCandidate, plan_rixs_scans, scan_geometry

    rows = _read(args.input, ["scan_id", "H", "K", "two_theta_deg"])
    if len({r["scan_id"] for r in rows}) != len(rows):
        raise ValueError("Candidate scan IDs must be unique.")
    if not 0 <= args.min_grazing_deg < 90:
        raise ValueError("Minimum grazing angle must be in [0,90).")
    _positive(
        [args.a_ang, args.c_ang, args.energy_ev, args.length_hk, args.length_l],
        "cell constants, energy and lengths",
    )
    if (
        args.energy_ev <= 1
        or not np.isfinite([args.budget, args.change_cost]).all()
        or min(args.budget, args.change_cost) < 0
    ):
        raise ValueError("Require energy >1 eV and finite nonnegative costs.")
    for key in ["sample", "temperature_k", "polarization"]:
        if len({r.get(key) for r in rows}) > 1:
            raise ValueError(f"Use a separate candidate set per {key}.")
    candidates = []
    table = {}
    for r in rows:
        name = r["scan_id"]
        h, k, tt = [float(r[key]) for key in ("H", "K", "two_theta_deg")]
        if not np.isfinite([h, k, tt]).all() or not 0 < tt <= 180:
            raise ValueError(f"{name}: invalid HK or scattering angle.")
        info = dict(
            scan_id=name,
            H=h,
            K=k,
            two_theta_deg=tt,
            abs_L="",
            alpha_deg="",
            exit_deg="",
            setup=r.get("setup", str(tt)),
            base_cost=float(r.get("cost", 1)),
            noise=float(r.get("noise", 0.2)),
            weight=float(r.get("weight", 1)),
            phi_deg="",
            grazing_deg="",
            status="",
            reason="",
        )
        table[name] = info
        try:
            g = scan_geometry(
                h,
                k,
                a_ang=args.a_ang,
                c_ang=args.c_ang,
                energy_ev=args.energy_ev,
                two_theta_deg=tt,
                grazing_exit=not args.grazing_in,
            )
        except ValueError as exc:
            info.update(status="excluded", reason=str(exc))
            continue
        info.update(
            abs_L=g.abs_l_rlu,
            alpha_deg=g.geometry.theta_deg,
            exit_deg=tt - g.geometry.theta_deg,
            phi_deg=g.geometry.phi_deg,
            grazing_deg=g.grazing_deg,
        )
        if g.grazing_deg < args.min_grazing_deg:
            info.update(status="excluded", reason="grazing margin")
            continue
        candidates.append(
            ScanCandidate(
                name,
                h,
                k,
                g.abs_l_rlu,
                float(r.get("cost", 1)),
                float(r.get("noise", 0.2)),
                float(r.get("weight", 1)),
                r.get("setup", str(tt)),
            )
        )
        info.update(status="completed" if name in args.completed else "available")
    if not candidates:
        if args.completed or args.required:
            raise ValueError("No completed ID is accessible under these settings.")
        return _save(
            args,
            {"geometry.csv": list(table.values())},
            planned=0,
            spent=0,
            excluded=len(rows),
        )
    order = plan_rixs_scans(
        candidates,
        args.budget,
        completed=args.completed,
        required=args.required,
        strategy=args.strategy,
        change_cost=args.change_cost,
        length_hk=args.length_hk,
        length_l=args.length_l,
    )
    plan = []
    for i, step in enumerate(order, 1):
        info = table[step.scan_id]
        info["status"] = "required" if step.scan_id in args.required else "planned"
        plan.append({"step": i, **info, **asdict(step)})
    return _save(
        args,
        {"geometry.csv": list(table.values()), "plan.csv": plan},
        planned=len(order),
        spent=order[-1].cumulative if order else 0.0,
        excluded=len(rows) - len(candidates),
    )


def add_scan_parser(sub):
    parser = sub.add_parser(
        "rixs-scan",
        help="Plan accessible momenta or inspect calibrated magnetic spectra offline.",
    )
    from .adaptive_cli import add_next_parser
    from .audit_cli import add_audit_parser
    from .campaign_cli import add_campaign_parser
    from .fast_planner import add_fast_plan_parser
    from .live_cli import add_live_parsers
    from .screen_cli import add_screen_parser
    from .field_cli import add_field_parsers
    from .positioning_cli import add_locate_parser
    from .unpaired_cli import add_unpaired_parsers

    actions = parser.add_subparsers(dest="action", required=True)
    add_screen_parser(actions)
    add_next_parser(actions)
    add_audit_parser(actions)
    add_campaign_parser(actions)
    add_fast_plan_parser(actions)
    add_live_parsers(actions)
    add_locate_parser(actions)
    add_field_parsers(actions)
    add_unpaired_parsers(actions)
    fit = actions.add_parser(
        "fit",
        help="Fit independent scans with a magnetic oscillator, elastic line and background.",
    )
    plan = actions.add_parser(
        "plan",
        help="Choose a budgeted set of coplanar HK scans for one sample and polarization.",
    )
    for p in (fit, plan):
        p.add_argument("input", type=Path, help="CSV table in docs/rixs_scan.md format")
        p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
        p.add_argument(
            "--data-category",
            choices=VALID_DATA_CATEGORIES,
            default="unverified_prediction",
        )
    fit.add_argument(
        "--suggest-anchors",
        type=int,
        metavar="N",
        help="List up to N spectra per scan line for independent refinement",
    )
    fit.add_argument(
        "--anchor-spectra",
        type=Path,
        help="Vetted magnetic component CSV for checking bracketed scans",
    )
    fit.add_argument(
        "--references",
        type=Path,
        help="Independent elastic standards CSV for bracketed energy-zero registration",
    )
    fit.add_argument(
        "--max-reference-gap-s",
        type=float,
        help="Reject longer gaps between calibration standards",
    )
    fit.add_argument(
        "--film-attenuation",
        action="store_true",
        help="Correct a homogeneous slab using measured mu and geometry",
    )
    fit.add_argument("--initial-mev", type=float, default=105.0)
    fit.add_argument(
        "--gamma-mev",
        type=float,
        default=85.0,
        help="Initial coefficient of -2i gamma omega",
    )
    fit.add_argument("--omega-bounds", type=float, nargs=2, default=[20.0, 320.0])
    fit.add_argument("--gamma-bounds", type=float, nargs=2, default=[8.0, 260.0])
    fit.add_argument("--background-order", type=int, choices=(-1, 0, 1, 2), default=1)
    fit.add_argument(
        "--subtracted",
        action="store_true",
        help="Disable elastic line. Also pass --background-order -1",
    )
    fit.add_argument(
        "--compare-phonon-mev",
        type=float,
        help="Also fit one nonnegative resolution-limited phonon",
    )
    fit.add_argument("--max-peak-shift-mev", type=float, default=5.0)
    fit.add_argument("--max-relative-error", type=float, default=0.30)
    fit.add_argument("--max-reduced-chi2", type=float, default=2.0)
    plan.add_argument("--a-ang", type=float, required=True)
    plan.add_argument("--c-ang", type=float, required=True)
    plan.add_argument("--energy-ev", type=float, required=True)
    plan.add_argument("--min-grazing-deg", type=float, default=10.0)
    plan.add_argument("--grazing-in", action="store_true", help="Default is grazing exit")
    plan.add_argument(
        "--budget",
        type=float,
        required=True,
        help="Additional budget in the same units as CSV cost",
    )
    plan.add_argument("--change-cost", type=float, default=0.0)
    plan.add_argument(
        "--strategy",
        choices=("variance", "uniform"),
        default="variance",
        help="Use uniform for equal-cost (H,0) and (H,H) lines",
    )
    plan.add_argument(
        "--required",
        nargs="*",
        default=[],
        help="Charge these reference IDs first, in order",
    )
    plan.add_argument(
        "--completed",
        nargs="*",
        default=[],
        help="IDs already measured, last ID sets current setup",
    )
    plan.add_argument("--length-hk", type=float, default=0.12)
    plan.add_argument("--length-l", type=float, default=0.30)


def run_scan(args):
    try:
        if args.action == "screen":
            from .screen_cli import run_screen

            return run_screen(args)
        if args.action in ("guide", "stripe"):
            from .field_cli import run_guide, run_stripe

            return run_guide(args) if args.action == "guide" else run_stripe(args)
        if args.action == "locate":
            from .positioning_cli import run_locate

            return run_locate(args)
        if args.action == "audit":
            from .audit_cli import run_audit

            return run_audit(args)
        if args.action == "fast-plan":
            from .fast_planner import run_fast_plan

            return run_fast_plan(args)
        if args.action in ("xas-qc", "emap", "live"):
            from .live_cli import run_emap, run_live, run_xas_qc

            if args.action == "xas-qc":
                return run_xas_qc(args)
            if args.action == "emap":
                return run_emap(args)
            return run_live(args)
        if args.action == "campaign":
            from .campaign_cli import run_campaign

            return run_campaign(args)
        if args.action in ("invert", "drift"):
            from .unpaired_cli import run_invert, run_drift

            return run_invert(args) if args.action == "invert" else run_drift(args)
        if args.action == "next":
            from .adaptive_cli import run_next

            return run_next(args)
        return _fit(args) if args.action == "fit" else _plan(args)
    except (OSError, ValueError, RuntimeError, TypeError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"rixs-scan {args.action}: {exc}") from exc
