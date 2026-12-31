"""CLI subcommands for ``mattercu rixs-scan audit`` and ``mattercu rixs-scan fast-plan``."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from mattercu.constants import VALID_DATA_CATEGORIES
from .._io import json_safe as _json_safe, write_csv_rows as _write_csv
from ..audit import VALID_AUDIT_MODELS, audit_magnon_dataset
from ..audit_report import render_audit_html
from ..fast_planner import build_fast_schedule, get_beamline_preset, load_fast_scan_candidates

__all__ = [
    "add_audit_parser",
    "add_fast_plan_parser",
    "render_audit_html",
    "run_audit",
    "run_fast_plan",
]

_SCHEDULE_FIELDS = [
    "step",
    "scan_id",
    "H",
    "K",
    "L",
    "two_theta_deg",
    "polarization",
    "grazing_mode",
    "alpha_deg",
    "beta_deg",
    "min_surface_angle_deg",
    "momentum_azimuth_deg",
    "internal_geometry_phi_deg",
    "azimuth_phi_deg",
    "exposure_min",
    "theta_align_min",
    "arm_move_min",
    "pol_switch_min",
    "step_total_min",
    "cumulative_min",
    "priority",
    "required",
    "warnings",
    "notes",
]

_REJECTED_FIELDS = [
    "scan_id",
    "H",
    "K",
    "L",
    "two_theta_deg",
    "polarization",
    "grazing_mode",
    "alpha_deg",
    "beta_deg",
    "min_surface_angle_deg",
    "momentum_azimuth_deg",
    "internal_geometry_phi_deg",
    "azimuth_phi_deg",
    "kinematically_reachable",
    "exposure_min",
    "priority",
    "required",
    "rejection_reason",
    "warnings",
]


def add_audit_parser(actions) -> Any:
    """Register the ``audit`` subcommand on ``mattercu rixs-scan``."""
    p = actions.add_parser(
        "audit",
        help="Audit magnetic RIXS conclusions for duplicates, degeneracies, assumption flips, and next scans.",
    )
    p.add_argument("input", type=Path, help="Input RIXS CSV/TSV file (MatterCU, SECNO benchmark, or brixs export)")
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    p.add_argument("--model", choices=VALID_AUDIT_MODELS, default="j1j2", help="Spin-wave hypothesis family")
    p.add_argument("--zc", type=float, default=1.18, help="Quantum renormalization factor Zc (S=1/2)")
    p.add_argument("--temperature-k", type=float, default=30.0, help="Fallback temperature in K")
    p.add_argument("--resolution-mev", type=float, default=67.0, help="Fallback Gaussian FWHM in meV")
    p.add_argument("--incident-ev", type=float, default=847.5, help="Incident photon energy in eV")
    p.add_argument("--two-theta-deg", type=float, default=150.0, help="Nominal scattering angle 2theta in deg")
    p.add_argument("--polarization", type=str, default="pi", help="Fallback incident polarization")
    p.add_argument("--a-ang", type=float, default=3.86, help="In-plane tetragonal lattice constant a (Angstrom)")
    p.add_argument("--c-ang", type=float, default=3.27, help="Out-of-plane tetragonal lattice constant c (Angstrom)")
    p.add_argument("--min-grazing-deg", type=float, default=10.0, help="Minimum safe grazing angle (deg)")
    p.add_argument(
        "--two-theta-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN_DEG", "MAX_DEG"),
        help="Reachable spectrometer 2theta range (deg); defaults to [17, min(163, two_theta_deg)]",
    )
    p.add_argument("--grazing-in", action="store_true", help="Use grazing-incidence instead of grazing-exit")
    sub_grp = p.add_mutually_exclusive_group()
    sub_grp.add_argument("--subtracted", action="store_true", help="Force elastic/background-subtracted mode")
    sub_grp.add_argument("--unsubtracted", action="store_true", help="Force raw unsubtracted mode (elastic + bg)")
    p.add_argument("--keep-duplicates", action="store_true", help="Keep duplicate spectra instead of quarantining")
    p.add_argument(
        "--init-mode",
        choices=("baseline", "heuristic", "safe_heuristic"),
        default="baseline",
        help="Add pruned explicit-feature heuristic seed to multi-start basin search when set to heuristic or safe_heuristic.",
    )
    p.add_argument("--profile-points", type=int, default=15, help="Number of fixed-parameter profile points")
    p.add_argument("--top-k", type=int, default=8, help="Number of recommended next measurements")
    p.add_argument(
        "--data-category",
        choices=VALID_DATA_CATEGORIES,
        default="unverified_prediction",
    )
    return p


def run_audit(args) -> int:
    """Execute ``mattercu rixs-scan audit`` and write structured JSON, CSVs, and offline HTML."""
    out_dir: Path = Path(args.out)
    input_path: Path = Path(args.input)

    target_files = [
        out_dir / "audit_summary.json",
        out_dir / "assumptions.csv",
        out_dir / "profile.csv",
        out_dir / "recommendations.csv",
        out_dir / "audit_report.html",
    ]
    if any(p.exists() for p in target_files):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")

    subtracted: bool | None = None
    if getattr(args, "subtracted", False):
        subtracted = True
    elif getattr(args, "unsubtracted", False):
        subtracted = False

    tth_nom = float(args.two_theta_deg)
    if not (math.isfinite(tth_nom) and 0.0 < tth_nom <= 180.0):
        raise ValueError("two_theta_deg must be finite and in (0, 180].")
    if args.two_theta_range is None:
        tth_hi_cap = min(163.0, tth_nom)
        eff_two_theta_range = (min(17.0, tth_hi_cap), tth_hi_cap)
    else:
        eff_two_theta_range = (float(args.two_theta_range[0]), float(args.two_theta_range[1]))

    result = audit_magnon_dataset(
        input_path,
        model=args.model,
        zc=args.zc,
        subtracted=subtracted,
        incident_ev=args.incident_ev,
        two_theta_deg=tth_nom,
        a_ang=args.a_ang,
        c_ang=args.c_ang,
        min_grazing_deg=args.min_grazing_deg,
        two_theta_range=eff_two_theta_range,
        grazing_exit=not getattr(args, "grazing_in", False),
        profile_points=args.profile_points,
        top_k=args.top_k,
        deduplicate=not getattr(args, "keep_duplicates", False),
        default_temperature_k=args.temperature_k,
        default_resolution_mev=args.resolution_mev,
        default_polarization=getattr(args, "polarization", "pi"),
        use_heuristic_init=getattr(args, "init_mode", "baseline") != "baseline",
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    payload = result.to_dict()
    payload["format"] = "mattercu.rixs_audit.v1"
    payload["data_category"] = getattr(args, "data_category", "unverified_prediction")
    payload["input_name"] = input_path.name
    payload["input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()

    with (out_dir / "audit_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(_json_safe(payload), stream, ensure_ascii=False, allow_nan=False, indent=2)

    assumption_cols = [
        "assumption",
        "status",
        "damping",
        "background_order",
        "energy_shift_mev",
        "n_scans",
        "j1_mev",
        "j2_mev",
        "jperp_mev",
        "delta_mev",
        "gamma_mev",
        "rss",
        "dof",
        "reduced_chi2",
        "rms_residual",
        "normalized_l2",
        "note",
    ]
    _write_csv(
        out_dir / "assumptions.csv",
        [_json_safe(asdict(r)) for r in result.assumptions],
        fieldnames=assumption_cols,
    )

    profile_cols = [
        "scan_param",
        "scan_value_mev",
        "j1_mev",
        "j2_mev",
        "jperp_mev",
        "delta_mev",
        "gamma_mev",
        "rss",
        "delta_rss",
        "rel_rss_increase",
        "delta_chi2",
        "within_equivalence_band",
        "converged",
    ]
    _write_csv(
        out_dir / "profile.csv",
        [_json_safe(asdict(p)) for p in result.profile],
        fieldnames=profile_cols,
    )

    rec_cols = [
        "rank",
        "scan_id",
        "H",
        "K",
        "L",
        "two_theta_deg",
        "grazing_mode",
        "polarization",
        "exposure_min",
        "info_gain",
        "required",
        "alpha_deg",
        "grazing_out_deg",
        "grazing_in_deg",
        "phi_deg",
        "pred_a_mev",
        "pred_b_mev",
        "separation_mev",
        "cost",
        "score_mev_per_cost",
        "label_a",
        "label_b",
        "rationale",
    ]
    grazing_mode_str = "out" if result.kinematics.get("grazing_exit", True) else "in"
    raw_pol = str(result.kinematics.get("polarization") or getattr(args, "polarization", "pi") or "pi").strip()
    pol_key = raw_pol.lower()
    pol_map = {
        "pi": "pi",
        "lh": "pi",
        "sigma": "sigma",
        "lv": "sigma",
        "cl": "CL",
        "circular_left": "CL",
        "cr": "CR",
        "circular_right": "CR",
    }
    rec_pol = pol_map.get(pol_key, "pi")
    rec_rows = []
    for rec in result.recommendations:
        rec_rows.append(
            _json_safe(
                {
                    "rank": rec.rank,
                    "scan_id": f"rec_{rec.rank:02d}",
                    "H": rec.h,
                    "K": rec.k,
                    "L": rec.l_rlu,
                    "two_theta_deg": rec.two_theta_deg,
                    "grazing_mode": grazing_mode_str,
                    "polarization": rec_pol,
                    "exposure_min": 20.0,
                    "info_gain": round(rec.score_mev_per_cost, 6),
                    "required": False,
                    "alpha_deg": rec.alpha_deg,
                    "grazing_out_deg": rec.grazing_out_deg,
                    "grazing_in_deg": rec.grazing_in_deg,
                    "phi_deg": rec.phi_deg,
                    "pred_a_mev": rec.pred_a_mev,
                    "pred_b_mev": rec.pred_b_mev,
                    "separation_mev": rec.separation_mev,
                    "cost": rec.cost,
                    "score_mev_per_cost": rec.score_mev_per_cost,
                    "label_a": rec.label_a,
                    "label_b": rec.label_b,
                    "rationale": rec.rationale,
                }
            )
        )
    _write_csv(out_dir / "recommendations.csv", rec_rows, fieldnames=rec_cols)

    html_text = render_audit_html(result, input_name=input_path.name)
    with (out_dir / "audit_report.html").open("x", encoding="utf-8") as stream:
        stream.write(html_text)

    compact = _json_safe(
        {
            "verdict": result.verdict,
            "verdict_flags": result.verdict_flags,
            "model": result.model,
            "clean_scans": result.hygiene.clean_scan_count,
            "dropped_duplicates": result.hygiene.dropped_duplicate_ids,
            "baseline_params": result.baseline_fit.params,
            "profile_band_kind": result.profile_band_kind,
            "profile_band_mev": list(result.profile_band_mev),
            "null_model_supported": result.null_model_supported,
            "sign_flip_detected": result.sign_flip_detected,
            "degeneracy_detected": result.degeneracy_detected,
            "top_recommendation": (
                {
                    "scan_id": "rec_01",
                    "H": result.recommendations[0].h,
                    "K": result.recommendations[0].k,
                    "L": result.recommendations[0].l_rlu,
                    "two_theta_deg": result.recommendations[0].two_theta_deg,
                    "alpha_deg": result.recommendations[0].alpha_deg,
                    "grazing_out_deg": result.recommendations[0].grazing_out_deg,
                    "separation_mev": result.recommendations[0].separation_mev,
                }
                if result.recommendations
                else None
            ),
            "runtime_s": round(result.runtime_s, 3),
        }
    )
    print(json.dumps(compact, ensure_ascii=False, allow_nan=False))
    return 0


def add_fast_plan_parser(actions: Any) -> Any:
    """Register the ``fast-plan`` subcommand on an argparse subparsers object."""
    p = actions.add_parser(
        "fast-plan",
        help="Build a beamline-aware, strictly arm-batched RIXS scan schedule under a realistic time budget.",
    )
    p.add_argument("input", type=Path, help="Candidate scan CSV (scan_id, H, K, optional two_theta_deg, polarization, ...)")
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    p.add_argument(
        "--beamline",
        default="TPS_41A",
        help="Beamline hardware preset (TPS_41A, DIAMOND_I21, ESRF_ID32)",
    )
    p.add_argument("--a-ang", type=float, default=3.86, help="In-plane tetragonal lattice parameter a (Angstrom)")
    p.add_argument("--c-ang", type=float, default=3.27, help="Out-of-plane tetragonal lattice parameter c (Angstrom)")
    p.add_argument(
        "--incident-ev",
        "--energy-ev",
        dest="incident_ev",
        type=float,
        default=847.5,
        help="Incident photon energy in eV",
    )
    p.add_argument("--budget-hours", type=float, required=True, help="Total beamtime budget in hours")
    p.add_argument("--grazing-mode", choices=("out", "in"), default="out", help="Default grazing branch")
    p.add_argument(
        "--default-exposure-min",
        type=float,
        default=20.0,
        help="Fallback exposure time in minutes when CSV omits exposure_min",
    )
    p.add_argument(
        "--initial-setup-min",
        type=float,
        default=0.0,
        help="Initial XAS + carbon-tape setup overhead in minutes",
    )
    p.add_argument(
        "--baseline-uniform-count",
        type=int,
        default=None,
        help="Optional uniform single-2theta grid point count (0 arm moves) for scope-reduction comparison",
    )
    p.add_argument(
        "--two-theta-order",
        choices=("descending", "ascending"),
        default="descending",
        help="Monotonic spectrometer arm sweep direction",
    )
    p.add_argument("--required", nargs="*", default=[], help="Additional scan IDs to mark as required")
    p.add_argument("--allow-rejected-required", action="store_true", help="Do not error if a required scan is unsafe")
    p.add_argument("--min-grazing-deg", type=float, default=None, help="Override preset minimum grazing angle (deg)")
    p.add_argument("--two-theta-min", type=float, default=None, help="Override preset minimum 2theta (deg)")
    p.add_argument("--two-theta-max", type=float, default=None, help="Override preset maximum 2theta (deg)")
    p.add_argument("--default-two-theta-deg", type=float, default=None, help="Override preset default 2theta (deg)")
    p.add_argument("--resolution-mev", type=float, default=None, help="Override preset resolution FWHM (meV)")
    p.add_argument("--arm-move-min", type=float, default=None, help="Override preset arm_move_and_recal_min")
    p.add_argument("--per-theta-align-min", type=float, default=None, help="Override preset per_theta_align_min")
    p.add_argument("--pol-switch-min", type=float, default=None, help="Override preset pol_switch_min")
    phi_group = p.add_mutually_exclusive_group()
    phi_group.add_argument("--has-in-vacuum-phi", dest="has_in_vacuum_phi", action="store_true", default=None)
    phi_group.add_argument("--no-in-vacuum-phi", dest="has_in_vacuum_phi", action="store_false", default=None)
    p.add_argument("--data-category", choices=VALID_DATA_CATEGORIES, default="unverified_prediction")
    return p


def run_fast_plan(args: Any) -> int:
    """Execute ``mattercu rixs-scan fast-plan`` and write ``schedule.csv``, ``rejected.csv``, and ``schedule_summary.json``."""
    base_preset = get_beamline_preset(args.beamline)
    overrides: dict[str, Any] = {}
    if getattr(args, "two_theta_min", None) is not None or getattr(args, "two_theta_max", None) is not None:
        lo = base_preset.two_theta_range_deg[0] if args.two_theta_min is None else float(args.two_theta_min)
        hi = base_preset.two_theta_range_deg[1] if args.two_theta_max is None else float(args.two_theta_max)
        overrides["two_theta_range_deg"] = (lo, hi)
    for arg_name, field_name in (
        ("default_two_theta_deg", "default_two_theta_deg"),
        ("min_grazing_deg", "min_grazing_deg"),
        ("resolution_mev", "resolution_mev"),
        ("arm_move_min", "arm_move_and_recal_min"),
        ("per_theta_align_min", "per_theta_align_min"),
        ("pol_switch_min", "pol_switch_min"),
        ("has_in_vacuum_phi", "has_in_vacuum_phi"),
    ):
        val = getattr(args, arg_name, None)
        if val is not None:
            overrides[field_name] = val

    candidates = load_fast_scan_candidates(
        args.input,
        default_exposure_min=float(getattr(args, "default_exposure_min", 20.0)),
        default_grazing_mode=getattr(args, "grazing_mode", "out"),
        extra_required=getattr(args, "required", ()),
    )
    result = build_fast_schedule(
        candidates,
        a_ang=float(args.a_ang),
        c_ang=float(args.c_ang),
        incident_ev=float(args.incident_ev),
        preset=base_preset,
        budget_hours=float(args.budget_hours),
        grazing_mode=getattr(args, "grazing_mode", "out"),
        initial_setup_min=float(getattr(args, "initial_setup_min", 0.0)),
        baseline_uniform_count=getattr(args, "baseline_uniform_count", None),
        two_theta_order=getattr(args, "two_theta_order", "descending"),
        preset_overrides=overrides,
        allow_rejected_required=bool(getattr(args, "allow_rejected_required", False)),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / name for name in ("schedule.csv", "rejected.csv", "schedule_summary.json")]
    if any(p.exists() for p in targets):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")

    _write_csv(out_dir / "schedule.csv", [step.to_row() for step in result.scheduled], fieldnames=_SCHEDULE_FIELDS)
    _write_csv(out_dir / "rejected.csv", [rej.to_row() for rej in result.rejected], fieldnames=_REJECTED_FIELDS)

    summary = result.to_summary_dict()
    summary["data_category"] = getattr(args, "data_category", "unverified_prediction")
    summary["input_name"] = Path(args.input).name
    summary["input_sha256"] = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()

    with (out_dir / "schedule_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, allow_nan=False, indent=2)

    compact = {
        "beamline": result.beamline.name,
        "scheduled": len(result.scheduled),
        "rejected": len(result.rejected),
        "deferred": len(result.deferred),
        "total_hours": round(result.time_breakdown.total_hours, 4),
        "budget_hours": round(result.time_breakdown.budget_hours, 4),
        "n_arm_moves": result.time_breakdown.n_arm_moves,
        "hours_saved": round(result.baseline_comparison.hours_saved, 4),
        "reordering_hours_saved": round(result.baseline_comparison.reordering_hours_saved, 4),
        "scope_reduction_hours_freed": round(result.baseline_comparison.scope_reduction_hours_freed, 4),
        "no_scans_scheduled": result.baseline_comparison.no_scans_scheduled,
        "realignments_avoided": result.baseline_comparison.realignments_avoided,
        "warnings": len(result.warnings),
    }
    print(json.dumps(compact, ensure_ascii=False))
    return 0
