"""CLI subcommands for fast live beamline QC: ``xas-qc``, ``emap``, and ``live``."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from .live_triage import (
    EMapScanInput,
    LiveFrameInput,
    VALID_FRAME_MODES,
    XASSpotInput,
    analyze_incident_energy_map,
    render_live_report_html,
    screen_xas_spots,
    triage_live_frames,
)


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#") and line.strip())
        names = list(reader.fieldnames or [])
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{path}: expected unique non-empty CSV column headers.")
        rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"{path}: malformed or empty CSV table.")
    return names, rows


def _pick_column(names: list[str], candidates: tuple[str, ...], *, required: bool = True, label: str = "") -> str | None:
    for col in candidates:
        if col in names:
            return col
    if required:
        raise ValueError(f"Missing required column ({label or candidates[0]}); expected one of {', '.join(candidates)}.")
    return None


def _input_fingerprint(path: Path) -> tuple[str, str]:
    p = Path(path)
    if p.is_file():
        return p.name, hashlib.sha256(p.read_bytes()).hexdigest()
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".csv")
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode("utf-8"))
            h.update(b"\0")
            h.update(f.read_bytes())
        return p.name, h.hexdigest()
    raise ValueError(f"Input path does not exist: {p}")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


def _csv_cell(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (float, np.floating)):
        v = float(val)
        return v if np.isfinite(v) else ""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (list, tuple)):
        return " | ".join(str(x) for x in val)
    return val


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})


def _save_outputs(
    args: Any,
    outputs: dict[str, list[dict[str, Any]]],
    *,
    html_files: dict[str, str] | None = None,
    **summary: Any,
) -> int:
    html_files = html_files or {}
    excluded_keys = {"input", "out", "reference"}
    meta = {k: _json_safe(v) for k, v in vars(args).items() if k not in excluded_keys}
    in_name, in_sha = _input_fingerprint(args.input)
    meta.update(input_name=in_name, input_sha256=in_sha)
    if getattr(args, "reference", None) is not None:
        ref_path = Path(args.reference)
        meta["reference_name"] = ref_path.name
        meta["reference_sha256"] = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    clean_summary = _json_safe(summary)
    meta.update(clean_summary)

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True, parents=True)
    all_names = [*outputs.keys(), *html_files.keys(), "run.json", "review.json"]
    if any((out_dir / name).exists() for name in all_names):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")

    clean_tables = {
        name: [{k: _json_safe(v) for k, v in row.items()} for row in rows]
        for name, rows in outputs.items()
    }
    preview = json.dumps(
        {"format": "mattercu.scan.v1", "meta": meta, "tables": clean_tables},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    for name, rows in outputs.items():
        if rows:
            _write_csv(out_dir / name, rows)
    for name, content in html_files.items():
        with (out_dir / name).open("x", encoding="utf-8") as stream:
            stream.write(content)
    with (out_dir / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, allow_nan=False, indent=2)
    with (out_dir / "review.json").open("x", encoding="utf-8") as stream:
        stream.write(preview)
    print(json.dumps(clean_summary, ensure_ascii=False, allow_nan=False))
    return 0


def add_live_parsers(actions: Any) -> None:
    """Register ``xas-qc``, ``emap``, and ``live`` subcommands under ``rixs-scan``."""
    xas = actions.add_parser(
        "xas-qc",
        help="Screen and rank XAS sample spots in seconds before committing RIXS beamtime.",
    )
    emap = actions.add_parser(
        "emap",
        help="Analyze a short incident-energy RIXS map to separate Raman vs fluorescence and pick optimal Ei.",
    )
    live = actions.add_parser(
        "live",
        help="Live single-polarization RIXS frame QC, remaining-time forecast, and early-stopping triage.",
    )
    for p in (xas, emap, live):
        p.add_argument("input", type=Path, help="Input CSV file (or directory of per-frame CSVs for live)")
        p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
        p.add_argument(
            "--data-category",
            choices=VALID_DATA_CATEGORIES,
            default="unverified_prediction",
        )

    # xas-qc options
    xas.add_argument("--reference", type=Path, help="Optional known-good reference XAS CSV")
    xas.add_argument("--reference-spot", type=str, help="Spot/scan ID inside --reference if multi-spot CSV")
    xas.add_argument("--pre-offset-ev", type=float, default=2.5, help="Pre-edge offset below peak (eV)")
    xas.add_argument(
        "--shoulder-window",
        type=float,
        nargs=2,
        default=[0.8, 2.5],
        metavar=("LO_EV", "HI_EV"),
        help="High-energy shoulder window relative to main peak (eV)",
    )

    # emap options
    emap.add_argument(
        "--target-window",
        type=float,
        nargs=2,
        default=[40.0, 260.0],
        metavar=("LO_MEV", "HI_MEV"),
        help="Energy-loss window for tracking target excitation (meV)",
    )
    emap.add_argument(
        "--resolution-mev",
        type=float,
        default=None,
        help="Spectrometer FWHM resolution (meV); inherits resolution_mev column if omitted, else 50.0",
    )
    emap.add_argument("--raman-slope-tol", type=float, default=0.30, help="Max |slope| for RAMAN_LIKE")
    emap.add_argument(
        "--fluorescence-slope-tol",
        type=float,
        default=0.35,
        help="Max |slope - 1| for FLUORESCENCE_LIKE",
    )
    emap.add_argument("--min-feature-snr", type=float, default=3.0, help="Min feature SNR to track peak")

    # live options
    live.add_argument(
        "--resolution-mev",
        type=float,
        default=None,
        help="Spectrometer FWHM resolution (meV); inherits resolution_mev column if omitted",
    )
    live.add_argument(
        "--temperature-k",
        type=float,
        default=None,
        help="Sample temperature (K); inherits temperature_k column if omitted, else 20.0",
    )
    live.add_argument(
        "--frame-exposure-s",
        type=float,
        default=None,
        help="Explicit per-frame exposure (s) when CSV lacks timing columns",
    )
    live.add_argument(
        "--target-window",
        type=float,
        nargs=2,
        default=[45.0, 240.0],
        metavar=("LO_MEV", "HI_MEV"),
        help="Target magnetic/inelastic energy-loss window (meV)",
    )
    live.add_argument("--target-se-mev", type=float, default=4.0, help="Stopping target peak SE (meV)")
    live.add_argument("--min-snr", type=float, default=5.0, help="Minimum magnetic SNR for STOP_ENOUGH")
    live.add_argument(
        "--stability-mev",
        type=float,
        default=2.5,
        help="Max peak shift between last 2 valid frames for STOP_ENOUGH (meV)",
    )
    live.add_argument("--planned-min", type=float, default=30.0, help="Planned exposure per point (min)")
    live.add_argument(
        "--min-triage-s",
        type=float,
        default=180.0,
        help="Minimum elapsed seconds before recommending SWITCH_SPOT_OR_ENERGY",
    )
    live.add_argument(
        "--max-budget-min",
        type=float,
        default=60.0,
        help="Forecast remaining minutes above which SWITCH_SPOT_OR_ENERGY triggers",
    )
    live.add_argument(
        "--max-elastic-ratio",
        type=float,
        default=40.0,
        help="Elastic-to-target height ratio above which spot is flagged as elastic-swamped",
    )
    live.add_argument(
        "--max-zero-drift-mev",
        type=float,
        default=3.0,
        help="Max elastic zero-energy drift before CHECK_INSTRUMENT (meV)",
    )
    live.add_argument(
        "--max-flux-drop-frac",
        type=float,
        default=0.20,
        help="Fractional I0 drop triggering CHECK_INSTRUMENT (default 0.20)",
    )
    live.add_argument("--frame-mode", choices=VALID_FRAME_MODES, default="auto")
    live.add_argument("--background-order", type=int, choices=(1, 2), default=1)
    live.add_argument(
        "--reference-snr-per-sqrt-min",
        type=float,
        help="Optional same-geometry reference good-spot SNR/sqrt(min)",
    )
    live.add_argument(
        "--different-q",
        action="store_true",
        help="Mark that this scan is at a different q than any reference (protects weak physical dispersion)",
    )


def _load_xas_spots(path: Path) -> list[XASSpotInput]:
    names, rows = _read_csv_rows(path)
    col_id = _pick_column(names, ("spot_id", "scan_id", "specimen_id", "specimen"), required=False, label="spot_id")
    col_sub = _pick_column(names, ("panel", "figure", "subscan", "region"), required=False)
    col_e = _pick_column(names, ("energy_ev", "incident_energy_ev"), required=True, label="energy_ev")
    col_y = _pick_column(names, ("intensity", "intensity_au"), required=True, label="intensity")
    col_i0 = _pick_column(names, ("i0", "monitor"), required=False)
    col_mode = _pick_column(names, ("mode",), required=False)

    groups: dict[str, list[dict[str, str]]] = {}
    default_id = path.stem
    for row in rows:
        base_id = (row[col_id].strip() if col_id else default_id)
        if not base_id:
            raise ValueError(f"{path}: empty spot_id encountered.")
        sub_val = row[col_sub].strip() if col_sub else ""
        sid = f"{base_id}:{sub_val}" if (sub_val and col_id) else (sub_val or base_id)
        groups.setdefault(sid, []).append(row)

    # If a spot group contains multiple distinct XAS modes (e.g. TEY and TFY for the same specimen),
    # split them into separate spots rather than merging non-monotonic energy grids.
    final_groups: dict[str, list[dict[str, str]]] = {}
    for sid, grp in groups.items():
        if col_mode:
            modes = {r[col_mode].strip().lower() for r in grp if r[col_mode].strip()}
            if len(modes) > 1:
                for r in grp:
                    m_val = r[col_mode].strip().lower() or "tey"
                    final_groups.setdefault(f"{sid}:{m_val}", []).append(r)
                continue
        final_groups[sid] = grp

    spots: list[XASSpotInput] = []
    for sid, grp in final_groups.items():
        e = np.array([float(r[col_e]) for r in grp], dtype=float)
        y = np.array([float(r[col_y]) for r in grp], dtype=float)
        i0 = None
        if col_i0 and any(r[col_i0].strip() for r in grp):
            if any(not r[col_i0].strip() for r in grp):
                raise ValueError(f"{sid}: partial i0 column values.")
            i0 = np.array([float(r[col_i0]) for r in grp], dtype=float)
        mode = "tey"
        if col_mode:
            modes = {r[col_mode].strip().lower() for r in grp if r[col_mode].strip()}
            if modes:
                mode = next(iter(modes))
        spots.append(XASSpotInput(spot_id=sid, energy_ev=e, intensity=y, i0=i0, mode=mode))
    return spots


def run_xas_qc(args: Any) -> int:
    """Execute ``rixs-scan xas-qc``."""
    spots = _load_xas_spots(Path(args.input))
    ref_e = ref_y = ref_i0 = None
    if getattr(args, "reference", None) is not None:
        ref_spots = _load_xas_spots(Path(args.reference))
        if getattr(args, "reference_spot", None):
            matched = [s for s in ref_spots if s.spot_id == args.reference_spot]
            if not matched:
                raise ValueError(f"Reference spot {args.reference_spot!r} not found in {args.reference}.")
            ref = matched[0]
        elif len(ref_spots) == 1:
            ref = ref_spots[0]
        else:
            raise ValueError(
                "Reference CSV contains multiple spots; specify one with --reference-spot."
            )
        ref_e, ref_y, ref_i0 = ref.energy_ev, ref.intensity, ref.i0

    scores = screen_xas_spots(
        spots,
        pre_offset_ev=float(args.pre_offset_ev),
        shoulder_window_ev=(float(args.shoulder_window[0]), float(args.shoulder_window[1])),
        reference_energy_ev=ref_e,
        reference_intensity=ref_y,
        reference_i0=ref_i0,
    )
    table = [
        dict(
            rank=s.rank,
            spot_id=s.spot_id,
            mode=s.mode,
            status=s.status,
            quality_score=round(s.quality_score, 2),
            edge_jump_ratio=round(s.edge_jump_ratio, 3),
            peak_ev=s.peak_ev,
            fwhm_ev=s.fwhm_ev,
            shoulder_ratio=s.shoulder_ratio,
            i0_min_ratio=s.i0_min_ratio,
            reference_cosine_similarity=s.reference_cosine_similarity,
            reference_l2_distance=s.reference_l2_distance,
            peak_shift_ev=s.peak_shift_ev,
            shoulder_delta=s.shoulder_delta,
            anomalies=" | ".join(s.anomalies),
            reasons=" | ".join(s.reasons),
        )
        for s in scores
    ]
    top = scores[0]
    return _save_outputs(
        args,
        {"xas_scores.csv": table},
        advisory=True,
        spots=len(scores),
        passed=sum(s.status == "PASS" for s in scores),
        marginal=sum(s.status == "MARGINAL" for s in scores),
        incomplete=sum(s.status == "INCOMPLETE" for s in scores),
        rejected=sum(s.status == "REJECT" for s in scores),
        best_spot_id=top.spot_id if top.status in ("PASS", "MARGINAL") else None,
        best_spot_status=top.status,
    )


def run_emap(args: Any) -> int:
    """Execute ``rixs-scan emap``."""
    names, rows = _read_csv_rows(Path(args.input))
    col_id = _pick_column(names, ("scan_id",), required=True)
    col_ei = _pick_column(names, ("incident_ev", "incident_energy_ev"), required=True, label="incident_ev")
    col_x = _pick_column(names, ("loss_mev",), required=True)
    col_y = _pick_column(names, ("intensity",), required=True)
    col_exp = _pick_column(names, ("exposure_s", "live_s"), required=False)
    col_i0 = _pick_column(names, ("i0", "monitor"), required=False)
    col_res = _pick_column(names, ("resolution_mev",), required=False)

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        sid = row[col_id].strip()
        if not sid:
            raise ValueError("Empty scan_id in emap CSV.")
        groups.setdefault(sid, []).append(row)

    scans: list[EMapScanInput] = []
    meta_res: set[float] = set()
    for sid, grp in groups.items():
        ei_vals = {float(r[col_ei]) for r in grp}
        if len(ei_vals) != 1:
            raise ValueError(f"{sid}: inconsistent incident_ev within one scan.")
        ei = next(iter(ei_vals))
        exp = 60.0
        if col_exp and any(r[col_exp].strip() for r in grp):
            exp_vals = {float(r[col_exp]) for r in grp if r[col_exp].strip()}
            if len(exp_vals) != 1:
                raise ValueError(f"{sid}: inconsistent exposure_s within one scan.")
            exp = next(iter(exp_vals))
        r_val = _extract_single_optional_float(grp, col_res, "resolution_mev")
        if r_val is not None:
            meta_res.add(r_val)
        i0 = None
        if col_i0 and any(r[col_i0].strip() for r in grp):
            if any(not r[col_i0].strip() for r in grp):
                raise ValueError(f"{sid}: partial i0 values.")
            i0 = np.array([float(r[col_i0]) for r in grp], dtype=float)
        scans.append(
            EMapScanInput(
                scan_id=sid,
                incident_ev=ei,
                loss_mev=np.array([float(r[col_x]) for r in grp], dtype=float),
                intensity=np.array([float(r[col_y]) for r in grp], dtype=float),
                exposure_s=exp,
                i0=i0,
            )
        )

    if len(meta_res) > 1:
        raise ValueError("Inconsistent resolution_mev across emap scans.")
    csv_res = next(iter(meta_res)) if meta_res else None
    resolution_mev = float(
        args.resolution_mev if args.resolution_mev is not None else (csv_res if csv_res is not None else 50.0)
    )

    res = analyze_incident_energy_map(
        scans,
        target_window_mev=(float(args.target_window[0]), float(args.target_window[1])),
        resolution_mev=resolution_mev,
        raman_slope_tol=float(args.raman_slope_tol),
        fluorescence_slope_tol=float(args.fluorescence_slope_tol),
        min_feature_snr=float(args.min_feature_snr),
    )
    table = [
        dict(
            rank=p.rank,
            scan_id=p.scan_id,
            incident_ev=p.incident_ev,
            exposure_s=p.exposure_s,
            peak_loss_mev=p.peak_loss_mev,
            target_signal=p.target_signal,
            noise_est=p.noise_est,
            snr=p.snr,
            snr_per_sqrt_min=p.snr_per_sqrt_min,
            inelastic_z=p.inelastic_z,
            delta_rss_frac=p.delta_rss_frac,
            elastic_wing_ratio=p.elastic_wing_ratio,
            raman_consistent=p.raman_consistent,
            saturated=p.saturated,
            anomalies=" | ".join(p.anomalies),
        )
        for p in res.points
    ]
    return _save_outputs(
        args,
        {"emap_scores.csv": table},
        advisory=True,
        resolution_mev=float(res.resolution_mev),
        scans=len(res.points),
        classification=res.classification,
        slope=res.slope,
        slope_se=res.slope_se,
        correlation_r=res.correlation_r,
        r_squared=res.r_squared,
        median_peak_loss_mev=res.median_peak_loss_mev,
        best_incident_ev=res.best_incident_ev,
        best_scan_id=res.best_scan_id,
        best_snr_per_sqrt_min=res.best_snr_per_sqrt_min,
        recommendation=res.recommendation,
    )


def _extract_single_optional_float(grp: list[dict[str, str]], col: str | None, name: str) -> float | None:
    if col is None:
        return None
    vals = [r[col].strip() for r in grp if r[col].strip()]
    if not vals:
        return None
    parsed = {float(v) for v in vals}
    if len(parsed) > 1:
        raise ValueError(f"Inconsistent {name} within one frame.")
    return next(iter(parsed))


def _extract_single_optional_str(
    grp: list[dict[str, str]],
    col: str | None,
    name: str,
    *,
    case_fold: bool = False,
) -> str | None:
    if col is None:
        return None
    vals = [r[col].strip() for r in grp if r[col].strip()]
    if not vals:
        return None
    norm = {v.lower() if case_fold else v for v in vals}
    if len(norm) > 1:
        raise ValueError(f"Inconsistent {name} within one frame.")
    return vals[0]


def _load_live_frames(path: Path) -> tuple[list[LiveFrameInput], float | None, float | None]:
    p = Path(path)
    frames: list[LiveFrameInput] = []
    meta_res: set[float] = set()
    meta_temp: set[float] = set()

    def _pick_live_cols(names: list[str], *, require_fid: bool) -> dict[str, str | None]:
        col_frame_id = _pick_column(names, ("frame_id",), required=False)
        col_scan_id = _pick_column(names, ("scan_id",), required=False)
        fid_col = col_frame_id or col_scan_id
        if require_fid and fid_col is None:
            raise ValueError("Missing required column (frame_id); expected one of frame_id, scan_id.")
        series_col = _pick_column(names, ("series_id",), required=False)
        if series_col is None and col_frame_id is not None and col_scan_id is not None:
            series_col = col_scan_id
        return dict(
            fid=fid_col,
            loss=_pick_column(names, ("loss_mev",), required=True),
            intensity=_pick_column(names, ("intensity", "counts"), required=True, label="intensity"),
            elapsed=_pick_column(names, ("elapsed_s", "time_s"), required=False),
            exposure=_pick_column(names, ("exposure_s", "live_s"), required=False),
            i0=_pick_column(names, ("i0", "monitor"), required=False),
            res=_pick_column(names, ("resolution_mev",), required=False),
            temp=_pick_column(names, ("temperature_k",), required=False),
            H=_pick_column(names, ("H", "h"), required=False),
            K=_pick_column(names, ("K", "k"), required=False),
            L=_pick_column(names, ("L", "l"), required=False),
            sample=_pick_column(names, ("sample", "specimen_id"), required=False),
            polarization=_pick_column(names, ("polarization",), required=False),
            incident_ev=_pick_column(names, ("incident_ev", "incident_energy_ev"), required=False),
            two_theta_deg=_pick_column(names, ("two_theta_deg", "scattering_angle_deg"), required=False),
            series_id=series_col,
        )

    def _parse_group(fid: str, grp: list[dict[str, str]], cols: dict[str, str | None]) -> LiveFrameInput:
        loss = np.array([float(r[cols["loss"]]) for r in grp], dtype=float)
        inten = np.array([float(r[cols["intensity"]]) for r in grp], dtype=float)
        elapsed_s = _extract_single_optional_float(grp, cols["elapsed"], "elapsed_s")
        exposure_s = _extract_single_optional_float(grp, cols["exposure"], "exposure_s")
        r_val = _extract_single_optional_float(grp, cols["res"], "resolution_mev")
        t_val = _extract_single_optional_float(grp, cols["temp"], "temperature_k")
        if r_val is not None:
            meta_res.add(r_val)
        if t_val is not None:
            meta_temp.add(t_val)
        h_val = _extract_single_optional_float(grp, cols["H"], "H")
        k_val = _extract_single_optional_float(grp, cols["K"], "K")
        l_val = _extract_single_optional_float(grp, cols["L"], "L")
        sample_val = _extract_single_optional_str(grp, cols["sample"], "sample")
        pol_val = _extract_single_optional_str(grp, cols["polarization"], "polarization", case_fold=True)
        ei_val = _extract_single_optional_float(grp, cols["incident_ev"], "incident_ev")
        tt_val = _extract_single_optional_float(grp, cols["two_theta_deg"], "two_theta_deg")
        series_val = _extract_single_optional_str(grp, cols["series_id"], "series_id")
        i0 = None
        if cols["i0"] and any(r[cols["i0"]].strip() for r in grp):
            if any(not r[cols["i0"]].strip() for r in grp):
                raise ValueError(f"{fid}: partial i0 values.")
            i0_arr = np.array([float(r[cols["i0"]]) for r in grp], dtype=float)
            i0 = float(i0_arr[0]) if np.all(i0_arr == i0_arr[0]) else i0_arr
        return LiveFrameInput(
            frame_id=fid,
            loss_mev=loss,
            intensity=inten,
            elapsed_s=elapsed_s,
            exposure_s=exposure_s,
            i0=i0,
            H=h_val,
            K=k_val,
            L=l_val,
            sample=sample_val,
            polarization=pol_val,
            incident_ev=ei_val,
            two_theta_deg=tt_val,
            series_id=series_val,
        )

    if p.is_dir():
        csv_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".csv")
        if not csv_files:
            raise ValueError(f"No .csv frame files found in directory {p}.")
        for csv_file in csv_files:
            names, rows = _read_csv_rows(csv_file)
            cols = _pick_live_cols(names, require_fid=False)
            if cols["fid"]:
                grouped: dict[str, list[dict[str, str]]] = {}
                for row in rows:
                    fid = row[cols["fid"]].strip() or csv_file.stem
                    grouped.setdefault(fid, []).append(row)
                for fid, grp in grouped.items():
                    frames.append(_parse_group(fid, grp, cols))
            else:
                frames.append(_parse_group(csv_file.stem, rows, cols))
    elif p.is_file():
        names, rows = _read_csv_rows(p)
        cols = _pick_live_cols(names, require_fid=True)
        grouped = {}
        for row in rows:
            fid = row[cols["fid"]].strip()
            if not fid:
                raise ValueError(f"{p}: empty frame_id encountered.")
            grouped.setdefault(fid, []).append(row)
        for fid, grp in grouped.items():
            frames.append(_parse_group(fid, grp, cols))
    else:
        raise ValueError(f"Input path does not exist: {p}")

    if len(meta_res) > 1:
        raise ValueError("Inconsistent resolution_mev across frames.")
    if len(meta_temp) > 1:
        raise ValueError("Inconsistent temperature_k across frames.")
    return (
        frames,
        next(iter(meta_res)) if meta_res else None,
        next(iter(meta_temp)) if meta_temp else None,
    )


def run_live(args: Any) -> int:
    """Execute ``rixs-scan live``."""
    frames, csv_res, csv_temp = _load_live_frames(Path(args.input))
    resolution_mev = args.resolution_mev if args.resolution_mev is not None else csv_res
    if resolution_mev is None:
        raise ValueError("Provide --resolution-mev (or include a resolution_mev column in the CSV).")
    temperature_k = args.temperature_k if args.temperature_k is not None else (csv_temp if csv_temp is not None else 20.0)

    res = triage_live_frames(
        frames,
        resolution_mev=float(resolution_mev),
        temperature_k=float(temperature_k),
        target_window_mev=(float(args.target_window[0]), float(args.target_window[1])),
        frame_mode=str(args.frame_mode),
        frame_exposure_s=getattr(args, "frame_exposure_s", None),
        target_se_mev=float(args.target_se_mev),
        min_snr=float(args.min_snr),
        stability_mev=float(args.stability_mev),
        planned_minutes=float(args.planned_min),
        min_triage_s=float(args.min_triage_s),
        max_budget_min=float(args.max_budget_min),
        max_elastic_ratio=float(args.max_elastic_ratio),
        max_zero_drift_mev=float(args.max_zero_drift_mev),
        max_flux_drop_frac=float(args.max_flux_drop_frac),
        background_order=int(args.background_order),
        reference_snr_per_sqrt_min=args.reference_snr_per_sqrt_min,
        different_q=bool(args.different_q),
    )

    frames_table = [
        dict(
            frame_index=fe.frame_index,
            frame_id=fe.frame_id,
            elapsed_s=fe.elapsed_s,
            frame_exposure_s=fe.frame_exposure_s,
            is_duplicate=fe.is_duplicate,
            duplicate_of=fe.duplicate_of,
            excluded=fe.excluded,
            i0_mean=fe.i0_mean,
            i0_ratio=fe.i0_ratio,
            zero_shift_mev=fe.zero_shift_mev,
            zero_shift_se_mev=fe.zero_shift_se_mev,
            zero_shift_status=fe.zero_shift_status,
            peak_mev=fe.peak_mev,
            peak_se_mev=fe.peak_se_mev,
            pole_mev=fe.pole_mev,
            gamma_mev=fe.gamma_mev,
            magnetic_amplitude=fe.magnetic_amplitude,
            snr=fe.snr,
            snr_per_sqrt_min=fe.snr_per_sqrt_min,
            elastic_to_target_ratio=fe.elastic_to_target_ratio,
            chi2_red=fe.chi2_red,
            delta_peak_mev=fe.delta_peak_mev,
            cov_valid=fe.cov_valid,
            fit_valid=fe.fit_valid,
            flags=" | ".join(fe.flags),
        )
        for fe in res.frames
    ]

    fit_table = [
        dict(
            loss_mev=float(res.loss_mev[i]),
            observed=float(res.cumulative_intensity[i]),
            total=float(res.fit_total[i]),
            magnetic=float(res.fit_magnetic[i]),
            elastic=float(res.fit_elastic[i]),
            background=float(res.fit_background[i]),
            residual=float(res.fit_residual[i]),
        )
        for i in range(res.loss_mev.size)
    ]

    report_html = render_live_report_html(res)
    return _save_outputs(
        args,
        {"frames.csv": frames_table, "latest_fit.csv": fit_table},
        html_files={"live_report.html": report_html},
        advisory=True,
        resolution_mev=float(res.resolution_mev),
        temperature_k=float(res.temperature_k),
        has_timing=bool(res.has_timing),
        decision=res.decision,
        reasons=list(res.reasons),
        detected_frame_mode=res.detected_frame_mode,
        n_frames_total=res.n_frames_total,
        n_frames_valid=res.n_frames_valid,
        n_duplicates_skipped=res.n_duplicates_skipped,
        elapsed_s=res.elapsed_s,
        elapsed_min=res.elapsed_min,
        planned_minutes=res.planned_minutes,
        minutes_saved=res.minutes_saved,
        estimated_remaining_min=res.estimated_remaining_min,
        sqrt_time_exponent=res.sqrt_time_exponent,
        latest_peak_mev=res.latest_peak_mev,
        latest_peak_se_mev=res.latest_peak_se_mev,
        latest_model_shift_mev=res.latest_model_shift_mev,
        cov_valid=bool(res.cov_valid),
        latest_snr=res.latest_snr,
        latest_snr_per_sqrt_min=res.latest_snr_per_sqrt_min,
        latest_elastic_to_target_ratio=res.latest_elastic_to_target_ratio,
        latest_chi2_red=res.latest_chi2_red,
        latest_delta_peak_mev=res.latest_delta_peak_mev,
        latest_zero_shift_mev=res.latest_zero_shift_mev,
        zero_shift_status=res.zero_shift_status,
        hygiene_flags=list(res.hygiene_flags),
        physical_dispersion_caveat=res.physical_dispersion_caveat,
    )
