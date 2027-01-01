"""File outputs and CLI parser for the optional powder diffraction commands."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .bragg_brentano import fit_bragg_brentano
from .calibration import CubicScaleCalibration, PhaseResponseCalibration
from .cubic import group_wavelength_peaks, refine_cubic
from .indexing import compare_cells, detect_peaks, index_peaks
from .phase_analysis import fit_phase_mixture
from .profile import PowderPattern, _gaussian_sum, _profile_lines
from .refinement import fit_profile
from .rietveld import refine_rietveld
from .structure import PowderStructure, _require_gemmi


def _source(path, category):
    return {
        "file": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "data_category": category,
    }


def _single_phase(args):
    out = args.out_dir
    structure = PowderStructure.from_cif(args.cif)
    summary = {
        "structure": _source(args.cif, structure.data_category),
        "wavelength_angstrom": args.wavelength,
        "model": "Neutral IT92, isotropic B, random powder, unpolarized Bragg-Brentano, Gaussian",
        "gemmi_version": _require_gemmi().__version__,
        "initial_fwhm_deg": args.fwhm,
    }
    if args.xrd_action == "simulate":
        lo, hi = args.two_theta
        if not (0 < lo < hi < 180 and 0 < args.step <= hi - lo):
            raise ValueError("Expected 0 < MIN < MAX < 180 and 0 < step <= MAX - MIN")
        if (hi - lo) / args.step >= 1_000_000:
            raise ValueError("Use at most one million grid points")
        grid = lo + args.step * np.arange(
            int(np.floor((hi - lo) / args.step + 1e-10)) + 1
        )
        lines = _profile_lines(structure, grid, args.wavelength, args.fwhm, args.zero)
        pattern = PowderPattern(grid, _gaussian_sum(grid, lines, args.fwhm, args.zero))
        table = [
            {
                "two_theta_deg": line.two_theta,
                "center_deg": line.two_theta + args.zero,
                "d_angstrom": line.d_spacing,
                "multiplicity": line.multiplicity,
                "hkls": line.hkls,
                "integrated_intensity": line.intensity,
            }
            for line in lines
        ]
        summary.update(
            data_category=pattern.data_category,
            zero_deg=args.zero,
            points=len(grid),
            two_theta_deg=[float(grid[0]), float(grid[-1])],
            step_deg=args.step,
            reflections=len(lines),
        )
        table_json = json.dumps(table, indent=2, allow_nan=False)
        out.mkdir(parents=True, exist_ok=False)
        pattern.write(out / "pattern.xy")
        (out / "reflections.json").write_text(table_json + "\n", encoding="utf-8")
    else:
        pattern = PowderPattern.read(args.pattern, data_category=args.data_category)
        fit = fit_profile(
            structure,
            pattern,
            wavelength=args.wavelength,
            fwhm_deg=args.fwhm,
            refine=args.refine,
        )
        summary.update(
            data_category="unverified_prediction",
            observation=_source(args.pattern, pattern.data_category),
            weights="inverse_variance" if pattern.sigma is not None else "uniform",
            parameters=fit.parameters,
            parameter_order=list(fit.parameters),
            bounds=fit.bounds,
            lattice_angstrom=fit.lattice.tolist(),
            rwp_percent=fit.rwp_percent,
            covariance=None if fit.covariance is None else fit.covariance.tolist(),
            correlation=None if fit.correlation is None else fit.correlation.tolist(),
            residual_peaks_deg=fit.residual_peaks_deg,
            warnings=fit.warnings,
            stages=[asdict(stage) for stage in fit.stages],
        )
        out.mkdir(parents=True, exist_ok=False)
        np.savetxt(
            out / "fit.tsv",
            np.column_stack(
                [
                    pattern.two_theta,
                    pattern.intensity,
                    fit.calculated,
                    fit.residual,
                ]
            ),
            delimiter="\t",
            header="two_theta_deg\tobserved\tcalculated\tobserved_minus_calculated",
        )
    return summary


def _standards(args, target, params, cells=None):
    """Read a local manifest and replay each standard with the target settings."""
    path = args.standards
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("instrument_id") != args.instrument_id:
        raise ValueError(
            "Calibration manifest requires the same instrument_id as the target"
        )
    rows = doc.get("standards")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Expected a list of at least two independent standards")
    sources, standards = {}, {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"].strip()
        ):
            raise ValueError("Each standard needs a string id")
        label = row["id"]
        if (
            label in sources
            or label.strip().casefold() == args.sample_id.strip().casefold()
        ):
            raise ValueError("Use unique standard and target sample IDs")
        files = row.get("patterns")
        if (
            not isinstance(files, list)
            or not files
            or any(not isinstance(f, str) or not f for f in files)
        ):
            raise ValueError("Each standard requires a list of XY or XYE patterns")
        if cells is not None and (
            len(files) != 1 or not isinstance(row.get("mass_fractions"), dict)
        ):
            raise ValueError(
                "Each mixture needs a single pattern and a mass_fractions object"
            )
        if cells is not None and not all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in row["mass_fractions"].values()
        ):
            raise ValueError("Expected numeric mass fractions")
        if row.get("data_category") is not None and not isinstance(
            row["data_category"], str
        ):
            raise ValueError("Expected a data category string")
        scans = []
        sources[label] = []
        for name in files:
            source = path.parent / name
            pattern = PowderPattern.read(source, data_category=row.get("data_category"))
            sources[label].append(_source(source, pattern.data_category))
            if cells is None:
                if (
                    type(doc.get("a_start")) not in (int, float)
                    or not doc["a_start"] > 0
                ):
                    raise ValueError(
                        "Cubic standards require an approximate a_start in Å"
                    )
                scans.append(
                    refine_cubic(pattern, **{**params, "a_start": doc["a_start"]})
                )
            else:
                scans.append(fit_bragg_brentano(cells, pattern, **params))
            sources[label][-1]["warnings"] = scans[-1].warnings
        standards[label] = scans if cells is None else (scans[0], row["mass_fractions"])
    if cells is None:
        if not all(
            type(doc.get(k)) in (float, int) for k in ("reference_a", "reference_sd")
        ):
            raise ValueError(
                "Cubic standards require reference_a and reference_sd in Å"
            )
        model = CubicScaleCalibration.from_standards(
            standards, reference_a=doc["reference_a"], reference_sd=doc["reference_sd"]
        )
    else:
        model = PhaseResponseCalibration.from_standards(standards)
    result = model.apply(target, sample_id=args.sample_id)
    return {
        "manifest": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "sources": sources,
        "model": asdict(model),
        "result": asdict(result),
    }


def _analyze(args):
    if args.xrd_action in ("quantify", "cubic"):
        options = (args.instrument_id, args.standards, args.sample_id)
        if any(v is not None for v in options) and not all(options):
            raise ValueError(
                "Supply --standards, --sample-id and --instrument-id together"
            )
    pattern = PowderPattern.read(args.pattern, data_category=args.data_category)
    if args.xrd_action == "cubic":
        params = {
            "a_start": args.a_start,
            "wavelength": args.wavelength,
            "secondary_wavelength": args.secondary_wavelength,
            "secondary_ratio": args.secondary_ratio,
            "fwhm_deg": args.fwhm,
            "displacement": args.displacement,
            "axial": args.axial,
            "refine_zero": args.refine_zero,
            "estimate_scatter": args.estimate_scatter,
            "instrument_id": args.instrument_id,
        }
        fit = refine_cubic(pattern, **params)
        calibration = _standards(args, fit, params) if args.standards else None
        args.out_dir.mkdir(parents=True, exist_ok=False)
        return dict(
            data_category="unverified_prediction",
            observation=_source(args.pattern, pattern.data_category),
            settings=params,
            calibration=calibration,
            **asdict(fit),
        )
    paths = args.cif or []
    cells = {p.stem: PowderStructure.from_cif(p) for p in paths}
    if len(cells) != len(paths):
        raise ValueError("Use a distinct file stem for each candidate")
    summary = {
        "data_category": "unverified_prediction",
        "observation": _source(args.pattern, pattern.data_category),
        "structures": {p.stem: _source(p, cells[p.stem].data_category) for p in paths},
        "wavelength_angstrom": args.wavelength,
        "gemmi_version": _require_gemmi().__version__ if cells else None,
    }
    out = args.out_dir
    if args.xrd_action == "index":
        peaks = detect_peaks(
            pattern, min_prominence=args.prominence, min_separation_deg=args.separation
        )
        if (
            args.secondary_wavelength is not None
            or args.satellite_wavelength is not None
        ):
            summary["unfiltered_peaks"] = [asdict(p) for p in peaks]
            grouping = {
                "wavelength": args.wavelength,
                "zero_deg": args.zero,
                "secondary_wavelength": args.secondary_wavelength,
                "satellite_wavelength": args.satellite_wavelength,
                "tolerance_deg": args.companion_tolerance,
            }
            peaks, companions = group_wavelength_peaks(peaks, **grouping)
            summary["grouping"] = grouping
            summary["possible_companions"] = [asdict(p) for p in companions]
        angles = [p.two_theta for p in peaks]
        params = {
            "wavelength": args.wavelength,
            "two_theta_range": [
                float(pattern.two_theta[0]),
                float(pattern.two_theta[-1]),
            ],
            "zero_deg": args.zero,
            "tolerance_deg": args.tolerance,
        }
        if cells:
            if args.systems or args.a_range or args.c_range:
                raise ValueError(
                    "Cell search bounds and systems apply only without --cif"
                )
            candidates = compare_cells(angles, cells, **params)
        else:
            params.update(
                systems=args.systems
                or ("cubic", "bcc", "fcc", "diamond", "tetragonal", "hexagonal", "hcp"),
                a_range=args.a_range or (2, 10),
                c_range=args.c_range or (2, 15),
            )
            candidates = index_peaks(angles, **params)
        summary.update(
            peaks=[asdict(p) for p in peaks],
            min_prominence=args.prominence,
            min_separation_deg=args.separation,
            search=params,
            candidates=[],
        )
        for cell in candidates:
            record = asdict(cell)
            for item, match in zip(
                record["assignments"]["matches"], cell.assignments.matches
            ):
                item["ambiguous"] = match.ambiguous
            summary["candidates"].append(record)
        out.mkdir(parents=True, exist_ok=False)
    else:
        params = {
            "wavelength": args.wavelength,
            "secondary_wavelength": args.secondary_wavelength,
            "secondary_ratio": args.secondary_ratio,
        }
        init_mode = getattr(args, "init_mode", "baseline")
        if init_mode != "baseline":
            params["init_mode"] = init_mode
        if args.profile == "bragg-brentano":
            if args.lorentz_fraction is not None:
                raise ValueError("Lorentz fractions are fitted in Bragg–Brentano mode")
            params.update(
                fwhm_deg=0.115 if args.fwhm is None else args.fwhm,
                background_degree=6
                if args.background_degree is None
                else args.background_degree,
                monochromator_two_theta_deg=args.monochromator_two_theta,
                satellite_wavelength=args.satellite_wavelength,
                instrument_id=args.instrument_id,
            )
            fit = fit_bragg_brentano(cells, pattern, **params)
            summary["profile_parameters"] = fit.profile_parameters
            if args.standards:
                summary["calibration"] = _standards(args, fit, params, cells)
        else:
            if args.standards:
                raise ValueError(
                    "Mixture calibration requires --profile bragg-brentano"
                )
            if args.monochromator_two_theta or args.satellite_wavelength is not None:
                raise ValueError(
                    "Monochromator and satellite require --profile bragg-brentano"
                )
            params.update(
                fwhm_deg=0.15 if args.fwhm is None else args.fwhm,
                background_degree=2
                if args.background_degree is None
                else args.background_degree,
                lorentz_fraction=0.0
                if args.lorentz_fraction is None
                else args.lorentz_fraction,
            )
            fit = fit_phase_mixture(cells, pattern, **params)
        summary["profile"] = args.profile
        summary.update(
            initial=params,
            phases=[asdict(p) for p in fit.phases],
            zero_deg=fit.zero_deg,
            fwhm_deg=fit.fwhm_deg,
            background_coefficients=fit.background_coefficients,
            weights="inverse_variance" if pattern.sigma is not None else "uniform",
            rwp_percent=fit.rwp_percent,
            residual_peaks_deg=fit.residual_peaks_deg,
            warnings=fit.warnings,
        )
        out.mkdir(parents=True, exist_ok=False)
        np.savetxt(
            out / "fit.tsv",
            np.column_stack(
                [
                    pattern.two_theta,
                    pattern.intensity,
                    fit.calculated,
                    fit.residual,
                    fit.background,
                    *fit.components.values(),
                ]
            ),
            delimiter="\t",
            header="two_theta_deg\tobserved\tcalculated\tobserved_minus_calculated\tbackground\t"
            + "\t".join(fit.components),
        )
    return summary


def add_xrd_parser(sub):
    from mattercu.constants import VALID_DATA_CATEGORIES

    xrd = sub.add_parser("xrd", help="Simulate, index, fit and refine powder XRD profiles.")
    actions = xrd.add_subparsers(dest="xrd_action", required=True)
    simulate = actions.add_parser("simulate", help="Write a synthetic XY pattern and reflection table.")
    simulate.add_argument("--two-theta", nargs=2, type=float, default=(10.0, 90.0), metavar=("MIN", "MAX"))
    simulate.add_argument("--step", type=float, default=0.02, help="Grid step in degrees.")
    simulate.add_argument("--zero", type=float, default=0.0, help="Offset of simulated peaks in degrees.")
    fit = actions.add_parser("fit", help="Fit a known single phase with fixed atomic sites.")
    for action in (simulate, fit):
        action.add_argument("cif", type=Path, help="Input crystal structure.")
        action.add_argument("--wavelength", type=float, default=1.5406, help="Wavelength in angstroms.")
        action.add_argument("--fwhm", type=float, default=0.15, help="Initial Gaussian FWHM in degrees.")
        action.add_argument("--out-dir", type=Path, required=True, help="New output directory.")
    fit.add_argument("pattern", type=Path, help="Whitespace-separated XY or XYE data.")
    fit.add_argument("--data-category", choices=VALID_DATA_CATEGORIES, help="Observed pattern provenance.")
    fit.add_argument("--refine", choices=("zero_deg", "lattice_scale"), default="zero_deg")

    index = actions.add_parser("index", help="Detect peaks and rank supplied or unknown cells.")
    index.add_argument("--prominence", type=float, help="Minimum peak prominence in intensity units.")
    index.add_argument("--separation", type=float, default=0.1, help="Minimum peak separation in degrees.")
    index.add_argument("--zero", type=float, default=0.0, help="Known 2θ shift in degrees.")
    index.add_argument("--tolerance", type=float, default=0.1, help="Assignment tolerance in degrees.")
    index.add_argument(
        "--systems",
        nargs="+",
        choices=("cubic", "bcc", "fcc", "diamond", "tetragonal", "bct", "hexagonal", "hcp"),
    )
    index.add_argument("--a-range", nargs=2, type=float, metavar=("MIN", "MAX"))
    index.add_argument("--c-range", nargs=2, type=float, metavar=("MIN", "MAX"))
    quantify = actions.add_parser("quantify", help="Fit a mixture of candidate crystal structures.")
    quantify.add_argument("--profile", choices=("constant", "bragg-brentano"), default="constant")
    quantify.add_argument(
        "--init-mode",
        choices=("baseline", "heuristic", "safe_heuristic"),
        default="baseline",
        help="Profile initialization mode (heuristic uses pruned explicit XRD features; safe_heuristic takes min-objective vs baseline).",
    )
    quantify.add_argument("--monochromator-two-theta", type=float, default=0.0)
    quantify.add_argument("--fwhm", type=float, help="Initial FWHM or width floor in degrees.")
    quantify.add_argument("--secondary-wavelength", type=float, help="Kα2 wavelength in angstroms.")
    quantify.add_argument("--secondary-ratio", type=float, default=0.5)
    quantify.add_argument("--lorentz-fraction", type=float, help="Constant profiles only.")
    quantify.add_argument("--background-degree", type=int)
    quantify.add_argument("--satellite-wavelength", type=float)
    index.add_argument("--secondary-wavelength", type=float)
    index.add_argument("--satellite-wavelength", type=float)
    index.add_argument("--companion-tolerance", type=float, default=0.02)
    cubic = actions.add_parser("cubic", help="Refine an indexed primitive cubic cell.")
    cubic.add_argument("--a-start", type=float, required=True)
    cubic.add_argument("--wavelength", type=float, required=True)
    cubic.add_argument("--secondary-wavelength", type=float)
    cubic.add_argument("--secondary-ratio", type=float, default=0.5)
    cubic.add_argument("--fwhm", type=float, default=0.11)
    offset = cubic.add_mutually_exclusive_group()
    offset.add_argument("--displacement", action="store_true", help="Fit a D cos θ term.")
    offset.add_argument("--refine-zero", action="store_true", help="Fit a constant 2θ offset.")
    cubic.add_argument("--estimate-scatter", action="store_true", help="Fit excess line-center scatter.")
    cubic.add_argument("--axial", action="store_true")
    for action in (quantify, cubic):
        action.add_argument("--standards", type=Path, help="JSON manifest of independent standard scans.")
        action.add_argument("--instrument-id", help="Acquisition ID, checked against --standards.")
        action.add_argument("--sample-id", help="Target ID, excluded from calibration.")
    refine = actions.add_parser("rietveld", help="Stage one CW X-ray refinement with external GSAS-II.")
    refine.add_argument("cif", type=Path)
    refine.add_argument("--instrument", type=Path, required=True, help="GSAS-II instrument parameters.")
    refine.add_argument("--two-theta", nargs=2, type=float, metavar=("MIN", "MAX"))
    refine.add_argument("--refine-shift", action="store_true", help="Fit Bragg-Brentano specimen shift.")
    refine.add_argument("--occupancy-site", help="Optionally refine a single CIF site label with U fixed.")
    for action in (index, quantify, refine, cubic):
        action.add_argument("pattern", type=Path)
        action.add_argument("--out-dir", type=Path, required=True)
        action.add_argument("--data-category", choices=VALID_DATA_CATEGORIES)
        if action in (index, quantify):
            action.add_argument(
                "--cif",
                nargs="+",
                type=Path,
                required=action is quantify,
                help="Candidate CIFs with unique file stems.",
            )
            action.add_argument("--wavelength", type=float, default=1.5406, help="Wavelength in angstroms.")


def run_xrd(args):
    if args.xrd_action == "rietveld":
        report = refine_rietveld(
            args.cif,
            args.pattern,
            args.instrument,
            out_dir=args.out_dir,
            two_theta_range=args.two_theta,
            refine_shift=args.refine_shift,
            occupancy_site=args.occupancy_site,
            data_category=args.data_category,
        )
        if report["status"] != "completed":
            raise RuntimeError(
                f"{report['error']} (see {args.out_dir / 'summary.json'})"
            )
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    summary = (
        _analyze(args)
        if args.xrd_action in ("quantify", "index", "cubic")
        else _single_phase(args)
    )
    payload = json.dumps(summary, indent=2, allow_nan=False)
    (args.out_dir / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
