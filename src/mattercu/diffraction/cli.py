"""File outputs for the optional powder diffraction commands."""

import json
from dataclasses import asdict
from hashlib import sha256

import numpy as np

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


def _analyze(args):
    pattern = PowderPattern.read(args.pattern, data_category=args.data_category)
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
                or ("cubic", "bcc", "fcc", "diamond", "tetragonal"),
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
            "fwhm_deg": args.fwhm,
            "lorentz_fraction": args.lorentz_fraction,
            "background_degree": args.background_degree,
        }
        fit = fit_phase_mixture(cells, pattern, **params)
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
        if args.xrd_action in ("quantify", "index")
        else _single_phase(args)
    )
    payload = json.dumps(summary, indent=2, allow_nan=False)
    (args.out_dir / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
