"""File outputs for the optional powder diffraction commands."""

import json
from dataclasses import asdict
from hashlib import sha256

import numpy as np

from .profile import PowderPattern, _gaussian_sum, _profile_lines
from .refinement import fit_profile
from .structure import PowderStructure, _require_gemmi


def _source(path, category):
    return {
        "file": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "data_category": category,
    }


def run_xrd(args):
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
        grid = lo + args.step * np.arange(int(np.floor((hi - lo) / args.step + 1e-10)) + 1)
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
    payload = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
