"""Replay IUCr CPD 1a and leave each phase out in turn. See cpd_1a.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mattercu.diffraction import PowderPattern, PowderStructure
from mattercu.diffraction.phase_analysis import fit_phase_mixture

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    "https://raw.githubusercontent.com/diffpy/pyobjcryst/"
    "d7def9200bbec0c1205dda85f130bfe3f4bb5703/docs/examples/data/cpd-1a.prn"
)
DIGEST = "34f00ddb8c80b841df26fa93ee2a224adff466001e6365d5b003d8a07daa1903"
REFERENCE = "https://journals.iucr.org/j/issues/2001/04/00/hw0085/hw0085.pdf#page=2"
# Madsen et al. (2001), Table 1, weighed row. Used only for scoring.
WEIGHED_WT_PERCENT = {"corundum": 1.15, "fluorite": 94.81, "zincite": 4.04}
SETTINGS = {
    "wavelength": 1.54056,
    "secondary_wavelength": 1.54439,
    "secondary_ratio": 0.5,
    "fwhm_deg": 0.15,
    "lorentz_fraction": 0.5,
    "background_degree": 4,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_and_save(scan, included, output, label, reference=None):
    try:
        fit = fit_phase_mixture(included, scan, **SETTINGS)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "failed", "reason": str(exc)}
    columns = dict(
        two_theta_deg=scan.two_theta,
        observed=scan.intensity,
        sigma=scan.sigma,
        calculated=fit.calculated,
        residual=fit.residual,
        background=fit.background,
        **fit.components,
    )
    np.savetxt(
        output / f"{label}.csv",
        np.column_stack(list(columns.values())),
        header=",".join(columns),
        delimiter=",",
        comments="",
        fmt="%.12g",
    )
    record = {
        "status": "completed",
        "rwp_percent": fit.rwp_percent,
        "zero_deg": fit.zero_deg,
        "fwhm_deg": fit.fwhm_deg,
        "background_coefficients": fit.background_coefficients,
        "residual_peaks_deg": fit.residual_peaks_deg,
        "warnings": fit.warnings,
        "phases": [asdict(p) for p in fit.phases],
    }
    if reference is not None and all(p.conditional_mass_fraction is not None for p in fit.phases):
        errors = {p.name: 100 * p.conditional_mass_fraction - reference[p.name] for p in fit.phases}
        record["conditional_error_percentage_points"] = errors
        record["mean_absolute_error_percentage_points"] = sum(map(abs, errors.values())) / len(
            errors
        )
    return record


def run(scan_path, output):
    if digest(scan_path) != DIGEST:
        raise ValueError(f"Expected the pinned CPD 1a mirror file at {SOURCE}")
    x, y = np.loadtxt(scan_path).T
    scan = PowderPattern(x, y, np.sqrt(np.maximum(y, 1)), data_category="published_experiment")
    files = {p: ROOT / "examples" / "diffraction" / f"{p}.cif" for p in WEIGHED_WT_PERCENT}
    cells = {name: PowderStructure.from_cif(path) for name, path in files.items()}
    output.mkdir(parents=True, exist_ok=False)
    runs = {}
    report = {
        "data_category": scan.data_category,
        "source": SOURCE,
        "sha256": DIGEST,
        "points": len(x),
        "angle_range_deg": [float(x[0]), float(x[-1])],
        "sigma_assumption": "square root of max(counts, 1)",
        "reference": REFERENCE,
        "weighed_wt_percent": WEIGHED_WT_PERCENT,
        "weighed_standard_deviations": None,
        "cif_sha256": {name: digest(path) for name, path in files.items()},
        "settings": SETTINGS,
        "runs": runs,
    }
    for omit in (None, *cells):
        label = "all" if omit is None else f"omit_{omit}"
        included = {k: c for k, c in cells.items() if k != omit}
        runs[label] = fit_and_save(
            scan, included, output, label, WEIGHED_WT_PERCENT if omit is None else None
        )
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, help="Path to the pinned pyobjcryst cpd-1a.prn")
    parser.add_argument("--out-dir", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    results = run(args.scan, args.out_dir)
    print(json.dumps(results, indent=2, allow_nan=False))
    if any(record["status"] == "failed" for record in results["runs"].values()):
        raise SystemExit(1)
