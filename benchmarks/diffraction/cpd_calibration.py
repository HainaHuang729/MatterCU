"""Retrospective, leave-one-mixture-out response calibration on the eight CPD scans."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mattercu.diffraction import (
    PhaseResponseCalibration,
    PowderPattern,
    PowderStructure,
    fit_bragg_brentano,
    fit_phase_mixture,
)

if __package__:
    from .cpd_1a import REFERENCE, ROOT, SETTINGS, WEIGHED_WT_PERCENT, digest
    from .cpd_holdout import HASHES, PHASES, SOURCE, WEIGHED, metrics
else:
    from cpd_1a import REFERENCE, ROOT, SETTINGS, WEIGHED_WT_PERCENT, digest
    from cpd_holdout import HASHES, PHASES, SOURCE, WEIGHED, metrics

LAB = {
    "instrument_id": "IUCr CPD sample 1, distributed Cu scans",
    "wavelength": 1.54056,
    "secondary_wavelength": 1.54439,
    "secondary_ratio": 0.5,
    "satellite_wavelength": 1.39222,
    "monochromator_two_theta_deg": 26.6,
    "fwhm_deg": 0.115,
    "background_degree": 6,
}


def _record(fit):
    return {
        "rwp_percent": fit.rwp_percent,
        "parameters": fit.profile_parameters,
        "residual_peaks_deg": fit.residual_peaks_deg,
        "warnings": fit.warnings,
        "phases": [asdict(p) for p in fit.phases],
        "all_reportable": all(p.mass_fraction is not None for p in fit.phases),
    }


def _snapshot(scan, fit, path):
    np.savetxt(
        path,
        np.column_stack(
            [
                scan.two_theta,
                scan.intensity,
                scan.sigma,
                fit.calculated,
                fit.residual,
                fit.background,
                *fit.components.values(),
            ]
        ),
        header="two_theta_deg,observed,sigma,calculated,residual,background,"
        + ",".join(fit.components),
        delimiter=",",
        comments="",
        fmt="%.12g",
    )


def _scores(rows):
    scores = {}
    for arm in ("constant", "laboratory", "calibrated"):
        errors = np.array([r["signed_errors_pp"][arm] for r in rows])
        keep = [
            r["constant" if arm == "constant" else "laboratory"]["all_reportable"]
            for r in rows
        ]
        scores[arm] = {
            "conditional": metrics(errors.ravel().tolist()),
            "reportable": metrics(errors[keep].ravel().tolist()),
            "mean_zincite_error_pp": float(np.mean(errors[:, 2])),
            "zincite_underestimates": int(np.sum(errors[:, 2] < 0)),
        }
    return scores


def run(directory, output):
    paths = {label: directory / f"cpd-{label}.prn" for label in HASHES}
    for label, path in paths.items():
        if digest(path) != HASHES[label]:
            raise ValueError(f"Expected the pinned file {SOURCE}{path.name}")
    files = {p: ROOT / "examples" / "diffraction" / f"{p}.cif" for p in PHASES}
    cells = {name: PowderStructure.from_cif(path) for name, path in files.items()}
    output.mkdir(parents=True, exist_ok=False)
    runs, fits = {}, {}
    for label, path in paths.items():
        x, y = np.loadtxt(path).T
        scan = PowderPattern(x, y, np.sqrt(np.maximum(y, 1)), "published_experiment")
        fixed = fit_phase_mixture(cells, scan, **SETTINGS)
        fit = fit_bragg_brentano(cells, scan, **LAB)
        fits[label] = fit
        _snapshot(scan, fit, output / f"{label}.csv")
        control = fit_bragg_brentano(
            cells, scan, **dict(LAB, satellite_wavelength=None)
        )
        omissions = {}
        for omit in cells:
            try:
                subset = {p: c for p, c in cells.items() if p != omit}
                result = fit_bragg_brentano(subset, scan, **LAB)
                omissions[omit] = dict(status="completed", **_record(result))
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                omissions[omit] = {"status": "failed", "reason": str(exc)}
        runs[label] = {
            "constant": _record(fixed),
            "laboratory": _record(fit),
            "no_satellite": _record(control),
            "omissions": omissions,
        }
    refs = {
        "1a": WEIGHED_WT_PERCENT,
        **{k: dict(zip(PHASES, v)) for k, v in WEIGHED.items()},
    }
    for label, fit in fits.items():
        standards = {
            k: (other, {p: v / 100 for p, v in refs[k].items()})
            for k, other in fits.items()
            if k != label and runs[k]["laboratory"]["all_reportable"]
        }
        model = PhaseResponseCalibration.from_standards(standards)
        prediction = model.apply(fit, sample_id=label)
        row = runs[label]
        row["calibration"] = asdict(model)
        row["calibrated"] = asdict(prediction)
        row["weighed_percent"] = refs[label]
        observed = np.array([refs[label][p] for p in PHASES])
        predictions = {
            key: [r["conditional_mass_fraction"] for r in row[key]["phases"]]
            for key in ("constant", "laboratory")
        }
        predictions["calibrated"] = [
            prediction.conditional_mass_fractions[p] for p in PHASES
        ]
        row["signed_errors_pp"] = {
            k: (100 * np.array(v) - observed).tolist() for k, v in predictions.items()
        }
    controls = [r for row in runs.values() for r in row["omissions"].values()]
    complete = [r for r in controls if r["status"] == "completed"]
    report = {
        "data_category": "published_experiment",
        "estimates": "unverified_prediction",
        "source": SOURCE,
        "sha256": HASHES,
        "reference": REFERENCE,
        "phase_order": PHASES,
        "cif_sha256": {n: digest(p) for n, p in files.items()},
        "sigma_assumption": "sqrt(max(counts,1))",
        "weighing_uncertainties": None,
        "constant": SETTINGS,
        "laboratory": LAB,
        "evaluation": "Retrospective leave-one-mixture-out, reportable standards only",
        "scores_1b_to_1h": _scores([runs[k] for k in WEIGHED]),
        "scores_all_eight": _scores(list(runs.values())),
        "missing_phase_controls": {
            "attempted": len(controls),
            "completed": len(complete),
            "with_isolated_residual": sum(
                bool(r["residual_peaks_deg"]) for r in complete
            ),
            "all_masses_withheld": sum(
                all(p["mass_fraction"] is None for p in r["phases"]) for r in complete
            ),
        },
        "runs": runs,
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.directory, args.out_dir)
    print(json.dumps(results["scores_1b_to_1h"], indent=2))
    checks = results["missing_phase_controls"]
    print(checks)
    if checks["completed"] < checks["attempted"]:
        raise SystemExit(1)
