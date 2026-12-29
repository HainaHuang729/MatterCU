"""Leave one bottle out on all 20 measured NIST SRM 660c profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from mattercu.diffraction import CubicScaleCalibration, PowderPattern, refine_cubic

if __package__:
    from .cubic_validation import NIST, read_nist_profile
else:
    from cubic_validation import NIST, read_nist_profile

URL = "https://data.nist.gov/od/ds/mds2-2315/srm_660c_cifs_20201029_081700.zip"
DIGEST = "92034d06498161db365420831fe35d91ec18bad4ed17385329a1761658da2c42"
PREFIX = "660_cert_cif_mosaic_consensus_"
BOTTLES = tuple(str(i) for i in range(100, 1001, 100))
NAMES = tuple(b + s for b in BOTTLES for s in "ab")


def _profiles(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Expected the NIST archive from {URL}")
    with ZipFile(path) as archive:
        return {k: archive.read(f"{PREFIX}{k}.cif") for k in NAMES}


def _reference(payload):
    """NIST's separate FPA reanalysis at the matched temperature, used only for comparison."""
    import gemmi

    cell = gemmi.cif.read_string(payload).find_block("cell_LaB6_660c")
    if float(cell.find_value("_diffrn_ambient_temperature")) != 294.0:
        raise ValueError("Unexpected temperature")
    return float(cell.find_value("_cell_length_a"))


def _metrics(rows, field):
    err = np.array([r[field] - r["nist_reanalysis_a"] for r in rows.values()])
    return {
        "count": len(err),
        "bias_angstrom": float(np.mean(err)),
        "mae_angstrom": float(np.mean(abs(err))),
        "rmse_angstrom": float(np.sqrt(np.mean(err**2))),
        "max_abs_angstrom": float(np.max(abs(err))),
    }


def run(path, output):
    payloads = _profiles(path)
    fits, rows = {}, {}
    for key, data in payloads.items():
        x, y, s, wave, secondary, _ = read_nist_profile(data)
        pattern = PowderPattern(x, y, s, "published_experiment")
        settings = {
            "a_start": 4.16,
            "wavelength": wave,
            "secondary_wavelength": secondary,
            "fwhm_deg": 0.11,
            "instrument_id": "NIST DBD Cu graphite point 660c 294 K",
        }
        fixed = refine_cubic(pattern, **settings)
        fit = refine_cubic(
            pattern, **settings, displacement=True, axial=True, estimate_scatter=True
        )
        fits[key] = fit
        rows[key] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "points": len(x),
            "fixed_a": fixed.a_angstrom,
            "angular_a": fit.a_angstrom,
            "fit": asdict(fit),
        }
    # Only now read comparison values. Use the equal-weight mean over
    # training bottles at 294 K. The certificate is at 295.65 K, so never
    # fit to that value or score against it as though temperature matched.
    refs = {key: _reference(data) for key, data in payloads.items()}
    ref_sd = NIST["660c"][1] / 2
    folds = {}
    for bottle in BOTTLES:
        train = {b: [fits[b + "a"], fits[b + "b"]] for b in BOTTLES if b != bottle}
        mean_a = float(np.mean([refs[b + s] for b in train for s in "ab"]))
        cal = CubicScaleCalibration.from_standards(
            train, reference_a=mean_a, reference_sd=ref_sd
        )
        folds[bottle] = {"reference_a": mean_a, **asdict(cal)}
        for s in "ab":
            key = bottle + s
            adjusted = cal.apply(fits[key], sample_id=bottle)
            rows[key].update(
                calibrated_a=adjusted.a_angstrom,
                propagated_sd=adjusted.propagated_sd_angstrom,
                nist_reanalysis_a=refs[key],
            )
    report = {
        "source": URL,
        "sha256": DIGEST,
        "data_category": "published_experiment",
        "estimates": "unverified_prediction",
        "temperature_K": 294.0,
        "settings": {
            **settings,
            "displacement": True,
            "axial": True,
            "estimate_scatter": True,
        },
        "reference_sd_assumption_angstrom": ref_sd,
        "certificate": NIST["660c"][2],
        "runs": rows,
        "folds": folds,
        "metrics": {
            k: _metrics(rows, k) for k in ["fixed_a", "angular_a", "calibrated_a"]
        },
        "limitations": [
            "Both preparations of each held-out bottle are excluded from its scale calibration.",
            "Target is the NIST reanalysis of the same measured profile, not absolute metrology.",
            "The certification pool shares a material and optics. 100a also occurs in cubic_validation.",
            "Half of the k=2 certificate half-width provides an assumed common reference SD.",
            "No temperature transfer. No claim of an independently measured 294 K reference SD.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.out_dir)["metrics"], indent=2))
