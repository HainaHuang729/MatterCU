"""Evaluate the frozen IUCr CPD 1a model on mixtures 1b–1h. See cpd_1a.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mattercu.diffraction import PowderPattern, PowderStructure

if __package__:
    from .cpd_1a import DIGEST, REFERENCE, ROOT, SETTINGS, digest, fit_and_save
else:
    from cpd_1a import DIGEST, REFERENCE, ROOT, SETTINGS, digest, fit_and_save

SOURCE = (
    "https://raw.githubusercontent.com/yue-here/rietx/"
    "223d44ff64d87c708e3c66876baffc2dd150dd9e/tests/data/qarr/"
)
HASHES = {
    "1a": "8b296af7874080e0d6e4680e4a6fc2f57f1fe6af4d46cb53c1f164dfd56d9d64",
    "1b": "3784e42f8ff9d7e144a1203cf4b4d74ce884609efd9884ea845c883cc651cfe1",
    "1c": "d8161bd98e3de02e6c8c3ac9d5238c55a6e785756c65a7dee84c2faaac763bcf",
    "1d": "4ecaa5dbb56240f2d2880ca7a4509228e193ff63d7e1ea42c3f0508924576d41",
    "1e": "fd6945c72f492f8810c1f1d3aaba6af3b62e46907457f470279ddd2919a39400",
    "1f": "74f19cbdfb75ffdecacdce2cc7a365d85cc0301acc9a5864bc3c3fb9da548ee7",
    "1g": "afd16d03c8742abf315ab5f94585a6e540ab5c2e2c6df6917ac8dbf6be69d990",
    "1h": "0c36af18d7a341f03f4d8f24972608791351c45c951c431dd93fb54eb8e56da3",
}
PHASES = ("corundum", "fluorite", "zincite")
# Table 1, weighed rows in wt%. Preserve rounding in the paper, including 99.99 totals.
WEIGHED = {
    "1b": (94.31, 4.33, 1.36),
    "1c": (5.04, 1.36, 93.59),
    "1d": (13.53, 53.58, 32.89),
    "1e": (55.12, 29.62, 15.25),
    "1f": (27.06, 17.72, 55.22),
    "1g": (31.37, 34.42, 34.21),
    "1h": (35.12, 34.69, 30.19),
}


def metrics(errors):
    if not errors:
        return {"count": 0}
    return {
        "count": len(errors),
        "mae_pp": float(np.mean(np.abs(errors))),
        "rmse_pp": float(np.sqrt(np.mean(np.square(errors)))),
        "max_absolute_error_pp": float(np.max(np.abs(errors))),
    }


def run(directory, original, output):
    scans = {label: directory / f"cpd-{label}.prn" for label in HASHES}
    for label, path in scans.items():
        if digest(path) != HASHES[label]:
            raise ValueError(f"Expected the pinned file {SOURCE}{path.name}")
    if digest(original) != DIGEST or not np.array_equal(
        np.loadtxt(original), np.loadtxt(scans["1a"])
    ):
        raise ValueError("The mirrored and development patterns must agree at every point")
    files = {p: ROOT / "examples" / "diffraction" / f"{p}.cif" for p in PHASES}
    cells = {name: PowderStructure.from_cif(path) for name, path in files.items()}
    output.mkdir(parents=True, exist_ok=False)
    runs, errors, released = {}, [], []
    for label, values in WEIGHED.items():
        x, y = np.loadtxt(scans[label]).T
        reference = dict(zip(PHASES, values))
        scan = PowderPattern(x, y, np.sqrt(np.maximum(y, 1)), data_category="published_experiment")
        record = fit_and_save(scan, cells, output, label, reference)
        record["weighed_wt_percent"] = reference
        runs[label] = record
        if "conditional_error_percentage_points" in record:
            signed = record["conditional_error_percentage_points"].values()
            errors.extend(signed)
            if all(p["mass_fraction"] is not None for p in record["phases"]):
                released.extend(signed)
    report = {
        "data_category": "published_experiment",
        "source": SOURCE,
        "sha256": HASHES,
        "development_pattern_sha256": DIGEST,
        "development_pattern_numeric_match": True,
        "cif_sha256": {name: digest(path) for name, path in files.items()},
        "sigma_assumption": "square root of max(counts, 1)",
        "reference": REFERENCE,
        "weighed_standard_deviations": None,
        "settings": SETTINGS,
        "all_conditional": metrics(errors),
        "all_masses_reportable": metrics(released),
        "runs": runs,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder with the eight pinned RietX scans")
    parser.add_argument("--original", required=True, type=Path, help="pyobjcryst 1a file")
    parser.add_argument("--out-dir", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    results = run(args.directory, args.original, args.out_dir)
    print(json.dumps(results, indent=2, allow_nan=False))
    if any(record["status"] == "failed" for record in results["runs"].values()):
        raise SystemExit(1)
