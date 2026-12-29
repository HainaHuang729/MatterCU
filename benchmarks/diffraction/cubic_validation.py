"""Five measured LaB6 patterns, with reference-free fits and a separate scale check."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mattercu.diffraction import (
    PowderPattern,
    check_cubic_scale,
    detect_peaks,
    group_wavelength_peaks,
    index_peaks,
    refine_cubic,
)

if __package__:
    from .index_lab6 import REPO, REVISION, SEARCH, SHA256, read_scan
else:
    from index_lab6 import REPO, REVISION, SEARCH, SHA256, read_scan

APS = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/"
CW = APS + "MDtutorials/CWInstDemo/data/"
RIETX = (
    "https://raw.githubusercontent.com/yue-here/rietx/"
    "223d44ff64d87c708e3c66876baffc2dd150dd9e/tests/data/"
)
FILES = {
    "bruker": (CW, "LaB6_Jan2018.raw", SHA256),
    "wide": (
        CW,
        "NIST660CBI.gsas",
        "26767fa7c08c4f73bff1961f9aba2c46a942035ead13e24cc122f44c06eabdc4",
    ),
    "aps_3844": (
        APS + "FitPeaks/data/",
        "11bmb_3844.fxye",
        "24fea862c2c93af5ce3de8b05675a2d55d753c9930bea7fab75cb22994a397ea",
    ),
    "aps_3095": (
        RIETX,
        "11BM_LaB6_cBN_mg2044.xye",
        "79b7a8cb7a54117c6f618d6b8f2dd6a706e8168fa78945ffb17bd75507ea1c56",
    ),
    "nist_100a": (
        RIETX,
        "nist_srm660c_100a.cif",
        "0cad5db7735655e2f816ffdcecf04a2a1a9b912a23d323e78627812c15f98561",
    ),
}
NIST = {
    "660a": (
        4.1569162,
        0.0000097,
        "https://tsapps.nist.gov/srmext/certificates/archives/660a.pdf",
    ),
    "660b": (
        4.15691,
        0.00008,
        "https://www.nist.gov/publications/certification-standard-reference-material-660b",
    ),
    "660c": (
        4.156826,
        0.000080,
        "https://tsapps.nist.gov/srmext/certificates/660c.pdf",
    ),
}


def _read(key, path):
    if key == "bruker":
        scan, info = read_scan(path)
        x, y = scan.two_theta, scan.intensity
        return (
            x,
            y,
            np.sqrt(np.maximum(y, 1)),
            info["k_alpha1_angstrom"],
            info["k_alpha2_angstrom"],
            None,
        )
    if key == "wide":
        rows = path.read_text().splitlines()
        y = np.array(
            [
                float(r[i : i + 8])
                for r in rows[2:]
                for i in range(0, 80, 8)
                if r[i : i + 8].strip()
            ]
        )[:8378]
        x = 15.0066 + 0.0131303 * np.arange(len(y))
        return x, y, np.sqrt(np.maximum(y, 1)), 1.5406, 1.54439, None
    if key == "aps_3844":
        rows = path.read_text().splitlines()
        bank = next(i for i, r in enumerate(rows) if r.startswith("BANK"))
        x, y, sd = np.loadtxt(rows[bank + 1 :]).T
        return x / 100, y, sd, 0.413128, None, 295.0
    if key == "aps_3095":
        x, y, sd = np.loadtxt(path.read_text().split("*/")[1].splitlines()).T
        return x, y, sd, 0.413680, None, 295.0
    return read_nist_profile(path.read_bytes())


def read_nist_profile(payload):
    import gemmi

    # Read only experimental profile columns. Do not load a starting cell,
    # specimen displacement, calculated intensities or an hkl assignment.
    block = next(b for b in gemmi.cif.read_string(payload) if b.name.endswith("_meas"))
    x, y, weight = [
        np.array(block.find_values("_pd_proc_" + name), float)
        for name in ("2theta_corrected", "intensity_total", "ls_weight")
    ]
    return x, y, 1 / np.sqrt(weight), 1.5406, 1.54439, 294.0


def _grouped(path):
    scan, header = read_scan(path)
    wave = header["k_alpha1_angstrom"]
    peaks = detect_peaks(scan)
    groups, matched = group_wavelength_peaks(
        peaks,
        wavelength=wave,
        secondary_wavelength=header["k_alpha2_angstrom"],
        satellite_wavelength=1.39222,
        tolerance_deg=header["step_deg"],
    )
    cells = index_peaks(
        [p.two_theta for p in groups],
        wavelength=wave,
        two_theta_range=header["two_theta_range"],
        **SEARCH,
    )
    if not cells or cells[0].name != "cubic":
        raise ValueError("No first-ranked cubic indexing solution")
    return {
        "original": [asdict(p) for p in peaks],
        "kept": [asdict(p) for p in groups],
        "possible_companions": [asdict(m) for m in matched],
        "top_cells": [asdict(c) for c in cells[:3]],
    }


def run(directory, output):
    paths = {}
    for key, (folder, name, digest) in FILES.items():
        paths[key] = directory / name
        if hashlib.sha256(paths[key].read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected pinned file {folder}{name}")
    grouped = _grouped(paths["bruker"])
    runs, fits = {}, {}
    for key, path in paths.items():
        x, y, sd, wave, secondary, temp = _read(key, path)
        pattern = PowderPattern(x, y, sd, "published_experiment")
        # Use blind indexing for the narrow scan and a rounded search seed
        # for the known-cell profiles. No reference values enter this loop.
        settings = {
            "a_start": grouped["top_cells"][0]["a"] if key == "bruker" else 4.16,
            "wavelength": wave,
            "secondary_wavelength": secondary,
            "secondary_ratio": 0.5,
            "fwhm_deg": 0.11 if secondary else 0.008,
        }
        simple = refine_cubic(pattern, **settings)
        synchrotron = secondary is None
        correction = {
            "refine_zero": synchrotron,
            "displacement": not synchrotron,
            "axial": True,
            "estimate_scatter": True,
        }
        angular = refine_cubic(pattern, **settings, **correction)
        # The short Bruker range cannot reliably separate several angle
        # terms. Keep the fixed model primary there, and show both results.
        fits[key] = simple if key == "bruker" else angular
        runs[key] = {
            "source": FILES[key][0] + path.name,
            "sha256": FILES[key][2],
            "temperature_K": temp,
            "points": len(x),
            "settings": settings,
            "sigma": "sqrt(max(counts,1))" if key in ("wide", "bruker") else "file",
            "fit": asdict(fits[key]),
            "geometry": "fixed" if key == "bruker" else correction,
            "fixed": asdict(simple),
            "angular_sensitivity": asdict(angular) if key == "bruker" else None,
            "angular_settings": correction,
        }
    for key, srm in (
        ("bruker", "660b"),
        ("aps_3844", "660a"),
        ("aps_3095", "660b"),
        ("nist_100a", "660c"),
    ):
        value, half_width, source = NIST[srm]
        delta = fits[key].a_angstrom - value
        runs[key]["comparator"] = {
            "srm": srm,
            "source": source,
            "temperature_K": 295.65,
            "a_angstrom": value,
            "quoted_half_width_angstrom": half_width,
            "delta_angstrom": delta,
            "fixed_delta_angstrom": runs[key]["fixed"]["a_angstrom"] - value,
            "within_quoted_interval_without_temperature_adjustment": abs(delta)
            <= half_width,
        }
    value, width, _ = NIST["660b"]
    lines = fits["bruker"].lines
    transfer = [
        check_cubic_scale(
            fits["bruker"],
            calibration_shells=[p.shell for p in lines[i::2]],
            reference_a=value,
            reference_sd=width,
        )
        for i in (0, 1)
    ]
    report = {
        "data_category": "published_experiment",
        "estimates": "unverified_prediction",
        "bruker_indexing": grouped,
        "runs": runs,
        "bruker_internal_check": [asdict(t) for t in transfer],
        "limitations": [
            "The Bruker comparator follows the tutorial. Bottle identity and temperature are absent.",
            "Reference-assisted alternating-shell checks share one scan. No independent accuracy claim.",
            "The full quoted half width is a conservative SD input for scale propagation.",
            "The wide GSAS scan has no verified SRM revision. No numerical comparator is assigned.",
            "The APS 3095 revision follows the data contributor documentation. cBN is also present.",
            "NIST 100a is a certification profile, not a sample independent of the certificate.",
            "Local and delete-one-line SDs omit absolute scale errors. Temperature differences remain.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.directory, args.out_dir)
    for label, row in report["runs"].items():
        print(label, len(row["fit"]["lines"]), row["fit"]["a_angstrom"])
    print(report["bruker_internal_check"])
