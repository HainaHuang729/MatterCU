"""Index the measured GSAS-II CWInstDemo LaB6 scan, retaining a doublet control.

Run from an installed MatterCU checkout with the original file as the sole
argument. See docs/diffraction_indexing.md for the pinned download and scope.
"""

import argparse
import hashlib
import json
import struct
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mattercu.diffraction.indexing import detect_peaks, index_peaks
from mattercu.diffraction.profile import PowderPattern

REVISION = "a9218206342c50ea89ae6442d4edc5760cad08b4"
REPO = "AdvancedPhotonSource/GSAS-II-tutorials"
SOURCE = f"{REVISION}/MDtutorials/CWInstDemo"
SHA256 = "6482abcac512d5779ec80b25f0a61b9e40e9b99bee7b792e1a6f120e48abf93b"
SEARCH = {
    "systems": ("cubic", "bcc", "fcc", "diamond", "tetragonal"),
    "a_range": (2, 10),
    "c_range": (2, 15),
    "zero_deg": 0.0,
    "tolerance_deg": 0.1,
}


def read_scan(path):
    """Read only the pinned, single-scan Bruker RAW1.01 example."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Expected the original GSAS-II CWInstDemo LaB6_Jan2018.raw")
    # Field layout follows GSAS-II/imports/G2pwd_BrukerRAW.py, version 3.
    start = struct.unpack_from("<d", data, 728)[0]
    step = struct.unpack_from("<d", data, 888)[0]
    header, points = struct.unpack_from("<II", data, 712)
    counts = np.frombuffer(data, dtype="<f4", count=points, offset=712 + header + 40)
    x = start + step * np.arange(points)
    ka1, ka2, _, ratio = struct.unpack_from("<4d", data, 624)
    instrument = {
        "format": "Bruker RAW1.01",
        "date": "2018-01-22",
        "anode": data[608:610].decode("ascii"),
        "radius_mm": struct.unpack_from("<f", data, 564)[0],
        "k_alpha1_angstrom": ka1,
        "k_alpha2_angstrom": ka2,
        "k_alpha2_to_alpha1": ratio,
        "points": points,
        "step_deg": step,
        "two_theta_range": [start, float(x[-1])],
        "sample_temperature_C": None,
        "point_uncertainties": None,
    }
    return PowderPattern(x, counts, data_category="published_experiment"), instrument


def run(pattern, instrument, separation):
    peaks = detect_peaks(pattern, min_separation_deg=separation)
    cells = index_peaks(
        [p.two_theta for p in peaks],
        wavelength=instrument["k_alpha1_angstrom"],
        two_theta_range=instrument["two_theta_range"],
        **SEARCH,
    )
    return {
        "min_separation_deg": separation,
        "detected": len(peaks),
        "peaks": [asdict(p) for p in peaks],
        "assigned": len(cells[0].assignments.matches) if cells else 0,
        "candidates": [asdict(c) for c in cells],
    }


def benchmark(path):
    pattern, instrument = read_scan(path)
    # For this sparse pattern, retain the more prominent member of close
    # pairs. The exclusion radius uses only header wavelengths and grid.
    hi = instrument["two_theta_range"][1]
    ratio = instrument["k_alpha2_angstrom"] / instrument["k_alpha1_angstrom"]
    split = 2 * np.degrees(np.arcsin(ratio * np.sin(np.radians(hi / 2)))) - hi
    control = run(pattern, instrument, 0.1)
    grouped = run(pattern, instrument, float(split + instrument["step_deg"]))

    # The comparator enters only after detection and indexing are complete.
    reference = 4.15691
    uncertainty = 0.00008
    top = grouped["candidates"][0] if grouped["candidates"] else None
    delta = top["a"] - reference if top and top["name"] == "cubic" else None
    return {
        "source": f"https://raw.githubusercontent.com/{REPO}/{SOURCE}/data/LaB6_Jan2018.raw",
        "tutorial": f"https://github.com/{REPO}/blob/{SOURCE}/FindProfParamCW.md",
        "sha256": SHA256,
        "data_category": pattern.data_category,
        "instrument": instrument,
        "search": SEARCH,
        "reference": {
            "source": "https://www.nist.gov/publications/certification-standard-reference-material-660b",
            "basis": "SRM 660b as modeled in the tutorial. Bottle identity is not in the header.",
            "temperature_C": 22.5,
            "a_angstrom": reference,
            "reported_uncertainty_angstrom": uncertainty,
            "tutorial_start_angstrom": 4.15689,
        },
        "default_separation_control": control,
        "doublet_grouped": grouped,
        "grouped_cubic_error_angstrom": delta,
        "inside_reference_interval": abs(delta) <= uncertainty if delta is not None else None,
        "limitations": [
            "No zero, displacement or sample temperature correction.",
            "Grouping can suppress genuine close neighbors. No doublet profile fit.",
            "The SRM uncertainty does not describe this scan or the indexing estimate.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, help="Unmodified LaB6_Jan2018.raw")
    print(json.dumps(benchmark(parser.parse_args().scan), indent=2, allow_nan=False))
