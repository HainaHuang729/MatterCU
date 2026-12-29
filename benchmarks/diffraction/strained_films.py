"""Independent three-film RIXS check from Biało et al., Figs. 1a and 2b,c."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from mattercu.diffraction import PowderPattern, fit_film_reflection

if __package__:
    from .joint_nickelate import CELL_FLOOR, XAS_SD, _mix, _score, _weights
    from .nickelate_curves import SampleProbes, normalized_rixs
else:
    from joint_nickelate import CELL_FLOOR, XAS_SD, _mix, _score, _weights
    from nickelate_curves import SampleProbes, normalized_rixs

SOURCE = "https://arxiv.org/pdf/2306.05828v2"
DIGEST = "18c81675346bb453d86c2d81096e7e9beb9362e592100257c35d41d80b42a942"
LABELS = ("STO", "NGO", "LAO")
PANELS = ("Sigma", "near_X")
# Table 1 values of c and Supplementary Table S1 fitted exchange constants.
# These are checks on extracted observables, not training inputs to the spectral test.
PUBLISHED = {
    "STO": (12.62, 26.38, 1.53, 3.23, 1.26),
    "NGO": (12.71, 30.75, 0.70, 4.35, 0.54),
    "LAO": (12.78, 34.12, 1.27, 6.95, 0.80),
    "LSAT": (12.69, 30.23, 1.85, 5.14, 1.34),
}
GRID = np.linspace(0.02, 0.29, 136)


def _image(page, height):
    (im,) = page.images
    if im["srcsize"] != (4252, height):
        raise ValueError("Expected pinned figure dimensions")
    return np.frombuffer(im["stream"].get_data(), dtype=np.uint8).reshape(
        height, 4252, 3
    )


def _xrd(pixels, i):
    # Figure 1a. Take the median center of each colored trace column. The
    # uncalibrated multiplicative offsets on the logarithmic y axis cancel.
    color = ((18, 15, 163), (55, 173, 107), (252, 94, 94))[i]
    yy, xx = np.where((pixels[709:, 408:810] == color).all(axis=2))
    cols = np.unique(xx)
    center = np.array([np.median(yy[xx == c]) for c in cols])
    angle = 40 + 10 * (cols + 408 - 289.5) / (1352.5 - 289.5)
    relative = 10 ** ((np.min(center) - center) / 99.7)
    return PowderPattern(angle, relative, data_category="published_experiment")


def _markers(panel):
    # Only the experimental open blue circles. The smooth fit, magnons,
    # phonons and continuum are drawn in four different colors.
    mask = (panel == [30, 114, 228]).all(axis=2)
    x, y = np.mgrid[-8:9, -8:9]
    radius = np.hypot(x, y)
    ring = ((radius >= 5) & (radius <= 7.25)).astype(float) - 0.5 * (radius < 4)
    score = np.round(fftconvolve(mask.astype(float), ring, mode="same"), 1)
    yy, xx = np.where((score == maximum_filter(score, size=9)) & (score > 11))
    # Centers of adjacent measured points are separated by ~9–10 pixels.
    points = []
    for j in sorted(range(len(xx)), key=lambda j: -score[yy[j], xx[j]]):
        col, row = xx[j], yy[j]
        if all(abs(col - p[0]) > 7 for p in points):
            points.append((col, row, score[row, col]))
    col, row, strength = np.array(sorted(points)).T
    keep = (col > 130) & (col < 615)
    # Spines and tick coordinates local to the panel. Exclude the legend
    # and do not infer clipped or occluded points from an author's fit.
    loss = (col[keep] - 116.5) / 1652.5
    intensity = (590 - row[keep]) * 0.01 / 245.75
    if (
        not 48 <= len(loss) <= 53
        or np.max(np.diff(loss)) > 0.012
        or np.min(strength[keep]) < 18
        or np.min(intensity) < 0
    ):
        raise ValueError("Unreliable RIXS markers or large gap")
    return np.column_stack((loss, intensity))


def extract(document, output):
    if hashlib.sha256(document.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Expected the pinned PDF at {SOURCE}")
    import pdfplumber

    with pdfplumber.open(document) as pdf:
        xrd, rixs = _image(pdf.pages[1], 1512), _image(pdf.pages[2], 2125)
    output.mkdir(parents=True, exist_ok=False)
    probes, targets, audit = {}, {}, {}
    for i, label in enumerate(LABELS):
        scan = _xrd(xrd, i)
        primary = (41.8, 44.1)
        peaks = [
            fit_film_reflection(
                scan,
                order=6,
                window_deg=win,
                wavelength=1.5406,
                source_id=f"{label}/Fig1a",
                angle_floor_deg=0.02,
            )
            for win in (primary, (42.0, 44.25), (41.85, 43.85))
        ]
        c = np.array([p.cell.values[0] for p in peaks])
        sd = float(
            np.hypot(np.sqrt(peaks[0].cell.covariance[0, 0]), np.max(abs(c - c[0])))
        )
        probes[label] = SampleProbes(label, float(c[0]), sd, None)
        np.savetxt(
            output / f"{label}-XRD.csv",
            np.column_stack([scan.two_theta, scan.intensity]),
            header="two_theta_deg,relative_intensity",
            comments="",
            delimiter=",",
            fmt="%.12g",
        )
        targets[label] = {}
        counts = {}
        y0 = (1322, 732, 142)[i]
        for key, x0 in zip(PANELS, (2067, 3080)):
            curve = _markers(rixs[y0 : y0 + 590, x0 : x0 + 942])
            targets[label][key] = curve
            counts[key] = len(curve)
            np.savetxt(
                output / f"{label}-{key}-RIXS.csv",
                curve,
                header="loss_eV,plotted_intensity",
                comments="",
                delimiter=",",
                fmt="%.12g",
            )
        audit[label] = {
            "angle_deg": peaks[0].center_deg,
            "fwhm_deg": peaks[0].fwhm_deg,
            "apparent_c_a": float(c[0]),
            "working_sd_a": sd,
            "c_by_window": c.tolist(),
            "table_c_a": PUBLISHED[label][0],
            "xrd_trace_columns": len(scan.two_theta),
            "rixs_marker_counts": counts,
        }
    return probes, targets, audit


def evaluate(
    probes, targets, *, order=LABELS, floor=CELL_FLOOR, output=None, grid=GRID
):
    if (
        set(probes) != set(LABELS)
        or set(targets) != set(LABELS)
        or sorted(order) != sorted(LABELS)
    ):
        raise ValueError("Expected one film per substrate at both momenta")
    link = dict(zip(LABELS, order))
    arms = ("prior", "xrd")
    folds = {}
    for label in LABELS:
        first, second = [k for k in LABELS if k != label]
        weights, _ = _weights(
            probes[link[label]],
            probes[link[first]],
            probes[link[second]],
            xas_sd=XAS_SD,
            cell_floor=floor,
        )
        scores = {}
        for key in PANELS:
            a, b = [normalized_rixs(targets[k][key], grid) for k in (first, second)]
            predictions = {arm: _mix(a, b, weights[arm]) for arm in arms}
            ref = normalized_rixs(targets[label][key], grid)
            scores[key] = {arm: _score(y, ref, grid) for arm, y in predictions.items()}
            if output is not None:
                np.savetxt(
                    output / f"{label}-{key}-predictions.csv",
                    np.column_stack([grid, ref, *predictions.values()]),
                    header="loss_eV,observed_per_eV,prior,xrd",
                    comments="",
                    delimiter=",",
                    fmt="%.12g",
                )
        folds[label] = {
            "training": [first, second],
            "weight_on_second": weights["xrd"],
            "scores": scores,
        }
    aggregate = {}
    for key in PANELS:
        aggregate[key] = {
            arm: float(
                np.mean([v["scores"][key][arm]["rmse_per_eV"] for v in folds.values()])
            )
            for arm in arms
        }
    means = {arm: float(np.mean([v[arm] for v in aggregate.values()])) for arm in arms}
    return {
        "folds": folds,
        "mean_rmse_by_momentum": aggregate,
        "mean_rmse_per_eV": means,
        "rmse_gain_per_eV": means["prior"] - means["xrd"],
    }


def run(document, output):
    probes, targets, audit = extract(document, output)
    result = evaluate(probes, targets, output=output)
    controls = [
        {
            "xrd_labels": order,
            "rmse_gain_per_eV": evaluate(probes, targets, order=order)[
                "rmse_gain_per_eV"
            ],
        }
        for order in permutations(LABELS)
    ]
    rank = sum(
        row["rmse_gain_per_eV"] >= result["rmse_gain_per_eV"] - 1e-12
        for row in controls
    )
    checks = {}
    for label in LABELS:
        _, j1, s1, j2, s2 = PUBLISHED[label]
        checks[label] = {
            "J1_meV": j1,
            "J1_reported_error": s1,
            "J2_meV": j2,
            "J2_reported_error": s2,
            "table_S1_E_Sigma_meV": 4 * 1.09 * (j1 - j2),
            "table_S1_E_X_meV": 4 * 1.09 * (j1 - 2 * j2),
        }
    report = {
        "data_category": "published_experiment",
        "prediction_category": "unverified_prediction",
        "source": SOURCE,
        "document_sha256": DIGEST,
        "doi": "10.1038/s42005-024-01701-x",
        "source_kind": "digitized traces and open-circle markers from Figs. 1a and 2b,c",
        "pairing": "Substrate and film thickness in one series. No independent sample serials.",
        "acquisition": {
            "XRD": "300 K, (006) and 1.5406 Å assumed; Table 1 c is a scale check only",
            "RIXS": "Ni L edge, I21, 16 K, 154°, horizontal polarization, grazing exit, 37–41 meV",
            "Sigma": [0.25, 0.25],
            "near_X": [0.45, 0],
            "excluded": "LSAT, different beamline and temperature",
        },
        "settings": {
            "loss_eV": [0.02, 0.29],
            "step_eV": 0.002,
            "cell_floor_angstrom": CELL_FLOOR,
            "xrd_windows_deg": [[41.8, 44.1], [42.0, 44.25], [41.85, 43.85]],
            "angle_floor_deg": 0.02,
        },
        "extraction": audit,
        **result,
        "xrd_label_permutations": controls,
        "one_sided_permutation_fraction": rank / len(controls),
        "floor_sensitivity": [
            {
                "cell_floor": v,
                "rmse_gain_per_eV": evaluate(probes, targets, floor=v)[
                    "rmse_gain_per_eV"
                ],
            }
            for v in (0.025, 0.05, 0.1)
        ],
        "published_spin_wave_summary": checks,
        "limitations": [
            "Three independent film labels, not six independent observations.",
            "XAS is unavailable for LAO. The reference is the unweighted mixture of the other two films.",
            "Pixel coordinates are approximate. The authors removed the elastic contribution.",
            "The zone boundary X in Table S1 differs from the displayed near-X momentum.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.pdf, args.out_dir)
    print(report["mean_rmse_by_momentum"], report["mean_rmse_per_eV"])
    print(report["one_sided_permutation_fraction"])
