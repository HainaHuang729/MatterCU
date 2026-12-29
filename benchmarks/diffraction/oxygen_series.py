"""Two explicitly numbered La3Ni2O7−δ films, Zhong et al., Figs. 1b, 2f,g and 3a."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit

from mattercu.diffraction import PowderPattern, fit_film_reflection

SOURCE = (
    "https://cpl.iphy.ac.cn/en/article/pdf/preview/10.1088/0256-307X/43/6/060717.pdf"
)
DIGEST = "cef739c187c90169621d9a4cddab1ec38cf829c609580cea1acff7c04e091e65"
LABELS = ("#1", "#2")
WINDOWS = {
    6: (24.2, 27.6),
    8: (33.4, 36.7),
    10: (42.0, 46.4),
    12: (51.0, 55.5),
    14: (61.0, 65.0),
    16: (71.0, 74.0),
}


def _extract(pages, j):
    # Vector coordinates in PDF points, positive downward. Fig. 1b uses
    # staggered traces. Do not compare intensities across different offsets.
    black, blue = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    segments = pages[2].curves[slice(12, 15) if j == 0 else slice(3, 12)]
    spin = pages[4].curves[1 - j]
    if any(
        tuple(curve["stroking_color"]) != (black, blue)[j]
        for curve in [*segments, spin]
    ):
        raise ValueError("Unexpected sample color or path order")
    x, y = np.vstack([row["pts"] for row in segments]).T
    angle = 20 + (x - 279.9877) * 60 / (469.3644 - 279.9877)
    use = (angle >= 20) & (angle <= 80) & (y >= 64.0)
    xrd = np.column_stack([angle[use], (141.217, 115.994)[j] - y[use]])
    # Full measured high-statistics line in Fig. 3a, including the elastic tail.
    x, y = np.array(spin["pts"]).T
    loss = (x - 123.1146) * 0.4 / (261.0746 - 77.1244)
    use = (loss >= -0.10) & (loss <= 0.30)
    rixs = np.column_stack([loss[use], 197.171 - y[use]])
    # Fig. 2f,g. Use only open square markers of the extracted component.
    # Omit endpoints clipped by the panel and intervals with missing points.
    origin = (215.1798, 306.1936)[j]
    x, y = np.array(
        [
            ((r["x0"] + r["x1"]) / 2, (r["top"] + r["bottom"]) / 2)
            for r in pages[3].rects
            if abs(r["width"] - 3.091) < 0.006
            and abs(r["height"] - 3.091) < 0.006
            and origin - 3 < r["x0"] < origin + 78
            and r["top"] > 210
        ]
    ).T
    loss = 1 + (x - origin) / 64.688
    use = (loss >= 1.35) & (loss <= 1.8)
    markers = np.column_stack([loss[use], (286.4307 - y[use]) / 1.1089])
    if (
        len(xrd) != (1499, 1486)[j]
        or len(rixs) != 60
        or len(markers) != 17
        or np.max(np.diff(markers[:, 0])) > 0.028
        or np.any(np.diff(markers[:, 0]) <= 0)
        or not np.all((np.diff(rixs[:, 0]) > 0) & (np.diff(rixs[:, 0]) < 0.007))
    ):
        raise ValueError(
            f"Check figure paths and version {len(xrd), len(rixs), len(markers)}"
        )
    return xrd, rixs, markers


def _lines(xrd, label):
    scan = PowderPattern(*xrd.T, data_category="published_experiment")
    accepted, rejected = {}, {}
    for order, window in WINDOWS.items():
        try:
            peak = fit_film_reflection(
                scan,
                order=order,
                window_deg=window,
                wavelength=1.5406,
                source_id=f"Fig1b/{label}/00{order}",
                angle_floor_deg=0.04,
            )
        except ValueError as exc:
            rejected[order] = str(exc)
            continue
        if peak.height < 5 * peak.rms:
            rejected[order] = "Peak height below five residual RMS"
            continue
        accepted[order] = {
            "two_theta_deg": peak.center_deg,
            "apparent_c_a": float(peak.cell.values[0]),
            "working_sd_a": float(np.sqrt(peak.cell.covariance[0, 0])),
            "height": peak.height,
            "residual_rms": peak.rms,
            "width_deg": peak.fwhm_deg,
        }
    return accepted, rejected


def _gauss(x, center, width, area):
    return (
        area * np.exp(-0.5 * ((x - center) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    )


def _dd(markers):
    params, cov = curve_fit(
        _gauss,
        *markers.T,
        p0=[1.6, 0.11, 8.0],
        bounds=([1.35, 0.015, 0.0], [1.8, 0.35, np.inf]),
    )
    return {
        "center_eV": float(params[0]),
        "width_sd_eV": float(params[1]),
        "area": float(params[2]),
        "fit_sd": np.sqrt(np.diag(cov)).tolist(),
    }


def _shape(curve, grid, scale):
    x, y = curve.T
    if not 0 < scale or grid[0] / scale < x[0] or grid[-1] / scale > x[-1]:
        raise ValueError("Missing common energy interval")
    intensity = np.interp(grid / scale, x, y)
    if intensity.min() < 0 or not trapezoid(intensity, grid) > 0:
        raise ValueError("Expected a positive spectrum")
    return intensity / trapezoid(intensity, grid)


def predict(training, training_dd, ratio):
    """Freeze predictions from one film and the XRD c ratio only."""
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid length ratio")
    grid = np.linspace(0.040, 0.120, 41)
    curves = {}
    for arm, s in (("no_shift", 1.0), ("c_scaled", ratio)):
        curves[arm] = {
            "spin_per_eV": _shape(training, grid, s**-10),
            "dd_center_eV": training_dd["center_eV"] * s**-5,
            "dd_width_eV": training_dd["width_sd_eV"] * s**-5,
            "dd_area": training_dd["area"],
        }
    return grid, curves


def _score(curves, grid, spin, markers, output):
    target = _shape(spin, grid, 1.0)
    actual = _dd(markers)
    loss, obs = markers.T
    dd_curves = []
    scores = {}
    for name, value in curves.items():
        model = _gauss(
            loss, value["dd_center_eV"], value["dd_width_eV"], value["dd_area"]
        )
        dd_curves.append(model)
        scores[name] = {
            "spin_rmse_per_eV": float(
                np.sqrt(np.mean((target - value["spin_per_eV"]) ** 2))
            ),
            "dd_center_error_meV": 1000 * (value["dd_center_eV"] - actual["center_eV"]),
            "dd_rmse_arb": float(np.sqrt(np.mean((obs - model) ** 2))),
        }
    if output:
        for name, table in [
            ("spin", [grid, target, *[s["spin_per_eV"] for s in curves.values()]]),
            ("dd", [loss, obs, *dd_curves]),
        ]:
            np.savetxt(
                str(output) + f"-{name}-predictions.csv",
                np.column_stack(table),
                delimiter=",",
                header="loss_eV,observed,no_shift,c_scaled",
                comments="",
                fmt="%.12g",
            )
    return scores


def run(document, output):
    if hashlib.sha256(document.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Expected the pinned open-access article at {SOURCE}")
    import pdfplumber

    with pdfplumber.open(document) as doc:
        data = {label: _extract(doc.pages, j) for j, label in enumerate(LABELS)}
        # Published independent display of the authors' fit areas, Fig. 2h.
        bars = [
            (291.9762 - doc.pages[3].lines[i]["bottom"]) * 10 / (291.9762 - 253.1636)
            for i in (165, 169)
        ]
    lines = {k: _lines(v[0], k) for k, v in data.items()}
    common = sorted(set.intersection(*(set(pair[0]) for pair in lines.values())))
    if len(common) < 2:
        raise ValueError("Insufficient common resolved film orders")
    output.mkdir(parents=True, exist_ok=False)
    films = {}
    for j, label in enumerate(LABELS):
        accepted, rejected = lines[label]
        a = np.array([accepted[n]["apparent_c_a"] for n in common])
        sd = np.array([accepted[n]["working_sd_a"] for n in common])
        xrd, spin, dd = data[label]
        for name, table, header in [
            ("XRD", xrd, "two_theta_deg,plotted_height"),
            ("RIXS", spin, "loss_eV,plotted_intensity"),
            ("dd", dd, "loss_eV,extracted_component"),
        ]:
            np.savetxt(
                output / f"film{j + 1}-{name}.csv",
                table,
                delimiter=",",
                header=header,
                comments="",
                fmt="%.12g",
            )
        films[label] = {
            "anneal": ("300 °C 30 min", "400 °C 60 min")[j],
            "accepted": accepted,
            "rejected": rejected,
            "c_a": float(np.mean(a)),
            "working_sd_a": float(np.hypot(np.std(a, ddof=1), np.sqrt(np.mean(sd**2)))),
            "spin_points": len(spin),
            "dd_marker_points": len(dd),
            "dd_fit": _dd(dd),
            "fig_2h_approximate_area": bars[j],
        }
    scores = {}
    for j, test in enumerate(LABELS):
        train = LABELS[1 - j]
        ratios = {"mean": films[test]["c_a"] / films[train]["c_a"]}
        ratios.update(
            {
                str(n): lines[test][0][n]["apparent_c_a"]
                / lines[train][0][n]["apparent_c_a"]
                for n in common
            }
        )
        rows = {}
        for key, ratio in ratios.items():
            grid, curves = predict(data[train][1], films[train]["dd_fit"], ratio)
            rows[key] = _score(
                curves,
                grid,
                *data[test][1:],
                output / f"film{j + 1}" if key == "mean" else None,
            )
        scores[test] = {"training": train, "ratios": ratios, "scores": rows}
    mean = {
        arm: {
            metric: float(
                np.mean([v["scores"]["mean"][arm][metric] for v in scores.values()])
            )
            for metric in ("spin_rmse_per_eV", "dd_rmse_arb")
        }
        for arm in ("no_shift", "c_scaled")
    }
    report = {
        "source": SOURCE,
        "sha256": DIGEST,
        "doi": "10.1088/0256-307X/43/6/060717",
        "data_category": "published_experiment",
        "prediction_category": "unverified_prediction",
        "pairing": "Same numbered LAO films #1 and #2, Figs. 1b, 2f,g, 3a. As-grown reference excluded.",
        "source_kind": "Published vector curves and square markers. No raw detector counts.",
        "settings": {
            "XRD": "Fig. 1b, five unit cells on LAO, Cu Kα1 1.5406 Å, temperature unspecified",
            "spin": "Fig. 3a, ID32, 20 K, pi, 856.4 eV, 90 deg, q=(0.06,0), ~32 meV",
            "dd": "Fig. 2f,g, ID32, 20 K, pi, 856.7 eV, 150 deg. Caption 23 deg, text 20 deg incidence.",
            "angle_floor_deg": 0.04,
            "windows_deg": WINDOWS,
            "orders": common,
            "working_sd": "Across-order sample SD and RMS of per-line uncertainties in quadrature.",
            "test": "40–120 meV area-normalized spin shape and 1.35–1.8 eV flux-scaled dd markers",
        },
        "films": films,
        "folds": scores,
        "mean": mean,
        "delta_c_2_minus_1_a": films["#2"]["c_a"] - films["#1"]["c_a"],
        "working_sd_delta_a": float(
            np.hypot(*(v["working_sd_a"] for v in films.values()))
        ),
        "limitations": [
            "The matched preparation difference is small relative to the working errors.",
            "Whole-c scaling by -10 (spin) and -5 (dd) is a sensitivity test only.",
            "The unit cell does not identify the apical bond length or oxygen occupancy.",
            "Fig. 3a includes an elastic tail. Fig. 2f,g are author-separated components of other scans.",
            "The two transfer directions share samples. No inference of significance.",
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
    result = run(args.pdf, args.out_dir)
    print(result["delta_c_2_minus_1_a"], result["working_sd_delta_a"])
    print(result["mean"])
