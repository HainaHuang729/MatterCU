"""Recover plotted numeric coordinates from one pinned published vector figure."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid

from mattercu.diffraction import PowderPattern, fit_film_reflection

SOURCE = "https://arxiv.org/pdf/2604.14701v2#page=3"
DIGEST = "ebd6a41fd878386701db3cba3e583ba2b3799e8a921f89bd6e21109cf49e0563"
SAMPLES = ("Insulator", "SC2", "Metal")
# Zero-based paths on page three, in sample order. Do not include SC1.
XRD = (1425, 1421, 1419)
RIXS = (1043, 1052, 1061)
XAS_START = (469, 364, 259)
XAS_STOP = (573, 468, 363)
COLORS = ((0.9, 0.0, 0.0), (0.0, 0.0, 0.9), (0.0, 0.5, 0.0))
WINDOWS = ((24.2, 27.2), (24.0, 27.0), (24.5, 27.3), (24.8, 26.8))
GRID = np.linspace(0.25, 2.2, 196)


@dataclass(frozen=True)
class SampleProbes:
    label: str
    c: float
    c_sd: float
    xas_centroid: float | None


def _visible(x, y, start, stop):
    use = (x >= start) & (x <= stop)
    xx, ii = np.unique(x[use], return_index=True)
    return np.column_stack((xx, y[use][ii]))


def _curves(paths, i):
    for j in [XRD[i], RIXS[i], XAS_START[i] - 1]:
        if tuple(paths[j]["stroking_color"]) != COLORS[i] or paths[j].get("dash"):
            raise ValueError("Unexpected sample color, polarization or path order")
    # Page coordinates in points. Linear axis endpoints from the vector
    # spines and printed ticks. Preserve vertical offsets in Fig. 3f.
    x, y = np.asarray(paths[XRD[i]]["pts"]).T
    angle = 23 + (x - 337.8148) * 6 / (387.0897 - 337.8148)
    intensity = (267.8194 - y) * 600 / (267.8194 - 215.3158)
    # Exclude the clipped substrate peak and off-panel drawing commands.
    xrd = _visible(angle, intensity, 23.0, 27.4)
    x, y = np.asarray(paths[RIXS[i]]["pts"]).T
    loss = (x - 194.6436) * 3.5 / (293.0624 - 194.6436) - 0.5
    measured = ((128.3477, 200.2569, 272.1662)[i] - y) * 4 / 71.9092
    rixs = _visible(loss, measured, -0.5, 3.0)
    # Centers of the measured circular markers in the grazing-incidence
    # series. The dashed calculated XAS curves are physically separate paths.
    markers = paths[XAS_START[i] : XAS_STOP[i]]
    if any(
        abs(m["width"] - 1.785825) > 0.001 or abs(m["height"] - 1.785825) > 0.001
        for m in markers
    ):
        raise ValueError("Unexpected XAS marker geometry")
    x, y = np.array(
        [((m["x0"] + m["x1"]) / 2, (m["top"] + m["bottom"]) / 2) for m in markers]
    ).T
    xas = _visible(850 + (x - 71.6201) * 6 / 98.4188, 157.1114 - y, 850.0, 856.0)
    if (len(xrd), len(xas), len(rixs)) != (
        (209, 60, 340),
        (206, 60, 331),
        (209, 60, 342),
    )[i]:
        raise ValueError(
            "Unexpected panel point count. Check paper and pdfplumber version."
        )
    if (
        not np.all((0 <= xrd[:, 1]) & (xrd[:, 1] <= 600))
        or not np.all((0 <= rixs[:, 1]) & (rixs[:, 1] <= 4))
        or np.max(np.diff(rixs[:, 0])) > 0.05
        or np.max(np.diff(xas[:, 0])) > 0.12
    ):
        raise ValueError("Off-panel intensities or large gaps in extracted spectra")
    return xrd, xas, rixs


def on_grid(curve, grid):
    x, y = curve.T
    if (
        x[0] > grid[0]
        or x[-1] < grid[-1]
        or np.any(np.diff(x) <= 0)
        or not np.isfinite(curve).all()
    ):
        raise ValueError("Interpolate only on measured support")
    return np.interp(grid, x, y)


def normalized_rixs(curve, grid=GRID):
    y = on_grid(curve, grid)
    if np.any(y < 0) or trapezoid(y, grid) <= 0:
        raise ValueError("Expected nonnegative RIXS with positive integrated intensity")
    return y / trapezoid(y, grid)


def xas_centroid(curve):
    x = np.linspace(850.2, 855.8, 113)
    y = on_grid(curve, x)
    y -= np.linspace(y[0], y[-1], len(y))
    if trapezoid(y, x) <= 0:
        raise ValueError("Nonpositive XAS area")
    return float(trapezoid(x * y, x) / trapezoid(y, x))


def extract(document, output):
    if hashlib.sha256(document.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Expected the unmodified PDF at {SOURCE}")
    import pdfplumber

    with pdfplumber.open(document) as pdf:
        paths = pdf.pages[2].curves
        if len(paths) != 1449:
            raise ValueError("Unexpected vector path count")
        raw = [_curves(paths, i) for i in range(3)]
    output.mkdir(parents=True, exist_ok=False)
    observations, targets, audit = {}, {}, {}
    for i, (label, (xrd, xas, rixs)) in enumerate(zip(SAMPLES, raw)):
        for kind, table, header in (
            ("XRD", xrd, "two_theta_deg,stacked_intensity_au"),
            ("XAS", xas, "incident_energy_eV,marker_height_points"),
            ("RIXS", rixs, "loss_eV,plotted_intensity_au"),
        ):
            np.savetxt(
                output / f"{label}-{kind}.csv",
                table,
                header=header,
                delimiter=",",
                comments="",
                fmt="%.12g",
            )
        scan = PowderPattern(*xrd.T, data_category="published_experiment")
        fits = [
            fit_film_reflection(
                scan,
                order=6,
                window_deg=window,
                wavelength=1.5406,
                source_id=f"{label}/Fig3f",
                angle_floor_deg=0.02,
            )
            for window in WINDOWS
        ]
        peak = fits[0]
        values = np.array([fit.cell.values[0] for fit in fits])
        spread = float(np.max(np.abs(values - values[0])))
        sd = float(np.hypot(np.sqrt(peak.cell.covariance[0, 0]), spread))
        observations[label] = SampleProbes(
            label, float(values[0]), sd, xas_centroid(xas)
        )
        targets[label] = rixs
        audit[label] = {
            "paths": {
                "XRD": XRD[i],
                "XAS_markers_half_open": [XAS_START[i], XAS_STOP[i]],
                "RIXS": RIXS[i],
            },
            "points": {"XRD": len(xrd), "XAS": len(xas), "RIXS": len(rixs)},
            "angle_deg": peak.center_deg,
            "local_center_sd_deg": peak.local_center_sd_deg,
            "fwhm_deg": peak.fwhm_deg,
            "height": peak.height,
            "rms": peak.rms,
            "background_midpoint": peak.background_midpoint,
            "background_slope": peak.background_slope,
            "c_by_window": values.tolist(),
            "window_shift_a": spread,
            "apparent_c_a": float(values[0]),
            "working_sd_a": sd,
            "xas_centroid_eV": observations[label].xas_centroid,
        }
    return observations, targets, audit
