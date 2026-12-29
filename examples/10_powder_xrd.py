"""Synthetic NdNiO2 profile with one deliberate extra line, for issue #34.

Run from the repository after installing mattercu[diffraction]. The CIF supplies
a crystal model. All profile intensities, noise and the extra line are simulated.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from mattercu.diffraction import (
    PowderPattern,
    PowderStructure,
    fit_profile,
    match_peaks,
    powder_reflections,
    simulate_pattern,
)


def main(out: Path):
    cif = Path(__file__).resolve().parents[1] / "data" / "structures" / "NdNiO2.cif"
    structure = PowderStructure.from_cif(cif)
    x = np.linspace(10.0, 90.0, 4001)
    model = simulate_pattern(structure, x, scale=0.001, zero_deg=0.143, fwhm_deg=0.178, background=17.0)
    noise = np.random.default_rng(134).normal(size=len(x))
    extra = 35 * np.exp(-0.5 * ((x - 17.5) / 0.08) ** 2)
    data = PowderPattern(x, model.intensity + noise + extra, np.ones_like(x), data_category="synthetic")
    fit = fit_profile(structure, data)
    # Local maxima above a user-chosen prominence, in intensity units.
    measured, _ = find_peaks(data.intensity, prominence=10.0)
    corrected = x[measured] - fit.parameters["zero_deg"]
    assignment = match_peaks(corrected, powder_reflections(structure), tolerance_deg=0.06)
    print("Matching peaks", len(assignment.matches))
    print("Unmatched positions after zero correction (deg)", assignment.unmatched_observed)
    print("Fitted parameters", fit.parameters)
    print("Warnings", fit.warnings, "at measured angles (deg)", fit.residual_peaks_deg)
    out.mkdir(parents=True, exist_ok=False)
    data.write(out / "ndnio2.xye")

    blue, orange, ink = "#0072B2", "#B54A00", "#223042"
    fig = plt.figure(figsize=(7.2, 4.65))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.42, 1],
        top=0.82,
        bottom=0.12,
        left=0.105,
        right=0.97,
        hspace=0.62,
        wspace=0.32,
    )
    full, residual, zoom = (
        fig.add_subplot(grid[0, :]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    )
    fig.text(0.035, 0.94, r"NdNiO$_2$  /  Synthetic powder XRD", weight="bold", fontsize=13, color=ink)
    fig.text(
        0.035,
        0.89,
        "Single-phase fit with an injected peak at 17.50°      "
        + rf"$\lambda$ = 1.5406 Å      $R_{{\rm wp}}$ = {fit.rwp_percent:.2f}%",
        fontsize=9,
        color=ink,
    )
    for ax, letter, title in (
        (full, "A", "Full pattern"),
        (residual, "B", "Residuals across the scan"),
        (zoom, "C", "Unexplained peak"),
    ):
        ax.set_title(letter + "    " + title, fontsize=9, loc="left", color=ink, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, length=3, color=ink)
        ax.set_xlabel(r"$2\theta$ (°)", fontsize=8, labelpad=2)
        ax.set_xlim(10, 90)
    full.plot(x, data.intensity, ".", ms=2.0, color=ink, label="Synthetic data")
    full.plot(x, fit.calculated, color=blue, lw=0.95, label="Fitted profile")
    full.set_ylabel("Intensity (a.u.)", fontsize=8)
    full.set_ylim(-100, 4300)
    full.legend(loc="upper right", fontsize=8, frameon=False, ncol=2, markerscale=2.5)
    residual.plot(x, fit.residual, lw=0.55, color=ink)
    residual.axhline(5, color=orange, lw=0.9, ls="--")
    residual.text(89, 7.5, r"$5\sigma$ threshold", color=orange, fontsize=7, ha="right")
    residual.set_ylabel("Data − fit (a.u.)", fontsize=8)
    residual.set_ylim(-6, 41)
    residual.annotate(
        "17.50°",
        xy=(17.5, 35),
        xytext=(32, 31),
        color=orange,
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": orange},
    )
    window = abs(x - 17.5) <= 0.5
    zoom.plot(x[window], data.intensity[window], "o", ms=2.7, color=ink)
    zoom.plot(x[window], fit.calculated[window], color=blue, lw=1.3)
    zoom.fill_between(
        x[window], fit.calculated[window], data.intensity[window], color=orange, alpha=0.13
    )
    zoom.set_xlim(17, 18)
    zoom.set_ylim(0, 60)
    zoom.set_ylabel("Intensity (a.u.)", fontsize=8)
    fig.savefig(out / "ndnio2-xrd.png", dpi=300)
    fig.savefig(out / "ndnio2-xrd.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory for the synthetic XYE data and plot.")
    main(parser.parse_args().out)
