"""Plot the measured scans, differences and conditional errors from the four replays."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if __package__:
    from .index_lab6 import benchmark, read_scan
else:
    from index_lab6 import benchmark, read_scan

INK = "#172F49"
FIT = "#D14924"
TEAL = "#087F78"
MUTED = "#46627B"
PHASES = [
    ("corundum", "Al₂O₃", "#1669AB", "o"),
    ("fluorite", "CaF₂", TEAL, "s"),
    ("zincite", "ZnO", FIT, "^"),
]


def title(ax, tag, text, subtitle):
    ax.text(
        0, 1.18, tag + "    " + text, weight="bold", fontsize=14, transform=ax.transAxes
    )
    ax.text(0, 1.075, subtitle, color=MUTED, fontsize=10, transform=ax.transAxes)


def frame(ax):
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(length=3, color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE5EB", lw=0.6)


def angle_axis(ax):
    ax.set_xlabel("2θ (°)")
    ax.set_ylabel("Counts (thousands)")


def measured_fit(ax, x, y, fit, offset):
    ax.plot(x, y / 1000, ".", color=INK, ms=2.6, label="Measured")
    ax.plot(x, fit / 1000, color=FIT, lw=1.05, label="Fit")
    ax.axhline(-offset, color=MUTED, ls=":", lw=0.65)
    ax.plot(x, (y - fit) / 1000 - offset, color=TEAL, lw=0.85, label="Difference")
    ax.set_xlim(x.min(), x.max())
    angle_axis(ax)
    ax.legend(frameon=False, loc="upper right", markerscale=2, fontsize=9)


def plot(raw, lead, development, holdouts, output):
    pattern, _ = read_scan(raw)
    indexed = benchmark(raw)["doublet_grouped"]
    top = indexed["candidates"][0]
    fixed = json.loads((lead / "fixed" / "summary.json").read_text())
    dev = json.loads((development / "summary.json").read_text())["runs"]["all"]
    hold = json.loads((holdouts / "summary.json").read_text())
    runs = hold["runs"]
    if len(runs) != 7 or any(r["status"] != "completed" for r in runs.values()):
        raise ValueError("Need all seven completed CPD holdout replays")
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(
            left=0.075, right=0.973, bottom=0.11, top=0.805, wspace=0.23, hspace=0.69
        )
        fig.text(
            0.074,
            0.953,
            "MatterCU   /   Powder X-ray diffraction",
            weight="bold",
            fontsize=19,
        )
        fig.text(
            0.074,
            0.912,
            "Ten measured scans    •    One indexing standard, one structural refinement and eight weighed mixtures",
            color=MUTED,
            fontsize=11,
        )
        for ax in axes.flat:
            frame(ax)
        a, b, c, d = axes.flat
        title(
            a,
            "A",
            "LaB₆   ·   Cubic indexing",
            f"Doublet grouping   /   {indexed['assigned']} of {indexed['detected']} peaks assigned   /   a = {top['a']:.5f} Å",
        )
        a.plot(pattern.two_theta, pattern.intensity / 1000, color=INK, lw=1)
        matched = [m["observed_two_theta"] for m in top["assignments"]["matches"]]
        unassigned = top["assignments"]["unmatched_observed"]
        a.plot(
            matched,
            np.full(len(matched), -7),
            "|",
            ms=10,
            mew=1.6,
            color=TEAL,
            label="Assigned",
        )
        a.plot(
            unassigned,
            np.full(len(unassigned), -7),
            "x",
            ms=6,
            mew=1.6,
            color=FIT,
            label="Unassigned",
        )
        a.set(xlim=(10, 70.1), ylim=(-16, 1.10 * pattern.intensity.max() / 1000))
        a.legend(loc="upper right", frameon=False, fontsize=9)
        angle_axis(a)
        x, y, fit, *_ = np.loadtxt(lead / "fixed" / "fit.tsv").T
        title(
            b,
            "B",
            "PbSO₄   ·   Rietveld refinement",
            f"Fixed occupancy   /   Rwp = {fixed['rwp_percent']:.2f}%   /   Difference shifted by −4k",
        )
        measured_fit(b, x, y, fit, 4)
        x, y, _, fit, *_ = np.loadtxt(
            development / "all.csv", delimiter=",", skiprows=1
        ).T
        title(
            c,
            "C",
            "CPD 1a   ·   Development scan",
            f"Three phases   /   Rwp = {dev['rwp_percent']:.2f}%   /   Difference shifted by −4k",
        )
        measured_fit(c, x, y, fit, 4)
        title(
            d,
            "D",
            "CPD 1b–1h   ·   Composition errors",
            f"Conditional MAE = {hold['all_conditional']['mae_pp']:.2f} percentage points   /   Open symbols withheld",
        )
        d.axhline(0, lw=0.9, color=MUTED)
        handles = []
        for j, (name, label, color, marker) in enumerate(PHASES):
            handles.append(
                Line2D([], [], ls="none", color=color, marker=marker, label=label)
            )
            for i, r in enumerate(runs.values()):
                value = r["conditional_error_percentage_points"][name]
                available = (
                    next(p["mass_fraction"] for p in r["phases"] if p["name"] == name)
                    is not None
                )
                d.plot(
                    i + 0.17 * (j - 1),
                    value,
                    marker=marker,
                    ms=7,
                    mew=1.4,
                    mfc=color if available else "white",
                    mec=color,
                )
        d.set_xticks(range(len(runs)), list(runs))
        d.set(
            xlim=(-0.5, len(runs) - 0.5),
            ylim=(-6, 6.5),
            ylabel="Fitted − weighed (percentage points)",
            xlabel="Held-out mixture",
        )
        d.legend(handles=handles, ncol=3, frameon=False, loc="upper center", fontsize=9)
        fig.text(
            0.074,
            0.02,
            "Sources    GSAS-II CWInstDemo     /     IUCr PbSO₄ round robin (Hill, 1992)     /     IUCr CPD QPA round robin (Madsen et al., 2001)",
            fontsize=9,
            color=MUTED,
        )
        output.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"MatterCU-XRD-validation.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "lead", "development", "holdouts", "output"):
        parser.add_argument(key, type=Path)
    plot(**vars(parser.parse_args()))
