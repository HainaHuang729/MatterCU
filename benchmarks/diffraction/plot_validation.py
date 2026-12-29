"""Draw the powder and matched-film figures from the seven offline replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#152E43"
BLUE = "#0072B2"
TEAL = "#007D71"
ORANGE = "#CD5616"
PURPLE = "#785398"
GREY = "#576E7C"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": GREY,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.3,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.35,
    "legend.columnspacing": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
POWDER = ("zinc", "residual", "grouped", "bottles")
FILMS = (
    "oxygen_xrd",
    "oxygen_spin",
    "pr_xrd",
    "pr_dd",
    "lp_xrd",
    "lp_rixs",
    "la_xrd",
    "la_rixs",
)
TITLES = {
    "zinc": "ZnO bias on seven weighed mixtures",
    "residual": "Why mixture 1b remains withheld",
    "grouped": "Bruker LaB₆ wavelength assignment",
    "bottles": "NIST 660c  ·  bottle-held-out residuals",
    "oxygen_xrd": "La₃Ni₂O₇₋δ  ·  annealed films (0010)",
    "oxygen_spin": "Spin band  ·  film #2 at (0.06, 0)",
    "pr_xrd": "PrNiO₂  ·  reduced films (002)",
    "pr_dd": "Direct cluster  ·  LSAT at (0.25, 0.25)",
    "lp_xrd": "LaPr₂Ni₂O₇  ·  film peaks",
    "lp_rixs": "SC2  ·  held out at (0.1, 0.1)",
    "la_xrd": "La₂NiO₄  ·  12 nm films",
    "la_rixs": "STO  ·  held out at (0.25, 0.25)",
}


def _summary(root, name):
    return json.loads((root / name / "summary.json").read_text())


def _curve(root, name):
    return np.loadtxt(root / f"{name}.csv", delimiter=",", skiprows=1).T


def _legend(ax, **kw):
    return ax.legend(**kw)


def zinc(ax, root):
    rows = _summary(root, "cpd")["runs"]
    labels = [k for k in rows if k != "1a"]
    ax.axhline(0, color=GREY, lw=0.75)
    for arm, color, m, name, dx in [
        ("constant", GREY, "x", "Constant", -0.15),
        ("laboratory", ORANGE, "s", "Lab", 0.0),
        ("calibrated", BLUE, "o", "Calibrated", 0.15),
    ]:
        errors = [rows[k]["signed_errors_pp"][arm][2] for k in labels]
        ax.plot(np.arange(7) + dx, errors, m, ms=4.6, lw=0, color=color, label=name)
    ax.set_xticks(range(7), labels)
    ax.set(
        xlabel="IUCr mixture", ylabel="ZnO error (percentage points)", ylim=(-5.95, 1.6)
    )
    _legend(ax, loc="upper left", ncol=3)


def residual(ax, root):
    x, y, _, calc = _curve(root, "cpd/1b")[:4]
    use = (x >= 26.4) & (x <= 27.5)
    ax.plot(x[use], y[use], "o", color=INK, ms=2.7, label="Measured")
    ax.plot(x[use], calc[use], color=BLUE, label="Lab fit")
    ax.annotate(
        "26.96°",
        xy=(26.96, 85),
        xytext=(27.14, 79),
        color=ORANGE,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": ORANGE},
    )
    ax.set(
        xlabel="2θ (°)", ylabel="Intensity (counts)", xlim=(26.4, 27.5), ylim=(0, 98)
    )
    _legend(ax, loc="upper left")


def grouped(ax, root):
    info = _summary(root, "cubic")["bruker_indexing"]
    for i, (color, mark, text) in enumerate(
        [(BLUE, "o", "Primary"), (ORANGE, "s", "Kα₂?"), (PURPLE, "D", "Kβ?")]
    ):
        matches = {
            r["observed_deg"]: r["wavelength"] for r in info["possible_companions"]
        }
        subset = [
            r
            for r in info["original"]
            if (
                0
                if r["two_theta"] not in matches
                else 1
                if matches[r["two_theta"]] > 1.54
                else 2
            )
            == i
        ]
        x = [r["two_theta"] for r in subset]
        y = [r["prominence"] for r in subset]
        ax.vlines(x, 180, y, color=color, lw=0.7, alpha=0.7)
        ax.plot(x, y, mark, color=color, ms=4, label=f"{text} ({len(x)})")
    ax.set(
        xlabel="2θ (°)",
        ylabel="Prominence (counts)",
        yscale="log",
        ylim=(180, 7e5),
        xlim=(18, 71),
    )
    _legend(ax, ncol=3, loc="upper left")


def bottles(ax, root):
    results = _summary(root, "nist")["runs"]
    x = np.arange(1, len(results) + 1)
    ax.axhline(0, color=GREY, lw=0.75)
    for i in range(2, 11, 2):
        ax.axvspan(2 * i - 2.5, 2 * i - 0.5, color="#EFF4F7", zorder=-10)
    for key, color, m, label in [
        ("angular_a", ORANGE, "x", "Angular"),
        ("calibrated_a", BLUE, "o", "Other bottles"),
    ]:
        y = [1e6 * (r[key] - r["nist_reanalysis_a"]) for r in results.values()]
        ax.plot(x, y, m, ms=4, color=color, label=label)
    ax.set_xticks(np.arange(1.5, 21, 2), list(range(1, 11)))
    ax.set(
        xlim=(0.5, 20.5),
        ylim=(-130, 88),
        xlabel="Bottle number / 100   (a, b per bottle)",
        ylabel="a − NIST reanalysis (µÅ)",
    )
    _legend(ax, ncol=2, loc="upper left")


def _traces(ax, root, labels, lo, hi):
    for i, (name, path) in enumerate(labels):
        x, y = _curve(root, path)
        sel = (x >= lo) & (x <= hi)
        x, y = x[sel], y[sel]
        y = (y - y.min()) / np.ptp(y)
        ax.plot(
            x,
            y,
            label=name,
            color=(BLUE, ORANGE, PURPLE)[i],
            ls=("-", "--", "-.")[i],
            lw=1.05,
        )
    ax.set(
        xlim=(lo, hi), ylim=(-0.05, 1.30), xlabel="2θ (°)", ylabel="Window-scaled XRD"
    )
    _legend(ax, ncol=3, loc="upper left")


def _spectrum(ax, root, file, indices, names, mev=False):
    table = _curve(root, file)
    x = table[0] * (1000 if mev else 1)
    ax.plot(x, table[1], color=INK, label="Measured", lw=1.5)
    ax.plot(x, table[indices[1]], color=BLUE, label=names[1], lw=1.35)
    ax.plot(x, table[indices[0]], color=ORANGE, ls="--", lw=1.1, label=names[0])
    ax.set(
        xlim=(x[0], x[-1]),
        xlabel="Energy loss (meV)" if mev else "Energy loss (eV)",
        ylabel="Normalized RIXS (eV⁻¹)",
    )
    ax.set_ylim(0, max(np.max(table[i]) for i in (1, *indices)) * 1.27)
    _legend(ax, ncol=3, loc="upper left")


def film_panel(ax, root, key):
    if key == "oxygen_xrd":
        _traces(
            ax,
            root,
            [("#1", "oxygen/film1-XRD"), ("#2", "oxygen/film2-XRD")],
            42.0,
            46.4,
        )
    elif key == "oxygen_spin":
        _spectrum(
            ax,
            root,
            "oxygen/film2-spin-predictions",
            (2, 3),
            ("No shift", "c-scaled"),
            True,
        )
    elif key == "pr_xrd":
        _traces(ax, root, [(k, f"prno/{k}-XRD") for k in ("STO", "LSAT")], 52.9, 57.6)
    elif key == "pr_dd":
        _spectrum(ax, root, "prno/LSAT-dd-11", (2, 3), ("Fixed", "XRD volume"))
    elif key == "lp_xrd":
        _traces(
            ax,
            root,
            [(k, f"lpno/{k}-XRD") for k in ("Insulator", "SC2", "Metal")],
            24.2,
            27.2,
        )
    elif key == "lp_rixs":
        _spectrum(ax, root, "lpno/SC2-predictions", (3, 5), ("XAS", "XAS + XRD"))
    elif key == "la_xrd":
        _traces(
            ax, root, [(k, f"la214/{k}-XRD") for k in ("STO", "NGO", "LAO")], 41.8, 44.1
        )
    elif key == "la_rixs":
        _spectrum(
            ax, root, "la214/STO-Sigma-predictions", (2, 3), ("Equal", "XRD"), True
        )
    else:
        raise ValueError(f"Unknown panel {key}")


def draw(root, output):
    output.mkdir(parents=True, exist_ok=False)
    with plt.rc_context(STYLE):
        for name, keys in (("calibrated", POWDER), ("paired", FILMS)):
            fig, axes = plt.subplots(
                len(keys) // 2, 2, figsize=(8.0, 1.19 * len(keys)), layout="constrained"
            )
            for i, (ax, key) in enumerate(zip(axes.flat, keys)):
                if key in POWDER:
                    (zinc, residual, grouped, bottles)[i](ax, root)
                else:
                    film_panel(ax, root, key)
                ax.set_title(
                    f"{chr(65 + i)}    {TITLES[key]}",
                    fontsize=9,
                    weight="bold",
                    loc="left",
                    pad=7,
                )
            for ext in ("png", "pdf"):
                fig.savefig(output / f"{name}.{ext}", dpi=300)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    draw(args.results, args.out_dir)
