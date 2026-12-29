"""Test a strain-to-energy hypothesis on Gao's paired PrNiO2 source tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter1d

from mattercu.diffraction import PowderPattern, fit_film_reflection

if __package__:
    from . import prnio2_cluster
else:
    import prnio2_cluster

DATA = "https://doi.org/10.6084/m9.figshare.26003392.v1"
PAPER = "https://doi.org/10.1038/s41467-024-49940-4"
PDF = "https://publications.diamond.ac.uk/pubman/downloadpublicationdocument?publicationDocumentId=12807"
ARCHIVE_DIGEST = "d4da72214199f7196573c5b2dc63172643c81ba06f105e7e703e9955bdcba138"
PDF_DIGEST = "f60942f145b5bfe1c569c136b13dda88652ea24a5c66ff84c4ffb7c45a93fdea"
ROOT = "NatCommun_PNO_2024/"
LABELS = ("STO", "LSAT")
# Published momenta from Fig. 2, in reciprocal lattice units. CSV column
# numbers are zero based. The STO headers alone are ambiguous.
H0 = (0.47, 0.44, 0.40, 0.36, 0.31, 0.26, 0.20, 0.14)
HH = (0.33, 0.31, 0.28, 0.25, 0.22, 0.18, 0.14, 0.10)
MOMENTA = [(h, 0) for h in H0] + [(h, h) for h in HH]
COLUMNS = [*range(9, 17), *range(8)]
BANDS = ((110, 350), (90, 320), (120, 350), (150, 350))


def _table(archive, name):
    text = archive.read(ROOT + name + ".csv").decode("utf-8-sig")
    header = next(csv.reader(io.StringIO(text)))
    return header, np.genfromtxt(io.StringIO(text), delimiter=",", skip_header=1).T


def _verify_mapping(document, spectra):
    """Check the file identity against black markers in every published panel."""
    import pdfplumber

    if hashlib.sha256(document.read_bytes()).hexdigest() != PDF_DIGEST:
        raise ValueError(f"Expected the pinned publisher PDF at {PDF}")
    with pdfplumber.open(document) as doc:
        paths = doc.pages[2].curves
        x, y = np.array(
            [
                ((p["x0"] + p["x1"]) / 2, (p["top"] + p["bottom"]) / 2)
                for p in paths
                if abs(p["width"] - 1.166) < 0.01 and abs(p["height"] - 1.166) < 0.01
            ]
        ).T
    checks = []
    for row, y0 in enumerate((105.65, 153.15, 210.55, 258.15)):
        label = LABELS[row // 2]
        labels, table = spectra[label]
        energy = table[-1]
        for col in range(8):
            x0 = 124.04 + 49.83 * col
            meV = (x - x0) / 0.106
            use = (meV > 60) & (meV < 300) & (y <= y0) & (y > y0 - 45.1)
            # Compare one intensity per observed loss. Some circles include
            # duplicate stroke and fill paths. The result is scale invariant.
            index = np.argmin(abs(energy[:, None] - meV[use]), axis=0)
            unique = np.unique(index)
            marker = np.array([np.mean(y0 - y[use][index == i]) for i in unique])
            correlations = np.array(
                [np.corrcoef(marker, v[unique])[0, 1] for v in table[:-1]]
            )
            best, runner_up = np.argsort(correlations)[-2:][::-1]
            pos = col + 8 * (row % 2)
            if (
                len(unique) < 20
                or best != COLUMNS[pos]
                or correlations[best] < 0.9999
                or correlations[best] - correlations[runner_up] < 1e-4
            ):
                raise ValueError("Ambiguous panel-to-CSV mapping")
            checks.append(
                {
                    "label": label,
                    "panel": "2" + "abcd"[row],
                    "q": MOMENTA[pos],
                    "column": int(best),
                    "header": labels[best],
                    "points": len(unique),
                    "correlation": float(correlations[best]),
                    "runner_up": float(correlations[runner_up]),
                }
            )
    return checks


def _substrate(scan, order):
    # LSAT is sampled too coarsely for an independent two-parameter
    # resolution fit. Use a local centroid on both substrates.
    x, y = scan.two_theta, scan.intensity
    guess = 22.85 if order == 1 else 46.7
    center = x[np.argmax(np.where(abs(x - guess) < 0.5, y, -np.inf))]
    dx = abs(x - center)
    core = dx < 0.125
    base = np.median(y[(dx < 0.235) & ~core])
    theta2 = float(np.average(x[core], weights=np.maximum(0.0, y[core] - base)))
    return {
        "two_theta_deg": theta2,
        "spacing_a": float(order * 1.5406 / (2 * np.sin(np.deg2rad(theta2 / 2)))),
    }


def _xrd(archive, output):
    names, table = _table(archive, "XRD")
    result = {}
    for i, label in zip((2, 6), LABELS):
        if (
            names[i] != f"PNO112_{label}_Intensity"
            or names[i + 1] != f"PNO112_{label}_2Theta"
        ):
            raise ValueError("Require reduced PrNiO2 on matching substrate")
        y, x = table[i : i + 2]
        scan = PowderPattern(x, y, data_category="published_experiment")
        hits = {}
        for order, win in ((1, (25.0, 28.9)), (2, (52.9, 57.6))):
            peak = fit_film_reflection(
                scan,
                order=order,
                window_deg=win,
                wavelength=1.5406,
                source_id=f"PNO112_{label}/00{order}",
                angle_floor_deg=0.02,
            )
            hits[f"film_00{order}"] = {
                "two_theta_deg": peak.center_deg,
                "fwhm_deg": peak.fwhm_deg,
                "apparent_c_a": float(peak.cell.values[0]),
                "local_sd_a": float(np.sqrt(peak.cell.covariance[0, 0])),
                "height": peak.height,
                "midpoint_background": peak.background_midpoint,
                "slope": peak.background_slope,
                "window_deg": win,
            }
            hits[f"substrate_00{order}"] = _substrate(scan, order)
        result[label] = hits
        np.savetxt(
            output / f"{label}-XRD.csv",
            np.column_stack([x, y]),
            delimiter=",",
            comments="",
            header="two_theta_deg,intensity",
            fmt="%.12g",
        )
    return result


def _shape(energy, intensity, grid, factor, fwhm, common):
    """Area-normalized loss density on the common measured support, in 1/eV."""
    if (
        factor <= 0
        or common < factor * fwhm
        or not np.all(np.isfinite(intensity))
        or not np.isfinite(energy).all()
        or not np.all(np.diff(energy) > 0)
        or not np.allclose(np.diff(energy), np.median(np.diff(energy)), rtol=0.01)
    ):
        raise ValueError("Invalid spectrum, loss scale or common resolution")
    step = np.median(np.diff(energy))
    extra = np.sqrt(common**2 - (fwhm * factor) ** 2)
    sigma = extra / (np.sqrt(8 * np.log(2)) * step * factor)
    if (
        grid[0] / factor < energy[0] + 4 * sigma * step
        or grid[-1] / factor > energy[-1] - 4 * sigma * step
    ):
        raise ValueError("Missing measured support")
    signal = gaussian_filter1d(intensity, sigma) if sigma else intensity
    y = np.interp(grid / factor, energy, signal) / factor
    if np.any(y < 0) or trapezoid(y, grid) <= 0:
        raise ValueError("Invalid band intensity")
    return y / trapezoid(y, grid / 1000)


def _test(train, test, scales, band, *, resolution=(34.0, 34.0, 40.0)):
    # No model inputs come from test intensities. Normalization occurs
    # separately on each spectrum for this shape-only comparison.
    grid = np.arange(band[0], band[1] + 1, 5.0)
    predictions = {
        name: _shape(*train, grid, s, resolution[0], resolution[2])
        for name, s in scales.items()
    }
    observed = _shape(*test, grid, 1.0, resolution[1], resolution[2])
    scores = {}
    for name, prediction in predictions.items():
        error = prediction - observed
        scores[name] = {
            "rmse_per_eV": float(np.sqrt(np.mean(error**2))),
            "centroid_error_meV": float(trapezoid(grid * error, grid / 1000)),
        }
    return scores, np.column_stack([grid, observed, *predictions.values()])


def _average(rows):
    return {
        name: {
            "mean_rmse_per_eV": float(np.mean([v[name]["rmse_per_eV"] for v in rows])),
            "centroid_mae_meV": float(
                np.mean([abs(v[name]["centroid_error_meV"]) for v in rows])
            ),
        }
        for name in rows[0]
    }


def _scale(a_ratio, alt_ratio):
    return {
        "no_shift": 1.0,
        "inverse_tenth": a_ratio**-10,
        "linear_theory": 1.0 - 7.8 * (a_ratio - 1),
        "half_transferred": ((1 + a_ratio) / 2) ** -10,
        "different_order": alt_ratio**-10,
    }


def _spin_wave(j1, j2):
    # Supplementary Note 5. S=1/2, Zc=1.18. No fit to either intensity table.
    u, v = np.cos(2 * np.pi * np.array(MOMENTA)).T
    a = j1 - j2 * (1 - u * v)
    b = j1 * (u + v) / 2
    return 2 * 1.18 * np.sqrt(a * a - b * b)


def run(archive_path, document, output):
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != ARCHIVE_DIGEST:
        raise ValueError(f"Expected Gao's original archive at {DATA}")
    with ZipFile(archive_path) as archive:
        raw = {k: _table(archive, f"PNO_{k}_Sigma_BNL") for k in LABELS}
        audit = _verify_mapping(document, raw)
        output.mkdir(parents=True, exist_ok=False)
        cells = _xrd(archive, output)
        # Only this π momentum coincides exactly. The (0.46,0) and
        # (0.48,0) spectra differ in momentum and remain excluded.
        pi_names = {}
        pi_names["STO"], sto = _table(archive, "PNO_STO_Pi_Diamond")
        pi_names["LSAT"], lsat = _table(archive, "PNO_LSAT_Pi_Diamond")
    cluster = prnio2_cluster.evaluate(cells, audit, raw, output)
    # Preserve the source column, original grid and unscaled experimental
    # intensities for every matched spectrum. Loss is in meV throughout.
    with (output / "matched_rixs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "film",
                "beamline",
                "polarization",
                "h",
                "k",
                "source_column_zero_based",
                "source_header",
                "loss_meV",
                "intensity",
            ]
        )
        for match in audit:
            label, col = match["label"], match["column"]
            table = raw[label][1]
            writer.writerows(
                [label, "SIX", "sigma", *match["q"], col, match["header"], e, y]
                for e, y in zip(table[-1], table[col])
            )
        for label, table, col, loss in (("STO", sto, 0, 1), ("LSAT", lsat, 9, -1)):
            writer.writerows(
                [label, "I21", "pi", 0.25, 0.25, col, pi_names[label][col], e * 1000, y]
                for e, y in zip(table[loss], table[col])
            )
    ratios = [
        cells["LSAT"][key]["spacing_a"] / cells["STO"][key]["spacing_a"]
        for key in ("substrate_002", "substrate_001")
    ]
    factors = _scale(*ratios)
    results = {}
    for first, second in (LABELS, LABELS[::-1]):
        train, test = raw[first][1], raw[second][1]
        scales = factors if first == "STO" else {k: 1 / v for k, v in factors.items()}
        out = {}
        for band in BANDS:
            rows = []
            for i, (q, col) in enumerate(zip(MOMENTA, COLUMNS)):
                scores, curves = _test(
                    (train[-1], train[col]), (test[-1], test[col]), scales, band
                )
                rows.append(scores)
                if band == BANDS[0]:
                    np.savetxt(
                        output / f"{first}-to-{second}-{i:02d}.csv",
                        curves,
                        delimiter=",",
                        header="loss_meV,observed_per_eV," + ",".join(scales),
                        comments="",
                        fmt="%.12g",
                    )
            out[str(band)] = {"mean": _average(rows)}
            if band == BANDS[0]:
                out[str(band)].update(
                    per_q=rows, h0=_average(rows[:8]), hh=_average(rows[8:])
                )
        results[first + "_to_" + second] = out
    pi_scores, table = _test(
        (1000 * sto[1], sto[0]),
        (1000 * lsat[-1], lsat[9]),
        factors,
        BANDS[0],
        resolution=(39.0, 54.0, 60.0),
    )
    np.savetxt(
        output / "pi-Diamond-STO-to-LSAT.csv",
        table,
        delimiter=",",
        comments="",
        header="loss_meV,observed_per_eV," + ",".join(factors),
        fmt="%.12g",
    )
    # Secondary consistency check on author-reported exchange constants.
    # Comes after scoring. They were never used to assign columns or shift data.
    e0, e1 = _spin_wave(66.5, -7.5), _spin_wave(64.0, -5.5)
    compare = {k: float(np.mean(abs(e0 * s - e1))) for k, s in factors.items()}
    report = {
        "data_category": "published_experiment",
        "prediction_category": "unverified_prediction",
        "source": DATA,
        "paper": PAPER,
        "pdf": PDF,
        "sha256": ARCHIVE_DIGEST,
        "pdf_sha256": PDF_DIGEST,
        "source_kind": "Author CSV tables. No digitization of XRD or RIXS intensities.",
        "pairing": "PrNiO2 on STO or LSAT by published film label. Serial numbers unavailable.",
        "acquisition": {
            "xrd": "S1c,d, PNO112 only, nominal Cu Kα 1.5406 Å, sample temperature unavailable",
            "sigma": "Fig. 2, SIX, 40 K, 150°, σ, 34 meV, common resolution 40 meV",
            "pi": "Secondary check at (0.25,0.25), I21, 16 K, 154°, π, 39/54 meV, common 60 meV",
        },
        "q_order": MOMENTA,
        "column_checks": audit,
        "xrd": cells,
        "substrate_ratios_002_001": ratios,
        "substrate_strain_percent": 100 * (ratios[0] - 1),
        "energy_factors": factors,
        "loss_windows_meV": BANDS,
        "sigma": results,
        "local_cluster_dd": cluster,
        "pi_STO_to_LSAT": pi_scores,
        "author_spin_wave_mae_meV": compare,
        "limitations": [
            "The substrate spacing is a strain proxy. LSAT is partly relaxed in Note 1.",
            "A common energy rescaling of the whole band is an explicit hypothesis.",
            "Band intensity retains tails, fluorescence and substrate backgrounds.",
            "Two substrate labels. Directions and momentum points are not independent films.",
            "The order-dependent difference in apparent c exceeds the local fit SD.",
            "The paper attributes the STO dispersion in Fig. 4b to prior work. No π data enter the σ score.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.archive, args.pdf, args.out_dir)
    print(results["substrate_strain_percent"], results["energy_factors"])
    for k, v in results["sigma"].items():
        print(k, v[str(BANDS[0])]["mean"])
    print(results["pi_STO_to_LSAT"])
    print(results["author_spin_wave_mae_meV"])
    print(results["local_cluster_dd"]["mean"])
