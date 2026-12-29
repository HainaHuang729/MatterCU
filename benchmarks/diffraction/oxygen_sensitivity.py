"""Propagate the working c errors of the two numbered films through both transfers.

The only required inputs are the saved oxygen CSVs and summary. The log ratio
has a hypothesized normal error. Two directions use opposite signs of the
same ratio. This is sensitivity analysis, not an estimate of significance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtri


def read(folder, index, suffix):
    return np.loadtxt(folder / f"film{index}-{suffix}.csv", delimiter=",", skiprows=1).T


def predict_spin(x, y, grid, scales):
    shifted = grid[None, :] / scales[:, None]
    if shifted.min() < x.min() or shifted.max() > x.max():
        raise ValueError("Unmeasured energy required")
    curves = np.interp(shifted, x, y)
    areas = trapezoid(curves, grid, axis=1)
    if np.any(areas <= 0) or not np.all(np.isfinite(curves)):
        raise ValueError("An energy window is empty or non-finite")
    return curves / areas[:, None]


def predict_dd(fit, axis, scales):
    sigma = fit["width_sd_eV"] * scales[:, None]
    center = fit["center_eV"] * scales[:, None]
    return (
        fit["area"]
        / (sigma * np.sqrt(2 * np.pi))
        * np.exp(-0.5 * ((axis[None, :] - center) / sigma) ** 2)
    )


def rmse(truth, predictions):
    return np.mean((predictions - truth) ** 2, axis=-1) ** 0.5


def run(folder: Path, n: int = 8192) -> dict:
    """Integrate reciprocal directions together, at fixed and shifted mean log c."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("Expected at least two quantile nodes")
    meta = json.loads((folder / "summary.json").read_text())
    if meta.get("doi") != "10.1088/0256-307X/43/6/060717":
        raise ValueError("Expected numbered-film results from oxygen_series.py")
    samples = [meta["films"][k] for k in ("#1", "#2")]
    log_c = np.array([np.log(f["c_a"]) for f in samples])
    frac = np.array([f["working_sd_a"] / f["c_a"] for f in samples])
    if not np.all(np.isfinite([frac, log_c])) or np.any(frac < 0):
        raise ValueError("Invalid cell estimate or working error")
    mean = float(log_c[1] - log_c[0])
    z = ndtri((np.arange(n) + 0.5) / n)
    out = {
        "method": "normal log c2/c1, delta-method working SD, midpoint quantiles",
        "primary_correlation": 0.0,
        "log_ratio": mean,
        "input_sha256": meta["sha256"],
        "prediction_category": meta["prediction_category"],
        "score_units": {"spin": "per eV", "dd": "plotted units"},
        "n": n,
        "source": meta["doi"],
        "warning": "Scenario fractions are conditional sensitivity summaries. Neither p-values nor posterior probabilities of a physical law.",
        "correlations": [],
    }
    for rho in [0.0, 0.5, 0.9]:
        sd = float(np.sqrt(frac @ frac - 2 * rho * frac[0] * frac[1]))
        # The first two nodes reconstruct the stored baseline and point
        # predictions. The last two blocks have identical spreads.
        log_ratios = np.concatenate(([0, mean], mean + sd * z, sd * z))
        trials = {"spin": [], "dd": []}
        for target, source, sign in ((1, 2, -1), (2, 1, 1)):
            x, y = read(folder, source, "RIXS")
            grid, actual_spin, spin0, spin1 = read(folder, target, "spin-predictions")
            axis, actual_dd, dd0, dd1 = read(folder, target, "dd-predictions")
            spin = predict_spin(x, y, grid, np.exp(-10 * sign * log_ratios))
            dd = predict_dd(
                samples[source - 1]["dd_fit"], axis, np.exp(-5 * sign * log_ratios)
            )
            np.testing.assert_allclose(
                spin[:2], np.array([spin0, spin1]), rtol=1e-9, atol=5e-9
            )
            np.testing.assert_allclose(
                dd[:2], np.array([dd0, dd1]), rtol=1e-9, atol=5e-8
            )
            for key, curves, truth in [
                ("spin", spin, actual_spin),
                ("dd", dd, actual_dd),
            ]:
                measured = curves[2 : 2 + n]
                centered = curves[2 + n :]
                trials[key].append(
                    (
                        rmse(truth, curves[: 2 + n]),
                        rmse(truth, measured.mean(axis=0)),
                        rmse(truth, centered.mean(axis=0)),
                    )
                )
        line = {"assumed_error_correlation": rho, "log_ratio_sd": sd}
        for key, values in trials.items():
            scores = np.mean([v[0] for v in values], axis=0)
            # Per-scenario errors answer a different question from the
            # error of the averaged spectrum. Preserve both summaries.
            q = 100 * (scores[2:] / scores[0] - 1)
            measured = float(np.mean([v[1] for v in values]))
            centered = float(np.mean([v[2] for v in values]))
            line[key] = {
                "no_shift": float(scores[0]),
                "point": float(scores[1]),
                "point_change_percent": float(100 * (scores[1] / scores[0] - 1)),
                "scenario_fraction_lower_error": float(np.mean(q < 0)),
                "scenario_change_percent_q05_q50_q95": np.quantile(
                    q, [0.05, 0.5, 0.95]
                ).tolist(),
                "mean_curve_rmse_centered_at_zero": centered,
                "mean_curve_rmse_centered_at_xrd": measured,
                "matched_spread_change_percent": float(100 * (measured / centered - 1)),
            }
        out["correlations"].append(line)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Path to results/oxygen")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = run(args.folder, 8192)
    small = run(args.folder, 4096)
    error = max(
        abs(
            row[name]["matched_spread_change_percent"]
            - prev[name]["matched_spread_change_percent"]
        )
        for row, prev in zip(result["correlations"], small["correlations"])
        for name in ("spin", "dd")
    )
    result["max_difference_vs_4096_nodes_pp"] = error
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
