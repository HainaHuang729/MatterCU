"""Sample-constrained, leave-one-film-out XAS/XRD → RIXS transfer on measured curves."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import expit

from mattercu.diffraction import CellEstimate, compare_xrd_constraints
from mattercu.inference import AuxiliaryProbeMeasurement, JointInversionPrior

if __package__:
    from .nickelate_curves import (
        DIGEST,
        GRID,
        SAMPLES,
        SOURCE,
        WINDOWS,
        extract,
        normalized_rixs,
    )
else:
    from nickelate_curves import (
        DIGEST,
        GRID,
        SAMPLES,
        SOURCE,
        WINDOWS,
        extract,
        normalized_rixs,
    )

XAS_SD = 0.10
CELL_FLOOR = 0.05
DRAWS = 4096
SEED = 34


def _mix(left, right, weight):
    return left + weight * (right - left)


def _weights(target, first, second, *, xas_sd, cell_floor, sample=False):
    """Predict reference weights from auxiliary probes only, before reading any RIXS."""
    if len({v.label.strip().casefold() for v in (target, first, second)}) != 3:
        raise ValueError("Use three different film IDs")
    if not np.isfinite([xas_sd, cell_floor]).all() or min(xas_sd, cell_floor) <= 0:
        raise ValueError("Specify positive, finite working scales")
    # Upper bound on independent anchor variance for every convex combination.
    variance = target.c_sd**2 + max(first.c_sd, second.c_sd) ** 2 + cell_floor**2

    def xas(w):
        return _mix(first.xas_centroid, second.xas_centroid, w)

    def cell(w):
        return _mix(first.c, second.c, w)

    # Repeatable one-dimensional quadrature. This also makes it possible to
    # enumerate all label permutations without adding Monte Carlo noise.
    z = np.linspace(-9.0, 9.0, 18001)
    w = expit(z)
    missing_xas = [p.xas_centroid is None for p in (target, first, second)]
    if any(missing_xas) and (not all(missing_xas) or sample):
        raise ValueError("Require the same available probes for every film")
    xas_loglike = (
        0.0
        if all(missing_xas)
        else -0.5 * ((xas(w) - target.xas_centroid) / xas_sd) ** 2
    )
    xrd_loglike = -0.5 * (cell(w) - target.c) ** 2 / variance
    arms = {
        "prior": 0.0,
        "xas": xas_loglike,
        "xrd": xrd_loglike,
        "joint": xas_loglike + xrd_loglike,
    }
    weights, check = {}, {}
    for name, ll in arms.items():
        log_density = ll - 0.5 * z * z
        weights[name] = float(
            np.average(w, weights=np.exp(log_density - np.max(log_density)))
        )
    if sample:
        prior = JointInversionPrior(("logit",), np.zeros(1), np.ones(1))
        probe = AuxiliaryProbeMeasurement(
            target.label + "/Fig2a",
            "xas",
            target.xas_centroid,
            xas_sd,
            lambda p: xas(expit(p["logit"])),
        )
        estimate = CellEstimate(
            ("c",),
            np.array([target.c]),
            np.array([[variance]]),
            target.label + "/Fig3f",
            "unverified_prediction",
        )
        results = compare_xrd_constraints(
            prior,
            (probe,),
            estimate,
            predict_cell=lambda p: {"c": cell(expit(p["logit"]))},
            target_id=target.label + "/NiL3-RIXS",
            seed=SEED,
            n_samples=DRAWS,
        )
        for name, posterior in zip(("xas", "joint"), results):
            mean = float(posterior.weights @ expit(posterior.samples[:, 0]))
            check[name] = {
                "weight": mean,
                "effective_samples": float(posterior.ess[0]),
                "quadrature_difference": mean - weights[name],
                "target_id": posterior.provenance["target_id"],
                "xrd_source_id": posterior.provenance["xrd_source_id"],
                "independent_source_ids": posterior.provenance[
                    "independent_source_ids"
                ],
            }
            if abs(mean - weights[name]) > 0.02 or posterior.ess[0] < 100:
                raise ArithmeticError("Check the posterior before scoring spectra")
    return weights, check


def predict(
    target, train, *, xas_sd=XAS_SD, cell_floor=CELL_FLOOR, sample=True, grid=GRID
):
    """The target argument contains only an ID, an XAS moment and an apparent cell."""
    if (
        target.label in train
        or len(train) != 2
        or any(key != pair[0].label for key, pair in train.items())
    ):
        raise ValueError("Require two distinct training films excluding the target")
    (first, curve_a), (second, curve_b) = train.values()
    weights, check = _weights(
        target, first, second, xas_sd=xas_sd, cell_floor=cell_floor, sample=sample
    )
    a, b = normalized_rixs(curve_a, grid), normalized_rixs(curve_b, grid)
    predicted = {arm: _mix(a, b, w) for arm, w in weights.items()}
    return predicted, {
        "training": list(train),
        "weight_on_second": weights,
        "mode_c_check": check,
    }


def _score(y, ref, grid):
    delta = y - ref
    return {
        "rmse_per_eV": float(np.sqrt(np.mean(delta**2))),
        "centroid_error_meV": float(1000 * trapezoid(grid * delta, grid)),
        "total_variation": float(trapezoid(abs(delta), grid) / 2),
    }


def evaluate(
    probes, curves, *, output=None, xas_sd=XAS_SD, cell_floor=CELL_FLOOR, grid=GRID
):
    if set(probes) != set(SAMPLES) or set(curves) != set(SAMPLES):
        raise ValueError("Missing or mismatched film IDs")
    folds = {}
    for label in SAMPLES:
        if probes[label].label != label:
            raise ValueError("Film identifier mismatch")
        train = {k: (probes[k], curves[k]) for k in SAMPLES if k != label}
        predictions, record = predict(
            probes[label],
            train,
            xas_sd=xas_sd,
            cell_floor=cell_floor,
            sample=output is not None,
            grid=grid,
        )
        # Hold the entire measured target out until all predictions are frozen.
        ref = normalized_rixs(curves[label], grid)
        record["scores"] = {arm: _score(y, ref, grid) for arm, y in predictions.items()}
        if output is not None:
            np.savetxt(
                output / f"{label}-predictions.csv",
                np.column_stack([grid, ref, *predictions.values()]),
                header="loss_eV,observed_per_eV," + ",".join(predictions),
                delimiter=",",
                comments="",
                fmt="%.12g",
            )
            for arm in ("xas", "joint"):
                record["mode_c_check"][arm]["scores"] = _score(
                    _mix(
                        *[normalized_rixs(v[1], grid) for v in train.values()],
                        record["mode_c_check"][arm]["weight"],
                    ),
                    ref,
                    grid,
                )
        folds[label] = record
    aggregate = {}
    for arm in predictions:
        scores = [r["scores"][arm] for r in folds.values()]
        aggregate[arm] = {
            "mean_rmse_per_eV": float(np.mean([r["rmse_per_eV"] for r in scores])),
            "centroid_mae_meV": float(
                np.mean([abs(r["centroid_error_meV"]) for r in scores])
            ),
            "mean_total_variation": float(
                np.mean([r["total_variation"] for r in scores])
            ),
        }
    return {
        "folds": folds,
        "aggregate": aggregate,
        "rmse_gain_per_eV": aggregate["xas"]["mean_rmse_per_eV"]
        - aggregate["joint"]["mean_rmse_per_eV"],
    }


def run(document, output):
    probes, curves, audit = extract(document, output)
    result = evaluate(probes, curves, output=output)
    controls = []
    for order in permutations(SAMPLES):
        shuffled = {
            label: replace(probes[label], c=probes[key].c, c_sd=probes[key].c_sd)
            for label, key in zip(SAMPLES, order)
        }
        controls.append(
            {
                "xrd_labels": order,
                "rmse_gain_per_eV": evaluate(shuffled, curves)["rmse_gain_per_eV"],
            }
        )
    rank = sum(
        row["rmse_gain_per_eV"] >= result["rmse_gain_per_eV"] - 1e-12
        for row in controls
    )
    sweep = []
    for sx, sc in product((0.05, 0.10, 0.20), (0.025, 0.05, 0.10)):
        trial = evaluate(probes, curves, xas_sd=sx, cell_floor=sc)
        sweep.append(
            {
                "xas_sd_eV": sx,
                "cell_floor_angstrom": sc,
                "rmse_gain_per_eV": trial["rmse_gain_per_eV"],
            }
        )
    intervals = []
    for lo, hi in ((0.20, 2.0), (0.25, 2.2), (0.30, 2.5), (0.4, 2.8)):
        grid = np.linspace(lo, hi, round((hi - lo) * 100) + 1)
        intervals.append(
            {
                "interval_eV": [lo, hi],
                "rmse_gain_per_eV": evaluate(probes, curves, grid=grid)[
                    "rmse_gain_per_eV"
                ],
            }
        )
    report = {
        "source": SOURCE,
        "document_sha256": DIGEST,
        "data_category": "published_experiment",
        "source_kind": "digitized published vector paths",
        "prediction_category": "unverified_prediction",
        "mode": "sample_constrained",
        "method": "Empirical transfer from two training films with a logistic-normal weight",
        "pairing": "Shared film labels, page 3, Fig. 3f and Fig. 2a-d. No physical serial numbers.",
        "excluded": "SC1, different scattering plane and temperature",
        "acquisition": {
            "XRD": "Rigaku SmartLab Cu Kα, nominal 1.5406 Å, (006) assumed, XRD temperature unspecified",
            "XAS": "TPS 41A, Ni L3, grazing 20°, 70 K; centroid 850.2–855.8 eV, endpoint line removed",
            "RIXS": "Ni L3, π, (0.1,0.1,L), (H,H,L), 90° scattering angle, 70 K, ~85 meV",
        },
        "settings": {
            "xrd_windows_deg": WINDOWS,
            "angle_sd_floor_deg": 0.02,
            "cell_floor_angstrom": CELL_FLOOR,
            "xas_working_sd_eV": XAS_SD,
            "loss_eV": [0.25, 2.2],
            "step_eV": 0.01,
            "normalization": "unit area on common support, no energy shift or target scaling",
            "prediction": "quadrature of posterior mean; cross-check with MatterCU Mode C",
            "importance_samples": DRAWS,
            "seed": SEED,
        },
        "extraction": audit,
        **result,
        "xrd_label_permutations": controls,
        "one_sided_permutation_fraction": rank / len(controls),
        "scale_sensitivity": sweep,
        "loss_window_sensitivity": intervals,
        "limitations": [
            "Three films, only two training references per fold. Retrospective exploratory check.",
            "Working uncertainties include window variation and assumed floors. No raw counting errors.",
            "Training spectra constrain the shape family. This tests empirical transfer only.",
            "No physical attribution of differences to strain, thickness, doping or temperature.",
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
    print(json.dumps(report["aggregate"], indent=2))
    print(report["one_sided_permutation_fraction"])
