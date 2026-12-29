"""Transfer the existing NdNiO2 one-hole cluster to PrNiO2 without fitting RIXS.

All 32 sigma spectra reuse the sample and momentum map in prnio2.py.
The two arms differ only in how the crystal field responds to XRD.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter1d

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.diffraction import PowderStructure
from mattercu.quantum.atomic import D_ORBITALS
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.structure import ndnio2

# Same frozen field and CT energy as mattercu.inference.joint_inversion.
# The effective isotropic length law follows examples/11_xrd_rixs.py.
CF = np.array([1.8024, 1.5408, 1.5408, 0.0, 1.4654])
PADDED = np.linspace(0.8, 4.2, 681)
LOSS = PADDED[40:-40:2]
WIDTHS = (0.08, 0.20, 0.40)


def mappings(hits):
    """XRD-only choices of length multiplier relative to the Nd reference cell."""
    a0, _, c0 = np.linalg.norm(PowderStructure.from_material(ndnio2()).lattice, axis=1)
    a1, a = (hits[k]["spacing_a"] for k in ("substrate_001", "substrate_002"))
    c1, c = (hits[k]["apparent_c_a"] for k in ("film_001", "film_002"))
    if not np.isfinite([a1, a, c1, c]).all() or min(a1, a, c1, c) <= 0:
        raise ValueError("Nonpositive or invalid cell")
    # Order disagreement is used as a working model error. This exceeds
    # the local statistical uncertainty for the measured film peaks.
    sd_c = np.hypot(c - c1, hits["film_002"]["local_sd_a"])
    sd_log = np.hypot(2 * (a - a1) / a, sd_c / c) / 3
    scales = {
        "unchanged": 1.0,
        "volume": float((a * a * c / (a0 * a0 * c0)) ** (1 / 3)),
        "in_plane": float(a / a0),
        "film_only": float((c / c0) ** (1 / 3)),
        "order_001": float((a1 * a1 * c1 / (a0 * a0 * c0)) ** (1 / 3)),
    }
    return scales, float(sd_log)


def _geometries(checks):
    result = []
    for row in checks:
        match = re.search(r"(\d+)$", row["header"])
        if not match or not 0 < int(match[1]) < 75:
            raise ValueError("Missing incidence angle in CSV header")
        phi = 0.0 if row["q"][1] == 0 else 45.0
        geom = RIXSGeometry(
            omega_in_ev=853.0,
            two_theta_deg=150.0,
            theta_deg=float(match[1]),
            phi_deg=phi,
        )
        result.append(
            (
                geom.polarization_in("sigma"),
                [geom.polarization_out(pol) for pol in ("pi", "sigma")],
            )
        )
    return result


def _curves(scale, geometries, width):
    if not 0 < scale or not np.isfinite(scale):
        raise ValueError("Invalid crystal-field multiplier")
    model = NiOClusterRIXSModel(
        model_type="nio6_3d9_ct",
        crystal_field_ev=CF * scale**-5,
        delta_ct_ev=4.2,
        edge_energy_ev=853.0,
        gamma_ev=0.3,
        data_category="unverified_prediction",
        parameter_source="NdNiO2 transfer with assumed field scaling",
    )
    intrinsic = np.stack(
        [
            model.compute_rixs_2d(
                [853.0], PADDED, ein, eout, intrinsic_fwhm_ev=width, temperature_k=40.0
            )[0]
            for ein, eout in geometries
        ]
    )
    sigma = 0.034 / np.sqrt(8 * np.log(2)) / (PADDED[1] - PADDED[0])
    y = gaussian_filter1d(intrinsic, sigma, axis=-1)[:, 40:-40:2]
    return y / trapezoid(y, LOSS, axis=-1)[:, None]


def predict(hits, checks):
    """Compute the complete prediction from XRD and geometry, without spectral inputs."""
    scales, sd = mappings(hits)
    geometries = _geometries(checks)
    models = {key: _curves(s, geometries, WIDTHS[0]) for key, s in scales.items()}
    # Integrate uncertainty separately to distinguish the change of mean
    # structure from smoothing of the spectrum by a distribution of cells.
    nodes, weights = np.polynomial.hermite.hermgauss(15)
    stack = np.stack(
        [
            _curves(
                scales["volume"] * np.exp(np.sqrt(2) * sd * z), geometries, WIDTHS[0]
            )
            for z in nodes
        ]
    )
    mean = np.average(stack, axis=0, weights=weights)
    spread = np.sqrt(np.average((stack - mean) ** 2, axis=0, weights=weights))
    models["volume_marginal"] = mean
    # A centered control receives exactly the same log-length scatter.
    # Its difference from the baseline isolates smoothing alone.
    models["centered_marginal"] = np.average(
        np.stack(
            [_curves(np.exp(np.sqrt(2) * sd * z), geometries, WIDTHS[0]) for z in nodes]
        ),
        axis=0,
        weights=weights,
    )
    for width in WIDTHS[1:]:
        for key in ("unchanged", "volume"):
            models[f"{key}_{width:g}eV"] = _curves(scales[key], geometries, width)
    return models, spread, {"length_multipliers": scales, "working_sd_log_length": sd}


def _score(y, obs):
    diff = y - obs
    centroid = 1000 * trapezoid(LOSS * diff, LOSS, axis=-1)
    return {
        "rmse_per_eV": np.sqrt(np.mean(diff**2, axis=-1)).tolist(),
        "centroid_error_meV": centroid.tolist(),
        "mean_rmse_per_eV": float(np.mean(np.sqrt(np.mean(diff**2, axis=-1)))),
        "centroid_mae_meV": float(np.mean(abs(centroid))),
    }


def evaluate(cells, checks, raw, output):
    scores = {}
    for label, hits in cells.items():
        meta = [
            {k: r[k] for k in ("q", "header", "column")}
            for r in checks
            if r["label"] == label
        ]
        if len(meta) != 16 or len({r["column"] for r in meta}) != 16:
            raise ValueError("Require all 16 unique sigma geometries for each film")
        models, spread, settings = predict(hits, meta)
        names, table = raw[label]
        loss = table[-1] / 1000
        if (
            not np.all(np.diff(loss) > 0)
            or loss[0] > LOSS[0]
            or loss[-1] < LOSS[-1]
            or any(names[m["column"]] != m["header"] for m in meta)
        ):
            raise ValueError("Inconsistent loss axis or angle columns")
        obs = np.stack([np.interp(LOSS, loss, table[m["column"]]) for m in meta])
        if (
            not np.isfinite(obs).all()
            or np.any(obs < 0)
            or np.any(obs.max(axis=1) <= 0)
        ):
            raise ValueError("Invalid measured spectrum")
        obs /= trapezoid(obs, LOSS, axis=1)[:, None]
        arms = {k: _score(y, obs) for k, y in models.items()}
        for i in range(len(meta)):
            np.savetxt(
                output / f"{label}-dd-{i:02d}.csv",
                np.column_stack(
                    [LOSS, obs[i], *(m[i] for m in models.values()), spread[i]]
                ),
                header="loss_eV,measured_per_eV,"
                + ",".join(models)
                + ",volume_model_sd",
                delimiter=",",
                comments="",
                fmt="%.12g",
            )
        scores[label] = {**settings, "scores": arms}
    means = {
        k: {
            "mean_rmse_per_eV": float(
                np.mean([s["scores"][k]["mean_rmse_per_eV"] for s in scores.values()])
            ),
            "centroid_mae_meV": float(
                np.mean([s["scores"][k]["centroid_mae_meV"] for s in scores.values()])
            ),
        }
        for k in models
    }
    return {
        "material": "PrNiO2",
        "reference": "MatterCU NdNiO2 field and bundled cell",
        "model": "nio6_3d9_ct",
        "orbitals": D_ORBITALS,
        "field_eV": CF.tolist(),
        "delta_ct_eV": 4.2,
        "data_category": "unverified_prediction",
        "measured_input": "published_experiment",
        "geometry": "sigma, outgoing pi and sigma, 150 deg, theta from CSV, phi = 0/45 deg",
        "incident_eV_assumed": 853.0,
        "core_half_width_eV": 0.3,
        "temperature_K": 40.0,
        "loss_eV": [1.0, 4.0],
        "instrument_fwhm_eV": 0.034,
        "intrinsic_fwhm_eV": WIDTHS,
        "primary": "unchanged vs volume at 0.08 eV intrinsic FWHM, unit band area",
        "marginal_control": "Same working log-length SD and 15 nodes, centered at s=1",
        "mean": means,
        "by_film": scores,
        "limitations": [
            "No RIXS fitting, energy registration, or experimental background removal.",
            "Transfer from Nd, not an electronic calculation for these Pr films.",
            "The s^-5 law, coherent epitaxy, volume-equivalent length and widths are assumptions.",
            "The spread is a sensitivity to order disagreement, not a calibrated coverage interval.",
            "The same 32 sigma spectra supply the magnetic and dd tests.",
        ],
    }
