"""Paired Mode C ablation on synthetic NdNiO2. Run with mattercu[diffraction]."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.diffraction import (
    PowderPattern,
    PowderStructure,
    fit_profile,
    simulate_pattern,
)
from mattercu.diffraction.uncertainty import CellEstimate, compare_xrd_constraints
from mattercu.inference import AuxiliaryProbeMeasurement, JointInversionPrior
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel

# Geometry and reference 3d splittings follow MatterCU's NdNiO2 example (#3 M5).
_ENERGY = np.linspace(1.0, 2.3, 131)
_TARGET_ID = "synthetic-NdNiO2-RIXS-01"
_GEOMETRY = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=150.0, theta_deg=20.0)
_EPS_IN = _GEOMETRY.polarization_in("sigma")
_EPS_OUT = np.array([_GEOMETRY.polarization_out(p) for p in ("pi", "sigma")])


def _spectrum(scale, delta_ct):
    # Synthetic assumption. Scale the reference local splittings, holding hopping fixed.
    cf = np.array([1.8024, 1.5408, 1.5408, 0.0, 1.4654]) * scale**-5
    model = NiOClusterRIXSModel(
        model_type="nio6_3d9_ct",
        crystal_field_ev=cf,
        delta_ct_ev=float(delta_ct),
        gamma_ev=0.3,
        edge_energy_ev=853.0,
    )
    intensity = model.compute_rixs_2d(
        [853.0], _ENERGY, _EPS_IN, _EPS_OUT, intrinsic_fwhm_ev=0.08, temperature_k=20.0
    )[0]
    return intensity / trapezoid(intensity, _ENERGY)


def _predict(result):
    # Integrate spectra over all positive-weight posterior samples.
    keep = result.weights > 0
    weights = result.weights[keep]
    spectra = np.stack([_spectrum(*p) for p in result.samples[keep]])
    order = np.argsort(spectra, axis=0)
    cdf = np.cumsum(weights[order], axis=0)
    bounds = []
    for q in (0.025, 0.975):
        j = np.arange(len(_ENERGY))
        bounds.append(spectra[order[np.argmax(cdf >= q, axis=0), j], j])
    return weights @ spectra, *bounds


def _score(result, prediction, truth):
    mean, lo, hi = prediction
    peak_error = _ENERGY[np.argmax(mean)] - _ENERGY[np.argmax(truth)]
    return {
        "posterior_mean": result.posterior_mean.tolist(),
        "posterior_std": result.posterior_std.tolist(),
        "ess": float(result.ess.min()),
        "shape_rmse_per_ev": float(np.mean((mean - truth) ** 2) ** 0.5),
        "peak_abs_error_mev": float(abs(peak_error) * 1000),
        "pointwise_95_fraction": float(np.mean((truth >= lo) & (truth <= hi))),
        "mean_band_width_per_ev": float(np.mean(hi - lo)),
        "provenance": result.provenance,
    }


def run_demo():
    # Synthetic generator. Truth is excluded from inversion and posterior prediction.
    rng = np.random.default_rng(34)
    structure = PowderStructure.from_cif(
        Path(__file__).resolve().parents[1] / "data" / "structures" / "NdNiO2.cif"
    )
    latent = (0.993, 4.1)
    truth = _spectrum(*latent)
    truth.setflags(write=False)
    x = np.linspace(10.0, 90.0, 1601)
    signal = simulate_pattern(
        replace(structure, lattice=structure.lattice * latent[0]),
        x,
        fwhm_deg=0.20,
        background=50.0,
        scale=1e-5,
    )
    data = PowderPattern(
        x, signal.intensity + rng.normal(size=len(x)), np.ones_like(x), data_category="synthetic"
    )
    # The two scalar proxy channels are generated with independent noise.
    probes = [
        AuxiliaryProbeMeasurement(
            "synthetic-XAS-01",
            "xas",
            np.hypot(latent[1], 2.8) + rng.normal(scale=0.08),
            0.08,
            lambda p: float(np.hypot(p["delta_ct_ev"], 2.8)),
        ),
        AuxiliaryProbeMeasurement(
            "synthetic-XPS-01",
            "xps",
            0.35 * latent[1] + rng.normal(scale=0.06),
            0.06,
            lambda p: 0.35 * p["delta_ct_ev"],
        ),
    ]
    fit = fit_profile(structure, data, refine="lattice_scale", fwhm_deg=0.19)
    cell = CellEstimate.from_profile_fit(
        fit, source_id="synthetic-XRD-01", data_category=data.data_category
    )
    lengths = np.linalg.norm(structure.lattice, axis=1)
    prior = JointInversionPrior(
        ("scale", "delta_ct_ev"),
        means=[1.0, 4.2],
        stds=[0.008, 0.5],
        lower=[0.96, 2.0],
        upper=[1.04, 6.5],
    )
    pair = compare_xrd_constraints(
        prior,
        probes,
        cell,
        target_id=_TARGET_ID,
        seed=34,
        n_samples=128,
        predict_cell=lambda p: dict(zip(("a", "b", "c"), lengths * p["scale"])),
    )
    predictions = [_predict(result) for result in pair]
    # Read the withheld spectrum only after both sets of predictions are fixed.
    return {
        "data_category": "synthetic",
        "experimental_validation": False,
        "material": "NdNiO2",
        "parameter_order": list(prior.parameter_names),
        "latent_truth": list(latent),
        "xrd_rwp_percent": fit.rwp_percent,
        "cell_lengths_angstrom": cell.values.tolist(),
        "cell_covariance_angstrom2": cell.covariance.tolist(),
        "assumptions": [
            "common isotropic scale",
            "crystal field scales as scale^-5",
            "XAS and XPS proxy channels",
            "same cluster model for generation and prediction",
        ],
        "without_xrd": _score(pair[0], predictions[0], truth),
        "with_xrd": _score(pair[1], predictions[1], truth),
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, allow_nan=False))
