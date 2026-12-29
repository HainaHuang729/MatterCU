"""Correlated XRD transfer checks, including rank-deficient and target-leakage controls."""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.diffraction.uncertainty import CellEstimate, compare_xrd_constraints
from mattercu.inference import AuxiliaryProbeMeasurement, JointInversionPrior


@pytest.fixture
def cell():
    # Same schema as a GSAS-II direct-cell export. Tetragonal a=b, fixed angles.
    u = np.array([[1, 0], [1, 0], [0, 1], [0, 0], [0, 0], [0, 0]])
    cov = u @ np.array([[0.01, 0.012], [0.012, 0.04]]) @ u.T
    return CellEstimate(
        names=["a", "b", "c", "alpha", "beta", "gamma"],
        values=[3.9, 3.9, 3.4, 90, 90, 90],
        covariance=cov.tolist(),
        source_id="diffraction-1",
        data_category="synthetic",
    )


def test_mode_c_matched_posterior_vs_correlated_gaussian_solution(cell):
    prior = JointInversionPrior(("a", "c"), [4.0, 3.5], [0.2, 0.2])
    probe = AuxiliaryProbeMeasurement("exafs-1", "exafs", 1.97, 0.05, lambda p: p["a"] / 2, unit="Å")
    selected = cell.subset("a", "c")
    baseline, joint = compare_xrd_constraints(
        prior, [probe], selected, predict_cell=lambda p: p, target_id="test-RIXS", n_samples=2048
    )
    # Independent prior and EXAFS analytical control, then a correlated Gaussian update.
    p0 = np.diag(1 / prior.stds**2)
    p1 = p0 + np.diag([1 / (2 * probe.sigma) ** 2, 0.0])
    rhs = p0 @ prior.means + [2 * probe.value / (2 * probe.sigma) ** 2, 0.0]
    np.testing.assert_allclose(baseline.posterior_mean, np.linalg.solve(p1, rhs), atol=0.015)
    extra = np.linalg.inv(selected.covariance)
    expected = np.linalg.inv(p1 + extra)
    np.testing.assert_allclose(
        joint.posterior_mean, expected @ (rhs + extra @ selected.values), atol=0.012
    )
    centered = joint.samples - joint.posterior_mean
    actual = (centered.T * joint.weights) @ centered
    np.testing.assert_allclose(actual, expected, rtol=0.10)
    for result in (baseline, joint):
        assert result.provenance["independent_source_ids"] == ["exafs-1"]
        assert not result.provenance["uses_target_rixs_in_inference"]
    assert baseline.provenance["xrd_source_id"] is None
    assert joint.provenance["xrd_covariance_rank"] == 2


def test_whitened_quadratic_form_and_exact_symmetry(cell):
    params = dict(zip(cell.names, [4.0, 4.0, 3.5, 90.0, 90.0, 90.0]))
    channels = cell._probes(lambda p: p)
    assert len(channels) == 2
    chi2 = sum(p.forward_fn(params) ** 2 for p in channels)
    diff = np.array(list(params.values())) - cell.values
    assert chi2 == pytest.approx(diff @ np.linalg.pinv(cell.covariance) @ diff)
    for key in ("b", "gamma"):
        with pytest.raises(ValueError, match="fixed or tied"):
            channels[0].forward_fn({**params, key: params[key] + 0.01})
    # Mixed units must preserve a low-variance but independent length.
    two = cell.subset("alpha", "a")
    assert len(replace(two, covariance=np.diag([1.0, 1e-16]))._probes(lambda p: p)) == 2


@pytest.mark.parametrize(
    "bad",
    [
        [[1, 2], [2, 1]],
        [[0, 0], [0, 0]],
        [[1, 2], [0, 1]],
        [[1, 0], [0, -1]],
        [[1, 0], [0, np.nan]],
        [[1, 0.2], [0.2, 0]],
        [[1]],
    ],
)
def test_invalid_covariance_is_not_silently_regularized(cell, bad):
    with pytest.raises(ValueError, match="covariance"):
        replace(cell.subset("a", "c"), covariance=bad)


def test_leakage_and_mode_controls(cell):
    prior = JointInversionPrior(("a",), [4.0], [0.25])
    probe = AuxiliaryProbeMeasurement("source-1", "xas", 4.0, 0.1, lambda p: p["a"])

    def infer(probes, mode="sample_constrained", target_id="holdout"):
        return compare_xrd_constraints(
            prior, probes, cell.subset("a"), predict_cell=lambda p: p, mode=mode, target_id=target_id
        )

    for mode in ("ab_initio", "literature_constrained"):
        with pytest.raises(ProvenanceViolationError):
            infer([probe], mode=mode)
    for bad in [
        [probe, probe],
        [replace(probe, probe="xrd")],
        [replace(probe, correlated_group="shared")],
    ]:
        with pytest.raises(ProvenanceViolationError):
            infer(bad)
    for target in (" Source-1 ", cell.source_id, ""):
        with pytest.raises(ProvenanceViolationError):
            infer([probe], target_id=target)
    with pytest.raises(ProvenanceViolationError):
        replace(probe, probe="rixs")
    np.testing.assert_array_equal(prior.means, [4.0])


def test_fit_conversion_has_one_scale_and_blocks_bad_profiles():
    pytest.importorskip("gemmi")
    from mattercu.diffraction import PowderStructure, fit_profile, simulate_pattern

    structure = PowderStructure(np.eye(3) * 4.0, [[0, 0, 0]], ("Si",), [1], [0])
    data = simulate_pattern(structure, np.linspace(10, 70, 1501), scale=0.001)
    data = replace(data, sigma=np.ones_like(data.intensity))
    fit = fit_profile(structure, data, refine="lattice_scale")

    def convert(fit):
        return CellEstimate.from_profile_fit(fit, source_id="synthetic-XRD", data_category="synthetic")

    estimate = convert(fit)
    np.testing.assert_allclose(estimate.covariance, np.full((3, 3), 16 * fit.covariance[2, 2]))
    assert np.linalg.matrix_rank(estimate.covariance) == 1
    for bad in (
        replace(fit, covariance=None),
        replace(fit, warnings=("strong_parameter_correlation",)),
        replace(fit, residual_peaks_deg=(15.0,)),
        fit_profile(structure, data, refine="zero_deg"),
    ):
        with pytest.raises(ValueError):
            convert(bad)


def test_synthetic_held_out_nickelate_rixs():
    pytest.importorskip("gemmi")
    demo = Path(__file__).resolve().parents[1] / "examples" / "11_xrd_rixs.py"
    report = runpy.run_path(str(demo))["run_demo"]()
    assert report["data_category"] == "synthetic" and not report["experimental_validation"]
    baseline, joint = report["without_xrd"], report["with_xrd"]
    assert baseline["provenance"]["probe_types"] == ["xas", "xps"]
    assert joint["provenance"]["xrd_covariance_rank"] == 1
    assert (
        joint["provenance"]["independent_source_ids"]
        == baseline["provenance"]["independent_source_ids"]
    )
    assert joint["ess"] > 64
    assert joint["posterior_mean"][0] == pytest.approx(report["latent_truth"][0], abs=2e-4)
    assert joint["posterior_std"][0] < baseline["posterior_std"][0]
    assert joint["shape_rmse_per_ev"] < baseline["shape_rmse_per_ev"]
    assert joint["mean_band_width_per_ev"] < baseline["mean_band_width_per_ev"]
