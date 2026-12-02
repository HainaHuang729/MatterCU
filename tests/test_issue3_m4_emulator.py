"""Physics, statistical isolation, calibration and routing checks for Issue #3 M4."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from nickelsim import (
    BilayerEmbeddingConfig, BilayerEmbeddingModel, FidelitySpec, FrozenExperimentalBenchmark,
    IncompatibleFidelityError, MultiFidelityRIXSEmulator, OutOfDistributionError, ParameterBounds,
    PhysicsConstrainedSpectralRepresentation, ProvenanceViolationError, RIXSGeometry,
    ResMLPBackbone, SplitIsolationContract, SplitLeakageError, generate_qmc_design,
    run_closed_loop_verification, select_active_learning_batch, validate_fidelity_compatibility,
)
from nickelsim.rixs import emulator as em


def test_fidelity_channel_and_energy_axes() -> None:
    high = FidelitySpec("high", "bilayer_ni2o_embedded", ("bilayer_dd_ct",),
                        np.array([1.3, 1.4]), np.array([853.0]), "native_solver_simulation")
    medium = replace(high, tier="medium", model_kind="bilayer_ni2o_minimal")
    validate_fidelity_compatibility(medium, high, "bilayer_dd_ct")
    lswt = replace(medium, model_kind="lswt", tier="low", supported_channels=("low_energy_magnon",))
    for base, top in ((lswt, high), (medium, lswt),
                      (replace(medium, eloss_ev=high.eloss_ev + 1e-8), high),
                      (replace(medium, ominc_ev=high.ominc_ev + 1e-8), high)):
        with pytest.raises(IncompatibleFidelityError):
            validate_fidelity_compatibility(base, top, "bilayer_dd_ct")


@pytest.mark.parametrize("method", ["sobol", "lhs"])
def test_qmc_design_finite_deterministic_and_stratified(method: str) -> None:
    bounds = ParameterBounds(("hopping", "energy"), np.array([-2., 100.]), np.array([-1., 104.]))
    design = generate_qmc_design(bounds, 8, method, seed=17)
    np.testing.assert_array_equal(design, generate_qmc_design(bounds, 8, method, seed=17))
    assert not np.array_equal(design, generate_qmc_design(bounds, 8, method, seed=18))
    unit = bounds.normalize(design)
    assert np.all((0 <= unit) & (unit < 1))
    strata = np.floor(8 * unit).astype(int)
    for column in strata.T:
        np.testing.assert_array_equal(np.sort(column), np.arange(8))
    if method == "sobol":
        np.testing.assert_array_equal(generate_qmc_design(bounds, 5, method, seed=17), design[:5])


def test_parameter_bounds_validate_shapes_and_finiteness() -> None:
    for lo, hi in (([0., 0.], [0., 1.]), ([0.], [1.]), ([np.nan, 0.], [1., 1.])):
        with pytest.raises(ValueError):
            ParameterBounds(("x", "y"), np.asarray(lo), np.asarray(hi))


def test_split_coordinate_hashes_and_range_standardized_distance() -> None:
    bounds = ParameterBounds(("fraction", "distance"), np.array([0., 100.]), np.array([1., 200.]))
    train = np.array([[0.1, 110.], [0.3, 110.]])
    cal = np.array([[0.6, 110.]])
    holdout = np.array([[0.6, 140.]])
    isolated = SplitIsolationContract(bounds, min_separation=0.29)
    assert isolated.validate(train, cal, holdout)["min_holdout_distance"] == pytest.approx(0.3)
    with pytest.raises(SplitLeakageError):
        replace(isolated, min_separation=0.31).validate(train, cal, holdout)
    exact = SplitIsolationContract(bounds)
    for a, b, c in ((train, train[:1], holdout), (train, cal, train[:1]), (train, cal, cal)):
        with pytest.raises(SplitLeakageError):
            exact.validate(a, b, c)


def test_reserved_regions_materials_and_spectrum_provenance() -> None:
    bounds = ParameterBounds(("t",), np.array([0.]), np.array([1.]))
    train, cal, test = np.array([[0.], [0.1]]), np.array([[0.2]]), np.array([[0.9]])
    # The boundary belongs to the holdout even before its native spectra are generated.
    region = SplitIsolationContract(bounds, holdout_box=(np.array([0.8]), np.array([1.])))
    region.validate(train, cal, test)
    with pytest.raises(SplitLeakageError):
        region.validate(train, np.array([[0.8]]))
    with pytest.raises(SplitLeakageError):
        region.validate(train, cal, np.array([[0.79]]))
    materials = SplitIsolationContract(bounds, holdout_materials=("NdNiO2",))
    labels = dict(train_materials=["NiO", "NiO"], calibration_materials="La3Ni2O7",
                  test_materials="NdNiO2")
    materials.validate(train, cal, test, **labels)
    for key in ("train_materials", "calibration_materials"):
        with pytest.raises(SplitLeakageError):
            materials.validate(train, cal, test, **{**labels, key: "NdNiO2"})
    for source in ("target_experiment_rixs", "target_spectrum_fit", "measured RIXS"):
        for key in ("training_provenance", "calibration_provenance"):
            with pytest.raises(ProvenanceViolationError):
                region.validate(train, cal, test, **{key: source})


def test_log_pca_reconstructs_moving_native_peaks_on_unseen_maps_and_cuts() -> None:
    loss = np.linspace(1., 2.2, 241)
    incident = np.array([853., 853.5])
    geometry = RIXSGeometry(853., two_theta_deg=150., theta_deg=20.)
    incoming = geometry.polarization_in("pi")
    outgoing = [geometry.polarization_out(pol) for pol in ("pi", "sigma")]
    def compute_map(hopping):
        native = BilayerEmbeddingModel(BilayerEmbeddingConfig(
            model_type="bilayer_ni2o_minimal", t_perp_ev=hopping,
        ))
        return native.compute_rixs_2d(incident, loss, incoming, outgoing,
                                      intrinsic_fwhm_ev=0.06, temperature_k=20.)

    with ThreadPoolExecutor(max_workers=3) as workers:
        maps = np.stack(list(workers.map(compute_map, np.linspace(0.45, 0.85, 7))))
    for spectra in (maps, maps[:, 0]):
        training, holdout = spectra[::2], spectra[1::2]
        rep = PhysicsConstrainedSpectralRepresentation(n_components=2).fit(training)
        assert rep.grid_shape == spectra.shape[1:]
        assert np.ptp(loss[holdout.argmax(axis=-1)]) > 0.020
        latents = rep.encode(holdout)
        assert latents.shape == (len(holdout), 2)
        decoded = rep.decode(latents)
        assert decoded.shape == holdout.shape and np.all(decoded >= 0.)
        scores = rep.reconstruction_metrics(holdout, loss)
        assert scores["peak_max_mev"] <= 10 and scores["peak_mae_mev"] <= 10
        assert scores["rel_area_error"] < 0.02 and scores["norm_linf_error"] < 0.12
        with pytest.raises(ValueError, match="nonnegative"):
            rep.encode(-holdout)
        with pytest.raises(ValueError, match="positive spectral weight"):
            rep.encode(np.zeros_like(holdout))


@lru_cache(maxsize=1)
def _benchmark():
    # Benchmark scripts live outside the installed package.
    return run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/run_issue3_m4_emulator_benchmark.py"))


@lru_cache(maxsize=128)
def _bilayer_cut(t: float, tier: str) -> np.ndarray:
    # A weakly hybridized planar bath retains a correlated but distinct high tier.
    return _benchmark()["native_spectrum"](np.array([1.3, t, 0.38, 3.0]), tier=tier)


def _cuts(X, tier):
    hopping, index = np.unique(X[:, 0], return_inverse=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        spectra = list(workers.map(_bilayer_cut, hopping.tolist(), [tier] * len(hopping)))
    return np.stack(spectra)[index]


@pytest.fixture(scope="module")
def paired_problem():
    _, high, medium = _benchmark()["make_problem"]()
    bounds = ParameterBounds(("t_perp_ev",), np.array([.48]), np.array([.82]))
    # Start with poor coverage at intermediate hopping and a dense low-hopping candidate cluster.
    train = np.array([.49, .52, .56, .65, .77, .81])[:, None]
    cal = np.array([.485, .603, .727, .817])[:, None]
    pool = np.array([.494, .512, .528, .542, .548, .554, .558, .562, .575, .591,
                     .615, .681, .710, .742, .789])[:, None]
    test = np.array([.503, .579, .612, .675, .706, .749, .796])[:, None]

    def fit(X, *, paired=True, local_k=32):
        model = MultiFidelityRIXSEmulator(bounds, high, medium if paired else None, n_components=5,
                                         hidden_width=8, max_iter=70, local_k=local_k, min_separation=.005)
        return model.fit(X, _cuts(X, "high"), _cuts(X, "medium") if paired else None,
                         cal, _cuts(cal, "high"), _cuts(cal, "medium") if paired else None)

    return train, cal, pool, test, fit, fit(train)


def test_acquisition_improves_native_holdout_and_multifidelity_ablation(paired_problem):
    train, cal, pool, test, fit, model = paired_problem
    # Include exact train/cal repeats and duplicated candidates to exercise eligibility.
    augmented = np.vstack([train[:1], cal[:1], pool, pool])
    chosen = select_active_learning_batch(model, augmented, _cuts(augmented, "medium"), batch_size=2,
                                          energy_window=(1.25, 2.1), sensitivity_weights=np.ones(1))
    assert len(np.unique(augmented[chosen], axis=0)) == 2
    assert np.all(chosen >= 2) and np.all(chosen < 2 + len(pool))
    rng = np.random.Generator(np.random.Philox(51))
    random = rng.choice(len(pool), 2, replace=False)
    acquired = np.vstack([train, augmented[chosen]])
    final = fit(acquired)
    passive = fit(np.vstack([train, pool[random]]))
    single = fit(acquired, paired=False)
    final.split_contract.validate(acquired, cal, test)
    y, base = _cuts(test, "high"), _cuts(test, "medium")

    def rmse(values):
        return np.sqrt(np.mean((values - y)**2))

    def error(model):
        return rmse(model.predict(test, base if model.base_spec else None, fallback_on_ood=False).mean_spectra)

    assert error(final) < error(model)
    assert error(final) < error(passive)
    assert error(final) < rmse(base)
    assert error(final) <= 1.05 * error(single)


def test_posterior_weighting_uses_physical_units(paired_problem):
    _, _, pool, _, _, model = paired_problem
    args = dict(batch_size=1, posterior_mean=np.array([.710]), posterior_cov=np.array([[.001**2]]))
    assert pool[select_active_learning_batch(model, pool, _cuts(pool, "medium"), **args)][0, 0] == .710
    with pytest.raises(ValueError, match="positive definite"):
        select_active_learning_batch(model, pool, _cuts(pool, "medium"), **{**args, "posterior_cov": [[-1]]})
    material_model = copy(model)
    material_model.split_contract = replace(model.split_contract, holdout_materials=("reserved",))
    labels = np.where(pool[:, 0] == .710, "reserved", "eligible")
    selected = select_active_learning_batch(material_model, pool, _cuts(pool, "medium"),
                                            candidate_materials=labels, **args)
    assert labels[selected].tolist() == ["eligible"]
    with pytest.raises(SplitLeakageError):
        select_active_learning_batch(material_model, pool, _cuts(pool, "medium"), **args)


def test_empirical_calibration_and_mixed_native_fallback(paired_problem):
    train, cal, _, _, _, model = paired_problem
    p = model.predict(cal, _cuts(cal, "medium"))
    truth = _cuts(cal, "high")
    np.testing.assert_allclose(np.mean(abs(truth - p.mean_spectra) <= p.std_spectra), .68, atol=.006)
    np.testing.assert_allclose(np.mean((p.lower_95 <= truth) & (truth <= p.upper_95)), .95, atol=.006)
    x = np.array([[cal[0, 0]], [.865]])
    seen = []

    def native(row):
        seen.append(row[0])
        return _bilayer_cut(float(row[0]), "high")

    pred = model.predict(x, _cuts(x, "medium"), native_solver=native)
    assert seen == [.865]
    assert pred.is_ood.tolist() == pred.used_native_fallback.tolist() == [False, True]
    assert pred.ood_scores[1] > 1 and "parameter_bounds" in pred.ood_reasons[1]
    assert pred.provenance[0] != pred.provenance[1]
    for value in (pred.mean_spectra, pred.lower_95, pred.upper_95):
        np.testing.assert_array_equal(value[1], _bilayer_cut(.865, "high"))
    assert not pred.std_spectra[1].any()
    with pytest.raises(OutOfDistributionError):
        model.predict(x[1:], reject_ood_without_solver=True)
    with pytest.raises(ProvenanceViolationError):
        model.fit(train, _cuts(train, "high"), training_provenance="target_spectrum_fit")
    with pytest.raises(ProvenanceViolationError):
        model.fit(train, _cuts(train, "high"), calibration_provenance="target_experiment_rixs")
    # Uncertainty alone can reject an in-bounds point at an accepted calibration location.
    flags, _, reasons = model.ood_gate.evaluate(cal[:1], np.array([2 * model.ood_gate.thresholds[2]]))
    assert flags[0] and reasons == (("latent_gp_uncertainty",),)


def test_closed_loop_separates_errors_and_checks_isolation_first(paired_problem):
    train, cal, _, test, _, model = paired_problem
    landmark = FrozenExperimentalBenchmark("frozen_1p60", "La3Ni2O7", "Ni L3", "", 0, [1.6])

    def high(row):
        return _bilayer_cut(float(row[0]), "high")

    def medium(row):
        return _bilayer_cut(float(row[0]), "medium")

    for seen in (train[:1], cal[:1], train[:1] + .0001):
        with pytest.raises(SplitLeakageError):
            run_closed_loop_verification(model, seen, lambda _: pytest.fail("solver invoked before isolation"), medium)
    with pytest.raises(SplitLeakageError):
        run_closed_loop_verification(model, test, high, lambda _: pytest.fail("leaked probe"), X_ood=train[:1])
    report = run_closed_loop_verification(model, test, high, medium, reference_peak_ev=landmark,
                                          X_ood=np.array([[.865]]))
    reference, base = _cuts(test, "high"), _cuts(test, "medium")
    pred = model.predict(test, base, fallback_on_ood=False)
    expect = np.sqrt(np.mean((reference - pred.mean_spectra)**2))
    assert report["emulator_error"]["rmse"] == pytest.approx(expect)
    assert report["fidelity_gap_error"]["rmse"] == pytest.approx(np.sqrt(np.mean((base - reference)**2)))
    peaks = model.high_spec.eloss_ev[reference.argmax(axis=-1)]
    discrepancy = report["physical_model_discrepancy"]
    assert discrepancy["dataset_id"] == landmark.dataset_id
    assert discrepancy["peak_mae_mev"] == pytest.approx(np.mean(abs(peaks - 1.60)) * 1000)
    assert discrepancy["provenance"] == "evaluation_landmark_only"
    assert report["ood_verification"]["fallback_error"] == 0.
    assert report["ood_verification"]["n_fallback"] == 1
    assert report["ood_verification"]["holdout_accepted"] > 0


@pytest.mark.parametrize("local", [False, True])
def test_gp_persistence_rebuilds_predictions_without_optimization(paired_problem, tmp_path, monkeypatch, local):
    train, _, _, test, fit, original = paired_problem
    model = fit(train, local_k=3) if local else original
    base = _cuts(test, "medium")
    before = model.predict(test, base)
    mu, var = model.gp.predict(model.bounds.normalize(test))
    assert mu.shape == var.shape and np.all(var >= 0) and np.any(var > 0)
    path = tmp_path if local else tmp_path / "state"
    model.save_npz_json(path)
    monkeypatch.setattr(em.GaussianProcessSurrogate, "fit", lambda *args, **kw: pytest.fail("refit GP on load"))
    restored = MultiFidelityRIXSEmulator.load_npz_json(path)
    after = restored.predict(test, base)
    for key in ("mean_spectra", "std_spectra", "lower_95", "upper_95", "is_ood", "ood_scores"):
        np.testing.assert_array_equal(getattr(after, key), getattr(before, key))
    assert after.ood_reasons == before.ood_reasons
    assert restored.training_provenance == model.training_provenance


def test_resmlp_exact_gradient_including_skip_connections(monkeypatch):
    optimize = em.minimize
    rng = np.random.Generator(np.random.Philox(16))

    def checked(fun, x0, **kwargs):
        assert kwargs["method"] == "L-BFGS-B" and kwargs["jac"] is True
        value, gradient = fun(x0)
        assert np.isfinite(value)
        for direction in rng.normal(size=(4, len(x0))):
            direction /= np.linalg.norm(direction)
            step = 2e-6 * direction
            difference = (fun(x0 + step)[0] - fun(x0 - step)[0]) / 4e-6
            assert gradient @ direction == pytest.approx(difference, abs=1e-8)
        return optimize(fun, x0, **kwargs)

    monkeypatch.setattr(em, "minimize", checked)
    # These are scalar regression labels for the backbone derivative check.
    X = rng.normal(size=(9, 3))
    net = ResMLPBackbone(n_blocks=2, hidden_width=4, max_iter=5).fit(X, X[:, :2])
    assert net.predict(X).shape == (9, 2)
