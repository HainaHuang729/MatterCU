"""Production release evidence, frozen group identities, simultaneous coverage and routing."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from mattercu.contracts import OutOfDistributionError, ProvenanceViolationError, ValidatedModelRecord
from mattercu.emulator import (FidelitySpec, MultiFidelityRIXSEmulator, ParameterBounds, SplitIsolationContract,
                               SplitLeakageError, ValidatedNativeSolver, conformal_quantile,
                               run_closed_loop_verification, select_active_learning_batch)


def digest(text):
    return sha256(text.encode()).hexdigest()


def evidence(**values):
    payload = json.dumps(values, sort_keys=True)
    return ValidatedModelRecord.from_evidence(payload, digest(payload))


def inputs():
    spec = FidelitySpec("high", "cluster", ("local_dd_ct",), np.arange(3.), np.array([853.]),
                        "native_solver_simulation", model_hash=digest("frozen-model"), input_hash=digest("orbitals"),
                        material="NiO", domain="Ni L3", observable_definition="pi-in, sigma-out, intrinsic density/eV")
    record = evidence(model_hash=spec.model_hash, input_hash=spec.input_hash, material=spec.material,
                      channel="local_dd_ct", domain=spec.domain, observable_definition=spec.observable_key,
                      fit_group="development inputs", validation_group="independent reference", validation_count=20,
                      parameter_bounds=[("x", -1., 2.), ("angle", 0., 1.)], eigen_residual=2e-14,
                      shifted_residual=3e-13, converged=True, validation_passed=True)
    bounds = ParameterBounds(("x", "angle"), np.zeros(2), np.ones(2))
    return spec, record, bounds


def emulator(contract=None, records=None):
    spec, record, bounds = inputs()
    return MultiFidelityRIXSEmulator(bounds, spec, target_channel="local_dd_ct", n_components=2, max_iter=6,
                                     split_contract=contract or SplitIsolationContract(bounds, active_parameters=("x",)),
                                     validated_records=[record] if records is None else records)


def coords(x):
    x = np.asarray(x)
    return np.column_stack([x, .25+.45*x])


TRAIN, POOL, TUNE, TEST = map(coords, ([.01, .2, .5, .8, .99], [.33, .44], [.11, .89], [.29, .71]))
CAL = coords(np.arange(1, 20)/22+.002)


def labels(x):
    return np.column_stack([1+x[:, 0], 2+x[:, 0]**2, 1.4-.2*x[:, 0]])


def groups():
    return dict(X_pool=POOL, X_tune=TUNE, X_holdout=TEST)


def test_release_requires_verified_identity_independent_evidence_and_native_labels():
    spec, r, bounds = inputs()
    original = json.loads(r.evidence_json)
    assert r.key != evidence(**{**original, "input_hash": digest("other input")}).key
    with pytest.raises(ValueError, match="does not certify"):
        replace(r, input_hash=digest("other input"))
    with pytest.raises(ValueError, match="checksum"):
        ValidatedModelRecord.from_evidence(r.evidence_json+" ", r.evidence_hash)
    with pytest.raises(OutOfDistributionError, match="validated"):
        MultiFidelityRIXSEmulator(bounds, spec, target_channel="local_dd_ct")
    for replacement in (dict(model_hash=digest("other")), dict(observable_definition="different detector"),
                        dict(channel="other"), dict(material="other"), dict(domain="other")):
        with pytest.raises(OutOfDistributionError):
            emulator(records=[evidence(**{**original, **replacement})])
    for replacement in (dict(validation_group=r.fit_group), dict(validation_passed=False),
                        dict(used_target_observables=("RIXS",)), dict(eigen_residual=np.nan),
                        dict(shifted_residual=1.e-4), dict(precision="mixed")):
        with pytest.raises(ValueError):
            replace(r, **replacement)
    for provenance in ("target_derived_labels", "measured RIXS", "target_spectrum_fit"):
        with pytest.raises(ProvenanceViolationError):
            emulator().fit(TRAIN, labels(TRAIN), training_provenance=provenance, **groups())


def test_all_four_design_groups_use_material_and_active_coordinates_before_acquisition():
    _, _, bounds = inputs()
    contract = SplitIsolationContract(bounds, holdout_materials=("NdNiO2",), active_parameters=("x",))
    m = emulator(contract)
    with pytest.raises(SplitLeakageError, match="held-out material"):
        m.fit(TRAIN, labels(TRAIN), X_pool=POOL, pool_materials=["NiO", "NdNiO2"], X_tune=TUNE,
              X_holdout=TEST, test_materials="NdNiO2")
    for source, other in (("X_tune", TRAIN), ("X_pool", TUNE), ("X_holdout", POOL), ("X_cal", TEST)):
        opts = groups()
        duplicate = other.copy()
        duplicate[:, 1] = .94  # different geometry of the same active model
        opts[source] = duplicate
        if source == "X_cal":
            opts["Y_high_cal"] = labels(duplicate)
        with pytest.raises(SplitLeakageError, match="Duplicate"):
            emulator().fit(TRAIN, labels(TRAIN), **opts)
    m = emulator().fit(TRAIN, labels(TRAIN), **groups())
    selected = select_active_learning_batch(m, POOL, batch_size=1)
    with pytest.raises(SplitLeakageError):
        select_active_learning_batch(m, TEST, batch_size=1)
    with pytest.raises(SplitLeakageError):
        m.fit(np.vstack([TRAIN, TEST[:1]]), labels(np.vstack([TRAIN, TEST[:1]])))
    acquired = np.vstack([TRAIN, POOL[selected]])
    m.fit(acquired, labels(acquired))
    with pytest.raises(ValueError, match="frozen"):
        m.calibrate(CAL, labels(CAL))
    gate_before = m.ood_gate.thresholds.copy()
    m.freeze_acquisitions().calibrate(CAL, labels(CAL))
    np.testing.assert_array_equal(m.ood_gate.thresholds, gate_before)
    with pytest.raises(ValueError, match="frozen"):
        select_active_learning_batch(m, POOL, batch_size=1)
    with pytest.raises(ValueError, match="frozen"):
        m.fit(TRAIN, labels(TRAIN))


def test_synthetic_regression_without_evidence_cannot_acquire_or_invoke_native():
    spec, _, bounds = inputs()
    model = MultiFidelityRIXSEmulator(bounds, replace(spec, purpose="synthetic_benchmark"),
                                      target_channel="local_dd_ct", max_iter=5)
    model.fit(TRAIN, labels(TRAIN))
    with pytest.raises(OutOfDistributionError):
        select_active_learning_batch(model, POOL, batch_size=1)
    with pytest.raises(OutOfDistributionError):
        model.predict(coords([1.2]), native_solver=lambda _: pytest.fail("uncertified native call"))


def calibrated(monkeypatch, n=19):
    m = emulator()
    # Known regression mean and binwise scales expose the exact nonconformity scores.
    def prediction(u, base, mean, var):
        return np.full((len(u), 3), 2.), np.broadcast_to([1., 2., 4.], (len(u), 3))
    monkeypatch.setattr(m, "_spectral_prediction", prediction)
    y = np.full((n, 3), 2.)
    y[np.arange(n), np.arange(n)%3] += np.arange(1, n+1)*np.take([1., 2., 4.], np.arange(n)%3)
    m.fit(TRAIN, labels(TRAIN), X_cal=CAL[:n], Y_high_cal=y, **groups())
    return m


def test_spectrum_order_statistic_release_and_calibration_sample_size(monkeypatch):
    m = calibrated(monkeypatch)
    assert m.bands["NiO"] == (19, 14., 19.)  # ceil(20*.68) and ceil(20*.95)
    assert conformal_quantile([7., 1., 3., 4.], .68) == 7.
    assert conformal_quantile(np.arange(1, 75), .68) == 51
    assert np.isinf(conformal_quantile([7., 1., 3., 4.], .95))
    _, record, _ = inputs()
    route = ValidatedNativeSolver(record, lambda x: np.array([3., 2., 2.]))
    report = run_closed_loop_verification(m, TEST, route)
    stats = report["coverage_by_domain"]["Ni L3"]["NiO"]
    assert stats["holdout_count"] == 2 and stats["calibration_count"] == 19 and stats["passed"]
    assert stats["coverage_68"] == stats["coverage_95"] == 1.
    assert stats["coverage_95_ci95"][0] < 1 and stats["coverage_95_ci95"][1] == 1
    assert stats["mean_interval_width_95"] > stats["mean_interval_width_68"] > 0.
    assert report["unassisted_holdout_error"]["rmse"] == pytest.approx(1/np.sqrt(3))
    inside = m.predict(TRAIN[2:3])
    assert not inside.used_native_fallback.any()
    np.testing.assert_allclose(inside.std_spectra, [[14., 28., 56.]])
    short = calibrated(monkeypatch, n=4)
    with pytest.raises(OutOfDistributionError):
        short.predict(TRAIN[2:3])
    assert short.predict(TRAIN[2:3], native_solver=route).used_native_fallback.all()


def test_undercoverage_and_ood_route_only_to_native_domain_preserving_budgets(monkeypatch, tmp_path):
    m = calibrated(monkeypatch)
    _, r, _ = inputs()
    native = ValidatedNativeSolver(r, lambda x: np.array([82., 2., 2.]))
    with pytest.raises(OutOfDistributionError):
        run_closed_loop_verification(m, TEST, native.solve)
    with pytest.raises(SplitLeakageError):
        run_closed_loop_verification(m, TEST[:1], native)
    report = run_closed_loop_verification(m, TEST, native, X_ood=coords([1.2]))
    stats = report["coverage_by_domain"]["Ni L3"]["NiO"]
    assert not stats["passed"] and stats["coverage_95"] == 0.
    assert report["unassisted_holdout_error"]["rmse"] == pytest.approx(80/np.sqrt(3))
    assert report["holdout_fallback_frequency"] == 1. and report["ood_verification"]["fallback_error"] == 0.
    assert report["ood_verification"]["n_fallback"] == 1
    budget = dict(physical=.4, numerical=2.e-12, detector=.1)
    for point in (TRAIN[:1], coords([1.2])):
        result = m.predict(point, native_solver=native, error_budget=budget)
        np.testing.assert_array_equal(result.mean_spectra, [[82.,2.,2.]])
        assert result.error_budgets == ({**budget, "emulator": 0.},)
        assert result.used_native_fallback.tolist() == [True] and not result.std_spectra.any()
        other = evidence(**{**json.loads(r.evidence_json), "input_hash": digest("wrong")})
        for bad in (None, native.solve, ValidatedNativeSolver(other, native.solve)):
            with pytest.raises(OutOfDistributionError):
                m.predict(point, native_solver=bad)
    with pytest.raises(OutOfDistributionError):
        m.predict(coords([1.2]), domains="O K", native_solver=native)
    with pytest.raises(OutOfDistributionError):
        m.predict(np.array([[2.1,.5]]), native_solver=native)
    m.save_npz_json(tmp_path)
    restored = MultiFidelityRIXSEmulator.load_npz_json(tmp_path)
    assert restored.records == m.records and restored.bands == m.bands and restored.frozen
    assert restored.coverage_by_material == m.coverage_by_material
    with pytest.raises(OutOfDistributionError):
        restored.predict(TRAIN[:1])
