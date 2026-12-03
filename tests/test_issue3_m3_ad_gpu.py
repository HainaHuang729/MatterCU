"""Independent dense, finite-difference and inference checks for Issue #3 M3."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from nickelsim.backends.jax_backend import HAS_JAX
from nickelsim.rixs.bilayer_embedding import BilayerEmbeddingConfig, BilayerEmbeddingModel
from nickelsim.rixs.differentiable import (
    SUPPORTED_AD_PARAMETERS,
    CandidateProbeExperiment,
    DifferentiableRIXSModel,
    DualArray,
    compute_fisher_identifiability,
    dual_solve,
    gradient_optimize_rixs_parameters,
    rank_next_experiments_by_eig,
    run_hmc_posterior,
)
from nickelsim.rixs.gpu_backend import (
    BatchCheckpointStore,
    BatchRIXSExecutor,
    DLPackBuffer,
    MixedPrecisionParityGate,
    NumericalModeConfig,
    estimate_rixs_memory_budget,
    from_dlpack_capsule,
    to_dlpack_capsule,
)
from nickelsim.rixs.prediction_config import ProvenanceViolationError
from nickelsim.rixs.spectrometer import RIXSGeometry
from nickelsim.uncertainty.inference import compute_split_rhat


ATOMIC = BilayerEmbeddingConfig(model_type="single_site_atomic_3d8", zeeman_splitting_ev=0.0)
GEOM = RIXSGeometry(853.0, two_theta_deg=139.0, theta_deg=32.0, phi_deg=23.0)
ATOMIC_NAMES = (
    "F0_dd_ev", "F2_dd_ev", "F4_dd_ev", "F0_dp_ev", "F2_dp_ev", "G1_dp_ev", "G3_dp_ev",
    "zeta_3d_ev", "zeta_2p_ev", "ten_dq_ev", "ds_ev", "dt_ev", "gamma_ev", "edge_energy_ev",
    "theta_deg", "two_theta_deg", "phi_deg",
)
BATH_NAMES = (
    "t_perp_ev", "delta_apical_ev", "v_planar_bath_ev", "delta_planar_ev",
    "u_pd_screen_ev", "j_interlayer_ev",
)


def test_dual_array_complex_broadcast_reductions_and_solve():
    rng = np.random.default_rng(941)
    a = 3 * np.eye(2) + 0.2j * rng.normal(size=(2, 2))
    b = rng.normal(size=(2, 2)) + 0.2j * rng.normal(size=(2, 2))
    v = np.array([1.2, 1.4])
    tangents = [rng.normal(size=x.shape + (3,)) + 0.2j * rng.normal(size=x.shape + (3,))
                for x in (a, b, v)]
    ad, bd, vd = (DualArray(x, dx) for x, dx in zip((a, b, v), tangents))

    def expressions(x, y, z, dual):
        w = ((x + z) @ (y - 0.2)) * z / (1.0 + x)
        s = w.sin() + w.cos() if dual else np.sin(w) + np.cos(w)
        t = (s * 0.1).exp() if dual else np.exp(s * 0.1)
        t = t.sqrt() if dual else np.sqrt(t)
        power = w.abs2() if dual else np.abs(w) ** 2
        return (s, t.sum(axis=0), (t.conj() @ w).trace(), w.real, w.imag, power,
                dual_solve(x, y) if dual else np.linalg.solve(x, y))

    observed = expressions(ad, bd, vd, True)
    expected = expressions(a, b, v, False)
    for ag, ref in zip(observed, expected):
        np.testing.assert_allclose(ag.val, ref, atol=1e-13)
        assert ag.deriv.shape == np.shape(ref) + (3,)
    for k in range(3):
        h = 1e-6
        plus = [x + h * dx[..., k] for x, dx in zip((a, b, v), tangents)]
        minus = [x - h * dx[..., k] for x, dx in zip((a, b, v), tangents)]
        for ag, hi, lo in zip(observed, expressions(*plus, False), expressions(*minus, False)):
            np.testing.assert_allclose(ag.deriv[..., k], (hi - lo) / (2 * h), atol=1e-8)


def test_batched_complex_dual_vector_solves_and_scalar_sum():
    rng = np.random.default_rng(12)
    a = 3 * np.eye(2) + 0.1j * rng.normal(size=(3, 2, 2))
    da = rng.normal(size=(3, 2, 2, 2)) + 0.2j * rng.normal(size=(3, 2, 2, 2))
    for rhs_shape in ((2,), (3, 2, 1)):
        b = rng.normal(size=rhs_shape) + 0.3j * rng.normal(size=rhs_shape)
        db = rng.normal(size=rhs_shape + (2,)) + 0.1j * rng.normal(size=rhs_shape + (2,))
        actual = dual_solve(DualArray(a, da), DualArray(b, db))

        def solve_each(matrices, rhs):
            return np.stack([np.linalg.solve(m, rhs if rhs.ndim == 1 else rhs[i])
                             for i, m in enumerate(matrices)])

        np.testing.assert_allclose(actual.val, solve_each(a, b), atol=1e-14)
        for k in range(2):
            h = 1e-6
            plus = solve_each(a + h*da[..., k], b + h*db[..., k])
            minus = solve_each(a - h*da[..., k], b - h*db[..., k])
            np.testing.assert_allclose(actual.deriv[..., k], (plus - minus)/(2*h), atol=5e-10)
    scalar = DualArray(np.asarray(2+1j), np.array([1.-2j, -0.5j]))
    reduced = scalar.sum(axis=np.int64(0))
    assert reduced.val == scalar.val and reduced.val.shape == ()
    np.testing.assert_array_equal(reduced.deriv, scalar.deriv)


def _dense_spectra(model, om, loss, geom, temperature, *, outgoing="pi", exclude=0):
    incoming = geom.polarization_in("CL")
    channels = ("pi", "sigma") if outgoing == "unpolarized" else (outgoing,)
    emissions = np.array([geom.polarization_out(p) for p in channels])
    return (model.compute_xas(om, incoming, temperature),
            model.compute_rixs_2d(om, loss, incoming, emissions, intrinsic_fwhm_ev=0.1,
                                  temperature_k=temperature, exclude_gs_manifold_dim=exclude))


@pytest.mark.parametrize("kind", ["atomic", "embedded"])
def test_all_rixs_and_xas_jacobians_against_dense_central_fd(kind):
    assert set(SUPPORTED_AD_PARAMETERS) == set(ATOMIC_NAMES + BATH_NAMES)
    names = ATOMIC_NAMES if kind == "atomic" else BATH_NAMES
    config = ATOMIC if kind == "atomic" else BilayerEmbeddingConfig(
        max_bath_holes=1, zeeman_splitting_ev=0.0, u_pd_screen_ev=0.3, j_interlayer_ev=0.02)
    temperature = 50.0 if kind == "atomic" else 20.0
    om = np.array([853.16])
    loss = np.array([0.013, 0.25, 1.19])
    dense = BilayerEmbeddingModel(config)

    def origin(m):
        v = m.evecs_inter[:, 0]
        return np.vdot(v, m.H_inter @ v).real

    # The two experiments have different physical incident energies. The unanchored
    # experiment holds the raw core energy fixed throughout the differentiation.
    base_raw_origin = origin(dense)
    om_by_anchor = {True: om, False: om + base_raw_origin}
    jacobians = {}
    for anchored, grid in om_by_anchor.items():
        model = DifferentiableRIXSModel(config, GEOM, fixed_edge_anchor=anchored)
        xas, jx, _ = model.xas_and_jacobian(grid, names, temperature_k=temperature, pol_in="CL")
        rixs, jr, diag = model.rixs_and_jacobian(
            grid, loss, names, intrinsic_fwhm_ev=0.1, temperature_k=temperature, pol_in="CL", pol_out="pi")
        expected = _dense_spectra(dense, om, loss, GEOM, temperature)
        for value, ref in zip((xas, rixs), expected):
            np.testing.assert_allclose(value, ref, rtol=2e-8, atol=3e-9)
        assert jx.shape == xas.shape + (len(names),)
        assert jr.shape == rixs.shape + (len(names),)
        assert diag["inter_gs_degeneracy"] >= 1
        assert np.isfinite(jx).all() and np.isfinite(jr).all()
        jacobians[anchored] = jx, jr
        del model

    h = 2e-5
    for k, name in enumerate(names):
        pairs = []
        for sign in (1, -1):
            if hasattr(config, name):
                c = replace(config, **{name: getattr(config, name) + sign * h})
                m, geom = BilayerEmbeddingModel(c), GEOM
            else:
                m = dense
                geom = replace(GEOM, **{name: getattr(GEOM, name) + sign * h})
            # Dense ED always aligns to the core threshold. Shifting the incident
            # energy by its independently measured raw E0 undoes this convention.
            raw_origin = origin(m)
            pairs.append({anchor: _dense_spectra(
                m, grid if anchor else grid - raw_origin, loss, geom, temperature)
                for anchor, grid in om_by_anchor.items()})
        for anchored in om_by_anchor:
            for j, plus, minus in zip(jacobians[anchored], pairs[0][anchored], pairs[1][anchored]):
                np.testing.assert_allclose(
                    j[..., k], (plus - minus) / (2 * h), rtol=2e-4, atol=2e-7,
                    err_msg=f"{kind}, {name}, fixed_edge_anchor={anchored}")


def test_degenerate_manifold_anchor_and_fd_step_convergence():
    spherical = replace(ATOMIC, ten_dq_ev=0.0, ds_ev=0.0, dt_ev=0.0)
    model = DifferentiableRIXSModel(spherical, GEOM)
    om, loss = [853.14], [0.02, 1.3]
    names = ("F2_dd_ev", "G1_dp_ev")
    _, jac, diag = model.rixs_and_jacobian(om, loss, names)
    reference = BilayerEmbeddingModel(spherical)
    multiplicity = np.count_nonzero(reference.evals_inter_ev - reference.evals_inter_ev[0] < 1e-11)
    assert diag["inter_gs_degeneracy"] == multiplicity > 1
    assert np.isfinite(jac).all()
    h = 2e-5
    for k, name in enumerate(names):
        spectra = []
        for step in (h, -h):
            dense = BilayerEmbeddingModel(replace(spherical, **{name: getattr(spherical, name) + step}))
            spectra.append(dense.compute_rixs_2d(
                om, loss, GEOM.polarization_in("pi"),
                [GEOM.polarization_out(p) for p in ("pi", "sigma")],
                temperature_k=20.0, intrinsic_fwhm_ev=0.08))
        np.testing.assert_allclose(jac[..., k], (spectra[0] - spectra[1]) / (2*h), atol=3e-7, rtol=1e-4)
    report = model.verify_gradients_against_fd(
        ["gamma_ev"], om, loss, step_sizes=(1e-2, 1e-3, 1e-4))
    errors = [step["max_abs_error"] for step in report["steps"]]
    assert 0 < errors[2] < 0.03 * errors[1] < 0.03**2 * errors[0]


@pytest.mark.parametrize("exclude_ground", [False, True])
def test_crystal_field_splits_exact_multiplets_without_singular_rixs_gradients(exclude_ground):
    spherical = replace(ATOMIC, ten_dq_ev=0., ds_ev=0., dt_ev=0.)
    dense = BilayerEmbeddingModel(spherical)
    v = dense.evecs_inter[:, 0]
    raw_om = np.array([853.13 + np.vdot(v, dense.H_inter @ v).real])
    loss = np.array([0.015, 0.36, 1.28])
    model = DifferentiableRIXSModel(spherical, GEOM, fixed_edge_anchor=False)
    exclude = np.count_nonzero(dense.evals_init_ev < 1e-11) if exclude_ground else 0
    _, jac, _ = model.rixs_and_jacobian(
        raw_om, loss, ["ds_ev"], temperature_k=800., intrinsic_fwhm_ev=0.1, pol_in="CL",
        pol_out="pi", exclude_gs_manifold_dim=exclude)
    h = 1e-5
    curves = []
    for ds in (h, -h):
        m = BilayerEmbeddingModel(replace(spherical, ds_ev=ds))
        w = m.evecs_inter[:, 0]
        aligned = raw_om - np.vdot(w, m.H_inter @ w).real
        # Use the smooth centroid anchor of the original degenerate initial
        # manifold. Dense ED subtracts the lowest split branch from every E_i.
        ground_dim = np.count_nonzero(dense.evals_init_ev < 1e-11)
        aligned -= m.evals_init_ev[:ground_dim].mean()
        curves.append(_dense_spectra(m, aligned, loss, GEOM, 800., exclude=exclude)[1])
    np.testing.assert_allclose(jac[..., 0], (curves[0] - curves[1]) / (2*h), atol=3e-7, rtol=2e-5)

    almost = replace(spherical, zeeman_splitting_ev=2e-7)
    _, _, diag = DifferentiableRIXSModel(almost, GEOM).xas_and_jacobian([853.13], ["gamma_ev"])
    assert diag["inter_gs_degeneracy"] == 1 and diag["near_degenerate_warning"]


def test_thermal_gradient_verification_at_dense_occupation_cutoff():
    config = replace(ATOMIC, zeeman_splitting_ev=1e-4)
    dense = BilayerEmbeddingModel(config)
    # Set the first orbital excitation exactly at the legacy dense occupancy
    # threshold. Perturbing the crystal field moves it across that threshold.
    temperature = brentq(lambda t: dense._boltzmann_weights(t)[3] - 1e-8, 10., 2000.)
    h = 1e-6
    weights = []
    for delta in (-h, h):
        shifted = BilayerEmbeddingModel(replace(config, ten_dq_ev=config.ten_dq_ev + delta))
        weights.append(shifted._boltzmann_weights(temperature)[3])
    assert min(weights) < 1e-8 < max(weights)
    model = DifferentiableRIXSModel(config, GEOM)
    for loss in (None, [0.013, 0.2, 1.19]):
        report = model.verify_gradients_against_fd(
            ["ten_dq_ev"], [853.16], loss, step_sizes=(5*h, h), temperature_k=temperature)
        assert max(row["max_abs_error"] for row in report["steps"]) < 2e-7


def test_fisher_svd_prior_and_sloppy_directions():
    j = np.array([[[1., 0.], [0., 2.]], [[0., 1.], [1., 1.]]])
    sigma = np.array([[0.5, 0.7], [1.4, 1.1]])
    prior = np.array([2., 3.])
    j_white = (j / sigma[..., None]).reshape(-1, 2)
    fisher = j_white.T @ j_white
    report = compute_fisher_identifiability(j, sigma, ["u", "v"], prior)
    posterior = np.linalg.inv(fisher + np.diag(prior**-2))
    np.testing.assert_allclose(report.fisher_matrix, fisher)
    np.testing.assert_allclose(report.posterior_covariance, posterior)
    np.testing.assert_allclose(report.singular_values, np.linalg.svd(j_white, compute_uv=False))
    v = report.right_singular_vectors
    np.testing.assert_allclose(v @ fisher @ v.T, np.diag(report.singular_values**2), atol=1e-13)
    np.testing.assert_allclose(report.condition_number, np.linalg.cond(fisher))
    np.testing.assert_allclose(report.contraction_ratios, np.sqrt(np.diag(posterior)) / prior)
    np.testing.assert_allclose(report.cramer_rao_bounds, np.diag(np.linalg.inv(fisher)))
    weak = compute_fisher_identifiability([[1., 0.], [2., 0.]], 1., ["a", "b"], prior)
    assert np.isinf(weak.condition_number)
    np.testing.assert_allclose(weak.contraction_ratios[1], 1)


def test_bounded_map_recovers_synthetic_linewidth_and_protects_blind_mode():
    om, loss = np.array([853.06, 853.3]), np.array([0.025, 0.3, 1.2])

    def forward(q):
        return DifferentiableRIXSModel(replace(ATOMIC, gamma_ev=q[0]), GEOM).rixs_and_jacobian(
            om, loss, ["gamma_ev"])

    target = forward([0.26])[0]
    result = gradient_optimize_rixs_parameters(
        forward, [0.35], target, 0.005, [(0.17, 0.43)], provenance_mode="literature_constrained")
    assert result.success
    np.testing.assert_allclose(result.x, [0.26], atol=1e-6)

    def forbidden(*_):
        pytest.fail("blind-mode check must precede every forward evaluation")

    with pytest.raises(ProvenanceViolationError):
        gradient_optimize_rixs_parameters(forbidden, [], None, 0, [], provenance_mode="ab_initio")


def test_hmc_fisher_preconditioning_gaussian_posterior_philox_repeatability():
    mu = np.array([1.2, -0.8])
    cov = np.array([[0.3, 0.12], [0.12, 0.7]])
    precision = np.linalg.inv(cov)

    def logp(q):
        d = q - mu
        return -0.5 * d @ precision @ d, -precision @ d

    settings = dict(step_size=0.17, n_leapfrog=9, n_samples=220, n_warmup=30,
                    n_chains=3, seed=79, mass_matrix_inv=cov)
    draws = run_hmc_posterior(logp, [0., 0.], ["u", "v"], **settings)
    repeated = run_hmc_posterior(logp, [0., 0.], ["u", "v"], **settings)
    assert draws.samples.shape == (3, 220, 2)
    np.testing.assert_array_equal(draws.samples, repeated.samples)
    assert 0.65 < draws.acceptance_rate <= 1
    np.testing.assert_allclose(draws.split_rhat, compute_split_rhat(draws.samples))
    assert np.max(draws.split_rhat) < 1.15 and np.min(draws.ess) > 20
    flat = draws.samples.reshape(-1, 2)
    np.testing.assert_allclose(flat.mean(axis=0), mu, atol=0.1)
    np.testing.assert_allclose(np.cov(flat.T), cov, atol=0.1)


def test_non_rixs_expected_information_gain_and_predictive_variance():
    prior = np.array([2., 1.])
    existing = np.array([[1., 0.1], [0.1, 0.6]])
    target_j = np.array([[1., 3.], [0., 2.]])
    candidates = [CandidateProbeExperiment(probe.upper(), probe, np.array([[i, 1.]]), 0.5)
                  for i, probe in enumerate(("raman", "xas", "exafs", "xrd", "xps"))]
    report = rank_next_experiments_by_eig(candidates, prior, existing, target_j)
    current = np.linalg.inv(existing + np.diag(prior**-2))
    np.testing.assert_allclose(report.current_covariance, current)
    assert {row.probe for row in report.rankings} == {candidate.probe for candidate in candidates}
    assert np.all(np.diff([row.eig for row in report.rankings]) <= 0)
    for row in report.rankings:
        j = next(c.jacobian for c in candidates if c.name == row.name)
        post = np.linalg.inv(np.linalg.inv(current) + 4 * j.T @ j)
        reduction = current - post
        np.testing.assert_allclose(row.posterior_covariance, post)
        np.testing.assert_allclose(row.eig, 0.5 * np.log(np.linalg.det(current) / np.linalg.det(post)))
        np.testing.assert_allclose(row.d_optimality, 2 * row.eig)
        np.testing.assert_allclose(row.a_optimality, np.trace(reduction))
        np.testing.assert_allclose(row.predictive_variance_reduction, np.trace(target_j @ reduction @ target_j.T))
    with pytest.raises(ProvenanceViolationError):
        rank_next_experiments_by_eig([CandidateProbeExperiment("target", "rixs", target_j, 1.)], prior)


def test_eig_preserves_unobserved_direction_for_precise_rank_one_probe():
    probe = CandidateProbeExperiment("sum of coordinates", "xas", [[1., 1.]], 1e-10)
    row = rank_next_experiments_by_eig([probe], [1., 1.]).rankings[0]
    np.testing.assert_allclose(row.posterior_covariance, [[0.5, -0.5], [-0.5, 0.5]], atol=1e-14)
    np.testing.assert_allclose(row.eig, 0.5 * np.log1p(2e20), rtol=1e-14)


def test_numerical_modes_orthogonal_memory_planning_and_cosmology_rejection():
    for mode in ("strict", "balanced", "fast", "ensemble"):
        for prediction in ("ab_initio", "literature_constrained", "sample_constrained"):
            config = NumericalModeConfig(numerical_mode=mode, prediction_mode=prediction)
            assert (config.numerical_mode, config.prediction_mode) == (mode, prediction)
    for name in ("TreePM", "3LPT", "FoF"):
        with pytest.raises(ValueError):
            NumericalModeConfig(numerical_mode=name)
    with pytest.raises(ValueError):
        NumericalModeConfig(prediction_mode="fast")
    one = estimate_rixs_memory_budget(45, 60, 3, 50)
    four = estimate_rixs_memory_budget(45, 60, 3, 50, batch_size=4)
    assert one.hamiltonian_bytes >= 16 * (45**2 + 60**2)
    assert one.total_bytes == one.hamiltonian_bytes + one.workspace_bytes + one.dipole_bytes + one.output_bytes
    assert one.total_mib == one.total_bytes / 1024**2
    assert four.total_bytes > one.total_bytes


def test_workspace_limit_chunks_batch_and_rejects_oversize_model():
    executor = BatchRIXSExecutor(device="cpu")
    configs = [ATOMIC] * 3
    om, loss = [853.11], [0.01, 1.3]
    size = estimate_rixs_memory_budget(45, 60, len(om), len(loss)).total_mib
    with pytest.raises(MemoryError):
        executor.run_grid(configs, om, loss, max_workspace_mib=0.5 * size)
    chunked = executor.run_grid(configs, om, loss, chunk_size=3, max_workspace_mib=1.5 * size)
    assert chunked.provenance["memory_plan"]["chunk_size"] == 1
    full = executor.run_grid(configs, om, loss, chunk_size=3)
    np.testing.assert_allclose(full.spectra, chunked.spectra, rtol=0, atol=1e-13)


def test_automatic_cpu_fallback_and_explicit_gpu_request(monkeypatch):
    import nickelsim.rixs.gpu_backend as backend

    monkeypatch.setattr(backend, "HAS_JAX", False)
    assert BatchRIXSExecutor(device="auto").hardware_info["backend_library"] == "numpy"
    with pytest.raises(RuntimeError, match="GPU"):
        BatchRIXSExecutor(device="gpu")


def test_precision_gate_rejects_shifted_negative_and_nonfinite_spectra():
    grid = np.array([0., 0.1, 0.2, 0.3])
    ref = np.array([[0.2, 1., 0.6, 0.1], [0.1, 0.3, 1., 0.5]])
    gate = MixedPrecisionParityGate(NumericalModeConfig(numerical_mode="fast"))
    candidate = ref * 1.001
    accepted, report = gate.enforce(ref, candidate, grid)
    np.testing.assert_array_equal(accepted, candidate)
    assert report.parity_passed and not report.fallback_triggered
    assert report.peak_mae_mev == 0
    np.testing.assert_allclose(report.rel_area_err, 0.001)
    shifted = np.roll(ref, 1, axis=-1)
    accepted, report = gate.enforce(ref, shifted, grid)
    assert not report.parity_passed and report.fallback_triggered
    assert report.peak_mae_mev == pytest.approx(100.)
    np.testing.assert_array_equal(accepted, ref)
    for bad in (-1., np.nan, np.inf):
        candidate = ref.copy()
        candidate[0, 0] = bad
        accepted, report = gate.enforce(ref, candidate, grid)
        assert not report.parity_passed and report.fallback_triggered
        np.testing.assert_array_equal(accepted, ref)


def test_dlpack_numpy_exchange_aliases_source_storage():
    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    buffer = to_dlpack_capsule(arr)
    assert isinstance(buffer, DLPackBuffer)
    result = from_dlpack_capsule(buffer)
    assert np.shares_memory(result, arr)
    arr[1, 2] = 888.
    assert result[1, 2] == 888.
    np.testing.assert_equal(from_dlpack_capsule(arr.__dlpack__()), arr)


def test_hdf5_philox_checkpoint_keys_and_next_draw(tmp_path):
    path = tmp_path / "batch.h5"
    store = BatchCheckpointStore(path, "model-one", "ensemble", 12)
    rng = np.random.Generator(np.random.Philox(12))
    parameters = {"delta_planar_ev": float(rng.normal())}
    spectra, xas = rng.random((2, 3)), rng.random(2)
    store.save(0, parameters, spectra, xas, rng.bit_generator.state)
    resumed = BatchCheckpointStore(path, "model-one", "ensemble", 12)
    assert resumed.completed_indices() == (0,)
    p, s, x, state = resumed.load(0)
    assert p == parameters
    np.testing.assert_array_equal(s, spectra)
    np.testing.assert_array_equal(x, xas)
    restored = np.random.Generator(np.random.Philox(999))
    restored.bit_generator.state = state
    np.testing.assert_array_equal(restored.uniform(size=11), rng.uniform(size=11))
    for model_hash, mode, seed in (("other", "ensemble", 12), ("model-one", "strict", 12),
                                   ("model-one", "ensemble", 13)):
        assert BatchCheckpointStore(path, model_hash, mode, seed).completed_indices() == ()


def test_chunked_ensemble_interrupted_resume_bit_exact(tmp_path):
    configs = [replace(ATOMIC, gamma_ev=0.22 + 0.02 * i) for i in range(4)]
    executor = BatchRIXSExecutor(device="cpu", numerical_mode="ensemble")
    kwargs = dict(geometry=GEOM, seed=872, chunk_size=2, perturbation_stds={"ds_ev": 0.007})
    om, loss = [853.13], [0., 0.02, 0.7]
    uninterrupted = executor.run_grid(configs, om, loss, **kwargs)
    path = tmp_path / "resume.h5"
    executor.run_grid(configs[:2], om, loss, checkpoint_path=path, **kwargs)
    resumed = executor.run_grid(configs, om, loss, checkpoint_path=path, **kwargs)
    assert resumed.provenance["resumed_count"] == 2 and resumed.provenance["computed_count"] == 2
    np.testing.assert_array_equal(resumed.spectra, uninterrupted.spectra)
    np.testing.assert_array_equal(resumed.xas, uninterrupted.xas)


@pytest.mark.parametrize("mode", ["strict", "balanced"])
def test_cpu_batch_matches_dense_rixs_and_xas(mode):
    configs = [ATOMIC, replace(ATOMIC, ds_ev=0.08), replace(ATOMIC, gamma_ev=0.4)]
    om, loss = [852.92, 853.23], [0., 0.04, 0.8, 1.2]
    result = BatchRIXSExecutor(device="cpu", numerical_mode=mode).run_grid(
        configs, om, loss, geometry=GEOM, pol_in="CL", pol_out="unpolarized",
        intrinsic_fwhm_ev=0.1, temperature_k=60., exclude_gs_manifold_dim=3)
    assert result.spectra.shape == (3, 2, 4) and result.xas.shape == (3, 2)
    assert result.wall_time_s > 0 and result.steady_state_wall_time_s >= 0 and result.compile_time_s >= 0
    assert result.hardware_info["device_kind"] == "cpu"
    for k, config in enumerate(configs):
        x, r = _dense_spectra(BilayerEmbeddingModel(config), om, loss, GEOM, 60.,
                              outgoing="unpolarized", exclude=3)
        np.testing.assert_allclose(result.xas[k], x, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.spectra[k], r, rtol=0, atol=1e-12)


def test_fast_batch_gate_and_strict_fallback():
    options = dict(geometry=GEOM, temperature_k=80.)
    grid = [ATOMIC, replace(ATOMIC, ds_ev=0.09)], [853.05], np.linspace(0., 1.5, 15)
    fast = BatchRIXSExecutor(device="cpu", numerical_mode="fast").run_grid(*grid, **options)
    assert fast.parity_report.parity_passed and len(fast.provenance["parity_indices"]) >= 1
    config = NumericalModeConfig(numerical_mode="fast", max_norm_spec_err=0.)
    forced = BatchRIXSExecutor(device="cpu", config=config).run_grid(*grid, **options)
    assert forced.parity_report.fallback_triggered and not forced.parity_report.parity_passed
    assert forced.provenance["effective_numerical_mode"] == "strict"
    strict = BatchRIXSExecutor(device="cpu", numerical_mode="strict").run_grid(*grid, **options)
    np.testing.assert_array_equal(forced.spectra, strict.spectra)
    np.testing.assert_array_equal(forced.xas, strict.xas)


@pytest.mark.skipif(not HAS_JAX, reason="JAX optional on the CPU reference machine")
def test_live_jax_fp64_batched_reference_dlpack_and_fast_gate():
    import jax
    import jax.numpy as jnp

    platform = "gpu" if any(d.platform == "gpu" for d in jax.devices()) else "cpu"
    configs = [ATOMIC, replace(ATOMIC, ds_ev=0.10), replace(ATOMIC, gamma_ev=0.23)]
    om, loss = [853.11, 853.29], [0.015, 0.2, 1.23]
    settings = dict(geometry=GEOM, pol_in="CL", pol_out="unpolarized", intrinsic_fwhm_ev=0.1,
                    temperature_k=50., chunk_size=3)
    strict = BatchRIXSExecutor(device=platform, numerical_mode="strict").run_grid(configs, om, loss, **settings)
    assert strict.hardware_info["backend_library"].lower() == "jax"
    assert strict.hardware_info["device_kind"] == platform
    assert jax.config.x64_enabled and strict.spectra.dtype == np.float64
    for k, c in enumerate(configs):
        x, r = _dense_spectra(BilayerEmbeddingModel(c), om, loss, GEOM, 50., outgoing="unpolarized")
        np.testing.assert_allclose(strict.xas[k], x, atol=1e-11, rtol=0)
        np.testing.assert_allclose(strict.spectra[k], r, atol=1e-11, rtol=0)
    fast = BatchRIXSExecutor(device=platform, numerical_mode="fast").run_grid(configs, om, loss, **settings)
    assert fast.parity_report.parity_passed and not fast.parity_report.fallback_triggered
    assert np.isfinite(fast.spectra).all() and np.min(fast.spectra) >= 0
    source = jnp.asarray([1., 2., 3.], dtype=jnp.float64)
    received = from_dlpack_capsule(to_dlpack_capsule(source), backend="jax")
    assert received.dtype == source.dtype
    np.testing.assert_array_equal(np.asarray(received), np.asarray(source))

    # NumPy consumes CPU pointers. Align the NumPy allocation for zero-copy
    # import into XLA, and check pointer identity in both directions.
    storage = np.arange(32, dtype=np.float64)
    offset = ((-storage.ctypes.data) % 64) // storage.itemsize
    host = storage[offset:offset + 8]
    imported = from_dlpack_capsule(to_dlpack_capsule(host), backend="jax")
    roundtrip = from_dlpack_capsule(to_dlpack_capsule(imported), backend="numpy")
    assert np.shares_memory(roundtrip, host)
    np.testing.assert_array_equal(roundtrip, host)


@pytest.mark.skipif(not HAS_JAX, reason="JAX optional on the CPU reference machine")
def test_live_jax_jacfwd_of_fock_space_resolvent_contraction():
    """An independent complex FP64 dense solve, differentiated by JAX itself."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    config = replace(ATOMIC, zeeman_splitting_ev=1e-4)
    dense = BilayerEmbeddingModel(config)
    omega = 853.21
    loss = np.array([0.03, 0.27, 1.31])
    thermal_ev = 8.617333262e-5 * 80.
    energies = jnp.asarray(dense.evals_init_ev)
    weights = jax.nn.softmax(-energies / thermal_ev)
    lorentz = 0.05 / (np.pi * ((jnp.asarray(loss)[:, None, None] -
                                 (energies[:, None] - energies)) ** 2 + 0.05**2))
    v = dense.evecs_inter[:, 0]
    raw_ground = np.vdot(v, dense.H_inter @ v).real
    h_inter = jnp.asarray(dense.H_inter)
    identity = jnp.eye(len(h_inter), dtype=jnp.complex128)
    vertices = jnp.asarray(dense.D_abs @ dense.evecs_init)

    def spectrum(q):
        gamma, theta, two_theta, phi = q
        th, exit_angle, ph = jnp.deg2rad(jnp.array([theta, two_theta-theta, phi]))
        cp, sp = jnp.cos(ph), jnp.sin(ph)
        incoming = jnp.array([-jnp.sin(th)*cp, -jnp.sin(th)*sp, -jnp.cos(th)])
        outgoing = jnp.array([jnp.sin(exit_angle)*cp, jnp.sin(exit_angle)*sp, -jnp.cos(exit_angle)])
        din = jnp.tensordot(incoming, vertices, axes=1)
        dout = jnp.tensordot(outgoing, vertices, axes=1)
        detuning = omega - config.edge_energy_ev + raw_ground + 1j * gamma
        propagated = jax.vmap(
            lambda ei, column: jnp.linalg.solve((detuning + ei)*identity - h_inter, column),
            in_axes=(0, 1), out_axes=1,
        )(energies, din)
        amp = dout.conj().T @ propagated
        return jnp.sum(lorentz * (weights * jnp.abs(amp)**2), axis=(1, 2))

    names = ("gamma_ev", "theta_deg", "two_theta_deg", "phi_deg")
    q = jnp.array([config.gamma_ev, GEOM.theta_deg, GEOM.two_theta_deg, GEOM.phi_deg])
    ref, jac = spectrum(q), jax.jacfwd(spectrum)(q)
    values, derivatives, _ = DifferentiableRIXSModel(config, GEOM).rixs_and_jacobian(
        [omega], loss, names, intrinsic_fwhm_ev=0.1, temperature_k=80., pol_in="pi", pol_out="pi")
    np.testing.assert_allclose(values[0], np.asarray(ref), rtol=0, atol=1e-11)
    np.testing.assert_allclose(derivatives[0], np.asarray(jac), rtol=0, atol=1e-11)
