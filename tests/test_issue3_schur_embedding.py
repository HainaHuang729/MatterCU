"""FP64 reference, Krylov breakdown, and physical active-space checks for Issue 3."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

import nickelsim as ns
from nickelsim.rixs import VALID_CLUSTER_MODELS, NiOClusterRIXSModel


# Complex polarizations distinguish the retarded left vertex from its advanced adjoint.
PI = np.array([1.0, 0.0, 1.0j]) / np.sqrt(2.0)
SIGMA = np.array([0.0, 1.0, 0.0])


@pytest.fixture(scope="module")
def ct():
    return NiOClusterRIXSModel(model_type="nio6_3d8_ct")


@pytest.mark.parametrize(
    "p,q",
    [
        ([[0]], [1]), ([0], [[1]]), ([0.5], [1]), ([0], [True]),
        ([0, 0], [1]), ([0], [0]), ([-1], [1]), ([0], [2]),
    ],
)
def test_invalid_partition(p, q):
    with pytest.raises((TypeError, ValueError)):
        ns.HilbertPartition(np.asarray(p), np.asarray(q))


@pytest.mark.parametrize("name", VALID_CLUSTER_MODELS)
def test_fock_and_diagonal_partitions(name):
    model = NiOClusterRIXSModel(model_type=name)
    pinit, pinter = ns.partition_from_cluster_model(model)
    for part, masks in [(pinit, model._init_basis), (pinter, model._inter_basis)]:
        if name.startswith("atomic"):
            assert len(part.p_indices) and len(part.q_indices)
        else:
            ligand_mask = 3 << 8 if name == "bilayer_ni2o_ct" else 1023 << 10
            expected = [i for i, mask in enumerate(masks) if not (mask & ligand_mask)]
            np.testing.assert_array_equal(np.sort(part.p_indices), expected)
        np.testing.assert_array_equal(np.sort(np.r_[part.p_indices, part.q_indices]), np.arange(len(masks)))

    for cutoff in (0.25, 1e6):
        parts = ns.partition_from_cluster_model(model, strategy="energy_cutoff", cutoff_ev=cutoff)
        for part, h in zip(parts, (model._H_init, model._H_inter)):
            diagonal = h.diagonal().real
            below = np.flatnonzero(diagonal <= diagonal.min() + cutoff)
            if len(below) < len(diagonal):
                np.testing.assert_array_equal(np.sort(part.p_indices), below)
            assert len(part.p_indices) and len(part.q_indices)


def test_exact_resolvent_edge_alignment_and_causality(ct):
    solver = ns.FeshbachSchurSolver.from_cluster_model(ct)
    p, q = solver.inter_partition.p_indices, solver.inter_partition.q_indices
    h = ct._H_inter + solver.e_inter_shift * np.eye(len(ct._H_inter))
    # Reconstruct only the relative part. Multiplying the 853 eV identity by
    # V V† needlessly amplifies the eigensolver's orthonormality roundoff.
    relative = (ct.evecs_inter * (ct.evals_inter_ev - ct.edge_energy_ev)) @ ct.evecs_inter.conj().T
    np.testing.assert_allclose(h - ct.edge_energy_ev * np.eye(len(h)), relative, atol=1e-12, rtol=0)
    np.testing.assert_allclose(solver.evals_init_ev, ct.evals_init_ev, atol=1e-12, rtol=0)
    for z in (852.83 + 0.13j, 855.2 + 0.7j):
        result = solver.compute_self_energy_exact(z.real, gamma_ev=z.imag)
        resolvent = np.linalg.inv(z * np.eye(len(h)) - h)
        spectral = (ct.evecs_inter / (z - ct.evals_inter_ev)) @ ct.evecs_inter.conj().T
        np.testing.assert_allclose(resolvent, spectral, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result.g_pp, resolvent[np.ix_(p, p)], atol=1e-12)
        q_propagator = np.linalg.inv(z * np.eye(len(q)) - h[np.ix_(q, q)])
        sigma = h[np.ix_(p, q)] @ q_propagator @ h[np.ix_(q, p)]
        np.testing.assert_allclose(result.sigma_p, sigma, atol=1e-12)
        assert np.max(np.linalg.eigvalsh((sigma - sigma.conj().T) / (2j))) <= 1e-10
        assert result.is_causal and result.wall_time_s > 0 and result.peak_memory_kb > 0


@pytest.mark.parametrize("method", ["exact", "block_lanczos"])
def test_thermal_spectra_and_complex_amplitude_vs_dense(ct, method):
    solver = ns.FeshbachSchurSolver.from_cluster_model(ct)
    om = [852.9, 853.3, 854.1]
    loss = np.linspace(-0.2, 3.1, 81)
    atol = 1e-11 if method == "exact" else 1e-10
    for energy in om:
        expected = ct.kramers_heisenberg_operator(energy, PI, SIGMA)
        actual = solver.kramers_heisenberg_exact_schur(energy, PI, SIGMA, method=method)
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
    # High temperature activates initial states whose XAS has shifted resonance energy.
    temp = 2400.0
    np.testing.assert_allclose(
        solver.compute_xas(om, PI, temperature_k=temp, method=method),
        ct.compute_xas(om, PI, temperature_k=temp), atol=atol, rtol=0,
    )
    settings = dict(temperature_k=temp, exclude_gs_manifold_dim=3, energy_cutoff_ev=2.6, intrinsic_fwhm_ev=0.07)
    expected = ct.compute_rixs_2d(om, loss, PI, [PI, SIGMA], **settings)
    actual = solver.compute_rixs_2d(om, loss, PI, [PI, SIGMA], method=method, **settings)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def test_rank_deflation_and_multishift_residual(monkeypatch):
    # Q consists of three chains with lengths 1, 2 and 3, plus an unreachable state.
    # H_QP has four columns, one of them a copy. The block widths must be 3, 2, 1.
    hq = np.diag(np.arange(7, dtype=float))
    for i, j in [(1, 2), (3, 4), (4, 5)]:
        hq[i, j] = hq[j, i] = 0.8
    coupling = np.eye(7)[:, [0, 1, 3, 3]].astype(complex)
    coupling[:, 1] *= 1j
    h = np.block([[np.eye(4), coupling.conj().T], [coupling, hq]])
    solver = ns.FeshbachSchurSolver(
        np.diag([0.0, 1.0]), csr_matrix(h), np.ones((3, 11, 2)),
        3.0, 0.2, inter_partition=ns.HilbertPartition(np.arange(4), np.arange(4, 11)),
    )
    bath = solver.build_block_lanczos_bath(max_steps=12)
    assert list(bath.block_sizes) == [3, 2, 1]
    assert bath.n_steps == 3 and bath.residual_norm < 1e-12
    u = bath.Q_basis
    assert np.linalg.norm(u.conj().T @ u - np.eye(6)) < 1e-12
    np.testing.assert_allclose(u[:, :3] @ bath.B0, coupling, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.eigvalsh(bath.T_mat), np.linalg.eigvalsh(hq[:6, :6]) + solver.e_inter_shift, atol=1e-12)
    truncated = solver.build_block_lanczos_bath(max_steps=1)

    def forbidden(*args, **kwargs):
        pytest.fail("A supplied bath must be reused for every incident energy")

    monkeypatch.setattr(solver, "build_block_lanczos_bath", forbidden)
    grid = np.array([4.1 + 0.1j, 5 + 0.31j, 6.7 + 0.6j])
    for chosen in (truncated, bath):
        results = solver.compute_self_energy_block_lanczos(grid, bath=chosen)
        for z, result in zip(grid, results, strict=True):
            u = chosen.Q_basis
            y = u @ np.linalg.solve(z * np.eye(u.shape[1]) - chosen.T_mat, u.conj().T @ coupling)
            residual = ((z - solver.e_inter_shift) * np.eye(7) - hq) @ y - coupling
            # An incomplete block has a real equation residual, independently of parity metrics.
            assert result.krylov_residual == pytest.approx(np.linalg.norm(residual), abs=1e-12)
            assert result.is_causal
            if chosen is bath:
                exact = solver.compute_self_energy_exact(z.real, z.imag)
                np.testing.assert_allclose(result.sigma_p, exact.sigma_p, atol=1e-12, rtol=0)
                np.testing.assert_allclose(result.g_pp, exact.g_pp, atol=1e-12, rtol=0)


def test_pure_q_dipole_survives_disconnected_bath():
    h = np.diag([1.0, 1.2, 2.0, 2.2])
    d = np.zeros((3, 4, 2), complex)
    d[1, 2:, :] = [[1, 1j], [0.2, 0.6]]
    solver = ns.FeshbachSchurSolver(
        np.diag([0, 0.8]), h, d, 1.0, 0.4,
        inter_partition=ns.HilbertPartition(np.array([0, 1]), np.array([2, 3])),
    )
    expected = np.column_stack([
        d[1].conj().T @ np.linalg.solve((2 + ei + 0.4j) * np.eye(4) - h, d[1, :, i])
        for i, ei in enumerate([0., 0.8])
    ])
    for method in ("exact", "block_lanczos"):
        actual = solver.kramers_heisenberg_exact_schur(2.0, SIGMA, SIGMA, method=method)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    bath = solver.build_block_lanczos_bath()
    result = solver.compute_self_energy_block_lanczos([2 + 0.4j], bath=bath)[0]
    np.testing.assert_allclose(result.sigma_p, 0)
    loss = np.linspace(-0.2, 2.5, 75)
    report = solver.kramers_heisenberg_p_only_projected([1.8, 2.0], loss, SIGMA, SIGMA)
    np.testing.assert_allclose(report.p_only_spectrum, 0)
    np.testing.assert_allclose(report.exact_spectrum, solver.compute_rixs_2d([1.8, 2.0], loss, SIGMA, SIGMA))
    assert report.q_dipole_norm_ratio == pytest.approx(1.0)
    assert report.max_amp_error_vs_exact > 0.5 and report.rel_area_error_vs_exact == pytest.approx(1.0)
    assert 0 <= report.q_weight_init <= 1 and 0 <= report.q_weight_final_max <= 1


def test_matrix_free_direct_multishift_matches_dense():
    rng = np.random.default_rng(601)
    a = rng.normal(size=(23, 23)) + 1j * rng.normal(size=(23, 23))
    h = (a + a.conj().T) / 2
    d = rng.normal(size=(3, 23, 2)) + 1j * rng.normal(size=(3, 23, 2))
    calls = []

    def action(v):
        calls.append(v.shape)
        return h @ v

    op = LinearOperator(h.shape, matvec=action, matmat=action, dtype=h.dtype)
    solver = ns.DirectLanczosRIXSSolver(np.diag([0, 1]), op, d, 40.0, 0.2)
    d_in, d_out = np.tensordot(PI, d, 1), d[1]
    shifts = np.array([39.8, 40, 41.0, 41.8])
    reduced = solver.kramers_heisenberg_multi_shift(shifts, PI, SIGMA, max_steps=24)
    shift = 40.0 - np.linalg.eigvalsh(h)[0]
    for om, actual in zip(shifts, reduced, strict=True):
        reference = np.column_stack([
            d_out.conj().T @ np.linalg.solve((om + ei - shift + 0.2j) * np.eye(23) - h, d_in[:, i])
            for i, ei in enumerate([0., 1.])
        ])
        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0)
    assert calls and all(s != h.shape for s in calls)


@pytest.mark.parametrize("level, reference", [
    ("single_site_atomic_3d8", "atomic_3d8"),
    ("single_site_ct_nio6", "nio6_3d8_ct"),
    ("bilayer_ni2o_minimal", "bilayer_ni2o_ct"),
])
def test_reference_hierarchy_and_frozen_crystal_field(level, reference):
    config = ns.BilayerEmbeddingConfig(model_type=level)
    np.testing.assert_allclose(config.crystal_field_ev, [0.35, 1.45, 1.45, 0.0, 1.30])
    model = ns.BilayerEmbeddingModel(config)
    ed = NiOClusterRIXSModel(model_type=reference)
    np.testing.assert_allclose(model.H_init, ed._H_init, atol=1e-13)
    np.testing.assert_allclose(model.H_inter, ed._H_inter, atol=1e-13)
    np.testing.assert_allclose(model.D_abs, ed._D_abs, atol=1e-13)
    if level == "bilayer_ni2o_minimal":
        np.testing.assert_allclose(model.evals_init_ev[[1, 9]], [0.005442597685, 1.732543487751], atol=5e-12)


@pytest.fixture(scope="module")
def embedded():
    return ns.BilayerEmbeddingModel(ns.BilayerEmbeddingConfig(max_bath_holes=2))


def test_planar_bath_extends_the_minimal_hamiltonian(embedded):
    model = embedded
    assert model.H_init.shape == (495, 495) and model.H_inter.shape == (1320, 1320)
    assert model.D_abs.shape == (3, 1320, 495)
    pinit, pinter = model.bath_partitions()
    standard_partitions = ns.partition_from_cluster_model(model)
    for explicit, standard in zip((pinit, pinter), standard_partitions):
        np.testing.assert_array_equal(explicit.p_indices, standard.p_indices)
    i, n = pinit.p_indices, pinter.p_indices
    assert len(i) == 210 and len(n) == 720
    assert all(m.bit_count() == 4 and m < 2 ** 12 for m in model.init_basis)
    assert all((m >> 12).bit_count() == 1 and (m & 4095).bit_count() == 3 for m in model.inter_basis)
    reference = NiOClusterRIXSModel(model_type="bilayer_ni2o_ct")
    np.testing.assert_allclose(model.H_init[np.ix_(i, i)], reference._H_init, atol=1e-13)
    np.testing.assert_allclose(model.H_inter[np.ix_(n, n)], reference._H_inter, atol=1e-13)
    np.testing.assert_allclose(model.D_abs[:, n][:, :, i], reference._D_abs, atol=1e-13)
    for matrix, part in [(model.H_init, pinit), (model.H_inter, pinter)]:
        assert np.max(abs(matrix - matrix.conj().T)) < 1e-13
        assert np.max(abs(matrix[np.ix_(part.p_indices, part.q_indices)])) > 0.1


def test_bath_cap_is_an_exact_fock_restriction(embedded):
    capped = ns.BilayerEmbeddingModel(replace(embedded.config, max_bath_holes=1))
    inds = []
    for basis, smaller, matrix, truncated in [
        (embedded.init_basis, capped.init_basis, embedded.H_init, capped.H_init),
        (embedded.inter_basis, capped.inter_basis, embedded.H_inter, capped.H_inter),
    ]:
        keep = np.array([j for j, mask in enumerate(basis) if ((mask >> 10) & 3).bit_count() <= 1])
        assert list(smaller) == [basis[j] for j in keep] and len(keep) < len(basis)
        np.testing.assert_allclose(truncated, matrix[np.ix_(keep, keep)], atol=1e-13)
        inds.append(keep)
    np.testing.assert_allclose(capped.D_abs, embedded.D_abs[:, inds[1]][:, :, inds[0]], atol=1e-13)
    with pytest.raises(ValueError, match="max_bath_holes"):
        replace(embedded.config, max_bath_holes=3)


def test_core_screening_only_changes_intermediate_planar_energy(embedded):
    screened = ns.BilayerEmbeddingModel(replace(embedded.config, u_pd_screen_ev=0.73))
    occupations = np.array([((m >> 10) & 3).bit_count() for m in embedded.inter_basis])
    np.testing.assert_array_equal(screened.H_init, embedded.H_init)
    delta = screened.H_inter - embedded.H_inter
    np.testing.assert_allclose(delta.diagonal().real, -0.73 * occupations, atol=1e-13)
    np.fill_diagonal(delta, 0)
    assert np.max(abs(delta)) < 1e-13


def test_embedded_schur_matches_independent_dense_spectra(embedded):
    om, loss = [853.15], np.linspace(0, 2.8, 81)
    kw = dict(temperature_k=15.0, exclude_gs_manifold_dim=1, energy_cutoff_ev=3.0)
    solver = embedded.schur_solver()
    reference = embedded.compute_rixs_2d(om, loss, PI, [PI, SIGMA], **kw)
    report = solver.kramers_heisenberg_p_only_projected(om, loss, PI, [PI, SIGMA], **kw)
    np.testing.assert_allclose(report.exact_spectrum, reference, rtol=0, atol=1e-11)
    assert 0 < report.q_weight_init < 1 and 0 < report.q_dipole_norm_ratio < 1
    assert report.max_amp_error_vs_exact > 1e-8
    expected = abs(trapezoid(report.p_only_spectrum[0] - reference[0], loss) / trapezoid(reference[0], loss))
    assert report.rel_area_error_vs_exact == pytest.approx(expected, abs=1e-12)


def test_exchange_has_the_singlet_triplet_splitting(embedded):
    j = 0.24
    model = ns.BilayerEmbeddingModel(replace(embedded.config, j_interlayer_ev=j))
    # One dz² hole on each Ni and a closed apical shell leaves two spin-1/2 moments.
    masks = [(1 << s1) | (1 << (4 + s2)) | (3 << 8) for s1 in (0, 1) for s2 in (0, 1)]
    indices = [model.init_basis.index(m) for m in masks]
    ix = np.ix_(indices, indices)
    levels = np.linalg.eigvalsh(model.H_init[ix] - embedded.H_init[ix])
    np.testing.assert_allclose(levels, np.array([-3, 1, 1, 1]) * j / 4, atol=1e-13)


def test_ablation_resonances_observables_and_matched_controls():
    om, loss = np.array([853.0, 853.5, 854.25]), np.linspace(0, 3, 151)
    data = ns.run_la3ni2o7_1p6ev_ablation(ominc_ev=om, eloss_ev=loss)
    rows = data["variants"]
    assert set(rows) == {
        "baseline_minimal_bilayer", "planar_o_bath_1", "planar_o_bath_2", "enhanced_c4v_cf",
        "hund_jh_shift", "apical_hybridization_shift", "core_hole_screening",
        "single_site_ct_comparison", "schur_p_only_vs_full_check",
    }
    window = (loss >= 1.2) & (loss <= 2)
    base = rows["baseline_minimal_bilayer"]
    for name, row in rows.items():
        assert row["provenance"] == "literature_baseline_frozen" and row["conclusion_note"]
        k = np.argmax(row["xas_pi"])
        assert row["resonance_ev"] == om[k] and row["xas_peak_sigma_ev"] == om[np.argmax(row["xas_sigma"])]
        for pol in ("pi", "sigma"):
            array = np.asarray(row[f"rixs_{pol}_map"])
            assert array.shape == (len(om), len(loss)) and np.isfinite(array).all() and np.all(array >= 0)
            np.testing.assert_array_equal(row[f"rixs_{pol}"], array[k])
        pi, sigma = np.asarray(row["rixs_pi"]), np.asarray(row["rixs_sigma"])
        total = trapezoid(pi, loss)
        area = trapezoid(pi[window], loss[window])
        assert row["relative_peak_area"] == pytest.approx(area / total)
        assert row["pi_sigma_ratio"] == pytest.approx(area / trapezoid(sigma[window], loss[window]))
        assert row["low_energy_weight"] == pytest.approx(trapezoid(pi[loss <= 0.5], loss[loss <= 0.5]) / total)
        assert row["schur_spectrum_max_abs_error"] < 1e-10
        if row["peak_ev"] is not None:
            peak = loss.tolist().index(row["peak_ev"])
            assert 1 < loss[peak] < 2.5 and pi[peak] >= max(pi[peak - 1], pi[peak + 1])
            assert row["distance_to_1p6_ev"] == pytest.approx(abs(loss[peak] - 1.6))
            assert row["schur_truncation_diff_ev"] == 0
            if base["peak_ev"] is not None:
                assert row["shift_mev"] == pytest.approx(1000 * (loss[peak] - base["peak_ev"]))
        if name not in {"planar_o_bath_1", "planar_o_bath_2", "baseline_minimal_bilayer"}:
            assert row["comparison_variant"] == "planar_o_bath_2"
    first, second = rows["planar_o_bath_1"], rows["planar_o_bath_2"]
    assert data["bath_cap_1_vs_2_diff_ev"] == pytest.approx(abs(first["peak_ev"] - second["peak_ev"]))
    assert rows["schur_p_only_vs_full_check"]["p_only_relative_area_error"] > 1e-3


def test_benchmark_and_empty_ct_complement():
    model = NiOClusterRIXSModel(model_type="nio6_3d9_ct")
    solver = ns.FeshbachSchurSolver.from_cluster_model(model)
    ret = solver.compute_self_energy_block_lanczos([853.1 + 0.3j])[0]
    assert ret.n_krylov_steps == 0 and ret.is_causal and ret.krylov_residual == 0
    np.testing.assert_array_equal(ret.sigma_p, np.zeros((6, 6)))
    direct = ns.DirectLanczosRIXSSolver.from_cluster_model(model)
    assert direct.compare_with_dense(model, [853.1, 854.0], PI, SIGMA) < 1e-10
    row = ns.benchmark_schur_vs_dense(("atomic_3d8",))["models"]["atomic_3d8"]
    assert row["max_amp_error"] < 1e-11 and row["block_max_amp_error"] < 1e-10
    assert row["direct_max_amp_error"] < 1e-10 and row["peak_mae_mev"] == 0
    assert row["xas_max_abs_error"] < 1e-11 and row["rixs_max_abs_error"] < 1e-11
    assert row["rel_area_error"] < 1e-10
    assert all(v > 0 for v in row["wall_time_s"].values())
    assert all(v > 0 for v in row["peak_memory_kb"].values())
