"""Offline S7 spectral checks and integrity tests for the controlled benchmark archive."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import trapezoid
from scipy.special import expit

import mattercu as mc
from mattercu.contracts import ProvenanceRecord
from mattercu.platform.registry import default_registry, run_platform_doctor


ROOT = Path(__file__).resolve().parents[1]
PROV = ProvenanceRecord("synthetic", "offline numerical reference", "synthetic_benchmark")


@pytest.fixture(scope="module")
def atom():
    iw = mc.FrequencyGrid.matsubara_fermionic(22.0, 36)
    real = mc.FrequencyGrid.real_axis(-3, 3, 241, 0.03)
    impurity = mc.EDImpuritySolver().solve(mc.AndersonImpurityModel(u_ev=1.4, mu_ev=0.7), iw)
    return iw, real, impurity


@pytest.mark.parametrize("method", ["pade", "tikhonov_mem"])
def test_continuation_against_atomic_lehmann(atom, method):
    iw, real, impurity = atom
    g = impurity.greens_function.local_G[:, 0, 0]
    if method == "pade":
        out = mc.pade_continue(iw.values_ev, g, real, provenance=PROV)
        assert len(out.diagnostics["used_orders"]) == 3
        assert set(out.diagnostics["effective_orders"].values()) == {4}
    else:
        out = mc.tikhonov_mem_continue(iw.values_ev, g, real, noise_std=0.0, provenance=PROV)
        assert out.diagnostics["alpha_selection"] == "discrepancy principle"
        assert out.diagnostics["fit_matsubara_residual"] < 2e-5
    ref = impurity.on_grid(real).spectral_function_matrix()[:, 0, 0].real
    for sign in (-1, 1):
        sel = sign * real.values_ev > 0
        peak = real.values_ev[sel][np.argmax(out.spectral_function[sel])]
        assert peak == pytest.approx(real.values_ev[sel][np.argmax(ref[sel])], abs=0.026)
    assert_allclose(out.spectral_function, ref, atol=0.035, rtol=0.02)
    assert out.spectral_function.min() >= 0
    assert out.sum_rule == pytest.approx(1, abs=0.015)
    assert out.report.provenance == PROV and out.report.epistemic_status == "ill_posed_inference"
    assert out.report.uncertainty_ev == pytest.approx(out.uncertainty_std.mean())
    assert out.report.regularization and out.report.uncertainty_method
    # Independently reconstruct G using the raw retarded loss and the -1/pi factor.
    reconstructed = (
        -trapezoid(
            out.real_gf.imag / (iw.complex_frequencies[:, None] - real.values_ev), x=real.values_ev, axis=1
        )
        / np.pi
    )
    assert out.matsubara_residual == pytest.approx(np.sqrt(np.mean(abs(g - reconstructed) ** 2)))
    assert out.matsubara_residual < 0.013


@pytest.mark.parametrize("seed,all_bad", [(3, False), (2, True)])
def test_noisy_pade_causality_selection_and_noisy_bootstrap(atom, seed, all_bad):
    iw, real, impurity = atom
    rng = np.random.default_rng(seed)
    g = impurity.greens_function.local_G[:, 0, 0]
    g = g + 1e-3 * (rng.normal(size=g.size) + 1j * rng.normal(size=g.size))
    pade = mc.pade_continue(iw.values_ev, g, real, orders=(8, 12, 16, 24, 32))
    d = pade.diagnostics
    assert d["noncausal_orders"] and d["all_branches_noncausal"] == all_bad
    assert d["causal_projection"] == all_bad
    if not all_bad:
        assert set(d["used_orders"]).isdisjoint(d["noncausal_orders"])
    assert np.min(pade.spectral_function) >= 0 and np.all(np.isfinite(pade.real_gf))
    assert_allclose(pade.uncertainty_std, (-pade.real_gf_samples.imag / np.pi).std(axis=0))
    reg = mc.tikhonov_mem_continue(iw.values_ev, g, real, n_bootstrap=5, noise_std=1e-3, rng_seed=19)
    clean = mc.tikhonov_mem_continue(
        iw.values_ev,
        impurity.greens_function.local_G[:, 0, 0],
        real,
        alpha=reg.diagnostics["alpha"],
        n_bootstrap=5,
        noise_std=0,
    )
    again = mc.tikhonov_mem_continue(
        iw.values_ev, g, real, alpha=reg.diagnostics["alpha"], n_bootstrap=5, noise_std=1e-3, rng_seed=19
    )
    assert_allclose(again.uncertainty_std, reg.uncertainty_std, rtol=0, atol=1e-13)
    assert reg.report.epistemic_status == "ill_posed_inference"
    assert reg.report.uncertainty_ev > clean.report.uncertainty_ev + 1e-4
    assert reg.diagnostics["fit_matsubara_residual"] < 0.0025
    assert reg.spectral_function.min() >= 0 and reg.sum_rule == pytest.approx(1, abs=0.03)


def test_orbital_contract_and_propagation_of_self_energy_draws(atom):
    iw, real, _ = atom
    model = mc.AndersonImpurityModel(2, eps_d_ev=[-0.38, 0.56])
    imp = mc.EDImpuritySolver().solve(model, iw)
    spectra, reports = mc.continue_contract(imp.greens_function, real, "pade", provenance=PROV)
    exact = imp.on_grid(real).spectral_function_matrix().diagonal(axis1=1, axis2=2).real
    assert_allclose(spectra, exact, atol=1e-12)
    assert len(reports) == 2 and all(r.provenance == PROV for r in reports)
    with pytest.raises(ValueError, match="fermionic"):
        mc.continue_contract(imp.on_grid(real), real)

    sigma = 0.4 + 0.2 / (iw.complex_frequencies - 0.3)
    cont = mc.tikhonov_mem_continue(
        iw.values_ev,
        sigma,
        real,
        static_offset_ev=0.4,
        spectral_weight=0.2,
        noise_std=1e-3,
        n_bootstrap=4,
        provenance=PROV,
    )
    k = np.column_stack((np.linspace(0.1, 0.9, 8), np.zeros((8, 2))))
    lattice = mc.DMFTLatticeProblem.bethe()
    spec = mc.compute_lattice_spectral_function(lattice, k, real, cont)
    result = mc.ARPESForwardModel().simulate(spec, energy_fwhm_ev=0.09)
    expected = []
    for draw in cont.real_gf_samples:
        spec_draw = mc.compute_lattice_spectral_function(lattice, k, real, draw)
        expected.append(mc.ARPESForwardModel().simulate(spec_draw, energy_fwhm_ev=0.09).intensity)
    assert result.continuation_report is cont.report and result.provenance == PROV
    assert_allclose(result.uncertainty_std, np.std(expected, axis=0, ddof=1), atol=1e-12)
    assert result.uncertainty_std.max() > 0
    assert spec.coordinate_kind == "bethe_semicircular_energy_quantile"
    with pytest.raises(ValueError, match="same retarded"):
        mc.compute_lattice_spectral_function(lattice, k, replace(real, broadening_eta_ev=0.05), cont)


def test_finite_bath_pade_on_negative_matsubara_branch_and_uneven_energy_grid(atom):
    iw, _, _ = atom
    model = mc.AndersonImpurityModel(eps_d_ev=-0.3, bath_energies_ev=[0.3], bath_hybridizations_ev=[0.4j])
    ed = mc.EDImpuritySolver().solve(model, iw)
    energy = np.linspace(-1.6, 1.6, 161)
    grid = mc.FrequencyGrid("real", energy + 0.04 * energy**3, broadening_eta_ev=0.04)
    out = mc.pade_continue(-iw.values_ev[::-1], ed.greens_function.local_G[::-1, 0, 0].conj(), grid)
    assert_allclose(out.real_gf, ed.on_grid(grid).local_G[:, 0, 0], atol=1e-11)
    assert out.sum_rule == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("material", ["ndnio2", "la3ni2o7_bilayer"])
def test_material_dmft_to_bloch_dos_and_arpes(material):
    if material == "ndnio2":
        hr = mc.parse_wannier90_hr(ROOT / "data/electronic/ndnio2_wannier90_hr.dat")
        lattice = mc.DMFTLatticeProblem.from_wannier(hr, (4, 4, 2), (0, 3))
        assert lattice.basis.orbital_labels == ("dz2", "dx2-y2")
    else:
        source = ROOT / "benchmarks/results/abinitio_la3ni2o7_phy_summary.json"
        bands = json.loads(source.read_text())["wannier_10wf"]
        perp, parallel = bands["t_perp_diag_ev"][0], bands["t_parallel_dx2y2_ev"]
        lattice = mc.DMFTLatticeProblem.bilayer(-perp, -parallel, (6, 6, 1))
    dmft = mc.DMFTSolver(lattice, mc.DMFTConfig(u_ev=0.8, n_matsubara=40, n_bath=2, tol=2e-5)).solve()
    assert dmft.diagnostics.converged
    real = mc.FrequencyGrid.real_axis(-5, 5, 251, 0.05)
    gf = dmft.on_grid(real)
    k = mc.square_2d_path(n_per_segment=7).q_rlu
    spec = mc.compute_lattice_spectral_function(lattice, k, real, gf, dmft.mu_ev, dmft.v_dc_ev)
    if material == "ndnio2":
        hk = hr.bloch_hamiltonian(k)
    else:
        plane = 2 * parallel * np.cos(2 * np.pi * k[:, :2]).sum(axis=1)
        hk = plane[:, None, None] * np.eye(2) + perp * np.array([[0, 1], [1, 0]])
        gap = mc.DynamicalScreeningRIXSGapReport.from_dmft(dmft)
        assert gap.bath_sites == 2 and gap.bath_fit_residual_ev > 0
        assert gap.max_intersite_hybridization_ev == pytest.approx(
            abs(dmft.greens_function.hybridization_Delta[:, (0, 1), (1, 0)]).max()
        )
    idx = np.array(lattice.correlated_orbitals)
    inverse = (real.complex_frequencies + dmft.mu_ev)[:, None, None] * np.eye(hk.shape[-1])
    inverse[:, idx[:, None], idx] -= gf.self_energy_Sigma - dmft.v_dc_ev * np.eye(len(idx))
    raw = np.linalg.inv(inverse[None] - hk[:, None])
    assert_allclose(spec.spectral_orbitals, -raw.diagonal(axis1=-1, axis2=-2).imag / np.pi, atol=1e-12)
    assert_allclose(spec.spectral_function, -raw.trace(axis1=-1, axis2=-2).imag / np.pi, atol=1e-12)
    assert_allclose(spec.fermi_surface, spec.spectral_function[:, 125])

    mesh = mc.compute_lattice_spectral_function(
        lattice, lattice.k_points_rlu, real, gf, dmft.mu_ev, dmft.v_dc_ev
    )
    local = mc.compute_local_dos(gf, low_energy_window_ev=0.37)
    assert_allclose(mc.compute_local_dos(mesh).orbital_dos[:, idx], local.orbital_dos, atol=1e-13)
    assert_allclose(
        mc.compute_local_dos(lattice, real, gf, dmft.mu_ev, dmft.v_dc_ev).total_dos, local.total_dos
    )
    assert_allclose(local.integrated_weight, trapezoid(local.orbital_dos, x=real.values_ev, axis=0))
    assert_allclose(local.integrated_weight, 1, atol=0.025)
    assert np.all(local.upper_hubbard_weight + local.lower_hubbard_weight > 0)
    assert local.band_narrowing_ratio.shape == (2,)
    photo = mc.ARPESForwardModel()
    f = expit(-real.values_ev / (mc.KB_MEV_PER_K * 1e-3 * 290))
    plain = photo.simulate(spec, temperature_k=290)
    assert isinstance(plain, mc.ARPESResult) and plain.epistemic_status == "single_particle_spectrum"
    assert plain.mode == "approximate_spectral_function_only" and plain.approximate_spectral_function_only
    assert "NOT full experimental ARPES intensity" in plain.warning
    assert_allclose(plain.intensity, spec.spectral_function * f, atol=1e-14)
    assert (
        plain.intensity[:, real.values_ev > 0.5].max() < 1e-7 * plain.intensity[:, real.values_ev < 0].max()
    )

    def dipole(points, polarization, photon_energy):
        assert_allclose(polarization, [0, 1, 0])
        assert photon_energy == 75
        amp = np.zeros((len(points), hk.shape[-1]), complex)
        amp[:, idx[0]] = (1 + 1j) * (1 + points[:, 0])
        return amp

    with_dipole = photo.simulate(
        spec, matrix_elements=mc.DipoleMatrixElementModel(dipole), polarization=[0, 1, 0], photon_energy_ev=75
    )
    assert with_dipole.mode == "with_dipole_matrix_elements" and with_dipole.warning is None
    assert_allclose(
        with_dipole.intensity, 2 * (1 + k[:, 0, None]) ** 2 * spec.spectral_orbitals[:, :, idx[0]] * f
    )
    blurred = photo.simulate(spec, energy_fwhm_ev=0.12, momentum_fwhm_rlu=0.1)
    assert blurred.occupied_weight_after_resolution == pytest.approx(
        blurred.occupied_weight_before_resolution, rel=1e-12
    )


def test_arbitrary_bloch_paths_offdiagonal_embedding_and_noncausal_guard():
    h = np.array([[0.12, 0.48j], [-0.48j, -0.26]])
    hr = mc.Wannier90Hamiltonian(2, [[0, 0, 0]], [1], [h], orbital_labels=("a", "b"))
    grid = mc.FrequencyGrid.real_axis(-2, 2, 81, 0.06)
    k = np.array([[0.125, 0, 0], [0.27, 0.1, 0], [0.4, 0.25, 0]])
    lattice = mc.DMFTLatticeProblem.from_wannier(hr, (2, 1, 1), (1,))
    sigma = 0.15 + 0.25 / (grid.complex_frequencies - 0.3)
    path = hr.bloch_hamiltonian(k)
    obs = mc.compute_lattice_spectral_function(lattice, k, grid, sigma, 0.2, 0.1, h_k_path=path)
    ref = np.linalg.inv(
        (grid.complex_frequencies + 0.2)[:, None, None] * np.eye(2)
        - h
        - (sigma - 0.1)[:, None, None] * np.diag([0, 1])
    )
    assert_allclose(obs.spectral_function[0], -ref.trace(axis1=1, axis2=2).imag / np.pi)
    assert_allclose(
        mc.compute_lattice_spectral_function(hr, k, grid).spectral_function,
        mc.compute_lattice_spectral_function(lattice, k, grid).spectral_function,
    )
    with pytest.raises(ValueError, match="Hermitian"):
        mc.compute_lattice_spectral_function(lattice, k, grid, h_k_path=path + 0.1j)
    with pytest.raises(ValueError, match="Noncausal"):
        mc.compute_lattice_spectral_function(lattice, k, grid, 1j * np.ones(len(grid.values_ev)))
    table = replace(lattice, bloch_evaluator=None)
    with pytest.raises(ValueError, match="h_k_path"):
        table.bloch_matrices(k)
    np.testing.assert_array_equal(table.bloch_matrices(table.k_points_rlu[::-1] + 1.0), table.h_k_ev[::-1])


def test_resolution_widens_an_occupied_line_and_preserves_trapezoidal_area():
    grid = mc.FrequencyGrid.real_axis(-2, 1, 301, 0.025)
    k = np.column_stack((np.linspace(0, 0.5, 17), np.zeros((17, 2))))
    hr = mc.Wannier90Hamiltonian(1, [[0, 0, 0]], [1], [[[-0.8]]])
    spectrum = mc.compute_lattice_spectral_function(hr, k, grid)
    photo = mc.ARPESForwardModel()
    sharp = photo.simulate(spectrum, temperature_k=5)
    blurred = photo.simulate(spectrum, temperature_k=5, energy_fwhm_ev=0.18, momentum_fwhm_rlu=0.08)

    def width(signal):
        return np.ptp(grid.values_ev[signal > signal.max() / 2])

    assert width(blurred.intensity[0]) > width(sharp.intensity[0]) + 0.1
    assert_allclose(
        trapezoid(blurred.intensity, x=grid.values_ev, axis=1),
        trapezoid(sharp.intensity, x=grid.values_ev, axis=1),
        atol=1e-13,
    )


def test_screening_causality_and_cutoff_convergence():
    spec = mc.DynamicalInteractionSpec("plasmon_pole", 2.4, 3.0, 1.5, provenance=PROV)
    omega, coupling2 = 1.5, 0.45
    grid = mc.FrequencyGrid.real_axis(-6, 6, 601, 0.035)
    bosonic = mc.FrequencyGrid.matsubara_bosonic(20, 16)
    result = mc.eval_dynamical_screening(spec, grid, bosonic)
    assert result.causality[0] and result.causality[1] <= 1e-12
    assert np.max(result.u_real_ev.imag[grid.values_ev > 0]) <= 1e-12
    assert_allclose(result.u_real_ev, 3 + 2 * coupling2 * omega / (grid.complex_frequencies**2 - omega**2))
    assert_allclose(result.u_matsubara_ev, 3 - 2 * coupling2 * omega / (bosonic.values_ev**2 + omega**2))
    assert result.u_static_ev == pytest.approx(3 - 2 * coupling2 / omega)
    assert result.z_b == pytest.approx(np.exp(-coupling2 / omega**2)) and result.z_b < 1
    table = mc.DynamicalInteractionSpec("tabulated_crpa", 2.4, 3, grid=grid, u_values_ev=result.u_real_ev)
    assert_allclose(mc.eval_dynamical_screening(table).u_real_ev, result.u_real_ev)
    bad = replace(table, u_values_ev=result.u_real_ev.conj())
    assert bad.check_causality()[0] is False
    with pytest.raises(ValueError, match="Noncausal"):
        mc.eval_dynamical_screening(bad, grid)
    runs = [mc.solve_holstein_hubbard_atom_ed(spec, grid, max_bosons=n) for n in (2, 4, 6, 8)]
    exact_gs = -spec.u_static_ev / 2
    assert np.all(np.diff([abs(r.dynamic.ground_energy_ev - exact_gs) for r in runs]) < 0)
    assert np.all(np.diff([abs(r.dynamic.quasiparticle_weight - result.z_b) for r in runs]) < 0)
    last = runs[-1]
    assert set(last.dynamic.ground_states) == {(1, 0), (0, 1)}
    assert_allclose([np.linalg.norm(v) for v in last.dynamic.ground_states.values()], 1, atol=1e-14)
    assert last.dynamic.cutoff_probability < 1e-9
    assert last.dynamic.quasiparticle_weight == pytest.approx(result.z_b, abs=4e-6)
    assert last.dynamic.pole_weights.sum() == pytest.approx(1, abs=1e-14)
    first = last.dynamic.excitation_index == 1
    assert_allclose(np.sort(last.dynamic.pole_energies_ev[first]), [-2.7, 2.7], atol=3e-4)
    assert_allclose(last.dynamic.pole_weights[first], 0.5 * result.z_b * coupling2 / omega**2, atol=3e-5)
    for ref, u in ((last.static_screened, 2.4), (last.static_bare, 3.0)):
        assert ref.quasiparticle_weight == pytest.approx(1) and not ref.satellite_weights.size
        assert_allclose(np.sort(ref.pole_energies_ev), [-u / 2, u / 2])
        index = np.argmin(abs(grid.values_ev - 2.7))
        assert last.dynamic.spectral_function[index] > 50 * ref.spectral_function[index]
    uncoupled = mc.solve_holstein_hubbard_atom_ed(
        mc.DynamicalInteractionSpec("plasmon_pole", 3, 3, 1.5), grid
    )
    assert_allclose(uncoupled.dynamic.spectral_function, uncoupled.static_bare.spectral_function)


@pytest.mark.parametrize("kind", ["single_particle_A", "bare_bubble_chi0"])
def test_two_particle_boundary(kind):
    with pytest.raises(ValueError, match="Kramers-Heisenberg"):
        mc.check_two_particle_rixs_boundary(
            PROV, kind, has_core_hole_propagator=True, has_dipole_vertices=True
        )
    valid = mc.check_two_particle_rixs_boundary(
        PROV, "kramers_heisenberg", has_core_hole_propagator=True, has_dipole_vertices=True
    )
    assert valid.epistemic_status == "kramers_heisenberg"
    gap = mc.DynamicalScreeningRIXSGapReport(PROV)
    assert (
        gap.status == "research_exploratory"
        and "core-hole intermediate-state vertices" in gap.missing_physics
    )


@pytest.mark.parametrize("extension", ["json", "h5"])
def test_cthyb_offline_bundle_roundtrip(tmp_path, extension):
    if extension == "h5":
        pytest.importorskip("h5py")
    cfg = mc.DMFTConfig(u_ev=1.6, j_ev=0.2, temperature_k=180, n_matsubara=12, provenance=PROV)
    model = mc.AndersonImpurityModel(
        2,
        u_ev=1.6,
        j_ev=0.2,
        eps_d_ev=[[0, 0.14j], [-0.14j, 0]],
        bath_energies_ev=[0.4],
        bath_hybridizations_ev=[[0.1j], [0.25]],
    )
    iw = mc.FrequencyGrid.matsubara_fermionic(cfg.beta_ev_inv, cfg.n_matsubara)
    gf = mc.EDImpuritySolver().solve(model, iw).greens_function
    adapter = mc.TRIQSCTHYBAdapter()
    for source in (model, gf):
        path = adapter.export_input_bundle(
            tmp_path / f"input.{extension}", source, cfg, mc_settings={"n_cycles": 120}
        )
        meta, arrays = adapter.read_input_bundle(path)
        assert meta["mc_settings"]["n_cycles"] == 120 and meta["beta_ev_inv"] == cfg.beta_ev_inv
        assert meta["interaction"]["u_prime_ev"] == pytest.approx(1.2)
        assert meta["interaction"]["j_ev"] == 0.2 and meta["interaction"]["site_indices"] == [0, 0]
        assert meta["interaction"]["spin_flip_ev"] == -0.2 and meta["interaction"]["pair_hopping_ev"] == 0.2
        assert_allclose(arrays["bath_G0"], gf.bath_G0)
        assert_allclose(arrays["hybridization_Delta"], gf.hybridization_Delta)
        assert_allclose(arrays["omega_n_ev"], iw.values_ev)
        with pytest.raises(ValueError, match="output bundle"):
            adapter.import_output_bundle(path)
    # Protocol fixture with explicit synthetic provenance, computed by the native ED solver.
    output = adapter.write_output_bundle(tmp_path / f"fixture.{extension}", gf, PROV)
    decoded = adapter.import_output_bundle(output)
    assert decoded.provenance == PROV and decoded.greens_function.basis == model.basis
    assert_allclose(decoded.greens_function.local_G, gf.local_G)
    assert_allclose(decoded.greens_function.self_energy_Sigma, gf.self_energy_Sigma)


def test_cthyb_worker_protocol_and_json_without_h5py(tmp_path, monkeypatch, atom):
    _, _, ed = atom
    gf = ed.greens_function
    cfg = mc.DMFTConfig(
        u_ev=ed.model.u_ev,
        temperature_k=1 / (ed.beta_ev_inv * mc.KB_MEV_PER_K * 1e-3),
        n_matsubara=len(gf.grid.values_ev),
        provenance=PROV,
    )
    adapter = mc.TRIQSCTHYBAdapter()
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match="h5py"):
        adapter.export_input_bundle(tmp_path / "missing.h5", gf, cfg)
    # Exercise transport with a precomputed synthetic fixture. No external solver is invoked.
    fixture = adapter.write_output_bundle(tmp_path / "reference.json", gf, PROV)
    monkeypatch.setattr(adapter, "is_available", lambda: True)
    worker = [
        sys.executable,
        "-c",
        "import json, shutil, sys; ref, src, out = sys.argv[1:]; "
        "assert json.load(open(src))['metadata']['interaction']['u_ev'] == 1.4; shutil.copyfile(ref, out)",
        str(fixture),
    ]
    measured = adapter.solve(gf, cfg, worker=worker)
    assert_allclose(measured.greens_function.local_G, gf.local_G)
    echo_input = [sys.executable, "-c", "import shutil, sys; shutil.copyfile(*sys.argv[1:])"]
    with pytest.raises(ValueError, match="output bundle"):
        adapter.solve(gf, cfg, worker=echo_input)


def test_external_availability_and_gw_bse_guards(tmp_path, monkeypatch):
    adapter = mc.TRIQSCTHYBAdapter()
    assert adapter.is_available() == all(
        importlib.util.find_spec(n) is not None for n in ("triqs", "triqs_cthyb")
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    assert adapter.is_available() is False
    with pytest.raises(RuntimeError, match="triqs and triqs_cthyb"):
        adapter.solve(mc.AndersonImpurityModel(), mc.DMFTConfig())
    with pytest.raises(ValueError, match="kernel and screening"):
        mc.build_gw_bse_spec("BSE", provenance=PROV, screening_source="W")
    with pytest.raises(ValueError, match="provenance"):
        mc.build_gw_bse_spec("GW", provenance=replace(PROV, parameter_source=" "))
    bse = mc.build_gw_bse_spec(
        "BSE", provenance=PROV, kernel_source="electron-hole K", screening_source="cRPA W"
    )
    assert bse.epistemic_status == "bse_response"
    gw = mc.build_gw_bse_spec("G0W0", provenance=PROV, screening_source="RPA W")
    assert gw.epistemic_status == "gw_quasiparticles" and "do not predict superconducting Tc" in gw.disclaimer
    file = tmp_path / "gw.json"
    data = dict(
        method="G0W0",
        k_points_rlu=[[0, 0, 0]],
        reference_energies_ev=[[-1, 1]],
        shifts_ev=[[0.2, 0.4]],
        provenance=PROV.to_dict(),
    )
    file.write_text(json.dumps(data))
    qp = mc.import_gw_quasiparticles(file, gw)
    assert_allclose(qp.quasiparticle_energies_ev, [[-0.8, 1.4]])
    assert_allclose(qp.shifts_ev, data["shifts_ev"])
    with pytest.raises(ValueError, match="quasiparticle specification"):
        mc.import_gw_quasiparticles(file, bse)
    file.write_text(
        json.dumps(dict(data, provenance=replace(PROV, parameter_source="different run").to_dict()))
    )
    with pytest.raises(ValueError, match="provenance"):
        mc.import_gw_quasiparticles(file, gw)


def test_registry_doctor_and_optional_import_isolation():
    reg = default_registry()
    for name in ("dmft_ed", "dmft_ipt"):
        e = reg.get("solver", name)
        assert e.status == "implemented" and e.requires == ("numpy", "scipy")
    for name in ("arpes", "dmft_spectral"):
        assert reg.get("observable", name).status == "implemented"
    triqs, gw = [reg.get("solver", name) for name in ("triqs_cthyb_external", "gw_bse_external")]
    assert (triqs.requires, triqs.status, triqs.license_spdx) == (
        ("triqs", "triqs_cthyb"),
        "optional_external",
        "GPL-3.0-or-later",
    )
    assert (gw.requires, gw.status, gw.license_spdx) == (("external",), "optional_external", "BSD-3-Clause")
    doctor = run_platform_doctor()
    for name in ("triqs", "triqs_cthyb", "triqs_dft_tools"):
        assert name in doctor["optional_packages"]
        if importlib.util.find_spec(name) is None:
            assert doctor["optional_packages"][name] is None
    matrix = doctor["capability_matrix"]
    assert matrix["full_dmft_solver_internal"] == "implemented_ed_ipt_and_external_bundle"
    assert matrix["band_structure_arpes_model"] == "implemented_spectral_and_dipole_gated_arpes"
    assert matrix["dynamical_screening_rixs_vertex"] == "research_exploratory_single_particle_only"
    script = """
import importlib.abc, sys
class Isolate(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'triqs', 'triqs_cthyb', 'triqs_dft_tools', 'edrixs'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Isolate())
import mattercu
import mattercu.correlated as c
assert 'numpy' not in sys.modules
for name in c.__all__:
    assert getattr(c, name) is getattr(mattercu, name)
assert not {'mattercu.rixs', 'mattercu.workflows', 'mattercu.cli'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("model", ["bethe", "ndnio2", "la3ni2o7_bilayer"])
def test_spectral_cli(tmp_path, model):
    path = tmp_path / "spectral.json"
    command = [
        sys.executable,
        "-m",
        "mattercu.cli",
        "spectral",
        "--model",
        model,
        "--temperature-k",
        "290",
        "--u-ev",
        "2",
        "--out-json",
        str(path),
    ]
    proc = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    summary = json.loads(proc.stdout)
    assert json.loads(path.read_text()) == summary
    assert summary["model"] == model and summary["epistemic_status"] == "single_particle_spectrum"
    assert summary["real_axis_method"] == "finite_bath_ed_lehmann" and summary["dmft"]["converged"]
    assert summary["arpes"]["mode"] == "approximate_spectral_function_only"
    assert summary["spectral"]["shape"][1] == 401
    assert_allclose(summary["dos"]["integrated_weight"], 1, atol=0.02)


S7_ARCHIVE = "benchmarks/results/s7_correlated_dmft_arpes_summary.json"
S7_SHA256 = "2d3bc0e38f600cdf3c251263b11c5f5e8471a18f320f0956046c4cb115802877"


@pytest.fixture(scope="module")
def s7_archive():
    def finite_number(token):
        number = float(token)
        assert math.isfinite(number), f"Non-finite S7 archive value {token}"
        return number

    path = ROOT / S7_ARCHIVE
    assert path.is_file()
    raw = path.read_bytes()
    archive = json.loads(raw, parse_float=finite_number, parse_constant=finite_number)
    assert sha256(raw).hexdigest() == S7_SHA256
    return archive


def test_s7_archive_integrity_and_provenance(s7_archive):
    ignored = subprocess.run(["git", "check-ignore", "--no-index", "--quiet", "--", S7_ARCHIVE], cwd=ROOT)
    assert ignored.returncode == 1
    meta = s7_archive["metadata"]
    assert (meta["schema"], meta["seed"], meta["blas_threads"]) == ("mattercu.s7.correlated.v1", 1607, 1)
    sources = meta["source_sha256"]
    assert {
        "benchmarks/run_s7_correlated_benchmark.py",
        "src/mattercu/correlated/dmft.py",
        "src/mattercu/correlated/analytic_continuation.py",
        "src/mattercu/correlated/ed_impurity.py",
        "data/electronic/ndnio2_wannier90_hr.dat",
        "benchmarks/results/abinitio_la3ni2o7_phy_summary.json",
    } <= sources.keys()
    for filename, digest in sources.items():
        assert sha256((ROOT / filename).read_bytes()).hexdigest() == digest, filename


def test_s7_archive_exact_limits_and_bethe(s7_archive):
    limits = s7_archive["exact_limits"]
    free, atom = limits["noninteracting_anderson"], limits["kanamori_atom"]
    for axes in free["axes"].values():
        assert max(axes.values()) < 1e-12
    for row in limits["hubbard_atom"].values():
        assert max(max(errors.values()) for errors in row["axes"].values()) < 1e-12
        assert max(row["moment_abs_errors"]) < 1e-12
        assert row["particle_count_error"] < 1e-12
    assert_allclose(atom["two_electron_energies_ev"], [2.2] * 3 + [3.4] * 2 + [4.6], atol=1e-12, rtol=0)
    assert max(atom["multiplet_max_error_ev"], atom["particle_count_error"]) < 1e-12
    for row in (free, atom):
        assert row["causality_passed"] and row["min_causality_eigenvalue"] >= -1e-12
        assert row["spectral_sum_rule"]["passed"]
        assert_allclose(row["spectral_sum_rule"]["weight_per_orbital"], 1, atol=1e-12, rtol=0)
    dc = limits["double_counting"]["rows"]
    assert {r["nominal_filling"] for r in dc} == {9, 7.5, 3, 1.5}
    for row in dc:
        v = row["potentials_ev"]
        assert set(v) == {"FLL", "AMF", "Held", "nominal", "exact_zero"}
        assert row["max_formula_error_ev"] < 1e-12 and v["nominal"] == v["FLL"] and v["exact_zero"] == 0

    bethe = s7_archive["bethe_dmft"]
    scan = {(r["solver"], r["n_bath"], r["u_ev"]): r for r in bethe["half_filled_scan"]}
    assert len(scan) == 15
    for u in range(5):
        three, five, ipt = (scan[name, n, u] for name, n in (("ED", 3), ("ED", 5), ("IPT", None)))
        for row in (three, five, ipt):
            assert row["converged"] and row["weiss_residual_ev"] <= bethe["tol_ev"] and row["iterations"] >= 1
            assert row["occupancies"][0] == pytest.approx(1, abs=1e-10)
        assert five["bath_fit_residual_ev"] < three["bath_fit_residual_ev"]
        assert ipt["real_axis_ed"] is None and ipt["bath_fit_residual_ev"] is None
        assert abs(five["quasiparticle_weights"][0] - ipt["quasiparticle_weights"][0]) < 0.1
        for row in (three, five):
            assert (row["real_axis_ed"]["gap_width_ev"] > 0) == (u >= 3)
    metal, insulator = (scan["ED", 5, u]["real_axis_ed"] for u in (2, 4))
    assert insulator["weight_within_0p1_ev"] < 0.01 * metal["weight_within_0p1_ev"]
    doped, truncated = bethe["hole_doped"], bethe["one_iteration_control"]
    assert doped["u_ev"] == 2 and doped["n_bath"] == 5 and doped["target_occupancy"] == 0.85
    assert doped["converged"] and doped["occupancy_error"] < 1e-6
    assert doped["refinement"]["n_matsubara"] == 1024 and doped["refinement"]["target_error"] < 1e-5
    assert truncated["max_iter"] == truncated["iterations"] == 1 and truncated["converged"] is False
    assert truncated["weiss_residual_ev"] > doped["tol_ev"]


def test_s7_archive_material_spectra_and_arpes(s7_archive):
    materials = s7_archive["material_models"]
    nd, la = materials["NdNiO2"], materials["La3Ni2O7"]
    assert nd["active_orbitals"] == [0, 3] and nd["active_labels"] == ["dz2", "dx2-y2"]
    assert nd["n_bath"] == 4 and nd["bath_sites_per_orbital"] == [2, 2]
    assert np.array_equal(np.asarray(nd["bath_abs_hybridizations_ev"]) > 0, [[1, 1, 0, 0], [0, 0, 1, 1]])
    assert nd["j_ev"] > 0 and nd["target_occupancy"] == 3
    bands = json.loads((ROOT / la["provenance"]["parameter_source"]).read_text())["wannier_10wf"]
    assert la["hopping"]["t_perp_used_ev"] == abs(
        bands["t_perp_diag_ev"][bands["orbital_labels"].index("dz2")]
    )
    assert la["hopping"]["t_inplane_used_ev"] == abs(bands["t_parallel_dx2y2_ev"])
    assert "dimer" in la["model_scope"] and "proxy" in la["hopping"]["inplane_role"]
    split = la["bonding_antibonding"]
    assert split["bare_splitting_ev"] == pytest.approx(2 * la["hopping"]["t_perp_used_ev"])
    assert split["peak_splitting_ev"] > 0 and split["max_trace_error"] < 1e-12
    assert la["coarse_bath_control"]["bath_fit_residual_ev"] > la["dmft"]["bath_fit_residual_ev"]
    for row in materials.values():
        assert row["dmft"]["converged"] and row["dmft"]["weiss_residual_ev"] <= row["tol_ev"]
        assert row["experimental_arpes_comparison"] == "not_evaluated"
        assert "raw public ARPES counts" in row["experimental_arpes_reason"]
        assert row["provenance"]["parameter_source"] in s7_archive["metadata"]["source_sha256"]
        w = np.asarray(row["omega_ev"])
        path = row["path"]
        k = np.asarray(path["k_rlu"])
        distance = np.r_[0.0, np.linalg.norm(np.diff(k, axis=0), axis=1).cumsum()]
        spectra = np.asarray(path["trace_a_k_omega_per_spin_per_ev"])
        assert spectra.shape == (len(k), len(w)) and np.all(spectra >= 0)
        assert_allclose(spectra[:, w == 0].ravel(), path["a_at_fermi_per_ev"])
        dos = row["local_dos"]
        assert_allclose(trapezoid(dos["per_spin_per_ev_by_orbital"], x=w, axis=1), dos["integrated_weight"])
        modes = row["arpes"]["modes"]
        plain, dipole = modes["approximate_spectral_function_only"], modes["with_dipole_matrix_elements"]
        assert (
            plain["mode"] == "approximate_spectral_function_only"
            and "dipole matrix elements omitted" in plain["warning"]
        )
        assert dipole["mode"] == "with_dipole_matrix_elements" and dipole["warning"] is None
        assert not np.allclose(plain["intensity_k_omega"], dipole["intensity_k_omega"])
        for mode in (plain, dipole):
            image = np.asarray(mode["intensity_k_omega"])
            assert mode["epistemic_status"] == "single_particle_spectrum" and image.shape == spectra.shape
            area = trapezoid(trapezoid(image, x=w, axis=1), x=distance)
            assert_allclose(
                area,
                [mode["occupied_area_before_resolution"], mode["occupied_area_after_resolution"]],
                rtol=2e-11,
            )
            assert mode["resolution_area_abs_error"] < 1e-12 and mode["raw_fermi_max_abs_error"] < 1e-12
            ratio = image[:, w >= 0.5].max() / image[:, w <= 0].max()
            assert_allclose(ratio, mode["above_mu_to_occupied_peak_ratio"], rtol=2e-11)
            assert ratio < 1e-7


def test_s7_archive_continuation_against_ed_and_noise(s7_archive):
    section = s7_archive["analytic_continuation"]
    assert (
        section["epistemic_status"] == "ill_posed_inference"
        and section["reference_solver"] == "EDImpuritySolver"
    )
    w, ref = np.asarray(section["omega_ev"]), np.asarray(section["exact_spectrum_per_ev"])
    wn = np.asarray(section["omega_n_ev"])
    g = np.asarray(section["exact_g_iw_real"]) + 1j * np.asarray(section["exact_g_iw_imag"])
    rng = np.random.default_rng(section["seed"])
    noise = rng.standard_normal(len(g)) + 1j * rng.standard_normal(len(g))
    results = {(r["method"], r["sigma"]): r for r in section["rows"]}
    assert len(results) == 6
    for sigma in (0.0, 1e-4, 1e-3):
        for method in ("pade", "tikhonov_mem"):
            row = results[method, sigma]
            a = np.asarray(row["spectrum_per_ev"])
            assert row["epistemic_status"] == "ill_posed_inference" and np.all(a >= 0)
            assert row["integrated_weight"] == pytest.approx(trapezoid(a, x=w))
            assert row["peak_abs_error_ev"] == pytest.approx(abs(w[a.argmax()] - w[ref.argmax()]))
            assert row["pointwise_rmse"] == pytest.approx(np.sqrt(np.mean((a - ref) ** 2)))
            assert row["pointwise_mae"] == pytest.approx(np.mean(abs(a - ref)))
            residual = trapezoid(a / (1j * wn[:, None] - w), x=w, axis=1) - (g + sigma * noise)
            assert row["matsubara_reconstruction_rms"] == pytest.approx(np.sqrt(np.mean(abs(residual) ** 2)))
            assert row["mean_uncertainty_per_ev"] == pytest.approx(np.mean(row["uncertainty_std_per_ev"]))
    clean, middle, noisy = (results["pade", s] for s in (0.0, 1e-4, 1e-3))
    regularized = results["tikhonov_mem", 1e-3]
    assert clean["pointwise_rmse"] < middle["pointwise_rmse"] < noisy["pointwise_rmse"]
    assert middle["diagnostics"]["all_branches_noncausal"] and middle["diagnostics"]["causal_projection"]
    assert len(noisy["diagnostics"]["used_orders"]) == 1 and noisy["mean_uncertainty_per_ev"] == 0
    assert noisy["pointwise_rmse"] > regularized["pointwise_rmse"]
    assert abs(noisy["integrated_weight"] - section["exact_integrated_weight"]) > 0.09
    assert abs(regularized["integrated_weight"] - section["exact_integrated_weight"]) < 0.002
    assert regularized["mean_uncertainty_per_ev"] > 0 and regularized["diagnostics"]["n_bootstrap"] == 8
    assert results["tikhonov_mem", 0.0]["diagnostics"]["discrepancy_met"] is False


def test_s7_archive_screening_and_external_boundaries(s7_archive):
    s = s7_archive["dynamical_screening_and_boundaries"]
    assert s["plasmon_pole_causality_passed"] and s["max_im_u_positive_grid_ev"] <= 0
    assert (
        s["noncausal_tabulated_u"]["rejected"] and s["noncausal_tabulated_u"]["max_im_u_positive_grid_ev"] > 0
    )
    h = s["holstein_hubbard"]
    rows = h["cutoffs"]
    assert [r["max_bosons"] for r in rows] == [2, 4, 8]
    assert np.all(np.diff([r["z_b_abs_error"] for r in rows]) < 0)
    zb = np.exp(-s["g_squared_ev2"] / s["omega_plasmon_ev"] ** 2)
    assert h["analytic_z_b"] == pytest.approx(zb) and abs(rows[-1]["coherent_weight"] - zb) < 3e-6
    assert_allclose(rows[-1]["first_satellite_energies_ev"], [-2.7, 2.7], atol=2e-4, rtol=0)
    assert_allclose(rows[-1]["first_satellite_weights"], zb * 0.1, atol=2e-5, rtol=0)
    assert (
        h["static_bare_reference"]["satellite_weight"]
        == h["static_screened_reference"]["satellite_weight"]
        == 0
    )
    assert s["two_particle_rixs_vertex"] == "not_implemented_research_task"
    for kind in ("single_particle_A", "bare_bubble_chi0"):
        assert (
            s["rixs_rejections"][kind]["rejected"]
            and "Kramers-Heisenberg" in s["rixs_rejections"][kind]["reason"]
        )
    assert (
        s["gw_bse_status"] == "external_interface_only_no_gw_bse_run" and s["bse_without_kernel"]["rejected"]
    )
    assert s["tc_prediction_claim"] == "none (exploratory single-particle/screening boundary only)"
    external = s7_archive["external_solvers_and_doctor"]
    for host in ("local", "phy-gpus"):
        assert external[host]["packages"] == dict.fromkeys(
            ("triqs", "triqs_cthyb", "triqs_dft_tools"), "unavailable"
        )
    assert external["phy-gpus"]["independently_probed"] is False
    assert external["local"]["cthyb_adapter_available"] is False
    for fmt in ("json", "hdf5"):
        rt = external["offline_bundle_roundtrips"][fmt]
        assert rt["status"] == "passed" and rt["metadata_match"] and max(rt["max_abs_errors"].values()) == 0
    assert external["doctor_capability_matrix"] == {
        "full_dmft_solver_internal": "implemented_ed_ipt_and_external_bundle",
        "band_structure_arpes_model": "implemented_spectral_and_dipole_gated_arpes",
        "dynamical_screening_rixs_vertex": "research_exploratory_single_particle_only",
    }
