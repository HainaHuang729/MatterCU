"""Public synthetic checks of the condition-resolved forward and detector contracts."""
from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.sparse.linalg import aslinearoperator

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.prediction_config import ParameterSpec, PredictionConfig, ProvenanceViolationError
from mattercu.contracts.rixs_channels import (
    MissingMicroscopicParameterError, PhononCouplingData, ScanCondition, SpectralBlock, bin_edges_from_centers,
)
from mattercu.contracts.schemas import CollectiveResponseTensor, ScatteringAmplitudeTensor
from mattercu.quantum.cluster_multiplet import EigenstateKH, NiOClusterRIXSModel
from mattercu.quantum.ni2o11_cluster import Ni2O11ClusterConfig, Ni2O11ClusterModel
from mattercu.quantum.schur_embedding import FeshbachSchurSolver
from mattercu.quantum.vibronic import VibronicVertices, holstein_rixs
from mattercu.rixs import forward
from mattercu.rixs.predictor import RIXSPredictionResult, UnifiedRIXSPredictor, _Ni2O11SolverAdapter, _resolve_material, _build_afm_spin_hamiltonian
from mattercu.rixs.response import contract_rixs_response
from mattercu.rixs.spectrometer import convolve_resolution


def condition(pol="unpolarized"):
    return ScanCondition(2., [.25, 0, 0], RIXSGeometry(2., 130., 24., 18.), pol_in="pi", pol_out=pol)


def config():
    cfg = PredictionConfig(material="SrCuO2", edge="Cu_L3")
    cfg.channels.local_model_type = "atomic_3d9"
    cfg.instrument.normalization = "none"
    cfg.uncertainty.propagate_parameter_uq = False
    return cfg


@pytest.mark.parametrize("uniform", [True, False])
def test_detector_mass_width_padding_and_zero_identity(uniform):
    x = np.linspace(-1., 1., 501)
    if not uniform:
        x = x + .2*x**3
    edges = bin_edges_from_centers(x)
    dx = np.diff(edges)
    spec = np.zeros((2, len(x)))
    spec[0, 250] = 1/dx[250]
    spec[1, 0] = 1/dx[0]
    for fwhm in (.12, 12.):
        result = convolve_resolution(x, spec, fwhm)
        sigma = fwhm / np.sqrt(8*np.log(2))
        for row, i in enumerate((250, 0)):
            expected = np.diff(ndtr((edges-x[i])/sigma))
            np.testing.assert_allclose(result[row]*dx, expected, atol=3e-14)
        if fwhm < 1:
            assert result[0] @ dx == pytest.approx(1.)
            assert result[1] @ dx < .55
        assert result.shape == spec.shape
    np.testing.assert_array_equal(convolve_resolution(x, spec, 0), spec)


def toy_kh(gamma=.15):
    # One intermediate pole, with unequal dipoles for each valence state and Cartesian axis.
    return EigenstateKH([0., .08], [2.], np.array([[[1., .3]], [[.8, 1.]], [[-.6, .4]]]), gamma)


def test_independent_core_bath_and_detector_widths_and_outgoing_sum():
    cfg = config()
    edges = np.linspace(-.2, .25, 452)
    cond = condition()
    cfg.channels.include_collective_magnon = False
    cfg.channels.intrinsic_final_fwhm_ev = 0.
    cfg.instrument.resolution_fwhm_mev = 0.
    solver = toy_kh()
    def run(scan=cond):
        return forward.evaluate_scan(cfg, {"local_solver": solver}, [scan], edges)
    delta = run()
    np.testing.assert_array_equal(delta.intrinsic_spectrum, delta.instrument_spectrum)
    assert np.count_nonzero(delta.intrinsic_spectrum) == 2
    sigma, pi = (run(replace(cond, pol_out=p)) for p in ("sigma", "pi"))
    np.testing.assert_allclose(delta.intrinsic_spectrum, sigma.intrinsic_spectrum + pi.intrinsic_spectrum)
    ein, _ = replace(cond, pol_out="pi").polarizations()
    outs = [cond.geometry.polarization_out(p) for p in ("pi", "sigma")]
    kwargs = dict(intrinsic_fwhm_ev=0., temperature_k=0., bin_integrals=True)
    mean = solver.compute_rixs_2d([2.], edges, ein, outs, outgoing_aggregation="mean", **kwargs)
    np.testing.assert_allclose(delta.intrinsic_spectrum*np.diff(edges), 2*mean)
    solver.gamma_ev *= 2
    np.testing.assert_allclose(run().intrinsic_spectrum, delta.intrinsic_spectrum/4)
    cfg.channels.intrinsic_final_fwhm_ev = .04
    bath = run()
    assert bath.intrinsic_spectrum.max() < delta.intrinsic_spectrum.max()/4
    assert bath.out_of_window_weights["local_dd_ct"][0] > 0.
    area = bath.channel_breakdown["W_dd_ct"][0] + bath.out_of_window_weights["local_dd_ct"][0]
    assert area == pytest.approx(delta.channel_breakdown["W_dd_ct"][0]/4)
    cfg.instrument.resolution_fwhm_mev = 100.
    detector = run()
    np.testing.assert_array_equal(detector.intrinsic_spectrum, bath.intrinsic_spectrum)
    assert detector.instrument_spectrum.max() < detector.intrinsic_spectrum.max()


def test_mev_density_signed_gram_and_finite_t_complement():
    cfg = config()
    cfg.channels.exclude_local_gs_manifold_dim = 1
    cfg.channels.intrinsic_final_fwhm_ev = .02
    cfg.instrument.resolution_fwhm_mev = 0
    scan = replace(condition("pi"), temperature_k=1800)
    edges = np.linspace(-.3, .5, 161)
    block = SpectralBlock(("O1", "O2"), "spin", np.array([.125]), None,
                          np.array([[[1, -.75j], [.75j, 1]]]), "per_absorber",
                          {"solver": "colpa_lswt", "coefficients": [1., -1j]})
    solver = toy_kh()
    result = forward.evaluate_scan(cfg, dict(local_solver=solver, block_provider=lambda s, e: [block]), scan, edges)
    # Independent analytical Lorentzian per meV at a 125 meV pole.
    per_mev = np.diff(np.arctan((1000*edges-125)/10)) / (np.pi*np.diff(1000*edges))
    np.testing.assert_allclose(result.channels["one_magnon"][0], 1000*per_mev)
    np.testing.assert_allclose(result.channels["interference"][0], -1.5*1000*per_mev)
    np.testing.assert_allclose(result.intrinsic_spectrum-result.channels["local_dd_ct"], .5*1000*per_mev[None])
    assert result.channel_breakdown["W_2_over_W_1"] == pytest.approx([1])
    assert result.channel_breakdown["W_2_over_W_dd_ct"] == [None]
    ein, eout = scan.polarizations()
    amp = solver.kramers_heisenberg_operator(2., ein, eout)
    w = np.exp(-np.array([0., .08])/(8.617333262e-5*1800))
    weight = abs(amp)**2 * (w/w.sum())
    weight[0, 0] = 0  # P->P only. The thermal Q->P gain transition is retained.
    assert result.channel_breakdown["W_dd_ct"][0] + result.out_of_window_weights["local_dd_ct"][0] == pytest.approx(weight.sum())


def test_legacy_tensor_named_bonds_and_complex_site_bond_cross():
    sites = np.zeros((1, 1, 1, 1, 3, 3))
    sites[..., 0, 0] = 1
    cross = np.zeros((1, 1, 1, 3, 2), complex)
    cross[0, 0, 0, 0, 1] = 1j
    resp = CollectiveResponseTensor([[0, 0, 0]], [[125]], sites, "mode_resolved", ("dipole", "bond"),
                                    [[0, 0, 0]], np.eye(3), bond_ids=("a", "b"),
                                    s_bond=np.array([[[[0, 0], [0, 1]]]]), s_site_bond=cross)
    amp = ScatteringAmplitudeTensor([0], [[1, 0, 0]], [0], [0], ("dipole", "bond"), 2.,
                                    np.eye(3)[0], np.eye(3)[1], bond_ids=("b", "a"), c_bond=[1j, 0])
    assert contract_rixs_response(amp, resp, ("dipole", "bond"))[1].item() == pytest.approx(0)
    assert contract_rixs_response(amp, resp, ("bond",))[1].item() == pytest.approx(1)


def test_ni2o11_projects_and_applies_intrinsic_width_with_one_detector_pass(monkeypatch):
    cfg = config()
    cfg.channels.quantum_backend = "edrixs_ni2o11"
    cfg.channels.local_model_type = "ni2o11_40orb"
    cfg.channels.exclude_local_gs_manifold_dim = 1
    cfg.channels.intrinsic_final_fwhm_ev = .016
    core = toy_kh()
    # Two 35-electron valence determinants coupled to one 36-electron core-hole determinant.
    # Only the external EDRIXS Hamiltonian construction is substituted.
    filled = sum(1 << i for i in range(2, 36))
    core_shell = 63 << 40
    valence = [core_shell | filled | bit for bit in (1, 2)]
    intermediate = [(core_shell ^ (1 << 40)) | filled | 3]
    t = np.zeros((3, 46, 46))
    t[:, 1, 40], t[:, 0, 40] = core._D_eig[:, 0, 0].real, -core._D_eig[:, 0, 1].real
    def operators(hi, ui, bi, hn, un, bn, transition, **kwargs):
        assert bi == valence and bn == intermediate
        return aslinearoperator(np.diag([-1., -.92])), lambda: np.array([[7.]]), None
    basis = SimpleNamespace(FockBasisSpec=SimpleNamespace(from_args=lambda *a: a),
                            FockBasis=lambda masks, norb, spec: masks)
    monkeypatch.setitem(sys.modules, "edrixs", SimpleNamespace(fock_basis=basis, solvers=SimpleNamespace(get_ops=operators)))
    model = Ni2O11ClusterModel(Ni2O11ClusterConfig(edge_energy_ev=2., core_hole_gamma_ev=.15))
    problem = dict(masks_i=valence[::-1], masks_n=intermediate, emat_i=None, umat_i=None, emat_n=None, umat_n=None,
                   trans_mat=t)
    monkeypatch.setattr(model, "build_edrixs_inputs", lambda **kwargs: problem.copy())
    adapter = _Ni2O11SolverAdapter(model, geometry=condition().geometry)
    scan = replace(condition("pi"), temperature_k=400)
    edges = np.linspace(-.15, .30, 181)
    res = forward.evaluate_scan(cfg, {"local_solver": adapter}, scan, edges)
    expected = core.compute_rixs_2d([2.], edges, *scan.polarizations(), temperature_k=400.,
                                    intrinsic_fwhm_ev=.016, exclude_gs_manifold_dim=1, bin_integrals=True)
    np.testing.assert_allclose(res.intrinsic_spectrum, expected/np.diff(edges))
    centers = (edges[:-1]+edges[1:])/2
    single = convolve_resolution(centers*1000, expected/np.diff(edges), cfg.instrument.resolution_fwhm_mev)
    np.testing.assert_allclose(res.instrument_spectrum, single)
    zeros = adapter.compute_rixs_2d([2.], centers, *scan.polarizations(), exclude_gs_manifold_dim=1, energy_cutoff_ev=.03)
    np.testing.assert_allclose(zeros, 0., atol=1e-12)
    assert res.channel_sources["finite_cluster_nonlocal_ct"]["status"] == "partial"


def test_dressed_cluster_spin_pair_and_vibronic_forward():
    cfg = config()
    cfg.channels.magnetic_vertex = "localized_d10_ucl"
    cfg.channels.magnetic_continuum_solver = "bare"
    cfg.channels.include_collective_phonon = True
    cfg.channels.intrinsic_final_fwhm_ev = cfg.instrument.resolution_fwhm_mev = 0.
    cluster = NiOClusterRIXSModel("atomic_3d9", edge_energy_ev=930.8, gamma_ev=.3)
    ham = _build_afm_spin_hamiltonian(_resolve_material(cfg), 120.)
    modes = PhononCouplingData([[.25,0,0]], [[.065]], [[[.02]]], "Einstein", {"n_cells": 4})
    scan = ScanCondition(930.8, [.25,0,0], RIXSGeometry(930.8, 130., 24., 18.), pol_out="pi")
    edges = np.linspace(-.24, 3.10, 336)
    data = forward.ForwardInputs(local_solver=cluster, cluster=cluster, spin_hamiltonian=ham,
                                 pair_mesh=(4,4), phonon_coupling=modes)
    result = forward.evaluate_scan(cfg, data, scan, edges)
    for name in ("W_1", "W_2", "W_dd_ct", "W_2_over_W_1"):
        assert result.channel_breakdown[name][0] > 0
    dip = cluster._D_eig[:, :4, :2]
    numerator = np.einsum("ami,bmi->ab", dip.conj(), dip)/2
    reference = holstein_rixs(modes, VibronicVertices(numerator[None], 930.8, .3, [[0,0,0]]), scan,
                              max_final_quanta=1, max_intermediate_quanta=12)
    mass, _ = np.histogram(reference.poles_ev, bins=edges, weights=reference.gram[:,0,0].real)
    np.testing.assert_allclose(result.channels["vibronic"][0]*np.diff(edges), mass, atol=1e-14)
    np.testing.assert_allclose(result.instrument_spectrum, sum(result.channels.values()))
    # One folded Néel cell has a singlet–triplet pole at four times the nearest-neighbour J.
    cfg.channels.include_collective_phonon = False
    cfg.channels.magnetic_continuum_solver = "ed"
    exact = forward.evaluate_scan(cfg, data, replace(scan, q_rlu=[.5,.5,0]), edges)
    peak = np.argmax(exact.channels["one_magnon"][0])
    assert edges[peak] - 1e-12 <= .48 <= edges[peak+1] + 1e-12
    assert exact.channel_breakdown["W_1"][0] > 0
    assert exact.channel_breakdown["W_2"][0] == pytest.approx(0., abs=1e-14)


@pytest.mark.parametrize("material", ["SrCuO2", "SLCO"])
def test_structural_cell_and_axial_bonds(material):
    cfg = config()
    cfg.material = material
    mat = _resolve_material(cfg)
    ham = _build_afm_spin_hamiltonian(mat, 120)
    np.testing.assert_allclose(ham.material.lattice, ham.material.metadata["supercell_matrix"] @ mat.lattice)
    assert len(ham.bonds) == 4
    for bond in ham.bonds:
        a, b = ham.material.magnetic_frac_coords()[[bond.sub_a, bond.sub_b]]
        delta = (b + bond.dR - a) @ ham.material.lattice
        assert np.linalg.norm(delta) == pytest.approx(np.linalg.norm(mat.lattice[0]))
        assert delta[2] == pytest.approx(0)
    if material == "SLCO":
        assert mat.metadata["nominal_composition"] == "Sr0.9La0.1CuO2"
        assert not mat.metadata["explicit_la_sites"]


def test_explicit_scans_uq_legacy_views_and_hdf5(tmp_path, monkeypatch):
    cfg = config()
    cfg.dry_run = True
    cfg.channels.include_collective_magnon = True
    cfg.geometry.eloss_ev = np.linspace(-.25, 2.5, 63).tolist()
    cfg.uncertainty.propagate_parameter_uq = True
    cfg.uncertainty.n_mc_samples = 4
    cfg.uncertainty.propagate_full_2d_uq = True
    base = replace(condition(), ein_ev=931., geometry=RIXSGeometry(931., 120., 20.), temperature_k=25.)
    rot = np.array([[0,-1,0],[1,0,0],[0,0,1]])
    scans = (base, replace(base, geometry=replace(base.geometry, theta_deg=35.), orientation=rot,
                           pol_in="sigma", q_rlu=[.35,0,0], temperature_k=100.),
             replace(base, pol_in="sigma"), replace(base, pol_out=np.array([1j,0,0])))
    seen = []
    real = forward.evaluate_scan
    def spy(cfg, inputs, conds, edges):
        seen.append([s.to_dict() for s in conds])
        return real(cfg, inputs, conds, edges)
    monkeypatch.setattr(forward, "evaluate_scan", spy)
    res = UnifiedRIXSPredictor().predict(cfg, conditions=scans)
    assert seen == [[s.to_dict() for s in scans]]*5
    assert res.intrinsic_spectrum.shape == (4, 63)
    assert not np.allclose(res.intrinsic_spectrum[0], res.intrinsic_spectrum[1])
    np.testing.assert_array_equal(res.rixs_map_instrument[0], res.instrument_spectrum[0])
    np.testing.assert_array_equal(res.polarization_scan["sigma"], res.instrument_spectrum[2])
    np.testing.assert_allclose(res.q_scan.intensity[0]*1000, res.instrument_spectrum[0])
    missing = {"extended_nonlocal_ct", "interacting_electron_hole", "retarded_screening", "finite_cluster_nonlocal_ct"}
    assert missing <= set(res.missing_channels)
    assert all(res.channel_sources[k]["status"] == "missing" for k in missing)
    assert res.channel_breakdown["spectrum_status"] == "partial"
    loaded = RIXSPredictionResult.from_hdf5(res.to_hdf5(tmp_path/"prediction.h5"))
    for name in ("instrument_spectrum", "intrinsic_spectrum", "rixs_map_instrument", "loss_edges_ev"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(res, name))
    assert [s.to_dict() for s in loaded.scan_conditions] == seen[0]
    assert loaded.channel_sources == res.channel_sources and loaded.channel_breakdown == res.channel_breakdown
    assert loaded.truncations == res.truncations
    np.testing.assert_array_equal(loaded.q_scan.intensity, res.q_scan.intensity)
    for k in res.channel_spectra:
        np.testing.assert_array_equal(loaded.channel_spectra[k], res.channel_spectra[k])
    report = json.loads(loaded.write_report(tmp_path/"report.json").read_text())
    np.testing.assert_array_equal(report["instrument_spectrum"], res.instrument_spectrum)


def test_strict_channel_gates_and_calibration():
    edges = np.linspace(-.3,.5,81)
    cfg = config()
    cfg.strict_physics = True
    for change in ("dho", "heuristic", "target", "fallback"):
        item = PredictionConfig.from_dict(cfg.to_dict())
        if change == "dho":
            item.channels.magnetic_continuum_solver = "phenomenological_continuum_approximation"
        if change == "heuristic":
            item.channels.allow_heuristic_channel_scaling = True
        if change == "target":
            item.mode = "literature_constrained"
            item.parameters["j_exch_mev"] = ParameterSpec(100., origin="target_spectrum_fit")
        if change == "fallback":
            item.parameters["j_exch_mev"] = ParameterSpec(100., empirical_fallback=True)
        with pytest.raises(ProvenanceViolationError):
            forward.evaluate_scan(item, {}, condition(), edges)
    cfg.channels.required_channels = ["two_magnon"]
    with pytest.raises(MissingMicroscopicParameterError, match="two_magnon"):
        forward.evaluate_scan(cfg, {}, condition(), edges)
    cfg.channels.required_channels = []
    cfg.instrument.normalization = "absolute"
    cfg.instrument.absolute_cross_section_calibrated = True
    with pytest.raises(ProvenanceViolationError, match="dipole"):
        forward.evaluate_scan(cfg, {}, condition(), edges)
    cfg.instrument.absolute_calibration = dict(dipole=2., flux=3., solid_angle=.1, sample=1., efficiency=.8)
    cfg.instrument.resolution_fwhm_mev = 0.
    calibrated = forward.evaluate_scan(cfg, {"local_solver": toy_kh()}, condition(), edges)
    np.testing.assert_allclose(calibrated.instrument_spectrum, .48*calibrated.intrinsic_spectrum)


def test_supplied_spin_only_inputs_and_partial_analyser_coverage():
    cfg = config()
    cfg.strict_physics = True
    cfg.channels.include_local_multiplet = False
    cfg.geometry.eloss_ev = np.linspace(-.2, .4, 80).tolist()
    block = SpectralBlock.from_sticks(("O1",), "spin", [.12], [2.], "per_absorber", {})
    inputs = dict(block_provider=lambda scan, edges: [block] if scan.pol_out == "pi" else [],
                  input_hashes={"exchange_tensor": "f"*64})
    res = UnifiedRIXSPredictor().predict(cfg, conditions=[condition("pi"), condition()], channel_inputs=inputs)
    assert res.metadata["input_hashes"] == inputs["input_hashes"]
    assert res.channel_sources["one_magnon"]["status"] == "partial"
    assert res.channel_breakdown["W_1"][0] > 0 and res.channel_breakdown["W_1"][1] is None
    assert "xas" in res.missing_channels and "local_dd_ct" in res.missing_channels
    block.metadata["empirical_scale"] = .35
    with pytest.raises(ProvenanceViolationError, match="channel scaling"):
        UnifiedRIXSPredictor().predict(cfg, conditions=[condition("pi")], channel_inputs=inputs)


@pytest.mark.parametrize("model,expected", [("nio6_3d9_ct", "missing"), ("nio6_3d8_ct", "partial")])
def test_schur_bath_coverage_follows_the_intermediate_partition(model, expected):
    cfg = config()
    cfg.channels.local_model_type = model
    cfg.channels.quantum_backend = "schur"
    cfg.channels.include_collective_magnon = False
    cluster = NiOClusterRIXSModel(model, edge_energy_ev=2.)
    solver = FeshbachSchurSolver.from_cluster_model(cluster)
    out = forward.evaluate_scan(cfg, dict(local_solver=solver, cluster=cluster), condition("pi"), [-.15, .15, .5])
    assert out.channel_sources["bath_self_energy"]["status"] == expected
    assert out.channel_sources["retarded_screening"]["status"] == "missing"
