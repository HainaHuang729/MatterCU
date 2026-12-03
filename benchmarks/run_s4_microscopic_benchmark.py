"""Frozen S4 comparison. All energies are in eV unless a field names another unit.

Use "conditions --fixture ed|issue8-dho --out conditions.json" for a complete
prediction-only input. "predict" writes a manifest and detector predictions.
"score" verifies that freeze before opening or generating any target.

An external score takes --authorized-manifest instead of a public fixture. Its
JSON contains freeze_sha256, the independently recorded conditions (the same
schema as predict), and records. Each record names a dataset_id, scan (complete
ScanCondition), file (relative NPZ), and sha256 of that file. Required NPZ
arrays are raw_loss_ev and intensity. Optional arrays are errors, covariance,
and peak_positions_ev (on the calibrated axis). Only pooled scores leave this
path. Use TMPDIR or summarize --work-dir to place temporary runs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
import scipy
from scipy.optimize import least_squares

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.prediction_config import (
    ChannelConfig, InstrumentConfig, PredictionConfig, ProvenanceViolationError,
)
from mattercu.contracts.rixs_channels import PhononCouplingData, ScanCondition, bin_edges_from_centers
from mattercu.electronic.abinitio_params import get_atomic_edge_reference
from mattercu.hamiltonian.groundstate import neel_state
from mattercu.hamiltonian.spin import ExchangeBond, SpinHamiltonian
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.magnetic_rixs import (
    CoreKHBlock, CuL3KHBlocks, SpinIsometry, dipole_operator, endpoint_exchange_operator, fleury_loudon,
)
from mattercu.quantum.spin_response import spin_lehmann
from mattercu.rixs.evaluation import FrozenExperimentalBenchmark, score_energy_windows, summarize_frozen_scans
from mattercu.rixs.forward import ForwardInputs, evaluate_scan
from mattercu.rixs.rxis_benchmark import CuL3VirtualSpectrometerInverter, _dho_susceptibility_ev
from mattercu.rixs.spectrometer import apply_instrument_response_2d
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.spectroscopy.two_magnon import compare_pair_to_ed, pair_response
from mattercu.structure.crystal import Material, Site
from mattercu.structure.presets import srcuo2

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
SUMMARY = RESULTS / "s4_microscopic_rixs_benchmark.json"
S2 = RESULTS / "abinitio_s2_closure_summary.json"
SCO = RESULTS / "abinitio_srcuo2_phy_summary.json"
LNO = RESULTS / "abinitio_la3ni2o7_phy_summary.json"
CIF = ROOT / "data/structures/SrCuO2.cif"
FIXTURES = ("ed", "issue8-dho")
ARMS = {"A": "LSWT", "B": "LSWT + exchange ladder + available vibronic",
        "B_exchange_only": "LSWT + exchange ladder", "B_phonon_only": "LSWT + available vibronic",
        "C": CuL3VirtualSpectrometerInverter.model}
SCHEMA = "s4-microscopic-rixs-v1"
ED_SHAPE = (4, 1, 1)
PAIR_MESH = (32, 32)
# Unshifted held-out rows of the public Issue #8 fixture, from its acquisition schedule.
ISSUE8_ROWS = ((.07, 85.8), (.105, 91.6), (.14, 97.4), (.175, 103.2), (.21, 109.), (.28, 120.6))
CAL_ID = "independent-synthetic-continuum-standard-v1"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    sources = [Path(__file__).resolve(), *sorted((ROOT / "src/mattercu").rglob("*.py"))]
    return dict(git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                source_tree_sha256=digest({str(p.relative_to(ROOT)): file_sha(p) for p in sources}),
                runner_sha256=file_sha(sources[0]),
                input_artifact_sha256={str(p.relative_to(ROOT)): file_sha(p) for p in (S2, SCO, LNO, CIF)},
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))


def same(actual, expected, name):
    if actual != expected:
        raise ProvenanceViolationError(f"Frozen {name} mismatch")


def fields(obj, expected, name):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ProvenanceViolationError(f"Expected exactly the documented {name} fields")


def public_conditions(fixture):
    ed = fixture == "ed"
    rows = ([(.125, 34., 931., "sigma"), (.125, 34., 931., "pi"), (.25, 48., 930.8, "sigma")]
            if ed else [(h, theta, 930.8, "sigma") for h, theta in ISSUE8_ROWS])
    scans = [ScanCondition(ein, [h, h, 0.], RIXSGeometry(ein, 150., theta, 45.), pol_in=pol,
                           pol_out="unpolarized", temperature_k=0. if ed else 32.).to_dict()
             for h, theta, ein, pol in rows]
    # A separate five-bin synthetic reference exposure fixes detector zero. No sample elastic fit.
    elastic = dict(id="independent-synthetic-elastic-standard-v1", origin="independent_elastic_standard",
                   raw_loss_ev=[-.018, -.008, .002, .012, .022], counts=[1, 4, 8, 4, 1])
    phonons = (dict(q_rlu=[[.125, .125, 0.], [-.125, -.125, 0.]], energies_ev=[[.068], [.068]],
                    g_ev=[[[.018], [.018]]], n_cells=8, origin="explicit_synthetic_model") if ed else None)
    return dict(schema=SCHEMA, material="SrCuO2", composition="SrCuO2", edge="Cu_L3",
                sample_id="synthetic-SCO-" + fixture, scans=scans,
                resolution_fwhm_mev=60. if ed else 104., normalization="none", intensity_scale=1.,
                intensity_units="relative_per_eV", elastic_reference=elastic,
                raw_loss_grid_ev=[-.198, 3.202, 341] if ed else [-.2, 2.2, 301], excluded_bins=[],
                phonon_input=phonons)


def coordinates(c):
    fields(c, public_conditions("ed"), "conditions")
    for key, value in dict(schema=SCHEMA, material="SrCuO2", composition="SrCuO2", edge="Cu_L3",
                           normalization="none").items():
        same(c[key], value, key)
    if not c["sample_id"] or not c["intensity_units"]:
        raise ValueError("Sample and intensity units are required")
    if not np.isfinite([c["intensity_scale"], c["resolution_fwhm_mev"]]).all() or (
            c["intensity_scale"] <= 0 or c["resolution_fwhm_mev"] < 0):
        raise ValueError("Invalid frozen intensity scale or resolution")
    ref = c["elastic_reference"]
    fields(ref, ("id", "origin", "raw_loss_ev", "counts"), "elastic reference")
    same(ref["origin"], "independent_elastic_standard", "elastic reference origin")
    x, counts = np.asarray(ref["raw_loss_ev"], float), np.asarray(ref["counts"], float)
    if (not ref["id"] or not len(x) or x.ndim != 1 or counts.shape != x.shape or
            not np.isfinite([x, counts]).all() or np.any(np.diff(x) <= 0) or counts.min() < 0 or counts.sum() <= 0):
        raise ValueError("Invalid independent elastic reference exposure")
    zero = float(np.average(x, weights=counts))
    lo, hi, n = c["raw_loss_grid_ev"]
    if type(n) is not int or n < 3 or not np.isfinite([lo, hi]).all() or not lo < zero < hi:
        raise ValueError("A signed raw loss grid is required")
    axis = np.round(np.linspace(lo, hi, n) - zero, 12)
    excluded = c["excluded_bins"]
    if any(type(i) is not int or not 0 <= i < n for i in excluded):
        raise ValueError("Invalid frozen mask")
    mask = np.ones(n, bool)
    mask[excluded] = False
    if mask.sum() < 2:
        raise ValueError("The mask must retain at least two bins")
    scans = []
    for raw in c["scans"]:
        fields(raw, ScanCondition(1., [0, 0, 0]).to_dict(), "scan")
        scan = ScanCondition.from_dict(raw)
        if scan.geometry is None or scan.geometry.omega_in_ev != scan.ein_ev:
            raise ProvenanceViolationError("Incident energy and geometry disagree")
        if (not np.isfinite(list(asdict(scan.geometry).values())).all()
                or not 0 < scan.geometry.theta_deg < scan.geometry.two_theta_deg <= 180):
            raise ValueError("Invalid scattering angles")
        scans.append(scan)
    if not scans or len({digest(s.to_dict()) for s in scans}) != len(scans):
        raise ValueError("Expected distinct scan conditions")
    return scans, axis, mask, zero


def local_parameters(material):
    s2 = read_json(S2)
    section, basis = {"SrCuO2": ("srcuo2", "wannier_11wf"), "SLCO": ("slco_x025", "wannier_44wf"),
                      "La3Ni2O7": ("la3ni2o7", "wannier_10wf")}[material]
    cf = s2[section][basis]
    ni = material == "La3Ni2O7"
    ref = get_atomic_edge_reference("Ni_L3" if ni else "Cu_L3")
    assumptions = s2["parameter_propagation"]["nickelate_model_assumptions"]
    if ni:
        u = read_json(LNO)["hp_x"]["u_ev"]
    elif material == "SLCO":
        u = s2[section]["hp_x"]["u_cu3d_ev"]
    else:
        u = read_json(SCO)["hp_x"]["u_ev"]
    # Effective ligand symmetries are a model reduction. For the parent use the published
    # one-bond pd magnitudes, with tetragonal yz=xz, and report that mapping explicitly.
    vpd = assumptions["v_pd_ev"]
    if material == "SrCuO2":
        pd = read_json(SCO)["wannier_11wf"]
        vpd = [abs(pd[k]) for k in ("t_dz2_ox_px_ev", "t_dxz_ox_pz_ev", "t_dxz_ox_pz_ev",
                                     "t_dx2y2_ox_px_ev", "t_dxy_ox_py_ev")]
    scale = assumptions["slater_multipole_reduction_vs_cowan_hf"]
    kwargs = dict(model_type="nio6_3d8_ct" if ni else "nio6_3d9_ct", zeta_3d_ev=ref.zeta_3d_ev,
                  zeta_2p_ev=ref.zeta_2p_ev, edge_energy_ev=ref.atomic_edge_energy_ev,
                  gamma_ev=ref.core_hole_gamma_ev, zeeman_splitting_ev=0., F0_dd_ev=u,
                  F0_dp_ev=assumptions["F0_dp_over_U_dd"]*u, delta_ct_ev=assumptions["delta_ct_ev"],
                  F2_dd_ev=scale*ref.F2_dd_hf_ev, F4_dd_ev=scale*ref.F4_dd_hf_ev,
                  F2_dp_ev=scale*ref.F2_dp_hf_ev, G1_dp_ev=scale*ref.G1_dp_hf_ev,
                  G3_dp_ev=scale*ref.G3_dp_hf_ev, v_pd_ev=vpd)
    return dict(wannier_basis=basis, wannier_sha256=cf["sha256"], cf_real_ev=cf["cf_hole_matrix_real_ev"],
                cf_imag_ev=cf["cf_hole_matrix_imag_ev"], cluster=kwargs,
                assumptions="Effective diagonal ligand hybridizations, zero ligand onsite splittings, "
                            "2.5 eV CT gap, 0.75*Cowan multipoles and F0_dp=1.15*U; no RESPACK cRPA.")


def local_cluster(p):
    cf = np.array(p["cf_real_ev"]) + 1j*np.array(p["cf_imag_ev"])
    return NiOClusterRIXSModel(**p["cluster"], crystal_field_ev=cf, parameter_source="physics_informed")


def cu_inputs(c):
    p = local_parameters("SrCuO2")
    cluster = local_cluster(p)
    material = srcuo2()
    j = read_json(S2)["srcuo2"]["j1_u10p2581_mev"]
    ham = SpinHamiltonian.from_square_planes(material, j)
    # Fix the doublet gauge by projecting the bare dx2-y2 [up,down] basis into P.
    vi, vn = cluster.evecs_init, cluster.evecs_inter
    projected = vi[:, :2] @ vi[[6, 7], :2].conj().T
    left, singular, right = np.linalg.svd(projected, full_matrices=False)
    if min(singular) < 1e-8:
        raise ValueError("The dressed Cu doublet does not span the reference spin states")
    w = left @ right
    block = CoreKHBlock((vn * cluster.evals_inter_ev) @ vn.conj().T, cluster._D_abs,
                        cluster.edge_energy_ev, cluster.gamma_ev, (vi * cluster.evals_init_ev) @ vi.conj().T,
                        vn[:, :4] @ vn[:, :4].conj().T)
    sites = ham.material.magnetic_frac_coords()
    phonons = None
    if c["phonon_input"] is not None:
        ph = c["phonon_input"]
        fields(ph, ("q_rlu", "energies_ev", "g_ev", "n_cells", "origin"), "phonon input")
        same(ph["origin"], "explicit_synthetic_model", "model phonon origin")
        phonons = PhononCouplingData(ph["q_rlu"], ph["energies_ev"], ph["g_ev"], "explicit_model_modes",
                                     dict(origin=ph["origin"], n_cells=ph["n_cells"]))
    inputs = ForwardInputs(cluster=cluster, local_solver=cluster, spin_hamiltonian=ham, manifold_dim=2,
                           kh_blocks=CuL3KHBlocks((block,)*ham.n_sub, {}, sites),
                           spin_isometry=SpinIsometry((w,)*ham.n_sub), phonon_coupling=phonons,
                           spin_shape=ED_SHAPE, pair_mesh=PAIR_MESH, max_intermediate_quanta=14)
    model = dict(local=p, j1_mev=j, exchange_origin="Issue #11 SrCuO2 hp.x-U FM minus AFM mapping",
                 higher_exchange_mev=0., core_exchange_change="localized d10, delta J = -J",
                 pair_mesh=list(PAIR_MESH), intrinsic_final_fwhm_ev=.04, max_final_quanta=2,
                 max_intermediate_quanta=inputs.max_intermediate_quanta, phonon_input=c["phonon_input"],
                 elastic_area=.003, background_density=.003, outgoing_aggregation="sum",
                 structural_cell_angstrom=material.lattice.tolist(), magnetic_cell_angstrom=ham.material.lattice.tolist(),
                 structural_to_magnetic_rlu=ham.material.metadata["supercell_matrix"].tolist(),
                 absorber_positions_magnetic_rlu=sites.tolist(), spin_domains=[
                     dict(weight=1., moments_xyz=neel_state(ham)[0, 0, 0].tolist())],
                 normalization="per absorber, relative per eV", absolute_cross_section=False)
    return inputs, model


def magnetic_q(ham, scans):
    return np.array([s.q_rlu for s in scans]) @ ham.material.metadata["supercell_matrix"].T


def lswt_energies(ham, scans):
    modes = LSWTSolver(ham).solve(magnetic_q(ham, scans)).energies_mev / 1000
    if not np.allclose(modes, modes[:, :1], rtol=0, atol=1e-9):
        raise ValueError("The single-pole dispersion comparison requires degenerate AF branches")
    return modes.mean(axis=1)


def forward(c, scans, axis, inputs, model, *, solver, include_phonons):
    cfg = PredictionConfig(material=c["material"], edge=c["edge"], mode="literature_constrained", strict_physics=True,
                           channels=ChannelConfig(local_model_type="nio6_3d9_ct", magnetic_vertex="localized_d10_ucl",
                                                  magnetic_continuum_solver=solver, max_phonon_order=model["max_final_quanta"],
                                                  include_collective_phonon=include_phonons,
                                                  required_channels=["local_dd_ct", "one_magnon", "two_magnon"],
                                                  intrinsic_final_fwhm_ev=model["intrinsic_final_fwhm_ev"]),
                           instrument=InstrumentConfig(normalization="none", resolution_fwhm_mev=0.))
    edges = bin_edges_from_centers(axis)
    spectral = evaluate_scan(cfg, inputs, scans, edges)
    # A delta line at the independently calibrated zero, and a flat intrinsic background.
    elastic = np.histogram([0.], bins=edges, weights=[model["elastic_area"]])[0] / np.diff(edges)
    return spectral, elastic + model["background_density"]


def detector(axis, spectra, resolution):
    return apply_instrument_response_2d(axis, np.atleast_2d(spectra), resolution, normalization="none")[0]


def dho_density(axis, amplitude, w0, gamma, temperature):
    """Average the signed DHO over the same finite bins used for the local and spin spectra."""
    edges = bin_edges_from_centers(axis)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    centers, widths = (edges[:-1]+edges[1:])/2, np.diff(edges)
    loss = centers[:, None] + widths[:, None]*nodes/2
    return amplitude * (_dho_susceptibility_ev(loss, w0, gamma, temperature) @ weights) / 2


def calibrate_dho(seed):
    """Fit a separate continuum-only synthetic standard in its own units and geometry."""
    axis = np.linspace(-.12, .95, 215)
    resolution, temp = 80., 40.
    def response(p):
        return detector(axis, dho_density(axis, *p, temp), resolution)[0]
    noise = .0008
    y = response([.021, .50, .24]) + np.random.default_rng(seed).normal(0, noise, len(axis))
    fit = least_squares(lambda p: (response(p)-y)/noise, [.025, .44, .20],
                        bounds=([0., .15, .02], [.2, .85, .8]))
    if not fit.success:
        raise RuntimeError("Independent DHO calibration did not converge")
    return dict(dataset_id=CAL_ID, data_sha256=digest([axis.tolist(), y.tolist()]), seed=seed,
                evaluation_class=CuL3VirtualSpectrometerInverter.evaluation_class, model=ARMS["C"],
                amplitude=float(fit.x[0]), w0_ev=float(fit.x[1]), gamma_ev=float(fit.x[2]),
                standard_temperature_k=temp, standard_resolution_fwhm_mev=resolution, noise_sd=noise,
                scope="One q- and polarization-independent continuum added to the shared LSWT baseline")


def predict(conditions, seed, out):
    c = read_json(conditions)
    scans, axis, mask, zero = coordinates(c)
    inputs = provenance()
    calibration = calibrate_dho(seed)
    microscopic, model = cu_inputs(c)
    spectral, nuisance = forward(c, scans, axis, microscopic, model, solver="ladder", include_phonons=True)
    channels = spectral.channels
    base = channels["local_dd_ct"] + nuisance + channels["one_magnon"]
    exchange = channels["two_magnon"]
    phonon = channels.get("vibronic", 0.)
    dho = np.array([dho_density(axis, calibration["amplitude"], calibration["w0_ev"],
                                calibration["gamma_ev"], scan.temperature_k) for scan in scans])
    spectra = {"A": base, "B": base + exchange + phonon, "B_exchange_only": base + exchange,
               "B_phonon_only": base + phonon, "C": base + dho}
    measured = {arm: detector(axis, y, c["resolution_fwhm_mev"]) for arm, y in spectra.items()}
    frozen = dict(schema=SCHEMA, seed=seed, conditions=c, conditions_sha256=digest(c),
                  provenance=inputs, model_parameters=model, model_parameters_sha256=digest(model),
                  dho_calibration=calibration, calibration_sha256=digest(calibration),
                  elastic_zero_ev=zero, elastic_reference_sha256=digest(c["elastic_reference"]),
                  calibrated_bins_sha256=digest(axis.tolist()), mask_sha256=digest(mask.tolist()),
                  lswt_magnon_ev=lswt_energies(microscopic.spin_hamiltonian, scans).tolist(),
                  missing_channels=spectral.missing_channels, truncations=spectral.truncations,
                  channel_weights={k: spectral.channel_breakdown[k] for k in
                                   ("W_1", "W_2", "W_dd_ct", "W_2_over_W_1", "W_2_over_W_dd_ct")},
                  vibronic_weight=(np.sum(phonon*np.diff(bin_edges_from_centers(axis)), axis=1).tolist()
                                   if "vibronic" in channels else None))
    same(provenance(), inputs, "code or input artifacts during prediction")
    # Publish the complete run in one rename. An existing nonempty run is never overwritten.
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        np.savez(staging / "predictions.npz", **measured)
        frozen["predictions_sha256"] = file_sha(staging / "predictions.npz")
        manifest = dict(frozen=frozen, freeze_sha256=digest(frozen))
        write_json(staging / "manifest.json", manifest)
        staging.rename(out)
    return manifest["freeze_sha256"]


def load_run(run):
    run = Path(run)
    m = read_json(run / "manifest.json")
    frozen = m["frozen"]
    same(digest(frozen), m["freeze_sha256"], "manifest hash")
    same(frozen["schema"], SCHEMA, "schema")
    same(provenance(), frozen["provenance"], "code revision, source tree, runtime or input artifacts")
    c = frozen["conditions"]
    _, axis, mask, zero = coordinates(c)
    for key, value in (("conditions_sha256", c), ("calibrated_bins_sha256", axis.tolist()),
                       ("mask_sha256", mask.tolist()), ("elastic_reference_sha256", c["elastic_reference"]),
                       ("model_parameters_sha256", frozen["model_parameters"]),
                       ("calibration_sha256", frozen["dho_calibration"])):
        same(digest(value), frozen[key], key)
    same(zero, frozen["elastic_zero_ev"], "elastic zero")
    data = run / "predictions.npz"
    same(file_sha(data), frozen["predictions_sha256"], "detector predictions hash")
    with np.load(data, allow_pickle=False) as arrays:
        same(set(arrays.files), set(ARMS), "prediction arms")
        return m, {arm: arrays[arm] for arm in ARMS}


def observation(c, index, dataset_id, raw_loss_ev, intensity, *, errors=None, covariance=None, peaks=(), private=False,
                synthetic_magnon_ev=None):
    scans, axis, mask, zero = coordinates(c)
    if dataset_id == c["elastic_reference"]["id"]:
        raise ProvenanceViolationError("Elastic zero requires an independent reference exposure")
    raw = np.asarray(raw_loss_ev)
    if raw.shape != axis.shape or not np.allclose(raw-zero, axis, rtol=0., atol=1e-12):
        raise ProvenanceViolationError("Measured energy bins differ from the independently calibrated frozen grid")
    b = FrozenExperimentalBenchmark(dataset_id, c["material"], c["edge"], "", c["resolution_fwhm_mev"],
            list(peaks), eloss_ev=axis, intensity=intensity, intensity_err=errors, covariance=covariance,
            mask=mask, intensity_scale=c["intensity_scale"], intensity_units=c["intensity_units"],
            sample_id=c["sample_id"], composition=c["composition"], scan_condition=scans[index],
            benchmark_category="private" if private else "synthetic", private=private,
            metadata={"elastic_reference_sha256": digest(c["elastic_reference"]), "synthetic_magnon_ev": synthetic_magnon_ev})
    b.data_sha256 = b.compute_data_sha256()
    return b


def ed_observations(c):
    scans, axis, _, zero = coordinates(c)
    # The target replaces the entire magnetic final sector with one ED Gram block.
    # It is a spin-only reference, including the *same* complementary CT and nuisance terms.
    inputs, model = cu_inputs(c)
    ham = inputs.spin_hamiltonian
    ed, nuisance = forward(c, scans, axis, inputs, model, solver="dense", include_phonons=False)
    curves = detector(axis, ed.intrinsic_spectrum + nuisance, c["resolution_fwhm_mev"])
    # Independent synthetic detector noise. The first two bins share one readout.
    sd = .002
    cov = np.eye(len(axis))*sd**2
    cov[0, 1] = cov[1, 0] = sd**2
    rng = np.random.default_rng(811)
    observations = []
    for i, (q, y) in enumerate(zip(magnetic_q(ham, scans), curves, strict=True)):
        # At T=0 this SU(2) singlet has identical dipole line energies in all spin directions.
        op = dipole_operator(ham, q, [0, 0, 1])
        dipole = spin_lehmann(ham, {"Sz": op}, q, shape=ED_SHAPE)
        omega = float(dipole.poles_ev[np.argmax(dipole.contract([1]))])
        noise = rng.normal(0., sd, len(axis))
        noise[1] = noise[0]
        observations.append(observation(c, i, f"spin-ed-{i}", axis+zero, y+noise, covariance=cov, synthetic_magnon_ev=omega))
    return observations


def issue8_observations(c, tmp):
    from mattercu.rixs.rxis_benchmark import create_synthetic_rxis_qscan_fixture, load_rxis_qscan_dataset

    cfg, wb = create_synthetic_rxis_qscan_fixture(tmp, seed=42)
    ds = load_rxis_qscan_dataset(cfg, wb, exclude_h_values=(.035, .245, .315), use_stdlib_xml=True)
    same(len(ds.benchmarks), len(c["scans"]), "Issue #8 row count")
    scans, _, _, zero = coordinates(c)
    # Generator truth, accessed only at score time. Translate the raw w0 coordinate
    # into the independently calibrated detector coordinate system.
    injected_ham = SpinHamiltonian.heisenberg_square(J1=148., J2=-6., spin=.5, magnetic_cell="sqrt2")
    omega = np.maximum(lswt_energies(injected_ham, scans), .04) - zero
    observations = []
    for i, (b, row) in enumerate(zip(ds.benchmarks, ds.scans, strict=True)):
        scan = scans[i]
        same((b.material, b.edge, b.q_rlu, b.resonance_energy_ev, b.pol_in, b.temperature_k,
              row.theta_deg, b.exp_resolution_fwhm_mev, row.energy_shift_ev),
             (c["material"], c["edge"], scan.q_rlu.tolist(), scan.ein_ev, scan.pol_in, scan.temperature_k,
              scan.geometry.theta_deg, c["resolution_fwhm_mev"], 0.), "Issue #8 acquisition metadata")
        # Its dd marker positions are plotting hints. Resolve peaks on the measured row.
        observations.append(observation(c, i, b.dataset_id, b.eloss_ev, b.intensity, synthetic_magnon_ev=float(omega[i])))
    return observations


def authorized_observations(path, manifest):
    meta = read_json(path)
    fields(meta, ("freeze_sha256", "conditions", "records"), "authorized manifest")
    same(meta["freeze_sha256"], manifest["freeze_sha256"], "authorized run hash")
    c = manifest["frozen"]["conditions"]
    same(meta["conditions"], c, "authorized sample, scan, or instrument conditions")
    rows = []
    seen = set()
    for record in meta["records"]:
        fields(record, ("dataset_id", "scan", "file", "sha256"), "authorized record")
        if record["scan"] not in c["scans"]:
            raise ProvenanceViolationError("Authorized scan has no frozen prediction at the measured settings")
        index = c["scans"].index(record["scan"])
        if index in seen or not record["dataset_id"]:
            raise ProvenanceViolationError("Ambiguous authorized row")
        seen.add(index)
        file = Path(path).parent / record["file"]
        same(file_sha(file), record["sha256"], "authorized spectrum hash")
        with np.load(file, allow_pickle=False) as data:
            rows.append(observation(c, index, record["dataset_id"], data["raw_loss_ev"], data["intensity"],
                                    errors=data.get("errors"), covariance=data.get("covariance"),
                                    peaks=data.get("peak_positions_ev", ()), private=True))
    return rows


def summarize_windows(scores):
    windows = [s["windows"] for s in scores]
    def pool_rmse(name):
        rows = [w[name] for w in windows if w[name]["n_points"]]
        count = sum(r["n_points"] for r in rows)
        return sum(r["n_points"]*r["rmse"]**2 for r in rows)**.5 / count**.5 if count else None

    def average(name, field):
        values = [w[name][field] for w in windows if w[name][field] is not None]
        return float(np.mean(values)) if values else None

    def peak_metrics(name):
        rows = [w[name] for w in windows]
        n = sum(r["matched_peaks"] for r in rows)
        return dict(matched=n, unresolved=sum(r["missing_peak_count"] for r in rows),
                    extra=sum(r["extra_peak_count"] for r in rows),
                    mae_mev=sum(r["matched_peaks"]*r["peak_error_mean_mev"] for r in rows if r["matched_peaks"])/n
                            if n else None)

    # Public ED scans have independent noise draws (block-diagonal joint covariance).
    # External manifests supply within-scan covariances only; do not assume cross-scan independence.
    full = [w["full"] for w in windows]
    return dict(magnon=peak_metrics("magnon"), continuum_signed_area=average("continuum", "signed_area_residual"),
                continuum_rmse=pool_rmse("continuum"), dd_ct=peak_metrics("dd_ct"),
                dd_ct_signed_area=average("dd_ct", "signed_area_residual"),
                dd_ct_coverage=average("dd_ct", "coverage_fraction"), full_rmse=pool_rmse("full"),
                full_chi2=sum(r["chi2"] for r in full) if all(r["chi2"] is not None for r in full) else None,
                covariance_rank=sum(r["covariance_rank"] for r in full)
                                if all(r["covariance_rank"] is not None for r in full) else None,
                dof=sum(r["dof"] for r in full) if all(r["dof"] is not None for r in full) else None)


def score_records(frozen, spectra, observations, private):
    c = frozen["conditions"]
    axis = coordinates(c)[1]
    index = {digest(scan): i for i, scan in enumerate(c["scans"])}
    out = {}
    for arm, model in ARMS.items():
        predicted = spectra[arm]
        if predicted.shape != (len(index), len(axis)) or not np.isfinite(predicted).all():
            raise ValueError("Invalid frozen detector predictions")
        rows = []
        for b in observations:
            i = index[digest(b.scan_condition.to_dict())]
            split = "in_sample" if arm == "C" and b.dataset_id == frozen["dho_calibration"]["dataset_id"] else "held_out"
            windows = score_energy_windows(axis, c["intensity_scale"]*predicted[i], b.intensity,
                                          errors=b.intensity_err, covariance=b.covariance, mask=b.mask,
                                          reference_peaks=b.peak_positions_ev or None, private=True)
            if split == "in_sample":
                for w in windows.values():
                    w.update(dof=None, chi2_red=None)  # effective fitted dof on these bins is unknown
            mag = windows["magnon"]
            if mag["matched_peaks"]:
                dispersion = "matched"
            elif mag["missing_peak_count"]:
                dispersion = "unresolved"
            else:
                dispersion = "no_resolved_reference_peak"
            rows.append(dict(scan_index=i, split=split, status="evaluated", dispersion_status=dispersion, windows=windows))
        grouped = summarize_frozen_scans(observations, rows)
        summary = summarize_windows(rows)
        if private and len(rows) > 1:
            summary.update(full_chi2=None, covariance_rank=None, dof=None)
        splits = {r["split"] for r in rows}
        out[arm] = dict(model=model, split=splits.pop() if len(splits) == 1 else "mixed",
                        evaluation_class="reproduction_or_calibration" if arm == "C" else "frozen_model_prediction",
                        summary=summary, polarization_status=grouped["polarization_status"],
                        polarization_pairs=grouped["polarization_pairs"])
        if not private:
            out[arm]["scans"] = rows
        else:
            # Within-scan chi2 and rank remain meaningful without a joint covariance.
            out[arm]["uncertainties_by_scan"] = [
                {k: r["windows"]["full"][k] for k in ("chi2", "covariance_rank", "dof")} for r in rows]
    return out


def score(run, fixture=None, authorized_manifest=None, *, work_dir=None):
    manifest, spectra = load_run(run)
    frozen = manifest["frozen"]
    c = frozen["conditions"]
    private = authorized_manifest is not None or fixture is None
    if private:
        if authorized_manifest is None or not Path(authorized_manifest).is_file():
            return dict(status="not_evaluated", reason="No authorized external manifest available")
        try:
            observations = authorized_observations(authorized_manifest, manifest)
        except FileNotFoundError:
            return dict(status="not_evaluated", reason="Authorized spectrum unavailable")
        if not observations:
            return dict(status="not_evaluated", reason="No authorized observations")
    else:
        same(c, public_conditions(fixture), "public fixture acquisition conditions")
        if fixture == "ed":
            observations = ed_observations(c)
        else:
            with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
                observations = issue8_observations(c, tmp)
    result = dict(status="evaluated", fixture="authorized_external" if private else fixture,
                  freeze_sha256=manifest["freeze_sha256"], n_scans=len(observations),
                  arms=score_records(frozen, spectra, observations, private))
    if not private:
        result["target_sha256"] = [b.data_sha256 for b in observations]
        dispersion = []
        for i, b in enumerate(observations):
            reference = b.metadata["synthetic_magnon_ev"]
            predicted = frozen["lswt_magnon_ev"][i]
            in_window = .05 <= reference <= .35
            dispersion.append(dict(scan_index=i, reference_ev=reference, predicted_ev=predicted,
                                   signed_error_mev=1000*(predicted-reference) if in_window else None))
        errors = [r["signed_error_mev"] for r in dispersion if r["signed_error_mev"] is not None]
        result["synthetic_magnon_dispersion"] = dict(
            reference="dominant exact spin ED dipole line" if fixture == "ed" else "injected DHO w0 on calibrated loss axis",
            applies_to=list(ARMS), reference_window_ev=[.05, .35], rows=dispersion,
            n_in_window=len(errors), mae_mev=float(np.mean(np.abs(errors))) if errors else None)
    return result


def exact_diagnostics():
    chain = SpinHamiltonian.heisenberg_chain(1000., .5)
    ring = {}
    for h, label in ((0., "0"), (1/3, "1/3"), (.5, "1/2")):
        q = [h, 0., 0.]
        block = spin_lehmann(chain, {"O2": endpoint_exchange_operator(chain, q)}, q, shape=(6, 1, 1))
        ring[label] = dict(poles_over_J=block.poles_ev[block.contract([1]) > 1e-12].tolist(), M0=float(block.moment(0)[0, 0].real),
                           M1_over_J=float(block.moment(1)[0, 0].real))
    sites = [Site("Cu", [x, y, 0.], spin=.5) for x, y in ((0, 0), (.5, 0), (.5, .5), (0, .5))]
    square = SpinHamiltonian(Material(np.diag([8., 8., 10.]), sites),
                             [ExchangeBond(i, (i+1)%4, (0, 0, 0), 1000*np.eye(3)) for i in range(4)])
    q = [0., 0., 0.]
    block = spin_lehmann(square, {"B1g": fleury_loudon(square, "B1g")}, q)
    plane = SpinHamiltonian.heisenberg_square(J1=1000.)
    ops = {"B1g": fleury_loudon(plane, "B1g")}
    pair = pair_response(plane, ops, q, np.linspace(0., 8., 101), mesh=PAIR_MESH)
    ed = spin_lehmann(plane, ops, q, shape=(2, 2, 1))
    return dict(six_site_ring_J1=ring,
                four_edge_square_B1g=dict(poles_over_J=block.poles_ev.tolist(), weight=block.contract([1]).tolist()),
                B1g_ladder_vs_eight_site_ED=dict(mesh=list(PAIR_MESH), J_ev=1., **compare_pair_to_ed(pair, ed, [1])))


def material_controls():
    """Local CT calculations at #11 settings where a spin-only comparison would require extra inputs."""
    s2 = read_json(S2)
    out = {}
    for material, composition in (("SLCO", "Sr3LaCu4O8"), ("La3Ni2O7", "La3Ni2O7")):
        params = local_parameters(material)
        cluster = local_cluster(params)
        ein = cluster.edge_energy_ev
        geom = RIXSGeometry(ein, 150., 40., 45.)
        x = np.linspace(-.2, 3.2, 341)
        edges = bin_edges_from_centers(x)
        p = 2 if material == "SLCO" else 3
        intrinsic = cluster.compute_rixs_2d([ein], edges, geom.polarization_in("sigma"),
                [geom.polarization_out(pol) for pol in ("sigma", "pi")], outgoing_aggregation="sum",
                exclude_gs_manifold_dim=p, temperature_k=0., intrinsic_fwhm_ev=.04, bin_integrals=True)[0]/np.diff(edges)
        y = detector(x, intrinsic, 60.)[0]
        ix = (x >= .8) & (x <= 3.1)
        out[material] = dict(composition=composition, status="local_model_only", parameters=params,
                             geometry=asdict(geom), pol_in="sigma", pol_out="unpolarized", temperature_k=0.,
                             intrinsic_fwhm_ev=.04, resolution_fwhm_mev=60., excluded_manifold_dimension=p,
                             dd_window_max_ev=float(x[ix][np.argmax(y[ix])]), dd_window_ev=[.80, 3.10],
                             spin_comparison="not_evaluated", vibronic_weight=None)
    slco, ni = s2["slco_x025"], s2["la3ni2o7"]
    out["SLCO"].update(reason=slco["structure_note"] + " The FM seed became nonmagnetic; no FM-AFM J.",
                       nm_minus_afm_mev=slco["e_nm_minus_e_afm_mev"])
    out["La3Ni2O7"].update(reason=ni["u9p4721_negative_convergence_note"],
                            fm_minus_bilayer_afm_u4_mev=ni["e_fm_minus_e_afm_u4_mev"],
                            gamma_c_axis_modes=ni["gamma_c_axis_fd_phonons"]["n_c_axis_modes"])
    return out


def summarize(output, work_dir=None):
    evidence = dict(
        issue8_sco="The Issue #8 SCO 0.211057 -> 0.005039 metric is recovery of an injected synthetic DHO by a target-fitted DHO.",
        private_transfer="The historical 86.71 meV private cross-material transfer MAE remains independently unverified in the public repo.",
        negative_results="S4 publishes worsening residuals, negative comparisons (1/S vs exact spin ED discrepancies, phonon intensity absent without g_qν, high-U / non-local CT gaps), and missing channels openly.",
        material_inputs="Issue #11 supplies no Cu q-scan g_qν from core-force differences. Only the ED fixture uses model g. RESPACK cRPA is unavailable; screened multipoles and the CT gap are model inputs.",
        scope="Synthetic model comparisons. No independent material accuracy or absolute cross-section claim.",
    )
    fixtures = {}
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        root = Path(tmp)
        for name in FIXTURES:
            path = root / (name + ".json")
            write_json(path, public_conditions(name))
            run = root / name
            predict(path, 13, run)
            fixtures[name] = score(run, name, work_dir=root)
            fixtures[name]["frozen"] = read_json(run / "manifest.json")["frozen"]
        private_status = score(run)
    archived = read_json(RESULTS / "issue8_cu_l3_qscan_benchmark.json")
    evidence["issue8_archived_rmse"] = [archived["sco_inversion_summary"][k] for k in
                                        ("single_magnon_only_high_window_rmse", "continuum_full_model_high_window_rmse")]
    evidence["issue8_split"] = "in_sample"
    summary = dict(schema=SCHEMA, fixtures=fixtures, evidence_status=evidence, authorized_external=private_status,
                   exact_spin_oracles=exact_diagnostics(), material_controls=material_controls(),
                   external_tool_caveats=read_json(S2)["external_tool_blockers"],
                   metric_conventions=dict(area_residual="predicted minus observed, mean of measured scan areas",
                                           rmse="pooled measured points on the frozen signed axis",
                                           peaks="3% prominence, 50 meV match tolerance; MAE over matches only",
                                           polarization="pi/sigma full covered area on matched same-sample settings",
                                           covariance="r^T C^+ r; rank=dof for frozen held-out predictions",
                                           ed_reference="Eight-site 4x1 magnetic-cell spin ED with shared local CT, elastic "
                                                        "and background. No target phonons. Independent Gaussian readouts "
                                                        "(sd=0.002, first two perfectly correlated), seed 811.",
                                           issue8_reference="Six unshifted SCO sigma rows; assumed 150 degree scattering "
                                                            "angle, 45 degree azimuth and unanalysed detector. No error bars."))
    write_json(output, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cond = sub.add_parser("conditions", help="Export a prediction-only public acquisition template")
    cond.add_argument("--fixture", choices=FIXTURES, required=True)
    cond.add_argument("--out", type=Path, required=True)
    pred = sub.add_parser("predict", help="Freeze the model and detector spectra before opening targets")
    pred.add_argument("--conditions", type=Path, required=True)
    pred.add_argument("--seed", type=int, default=13)
    pred.add_argument("--out", type=Path, required=True)
    scoring = sub.add_parser("score", help="Verify a completed freeze and score aggregate metrics")
    scoring.add_argument("--run", type=Path, required=True)
    scoring.add_argument("--fixture", choices=FIXTURES)
    scoring.add_argument("--authorized-manifest", type=Path, help="External observations override the public fixture")
    summary = sub.add_parser("summarize", help="Reproduce the public archive with fresh predict and score runs")
    summary.add_argument("--summary-out", type=Path, default=SUMMARY)
    summary.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if args.command == "conditions":
        write_json(args.out, public_conditions(args.fixture))
    elif args.command == "predict":
        print(predict(args.conditions, args.seed, args.out))
    elif args.command == "score":
        print(json.dumps(score(args.run, args.fixture, args.authorized_manifest), sort_keys=True, allow_nan=False))
    else:
        summarize(args.summary_out, args.work_dir)
        print(args.summary_out)


if __name__ == "__main__":
    main()
