"""Comprehensive tests for Issue #2 unified A/B/C RIXS prediction platform (Milestones M1-M6)."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pytest
from scipy.integrate import trapezoid

import nickelsim as ns
from nickelsim import cli
from nickelsim.electronic import (
    ATOMIC_CORE_REFERENCE_TABLE,
    AbInitioCacheManifest,
    MissingMicroscopicParameterError,
    Wannier90Hamiltonian,
    assemble_ab_initio_rixs_parameters,
    extract_dp_cluster_parameters_from_wannier,
    generate_qe_hp_input,
    parse_crpa_uj,
    parse_qe_hp_output,
)
from nickelsim.electronic.phonopy_io import PhononBandResult
from nickelsim.rixs import (
    HAS_EDRIXS,
    AtomicRIXSModel,
    CollectiveResponse,
    EDRIXSConfig,
    FrozenExperimentalBenchmark,
    LiteratureLibrary,
    NiOClusterRIXSModel,
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
    RIXSGeometry,
    SampleObservable,
    SampleObservations,
    ScatteringOperator,
    UnifiedRIXSPredictor,
    apply_instrument_response_2d,
    calibrate_from_reference_material,
    compare_abc_modes,
    constrain_parameters_from_sample,
    contract_rixs_response,
    evaluate_prediction_blind,
    run_edrixs_spectrum,
    self_absorption_factor,
    validate_prediction_config,
)


def test_m1_prediction_config_provenance_guards_and_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = PredictionConfig(
        material="La3Ni2O7",
        mode="ab_initio",
        parameters={
            "U_dd_ev": ParameterSpec(6.0, "eV", origin="ab_initio_crpa", uncertainty=0.5),
            "zeta_2p_ev": ParameterSpec(11.51, "eV", origin="atomic_hartree_fock", uncertainty=0.1),
        },
    )
    prov = validate_prediction_config(cfg)
    assert prov["evaluation_class"] == "blind_prediction"
    assert prov["eligible_for_blind_validation"] is True

    # Mode A must reject literature priors, sample probes, target XAS edge alignment, or uncalibrated absolute intensity
    with pytest.raises(ProvenanceViolationError):
        cfg_bad = PredictionConfig(
            material="La3Ni2O7",
            mode="ab_initio",
            parameters={"U_dd_ev": ParameterSpec(6.0, "eV", origin="literature_prior")},
        )
        validate_prediction_config(cfg_bad)

    with pytest.raises(ProvenanceViolationError):
        cfg_xas = PredictionConfig(material="La3Ni2O7", mode="ab_initio", align_edge_to_target_xas=True)
        validate_prediction_config(cfg_xas)

    with pytest.raises(ProvenanceViolationError):
        cfg_abs = PredictionConfig.from_dict(cfg.to_dict())
        cfg_abs.instrument.normalization = "absolute"
        validate_prediction_config(cfg_abs)

    # Mode B target fit must mark reproduction_or_calibration and revoke blind eligibility
    cfg_b = PredictionConfig(
        material="La3Ni2O7",
        mode="literature_constrained",
        parameters={"U_dd_ev": ParameterSpec(6.0, "eV", origin="target_spectrum_fit")},
    )
    cfg_b.literature.reference_dois = ["10.1038/s41467-024-53863-5"]
    prov_b = validate_prediction_config(cfg_b)
    assert prov_b["evaluation_class"] == "reproduction_or_calibration"
    assert prov_b["eligible_for_blind_validation"] is False

    # YAML roundtrip
    yml = tmp_path / "cfg.yaml"
    cfg.to_yaml(yml)
    loaded = PredictionConfig.from_yaml(yml)
    assert loaded.material == "La3Ni2O7"
    assert loaded.parameters["U_dd_ev"].origin == "ab_initio_crpa"


def test_m2_abinitio_params_hp_crpa_wannier_and_manifest(tmp_path: Path) -> None:
    assert "Ni_L3" in ATOMIC_CORE_REFERENCE_TABLE
    hp_in = generate_qe_hp_input("ndnio2", nq=(2, 2, 2))
    assert "nq1 = 2" in hp_in and "prefix = 'ndnio2'" in hp_in

    hp_out = tmp_path / "hp.out"
    hp_out.write_text(
        "  1  Ni1  3d  5.1820\n  2  Ni2  3d  5.1840\n  Hund's J = 0.7420\n",
        encoding="utf-8",
    )
    parsed_hp = parse_qe_hp_output(hp_out)
    assert np.isclose(parsed_hp["u_ev"], 5.183, atol=1e-4)
    assert np.isclose(parsed_hp["j_ev"], 0.742, atol=1e-4)

    crpa_p = tmp_path / "crpa_uj.json"
    crpa_p.write_text(
        json.dumps({"U_dd_ev": 5.8, "JH_dd_ev": 0.82, "double_counting": "FLL"}),
        encoding="utf-8",
    )
    parsed_crpa = parse_crpa_uj(crpa_p)
    assert parsed_crpa["double_counting"] == "FLL"
    assert np.isclose(parsed_crpa["U_dd_ev"], 5.8)

    # Synthetic 8-orbital (5 Ni d + 3 O p) Wannier90 H(R)
    orbs = ("dz2", "dxz", "dyz", "dx2-y2", "dxy", "px", "py", "pz")
    h0 = np.diag([14.2, 13.0, 13.0, 14.6, 13.1, 10.5, 10.5, 10.8]).astype(np.complex128)
    h1 = np.zeros((8, 8), dtype=np.complex128)
    h1[3, 5] = 1.15
    h1[5, 3] = 1.15
    h1[0, 7] = 0.85
    h1[7, 0] = 0.85
    hr = Wannier90Hamiltonian(
        num_wann=8,
        r_vectors=np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        degeneracies=np.array([1, 1, 1]),
        h_r=np.stack([h0, h1, h1]),
        orbital_labels=orbs,
    )
    dp_ext = extract_dp_cluster_parameters_from_wannier(
        hr,
        d_orbitals=("dz2", "dxz", "dyz", "dx2-y2", "dxy"),
        p_orbitals=("px", "py", "pz"),
        double_counting="FLL",
    )
    assert dp_ext["delta_ct_ev"] > 2.5
    assert dp_ext["v_pd_ev"][3] > 1.0  # dx2-y2 hybridized with px

    # Strict missing-artifact failure unless dry_run=True
    with pytest.raises(MissingMicroscopicParameterError):
        assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=tmp_path / "missing", dry_run=False)

    dry_params = assemble_ab_initio_rixs_parameters(edge="Ni_L3", dry_run=True)
    assert dry_params["U_dd_ev"].is_assumption is True

    # Cache manifest save/load
    man = AbInitioCacheManifest(workdir=tmp_path, material="La3Ni2O7", input_sha256="abc123")
    (tmp_path / "scf.out").write_text("done", encoding="utf-8")
    man.record_stage("scf", converged=True, artifacts={"scf": "scf.out"}, software_version="QE 7.6")
    mpath = man.save()
    loaded_man = AbInitioCacheManifest.load(mpath)
    assert loaded_man.is_stage_complete("scf") is True


def test_m3_cluster_multiplet_slater_ct_bilayer_and_spectrometer() -> None:
    geom = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=150.0, theta_deg=20.0)
    ein = geom.polarization_in("pi")
    eout = [geom.polarization_out("pi"), geom.polarization_out("sigma")]

    # 1. Exact atomic_3d9 parity vs AtomicRIXSModel
    m_ref = AtomicRIXSModel(configuration="3d9", crystal_field_ev=[1.8, 1.54, 1.54, 0.0, 1.47], zeta_3d_ev=0.08)
    m_new = NiOClusterRIXSModel(model_type="atomic_3d9", crystal_field_ev=[1.8, 1.54, 1.54, 0.0, 1.47], zeta_3d_ev=0.08)
    assert np.max(np.abs(m_ref.evals_init_ev - m_new.evals_init_ev)) < 1e-12

    # 2. Exact Racah spherical multiplets in atomic_3d8 (3F=21, 1D=5, 3P=9, 1G=9, 1S=1)
    m_sph = NiOClusterRIXSModel(
        model_type="atomic_3d8",
        F0_dd_ev=5.0,
        F2_dd_ev=8.0,
        F4_dd_ev=5.0,
        F0_dp_ev=6.0,
        F2_dp_ev=4.8,
        G1_dp_ev=3.5,
        G3_dp_ev=2.0,
        crystal_field_ev=np.zeros(5),
        zeta_3d_ev=0.0,
        zeta_2p_ev=0.0,
        zeeman_splitting_ev=0.0,
    )
    _, deg_init = np.unique(np.round(m_sph.evals_init_ev, 5), return_counts=True)
    _, deg_inter = np.unique(np.round(m_sph.evals_inter_ev, 5), return_counts=True)
    assert tuple(deg_init) == (21, 5, 9, 9, 1)
    assert tuple(deg_inter) == (5, 21, 15, 9, 7, 3)

    # 3. NiO6 3d^8 + 3d^9 L CT cluster: S=1 triplet ground state with ligand hole mixing + area conservation
    m_ct = NiOClusterRIXSModel(model_type="nio6_3d8_ct")
    char_ct = m_ct.ground_state_character()
    assert 0.80 < char_ct["w_d8"] < 0.96
    assert 0.04 < char_ct["w_d9L"] < 0.20
    assert m_ct.evals_init_ev[2] < 2e-3  # S=1 ground triplet

    om = np.linspace(851.5, 855.5, 9)
    el = np.linspace(-0.2, 4.0, 211)
    xas = m_ct.compute_xas(om, ein)
    assert np.all(xas >= 0.0)
    raw_2d = m_ct.compute_rixs_2d(om, el, ein, eout, exclude_gs_manifold_dim=3)
    raw_unexcl = m_ct.compute_rixs_2d([om[4]], el, ein, eout, exclude_gs_manifold_dim=0)
    assert np.all(raw_2d >= 0.0)
    idx0 = int(np.argmin(np.abs(el)))
    # Excluding ground spin manifold removes the elastic/spin-flip peak, leaving only smooth dd wing
    assert raw_2d[4, idx0] < 1e-2 * raw_unexcl[0, idx0]

    # Area conservation under instrumental broadening + valid self-absorption bounds
    conv_2d, _ = apply_instrument_response_2d(el, raw_2d, resolution_fwhm_mev=60.0, normalization="none")
    area_raw = trapezoid(raw_2d[4], el)
    area_conv = trapezoid(conv_2d[4], el)
    assert np.isclose(area_raw, area_conv, rtol=1e-2)

    sa = self_absorption_factor(0.8, 0.4, geom)
    assert 0.0 < sa <= 1.0

    # 4. Bilayer La3Ni2O7 Ni1-Oap-Ni2 double cluster: singlet S=0 GS + S=1 + S=2 spin ladder
    m_bi = NiOClusterRIXSModel(model_type="bilayer_ni2o_ct")
    assert m_bi.evals_init_ev[1] > 1e-3 and m_bi.evals_init_ev[1] < 0.05  # emergent J_perp singlet-triplet gap
    assert np.isclose(m_bi.evals_init_ev[4] / m_bi.evals_init_ev[1], 3.0, rtol=0.10)  # Lande ratio 3:1

    # 5. CollectiveResponse.from_phonopy_bands refuses missing e-ph coupling, contracts when supplied
    mat = ns.structure.ndnio2()
    freqs_thz = np.array([[2.0, 6.0, 12.0], [3.0, 7.0, 13.0]])
    pb = PhononBandResult(
        q_points_rlu=np.array([[0.1, 0.0, 0.0], [0.25, 0.0, 0.0]]),
        distances=np.array([0.0, 0.1]),
        frequencies_thz=freqs_thz,
        frequencies_mev=freqs_thz * 4.135667696,
        labels=[(0, "Gamma")],
    )
    with pytest.raises(MissingMicroscopicParameterError):
        CollectiveResponse.from_phonopy_bands(pb, mat, elph_coupling_mev=None)

    ph_resp = CollectiveResponse.from_phonopy_bands(pb, mat, elph_coupling_mev=15.0, temperature_k=300.0)
    assert ph_resp.supported_channels == ("phonon",)
    amp = ScatteringOperator(m_ref, n_sublattices=1).evaluate(853.0, ein, eout[0], include_scalar=True)
    e_ph, i_ph = contract_rixs_response(amp, ph_resp, channels=("phonon",))
    assert e_ph.shape == (2, 3) and np.all(i_ph >= 0.0)


def test_m4_m6_unified_abc_modes_blind_eval_sample_mcmc_and_cli(tmp_path: Path) -> None:
    predictor = UnifiedRIXSPredictor()
    bench = FrozenExperimentalBenchmark.from_literature_entry("chen2024_la3ni2o7_l3")

    # Mode A strict failure without DFT/cRPA outputs when dry_run=False
    cfg_a_strict = PredictionConfig.from_yaml(
        Path(__file__).resolve().parents[1] / "examples/configs/la3ni2o7_abinitio.yaml"
    )
    with pytest.raises(MissingMicroscopicParameterError):
        predictor.predict(cfg_a_strict)

    # Mode A with dry_run=True runs end-to-end on La3Ni2O7
    cfg_a_dry = PredictionConfig.from_dict(cfg_a_strict.to_dict())
    cfg_a_dry.dry_run = True
    res_a = predictor.predict(cfg_a_dry)
    assert res_a.mode == "ab_initio"
    assert res_a.evaluation_class == "blind_prediction"
    assert res_a.channel_breakdown["double_counting_avoided"] is True
    assert "bimagnon_two_site_exchange" in res_a.missing_channels
    assert len(res_a.assumptions_used) > 0

    # Mode B using reference NiO calibration (valid transfer, not fitted to target La3Ni2O7 spectrum)
    cfg_b = PredictionConfig.from_dict(cfg_a_dry.to_dict())
    cfg_b.mode = "literature_constrained"
    cfg_b = calibrate_from_reference_material(cfg_b, "degroot2008_nio_l3_ref", calibrate_slater_reduction=True)
    res_b = predictor.predict(cfg_b)
    assert res_b.evaluation_class == "transfer_prediction"

    # Mode B fitted directly to target entry -> must be blocked from blind evaluation claims
    cfg_b_fit = calibrate_from_reference_material(
        cfg_b, "chen2024_la3ni2o7_l3", target_benchmark_id="chen2024_la3ni2o7_l3"
    )
    res_b_fit = predictor.predict(cfg_b_fit)
    ev_leak = evaluate_prediction_blind(res_b_fit, bench)
    assert ev_leak.is_valid_blind_evaluation is False

    # Mode C sample constraints with partial probes (XAS + XPS present, EXAFS/composition missing)
    cfg_c = PredictionConfig.from_dict(cfg_b.to_dict())
    cfg_c.mode = "sample_constrained"
    cfg_c.sample.n_walkers = 12
    cfg_c.sample.n_steps = 60
    cfg_c.sample.burn_in = 20
    obs = SampleObservations(
        sample_id="La3Ni2O7_crystal_01",
        observables=[
            SampleObservable("xas_ct_split", "xas", value=3.35, sigma=0.12, unit="eV"),
            SampleObservable("xps_2p_sat", "xps", value=5.10, sigma=0.20, unit="eV"),
        ],
    )
    assert "exafs" in obs.missing_probes
    res_c = predictor.predict(cfg_c, sample_observations=obs)
    assert res_c.evaluation_class == "sample_constrained_prediction"
    assert res_c.sample_constraint_result is not None
    assert len(res_c.sample_constraint_result.missing_probes) >= 3

    # Unified A/B/C comparison
    cmp = compare_abc_modes(
        {"ab_initio": res_a, "literature_constrained": res_b, "sample_constrained": res_c},
        frozen_benchmark=bench,
    )
    assert set(cmp["modes"].keys()) == {"ab_initio", "literature_constrained", "sample_constrained"}
    assert cmp["modes"]["ab_initio"]["evaluation"]["is_valid_blind"] is True

    # Transferability test on CHPC-parametrized NdNiO2 YAML (no dry_run needed!)
    nd_cfg_path = Path(__file__).resolve().parents[1] / "examples/configs/ndnio2_abinitio.yaml"
    nd_res = predictor.predict(PredictionConfig.from_yaml(nd_cfg_path))
    assert nd_res.provenance_report["data_category"] == "dft_computed"
    assert nd_res.evaluation_class == "blind_prediction"
    assert nd_res.channel_breakdown["collective_magnon_fraction"] > 0.0

    # CLI end-to-end check on La3Ni2O7 YAML with --dry-run
    out_dir = tmp_path / "cli_out"
    rc = cli.main(
        [
            "predict-rixs",
            str(Path(__file__).resolve().parents[1] / "examples/configs/la3ni2o7_abinitio.yaml"),
            "--mode",
            "ab_initio",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (out_dir / "rixs_prediction.h5").exists()
    assert (out_dir / "rixs_2d_instrument.csv").exists()
    assert (out_dir / "rixs_2d_prediction.png").exists()
    assert (out_dir / "rixs_provenance_report.json").exists()


@pytest.mark.skipif(not HAS_EDRIXS, reason="Optional external `edrixs` package not installed")
def test_m3_live_edrixs_3d8_slater_condon_eigenvalue_parity(tmp_path: Path) -> None:
    """Verify full Slater-Condon 3d^8 (noccu=8) cluster multiplet parity against live EDRIXS."""
    cf_hole = np.diag([0.35, 1.45, 1.45, 0.0, 1.30])
    slater = {
        "F0_dd": 6.0,
        "F2_dd": 9.0,
        "F4_dd": 5.6,
        "F0_dp": 6.8,
        "F2_dp": 5.6,
        "G1_dp": 4.2,
        "G3_dp": 2.4,
    }
    m_cluster = NiOClusterRIXSModel(
        model_type="atomic_3d8",
        crystal_field_ev=cf_hole,
        zeta_3d_ev=0.083,
        zeta_2p_ev=11.51,
        edge_energy_ev=853.0,
        gamma_ev=0.30,
        F0_dd_ev=slater["F0_dd"],
        F2_dd_ev=slater["F2_dd"],
        F4_dd_ev=slater["F4_dd"],
        F0_dp_ev=slater["F0_dp"],
        F2_dp_ev=slater["F2_dp"],
        G1_dp_ev=slater["G1_dp"],
        G3_dp_ev=slater["G3_dp"],
        zeeman_splitting_ev=0.0,
    )
    cfg = EDRIXSConfig(
        n_electrons=8,
        crystal_field_ev=-cf_hole,
        zeta_3d_ev=0.083,
        zeta_2p_ev=11.51,
        edge_energy_ev=853.0,
        gamma_ev=0.30,
        ominc_ev=np.array([853.0]),
        eloss_ev=np.linspace(-0.1, 4.0, 206),
        **slater,
    )
    geom = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=150.0, theta_deg=20.0)
    ed_res = run_edrixs_spectrum(cfg, geometry=geom, workdir=tmp_path / "ed_3d8")
    max_init_diff = float(np.max(np.abs(m_cluster.evals_init_ev - ed_res.eigenvalues_initial_ev)))
    assert max_init_diff < 1e-4
