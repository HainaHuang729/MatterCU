"""S0 (#9) & S2 (#11) P0 gate regression tests and counterexample fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mattercu import cli
from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
    validate_prediction_config,
)
from mattercu.electronic.abinitio_params import (
    MissingMicroscopicParameterError,
    assemble_ab_initio_rixs_parameters,
)
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.rixs.evaluation import (
    FrozenExperimentalBenchmark,
    audit_rixs_numerical_convergence,
    evaluate_prediction_blind,
    verify_public_benchmark_manifest,
)
from mattercu.rixs.predictor import RIXSPredictionResult, UnifiedRIXSPredictor


def _write_minimal_5wf_hr(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Minimal 5-WF Ni-3d fixture", "5", "1", "1"]
    diag = [0.4, 1.4, 1.4, 0.0, 1.3]
    for j in range(1, 6):
        for i in range(1, 6):
            val = diag[i - 1] if i == j else 0.0
            lines.append(f"0 0 0 {i} {j} {val:.6f} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _strict_abinitio_params(with_hashes: bool = True) -> dict[str, ParameterSpec]:
    h = "a" * 64 if with_hashes else ""
    return {
        "crystal_field_hole_diag_ev": ParameterSpec(
            [1.40, 2.00, 2.00, 0.0, 1.80], "eV", origin="ab_initio_dft", uncertainty=0.08,
            output_sha256=h, derivation="wannier90_hr_onsite_hole_diag",
        ),
        "U_dd_ev": ParameterSpec(5.0, "eV", origin="ab_initio_crpa", uncertainty=0.4, notes="cRPA", output_sha256=h),
        "F0_dp_ev": ParameterSpec(6.0, "eV", origin="ab_initio_crpa", uncertainty=0.4, notes="cRPA", output_sha256=h),
        "F2_dd_ev": ParameterSpec(9.1, "eV", origin="ab_initio_crpa", uncertainty=0.3, notes="cRPA", output_sha256=h),
        "F4_dd_ev": ParameterSpec(5.7, "eV", origin="ab_initio_crpa", uncertainty=0.2, notes="cRPA", output_sha256=h),
        "F2_dp_ev": ParameterSpec(5.8, "eV", origin="ab_initio_crpa", uncertainty=0.3, notes="cRPA", output_sha256=h),
        "G1_dp_ev": ParameterSpec(4.3, "eV", origin="ab_initio_crpa", uncertainty=0.2, notes="cRPA", output_sha256=h),
        "G3_dp_ev": ParameterSpec(2.5, "eV", origin="ab_initio_crpa", uncertainty=0.2, notes="cRPA", output_sha256=h),
        "j_exch_mev": ParameterSpec(63.6, "meV", origin="ab_initio_lr", uncertainty=6.0, notes="TB2J", output_sha256=h),
    }


def _dummy_result(
    *,
    material: str = "La3Ni2O7",
    edge: str = "Ni_L3",
    temperature_k: float = 20.0,
    pol_in: str = "pi",
    q_rlu: list[float] | None = None,
    resolution_fwhm_mev: float = 37.0,
    config_sha256: str = "f" * 64,
    normalization: str = "max",
    eloss_ev: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
    peak_table: list[dict] | None = None,
) -> RIXSPredictionResult:
    el = np.linspace(0.0, 2.0, 201) if eloss_ev is None else eloss_ev
    spec = (
        np.exp(-0.5 * ((el - 0.4) / 0.04) ** 2) + 0.6 * np.exp(-0.5 * ((el - 1.0) / 0.05) ** 2)
        if intensity is None
        else intensity
    )
    spec = spec / max(float(np.max(spec)), 1e-12)
    ominc = np.array([852.35])
    if peak_table is None:
        peak_table = [
            {"energy_ev": 0.40, "height": 1.0, "area": 0.10, "channel": "local_dd_ct_multiplet"},
            {"energy_ev": 1.00, "height": 0.6, "area": 0.08, "channel": "local_dd_ct_multiplet"},
        ]
    return RIXSPredictionResult(
        mode="ab_initio",
        evaluation_class="blind_prediction",
        material=material,
        edge=edge,
        ominc_ev=ominc,
        eloss_ev=el,
        xas_intrinsic=np.array([1.0]),
        xas_instrument=np.array([1.0]),
        rixs_map_intrinsic=spec[None, :],
        rixs_map_instrument=spec[None, :],
        fixed_ein_slices={852.35: spec},
        q_scan=None,
        polarization_scan={"pi": spec},
        peak_table=peak_table,
        uq_bands={
            "low_68": 0.9 * spec,
            "high_68": 1.1 * spec,
            "low_95": 0.8 * spec,
            "high_95": 1.2 * spec,
            "peak_std_mev": 15.0,
        },
        model_discrepancy={"energy_ev": 0.05},
        channel_breakdown={},
        missing_channels=[],
        assumptions_used=[],
        provenance_report={
            "mode": "ab_initio",
            "evaluation_class": "blind_prediction",
            "eligible_for_blind_validation": True,
            "fitted_benchmark_ids": [],
            "uses_target_rixs_fit": False,
            "normalization": normalization,
        },
        parameters={},
        metadata={
            "temperature_k": temperature_k,
            "pol_in": pol_in,
            "q_rlu_list": [q_rlu or [0.05, 0.0, 0.0]],
            "resolution_fwhm_mev": resolution_fwhm_mev,
            "config_sha256": config_sha256,
            "already_instrument_broadened": True,
        },
    )


def test_abinitio_assembler_rejects_hp_only_and_partial_crpa_in_strict_mode(tmp_path: Path) -> None:
    _write_minimal_5wf_hr(tmp_path / "04_wannier90" / "wannier90_hr.dat")
    (tmp_path / "hp.out").write_text("  1  Ni1  3d  9.4721\n", encoding="utf-8")

    # Non-strict mode tags fallbacks explicitly and records real output SHA-256 hashes
    non_strict = assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=tmp_path, strict_physics=False)
    assert len(non_strict["U_dd_ev"].output_sha256) == 64
    assert len(non_strict["crystal_field_hole_diag_ev"].output_sha256) == 64
    assert non_strict["F2_dd_ev"].empirical_fallback is True
    assert non_strict["F0_dp_ev"].empirical_fallback is True
    assert "0.75*HF_fallback" in non_strict["F2_dd_ev"].derivation

    # Strict mode rejects hp.x-only lacking cRPA Slater integrals
    with pytest.raises(MissingMicroscopicParameterError, match="hp.x-only"):
        assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=tmp_path, strict_physics=True)

    # Partial cRPA missing F0_dp/F2_dp/G1_dp/G3_dp also rejected under strict_physics=True
    (tmp_path / "crpa_uj.json").write_text(
        json.dumps({"U_dd_ev": 5.8, "JH_dd_ev": 0.82, "double_counting": "FLL"}),
        encoding="utf-8",
    )
    partial = assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=tmp_path, strict_physics=False)
    assert partial["F0_dp_ev"].empirical_fallback is True
    with pytest.raises(MissingMicroscopicParameterError, match="Partial cRPA"):
        assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=tmp_path, strict_physics=True)

    # Strict + dry_run rejected
    with pytest.raises(MissingMicroscopicParameterError, match="dry_run"):
        assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=tmp_path, dry_run=True, strict_physics=True)


def test_strict_mode_a_blocks_empirical_fallback_and_separates_first_principles_grade() -> None:
    # Pre-filled empirical_fallback=True cannot sneak past strict_physics=True
    p_emp = _strict_abinitio_params()
    p_emp["F2_dd_ev"] = ParameterSpec(
        9.1, "eV", origin="atomic_hartree_fock", empirical_fallback=True, derivation="0.75*HF_fallback"
    )
    cfg_emp = PredictionConfig(material="NdNiO2", mode="ab_initio", strict_physics=True, parameters=p_emp)
    with pytest.raises(ProvenanceViolationError, match="empirical fallback"):
        validate_prediction_config(cfg_emp)

    # explicit_assumption allowed when strict_physics=False -> ab_initio_with_assumptions
    p_assump = _strict_abinitio_params()
    p_assump["U_dd_ev"] = ParameterSpec(5.0, "eV", origin="explicit_assumption", notes="assumption")
    cfg_nonstrict = PredictionConfig(material="NdNiO2", mode="ab_initio", strict_physics=False, parameters=p_assump)
    prov_ns = validate_prediction_config(cfg_nonstrict)
    assert prov_ns["evaluation_class"] == "blind_prediction"
    assert prov_ns["first_principles_grade"] == "ab_initio_with_assumptions"

    # Under strict_physics=True, explicit_assumption in Mode A is rejected
    cfg_strict_assump = PredictionConfig(material="NdNiO2", mode="ab_initio", strict_physics=True, parameters=p_assump)
    with pytest.raises(ProvenanceViolationError, match="explicit_assumption"):
        validate_prediction_config(cfg_strict_assump)

    # require_computed_artifact_hashes=True rejects unhashed cRPA claims even if notes="cRPA"
    cfg_nohash = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        strict_physics=True,
        require_computed_artifact_hashes=True,
        parameters=_strict_abinitio_params(with_hashes=False),
    )
    with pytest.raises(ProvenanceViolationError, match="input_sha256/output_sha256"):
        validate_prediction_config(cfg_nohash)

    # Fully hash-verified Mode A earns strict_first_principles grade
    cfg_ok = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        strict_physics=True,
        require_computed_artifact_hashes=True,
        parameters=_strict_abinitio_params(with_hashes=True),
    )
    prov_ok = validate_prediction_config(cfg_ok)
    assert prov_ok["crpa_artifact_hash_verified"] is True
    assert prov_ok["first_principles_grade"] == "strict_first_principles"


def test_predictor_blocks_superexchange_and_bilayer_jparallel_fallbacks_in_strict_mode() -> None:
    params_no_j = _strict_abinitio_params()
    params_no_j.pop("j_exch_mev")
    cfg_no_j = PredictionConfig(material="NdNiO2", mode="ab_initio", strict_physics=True, parameters=params_no_j)
    cfg_no_j.geometry.ominc_ev = [853.0]
    cfg_no_j.geometry.eloss_ev = [0.0, 0.5, 1.0]
    cfg_no_j.uncertainty.propagate_parameter_uq = False
    with pytest.raises(MissingMicroscopicParameterError, match="4\\*t\\^2/U"):
        UnifiedRIXSPredictor().predict(cfg_no_j)

    # Bilayer material with j_exch_mev (J_perp) but missing j_parallel_mev must fail in strict_physics=True
    cfg_bilayer = PredictionConfig(
        material="La3Ni2O7", mode="ab_initio", strict_physics=True, parameters=_strict_abinitio_params()
    )
    cfg_bilayer.geometry.ominc_ev = [853.0]
    cfg_bilayer.geometry.eloss_ev = [0.0, 0.5, 1.0]
    cfg_bilayer.uncertainty.propagate_parameter_uq = False
    with pytest.raises(MissingMicroscopicParameterError, match="j_parallel_mev"):
        UnifiedRIXSPredictor().predict(cfg_bilayer)


def test_evaluation_condition_checks_unique_peak_area_overlap_and_gls_chi2() -> None:
    res = _dummy_result()
    el = res.eloss_ev
    spec = res.fixed_ein_slices[852.35]

    # 1. Validated blind evaluation with complete conditions & hashes
    bench_ok = FrozenExperimentalBenchmark(
        dataset_id="lno327_holdout",
        material="La3Ni2O7",
        edge="Ni_L3",
        doi="10.1038/s41467-024-53863-5",
        exp_resolution_fwhm_mev=37.0,
        peak_positions_ev=[0.40, 1.00],
        relative_peak_areas=[0.10, 0.08],
        eloss_ev=el,
        intensity=2.5 * spec,  # arbitrary relative scaling tests GLS profile chi2!
        intensity_err=np.full_like(el, 0.05),
        already_instrument_broadened=True,
        q_rlu=[0.05, 0.0, 0.0],
        pol_in="pi",
        temperature_k=20.0,
    )
    bench_ok.data_sha256 = bench_ok.compute_data_sha256()
    ev_ok = evaluate_prediction_blind(res, bench_ok, require_metadata_match=True, require_hashes=True)
    assert ev_ok.is_valid_blind_evaluation is True
    assert ev_ok.is_strict_verified_blind is True
    assert ev_ok.chi2_type == "profile_amplitude_scaled"
    assert ev_ok.chi2_dof == len(el) - 1
    assert np.isclose(ev_ok.weighted_chi2_red, 0.0, atol=1e-12)
    assert np.isclose(ev_ok.relative_area_error, 0.0, atol=1e-12)
    assert np.isclose(ev_ok.energy_overlap_fraction, 1.0)
    assert ev_ok.unmatched_peak_penalty == 0.0

    # 2. Condition mismatch (sigma vs pi, wrong temperature, wrong q) invalidates blind claim
    bench_bad_cond = FrozenExperimentalBenchmark(
        dataset_id="lno327_sigma",
        material="La3Ni2O7",
        edge="Ni_L3",
        doi="10.1038/s41467-024-53863-5",
        exp_resolution_fwhm_mev=37.0,
        peak_positions_ev=[0.40, 1.00],
        already_instrument_broadened=True,
        q_rlu=[0.45, 0.0, 0.0],
        pol_in="sigma",
        temperature_k=300.0,
    )
    ev_bad = evaluate_prediction_blind(res, bench_bad_cond)
    assert ev_bad.is_valid_blind_evaluation is False
    assert ev_bad.metadata_checks["pol_in"] == "mismatch"
    assert ev_bad.metadata_checks["temperature_k"] == "mismatch"
    assert ev_bad.metadata_checks["q_rlu"] == "mismatch"

    # 3. Partial overlap restricts comparison inside domain; zero overlap raises ValueError
    bench_partial = FrozenExperimentalBenchmark(
        dataset_id="lno327_partial",
        material="La3Ni2O7",
        edge="Ni_L3",
        doi="10.1038/s41467-024-53863-5",
        exp_resolution_fwhm_mev=37.0,
        peak_positions_ev=[0.40, 1.00, 1.60],  # 1.60 eV unmatched missing peak
        relative_peak_areas=[0.10, 0.08, 0.05],
        eloss_ev=np.linspace(1.0, 3.0, 201),
        intensity=np.ones(201),
        already_instrument_broadened=True,
    )
    ev_part = evaluate_prediction_blind(res, bench_partial)
    assert np.isclose(ev_part.energy_overlap_fraction, 101 / 201, atol=1e-6)
    assert 1.60 in ev_part.missing_peaks_ev
    assert ev_part.unmatched_peak_penalty > 0.0
    assert ev_part.matched_peak_fraction == pytest.approx(2.0 / 3.0)

    bench_disjoint = FrozenExperimentalBenchmark(
        dataset_id="disjoint",
        material="La3Ni2O7",
        edge="Ni_L3",
        doi="",
        exp_resolution_fwhm_mev=37.0,
        peak_positions_ev=[5.0],
        eloss_ev=np.linspace(4.0, 5.0, 11),
        intensity=np.ones(11),
        already_instrument_broadened=True,
    )
    with pytest.raises(ValueError, match="zero overlap"):
        evaluate_prediction_blind(res, bench_disjoint)

    # 4. Unit mismatch and negative intensity_err rejected cleanly
    with pytest.raises(ValueError, match="Unit mismatch"):
        FrozenExperimentalBenchmark(
            dataset_id="unit_bad",
            material="La3Ni2O7",
            edge="Ni_L3",
            doi="",
            exp_resolution_fwhm_mev=37.0,
            peak_positions_ev=[0.4],
            intensity_units="relative",
            intensity_err_units="absolute_counts",
        )
    with pytest.raises(ValueError, match="non-negative"):
        FrozenExperimentalBenchmark(
            dataset_id="neg_err",
            material="La3Ni2O7",
            edge="Ni_L3",
            doi="",
            exp_resolution_fwhm_mev=37.0,
            peak_positions_ev=[0.4],
            eloss_ev=np.array([0.0, 1.0]),
            intensity=np.array([1.0, 0.5]),
            intensity_err=np.array([0.1, -0.1]),
        )


def test_zenodo_manifest_integrity_and_numerical_convergence_audit(tmp_path: Path) -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "chen2024_la3ni2o7_zenodo_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["zenodo"]["doi"] == "10.5281/zenodo.13955595"
    assert len(manifest["files"]) == 26
    assert manifest["measurement_conditions"]["has_experimental_error_bars"] is False

    # Synthetic manifest verification roundtrip & tamper detection
    sample_file = tmp_path / "data" / "sample.txt"
    sample_file.parent.mkdir(parents=True)
    payload = b"0.0\t1.0\n"
    sample_file.write_bytes(payload)
    import hashlib
    mini_manifest = tmp_path / "mini.json"
    mini_manifest.write_text(
        json.dumps(
            {
                "manifest_id": "mini_test",
                "files": [
                    {
                        "relative_path": "data/sample.txt",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ok_rep = verify_public_benchmark_manifest(mini_manifest, tmp_path)
    assert ok_rep["verified"] is True

    sample_file.write_bytes(b"0.0\t9.9\n")
    with pytest.raises(ValueError, match="verification failed"):
        verify_public_benchmark_manifest(mini_manifest, tmp_path)

    # Numerical convergence <= 1 meV budget
    cluster = NiOClusterRIXSModel(
        model_type="nio6_3d8_ct",
        crystal_field_ev=[0.35, 1.45, 1.45, 0.0, 1.30],
        zeta_3d_ev=0.083,
        zeta_2p_ev=11.51,
        edge_energy_ev=852.35,
        gamma_ev=0.30,
        F0_dd_ev=6.0,
        F2_dd_ev=9.0,
        F4_dd_ev=5.6,
        F0_dp_ev=6.8,
        F2_dp_ev=5.6,
        G1_dp_ev=4.2,
        G3_dp_ev=2.4,
        delta_ct_ev=2.5,
        v_pd_ev=[1.2, 0.7, 0.7, 1.5, 0.7],
        data_category="analytical_benchmark",
        parameter_source="fitted_model",
    )
    ein = np.array([1.0, 0.0, 0.0])
    eout = [np.array([0.0, 1.0, 0.0])]
    conv = audit_rixs_numerical_convergence(
        lambda el: cluster.compute_rixs_2d([852.35], el, ein, eout, intrinsic_fwhm_ev=0.037, temperature_k=20.0)[0],
        eloss_min_ev=-0.1,
        eloss_max_ev=2.5,
        grid_steps_mev=(20.0, 10.0, 5.0, 2.0, 1.0),
        peak_budget_mev=1.0,
        boltzmann_energies_ev=cluster.evals_init_ev,
        temperature_k=20.0,
    )
    assert conv["error_class"] == "numerical_discretization_only"
    assert conv["meets_peak_budget"] is True
    assert conv["second_finest_subgrid_peak_err_mev"] <= 1.0


def test_cli_predict_rixs_defaults_to_strict_physics(tmp_path: Path) -> None:
    nd_yaml = Path(__file__).resolve().parents[1] / "examples" / "configs" / "ndnio2_abinitio.yaml"
    # Without --allow-approximate or --dry-run, ndnio2_abinitio.yaml has explicit_assumption U_dd -> blocked!
    with pytest.raises(ProvenanceViolationError):
        cli.main(["predict-rixs", str(nd_yaml), "--out-dir", str(tmp_path / "strict_fail")])

    # Explicit opt-out via --allow-approximate executes cleanly
    out_ok = tmp_path / "approx_ok"
    rc = cli.main(["predict-rixs", str(nd_yaml), "--allow-approximate", "--out-dir", str(out_ok)])
    assert rc == 0
    assert (out_ok / "rixs_provenance_report.json").exists()
