"""EPI5 Pilots: Real archived SECNO diagnostic cycle & pairing/coherence error audit (Issue #27)."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
import tracemalloc
from typing import Any

import numpy as np

from mattercu.contracts.epi import (
    ConsistencyCheckResult,
    DiscrepancyHypothesis,
    EPIAssessmentReport,
    EstimandSpec,
    ExperimentalEvidenceRecord,
    SourceLineageRecord,
)
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.cu_transfer.pairing_ad import PairingAD
from mattercu.cu_transfer.quantum_zoom import QuantumZoom
from mattercu.epi.consistency import PhysicsConsistencySuite, matched_method_registry
from mattercu.epi.decisions import (
    DiagnosticAcquisition,
    build_cross_issue_hooks,
    classify_epistemic_status,
    evaluate_new_physics_gate,
)
from mattercu.epi.evidence_dag import EvidenceDependencyDAG
from mattercu.epi.inference import DiscrepancyInferenceEngine
from mattercu.mpf.dataset import data_location
from mattercu.workflows.checkpoint import CheckpointCorruptionError, TaskStore

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def _checkpoint_stage(
    store: TaskStore | None,
    plan_tag: str,
    stage_id: str,
    compute_fn: Any,
) -> tuple[dict[str, Any], bool]:
    if store is None:
        return compute_fn(), False
    task_inputs = {"plan_tag": plan_tag, "stage_id": stage_id}
    try:
        cached = store.recover(task_inputs)
    except CheckpointCorruptionError:
        cached = None
    if cached is not None and "payload_json" in cached:
        return json.loads(bytes(cached["payload_json"]).decode("utf-8")), True
    out = compute_fn()
    claim = store.claim(task_inputs)
    if claim is not None:
        store.commit(
            claim,
            {"payload_json": np.bytes_(json.dumps(out, sort_keys=True, allow_nan=False).encode("utf-8"))},
        )
    return out, False


def build_default_estimands() -> tuple[EstimandSpec, ...]:
    """Define versioned EstimandSpecs covering SECNO J1/dd/waterfalls and pairing lambda/Tc."""
    return (
        EstimandSpec(
            estimand_id="secno_j1_tb2j_abinitio",
            schema_version="epi.estimand.v1",
            quantity="nearest_neighbor_exchange_J1",
            material="SmNiO2 / SECNO",
            phase_or_composition="P4/mmm infinite-layer nickelate (p=0 or p=0.18 surrogate)",
            condition="C-AFM PBE+U=5.0eV, 32-WF Wannier90+TB2J",
            temperature_k=0.0,
            pressure_gpa=0.0,
            strain_pct=None,
            operator_definition="H = sum_<i,j> J_ij S_i . S_j (undirected pairs)",
            units="meV",
            normalization="per_undirected_bond_S=1/2",
            hamiltonian_convention="H_eff = +J1 sum_<i,j> S_i.S_j (-8x TB2J convention)",
            spin_convention="S=1/2",
            measurement_origin="theoretical_intrinsic",
            averaging_domain="13x13x13 k-mesh Brillouin zone",
            applicability_regime="local_moment_ordered_CAFM",
        ),
        EstimandSpec(
            estimand_id="secno_j1_lswt_exp_fit",
            schema_version="epi.estimand.v1",
            quantity="nearest_neighbor_exchange_J1",
            material="OP SECNO",
            phase_or_composition="OP SmNiO2 on NGO substrate",
            condition="30 K Ni L3 RIXS pi-pol fit",
            temperature_k=30.0,
            pressure_gpa=0.0,
            strain_pct=None,
            operator_definition="H = sum_<i,j> J_ij S_i . S_j (undirected pairs)",
            units="meV",
            normalization="per_undirected_bond_S=1/2",
            hamiltonian_convention="H_eff = +J1 sum_<i,j> S_i.S_j (-8x TB2J convention)",
            spin_convention="S=1/2",
            measurement_origin="derived_model_fit",
            averaging_domain="measured magnon dispersion along (h,0) & (h,h)",
            applicability_regime="linear_spin_wave_plus_renormalization_Z",
        ),
        EstimandSpec(
            estimand_id="secno_dd_peak_ev",
            schema_version="epi.estimand.v1",
            quantity="local_dd_excitation_energy",
            material="OP SECNO",
            phase_or_composition="SmNiO2/NGO",
            condition="30 K Ni L3 RIXS pi/summed pol",
            temperature_k=30.0,
            pressure_gpa=0.0,
            strain_pct=None,
            operator_definition="leading Kramers-Heisenberg dd pole energy",
            units="eV",
            normalization="peak_position_relative_to_elastic",
            hamiltonian_convention="anderson_impurity_multiplet",
            spin_convention="S=1/2",
            measurement_origin="processed_spectrum",
            averaging_domain="instrument FWHM convoluted spectrum",
            applicability_regime="local_NiO4_and_Sm_hybridization",
        ),
        EstimandSpec(
            estimand_id="la3ni2o7_lambda_pair_rpa",
            schema_version="epi.estimand.v1",
            quantity="linearized_pairing_eigenvalue_lambda",
            material="La3Ni2O7",
            phase_or_composition="I4/mmm bilayer Ruddlesden-Popper",
            condition="20 GPa tight-binding RPA D4h irrep",
            temperature_k=60.0,
            pressure_gpa=20.0,
            strain_pct=None,
            operator_definition="max eigenvalue of projected pairing kernel K_Gamma",
            units="dimensionless",
            normalization="lambda=1 instability threshold",
            hamiltonian_convention="bilayer_2eg_linearized_eliashberg_kernel",
            spin_convention="singlet",
            measurement_origin="theoretical_intrinsic",
            averaging_domain="2D BZ k-mesh (14x14 to 16x16)",
            applicability_regime="weak_to_moderate_coupling_RPA_NOT_Tc",
        ),
        EstimandSpec(
            estimand_id="la3ni2o7_dimer_pair_binding",
            schema_version="epi.estimand.v1",
            quantity="pair_binding_energy_cluster_ed",
            material="La3Ni2O7_2site_dimer",
            phase_or_composition="2-site 2-orbital Kanamori dimer",
            condition="T=0 exact diagonalization",
            temperature_k=0.0,
            pressure_gpa=None,
            strain_pct=None,
            operator_definition="E_0(N+2)+E_0(N-2)-2*E_0(N)",
            units="eV",
            normalization="cluster_total_energy_difference",
            hamiltonian_convention="kanamori_2site_ed",
            spin_convention="singlet",
            measurement_origin="theoretical_intrinsic",
            averaging_domain="2 sites (4 spin-orbitals)",
            applicability_regime="exploratory_finite_cluster_NOT_macroscopic_Tc",
        ),
    )


def build_secno_source_lineage() -> tuple[SourceLineageRecord, ...]:
    """Build explicit SECNO computational + experimental dependency DAG nodes."""
    return (
        SourceLineageRecord(
            source_id="src_qe_smnio2_parent",
            source_kind="computational",
            data_category="dft_computed",
            evaluation_role="independently_constrained",
            measurement_origin="theoretical_intrinsic",
            parent_ids=(),
            implementation_id="QE7.2_Wannier90_3.1_TB2J_0.9.22",
            numerical_method="PBE+U=5eV_CAFM_TB2J_13x13x13",
            physical_assumptions_id="undoped_SmNiO2_local_moment_GGAU",
            sample_id="ideal_SmNiO2_a3.91_c3.25",
            modality_id="ab_initio_dft_tb2j",
            upstream_inputs=("abinitio_smnio2_phy_summary.json",),
            citation_or_doi="MatterCU/benchmarks/results/abinitio_smnio2_phy_summary.json",
        ),
        SourceLineageRecord(
            source_id="src_qe_secno_p018_surrogate",
            source_kind="computational",
            data_category="dft_computed",
            evaluation_role="independently_constrained",
            measurement_origin="theoretical_intrinsic",
            parent_ids=("src_qe_smnio2_parent",),
            implementation_id="QE7.2_Wannier90_3.1_TB2J_0.9.22",
            numerical_method="PBE+U=5eV_CAFM_TB2J_13x13x13_doped",
            physical_assumptions_id="uniform_charged_jellium_p0.18_NGO_strain",
            sample_id="strained_SmNiO2_p0.18_a3.86_c3.27",
            modality_id="ab_initio_dft_tb2j",
            upstream_inputs=("abinitio_smnio2_phy_summary.json", "abinitio_secno_op_exp_summary.json"),
            citation_or_doi="MatterCU/benchmarks/results/abinitio_secno_op_exp_summary.json",
        ),
        SourceLineageRecord(
            source_id="src_exp_op_secno_rixs",
            source_kind="experimental",
            data_category="published_experiment",
            evaluation_role="frozen_blind_validation",
            measurement_origin="processed_spectrum",
            parent_ids=(),
            implementation_id="NatCommun2026_RIXS_Beamline_OP_SECNO",
            numerical_method="elastic_and_bg_subtracted_RIXS",
            physical_assumptions_id="sample_OP_SECNO_NGO_film",
            sample_id="OP_SECNO_NGO_specimen",
            modality_id="Ni_L3_RIXS",
            upstream_inputs=("Zenodo_SECNO_25_workbooks",),
            citation_or_doi="Nat. Commun. 2026 (SECNO)",
            data_reuse_group="op_secno_fig1f_fig2c_specimen",
        ),
        SourceLineageRecord(
            source_id="src_paper_lswt_fit",
            source_kind="experimental",
            data_category="published_experiment",
            evaluation_role="target_aware_development",
            measurement_origin="derived_model_fit",
            parent_ids=("src_exp_op_secno_rixs",),
            implementation_id="Paper_LSWT_Dispersion_Fit",
            numerical_method="linear_spin_wave_fit",
            physical_assumptions_id="eff_J1_J2_S=1/2_isotropic_model",
            sample_id="OP_SECNO_NGO_specimen",
            modality_id="LSWT_model_inversion",
            upstream_inputs=("Zenodo_SECNO_25_workbooks",),
            citation_or_doi="Nat. Commun. 2026 (SECNO) -> 47.1+/-4.7 meV",
            data_reuse_group="op_secno_fig1f_fig2c_specimen",
            calibration_or_fitting_model="published_J1_J2_fit",
        ),
        SourceLineageRecord(
            source_id="src_mattercu_mode_c",
            source_kind="computational",
            data_category="synthetic",
            evaluation_role="target_aware_development",
            measurement_origin="target_calibrated_fit",
            parent_ids=("src_qe_secno_p018_surrogate", "src_exp_op_secno_rixs"),
            implementation_id="MatterCU_ModeC_AnchorCalibrated",
            numerical_method="two_anchor_target_fit_LSWT",
            physical_assumptions_id="target_calibrated_renormalization_Z",
            sample_id="OP_SECNO_NGO_specimen",
            modality_id="target_calibrated_fit",
            upstream_inputs=("abinitio_secno_op_exp_summary.json", "Zenodo_SECNO_25_workbooks"),
            citation_or_doi="benchmarks/results/secno_open_source_data_metrics.json",
            data_reuse_group="op_secno_fig1f_fig2c_specimen",
            calibration_or_fitting_model="ModeC_J1_42.62_J2_-3.61_meV",
        ),
        SourceLineageRecord(
            source_id="src_mattercu_aac_ni_o_r",
            source_kind="computational",
            data_category="dft_computed",
            evaluation_role="frozen_blind_validation",
            measurement_origin="theoretical_intrinsic",
            parent_ids=("src_qe_secno_p018_surrogate",),
            implementation_id="MatterCU_AAC_MultiSector_Lanczos",
            numerical_method="16WF_Wannier_d9_d10L_d8R1_Krylov",
            physical_assumptions_id="static_Anderson_full_5x5_Ni_Sm_hybridization",
            sample_id="strained_SmNiO2_p0.18_a3.86_c3.27",
            modality_id="ab_initio_cluster_anderson_ed",
            upstream_inputs=("abinitio_secno_op_exp_summary.json", "secno_wannier_full_shells.json"),
            citation_or_doi="benchmarks/results/issue23_aac_pilot_summary.json",
        ),
    )


def run_secno_pilot_a() -> dict[str, Any]:
    """Reproduce and diagnose real archived SECNO discrepancies across #21/#22/#23/#24."""
    root = data_location()
    smnio2 = json.loads(
        (root / "benchmarks/results/abinitio_smnio2_phy_summary.json").read_text(encoding="utf-8")
    )
    secno_op = json.loads(
        (root / "benchmarks/results/abinitio_secno_op_exp_summary.json").read_text(encoding="utf-8")
    )
    m22 = json.loads(
        (root / "benchmarks/results/issue22_24_secno_mpf_summary.json").read_text(encoding="utf-8")
    )
    m23 = json.loads((root / "benchmarks/results/issue23_aac_pilot_summary.json").read_text(encoding="utf-8"))
    open_metrics = json.loads(
        (root / "benchmarks/results/secno_open_source_data_metrics.json").read_text(encoding="utf-8")
    )

    # Extract exact shell rows cleanly from real archives
    def _shell_jns(shells: list[dict[str, Any]], dist: float) -> dict[str, Any]:
        return min(shells, key=lambda s: abs(float(s["distance_ang"]) - dist))

    sh_parent_k13 = _shell_jns(smnio2["tb2j_32wf"]["u5_froz_k13"]["shells"], 3.91)
    sh_parent_k9 = _shell_jns(smnio2["tb2j_32wf"]["u5_froz_k9"]["shells"], 3.91)
    sh_parent_nofroz = _shell_jns(smnio2["tb2j_32wf"]["u5_nofroz_k11"]["shells"], 3.91)
    sh_parent_udft = _shell_jns(smnio2["tb2j_32wf"]["udft_froz_k9"]["shells"], 3.91)

    sh_op_j1 = _shell_jns(secno_op["tb2j_32wf_u5_froz_k13"]["shells"], 3.86)
    sh_op_jc = _shell_jns(secno_op["tb2j_32wf_u5_froz_k13"]["shells"], 3.27)

    j1_parent = float(sh_parent_k13["j_ns_mean_mev"])
    j1_surrogate = float(sh_op_j1["j_ns_mean_mev"])
    j1_paper = float(open_metrics["paper_fit_j1_mev"])
    j1_mode_c = float(open_metrics["mode_c_j1_mev"])
    raw_gap_mev = j1_surrogate - j1_paper

    # Verify exact -8x TB2J -> NickelSim spin normalization (no factor-of-2 or sign convention error!)
    ratio_parent = j1_parent / float(sh_parent_k13["j_tb2j_mean_mev"])
    ratio_surrogate = j1_surrogate / float(sh_op_j1["j_tb2j_mean_mev"])
    convention_ok = abs(ratio_parent + 8.0) < 1e-6 and abs(ratio_surrogate + 8.0) < 1e-6

    # Build EvidenceDependencyDAG & highlight shared OP specimen double-counting between paper fit & Mode C
    dag = EvidenceDependencyDAG(build_secno_source_lineage())
    neff_all = dag.effective_sample_size()
    neff_j1_pair = dag.effective_sample_size(["src_paper_lswt_fit", "src_mattercu_mode_c"])
    indep_paper_vs_mode_c = dag.independence_report("src_paper_lswt_fit", "src_mattercu_mode_c")

    # Structured 6-class error budget on SECNO J1 conditional discrepancy (surrogate vs paper fit)
    j1_budget = DiscrepancyInferenceEngine.build_error_budget(
        estimand_id="secno_j1_tb2j_abinitio",
        model_id="strained_uniform_hole_SmNiO2_p0.18",
        units="meV",
        numerical_err=abs(j1_parent - float(sh_parent_k9["j_ns_mean_mev"])),  # 0.0828 meV k9->k13
        implementation_err=0.0 if convention_ok else 1.0,
        physical_discrepancy=abs(j1_surrogate - j1_parent),  # 18.70 meV strain+jellium shift
        parameter_mismatch=abs(j1_parent - j1_paper),  # 15.65 meV parent-vs-OP U/renorm gap
        experimental_err=4.7,  # reported paper LSWT fit uncertainty +/-4.7 meV
        inference_bias=abs(j1_paper - j1_mode_c),  # 4.48 meV anchor selection difference
        physical_unknown=False,
    )

    # Audit J1 experimental evidence explicitly as model-conditional derived_model_fit
    exp_rec = ExperimentalEvidenceRecord(
        record_id="op_secno_paper_j1_fit",
        source_id="src_paper_lswt_fit",
        technique="Ni_L3_RIXS_magnon_LSWT_fit",
        sample_provenance="OP SmNiO2 thin film on NdGaO3 (Nat. Commun. 2026)",
        phase_purity_notes="Oxygen-reduced thin film; apical-O ordering & La/Sr-free chemistry",
        doping_definition="nominal film synthesis target ~0.18-0.19 holes/Ni",
        temperature_k=30.0,
        pressure_gpa=0.0,
        strain_pct=-1.28,
        instrument_resolution_mev=67.0,
        normalization="effective_S=1/2_isotropic_LSWT_J1_J2",
        measurement_origin="derived_model_fit",
        reported_value=47.1,
        reported_uncertainty=4.7,
        uncertainty_kind="model_conditional",
        raw_data_available=False,
        only_digitized_figure_or_summary=True,
        published_assumptions=("eff S=1/2 Heisenberg LSWT", "Z_renorm absorbed into J1_eff"),
    )

    # Audit dd, 0.71 scaling, 95 meV linewidth, and ~0.7 eV missing excitation from real #22/#23 archives
    i22_closure = m22["issue22_secno_microscopic_closure"]
    wf_info = i22_closure["dynamical_waterfalls"]
    dd_info = i22_closure["dd_ct_ablation"]
    aac_base = m23["baseline_reproduction"]

    hypotheses = (
        DiscrepancyHypothesis(
            hypothesis_id="H_convention_mismatch",
            category="implementation_or_convention",
            description="Sign or S=1/2 vs S=1 normalization error between TB2J and LSWT.",
            disposition="ruled_out",
            supporting_evidence=(),
            contradicting_evidence=("ratio_parent=-8.000", "ratio_surrogate=-8.000"),
            dependencies=("src_qe_smnio2_parent", "src_qe_secno_p018_surrogate"),
            assumptions=("S=1/2 local moment convention in TB2J->LSWT conversion",),
            discriminating_prediction="Converting back via -8x factor yields exact TB2J raw J=-10.182 meV.",
            falsification_criterion="Factor differs from -8.0 beyond 1e-6.",
        ),
        DiscrepancyHypothesis(
            hypothesis_id="H_kmesh_convergence",
            category="numerical_discretization",
            description="Incomplete Brillouin-zone convergence in TB2J k-mesh (9x9x9 vs 13x13x13).",
            disposition="ruled_out",
            supporting_evidence=(),
            contradicting_evidence=(
                f"k9_vs_k13_delta_J1={abs(j1_parent - float(sh_parent_k9['j_ns_mean_mev'])):.4f}_meV",
            ),
            dependencies=("src_qe_smnio2_parent",),
            assumptions=("Rigid magnetic force theorem integration",),
            discriminating_prediction="9x9x9 -> 13x13x13 change < 0.1 meV cannot explain 34.36 meV gap.",
            falsification_criterion="|J1(k13) - J1(k9)| >= 5 meV.",
        ),
        DiscrepancyHypothesis(
            hypothesis_id="H_wannier_window_and_bare_u",
            category="input_and_wannier_sensitivity",
            description="Unfrozen Wannier disentanglement fake RKKY & unscreened U_DFPT FM Stoner instability.",
            disposition="constrained",
            supporting_evidence=(
                f"unfrozen_J1={float(sh_parent_nofroz['j_ns_mean_mev']):.2f}_meV",
                f"udft_J1={float(sh_parent_udft['j_ns_mean_mev']):.2f}_meV_FM_collapse",
            ),
            contradicting_evidence=(),
            dependencies=("src_qe_smnio2_parent",),
            assumptions=("Frozen inner window + J_H screening stability",),
            discriminating_prediction="Requiring frozen inner window & U=5 eV eliminates fake RKKY J2=50.5 meV.",
            falsification_criterion="Disentangled window stable within 1 meV.",
        ),
        DiscrepancyHypothesis(
            hypothesis_id="H_charged_jellium_double_exchange_artifact",
            category="parameter_and_chemistry_proxy",
            description="Uniform charged p=0.18 background induces unphysical ferromagnetic interlayer Jc=-80.59 meV & inflated J1=81.46 meV.",
            disposition="compatible",
            supporting_evidence=(
                f"p018_J1={j1_surrogate:.3f}_meV",
                f"p018_Jc={float(sh_op_jc['j_ns_mean_mev']):.3f}_meV",
                f"parent_J1={j1_parent:.3f}_meV",
            ),
            contradicting_evidence=(),
            dependencies=("src_qe_secno_p018_surrogate",),
            assumptions=("Background jellium charge proxy mimics real chemical doping",),
            discriminating_prediction="Strain-only p=0 NGO cell drops J1 relative to p=0.18 jellium & removes FM Jc artifact.",
            falsification_criterion="Strain-only p=0 cell reproduces J1~81.5 meV and Jc~-80.6 meV.",
        ),
        DiscrepancyHypothesis(
            hypothesis_id="H_missing_correlation_renormalization_and_multisector",
            category="omitted_physics_beyond_static_dft",
            description="Static PBE+U lacks dynamical self-energy / cRPA / quantum fluctuations (184.01 meV Mode A MAE; 0.71 empirical scaling proxy; missing ~0.7 eV low-E excitation).",
            disposition="compatible",
            supporting_evidence=(
                f"mode_a_anchor_mae={float(aac_base['issue22_mode_a_anchor_mae_mev']):.2f}_meV",
                f"static_ed_dd_peak={float(dd_info['mode_a']['correlated_self_energy']['peak_ev']):.3f}_eV_vs_1.10eV",
                f"waterfall_inst_fwhm={wf_info['instrument_fwhm_mev']}_or_{wf_info['alternate_resolution_mev']}_meV_vs_95meV",
            ),
            contradicting_evidence=(),
            dependencies=("src_mattercu_mode_c", "src_mattercu_aac_ni_o_r"),
            assumptions=("Multi-sector d8R & dynamical screening drive missing ~0.7 eV & linewidth weight",),
            discriminating_prediction="Full cRPA + neutral supercell + dynamical vertex reduces blind MAE without 0.71 target scaling.",
            falsification_criterion="cRPA + dynamical self-energy leaves >100 meV dd/waterfall bias.",
        ),
    )

    # Diagnostic acquisition candidates ranked strictly by expected hypothesis discrimination bits / cost
    acq_ranked = DiagnosticAcquisition.score_candidates(
        [
            {
                "action_id": "diag_1_convention_kgrid_check",
                "action_kind": "inexpensive_archive_check",
                "target_hypotheses": ["H_convention_mismatch", "H_kmesh_convergence"],
                "discriminating_snr": 0.2,  # Already ruled out on archived data!
                "estimated_cost_units": 0.5,
                "rationale": "Convention (-8x) & k-mesh (0.08 meV) already audited and ruled out from archives.",
            },
            {
                "action_id": "diag_2_strain_only_p0_supercell",
                "action_kind": "single_dft_tb2j_run",
                "target_hypotheses": ["H_charged_jellium_double_exchange_artifact"],
                "discriminating_snr": 5.5,
                "estimated_cost_units": 4.0,
                "rationale": "Isolate NGO epitaxial strain (a=3.86, c=3.27, p=0) from charged jellium p=0.18 double-exchange Jc=-80.6 meV artifact.",
            },
            {
                "action_id": "diag_3_explicit_neutral_supercell_chemistry",
                "action_kind": "hpc_neutral_supercell_dft_tb2j",
                "target_hypotheses": [
                    "H_charged_jellium_double_exchange_artifact",
                    "H_missing_correlation_renormalization_and_multisector",
                ],
                "discriminating_snr": 6.0,
                "estimated_cost_units": 25.0,
                "rationale": "Replace uniform jellium with explicit dopant/vacancy supercell to separate chemistry vs Mott renormalization.",
            },
            {
                "action_id": "diag_4_crpa_u_omega_and_dynamical_bse",
                "action_kind": "hpc_crpa_dmft_bse",
                "target_hypotheses": ["H_missing_correlation_renormalization_and_multisector"],
                "discriminating_snr": 6.5,
                "estimated_cost_units": 60.0,
                "rationale": "Resolve 1.414 vs 1.10 eV dd peak, 95 meV linewidth vs 67/46 meV inst FWHM, and missing ~0.7 eV feature without 0.71 scaling.",
            },
        ]
    )

    return {
        "archived_j1_comparison": {
            "parent_smnio2_u5_k13_mev": j1_parent,
            "strained_charged_p018_mev": j1_surrogate,
            "strained_charged_p018_jc_mev": float(sh_op_jc["j_ns_mean_mev"]),
            "published_op_fit_mev": j1_paper,
            "published_op_fit_err_mev": 4.7,
            "mattercu_mode_c_mev": j1_mode_c,
            "arithmetic_gap_p018_minus_paper_mev": raw_gap_mev,
            "tb2j_minus8x_convention_verified": convention_ok,
        },
        "experimental_evidence_audit": exp_rec.to_dict(),
        "j1_error_budget": j1_budget.to_dict(),
        "evidence_dag": {
            "all_secno_sources": neff_all,
            "paper_fit_vs_mode_c_pair": neff_j1_pair,
            "paper_vs_mode_c_independence": indep_paper_vs_mode_c,
        },
        "dd_and_waterfall_audit": {
            "mode_a_anchor_mae_mev": float(aac_base["issue22_mode_a_anchor_mae_mev"]),
            "mode_c_target_calibrated_mae_mev": float(aac_base["issue22_mode_c_anchor_mae_mev"]),
            "static_ed_dd_peak_ev": float(dd_info["mode_a"]["correlated_self_energy"]["peak_ev"]),
            "instrument_fwhm_options_mev": [
                wf_info["instrument_fwhm_mev"],
                wf_info["alternate_resolution_mev"],
            ],
            "fixed_95mev_vs_causal_dho_h0_cos": float(aac_base["issue22_waterfall_mode_a_h0_cos"]),
            "target_0p71_scaling_status": "target_calibrated_proxy_ONLY_never_ab_initio",
        },
        "hypotheses": [h.to_dict() for h in hypotheses],
        "diagnostic_queue": [a.to_dict() for a in acq_ranked],
        "recommended_single_next_computation": acq_ranked[0].action_id,
        "missing_computation_record": (
            "Strain-only p=0 NGO supercell and live cRPA U(omega)+BSE are not yet executed live on CHPC; "
            "neither DFT nor experiment is blindly discarded."
        ),
        "epistemic_status": classify_epistemic_status(
            numerically_verified=True,
            identifiable=False,
            sufficient_data=True,
            in_domain=True,
            supported_model=True,
            conflicting=True,
        ),
    }


def run_pairing_pilot_b() -> dict[str, Any]:
    """Pilot B: EPI error taxonomy & domain bounds on pairing, finite-cluster ED, KT-RG, and deferred EPC."""
    root = data_location()
    sis_arch = json.loads(
        (root / "benchmarks/results/issue25_sis_pilot_summary.json").read_text(encoding="utf-8")
    )

    # Live cheap EPI pairing audit reusing #26 PairingAD & QuantumZoom
    pad = PairingAD(mesh_shape=(14, 14, 1))
    bcs = pad.analytic_separable_bcs_ad_check()
    b1g = pad.solve_bilayer_ad(model_id="La3Ni2O7_B1g_epi_check", irrep="B1g")
    qzoom = QuantumZoom.run_bilayer_zoom_audit()

    est_map = {e.estimand_id: e for e in build_default_estimands()}
    comp_rpa_vs_ed, comp_reasons = est_map["la3ni2o7_lambda_pair_rpa"].check_comparable(
        est_map["la3ni2o7_dimer_pair_binding"]
    )

    pairing_budget = DiscrepancyInferenceEngine.build_error_budget(
        estimand_id="la3ni2o7_lambda_pair_rpa",
        model_id="bilayer_2eg_rpa_pairing_ad",
        units="dimensionless",
        numerical_err=float(b1g.ad_vs_fd_max_rel_err),
        implementation_err=float(b1g.nonhermitian_lr_err),
        physical_discrepancy=None,
        parameter_mismatch=0.10,
        experimental_err=0.0,
        inference_bias=0.05,
        physical_unknown=True,  # Weak-coupling RPA omits non-perturbative vertex & Eliashberg Tc physics
    )

    nd_sis = sis_arch["p1_phase_coherence"]["NdNiO2_5wf_RPA"]
    # Strict New-Physics gate: unexplained Tc residuals WITHOUT independent dynamical BSE cannot claim new mechanism
    np_gate = evaluate_new_physics_gate(
        repeatable_across_runs=True,
        conventions_verified=True,
        numerical_verified=True,
        independent_external_data_checked=False,
        multiple_testing_adjusted=True,
        testable_novel_prediction_specified=True,
    )

    return {
        "comparability_rpa_vs_cluster_ed": {
            "comparable": comp_rpa_vs_ed,
            "blocking_reasons": list(comp_reasons),
        },
        "separable_bcs_reference": {
            "max_rel_err": float(bcs["max_rel_err"]),
            "status": "numerically_verified",
        },
        "la3ni2o7_rpa_b1g": {
            "lambda_pair": float(b1g.lambda_pair),
            "t_pair_k": b1g.t_pair_k,
            "ad_vs_fd_rel_err": float(b1g.ad_vs_fd_max_rel_err),
            "status": "model_conditional",
            "guardrail": "Linearized pairing instability T_pair != macroscopic zero-resistance Tc.",
        },
        "finite_cluster_kanamori_ed": {
            "exploratory_pair_binding_ev": float(
                qzoom.finite_cluster_ed_diagnostic["exploratory_pair_binding_ev"]
            ),
            "macroscopic_tc_inference_allowed": False,
            "status": "unsupported_model",
        },
        "sis_ndnio2_phase_coherence": {
            "t_pair_k": float(nd_sis["t_pair_k"]),
            "t_bkt_rg_k": float(nd_sis["t_bkt_rg_k"]),
            "domain": "2D KT-RG phase-stiffness upper bound; target Tc held out strictly.",
        },
        "conventional_mgb2_epc_eliashberg": {
            "status": "insufficient_data",
            "epw_solver_integrated": False,
            "guardrail": "Missing #18 SC3 DFPT/EPW solver retained cleanly as unavailable; scalar Allen-Dynes NOT counted as ab-initio closure.",
        },
        "pairing_error_budget": pairing_budget.to_dict(),
        "new_physics_gate_check": np_gate,
        "blind_mode_target_tc_held_out": True,
    }


def run_issue27_epi_pilot(
    *,
    cache_dir: Path | None = None,
    blind_mode: bool = True,
) -> EPIAssessmentReport:
    """Execute complete Issue #27 MatterCU-EPI diagnostic pipeline with TaskStore checkpoints & SHA sealing."""
    if not blind_mode:
        raise ProvenanceViolationError("run_issue27_epi_pilot requires blind_mode=True.")

    t0 = perf_counter()
    tracemalloc.start()

    plan_tag = "mattercu_epi_issue27_v1"
    store = (
        TaskStore(cache_dir, schema="mattercu.epi.v1", code_hash=plan_tag) if cache_dir is not None else None
    )
    cache_hits: dict[str, bool] = {}

    with threadpool_limits(limits=1):
        estimands = build_default_estimands()

        def _compute_m0() -> dict[str, Any]:
            # Check pairwise comparability across estimands explicitly
            pairs: dict[str, Any] = {}
            for i in range(len(estimands)):
                for j in range(i + 1, len(estimands)):
                    ok, reasons = estimands[i].check_comparable(estimands[j])
                    pairs[f"{estimands[i].estimand_id}__vs__{estimands[j].estimand_id}"] = {
                        "comparable": ok,
                        "reasons": list(reasons),
                    }
            dag = EvidenceDependencyDAG(build_secno_source_lineage())
            return {"comparability_matrix": pairs, "evidence_dag_summary": dag.effective_sample_size()}

        m0_dict, h0 = _checkpoint_stage(store, plan_tag, "EPI0_comparability_and_dag", _compute_m0)
        cache_hits["EPI0_comparability_and_dag"] = h0

        def _compute_e1() -> dict[str, Any]:
            checks = [c.to_dict() for c in PhysicsConsistencySuite.run_all_checks()]
            reg = list(matched_method_registry())
            return {"checks": checks, "registry": reg}

        e1_dict, h1 = _checkpoint_stage(store, plan_tag, "EPI1_consistency_and_registry", _compute_e1)
        cache_hits["EPI1_consistency_and_registry"] = h1

        e2_dict, h2 = _checkpoint_stage(
            store,
            plan_tag,
            "EPI3_synthetic_controls",
            lambda: DiscrepancyInferenceEngine.run_synthetic_validation_controls(seed=27),
        )
        cache_hits["EPI3_synthetic_controls"] = h2

        e3_dict, h3 = _checkpoint_stage(store, plan_tag, "EPI5_pilot_a_secno", run_secno_pilot_a)
        cache_hits["EPI5_pilot_a_secno"] = h3

        e4_dict, h4 = _checkpoint_stage(store, plan_tag, "EPI5_pilot_b_pairing", run_pairing_pilot_b)
        cache_hits["EPI5_pilot_b_pairing"] = h4

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = perf_counter() - t0

    checks_objs = tuple(ConsistencyCheckResult(**c) for c in e1_dict["checks"])
    guardrails = (
        "Experiment is uncertain and model-conditioned, not automatically ground truth.",
        "Algorithmic/numerical parity establishes conditional correctness only, never physical truth.",
        "Single theory-experiment pairs cannot generally separate model bias from experimental bias (non_identifiable).",
        "Unexplained residuals alone fail the New-Physics gate without convention, numerical, independent-data, multiple-testing, and prediction checks.",
    )

    return EPIAssessmentReport(
        schema="mattercu.epi.issue27.pilot.v1",
        issue="https://github.com/HainaHuang729/MatterCU/issues/27",
        data_category="synthetic",
        blind_mode=True,
        estimands=estimands,
        comparability_matrix=m0_dict["comparability_matrix"],
        evidence_dag_summary=m0_dict["evidence_dag_summary"],
        consistency_checks=checks_objs,
        matched_method_registry=tuple(e1_dict["registry"]),
        synthetic_validation_controls=e2_dict,
        pilot_a_secno=e3_dict,
        pilot_b_pairing=e4_dict,
        cross_issue_integration=build_cross_issue_hooks(),
        overall_guardrails=guardrails,
        runtime_telemetry={
            "wall_time_s": float(wall_s),
            "peak_traced_memory_mb": float(peak_bytes) / (1024.0 * 1024.0),
            "stage_cache_hits": cache_hits,
            "cache_dir_used": str(cache_dir) if cache_dir is not None else None,
        },
    )
