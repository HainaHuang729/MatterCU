"""Issue #31 predictive superconductivity closed-loop validation (`SC3 P0-A, P0-B & P1`)."""

from __future__ import annotations

from mattercu.contracts.sc3 import (
    PromotionStatus,
    SC3EPCBenchmarkRecord,
    SC3MaterialBenchmarkSpec,
    SC3MaterialGateRecord,
    SC3StageCheck,
    SC3ValidationReport,
    SplitRole,
    TcDefinition,
    ValidationLevel,
    compute_sc3_scientific_hash,
)
from mattercu.sc3.conventional import (
    default_sc3_material_specs,
    evaluate_conventional_epc_predictions,
    generate_sc3_slurm_manifest,
    predict_conventional_epc_blind,
    run_p0a_conventional_benchmarks,
)
from mattercu.sc3.eliashberg import (
    allen_dynes_tc,
    compute_epc_moments,
    parse_epw_output,
    parse_qe_a2f_dos,
    parse_qe_lambda_dat,
    parse_qe_matdyn_freq,
    solve_isotropic_eliashberg,
    solve_isotropic_eliashberg_gap,
    solve_two_band_anisotropic_eliashberg,
    verify_eliashberg_numerics,
)
from mattercu.sc3.manybody import (
    measure_dqmc_current_stiffness,
    run_dqmc_stiffness_and_fss_benchmark,
    run_pairing_coherence_domain_audit,
    run_track_b_dynamical_screening_bse,
)
from mattercu.sc3.mismatch_calibration import (
    SC3MismatchRiskAssessment,
    SC3PhysicalRiskThresholds,
    assess_sc3_mismatch_risk,
    classify_sc3_physical_mismatch_flags,
    evaluate_sc3_lofo_calibration,
    extract_sc3_physical_descriptors,
)
from mattercu.sc3.pilot import (
    audit_sc3_capabilities,
    render_sc3_journal_section,
    run_issue31_sc3_validation_pilot,
)
from mattercu.sc3.promotion import (
    compute_pareto_ranks,
    evaluate_promotion_gate,
    run_p1_unified_promotion_gates,
)

__all__ = [
    "PromotionStatus",
    "SC3EPCBenchmarkRecord",
    "SC3MaterialBenchmarkSpec",
    "SC3MaterialGateRecord",
    "SC3MismatchRiskAssessment",
    "SC3PhysicalRiskThresholds",
    "SC3StageCheck",
    "SC3ValidationReport",
    "SplitRole",
    "TcDefinition",
    "ValidationLevel",
    "allen_dynes_tc",
    "assess_sc3_mismatch_risk",
    "audit_sc3_capabilities",
    "classify_sc3_physical_mismatch_flags",
    "compute_epc_moments",
    "compute_pareto_ranks",
    "compute_sc3_scientific_hash",
    "default_sc3_material_specs",
    "evaluate_conventional_epc_predictions",
    "evaluate_promotion_gate",
    "evaluate_sc3_lofo_calibration",
    "extract_sc3_physical_descriptors",
    "generate_sc3_slurm_manifest",
    "measure_dqmc_current_stiffness",
    "parse_epw_output",
    "parse_qe_a2f_dos",
    "parse_qe_lambda_dat",
    "parse_qe_matdyn_freq",
    "predict_conventional_epc_blind",
    "render_sc3_journal_section",
    "run_dqmc_stiffness_and_fss_benchmark",
    "run_issue31_sc3_validation_pilot",
    "run_p0a_conventional_benchmarks",
    "run_p1_unified_promotion_gates",
    "run_pairing_coherence_domain_audit",
    "run_track_b_dynamical_screening_bse",
    "solve_isotropic_eliashberg",
    "solve_isotropic_eliashberg_gap",
    "solve_two_band_anisotropic_eliashberg",
    "verify_eliashberg_numerics",
]
