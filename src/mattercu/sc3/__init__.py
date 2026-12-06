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
    generate_sc3_slurm_manifest,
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
from mattercu.sc3.pilot import (
    audit_sc3_capabilities,
    render_sc3_journal_section,
    run_issue31_sc3_validation_pilot,
)
from mattercu.sc3.promotion import run_p1_unified_promotion_gates

__all__ = [
    "PromotionStatus",
    "SC3EPCBenchmarkRecord",
    "SC3MaterialBenchmarkSpec",
    "SC3MaterialGateRecord",
    "SC3StageCheck",
    "SC3ValidationReport",
    "SplitRole",
    "TcDefinition",
    "ValidationLevel",
    "allen_dynes_tc",
    "audit_sc3_capabilities",
    "compute_epc_moments",
    "compute_sc3_scientific_hash",
    "default_sc3_material_specs",
    "generate_sc3_slurm_manifest",
    "measure_dqmc_current_stiffness",
    "parse_epw_output",
    "parse_qe_a2f_dos",
    "parse_qe_lambda_dat",
    "parse_qe_matdyn_freq",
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
