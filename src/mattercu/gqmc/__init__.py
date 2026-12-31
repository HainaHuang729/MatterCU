"""MatterCU Gravity-inspired Quantum Monte Carlo (Issue #30, GQ0-GQ6)."""

from __future__ import annotations

from mattercu.contracts.gqmc import (
    GQMCPilotReport,
    GQMCStageCheck,
    QMCBackendSpec,
    QMCChainResult,
    QMCObservableEstimate,
    compute_gqmc_scientific_hash,
)
from mattercu.gqmc.adaptive_rules import (
    DQMCAdaptivePolicy,
    DQMCJobFeatures,
    DQMCRecommendation,
    build_adaptive_dqmc_solver,
    compute_safe_n_wrap,
    default_dqmc_adaptive_policy,
    recommend_dqmc_numerical_params,
    verify_dqmc_rng_locked_parity,
)
from mattercu.gqmc.audit import audit_gqmc_capabilities, default_gqmc_pilot_spec
from mattercu.gqmc.dqmc import HubbardDQMCSolver, exact_grand_canonical_ed_reference
from mattercu.gqmc.hmc import ContinuousHubbardHMC
from mattercu.gqmc.kernels import run_gq3_long_range_kernel_benchmark, run_gq4_low_rank_green_audit
from mattercu.gqmc.pilot import render_gqmc_journal_section, run_issue30_gqmc_pilot
from mattercu.gqmc.stabilization import (
    build_2d_hubbard_kinetic,
    compute_exact_free_fermion_green,
    compute_exact_free_fermion_unequal_green,
    stable_green_and_logdet,
    stable_green_from_single_udt,
    stable_unequal_time_green,
    udt_decompose,
    udt_multiply_left,
)

__all__ = [
    "ContinuousHubbardHMC",
    "DQMCAdaptivePolicy",
    "DQMCJobFeatures",
    "DQMCRecommendation",
    "GQMCPilotReport",
    "GQMCStageCheck",
    "HubbardDQMCSolver",
    "QMCBackendSpec",
    "QMCChainResult",
    "QMCObservableEstimate",
    "audit_gqmc_capabilities",
    "build_2d_hubbard_kinetic",
    "build_adaptive_dqmc_solver",
    "compute_exact_free_fermion_green",
    "compute_exact_free_fermion_unequal_green",
    "compute_gqmc_scientific_hash",
    "compute_safe_n_wrap",
    "default_dqmc_adaptive_policy",
    "default_gqmc_pilot_spec",
    "exact_grand_canonical_ed_reference",
    "recommend_dqmc_numerical_params",
    "render_gqmc_journal_section",
    "run_gq3_long_range_kernel_benchmark",
    "run_gq4_low_rank_green_audit",
    "run_issue30_gqmc_pilot",
    "stable_green_and_logdet",
    "stable_green_from_single_udt",
    "stable_unequal_time_green",
    "udt_decompose",
    "udt_multiply_left",
    "verify_dqmc_rng_locked_parity",
]
