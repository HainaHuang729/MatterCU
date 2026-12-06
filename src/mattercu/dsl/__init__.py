"""MatterCU Digital Superconductor Lab (Issue #29, DSL0-DSL5)."""

from __future__ import annotations

from mattercu.contracts.dsl import (
    DSLExperimentSpec,
    DSLPilotReport,
    DSLStageSummary,
    DSLValidationCheck,
    compute_dsl_scientific_hash,
)
from mattercu.dsl.audit import audit_dsl_capabilities, default_dsl_pilot_spec, load_dsl_spec
from mattercu.dsl.autonomous import run_dsl5_autonomous_experiments
from mattercu.dsl.bcs import solve_bcs_benchmark
from mattercu.dsl.coherence import compute_ed_twist_and_kubo_stiffness, run_dsl2_coherence_experiments
from mattercu.dsl.electromagnetic import (
    run_dsl3_electromagnetic_experiments,
    solve_1d_london_slab,
    solve_1d_ring_flux_quantization,
    solve_2d_gl_vortex,
)
from mattercu.dsl.hubbard_lab import (
    ExactFermionCluster,
    independent_jw_hubbard_ground_energy,
    run_dsl1_hubbard_experiments,
)
from mattercu.dsl.pilot import render_dsl_journal_section, run_issue29_dsl_pilot
from mattercu.dsl.transport import (
    compute_gl_depairing_current_diagnostic,
    compute_kubo_optical_conductivity,
    run_dsl4_transport_experiments,
    run_realtime_tdgl_quench_and_current,
)

__all__ = [
    "DSLExperimentSpec",
    "DSLPilotReport",
    "DSLStageSummary",
    "DSLValidationCheck",
    "ExactFermionCluster",
    "audit_dsl_capabilities",
    "compute_dsl_scientific_hash",
    "compute_ed_twist_and_kubo_stiffness",
    "compute_gl_depairing_current_diagnostic",
    "compute_kubo_optical_conductivity",
    "default_dsl_pilot_spec",
    "independent_jw_hubbard_ground_energy",
    "load_dsl_spec",
    "render_dsl_journal_section",
    "run_dsl1_hubbard_experiments",
    "run_dsl2_coherence_experiments",
    "run_dsl3_electromagnetic_experiments",
    "run_dsl4_transport_experiments",
    "run_dsl5_autonomous_experiments",
    "run_issue29_dsl_pilot",
    "run_realtime_tdgl_quench_and_current",
    "solve_1d_london_slab",
    "solve_1d_ring_flux_quantization",
    "solve_2d_gl_vortex",
    "solve_bcs_benchmark",
]
