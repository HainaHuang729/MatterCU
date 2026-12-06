"""MatterCU-EPI: Epistemic Physics Inference, discrepancy attribution, and evidence DAG (Issue #27)."""

from __future__ import annotations

from mattercu.epi.consistency import PhysicsConsistencySuite, matched_method_registry
from mattercu.epi.decisions import (
    DiagnosticAcquisition,
    build_cross_issue_hooks,
    classify_epistemic_status,
    evaluate_new_physics_gate,
)
from mattercu.epi.evidence_dag import EvidenceDependencyDAG
from mattercu.epi.inference import DiscrepancyInferenceEngine, benjamini_hochberg
from mattercu.epi.pilots import (
    build_default_estimands,
    build_secno_source_lineage,
    run_issue27_epi_pilot,
    run_pairing_pilot_b,
    run_secno_pilot_a,
)

__all__ = [
    "DiagnosticAcquisition",
    "DiscrepancyInferenceEngine",
    "EvidenceDependencyDAG",
    "PhysicsConsistencySuite",
    "benjamini_hochberg",
    "build_cross_issue_hooks",
    "build_default_estimands",
    "build_secno_source_lineage",
    "classify_epistemic_status",
    "evaluate_new_physics_gate",
    "matched_method_registry",
    "run_issue27_epi_pilot",
    "run_pairing_pilot_b",
    "run_secno_pilot_a",
]
