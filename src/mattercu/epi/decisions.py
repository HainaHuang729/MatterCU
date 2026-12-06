"""EPI4 DiagnosticAcquisition, status classification, New-Physics Gate & cross-issue hooks."""

from __future__ import annotations

import math
from typing import Any

from mattercu.contracts.epi import DiagnosticActionProposal, EpistemicStatus


class DiagnosticAcquisition:
    """Chooses next computation by expected hypothesis discrimination per unit cost (NEVER target-fitting)."""

    @staticmethod
    def score_candidates(candidates: list[dict[str, Any]]) -> tuple[DiagnosticActionProposal, ...]:
        """Rank candidate diagnostics strictly by expected discrimination bits / cost."""
        proposals: list[DiagnosticActionProposal] = []
        for c in candidates:
            # Expected discrimination across competing hypotheses from Shannon entropy reduction
            # Input: prior_probs p_h and per-hypothesis predicted distinguishability / SNR across outcomes
            snr = float(c["discriminating_snr"])
            cost = float(c["estimated_cost_units"])
            info_bits = 0.5 * math.log2(1.0 + max(snr, 0.0) ** 2)
            ipc = info_bits / max(cost, 1e-6)
            proposals.append(
                DiagnosticActionProposal(
                    action_id=str(c["action_id"]),
                    action_kind=str(c["action_kind"]),
                    target_hypotheses=tuple(str(h) for h in c["target_hypotheses"]),
                    expected_discrimination_bits=float(info_bits),
                    estimated_cost_units=cost,
                    info_per_cost=float(ipc),
                    prefers_inexpensive_check=bool(cost <= 5.0),
                    rationale=str(c["rationale"]),
                )
            )
        proposals.sort(key=lambda p: p.info_per_cost, reverse=True)
        return tuple(proposals)


def classify_epistemic_status(
    *,
    numerically_verified: bool,
    identifiable: bool,
    sufficient_data: bool,
    in_domain: bool,
    supported_model: bool,
    conflicting: bool = False,
    algorithm_defect: bool = False,
    experiment_bias: bool = False,
    all_models_rejected: bool = False,
    externally_supported: bool = False,
) -> EpistemicStatus:
    """Assign regime- and estimand-conditional EPI status without universal rankings."""
    if not supported_model:
        return "unsupported_model"
    if not in_domain:
        return "OOD"
    if algorithm_defect:
        return "algorithm_defect_suspected"
    if all_models_rejected:
        return "none_of_tested_models"
    if experiment_bias:
        return "experiment_bias_suspected"
    if not sufficient_data:
        return "insufficient_data"
    if not identifiable:
        return "non_identifiable"
    if conflicting:
        return "conflicting_evidence"
    if externally_supported and numerically_verified:
        return "externally_supported"
    if numerically_verified:
        return "model_conditional"
    return "insufficient_data"


def evaluate_new_physics_gate(
    *,
    repeatable_across_runs: bool,
    conventions_verified: bool,
    numerical_verified: bool,
    independent_external_data_checked: bool,
    multiple_testing_adjusted: bool,
    testable_novel_prediction_specified: bool,
) -> dict[str, Any]:
    """Enforce strict conjunctive gate against declaring unexplained residuals as 'new physics'."""
    checks = {
        "repeatable_across_runs": bool(repeatable_across_runs),
        "conventions_verified": bool(conventions_verified),
        "numerical_verified": bool(numerical_verified),
        "independent_external_data_checked": bool(independent_external_data_checked),
        "multiple_testing_adjusted": bool(multiple_testing_adjusted),
        "testable_novel_prediction_specified": bool(testable_novel_prediction_specified),
    }
    passed = all(checks.values())
    missing = [k for k, v in checks.items() if not v]
    return {
        "new_physics_candidate_accepted": passed,
        "checks": checks,
        "blocking_reasons": missing,
        "epistemic_rule": (
            "Unexplained residual alone is NOT new-physics discovery; requires surviving conventions, "
            "numerical verification, independent data, multiple-testing adjustment, and a testable prediction."
        ),
    }


def build_cross_issue_hooks() -> dict[str, dict[str, Any]]:
    """Explicit machine-readable EPI integration interfaces across Issues #18, #23, #24, #25 & #26."""
    return {
        "issue26_active_discovery": {
            "module": "mattercu.cu_transfer.active_discovery.ActiveMatterDiscovery",
            "epi_role": "Supplies DiagnosticAcquisition bits/cost discrimination score alongside OOD & ESS guards.",
        },
        "issue23_aac": {
            "module": "mattercu.aac.AdaptivePhysicsConvergence",
            "epi_role": "Separates L0-L6 numerical convergence from physical model completeness (model_incomplete status).",
        },
        "issue24_mpf": {
            "module": "mattercu.mpf.analyze_identifiability",
            "epi_role": "Supplies shared-parent EvidenceDependencyDAG N_eff & Fisher rank sufficiency gates.",
        },
        "issue25_sis": {
            "module": "mattercu.sis.InvariantDiscovery",
            "epi_role": "Enforces null/falsification controls, Ward consistency & non-universal Tc guardrails.",
        },
        "issue18_sc4": {
            "module": "mattercu.sc",
            "epi_role": "Blocks Tc leakage, tracks experimental Tc definition heterogeneity & marks EPC deferred until #18 SC3.",
        },
    }
