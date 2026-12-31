"""Module H: High-Throughput Materials Screening & Candidate Generation."""

from __future__ import annotations

from mattercu.screening.candidates import CandidateGenerator, CandidateMaterial
from mattercu.screening.heuristic_prescreen import (
    CrossMaterialPrescreener,
    evaluate_lomo_prescreening,
    evaluate_multifidelity_screening_pareto,
    evaluate_s8_cross_material_lofo,
    fit_cross_material_prescreener,
)
from mattercu.screening.pipeline import (
    CandidateEvaluation,
    MaterialsScreener,
    ScreeningCriteria,
    ScreeningResult,
    pareto_non_dominated_ranks,
)

__all__ = [
    "CandidateMaterial",
    "CandidateGenerator",
    "CrossMaterialPrescreener",
    "ScreeningCriteria",
    "CandidateEvaluation",
    "ScreeningResult",
    "MaterialsScreener",
    "evaluate_lomo_prescreening",
    "evaluate_multifidelity_screening_pareto",
    "evaluate_s8_cross_material_lofo",
    "fit_cross_material_prescreener",
    "pareto_non_dominated_ranks",
]
