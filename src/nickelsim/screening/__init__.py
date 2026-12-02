"""Module H: High-Throughput Materials Screening & Candidate Generation."""

from __future__ import annotations

from nickelsim.screening.candidates import CandidateGenerator, CandidateMaterial
from nickelsim.screening.pipeline import (
    CandidateEvaluation,
    MaterialsScreener,
    ScreeningCriteria,
    ScreeningResult,
    pareto_non_dominated_ranks,
)

__all__ = [
    "CandidateMaterial",
    "CandidateGenerator",
    "ScreeningCriteria",
    "CandidateEvaluation",
    "ScreeningResult",
    "MaterialsScreener",
    "pareto_non_dominated_ranks",
]
