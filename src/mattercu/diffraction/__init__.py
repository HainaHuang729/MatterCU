"""Powder X-ray diffraction. Install the diffraction extra for CIF and X-ray support."""

from .forward import Reflection, powder_reflections
from .indexing import (
    CellCandidate,
    DetectedPeak,
    MetricLine,
    PeakMatch,
    PeakMatchResult,
    compare_cells,
    detect_peaks,
    index_peaks,
    match_peaks,
)
from .phase_analysis import PhaseEstimate, PhaseMixtureFit, fit_phase_mixture
from .profile import PowderPattern, simulate_pattern
from .refinement import FitStage, ProfileFit, fit_profile
from .rietveld import refine_rietveld
from .structure import PowderStructure
from .uncertainty import CellEstimate, compare_xrd_constraints

__all__ = [
    "CellCandidate",
    "CellEstimate",
    "DetectedPeak",
    "FitStage",
    "MetricLine",
    "PeakMatch",
    "PeakMatchResult",
    "PhaseEstimate",
    "PhaseMixtureFit",
    "PowderPattern",
    "PowderStructure",
    "ProfileFit",
    "Reflection",
    "compare_cells",
    "compare_xrd_constraints",
    "detect_peaks",
    "fit_phase_mixture",
    "fit_profile",
    "index_peaks",
    "match_peaks",
    "powder_reflections",
    "refine_rietveld",
    "simulate_pattern",
]
