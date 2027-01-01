"""Powder X-ray diffraction. Install the diffraction extra for CIF and X-ray support."""

from .bragg_brentano import fit_bragg_brentano
from .calibration import (
    CalibratedCell,
    CalibratedComposition,
    CubicScaleCalibration,
    PhaseResponseCalibration,
)
from .cubic import (
    CubicFit,
    CubicLine,
    CubicScaleTransfer,
    WavelengthMatch,
    check_cubic_scale,
    group_wavelength_peaks,
    refine_cubic,
)
from .film import FilmReflection, fit_film_reflection
from .forward import Reflection, powder_reflections
from .heuristic_init import (
    PhaseCandidateScore,
    PhasePrescreenResult,
    XRDHeuristicModels,
    XRDInitialParams,
    default_xrd_heuristic_models,
    estimate_xrd_initial_params,
    prescreen_phase_candidates,
)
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
from .peaks import (
    BroadeningPeak,
    BroadeningResult,
    FittedPeak,
    PeakDeconvolutionResult,
    analyze_broadening,
    fit_peaks,
)
from .phase_analysis import PhaseEstimate, PhaseMixtureFit, fit_phase_mixture
from .profile import PowderPattern, simulate_pattern
from .refinement import FitStage, ProfileFit, fit_profile
from .rietveld import refine_rietveld
from .structure import PowderStructure
from .uncertainty import CellEstimate, compare_xrd_constraints

__all__ = [
    "BroadeningPeak",
    "BroadeningResult",
    "CalibratedCell",
    "CalibratedComposition",
    "CellCandidate",
    "CellEstimate",
    "CubicFit",
    "CubicLine",
    "CubicScaleCalibration",
    "CubicScaleTransfer",
    "DetectedPeak",
    "FilmReflection",
    "FitStage",
    "FittedPeak",
    "MetricLine",
    "PeakDeconvolutionResult",
    "PeakMatch",
    "PeakMatchResult",
    "PhaseCandidateScore",
    "PhaseEstimate",
    "PhaseMixtureFit",
    "PhasePrescreenResult",
    "PhaseResponseCalibration",
    "PowderPattern",
    "PowderStructure",
    "ProfileFit",
    "Reflection",
    "WavelengthMatch",
    "XRDHeuristicModels",
    "XRDInitialParams",
    "analyze_broadening",
    "check_cubic_scale",
    "compare_cells",
    "compare_xrd_constraints",
    "default_xrd_heuristic_models",
    "detect_peaks",
    "estimate_xrd_initial_params",
    "fit_bragg_brentano",
    "fit_film_reflection",
    "fit_peaks",
    "fit_phase_mixture",
    "fit_profile",
    "group_wavelength_peaks",
    "index_peaks",
    "match_peaks",
    "powder_reflections",
    "prescreen_phase_candidates",
    "refine_cubic",
    "refine_rietveld",
    "simulate_pattern",
]
