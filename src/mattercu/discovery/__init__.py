"""Layer 5 — Phase diagrams, high-throughput screening, inverse design, and beamtime optimization."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    **{
        name: ("mattercu.contracts.discovery", name)
        for name in (
            "EnsembleMemberSpec",
            "StabilityAssessment",
            "PressurePhasePolicy",
            "GroupedSplitSpec",
            "OODFallbackRecord",
            "IdentifiabilityDiagnostics",
            "ParetoRecommendationBundle",
            "DiscoveryJobManifest",
        )
    },
    **{
        name: ("mattercu.discovery.cross_material", name)
        for name in (
            "MaterialFamilyRecord",
            "GroupedHoldoutResult",
            "build_reference_material_batch",
            "evaluate_native_observables",
            "evaluate_grouped_holdout",
        )
    },
    **{
        name: ("mattercu.discovery.inverse_design", name)
        for name in (
            "compute_identifiability_diagnostics",
            "ConstrainedInverseDesigner",
            "ActiveDiscoveryLoop",
        )
    },
    **{
        name: ("mattercu.discovery.workflows", name)
        for name in ("build_discovery_job_manifest", "run_discovery_fixture")
    },
    **{
        name: ("mattercu.discovery.ensembles", name)
        for name in (
            "EnsembleMember",
            "build_defect_supercell_ensemble",
            "build_pressure_polymorph_ensemble",
            "build_nonideal_crystal_ensemble",
            "generate_qe_relax_bundle",
        )
    },
    **{
        name: ("mattercu.discovery.stability", name)
        for name in (
            "evaluate_defect_formation_energy",
            "evaluate_pressure_enthalpy_and_magnetic_order",
            "assess_phonon_stability",
            "assess_archived_s2_phonons",
        )
    },
    "PhaseBoundaryPoint": ("mattercu.phase", "PhaseBoundaryPoint"),
    "PhaseDiagramEngine": ("mattercu.phase", "PhaseDiagramEngine"),
    "PhaseDiagramResult": ("mattercu.phase", "PhaseDiagramResult"),
    "CandidateEvaluation": ("mattercu.screening", "CandidateEvaluation"),
    "CandidateGenerator": ("mattercu.screening", "CandidateGenerator"),
    "CandidateMaterial": ("mattercu.screening", "CandidateMaterial"),
    "MaterialsScreener": ("mattercu.screening", "MaterialsScreener"),
    "ScreeningCriteria": ("mattercu.screening", "ScreeningCriteria"),
    "ScreeningResult": ("mattercu.screening", "ScreeningResult"),
    "pareto_non_dominated_ranks": ("mattercu.screening", "pareto_non_dominated_ranks"),
    "BeamtimeOptimizationResult": ("mattercu.platform.materials_discovery", "BeamtimeOptimizationResult"),
    "ChannelStepReport": ("mattercu.platform.materials_discovery", "ChannelStepReport"),
    "CrossMaterialBenchmarkEntry": ("mattercu.platform.materials_discovery", "CrossMaterialBenchmarkEntry"),
    "CrossMaterialReport": ("mattercu.platform.materials_discovery", "CrossMaterialReport"),
    "ExperimentalChannelSpec": ("mattercu.platform.materials_discovery", "ExperimentalChannelSpec"),
    "ExtrapolationDiagnostic": ("mattercu.platform.materials_discovery", "ExtrapolationDiagnostic"),
    "InverseDesignCandidate": ("mattercu.platform.materials_discovery", "InverseDesignCandidate"),
    "InverseDesignResult": ("mattercu.platform.materials_discovery", "InverseDesignResult"),
    "InverseDesignTarget": ("mattercu.platform.materials_discovery", "InverseDesignTarget"),
    "OODExperimentTrigger": ("mattercu.platform.materials_discovery", "OODExperimentTrigger"),
    "optimize_experimental_beamtime": (
        "mattercu.platform.materials_discovery",
        "optimize_experimental_beamtime",
    ),
    "run_cross_material_extrapolation": (
        "mattercu.platform.materials_discovery",
        "run_cross_material_extrapolation",
    ),
    "run_inverse_materials_design": ("mattercu.platform.materials_discovery", "run_inverse_materials_design"),
}

__all__ = list(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_path, attr = _LAZY_MAP[name]
        val = getattr(importlib.import_module(mod_path), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
