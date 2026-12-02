"""Unified CU-Suite-inspired platform layer: contracts, plugin registry, doctor, and multi-observable engines."""

from nickelsim.platform.contracts import (
    EvaluationClass,
    ExperimentSpec,
    HamiltonianSpec,
    MaterialState,
    ModelFamilyKind,
    ObservableResult,
    ProvenanceRecord,
    TechniqueKind,
)
from nickelsim.platform.observables import (
    INSSpectrumModel,
    RamanSpectrumModel,
    XPSSpectrumModel,
    run_cross_observable_blind_prediction,
)
from nickelsim.platform.registry import (
    PluginCategory,
    PluginEntry,
    PluginRegistry,
    default_registry,
    format_doctor_report,
    run_platform_doctor,
)

__all__ = [
    "EvaluationClass",
    "TechniqueKind",
    "ModelFamilyKind",
    "ProvenanceRecord",
    "MaterialState",
    "HamiltonianSpec",
    "ExperimentSpec",
    "ObservableResult",
    "PluginCategory",
    "PluginEntry",
    "PluginRegistry",
    "default_registry",
    "run_platform_doctor",
    "format_doctor_report",
    "XPSSpectrumModel",
    "RamanSpectrumModel",
    "INSSpectrumModel",
    "run_cross_observable_blind_prediction",
]
