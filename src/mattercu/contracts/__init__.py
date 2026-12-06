"""Layer 0 — Unified data contracts, configuration validation, provenance, and geometry."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    **{
        name: ("mattercu.contracts.aac", name)
        for name in (
            "AACExitStatus",
            "AACMode",
            "AACPlanSpec",
            "AACRunReport",
            "AxisKind",
            "COMPUTED_OPTIMIZATION_CATEGORIES",
            "ComputedOptimizationRecord",
            "ConvergenceDimensionSpec",
            "ConvergenceStatusBreakdown",
            "ConvergenceStepRecord",
            "ConvergenceToleranceSpec",
            "CostBudgetSpec",
            "FidelityLevel",
            "FrozenAACModelSnapshot",
            "VALID_AAC_EXIT_STATUSES",
            "VALID_AAC_MODES",
            "VALID_FIDELITY_LEVELS",
        )
    },
    **{
        name: ("mattercu.contracts.mpf", name)
        for name in (
            "ObservationLineageRecord",
            "SpecimenConditionSpec",
            "InputTierSpec",
            "NestedPhysicsLevelSpec",
            "IdentifiabilityReport",
            "CrossExperimentTransferResult",
            "MPFParetoPoint",
            "MPFStudyReport",
        )
    },
    **{
        name: ("mattercu.contracts.sc", name)
        for name in (
            "TcMeasurement",
            "DatasetSourceManifest",
            "MaterialConditionRecord",
            "FrozenSplitProtocol",
            "DatabaseAuditEntry",
            "DescriptorSpec",
            "FeatureRecord",
            "BenchmarkComparisonRecord",
            "FingerprintBatchResult",
        )
    },
    **{
        name: ("mattercu.contracts.discovery", name)
        for name in (
            "DefectSpec",
            "ChemicalPotentialBounds",
            "EnsembleMemberSpec",
            "PressurePhasePolicy",
            "StabilityAssessment",
            "GroupedSplitSpec",
            "OODFallbackRecord",
            "IdentifiabilityDiagnostics",
            "ParetoRecommendationBundle",
            "DiscoveryJobManifest",
        )
    },
    **{
        name: ("mattercu.contracts.correlated", name)
        for name in (
            "FrequencyGrid",
            "OrbitalBasisConvention",
            "HighFrequencyMoments",
            "GreensFunctionContract",
            "DoubleCountingSpec",
            "DynamicalInteractionSpec",
            "DMFTConfig",
            "DMFTConvergenceDiagnostics",
            "AnalyticContinuationReport",
            "ARPESConfig",
            "ARPESResult",
            "TwoParticleRIXSBoundary",
            "GWBSEBoundarySpec",
        )
    },
    "ScanCondition": ("mattercu.contracts.rixs_channels", "ScanCondition"),
    "SpectralBlock": ("mattercu.contracts.rixs_channels", "SpectralBlock"),
    "PhononCouplingData": ("mattercu.contracts.rixs_channels", "PhononCouplingData"),
    "ChannelSource": ("mattercu.contracts.rixs_channels", "ChannelSource"),
    "MissingMicroscopicParameterError": (
        "mattercu.contracts.rixs_channels",
        "MissingMicroscopicParameterError",
    ),
    # Geometry
    "HBAR_C_EV_ANG": ("mattercu.contracts.geometry", "HBAR_C_EV_ANG"),
    "RIXSGeometry": ("mattercu.contracts.geometry", "RIXSGeometry"),
    # Prediction configs
    "AB_INITIO_ALLOWED_ORIGINS": ("mattercu.contracts.prediction_config", "AB_INITIO_ALLOWED_ORIGINS"),
    "LITERATURE_ORIGINS": ("mattercu.contracts.prediction_config", "LITERATURE_ORIGINS"),
    "SAMPLE_ORIGINS": ("mattercu.contracts.prediction_config", "SAMPLE_ORIGINS"),
    "VALID_PARAMETER_ORIGINS": ("mattercu.contracts.prediction_config", "VALID_PARAMETER_ORIGINS"),
    "VALID_PREDICTION_MODES": ("mattercu.contracts.prediction_config", "VALID_PREDICTION_MODES"),
    "ChannelConfig": ("mattercu.contracts.prediction_config", "ChannelConfig"),
    "GeometryConfig": ("mattercu.contracts.prediction_config", "GeometryConfig"),
    "InstrumentConfig": ("mattercu.contracts.prediction_config", "InstrumentConfig"),
    "LiteratureConstraintConfig": ("mattercu.contracts.prediction_config", "LiteratureConstraintConfig"),
    "ParameterOrigin": ("mattercu.contracts.prediction_config", "ParameterOrigin"),
    "ParameterSpec": ("mattercu.contracts.prediction_config", "ParameterSpec"),
    "PredictionConfig": ("mattercu.contracts.prediction_config", "PredictionConfig"),
    "PredictionMode": ("mattercu.contracts.prediction_config", "PredictionMode"),
    "ProvenanceViolationError": ("mattercu.contracts.prediction_config", "ProvenanceViolationError"),
    "SampleObservationConfig": ("mattercu.contracts.prediction_config", "SampleObservationConfig"),
    "UncertaintyConfig": ("mattercu.contracts.prediction_config", "UncertaintyConfig"),
    "validate_prediction_config": ("mattercu.contracts.prediction_config", "validate_prediction_config"),
    # Platform records
    "ValidatedModelRecord": ("mattercu.contracts.records", "ValidatedModelRecord"),
    "OutOfDistributionError": ("mattercu.contracts.records", "OutOfDistributionError"),
    "EvaluationClass": ("mattercu.contracts.records", "EvaluationClass"),
    "ExperimentSpec": ("mattercu.contracts.records", "ExperimentSpec"),
    "HamiltonianSpec": ("mattercu.contracts.records", "HamiltonianSpec"),
    "MaterialState": ("mattercu.contracts.records", "MaterialState"),
    "ModelFamilyKind": ("mattercu.contracts.records", "ModelFamilyKind"),
    "ObservableResult": ("mattercu.contracts.records", "ObservableResult"),
    "ProvenanceRecord": ("mattercu.contracts.records", "ProvenanceRecord"),
    "TechniqueKind": ("mattercu.contracts.records", "TechniqueKind"),
    # Tensor schemas
    "SCHEMA_VERSION": ("mattercu.contracts.schemas", "SCHEMA_VERSION"),
    "CollectiveResponseTensor": ("mattercu.contracts.schemas", "CollectiveResponseTensor"),
    "LocalBasisSpec": ("mattercu.contracts.schemas", "LocalBasisSpec"),
    "RIXSSpectrum": ("mattercu.contracts.schemas", "RIXSSpectrum"),
    "ScatteringAmplitudeTensor": ("mattercu.contracts.schemas", "ScatteringAmplitudeTensor"),
    "UnsupportedOperatorChannelError": ("mattercu.contracts.schemas", "UnsupportedOperatorChannelError"),
    "validate_parameter_source": ("mattercu.contracts.schemas", "validate_parameter_source"),
    # Unified quantum solver contracts
    "FockExecutionConfig": ("mattercu.contracts.quantum_solver", "FockExecutionConfig"),
    "SolverResourcePlan": ("mattercu.contracts.quantum_solver", "SolverResourcePlan"),
    "SolverProfileReport": ("mattercu.contracts.quantum_solver", "SolverProfileReport"),
    "ProfiledQuantumSolver": ("mattercu.contracts.quantum_solver", "ProfiledQuantumSolver"),
    "ResidentKrylovWorkspace": ("mattercu.contracts.quantum_solver", "ResidentKrylovWorkspace"),
    "VALID_QUANTUM_BACKENDS": ("mattercu.contracts.quantum_solver", "VALID_QUANTUM_BACKENDS"),
    "MemoryBudgetExceededError": ("mattercu.contracts.quantum_solver", "MemoryBudgetExceededError"),
    "SolverMemoryBudget": ("mattercu.contracts.quantum_solver", "SolverMemoryBudget"),
    "SolverDiagnostics": ("mattercu.contracts.quantum_solver", "SolverDiagnostics"),
    "QuantumSolverProtocol": ("mattercu.contracts.quantum_solver", "QuantumSolverProtocol"),
    **{
        name: ("mattercu.contracts.sis", name)
        for name in (
            "AnisotropyMode",
            "CoherenceLengthReport",
            "CrystalSymmetryReport",
            "DimensionVector",
            "EquivalenceClassReport",
            "HypothesisStatus",
            "InvariantDiscoveryReport",
            "PairingChannelResult",
            "PairingChannelStatus",
            "PairingHamiltonianContract",
            "PhaseCoherenceReport",
            "PhaseCoherenceStatus",
            "ProjectorAuditRecord",
            "SISPlanSpec",
            "SISRunReport",
            "ScalingEvalStatus",
            "ScalingEvaluationRecord",
            "ScalingHypothesisSpec",
        )
    },
    **{
        name: ("mattercu.contracts.cu_transfer", name)
        for name in (
            "AcquisitionDecisionRecord",
            "CUTransferPilotReport",
            "FidelityErrorBudget",
            "FreeKnotVerdict",
            "FreeKnotVertexReport",
            "PairingADReport",
            "PairingADStatus",
            "QuantumZoomReport",
            "ResearchCycleReport",
            "ResearchStopReason",
            "ReuseMode",
            "SourceTransferAuditEntry",
        )
    },
    **{
        name: ("mattercu.contracts.epi", name)
        for name in (
            "ConsistencyCheckResult",
            "DiagnosticActionProposal",
            "DiscrepancyDisposition",
            "DiscrepancyHypothesis",
            "EPIAssessmentReport",
            "EpistemicStatus",
            "ErrorBudgetRecord",
            "ErrorClass",
            "ErrorComponent",
            "EstimandSpec",
            "EvaluationRole",
            "ExperimentalEvidenceRecord",
            "MeasurementOrigin",
            "SourceLineageRecord",
            "UncertaintyKind",
        )
    },
    **{
        name: ("mattercu.contracts.research", name)
        for name in (
            "CandidateRecord",
            "ConstraintRecord",
            "DecisionKind",
            "EffectClass",
            "EvidenceRecord",
            "HypothesisStatus",
            "ParetoStatus",
            "ResearchDecision",
            "ResearchHypothesis",
            "SCResearchCycleReport",
            "StabilityClass",
        )
    },
    **{
        name: ("mattercu.contracts.dsl", name)
        for name in (
            "DSLExperimentSpec",
            "DSLPilotReport",
            "DSLStageSummary",
            "DSLValidationCheck",
            "EnsembleMode",
            "EquilibriumRegime",
            "EvidenceTier",
            "ObservableClaimLevel",
            "StageVerificationStatus",
            "compute_dsl_scientific_hash",
        )
    },
    **{
        name: ("mattercu.contracts.gqmc", name)
        for name in (
            "GQMCPilotReport",
            "GQMCStageCheck",
            "QMCBackendSpec",
            "QMCChainResult",
            "QMCObservableEstimate",
            "QMCStatus",
            "SignRegime",
            "UpdateStrategy",
            "compute_gqmc_scientific_hash",
        )
    },
    **{
        name: ("mattercu.contracts.sc3", name)
        for name in (
            "PromotionStatus",
            "SC3EPCBenchmarkRecord",
            "SC3MaterialBenchmarkSpec",
            "SC3MaterialGateRecord",
            "SC3StageCheck",
            "SC3ValidationReport",
            "SplitRole",
            "TcDefinition",
            "ValidationLevel",
            "compute_sc3_scientific_hash",
        )
    },
}

_SUBMODULES = frozenset(
    {
        "aac",
        "correlated",
        "discovery",
        "dsl",
        "epi",
        "geometry",
        "gqmc",
        "mpf",
        "prediction_config",
        "quantum_solver",
        "records",
        "research",
        "sc",
        "sc3",
        "schemas",
        "sis",
        "cu_transfer",
    }
)

__all__ = list(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_path, attr = _LAZY_MAP[name]
        val = getattr(importlib.import_module(mod_path), attr)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
