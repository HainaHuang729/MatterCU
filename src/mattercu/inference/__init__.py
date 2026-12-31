"""Layer 4 — Differentiable physics AD, Bayesian multi-probe inversion, EIG design, and UQ."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "DirectionalMagnonFit": ("mattercu.inference.directional", "DirectionalMagnonFit"),
    "fit_directional_magnons": ("mattercu.inference.directional", "fit_directional_magnons"),
    "MagnonScan": ("mattercu.inference.magnon_fit", "MagnonScan"),
    "MagnonFit": ("mattercu.inference.magnon_fit", "MagnonFit"),
    "fit_magnon_spectra": ("mattercu.inference.magnon_fit", "fit_magnon_spectra"),
    # Heuristic learning core & RIXS magnon initializer
    "ClosedFormRBFGP": ("mattercu.inference.heuristic_selector", "ClosedFormRBFGP"),
    "ClosedFormRidge": ("mattercu.inference.heuristic_selector", "ClosedFormRidge"),
    "ExplicitDecisionTree": ("mattercu.inference.heuristic_selector", "ExplicitDecisionTree"),
    "FeatureScreeningResult": ("mattercu.inference.heuristic_selector", "FeatureScreeningResult"),
    "assert_group_disjoint": ("mattercu.inference.heuristic_selector", "assert_group_disjoint"),
    "forward_select_and_prune": ("mattercu.inference.heuristic_selector", "forward_select_and_prune"),
    "grouped_kfold_indices": ("mattercu.inference.heuristic_selector", "grouped_kfold_indices"),
    "min_normalized_feature_distance": (
        "mattercu.inference.heuristic_selector",
        "min_normalized_feature_distance",
    ),
    "MagnonHeuristicArtifact": ("mattercu.inference.magnon_init", "MagnonHeuristicArtifact"),
    "MagnonInitialGuess": ("mattercu.inference.magnon_init", "MagnonInitialGuess"),
    "estimate_magnon_initial_params": ("mattercu.inference.magnon_init", "estimate_magnon_initial_params"),
    "extract_magnon_dataset_features": ("mattercu.inference.magnon_init", "extract_magnon_dataset_features"),
    "extract_single_scan_features": ("mattercu.inference.magnon_init", "extract_single_scan_features"),
    "get_default_magnon_artifact": ("mattercu.inference.magnon_init", "get_default_magnon_artifact"),
    # Differentiable RIXS & HMC / EIG
    "SUPPORTED_AD_PARAMETERS": ("mattercu.inference.differentiable", "SUPPORTED_AD_PARAMETERS"),
    "CandidateProbeExperiment": ("mattercu.inference.differentiable", "CandidateProbeExperiment"),
    "DifferentiableRIXSModel": ("mattercu.inference.differentiable", "DifferentiableRIXSModel"),
    "DualArray": ("mattercu.inference.differentiable", "DualArray"),
    "ExperimentalDesignReport": ("mattercu.inference.differentiable", "ExperimentalDesignReport"),
    "FisherIdentifiabilityReport": ("mattercu.inference.differentiable", "FisherIdentifiabilityReport"),
    "HMCResult": ("mattercu.inference.differentiable", "HMCResult"),
    "ProbeInformationGain": ("mattercu.inference.differentiable", "ProbeInformationGain"),
    "compute_fisher_identifiability": ("mattercu.inference.differentiable", "compute_fisher_identifiability"),
    "dual_solve": ("mattercu.inference.differentiable", "dual_solve"),
    "gradient_optimize_rixs_parameters": ("mattercu.inference.differentiable", "gradient_optimize_rixs_parameters"),
    "rank_next_experiments_by_eig": ("mattercu.inference.differentiable", "rank_next_experiments_by_eig"),
    "run_hmc_posterior": ("mattercu.inference.differentiable", "run_hmc_posterior"),
    # Sample constraints (Mode C)
    "SampleConstraintResult": ("mattercu.inference.sample_constraints", "SampleConstraintResult"),
    "SampleObservable": ("mattercu.inference.sample_constraints", "SampleObservable"),
    "SampleObservations": ("mattercu.inference.sample_constraints", "SampleObservations"),
    "constrain_parameters_from_sample": ("mattercu.inference.sample_constraints", "constrain_parameters_from_sample"),
    # Multi-source joint inversion, Woodbury GP, Virtual CCD
    "VALID_AUXILIARY_PROBES": ("mattercu.inference.joint_inversion", "VALID_AUXILIARY_PROBES"),
    "AuxiliaryProbeMeasurement": ("mattercu.inference.joint_inversion", "AuxiliaryProbeMeasurement"),
    "ErrorBudgetBreakdown": ("mattercu.inference.joint_inversion", "ErrorBudgetBreakdown"),
    "FreeGPMasqueradeError": ("mattercu.inference.joint_inversion", "FreeGPMasqueradeError"),
    "JointInversionPrior": ("mattercu.inference.joint_inversion", "JointInversionPrior"),
    "JointInversionResult": ("mattercu.inference.joint_inversion", "JointInversionResult"),
    "MultiWindowRIXSEvaluation": ("mattercu.inference.joint_inversion", "MultiWindowRIXSEvaluation"),
    "PosteriorPredictiveReport": ("mattercu.inference.joint_inversion", "PosteriorPredictiveReport"),
    "SBCReport": ("mattercu.inference.joint_inversion", "SBCReport"),
    "VirtualDetectorConfig": ("mattercu.inference.joint_inversion", "VirtualDetectorConfig"),
    "VirtualDetectorModel": ("mattercu.inference.joint_inversion", "VirtualDetectorModel"),
    "VirtualObservationResult": ("mattercu.inference.joint_inversion", "VirtualObservationResult"),
    "WindowEvaluationMetrics": ("mattercu.inference.joint_inversion", "WindowEvaluationMetrics"),
    "WoodburyCovariance": ("mattercu.inference.joint_inversion", "WoodburyCovariance"),
    "evaluate_multi_window_rixs": ("mattercu.inference.joint_inversion", "evaluate_multi_window_rixs"),
    "marginalize_linear_nuisance": ("mattercu.inference.joint_inversion", "marginalize_linear_nuisance"),
    "poisson_ccd_log_likelihood": ("mattercu.inference.joint_inversion", "poisson_ccd_log_likelihood"),
    "run_auxiliary_data_ablation": ("mattercu.inference.joint_inversion", "run_auxiliary_data_ablation"),
    "run_joint_inversion": ("mattercu.inference.joint_inversion", "run_joint_inversion"),
    "run_ndnio2_transferability_blind_check": ("mattercu.inference.joint_inversion", "run_ndnio2_transferability_blind_check"),
    "run_simulation_based_calibration": ("mattercu.inference.joint_inversion", "run_simulation_based_calibration"),
    "validate_no_free_gp_masquerade": ("mattercu.inference.joint_inversion", "validate_no_free_gp_masquerade"),
    "verify_woodbury_against_dense": ("mattercu.inference.joint_inversion", "verify_woodbury_against_dense"),
    # General MCMC / SBI / Sobol
    "AffineInvariantMCMC": ("mattercu.uncertainty", "AffineInvariantMCMC"),
    "MCMCResult": ("mattercu.uncertainty", "MCMCResult"),
    "PropagationResult": ("mattercu.uncertainty", "PropagationResult"),
    "SBIResult": ("mattercu.uncertainty", "SBIResult"),
    "SimulationBasedInference": ("mattercu.uncertainty", "SimulationBasedInference"),
    "SobolResult": ("mattercu.uncertainty", "SobolResult"),
    "infer_hamiltonian_parameters": ("mattercu.uncertainty", "infer_hamiltonian_parameters"),
    "propagate_parameter_uncertainty": ("mattercu.uncertainty", "propagate_parameter_uncertainty"),
    "sobol_sensitivity_analysis": ("mattercu.uncertainty", "sobol_sensitivity_analysis"),
}

_SUBMODULES = frozenset(
    {
        "directional",
        "differentiable",
        "heuristic_selector",
        "joint_inversion",
        "magnon_fit",
        "magnon_init",
        "sample_constraints",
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
