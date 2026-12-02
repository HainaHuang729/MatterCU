"""Module I: AI Surrogates, Bayesian Inference, and Uncertainty Quantification."""

from __future__ import annotations

from nickelsim.uncertainty.gp import (
    BayesianOptimizationResult,
    BayesianOptimizer,
    GaussianProcessSurrogate,
)
from nickelsim.uncertainty.inference import (
    AffineInvariantMCMC,
    MCMCResult,
    SBIResult,
    SimulationBasedInference,
    compute_split_rhat,
    infer_hamiltonian_parameters,
)
from nickelsim.uncertainty.sensitivity import (
    PropagationResult,
    SobolResult,
    propagate_parameter_uncertainty,
    sobol_sensitivity_analysis,
)

# Backwards-compatible facade alias for Phase 1 docstring imports
SurrogateUQ = GaussianProcessSurrogate

__all__ = [
    "SurrogateUQ",
    "GaussianProcessSurrogate",
    "BayesianOptimizationResult",
    "BayesianOptimizer",
    "MCMCResult",
    "AffineInvariantMCMC",
    "compute_split_rhat",
    "infer_hamiltonian_parameters",
    "SBIResult",
    "SimulationBasedInference",
    "SobolResult",
    "sobol_sensitivity_analysis",
    "PropagationResult",
    "propagate_parameter_uncertainty",
]
