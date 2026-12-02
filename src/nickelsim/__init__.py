"""NickelSim: Open-source quantum materials simulation and spectroscopy platform."""

from nickelsim.constants import (
    DEFAULT_G_FACTOR,
    HBAR_MEV_PS,
    KB_MEV_PER_K,
    MU_B_MEV_PER_T,
    VALID_DATA_CATEGORIES,
)
from nickelsim.hamiltonian import (
    ExchangeBond,
    HubbardModel,
    MultiOrbitalHubbardModel,
    SpinHamiltonian,
    ferromagnetic_state,
    neel_state,
    random_spins,
    relax_ground_state,
    stripe_state,
)
from nickelsim.montecarlo import (
    MonteCarloResult,
    MonteCarloScanResult,
    MonteCarloSimulator,
    binder_cumulant,
    estimate_tc_binder_crossing,
    integrated_autocorrelation_time,
    jackknife_error,
)
from nickelsim.spectroscopy import (
    DynamicalStructureFactorResult,
    KPath,
    LSWTResult,
    LSWTSolver,
    UnstableMagneticStateError,
    compute_dynamical_structure_factor,
    compute_static_structure_factor,
    convolve_resolution,
    ins_intensity,
    magnetic_form_factor,
    rixs_sqw_approximation,
    square_2d_path,
)
from nickelsim.spin import LLGSimulator, SpinDynamicsResult
from nickelsim.structure import Crystal, Material, Site
from nickelsim.workflows import Simulation, SimulationResult, run_from_yaml

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "KB_MEV_PER_K",
    "HBAR_MEV_PS",
    "MU_B_MEV_PER_T",
    "DEFAULT_G_FACTOR",
    "VALID_DATA_CATEGORIES",
    "Crystal",
    "Material",
    "Site",
    "ExchangeBond",
    "SpinHamiltonian",
    "HubbardModel",
    "MultiOrbitalHubbardModel",
    "ferromagnetic_state",
    "neel_state",
    "stripe_state",
    "random_spins",
    "relax_ground_state",
    "LSWTSolver",
    "LSWTResult",
    "UnstableMagneticStateError",
    "KPath",
    "square_2d_path",
    "LLGSimulator",
    "SpinDynamicsResult",
    "compute_static_structure_factor",
    "compute_dynamical_structure_factor",
    "DynamicalStructureFactorResult",
    "magnetic_form_factor",
    "ins_intensity",
    "convolve_resolution",
    "rixs_sqw_approximation",
    "MonteCarloSimulator",
    "MonteCarloResult",
    "MonteCarloScanResult",
    "integrated_autocorrelation_time",
    "jackknife_error",
    "binder_cumulant",
    "estimate_tc_binder_crossing",
    "Simulation",
    "SimulationResult",
    "run_from_yaml",
]
