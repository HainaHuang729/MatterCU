"""Layer 2b — native correlated-electron impurity and lattice solvers."""

from importlib import import_module

_SUBMODULES = frozenset(
    {"ed_impurity", "dmft", "analytic_continuation", "arpes", "screening", "external_solvers"}
)
_LAZY_MAP = {
    **dict.fromkeys(
        (
            "AndersonImpurityModel",
            "BathParameters",
            "EDImpuritySolver",
            "ImpurityResult",
            "IPTImpuritySolver",
            "fit_bath_parameters",
        ),
        "ed_impurity",
    ),
    **dict.fromkeys(("DMFTLatticeProblem", "DMFTResult", "DMFTSolver"), "dmft"),
    **dict.fromkeys(
        ("ContinuationResult", "pade_continue", "tikhonov_mem_continue", "continue_contract"),
        "analytic_continuation",
    ),
    **dict.fromkeys(
        (
            "LatticeSpectralFunction",
            "compute_lattice_spectral_function",
            "LocalDOS",
            "compute_local_dos",
            "DipoleMatrixElementModel",
            "ARPESForwardModel",
            "ARPESSimulation",
        ),
        "arpes",
    ),
    **dict.fromkeys(
        (
            "DynamicalScreeningResult",
            "eval_dynamical_screening",
            "HolsteinLehmannSpectrum",
            "HolsteinHubbardEDResult",
            "solve_holstein_hubbard_atom_ed",
            "check_two_particle_rixs_boundary",
            "DynamicalScreeningRIXSGapReport",
        ),
        "screening",
    ),
    **dict.fromkeys(
        (
            "CTHYBOutputBundle",
            "TRIQSCTHYBAdapter",
            "GWBSEExternalSpec",
            "GWQuasiparticles",
            "build_gw_bse_spec",
            "import_gw_quasiparticles",
        ),
        "external_solvers",
    ),
}
__all__ = list(_LAZY_MAP)


def __getattr__(name):
    if name in _LAZY_MAP:
        value = getattr(import_module(f".{_LAZY_MAP[name]}", __name__), name)
    elif name in _SUBMODULES:
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
