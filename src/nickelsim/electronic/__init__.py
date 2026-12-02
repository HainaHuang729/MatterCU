"""Module B: Electronic Structure, DFT/Wannier90/TB2J Interfaces, and Model Downfolding."""

from __future__ import annotations

from typing import Any

from nickelsim.electronic.downfolding import (
    HamiltonianBuilder,
    MissingMicroscopicParameterError,
    ModelDownfolding,
)
from nickelsim.electronic.qe import generate_qe_scf_input, parse_qe_scf_output, run_qe_scf
from nickelsim.electronic.tb2j import (
    TB2JBond,
    TB2JData,
    parse_tb2j_exchange,
    tb2j_to_nickelsim_matrix,
)
from nickelsim.electronic.wannier90 import (
    Wannier90Hamiltonian,
    parse_wannier90_hr,
    write_wannier90_hr,
)


def import_tb2j_exchange(*args: Any, **kwargs: Any) -> TB2JData:
    """Alias for `parse_tb2j_exchange`."""
    return parse_tb2j_exchange(*args, **kwargs)


def run_edrixs_spectrum(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError(
        "External EDRIXS full cluster/impurity MPI solver interface is scheduled for Phase 3; "
        "use `nickelsim.rixs.AtomicRIXSModel` for CPU reference Kramers-Heisenberg operators."
    )


__all__ = [
    "Wannier90Hamiltonian",
    "parse_wannier90_hr",
    "write_wannier90_hr",
    "TB2JBond",
    "TB2JData",
    "parse_tb2j_exchange",
    "import_tb2j_exchange",
    "tb2j_to_nickelsim_matrix",
    "generate_qe_scf_input",
    "parse_qe_scf_output",
    "run_qe_scf",
    "MissingMicroscopicParameterError",
    "ModelDownfolding",
    "HamiltonianBuilder",
    "run_edrixs_spectrum",
]
