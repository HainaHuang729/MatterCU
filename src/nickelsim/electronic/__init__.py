"""Module B: Electronic Structure & DFT/Wannier90/TB2J/EDRIXS Interfaces (Phase 3)."""

from __future__ import annotations

from typing import Any


def run_qe_scf(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError("Quantum ESPRESSO interface is scheduled for Phase 3.")


def parse_wannier90_hr(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError("Wannier90 _hr.dat parser is scheduled for Phase 3.")


def import_tb2j_exchange(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError("TB2J exchange parameter importer is scheduled for Phase 3.")


def run_edrixs_spectrum(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError("EDRIXS full Kramers-Heisenberg RIXS interface is scheduled for Phase 3.")
