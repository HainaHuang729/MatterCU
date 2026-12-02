"""Explicit Phase 3/4 electronic Hamiltonian stubs.

NickelSim strictly separates classical/semiclassical spin models from fermionic
many-body models. Electronic Hubbard solvers are scheduled for Phase 3/4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class HubbardModel:
    """Single-band or extended Hubbard model specification (solver deferred to Phase 4)."""

    t: float
    U: float
    t_prime: float = 0.0
    V: float = 0.0

    def solve(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "HubbardModel solver is scheduled for Phase 4. "
            "Phase 1 classical spin models cannot capture fermionic pairing or Hubbard correlations."
        )


@dataclass
class MultiOrbitalHubbardModel:
    """Multi-orbital Hubbard/Kanamori model specification (solver deferred to Phase 3/4)."""

    U: float
    JH: float
    orbitals: tuple[str, ...] = ("dx2-y2", "dz2")

    def solve(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "MultiOrbitalHubbardModel solver is scheduled for Phase 3/4 (DFT+DMFT / EDRIXS interfaces)."
        )
