"""Backwards-compatible re-exports of Phase 4 fermionic Hubbard & Kanamori ED models."""

from __future__ import annotations

from nickelsim.hamiltonian.hubbard import HubbardEDResult, HubbardModel, MultiOrbitalHubbardModel

__all__ = [
    "HubbardEDResult",
    "HubbardModel",
    "MultiOrbitalHubbardModel",
]
