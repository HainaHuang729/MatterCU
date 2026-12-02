"""Module D: Classical & Stochastic Spin Dynamics."""

from nickelsim.spin.llg import LLGSimulator, SpinDynamicsResult
from nickelsim.spin.spin_lattice import (
    MEV_PER_AMU_ANG2_TO_INV_PS2,
    SpinLatticeResult,
    SpinLatticeSimulator,
)
from nickelsim.spin.observables import (
    equal_time_correlation,
    magnetization,
    spin_length_drift,
    staggered_magnetization,
)

__all__ = [
    "LLGSimulator",
    "SpinDynamicsResult",
    "MEV_PER_AMU_ANG2_TO_INV_PS2",
    "SpinLatticeSimulator",
    "SpinLatticeResult",
    "magnetization",
    "staggered_magnetization",
    "spin_length_drift",
    "equal_time_correlation",
]
