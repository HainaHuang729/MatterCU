"""MatterCU-SC UniverseCU-inspired autonomous superconductivity research modules (Issue #26)."""

from mattercu.cu_transfer.active_discovery import ActiveMatterDiscovery
from mattercu.cu_transfer.audit import (
    default_fidelity_budgets,
    module_ownership_map,
    summarize_m0_audit,
    universe_cu_transfer_matrix,
)
from mattercu.cu_transfer.freeknot_pairing import FreeKnotPairing
from mattercu.cu_transfer.pairing_ad import PairingAD
from mattercu.cu_transfer.pilot import run_issue26_cu_transfer_pilot
from mattercu.cu_transfer.quantum_zoom import QuantumZoom, counter_rng_uniform

__all__ = [
    "ActiveMatterDiscovery",
    "FreeKnotPairing",
    "PairingAD",
    "QuantumZoom",
    "counter_rng_uniform",
    "default_fidelity_budgets",
    "module_ownership_map",
    "run_issue26_cu_transfer_pilot",
    "summarize_m0_audit",
    "universe_cu_transfer_matrix",
]
