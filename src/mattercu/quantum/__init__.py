"""Layer 2 — Many-body quantum Hamiltonians, cluster multiplets, Schur & Krylov embedding solvers."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "SpinOperator": ("mattercu.quantum.magnetic_rixs", "SpinOperator"),
    "CoreKHBlock": ("mattercu.quantum.magnetic_rixs", "CoreKHBlock"),
    "CuL3KHBlocks": ("mattercu.quantum.magnetic_rixs", "CuL3KHBlocks"),
    "SpinIsometry": ("mattercu.quantum.magnetic_rixs", "SpinIsometry"),
    "VertexSet": ("mattercu.quantum.magnetic_rixs", "VertexSet"),
    "project_cu_l3_vertices": ("mattercu.quantum.magnetic_rixs", "project_cu_l3_vertices"),
    "endpoint_exchange_operator": ("mattercu.quantum.magnetic_rixs", "endpoint_exchange_operator"),
    "dipole_operator": ("mattercu.quantum.magnetic_rixs", "dipole_operator"),
    "fleury_loudon": ("mattercu.quantum.magnetic_rixs", "fleury_loudon"),
    "spin_lehmann": ("mattercu.quantum.spin_response", "spin_lehmann"),
    "VibronicVertices": ("mattercu.quantum.vibronic", "VibronicVertices"),
    "holstein_rixs": ("mattercu.quantum.vibronic", "holstein_rixs"),
    "displacement_overlap": ("mattercu.quantum.vibronic", "displacement_overlap"),
    # Atomic & multiplet ED
    "AtomicRIXSModel": ("mattercu.quantum.atomic", "AtomicRIXSModel"),
    "D_ORBITALS": ("mattercu.quantum.atomic", "D_ORBITALS"),
    "angular_momentum_d": ("mattercu.quantum.atomic", "angular_momentum_d"),
    "angular_momentum_p": ("mattercu.quantum.atomic", "angular_momentum_p"),
    "dipole_transition_dp": ("mattercu.quantum.atomic", "dipole_transition_dp"),
    "spin_matrices_half": ("mattercu.quantum.atomic", "spin_matrices_half"),
    "wigner_d_real_d_orbitals": ("mattercu.quantum.atomic", "wigner_d_real_d_orbitals"),
    "wigner_d_real_p_orbitals": ("mattercu.quantum.atomic", "wigner_d_real_p_orbitals"),
    "VALID_CLUSTER_MODELS": ("mattercu.quantum.cluster_multiplet", "VALID_CLUSTER_MODELS"),
    "NiOClusterRIXSModel": ("mattercu.quantum.cluster_multiplet", "NiOClusterRIXSModel"),
    "gaunt_ck": ("mattercu.quantum.cluster_multiplet", "gaunt_ck"),
    "slater_2p3d_1d1p_matrix": ("mattercu.quantum.cluster_multiplet", "slater_2p3d_1d1p_matrix"),
    "slater_3d_2hole_matrix": ("mattercu.quantum.cluster_multiplet", "slater_3d_2hole_matrix"),
    "wigner_3j": ("mattercu.quantum.cluster_multiplet", "wigner_3j"),
    # Schur & Krylov embedding
    "BlockLanczosBath": ("mattercu.quantum.schur_embedding", "BlockLanczosBath"),
    "DirectLanczosRIXSSolver": ("mattercu.quantum.schur_embedding", "DirectLanczosRIXSSolver"),
    "FeshbachSchurSolver": ("mattercu.quantum.schur_embedding", "FeshbachSchurSolver"),
    "HilbertPartition": ("mattercu.quantum.schur_embedding", "HilbertPartition"),
    "ProjectionLeakageReport": ("mattercu.quantum.schur_embedding", "ProjectionLeakageReport"),
    "SchurSelfEnergyResult": ("mattercu.quantum.schur_embedding", "SchurSelfEnergyResult"),
    "benchmark_schur_vs_dense": ("mattercu.quantum.schur_embedding", "benchmark_schur_vs_dense"),
    "partition_from_cluster_model": ("mattercu.quantum.schur_embedding", "partition_from_cluster_model"),
    # Bilayer embedding
    "BilayerEmbeddingConfig": ("mattercu.quantum.bilayer_embedding", "BilayerEmbeddingConfig"),
    "BilayerEmbeddingModel": ("mattercu.quantum.bilayer_embedding", "BilayerEmbeddingModel"),
    "run_la3ni2o7_1p6ev_ablation": ("mattercu.quantum.bilayer_embedding", "run_la3ni2o7_1p6ev_ablation"),
    # Full-orbital Ni2O11 double cluster (Issue #6)
    "Ni2O11ClusterConfig": ("mattercu.quantum.ni2o11_cluster", "Ni2O11ClusterConfig"),
    "Ni2O11ClusterModel": ("mattercu.quantum.ni2o11_cluster", "Ni2O11ClusterModel"),
    "build_ni2o11_config_from_parameters": ("mattercu.quantum.ni2o11_cluster", "build_ni2o11_config_from_parameters"),
    # Cuprate O-2p multi-bath microscopic RIXS solver (S4 / #13)
    "CuO4BathConfig": ("mattercu.quantum.cuprate_bath", "CuO4BathConfig"),
    "CuO4BathRIXSModel": ("mattercu.quantum.cuprate_bath", "CuO4BathRIXSModel"),
    "discretize_ligand_bath": ("mattercu.quantum.cuprate_bath", "discretize_ligand_bath"),
    # Multi-sector Ni-O-R (d^9 + d^10 L_hole + d^8 R^1) RIXS solver (#23)
    "NiORMultiSectorConfig": ("mattercu.quantum.ni_o_r_multisector", "NiORMultiSectorConfig"),
    "NiORMultiSectorRIXSModel": ("mattercu.quantum.ni_o_r_multisector", "NiORMultiSectorRIXSModel"),
    "extract_5x5_ni_r_hybridization": ("mattercu.quantum.ni_o_r_multisector", "extract_5x5_ni_r_hybridization"),
    # Native matrix-free Fock bitstring & 2-step Krylov RIXS solver (S1 / #10)
    "FockProblem": ("mattercu.quantum.fock_problem", "FockProblem"),
    "build_fock_problem": ("mattercu.quantum.fock_problem", "build_fock_problem"),
    "FockProblemSolver": ("mattercu.quantum.fock_problem", "FockProblemSolver"),
    "FockSectorBasis": ("mattercu.quantum.matrix_free_fock", "FockSectorBasis"),
    "MatrixFreeFockHamiltonian": ("mattercu.quantum.matrix_free_fock", "MatrixFreeFockHamiltonian"),
    "MatrixFreeDipoleAction": ("mattercu.quantum.matrix_free_fock", "MatrixFreeDipoleAction"),
    "MatrixFreeKrylovRIXSSolver": ("mattercu.quantum.matrix_free_fock", "MatrixFreeKrylovRIXSSolver"),
    "validate_conserved_symmetries": ("mattercu.quantum.matrix_free_fock", "validate_conserved_symmetries"),
    # Hubbard / spin Hamiltonians (re-exported cleanly)
    "RingExchange": ("mattercu.hamiltonian", "RingExchange"),
    "ExchangeBond": ("mattercu.hamiltonian", "ExchangeBond"),
    "HubbardEDResult": ("mattercu.hamiltonian", "HubbardEDResult"),
    "HubbardModel": ("mattercu.hamiltonian", "HubbardModel"),
    "MultiOrbitalHubbardModel": ("mattercu.hamiltonian", "MultiOrbitalHubbardModel"),
    "SpinHamiltonian": ("mattercu.hamiltonian", "SpinHamiltonian"),
}

_SUBMODULES = frozenset({"magnetic_rixs", "spin_response", "vibronic", "atomic", "cluster_multiplet", "cuprate_bath", "ni_o_r_multisector", "fock_problem", "matrix_free_fock", "schur_embedding", "bilayer_embedding", "ni2o11_cluster"})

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
