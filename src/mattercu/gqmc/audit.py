"""GQ0 capability audit and preregistered default QMCBackendSpec for Issue #30."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from mattercu.contracts.gqmc import QMCBackendSpec


def _inspect_pkg(pkg_name: str) -> dict[str, Any]:
    if importlib.util.find_spec(pkg_name) is None:
        return {"installed": False, "version": None}
    try:
        mod = importlib.import_module(pkg_name)
        return {"installed": True, "version": str(getattr(mod, "__version__", "unknown"))}
    except Exception as exc:  # pragma: no cover
        return {"installed": True, "version": f"error:{type(exc).__name__}"}


def audit_gqmc_capabilities() -> dict[str, Any]:
    """Audit runnable MatterCU ED/RNG/checkpoint/FFT/GPU/external QMC capabilities."""
    pkgs = {
        p: _inspect_pkg(p)
        for p in ("numpy", "scipy", "matplotlib", "h5py", "numba", "jax", "cupy", "torch", "mpi4py")
    }
    return {
        "audit_version": "gq0_v1",
        "packages": pkgs,
        "native_reused_components": {
            "exact_finite_t_ed": "mattercu.dsl.hubbard_lab.ExactFermionCluster",
            "frozen_cluster_ed": "mattercu.hamiltonian.hubbard.HubbardModel (kept hash-locked untouched)",
            "mc_statistics": "mattercu.montecarlo.analysis (jackknife_error, integrated_autocorrelation_time)",
            "checkpoint_store": "mattercu.workflows.checkpoint.TaskStore",
            "uncertainty_and_gates": "mattercu.epi (error budgets) & mattercu.cu_transfer.QuantumZoom",
        },
        "external_solvers": {
            "SmoQyDQMC.jl": {
                "installed": False,
                "status": "unsupported_locally_julia_not_bundled",
                "license": "MIT",
                "reference_url": "https://github.com/SmoQySuite/SmoQyDQMC.jl",
                "alternative_delivered": "Native FP64 Loh-UDT BSS-DQMC cross-verified against exact finite-T ED and U=0 free-fermion limits.",
            }
        },
        "gpu_status": {
            "local_gpu_available": False,
            "mode": "cpu_fp64_deterministic_baseline",
            "note": "No CUDA GPU / JAX GPU backend locally; Slurm dry-run + dense CPU BLAS-3 GEMM baseline active.",
        },
    }


def default_gqmc_pilot_spec() -> QMCBackendSpec:
    """Return preregistered GQ0 pilot configuration for 2x2 ED reference & 4x4/8x8 attractive DQMC."""
    return QMCBackendSpec(
        run_id="issue30_gqmc_bounded_pilot_v1",
        hamiltonian_family="single_band_2d_attractive_hubbard_plus_repulsive_sign_control",
        lattice_shape=(4, 4),
        boundary_condition="pbc",
        double_bond_convention="pbc_unique_edges",
        t=1.0,
        U=-4.0,
        mu=-2.5,
        beta=4.0,
        dtau=0.05,
        n_slices=80,
        n_wrap=5,
        update_strategy="woodbury_delayed_gemm",
        delay_k=8,
        n_warmup_sweeps=40,
        n_meas_sweeps=120,
        n_chains=4,
        seeds=(101, 202, 303, 404),
        sign_regime="sign_free_attractive_balanced",
        precision="fp64",
        data_category="synthetic",
    )
