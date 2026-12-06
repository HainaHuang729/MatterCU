"""DSL0 capability audit, dependency inspection, and default experiment spec (Issue #29)."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

from mattercu.contracts.dsl import DSLExperimentSpec


def _inspect_package(pkg_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(pkg_name)
    if spec is None:
        return {"installed": False, "version": None}
    try:
        mod = importlib.import_module(pkg_name)
        ver = str(getattr(mod, "__version__", "unknown"))
    except Exception as exc:  # pragma: no cover
        return {"installed": True, "version": f"import_error:{type(exc).__name__}"}
    return {"installed": True, "version": ver}


def audit_dsl_capabilities() -> dict[str, Any]:
    """Audit runnable native solvers, Python dependencies, and honest external solver gaps."""
    packages = {
        pkg: _inspect_package(pkg)
        for pkg in ("numpy", "scipy", "matplotlib", "h5py", "numba", "jax", "pytdgl", "triqs", "dqmc")
    }
    return {
        "audit_version": "dsl0_v1",
        "installed_packages": packages,
        "reusable_native_modules": {
            "exact_hubbard_ed": {
                "module": "mattercu.hamiltonian.hubbard",
                "classes": ["HubbardModel", "MultiOrbitalHubbardModel"],
                "scope": "Small fermionic clusters (single-band n_sites<=8; multi-orbital n_modes<=6).",
            },
            "symmetry_and_pairing": {
                "module": "mattercu.sis",
                "classes": [
                    "SymmetryProjector",
                    "PairingKernelSolver",
                    "PhaseCoherenceSolver",
                    "integrate_kt_rg",
                ],
                "scope": "Weak/moderate pairing kernels, gauge-consistent stiffness, Ward parity, 2D KT-RG flow.",
            },
            "differentiable_and_discovery": {
                "module": "mattercu.cu_transfer",
                "classes": ["PairingAD", "ActiveMatterDiscovery"],
                "scope": "Forward-mode pairing sensitivities and bounded Slurm dry-run authorization.",
            },
            "epistemic_decisions": {
                "module": "mattercu.epi.decisions",
                "classes": ["DiagnosticAcquisition", "evaluate_new_physics_gate"],
                "scope": "Hypothesis discrimination per unit cost and anti-overclaim gates.",
            },
            "checkpointing_and_phase_diagram": {
                "module": "mattercu.workflows.checkpoint",
                "classes": ["TaskStore"],
                "scope": "Deterministic stage recovery and hashable scientific outputs.",
            },
        },
        "monte_carlo_distinction": {
            "classical_spin_mc": {
                "module": "mattercu.montecarlo.metropolis",
                "classes": ["MonteCarloSimulator", "ParallelTemperingSimulator"],
                "physics_type": "Classical O(3)/Ising spin Metropolis + over-relaxation",
                "is_fermionic_qmc": False,
            },
            "fermionic_dqmc": {
                "status": "missing_external_solver",
                "installed": False,
                "sign_free_domain": (
                    "Attractive spin-balanced Hubbard (U < 0, equal spin populations, real bipartite/non-bipartite hopping, "
                    "zero Zeeman field) is sign-free in standard Auxiliary-Field DQMC by time-reversal Kramers symmetry; "
                    "magnetic fields, spin imbalance, complex Peierls phases, or repulsive U != 0 away from half-filling restore the sign problem."
                ),
                "blocker": (
                    "No external DQMC package (`dqmc`/`triqs`) is installed in `.venv`; DSL1/DSL2 deliver verified "
                    "exact diagonalization + continuum BCS + #25 SIS KT-RG benchmarks and flag multi-site finite-T DQMC as pending_external_solver."
                ),
            },
        },
        "missing_or_blocked_capabilities": {
            "external_dqmc": "pending_external_solver",
            "pytdgl": "not_installed_using_native_self_consistent_gl_tdgl_with_radial_ode_reference",
            "live_sc3_epw_eliashberg": "pending_issue18_sc3_epw_eliashberg",
            "local_gpu_jax": "not_installed_locally_cpu_fp64_deterministic_path_active",
        },
    }


def default_dsl_pilot_spec() -> DSLExperimentSpec:
    """Return the preregistered bounded Issue #29 Digital Superconductor Lab experiment spec."""
    return DSLExperimentSpec(
        experiment_id="issue29_dsl_bounded_pilot_v1",
        evidence_tier="B_microscopic_emergence",
        hamiltonian_family="attractive_hubbard_plus_bcs_and_gl_tdgl_phenomenology",
        lattice_geometry="dimer_2site + square_2x2 + ring_4site + bilayer_2x2 + 2d_gl_25x25",
        boundary_condition="OBC_and_PBC_with_peierls_twist_and_gl_natural_em_boundaries",
        ensemble_mode="canonical_fixed_n",
        particle_or_filling_spec={
            "n_sites_list": [2, 4, 8],
            "fillings_n": [0.5, 1.0],
            "matched_grand_canonical_checked": True,
        },
        temperatures=(0.05, 0.10, 0.25, 0.50, 1.00),
        interaction_params={
            "bcs_lambda": 0.3,
            "bcs_cutoff_mev": 40.0,
            "hubbard_abs_U_over_t": [0.0, 2.0, 4.0, 8.0],
            "repulsive_control_U_over_t": 4.0,
            "t_perp_over_t": [0.0, 0.5, 1.0],
            "gl_kappa": 2.0,
        },
        external_field={
            "peierls_flux_phi_over_phi0": [0.0, 0.25, 0.5, 1.0],
            "gl_2d_vortex_b_ext": 0.25,
            "tdgl_supercritical_q_test": 0.72,
        },
        equilibrium_regime="equilibrium",
        units={
            "energy": "Hubbard hopping t (BCS benchmark explicitly in meV)",
            "temperature": "dimensionless kB*T/t (BCS curve explicitly in K)",
            "length": "lattice spacing a (GL vortex & slab in xi or lambda_L)",
        },
        random_seed=20261206,
        solver_method="exact_fermionic_ed + bcs_gl_quadrature + sis_kt_rg + gauge_covariant_gl_tdgl",
        domain_of_validity=(
            "Exact small clusters (2-8 sites) distinguish local pairing/binding/stiffness but do NOT "
            "predict thermodynamic Tc; Tier A GL/London/TDGL validates electromagnetic & relaxational "
            "phenomenology separately from Tier B microscopic pairing; Tier C material prediction requires SC3/R4."
        ),
        error_budget_target={
            "bcs_quadrature_tol": 1e-9,
            "ed_analytic_parity_tol": 1e-12,
            "twist_vs_kubo_stiffness_tol": 1e-6,
            "kubo_f_sum_rule_tol": 1e-10,
            "gl_gauge_invariance_tol": 1e-11,
        },
        resource_budget={
            "max_wall_seconds": 30.0,
            "threads_per_blas_call": 1,
            "allow_live_hpc": False,
        },
        data_category="synthetic",
    )


def load_dsl_spec(config_path: Path | None) -> DSLExperimentSpec:
    """Load an optional JSON DSL config override on top of `default_dsl_pilot_spec`."""
    base = default_dsl_pilot_spec()
    if config_path is None:
        return base
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("DSL config JSON must be an object.")
    merged = base.to_dict()
    for k, v in raw.items():
        if k in merged:
            if isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
    return DSLExperimentSpec(
        experiment_id=merged["experiment_id"],
        evidence_tier=merged["evidence_tier"],
        hamiltonian_family=merged["hamiltonian_family"],
        lattice_geometry=merged["lattice_geometry"],
        boundary_condition=merged["boundary_condition"],
        ensemble_mode=merged["ensemble_mode"],
        particle_or_filling_spec=merged["particle_or_filling_spec"],
        temperatures=tuple(float(t) for t in merged["temperatures"]),
        interaction_params=merged["interaction_params"],
        external_field=merged["external_field"],
        equilibrium_regime=merged["equilibrium_regime"],
        units=merged["units"],
        random_seed=int(merged["random_seed"]),
        solver_method=merged["solver_method"],
        domain_of_validity=merged["domain_of_validity"],
        error_budget_target=merged["error_budget_target"],
        resource_budget=merged["resource_budget"],
        data_category=merged["data_category"],
    )
