"""M0 transfer audit, module ownership mapping, and method fidelity error budgets (Issue #26)."""

from __future__ import annotations

from typing import Any

from mattercu.contracts.cu_transfer import FidelityErrorBudget, SourceTransferAuditEntry


def universe_cu_transfer_matrix() -> tuple[SourceTransferAuditEntry, ...]:
    """Pinned upstream UniverseCU repositories, SPDX licenses, and MatterCU-SC transfer boundaries."""
    return (
        SourceTransferAuditEntry(
            repo_name="CosmoCU",
            commit_sha="2553a4b774ce0bf32d9c23eaa05fcc52a767b468",
            spdx_license="MIT",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=(
                "include/cosmocu/ad_boltzmann.hpp",
                "include/cosmocu/dual.hpp",
                "include/cosmocu/banded_ode.hpp",
                "include/cosmocu/gpu_boltzmann_kernel.hpp",
            ),
            mattercu_target_module="mattercu.cu_transfer.pairing_ad (M1 PairingAD)",
            incremental_benefit="Forward-mode DualArray tangents and implicit root differentiation dT_pair/dtheta through fixed-filling mu(theta) and symmetry-blocked kernels.",
            excluded_cosmology_physics=(
                "Boltzmann hierarchy multipoles",
                "Cosmological recombination",
                "CMB lensing",
            ),
        ),
        SourceTransferAuditEntry(
            repo_name="ICU",
            commit_sha="58fd999f1292032b9b6d12278c96c60d1ba5cfb0",
            spdx_license="MIT",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=(
                "include/icu/memory_plan.hpp",
                "include/icu/lpt_pipeline.hpp",
                "src/engine_cpu.cpp",
                "src/engine_cuda.cu",
            ),
            mattercu_target_module="mattercu.cu_transfer.quantum_zoom (M3 QuantumZoom)",
            incremental_benefit="Explicit pre-run scratch memory planning (predicted bytes vs tracemalloc RSS) and deterministic coordinate-indexed counter RNG.",
            excluded_cosmology_physics=(
                "1LPT/2LPT/3LPT perturbations",
                "Cosmological initial-condition fields",
            ),
        ),
        SourceTransferAuditEntry(
            repo_name="gravityCU",
            commit_sha="eace4fad1a4ff6c29133cde390088d4b245f4503",
            spdx_license="MIT",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=(
                "src/grav_checkpoint_io.h",
                "src/grav_treepm_hydro.cuh",
                "src/grav_cuda_fof.cu",
            ),
            mattercu_target_module="mattercu.cu_transfer.quantum_zoom & active_discovery",
            incremental_benefit="Persistent state isolation from compute kernels and crash-recoverable TaskStore checkpoints alongside S6 GPU residency.",
            excluded_cosmology_physics=("TreePM N-body gravity", "Friends-of-Friends halo finder"),
        ),
        SourceTransferAuditEntry(
            repo_name="21cmCU",
            commit_sha="1b86d536d399e71d0edf5fa6e5a7120a10a3dcfc",
            spdx_license="MIT",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=(
                "benchmarks/calibrate_strict_vs_fast.py",
                "src/py21cmcu/batch.py",
                "src/py21cmcu/interop.py",
            ),
            mattercu_target_module="mattercu.cu_transfer.active_discovery (M4 ActiveMatterDiscovery)",
            incremental_benefit="Calibrated fidelity contracts, scrambled-Sobol ensembles, CRN paired comparisons, and resumable batch orchestration.",
            excluded_cosmology_physics=("21cmFAST reionization boxes", "X-ray heating tables"),
        ),
        SourceTransferAuditEntry(
            repo_name="ObsCU",
            commit_sha="4cff52c016032f3f8676c3f507e46de35cc5487c",
            spdx_license="MIT",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=(
                "src/obscu/calibration.py",
                "src/obscu/sbi.py",
                "src/obscu/forecast.py",
            ),
            mattercu_target_module="mattercu.cu_transfer.freeknot_pairing & pilot",
            incremental_benefit="Strict forward-model vs observation separation, nuisance marginalization, and blind vs sample-constrained provenance modes.",
            excluded_cosmology_physics=("Galaxy survey shear masks", "Baryonic feedback templates"),
        ),
        SourceTransferAuditEntry(
            repo_name="CU-Suite",
            commit_sha="0272559496f2e342f39cc51b91066253828e079b",
            spdx_license="MIT",
            reuse_mode="mit_pattern_and_contract",
            verified_source_paths=("src/cu_suite/contract.py", "src/cu_suite/cli.py", "ARCHITECTURE.md"),
            mattercu_target_module="mattercu.contracts.cu_transfer & mattercu sc explore CLI",
            incremental_benefit="Versioned cross-engine contracts, deterministic SHA-256 manifests, and machine-readable CLI research cycles.",
            excluded_cosmology_physics=(
                "Mpc-unit interchange schemas",
                "Cross-engine cosmological transfers",
            ),
        ),
        SourceTransferAuditEntry(
            repo_name="freeknot-pk-cu",
            commit_sha="5554c06370b592004fbeee2635dd29849a2851c8",
            spdx_license="NONE",
            reuse_mode="clean_room_math_idea_only",
            verified_source_paths=(
                "src/freeknot_pk/knots.py",
                "src/freeknot_pk/mcmc.py",
                "scripts/run_phase1_ablations.py",
                "docs/ISSUE7_DECISION_MEMO.md",
            ),
            mattercu_target_module="mattercu.cu_transfer.freeknot_pairing (M2 FreeKnotPairing)",
            incremental_benefit="Clean-room mathematical implementation of GP-regularized free-knot Bayesian evidence, averaging kernels, look-elsewhere null calibration, and ESS reweighting.",
            excluded_cosmology_physics=(
                "Matter power spectrum P(k) knots",
                "Cosmological distance-redshift kernels",
            ),
        ),
    )


def module_ownership_map() -> dict[str, str]:
    """Explicit Issue ownership preventing duplicate frameworks across MatterCU."""
    return {
        "M0_transfer_audit_and_provenance": "#3 / #7 / #9 + mattercu.cu_transfer.audit",
        "M1_pairing_ad": "#25 SIS (symmetry & gap kernel) + #3 DualArray (tangents) + mattercu.cu_transfer.pairing_ad",
        "M2_freeknot_pairing": "#14 / #16 / #24 MPF (identifiability) + #25 SIS + mattercu.cu_transfer.freeknot_pairing",
        "M3_quantum_zoom": "#10 / #15 FeshbachSchur + #16 ED/DMFT + #25 phase coherence + mattercu.cu_transfer.quantum_zoom",
        "M4_active_discovery": "#17 GP/OOD + #19 SC0 splits + #23 AAC + #24 MPF + mattercu.cu_transfer.active_discovery",
        "M5_pilots_sc3_sc4": "#18 SC3/SC4 + #25 core SC physics + abinitio_la3ni2o7_phy_summary.json",
    }


def default_fidelity_budgets() -> tuple[FidelityErrorBudget, ...]:
    """Matched-observable compute & error contracts; solvers are NOT one monotonic accuracy ladder."""
    return (
        FidelityErrorBudget(
            fidelity_id="LF_bilayer_rpa_8x8",
            method_name="Coarse 8x8 symmetry-blocked bilayer RPA pairing solver",
            validity_domain="Weak-to-intermediate paramagnetic coupling (U_eff * chi0 < 0.90)",
            target_observable="Leading lambda_pair(T=60K) dimensionless eigenvalue",
            matched_accuracy_tol=5e-2,
            max_memory_mb=64.0,
            max_wall_s=5.0,
            not_monotonic_hierarchy_note="Coarse vs fine RPA share the same physical approximation; neither captures strong-coupling Mott physics.",
        ),
        FidelityErrorBudget(
            fidelity_id="HF_bilayer_rpa_16x16",
            method_name="Refined 16x16 symmetry-blocked bilayer RPA pairing solver",
            validity_domain="Weak-to-intermediate paramagnetic coupling (U_eff * chi0 < 0.90)",
            target_observable="Leading lambda_pair(T=60K) dimensionless eigenvalue",
            matched_accuracy_tol=1e-4,
            max_memory_mb=256.0,
            max_wall_s=20.0,
            not_monotonic_hierarchy_note="Discrete k-mesh convergence within RPA only; NOT comparable directly to cluster ED pair binding or EPC Eliashberg.",
        ),
        FidelityErrorBudget(
            fidelity_id="ED_kanamori_cluster_dimer",
            method_name="2-site 2-orbital Kanamori exact diagonalization (N_modes <= 6)",
            validity_domain="Exact local multiplet & short-range correlation on finite dimer",
            target_observable="Exploratory pair-binding energy & <S1.S2> correlation",
            matched_accuracy_tol=1e-10,
            max_memory_mb=256.0,
            max_wall_s=10.0,
            not_monotonic_hierarchy_note="Finite-cluster ground-state gap is NOT directly convertible into macroscopic Tc or RPA lambda_pair.",
        ),
    )


def summarize_m0_audit() -> dict[str, Any]:
    return {
        "transfer_matrix": [entry.to_dict() for entry in universe_cu_transfer_matrix()],
        "ownership_map": module_ownership_map(),
        "fidelity_budgets": [b.to_dict() for b in default_fidelity_budgets()],
    }
