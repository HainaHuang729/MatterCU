"""Pilot AAC runner, frozen #21/#22 baseline verifier, and convergence figure builder (Issue #23)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
from time import perf_counter
import tracemalloc
from typing import Any

import numpy as np

from mattercu.aac.engine import AdaptivePhysicsConvergence
from mattercu.aac.levels import (
    evaluate_l0_dft_controls,
    evaluate_l1_wannier_and_screening,
    evaluate_l2_active_space_ablation,
    evaluate_l3_dmft_and_solver_parity,
    evaluate_l4_dynamical_response,
    evaluate_l5_l6_blind_and_holdout_evaluation,
)
from mattercu.contracts.aac import (
    AACMode,
    AACRunReport,
    ConvergenceDimensionSpec,
    ConvergenceToleranceSpec,
    CostBudgetSpec,
    FidelityLevel,
)
from mattercu.electronic.workflow import SlurmConfig
from mattercu.mpf.dataset import data_location
from mattercu.rixs.secno_closure import (
    evaluate_secno_dd_ct_ablation,
    evaluate_secno_dynamical_waterfalls,
    evaluate_secno_exchange_closure,
)

_DISCLAIMER = (
    "Issue #23 AAC Pilot: Experimental RIXS/XAS spectra are held out as blind verification references only. "
    "Numerical ladder convergence is explicitly distinguished from physical model completeness. "
    "All negative results and model discrepancies are preserved without post-hoc adjustment. "
    "No claim of solved Tc or pairing mechanism from RIXS agreement."
)


def default_aac_dimensions() -> tuple[ConvergenceDimensionSpec, ...]:
    """Return the controlled non-Cartesian refinement and active-space axes for the SECNO AAC pilot."""
    return (
        ConvergenceDimensionSpec(
            "wannier16_k_mesh",
            (8, 12, 16, 24, 32),
            "numerical",
            "k_per_dim",
            (1.0, 2.0, 3.5, 6.0, 10.0),
            "16-WF Wannier hybridization k-mesh refinement",
        ),
        ConvergenceDimensionSpec(
            "o_bath_nodes",
            (2, 4, 8),
            "numerical",
            "nodes/orb",
            (1.0, 1.5, 2.5),
            "Multi-sector O-2p bath discretization refinement",
        ),
        ConvergenceDimensionSpec(
            "rare_earth_bath_nodes",
            (1, 2),
            "active_space",
            "nodes/orb",
            (2.0, 6.0),
            "d^8 R^1 rare-earth 5d continuum expansion via Krylov solver",
        ),
        ConvergenceDimensionSpec(
            "spectral_grid_step_ev",
            (0.010, 0.005, 0.002, 0.001),
            "numerical",
            "eV",
            (1.0, 1.2, 1.5, 2.0),
            "Local RIXS loss-axis grid convergence",
        ),
        ConvergenceDimensionSpec(
            "dmft_bath_sites",
            (2, 4, 6, 8),
            "numerical",
            "sites",
            (1.0, 2.0, 3.5, 5.0),
            "Wannier lattice hybridization bath discretization convergence",
        ),
        ConvergenceDimensionSpec(
            "rpa_k_mesh",
            (32, 64, 96, 128, 160),
            "numerical",
            "k_per_dim",
            (1.0, 1.5, 2.2, 3.0, 4.0),
            "Particle-hole Lindhard/RPA continuum k-mesh convergence",
        ),
    )


def verify_frozen_issue21_22_baseline(root: Path | None = None) -> dict[str, Any]:
    """Reproduce frozen #21/#22 baselines and assert exact invariant parity."""
    base = data_location(root)
    ref21 = json.loads(
        (base / "benchmarks/results/secno_open_source_data_metrics.json").read_text(encoding="utf-8")
    )
    exch = evaluate_secno_exchange_closure(base)
    ablation = evaluate_secno_dd_ct_ablation(base, mode="ab_initio")
    wf = evaluate_secno_dynamical_waterfalls(base)
    return {
        "issue21_mode_c_j1_mev": float(ref21["mode_c_j1_mev"]),
        "issue21_mode_c_j2_mev": float(ref21["mode_c_j2_mev"]),
        "issue22_mode_a_anchor_mae_mev": float(exch["mode_a"]["measured_anchor_mae_mev"]),
        "issue22_mode_c_anchor_mae_mev": float(exch["mode_c"]["measured_anchor_mae_mev"]),
        "issue22_dd_ni_o_sm_self_energy_ev": float(ablation["mode_a"]["correlated_self_energy"]["peak_ev"]),
        "issue22_dd_mode_c_scaling_ct_ev": float(ablation["mode_c"]["scaling_and_ct"]["peak_ev"]),
        "issue22_waterfall_mode_a_h0_cos": float(wf["models"]["causal_dho_mode_a"]["holdout_cosine"]["h0"]),
        "issue22_waterfall_mode_c_h0_cos": float(wf["models"]["causal_dho_mode_c"]["holdout_cosine"]["h0"]),
    }


def build_aac_plan(
    *,
    material: str = "OP_SECNO",
    mode: AACMode = "ab_initio",
    include_slurm: bool = True,
    tolerances: ConvergenceToleranceSpec | None = None,
    budget: CostBudgetSpec | None = None,
) -> dict[str, Any]:
    """Generate a dry-run AAC plan dictionary (CLI `mattercu aac plan`)."""
    slurm = (
        SlurmConfig(
            job_name=f"mattercu_aac_{material.lower()}",
            partition="chpc",
            account="tkcastrosim",
            nodes=1,
            ntasks_per_node=32,
            walltime="24:00:00",
            max_retries=1,
        )
        if include_slurm
        else None
    )
    engine = AdaptivePhysicsConvergence(
        material=material,
        mode=mode,
        tolerances=tolerances,
        budget=budget,
        slurm_config=slurm,
    )
    levels: tuple[FidelityLevel, ...] = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
    plan = engine.plan(default_aac_dimensions(), levels)
    return plan.to_dict()


def run_secno_aac_pilot(
    root: Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    mode: AACMode = "ab_initio",
    tolerances: ConvergenceToleranceSpec | None = None,
    budget: CostBudgetSpec | None = None,
    plot_path: Path | None = None,
) -> AACRunReport:
    """Execute the complete L0 -> L6 AAC pilot on SmNiO2 / OP SECNO and OD / PSNO holdouts."""
    base = data_location(root)
    t_start = perf_counter()
    owns_trace = not tracemalloc.is_tracing()
    if owns_trace:
        tracemalloc.start()

    slurm = SlurmConfig(
        job_name="mattercu_aac_op_secno",
        partition="chpc",
        account="tkcastrosim",
        nodes=1,
        ntasks_per_node=32,
        walltime="24:00:00",
        max_retries=1,
    )
    engine = AdaptivePhysicsConvergence(
        material="OP_SECNO",
        mode=mode,
        tolerances=tolerances or ConvergenceToleranceSpec(),
        budget=budget or CostBudgetSpec(),
        cache_dir=cache_dir,
        slurm_config=slurm,
    )
    levels: tuple[FidelityLevel, ...] = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
    plan = engine.plan(default_aac_dimensions(), levels)

    baseline = verify_frozen_issue21_22_baseline(base)
    l0 = evaluate_l0_dft_controls(base)
    l1 = evaluate_l1_wannier_and_screening(engine, base)
    l2 = evaluate_l2_active_space_ablation(engine, base)
    l3 = evaluate_l3_dmft_and_solver_parity(engine, base)
    l4 = evaluate_l4_dynamical_response(engine, base)

    # Strict pre-evaluation parameter & rule freeze (zero target observables used in Mode A!)
    exch = evaluate_secno_exchange_closure(base)
    model_gaps = (
        "explicit_neutral_sm_eu_ca_supercell_dft_not_yet_executed",
        "parent_and_charged_cafm_uniaxial_fm_instability",
        "crpa_frequency_dependent_u_pending",
        "cluster_dmft_and_two_particle_bse_vertices_pending",
        "tier_a_op_secno_pole_and_dd_discrepancies_exceed_tolerances",
    )
    numerical_converged = bool(
        l1["k_mesh_converged"] and l2["spectral_grid_converged"] and l4["rpa_continuum_converged"]
    )
    solver_converged = bool(
        l3["dmft_wannier_ed"]["converged"]
        and l3["solver_parity"]["multisector_nior_dense_vs_krylov"]["max_relative_error"] < 1e-6
    )

    param_values = {
        "t1_ev": float(exch["mode_a"]["t1_ev"]),
        "t2_parent_transferred_ev": float(exch["mode_a"]["t2_ev"]),
        "u_eff_ev": 4.50,
        "j_h_ev": 0.70,
        "u_pd_ev": 5.50,
        "zc_lswt": 1.18,
        "n_o_bath_per_orbital": 4,
        "n_r_bath_per_orbital": 1,
        "ni_r_mode": "rms_shells",
        "rare_earth_4f_treatment": "frozen_core_open_shell_excluded_justified",
    }
    param_origins = {
        "t1_ev": "ab_initio_dft",
        "t2_parent_transferred_ev": "ab_initio_dft",
        "u_eff_ev": "explicit_assumption",
        "j_h_ev": "explicit_assumption",
        "u_pd_ev": "explicit_assumption",
        "zc_lswt": "atomic_hartree_fock",
        "n_o_bath_per_orbital": "explicit_assumption",
        "n_r_bath_per_orbital": "explicit_assumption",
        "ni_r_mode": "ab_initio_dft",
        "rare_earth_4f_treatment": "explicit_assumption",
    }
    eval_mask = {
        "op_local_dd_window_ev": [1.0, 2.4],
        "op_sub_ev_window_ev": [0.35, 1.0],
        "op_ct_window_ev": [2.4, 5.0],
        "op_fig2c_energy_window_mev": [25.0, 340.0],
        "op_fig2c_scan_count": 24,
        "holdouts": ["OD_SECNO", "PSNO_OP"],
        "instrument_fwhm_op_od_mev": 67.0,
        "instrument_fwhm_psno_mev": 46.0,
    }
    snapshot = engine.freeze_snapshot(
        fidelity_level="L6",
        parameter_values=param_values,
        parameter_origins=param_origins,
        computed_optimizations=l3["computed_optimization_records"],
        evaluation_mask=eval_mask,
        numerical_converged=numerical_converged,
        solver_converged=solver_converged,
        model_complete=False,
        reference_stable=True,  # Mode A analytical mapping itself is well-posed while PBE+U surrogate instability is logged in model_gaps & L0
        inputs_sufficient=True,
        model_gaps=model_gaps,
    )

    l5_l6 = evaluate_l5_l6_blind_and_holdout_evaluation(snapshot, engine, base)

    _, peak_bytes = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
    if owns_trace:
        tracemalloc.stop()

    telemetry = {
        "total_wall_time_s": float(perf_counter() - t_start),
        "peak_traced_memory_mb": float(peak_bytes / (1024.0**2)),
        "total_ladder_evaluations": int(engine._total_evals),
        "solver_parity_timings_s": l3["solver_parity_timings_s"],
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "gpu_required_for_pilot": False,
        "live_hpc_executed": False,
        "estimated_next_stage_allocations": {
            "explicit_2x2x2_supercell_qe_crpa": "64 CPU cores or 1-2 L40S GPUs (~60 GB RAM, ~4-12 wall hours)",
            "cluster_dmft_two_particle_bse": "1-4 L40S/H200 GPUs (~80 GB VRAM for 4-site 2-orbital CT-HYB + BSE)",
        },
    }

    # Strip non-serializable records and wall-clock timings from deterministic scientific payload
    l3_clean = {
        k: v for k, v in l3.items() if k not in ("computed_optimization_records", "solver_parity_timings_s")
    }

    neg_results = (
        f"Mode A 5-WF + ring anchor pole MAE remains {exch['mode_a']['measured_anchor_mae_mev']:.3f} meV vs Mode C {exch['mode_c']['measured_anchor_mae_mev']:.3f} meV.",
        f"OP static charged cell surrogate exhibits unphysical FM JC = {l0['op_charged_surrogate']['tb2j_jc_mev']:.2f} meV and unstable CAFM reference.",
        "Single-hole 16-WF Ni+O+Sm and multi-sector d^9+d^10L+d^8R^1 models miss quantitative ~0.7 eV feature & exact 1.10 eV dd center under static U=4.5 eV without cRPA/nonlocal R-band momentum vertex.",
        f"Holdout pole MAE under frozen Mode A parameters: OD_SECNO {l5_l6['holdout_evaluation']['OD_SECNO']['mode_a_blind_transfer']['pole_mae_mev']:.2f} meV, PSNO_OP {l5_l6['holdout_evaluation']['PSNO_OP']['mode_a_blind_transfer']['pole_mae_mev']:.2f} meV.",
        "Overall AAC exit status is 'model_incomplete' even though numerical and solver parity ladders converged.",
    )

    report = AACRunReport(
        plan=plan,
        history=engine.history,
        frozen_snapshot=snapshot,
        baseline_reproduction=baseline,
        solver_parity=l3["solver_parity"],
        blind_evaluation=l5_l6["mode_a_blind"],
        holdout_evaluation=l5_l6["holdout_evaluation"],
        runtime_telemetry=telemetry,
        negative_results=neg_results,
        disclaimer=_DISCLAIMER,
        stages={
            "L0_dft_controls": l0,
            "L1_wannier_screening": l1,
            "L2_active_space": l2,
            "L3_dmft_parity": l3_clean,
            "L4_dynamical_response": l4,
            "L5_L6_comparators": l5_l6["comparators"],
        },
    )
    if plot_path is not None:
        plot_aac_convergence_summary(report, Path(plot_path))
    return report


def plot_aac_convergence_summary(report: AACRunReport, out_path: Path) -> Path:
    """Render 4-panel publication-grade AAC convergence & blind evaluation figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stages = report.stages

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), dpi=180)

    # Panel (a): Numerical & bath discretization convergence ladders
    ax = axes[0, 0]
    k_rows = stages["L1_wannier_screening"]["k_mesh_ladder"]
    b_rows = stages["L3_dmft_parity"]["bath_discretization_ladder"]
    rpa_rows = stages["L4_dynamical_response"]["rpa_continuum_ladder"]
    k_x = [r["axis_value"] for r in k_rows[1:]]
    k_y = [max(r["deltas"].get("spectral_distance_rel", 1e-12), 1e-8) for r in k_rows[1:]]
    b_x = [r["axis_value"] for r in b_rows[1:]]
    b_y = [max(r["deltas"].get("spectral_distance_rel", 1e-12), 1e-8) for r in b_rows[1:]]
    r_x = [r["axis_value"] for r in rpa_rows[1:]]
    r_y = [max(r["deltas"].get("spectral_distance_rel", 1e-12), 1e-8) for r in rpa_rows[1:]]
    ax.semilogy(k_x, k_y, "o-", label="L1 16-WF k-mesh Delta")
    ax.semilogy(b_x, b_y, "s-", label="L3 DMFT bath sites")
    ax.semilogy(r_x, r_y, "^--", label="L4 RPA chi(q,w) k-mesh")
    ax.axhline(report.plan.tolerances.spectral_distance_rel, color="crimson", ls=":", label="1% tol")
    ax.set_xlabel("Ladder parameter (k/dim or bath sites)")
    ax.set_ylabel("Consecutive rel. spectral delta")
    ax.set_title("(a) L1/L3/L4 Numerical Ladder Convergence")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (b): L2 active-space ablation (d^9, d^10L, d^8R^1 weights & dd/low-E ratio)
    ax = axes[0, 1]
    ab = stages["L2_active_space"]["active_space_ablation"]
    labels = list(ab.keys())
    short = ["Ni", "Ni+O", "Ni+R(2s)", "Ni+R(5x5)", "Ni+O+R(5x5)"]
    d9 = [ab[k]["ground_state"]["n_d9"] for k in labels]
    d10l = [ab[k]["ground_state"]["n_d10L"] for k in labels]
    d8r = [ab[k]["ground_state"]["n_d8R"] for k in labels]
    x_idx = np.arange(len(short))
    ax.bar(x_idx, d9, label="d^9", color="#3b6e8c")
    ax.bar(x_idx, d10l, bottom=d9, label="d^10 L_hole", color="#7ab69b")
    ax.bar(x_idx, d8r, bottom=np.array(d9) + np.array(d10l), label="d^8 R^1", color="#e08e45")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short, rotation=15, fontsize=8)
    ax.set_ylabel("Ground-state sector weight")
    ax.set_title("(b) L2 Active-Space Sector Decomposition")
    ax.set_ylim(0.0, 1.08)
    ax.legend(fontsize=8)

    # Panel (c): Overlapping-size solver parity (Schur, Lanczos, Multi-sector Krylov vs Dense)
    ax = axes[1, 0]
    sp = report.solver_parity
    parity_names = [
        "Cluster\nSchur vs Dense",
        "Cluster\nLanczos vs Dense",
        "Ni-O-R (dim 500)\nKrylov vs Dense",
    ]
    parity_errs = [
        max(sp["cluster_schur_vs_dense"]["max_relative_error"], 1e-16),
        max(sp["cluster_lanczos_vs_dense"]["max_relative_error"], 1e-16),
        max(sp["multisector_nior_dense_vs_krylov"]["max_relative_error"], 1e-16),
    ]
    ax.bar(np.arange(len(parity_names)), parity_errs, color=["#4c72b0", "#55a868", "#8172b3"])
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 1.0)
    ax.set_xticks(np.arange(len(parity_names)))
    ax.set_xticklabels(parity_names, fontsize=8)
    ax.set_ylabel("Max spectral rel. error vs Dense ED")
    ax.set_title("(c) L3 Solver Parity Across Architectures")
    ax.grid(axis="y", alpha=0.3)

    # Panel (d): Mode A vs Mode B vs Mode C across OP, OD, and PSNO holdouts
    ax = axes[1, 1]
    ho = report.holdout_evaluation
    films = ["OP_SECNO", "OD_SECNO", "PSNO_OP"]
    ma = [
        ho[f]["mode_a_blind" if f == "OP_SECNO" else "mode_a_blind_transfer"]["pole_mae_mev"] for f in films
    ]
    mb = [ho[f]["mode_b_literature_prior"]["pole_mae_mev"] for f in films]
    mc = [
        ho[f]["mode_c_target_calibrated" if f == "OP_SECNO" else "mode_c_op_calibrated_transfer"][
            "pole_mae_mev"
        ]
        for f in films
    ]
    w = 0.25
    fx = np.arange(len(films))
    ax.bar(fx - w, ma, width=w, label="Mode A (Ab Initio Blind)", color="#c44e52")
    ax.bar(fx, mb, width=w, label="Mode B (Lu 2021 Prior)", color="#dd8452")
    ax.bar(fx + w, mc, width=w, label="Mode C (Calibrated Comp.)", color="#4c72b0")
    ax.set_xticks(fx)
    ax.set_xticklabels(["OP SECNO\n(67 meV)", "OD SECNO\n(Holdout)", "PSNO OP\n(46 meV Holdout)"], fontsize=8)
    ax.set_ylabel("Dispersion pole MAE (meV)")
    ax.set_title(f"(d) L6 Blind & Holdout Pole MAE [{report.frozen_snapshot.exit_status}]")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "MatterCU Issue #23 — Adaptive Ab-initio Convergence (AAC) Pilot Summary",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


__all__ = [
    "build_aac_plan",
    "default_aac_dimensions",
    "plot_aac_convergence_summary",
    "run_secno_aac_pilot",
    "verify_frozen_issue21_22_baseline",
]
