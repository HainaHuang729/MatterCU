"""Issue #30 test suite: MatterCU Gravity-Inspired Quantum Many-Body Solver (GQMC)."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

from mattercu.contracts.gqmc import (
    GQMCPilotReport,
    GQMCStageCheck,
    compute_gqmc_scientific_hash,
)
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.gqmc import (
    ContinuousHubbardHMC,
    HubbardDQMCSolver,
    audit_gqmc_capabilities,
    build_2d_hubbard_kinetic,
    compute_exact_free_fermion_green,
    compute_exact_free_fermion_unequal_green,
    default_gqmc_pilot_spec,
    exact_grand_canonical_ed_reference,
    run_gq3_long_range_kernel_benchmark,
    run_gq4_low_rank_green_audit,
    run_issue30_gqmc_pilot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gqmc_contracts_zero_numpy_and_anti_overclaim_guards() -> None:
    """Ensure contracts/gqmc.py stays Layer-0 pure, enforces overclaim guards, and strips timing keys."""
    contract_path = REPO_ROOT / "src" / "mattercu" / "contracts" / "gqmc.py"
    tree = ast.parse(contract_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint({"numpy", "scipy", "matplotlib", "h5py"})

    spec = default_gqmc_pilot_spec()
    base_kwargs = dict(
        experiment_id=spec.run_id,
        code_commit="test",
        input_spec_sha256=spec.spec_sha256(),
        spec=spec,
        audit_gq0={},
        ed_vs_dqmc_gq0={},
        incremental_updates_gq1={},
        hmc_gq2={},
        long_range_fft_gq3={},
        low_rank_audit_gq4={},
        scaling_and_sign_gq5_gq6={},
        checks=(
            GQMCStageCheck(
                check_id="c0",
                stage_id="GQ0",
                category="baseline",
                description="ok",
                passed=True,
                tolerance=1e-6,
                residual=0.0,
            ),
        ),
        stage_labels={"GQ0_ed_and_dqmc_reference": "baseline"},
    )
    with pytest.raises(ProvenanceViolationError, match="sign problem"):
        GQMCPilotReport(**base_kwargs, claims_fmm_or_gpu_eliminates_sign_problem=True)
    with pytest.raises(ProvenanceViolationError, match="real electron dynamics"):
        GQMCPilotReport(**base_kwargs, claims_imaginary_or_hmc_time_is_real_dynamics=True)
    with pytest.raises(ProvenanceViolationError, match="room-temperature Tc"):
        GQMCPilotReport(**base_kwargs, claims_toy_model_solves_real_material_tc=True)

    rep_a = GQMCPilotReport(
        **base_kwargs,
        runtime_telemetry={"wall_time_s": 1.23, "peak_rss_mb": 100.0},
    )
    rep_b = GQMCPilotReport(
        **{
            **base_kwargs,
            "ed_vs_dqmc_gq0": {"wall_time_s": 9.99, "ess_pair_sf_per_second": 42.0},
            "long_range_fft_gq3": {"direct_wall_s": 0.1, "fft_wall_s": 0.02, "fft_faster_than_direct": True},
        },
        runtime_telemetry={"wall_time_s": 88.8, "peak_rss_mb": 512.0},
    )
    assert rep_a.scientific_payload_sha256 == rep_b.scientific_payload_sha256


def test_gq0_udt_free_fermion_atomic_and_2x2_ed() -> None:
    """Verify GQ0 U=0 beta=20 UDT, t=0 atomic limit, and 2x2 finite-T ED + half-filling Shiba."""
    k_mat, _, _ = build_2d_hubbard_kinetic(4, 4, t=1.0, boundary="pbc")
    s_u0 = HubbardDQMCSolver(4, 4, t=1.0, U=0.0, mu=-0.5, beta=20.0, dtau=0.05, n_wrap=10)
    f0 = np.ones((s_u0.n_slices, 16), dtype=np.float64)
    g_w0, _, _ = s_u0.reconstruct_working_green_at_slice(f0, s_u0.n_slices - 1, +1)
    g_eq_num = s_u0._to_symmetric_green(g_w0)
    g_eq_exact = compute_exact_free_fermion_green(k_mat, mu=-0.5, beta=20.0)
    assert float(np.max(np.abs(g_eq_num - g_eq_exact))) <= 1e-12

    chi_u0_num = s_u0.measure_pair_susceptibility(f0)
    chi_u0_exact = float(
        sum(
            0.05
            / 16.0
            * np.sum(
                compute_exact_free_fermion_unequal_green(k_mat, mu=-0.5, beta=20.0, tau=l_idx * 0.05) ** 2
            )
            for l_idx in range(s_u0.n_slices)
        )
    )
    assert abs(chi_u0_num - chi_u0_exact) <= 1e-12

    s_at = HubbardDQMCSolver(
        2,
        1,
        t=0.0,
        U=-4.0,
        mu=-2.0,
        beta=1.0,
        dtau=0.05,
        n_wrap=5,
        boundary="obc",
        double_bond_convention="obc",
    )
    at_mc = s_at.run_multichain(
        seeds=(11, 22, 33, 44), n_warmup_sweeps=30, n_meas_sweeps=90, update_strategy="sherman_morrison_rank1"
    )
    docc_exact = 1.0 / (2.0 * (1.0 + math.exp(-1.0 * 4.0 / 2.0)))
    assert abs(at_mc["observables"]["double_occupancy"]["mean"] - docc_exact) <= max(
        3.5 * at_mc["observables"]["double_occupancy"]["mcse"], 0.02
    )

    ed_doped = exact_grand_canonical_ed_reference(
        2, 2, t=1.0, U=-4.0, mu=-2.6, beta=2.0, boundary="pbc", double_bond_convention="pbc_unique_edges"
    )
    ed_half = exact_grand_canonical_ed_reference(
        2, 2, t=1.0, U=-4.0, mu=-2.0, beta=2.0, boundary="pbc", double_bond_convention="pbc_unique_edges"
    )
    assert abs(ed_half["pair_structure_factor"] - ed_half["cdw_staggered_sf"]) <= 1e-12

    s2 = HubbardDQMCSolver(
        2,
        2,
        t=1.0,
        U=-4.0,
        mu=-2.6,
        beta=2.0,
        dtau=0.05,
        n_wrap=5,
        boundary="pbc",
        double_bond_convention="pbc_unique_edges",
    )
    mc2 = s2.run_multichain(
        seeds=(101, 202, 303, 404),
        n_warmup_sweeps=40,
        n_meas_sweeps=120,
        update_strategy="woodbury_delayed_gemm",
        delay_k=4,
        measure_susceptibility=True,
        ed_reference=ed_doped,
        trotter_budget_map={
            "density": 0.04,
            "double_occupancy": 0.03,
            "energy_per_site": 0.12,
            "grand_energy_per_site": 0.04,
            "pair_structure_factor": 0.06,
            "cdw_staggered_sf": 0.06,
            "pair_susceptibility": 0.12,
        },
    )
    for k, v in mc2["observables"].items():
        if v.get("within_budget") is not None:
            assert v["within_budget"] is True, f"2x2 observable {k} exceeded budget: {v}"


def test_gq1_incremental_update_exact_parity_and_drift() -> None:
    """Verify exact RNG-locked parity across full UDT, rank-1 SM, and Woodbury delayed GEMM."""
    runs = {}
    for strat in ("full_recompute", "sherman_morrison_rank1", "woodbury_delayed_gemm"):
        solver = HubbardDQMCSolver(
            2,
            2,
            t=1.0,
            U=-4.0,
            mu=-2.6,
            beta=2.0,
            dtau=0.05,
            n_wrap=5,
            boundary="pbc",
            double_bond_convention="pbc_unique_edges",
        )
        runs[strat] = solver.run_single_chain(
            seed=17,
            n_warmup_sweeps=4,
            n_meas_sweeps=8,
            update_strategy=strat,
            delay_k=4,
            record_parity_trace=True,
        )
    assert np.array_equal(
        runs["full_recompute"]["final_fields"], runs["sherman_morrison_rank1"]["final_fields"]
    )
    assert np.array_equal(
        runs["full_recompute"]["final_fields"], runs["woodbury_delayed_gemm"]["final_fields"]
    )
    assert (
        float(
            np.max(
                np.abs(
                    runs["full_recompute"]["final_green_sym"]
                    - runs["sherman_morrison_rank1"]["final_green_sym"]
                )
            )
        )
        <= 1e-11
    )
    assert (
        float(
            np.max(
                np.abs(
                    runs["full_recompute"]["final_green_sym"]
                    - runs["woodbury_delayed_gemm"]["final_green_sym"]
                )
            )
        )
        <= 1e-11
    )
    assert runs["sherman_morrison_rank1"]["chain_result"].max_green_drift < 1e-9
    assert runs["woodbury_delayed_gemm"]["chain_result"].max_green_drift < 1e-9


def test_gq2_hmc_force_and_integrator_reversibility() -> None:
    """Verify continuous HS HMC analytical gradient vs FD and exact Leapfrog/Omelyan reversibility."""
    hmc = ContinuousHubbardHMC(
        2,
        2,
        t=1.0,
        U=-4.0,
        mu=-2.6,
        beta=2.0,
        dtau=0.10,
        n_wrap=5,
        boundary="pbc",
        double_bond_convention="pbc_unique_edges",
    )
    rng = np.random.default_rng(77)
    phi = 0.2 * rng.standard_normal((hmc.n_slices, hmc.n_sites))
    assert hmc.check_force_against_fd(phi, eps=1e-6) <= 1e-7

    lf = hmc.run_hmc(seed=2026, integrator="leapfrog", step_size=0.08, n_steps=8, n_warmup=10, n_traj=20)
    om = hmc.run_hmc(seed=2026, integrator="omelyan", step_size=0.12, n_steps=5, n_warmup=10, n_traj=20)
    assert lf["reversibility_max_phi_err"] <= 1e-10
    assert om["reversibility_max_phi_err"] <= 1e-10


def test_gq3_fft_and_gq4_low_rank_honesty() -> None:
    """Verify GQ3 2D FFT screened Coulomb parity and GQ4 metallic high-rank counterexample."""
    gq3 = run_gq3_long_range_kernel_benchmark(sizes=(8, 16, 32))
    assert gq3["status"] == "validated_optimization"
    assert gq3["max_parity_err"] <= 1e-12

    gq4 = run_gq4_low_rank_green_audit()
    assert gq4["status"] == "research_hypothesis"
    assert len(gq4["regimes"]) == 3
    assert gq4["regimes"][0]["offdiag_16x16_rank_1e4"] >= 14


def test_gqmc_pilot_cache_h5_cli_replay_and_sealed_archive(tmp_path: Path) -> None:
    """Verify TaskStore cache replay, HDF5 export, CLI audit/dry-run/compare-scientific, and sealed archive."""
    single_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }

    audit = audit_gqmc_capabilities()
    assert audit["external_solvers"]["SmoQyDQMC.jl"]["installed"] is False

    cli_audit = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "gqmc", "audit", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_audit.stdout)["audit_version"] == "gq0_v1"

    cli_dry = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "gqmc", "run", "--dry-run", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_payload = json.loads(cli_dry.stdout)
    assert dry_payload["mode"] == "dry_run"
    assert dry_payload["experiment_id"] == "issue30_gqmc_bounded_pilot_v1"

    h5_path = tmp_path / "gqmc_raw.h5"
    cold = run_issue30_gqmc_pilot(cache_dir=tmp_path / "gqmc_cache", out_h5=h5_path)
    warm = run_issue30_gqmc_pilot(cache_dir=tmp_path / "gqmc_cache")
    assert len(cold.checks) == 7
    assert all(c.passed for c in cold.checks)
    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert cold.runtime_telemetry["all_stages_cached"] is False
    assert warm.runtime_telemetry["all_stages_cached"] is True

    with h5py.File(h5_path, "r") as f:
        assert f.attrs["scientific_payload_sha256"] == cold.scientific_payload_sha256
        assert f["gq0_dtau_ladder/dtau"].shape == (3,)
        assert f["gq4_svd_spectra/metallic_u0_mu-0p5"].shape == (16,)
        assert f["gq6_sign_decay/mean_sign"].shape == (4,)

    cold_json = tmp_path / "cold.json"
    cold_json.write_text(json.dumps(cold.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rep = subprocess.run(
        [
            sys.executable,
            "-m",
            "mattercu.cli",
            "gqmc",
            "run",
            "--compare-scientific",
            str(cold_json),
        ],
        cwd=REPO_ROOT,
        env=single_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "replay_match=True" in rep.stdout

    # Sealed archive cross-check (tolerant across macOS Accelerate vs Linux OpenBLAS)
    arch_path = REPO_ROOT / "benchmarks" / "results" / "issue30_gqmc_pilot_summary.json"
    fig_path = REPO_ROOT / "benchmarks" / "results" / "fig28_issue30_gqmc_pilot.png"
    assert arch_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    assert len(arch["checks"]) == 7
    assert all(c["passed"] for c in arch["checks"])
    assert compute_gqmc_scientific_hash(arch) == arch["scientific_payload_sha256"]
    assert arch["claims_fmm_or_gpu_eliminates_sign_problem"] is False
    assert arch["claims_imaginary_or_hmc_time_is_real_dynamics"] is False
    assert arch["claims_toy_model_solves_real_material_tc"] is False
    assert np.isclose(
        arch["scaling_and_sign_gq5_gq6"]["repulsive_doped_sign_decay"][-1]["mean_sign"],
        cold.scaling_and_sign_gq5_gq6["repulsive_doped_sign_decay"][-1]["mean_sign"],
        atol=1e-4,
    )
    assert np.isclose(
        arch["ed_vs_dqmc_gq0"]["dtau_ladder"][1]["result"]["observables"]["pair_structure_factor"]["mean"],
        cold.ed_vs_dqmc_gq0["dtau_ladder"][1]["result"]["observables"]["pair_structure_factor"]["mean"],
        atol=1e-4,
    )
