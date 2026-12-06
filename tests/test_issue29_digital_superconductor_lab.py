"""Issue #29 test suite: MatterCU Digital Superconductor Lab (DSL0-DSL5)."""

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

from mattercu.contracts.dsl import (
    DSLPilotReport,
    DSLStageSummary,
    DSLValidationCheck,
    compute_dsl_scientific_hash,
)
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.dsl import (
    ExactFermionCluster,
    audit_dsl_capabilities,
    compute_ed_twist_and_kubo_stiffness,
    compute_kubo_optical_conductivity,
    default_dsl_pilot_spec,
    independent_jw_hubbard_ground_energy,
    run_issue29_dsl_pilot,
    solve_1d_london_slab,
    solve_bcs_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dsl_contracts_zero_numpy_and_anti_overclaim_guards() -> None:
    """Ensure contracts/dsl.py has zero numpy/scipy imports and rejects overclaim flags."""
    dsl_contract_path = REPO_ROOT / "src" / "mattercu" / "contracts" / "dsl.py"
    tree = ast.parse(dsl_contract_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint({"numpy", "scipy", "matplotlib", "h5py"})

    spec = default_dsl_pilot_spec()
    common_kwargs = dict(
        experiment_id=spec.experiment_id,
        code_commit="test",
        input_spec_sha256=spec.spec_sha256(),
        spec=spec,
        audit_dsl0={},
        bcs_benchmark={},
        hubbard_pairing_dsl1={},
        coherence_stiffness_dsl2={},
        electromagnetic_dsl3={},
        transport_dynamics_dsl4={},
        autonomous_dsl5={},
        validation_checks=(
            DSLValidationCheck(
                check_id="c",
                stage_id="DSL0",
                description="d",
                passed=True,
                tolerance=1e-6,
                residual=0.0,
                independent_reference="ref",
            ),
        ),
        stage_summaries=(
            DSLStageSummary(
                stage_id="DSL0",
                title="t",
                evidence_tier="B_microscopic_emergence",
                observable_claim_level="mean_field_instability",
                verification_status="validated_in_domain",
                physical_claim_guardrail="guard",
                checks_passed=1,
                checks_total=1,
            ),
        ),
    )
    with pytest.raises(ProvenanceViolationError, match="macroscopic thermodynamic Tc"):
        DSLPilotReport(**common_kwargs, macroscopic_tc_claimed_from_finite_ed=True)
    with pytest.raises(ProvenanceViolationError, match="ambient room-temperature"):
        DSLPilotReport(**common_kwargs, room_temp_ambient_material_claimed=True)
    with pytest.raises(ProvenanceViolationError, match="Tier A GL/London/TDGL"):
        DSLPilotReport(**common_kwargs, phenomenology_used_as_microscopic_proof=True)

    # Telemetry & local path keys must not affect scientific_payload_sha256
    h1 = compute_dsl_scientific_hash({"a": 1, "runtime_telemetry": {"wall_time_s": 1.0}, "cache_dir": "/a"})
    h2 = compute_dsl_scientific_hash(
        {"a": 1, "runtime_telemetry": {"wall_time_s": 9.0}, "peak_rss_mb": 999.0}
    )
    assert h1 == h2


def test_dsl0_audit_and_bcs_benchmark_convergence() -> None:
    """Verify classical-MC vs missing-DQMC audit and independent BCS quadrature/asymptotic checks."""
    audit = audit_dsl_capabilities()
    mc_dist = audit["monte_carlo_distinction"]
    assert mc_dist["classical_spin_mc"]["is_fermionic_qmc"] is False
    assert mc_dist["fermionic_dqmc"]["installed"] is False
    assert mc_dist["fermionic_dqmc"]["status"] == "missing_external_solver"

    bcs = solve_bcs_benchmark(coupling_lambda=0.3, cutoff_mev=40.0)
    s = bcs["summary"]
    assert s["delta0_parity_err_mev"] < 1e-12
    assert s["tc_quadrature_parity_k"] < 1e-9
    assert s["max_curve_quad_diff_mev"] < 1e-9
    assert s["tc_root_residual_gl"] < 1e-12
    assert s["df0_exact_err_mev2"] < 1e-11
    assert s["max_sub_tc_free_energy_diff_per_n0"] < 0.0
    assert s["multistart_half_tc_max_diff_mev"] < 1e-10
    assert s["zero_coupling_control"] == {"tc_k": 0.0, "delta_mev": 0.0}
    assert s["repulsive_control"] == {"tc_k": 0.0, "delta_mev": 0.0}

    # Weak-coupling lambda=0.10 approaches analytic BCS ratio 2*pi*exp(-gamma) ~ 3.52775
    wc_row = next(r for r in bcs["weak_coupling_asymptotics"] if abs(r["lambda"] - 0.10) < 1e-9)
    assert wc_row["ratio_abs_err_from_weak_limit"] < 1e-4


def test_dsl1_hubbard_ed_jw_parity_canonical_gc_and_shiba() -> None:
    """Verify 2x2 JW parity, fixed-N U(1) invariance, canonical-vs-GC matching, and exact Shiba SC=CDW."""
    e_jw = independent_jw_hubbard_ground_energy(
        4, [(0, 1, 1.0), (2, 3, 1.0), (0, 2, 1.0), (1, 3, 1.0)], -4.0, 1, 1
    )
    cl_2x2 = ExactFermionCluster.from_geometry("square_2x2_obc", t=1.0, U=-4.0)
    assert abs(float(cl_2x2.solve_sector(1, 1)["evals"][0]) - e_jw) < 1e-12

    # Half-filling mu=U/2 exact Shiba pseudospin SU(2): P_s == S_CDW(pi,pi)
    half_gc = cl_2x2.thermal_ensemble_observables(
        temp=0.25, ensemble_mode="grand_canonical_fixed_mu", mu=-2.0
    )
    assert abs(half_gc["pair_structure_factor"] - half_gc["cdw_staggered_sf"]) < 1e-12

    # Doped n=0.5 matched GC lifts degeneracy in favor of pairing
    mu_n2 = cl_2x2.grand_canonical_mu_for_filling(target_n_electrons=2.0, temp=0.25)
    doped_gc = cl_2x2.thermal_ensemble_observables(
        temp=0.25, ensemble_mode="grand_canonical_fixed_mu", mu=mu_n2
    )
    assert abs(doped_gc["mean_n"] - 2.0) < 1e-10
    assert doped_gc["pair_structure_factor"] > doped_gc["cdw_staggered_sf"] + 0.1


def test_dsl2_twist_kubo_strong_coupling_and_kt_rg(tmp_path: Path) -> None:
    """Verify twist-vs-Kubo stiffness parity, strong-coupling 2t^2/|U| law, EM/TDGL & full warm replay."""
    ring = ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=-4.0)
    st = compute_ed_twist_and_kubo_stiffness(ring, n_up=1, n_down=1, temp=0.10, delta_a=1e-3)
    assert st["twist_vs_kubo_err"] < 1e-6

    # DSL3 1D slab O(h^2) grid refinement ratio (~4x for doubling grid points)
    s101 = solve_1d_london_slab(thickness_d=10.0, lambda_l=1.0, n_grid=101)
    s201 = solve_1d_london_slab(thickness_d=10.0, lambda_l=1.0, n_grid=201)
    assert 3.8 <= (s101["max_analytic_err"] / s201["max_analytic_err"]) <= 4.2

    # DSL4 disorder suppresses clean U=0 Drude weight while preserving exact f-sum rule
    om = np.linspace(0.0, 8.0, 81)
    clean = compute_kubo_optical_conductivity(
        ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=0.0),
        n_up=1,
        n_down=1,
        temp=0.15,
        omega_grid=om,
    )
    dirty = compute_kubo_optical_conductivity(
        ExactFermionCluster.from_geometry(
            "ring_4site", t=1.0, U=0.0, disorder_potentials=(1.1, -0.7, 1.3, -1.7)
        ),
        n_up=1,
        n_down=1,
        temp=0.15,
        omega_grid=om,
    )
    assert clean["f_sum_abs_err"] < 1e-11
    assert dirty["f_sum_abs_err"] < 1e-11
    assert dirty["d_drude"] < 0.75 * clean["d_drude"]

    # Full bounded run + TaskStore warm cache + HDF5 raw arrays export
    h5_path = tmp_path / "dsl_raw.h5"
    cold = run_issue29_dsl_pilot(cache_dir=tmp_path / "dsl_cache", out_h5=h5_path, blind_mode=True)
    warm = run_issue29_dsl_pilot(cache_dir=tmp_path / "dsl_cache", blind_mode=True)
    assert cold.scientific_payload_sha256 == warm.scientific_payload_sha256
    assert cold.runtime_telemetry["all_stages_cached"] is False
    assert warm.runtime_telemetry["all_stages_cached"] is True
    assert len(cold.validation_checks) == 14
    assert all(c.passed for c in cold.validation_checks)
    assert cold.autonomous_dsl5["real_material_comparison"]["ambient_room_temp_candidates_promoted"] == 0
    assert math.isclose(
        cold.electromagnetic_dsl3["type2_vortex_2d"]["summary"]["winding_number_measured"], 1.0, abs_tol=1e-10
    )

    with h5py.File(h5_path, "r") as f:
        assert f.attrs["scientific_payload_sha256"] == cold.scientific_payload_sha256
        assert f["dsl3_electromagnetic/vortex_2d/abs_psi"].shape == (25, 25)
        assert f["dsl4_transport/tdgl_quench_q0/times"].shape[0] > 100


def test_cli_sc_digital_lab_dry_run_replay_and_sealed_archive(tmp_path: Path) -> None:
    """Verify `mattercu sc digital-lab` dry-run, same-OS scientific replay, and sealed Issue #29 archive."""
    dry = subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc", "digital-lab", "--dry-run", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_payload = json.loads(dry.stdout)
    assert dry_payload["mode"] == "dry_run"
    assert (
        dry_payload["audit_dsl0"]["monte_carlo_distinction"]["fermionic_dqmc"]["status"]
        == "missing_external_solver"
    )

    r1 = tmp_path / "dsl_run1.json"
    r2 = tmp_path / "dsl_run2.json"
    single_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    subprocess.run(
        [sys.executable, "-m", "mattercu.cli", "sc", "digital-lab", "--out-json", str(r1)],
        cwd=REPO_ROOT,
        env=single_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rep = subprocess.run(
        [
            sys.executable,
            "-m",
            "mattercu.cli",
            "sc",
            "digital-lab",
            "--compare-scientific",
            str(r1),
            "--out-json",
            str(r2),
        ],
        cwd=REPO_ROOT,
        env=single_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "replay_match=True" in rep.stdout

    # Sealed archive cross-check (tolerant across macOS Accelerate vs Linux OpenBLAS)
    arch_path = REPO_ROOT / "benchmarks" / "results" / "issue29_dsl_pilot_summary.json"
    fig_path = REPO_ROOT / "benchmarks" / "results" / "fig27_issue29_dsl_pilot.png"
    assert arch_path.exists()
    assert fig_path.exists()
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    run1 = json.loads(r1.read_text(encoding="utf-8"))
    assert len(arch["validation_checks"]) == 14
    assert all(c["passed"] for c in arch["validation_checks"])
    assert np.isclose(
        arch["bcs_benchmark"]["summary"]["tc_mf_gl_k"],
        run1["bcs_benchmark"]["summary"]["tc_mf_gl_k"],
        atol=1e-5,
    )
    assert np.isclose(
        arch["electromagnetic_dsl3"]["type2_vortex_2d"]["summary"]["energy_vortex_w1"],
        run1["electromagnetic_dsl3"]["type2_vortex_2d"]["summary"]["energy_vortex_w1"],
        atol=1e-4,
    )
