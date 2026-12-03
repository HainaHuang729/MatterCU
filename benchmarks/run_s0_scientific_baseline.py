"""S0 Scientific Baseline Driver: Strict Provenance Gates, Manifest Check, & <=1 meV Convergence Audit.

Reproduces the S0 (#9) + S2 (#11) gate audit locally in <5 s, writing machine-readable
verification metrics (commit, versions, hardware, negative-fixture counterexamples, and
numerical discretization convergence ONLY — never claiming numerical parity as experimental accuracy)
to `benchmarks/results/s0_scientific_baseline_audit.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import scipy

from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
    validate_prediction_config,
)
from mattercu.electronic.abinitio_params import (
    MissingMicroscopicParameterError,
    assemble_ab_initio_rixs_parameters,
)
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.rixs.evaluation import audit_rixs_numerical_convergence


def _git_head_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def run_s0_baseline_audit(root_dir: Path | None = None) -> dict:
    root = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[1]
    manifest_path = root / "data" / "benchmarks" / "chen2024_la3ni2o7_zenodo_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Numerical discretization convergence audit on deterministic NiO6 cluster solver
    cluster = NiOClusterRIXSModel(
        model_type="nio6_3d8_ct",
        crystal_field_ev=[0.35, 1.45, 1.45, 0.0, 1.30],
        zeta_3d_ev=0.083,
        zeta_2p_ev=11.51,
        edge_energy_ev=852.35,
        gamma_ev=0.30,
        F0_dd_ev=6.0,
        F2_dd_ev=9.0,
        F4_dd_ev=5.6,
        F0_dp_ev=6.8,
        F2_dp_ev=5.6,
        G1_dp_ev=4.2,
        G3_dp_ev=2.4,
        delta_ct_ev=2.5,
        v_pd_ev=[1.2, 0.7, 0.7, 1.5, 0.7],
        data_category="analytical_benchmark",
        parameter_source="fitted_model",
    )
    ein = np.array([1.0, 0.0, 0.0])
    eout = [np.array([0.0, 1.0, 0.0])]
    boltz_eigs = cluster.evals_init_ev

    def _spectrum_fn(eloss_ev: np.ndarray) -> np.ndarray:
        return cluster.compute_rixs_2d(
            [852.35],
            eloss_ev,
            ein,
            eout,
            intrinsic_fwhm_ev=0.037,
            temperature_k=20.0,
        )[0]

    conv_report = audit_rixs_numerical_convergence(
        _spectrum_fn,
        eloss_min_ev=-0.1,
        eloss_max_ev=2.5,
        grid_steps_mev=(20.0, 10.0, 5.0, 2.0, 1.0),
        peak_budget_mev=1.0,
        boltzmann_energies_ev=boltz_eigs,
        temperature_k=20.0,
    )

    # 2. Counterexample negative-fixture checks for strict_physics=True (S0/S2 P0 gates)
    gates_passed: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        wdir = td_path / "wf"
        (wdir / "04_wannier90").mkdir(parents=True)
        # Minimal valid 5-WF wannier90_hr.dat
        lines = ["S0 negative fixture", "5", "1", "1"]
        diag = [0.5, 1.4, 1.4, 0.0, 1.3]
        for j in range(1, 6):
            for i in range(1, 6):
                re_v = diag[i - 1] if i == j else 0.0
                lines.append(f"0 0 0 {i} {j} {re_v:.6f} 0.0")
        (wdir / "04_wannier90" / "wannier90_hr.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (wdir / "hp.out").write_text("  1  Ni1  3d  9.4721\n", encoding="utf-8")

        try:
            assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=wdir, strict_physics=True)
            gates_passed["hp_only_rejected_in_strict"] = False
        except MissingMicroscopicParameterError:
            gates_passed["hp_only_rejected_in_strict"] = True

        # Partial cRPA missing core-valence integrals
        (wdir / "crpa_uj.json").write_text(
            json.dumps({"U_dd_ev": 5.8, "JH_dd_ev": 0.82, "double_counting": "FLL"}),
            encoding="utf-8",
        )
        try:
            assemble_ab_initio_rixs_parameters(edge="Ni_L3", workdir=wdir, strict_physics=True)
            gates_passed["partial_crpa_rejected_in_strict"] = False
        except MissingMicroscopicParameterError:
            gates_passed["partial_crpa_rejected_in_strict"] = True

    # Mode A explicit_assumption rejected in strict_physics
    cfg_assump = PredictionConfig(
        material="NdNiO2",
        mode="ab_initio",
        strict_physics=True,
        parameters={
            "U_dd_ev": ParameterSpec(5.0, "eV", origin="explicit_assumption", notes="assumption"),
            "crystal_field_hole_diag_ev": ParameterSpec([1.8, 1.5, 1.5, 0.0, 1.4], "eV", origin="ab_initio_dft"),
        },
    )
    try:
        validate_prediction_config(cfg_assump)
        gates_passed["explicit_assumption_rejected_in_strict"] = False
    except ProvenanceViolationError:
        gates_passed["explicit_assumption_rejected_in_strict"] = True

    report = {
        "schema_version": "1.0.0",
        "benchmark_id": "s0_scientific_baseline_audit",
        "git_commit": _git_head_sha(root),
        "manifest_id": manifest["manifest_id"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest_file_count": len(manifest["files"]),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "numerical_convergence_audit": conv_report,
        "strict_physics_counterexamples": gates_passed,
        "all_gates_passed": bool(conv_report["meets_peak_budget"] and all(gates_passed.values())),
        "scope_note": (
            "Measures strictly numerical discretization convergence and provenance counterexample rejection; "
            "this is NOT a measure of real experimental RIXS accuracy."
        ),
    }
    out_path = root / "benchmarks" / "results" / "s0_scientific_baseline_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_s0_baseline_audit()
    print(
        f"S0 Baseline Audit: meets_peak_budget={rep['numerical_convergence_audit']['meets_peak_budget']} "
        f"(2->1 meV subgrid delta={rep['numerical_convergence_audit']['second_finest_subgrid_peak_err_mev']:.4f} meV) | "
        f"all_gates_passed={rep['all_gates_passed']}"
    )
