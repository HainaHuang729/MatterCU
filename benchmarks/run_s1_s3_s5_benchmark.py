"""S1 (#10) / S3 (#12) / S5 (#14) Unified Quantum Solver, 10^5-Dim Matrix-Free Fock Scaling, & Full-Channel UQ Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc

import numpy as np
from scipy.sparse.linalg import eigsh

from mattercu.contracts.prediction_config import ParameterSpec, PredictionConfig
from mattercu.quantum.atomic import dipole_transition_dp
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.matrix_free_fock import (
    FockSectorBasis,
    MatrixFreeFockHamiltonian,
    MatrixFreeKrylovRIXSSolver,
    build_slater_u2_terms_for_atomic_model,
)
from mattercu.rixs.predictor import UnifiedRIXSPredictor


def run_benchmark(root_dir: Path | None = None) -> dict:
    root = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[1]

    # 1. Cross-backend FP64 parity inside UnifiedRIXSPredictor (strict_physics=True)
    base_params = {
        "crystal_field_hole_diag_ev": ParameterSpec(
            [1.40, 2.00, 2.00, 0.0, 1.80], "eV", origin="ab_initio_dft", uncertainty=0.0
        ),
        "U_dd_ev": ParameterSpec(5.5, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "F0_dp_ev": ParameterSpec(6.4, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "F2_dd_ev": ParameterSpec(9.1, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "F4_dd_ev": ParameterSpec(5.7, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "F2_dp_ev": ParameterSpec(5.8, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "G1_dp_ev": ParameterSpec(4.3, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "G3_dp_ev": ParameterSpec(2.5, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA"),
        "j_exch_mev": ParameterSpec(63.6, "meV", origin="ab_initio_lr", uncertainty=0.0, notes="TB2J"),
    }
    predictor = UnifiedRIXSPredictor()
    backend_maps: dict[str, np.ndarray] = {}
    backend_xas: dict[str, np.ndarray] = {}
    backend_diags: dict[str, dict] = {}
    backend_times_s: dict[str, float] = {}
    for bname in ("dense", "schur", "lanczos", "matrix_free_fock"):
        cfg = PredictionConfig(
            material="NdNiO2",
            mode="ab_initio",
            edge="Ni_L3",
            temperature_k=20.0,
            strict_physics=True,
            parameters=base_params,
        )
        cfg.geometry.ominc_ev = [852.6, 853.0, 853.4]
        cfg.geometry.eloss_ev = np.linspace(-0.05, 2.45, 101).tolist()
        cfg.channels.local_model_type = "nio6_3d8_ct"
        cfg.channels.quantum_backend = bname
        cfg.channels.max_krylov_steps = 96
        cfg.uncertainty.propagate_parameter_uq = False
        t0 = time.perf_counter()
        res = predictor.predict(cfg)
        backend_times_s[bname] = float(time.perf_counter() - t0)
        backend_maps[bname] = res.rixs_map_instrument
        backend_xas[bname] = res.xas_intrinsic
        backend_diags[bname] = res.metadata["solver_diagnostics"]

    ref_map = backend_maps["dense"]
    ref_xas = backend_xas["dense"]
    backend_parity = {
        bname: {
            "max_rixs_abs_diff_vs_dense": float(np.max(np.abs(backend_maps[bname] - ref_map))),
            "max_xas_abs_diff_vs_dense": float(np.max(np.abs(backend_xas[bname] - ref_xas))),
            "wall_time_s": backend_times_s[bname],
            "diagnostics": backend_diags[bname],
        }
        for bname in ("dense", "schur", "lanczos", "matrix_free_fock")
    }

    # 2. True Fock-bitstring solver parity vs NiOClusterRIXSModel("atomic_3d9")
    m_3d9 = NiOClusterRIXSModel("atomic_3d9")
    h1_d, h1_p = m_3d9._build_1body_d_and_p()
    h1_i = np.zeros((16, 16), dtype=np.complex128)
    h1_i[:10, :10] = h1_d
    h1_n = np.zeros((16, 16), dtype=np.complex128)
    h1_n[:10, :10] = h1_d
    h1_n[10:16, 10:16] = h1_p
    u2_i = build_slater_u2_terms_for_atomic_model(5, m_3d9.F0_dd_ev, m_3d9.F2_dd_ev, m_3d9.F4_dd_ev, include_pd=False)
    u2_n = build_slater_u2_terms_for_atomic_model(
        5, m_3d9.F0_dd_ev, m_3d9.F2_dd_ev, m_3d9.F4_dd_ev,
        F0_dp=m_3d9.F0_dp_ev, F2_dp=m_3d9.F2_dp_ev, G1_dp=m_3d9.G1_dp_ev, G3_dp=m_3d9.G3_dp_ev,
        d_offset=0, p_offset=10, include_pd=True,
    )
    t_dp_raw = dipole_transition_dp()
    dip = np.zeros((3, 16, 16), dtype=np.complex128)
    for a in range(3):
        dip[a, 10:16, 0:10] = np.kron(t_dp_raw[a], np.eye(2, dtype=np.complex128)).T
    fock_3d9 = MatrixFreeKrylovRIXSSolver.from_fock_tensors(
        n_orbitals=16, n_particles_init=1, n_particles_inter=0,
        core_orbitals=6, n_core_particles_init=0, n_core_particles_inter=1,
        h1_init=h1_i, h1_inter=h1_n, u2_terms_init=u2_i, u2_terms_inter=u2_n,
        dipole_1body=dip, edge_energy_ev=m_3d9.edge_energy_ev, gamma_ev=m_3d9.gamma_ev,
        max_krylov_steps=32, n_init_states=10,
    )
    ein = np.array([1.0, 0.2j, 0.0]) / np.linalg.norm([1.0, 0.2j, 0.0])
    eout = [np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    om_at = np.array([m_3d9.edge_energy_ev - 0.1, m_3d9.edge_energy_ev + 0.2])
    el_at = np.linspace(0.0, 2.5, 51)
    fock_3d9_diff = float(
        np.max(
            np.abs(
                fock_3d9.compute_rixs_2d(om_at, el_at, ein, eout, temperature_k=20.0)
                - m_3d9.compute_rixs_2d(om_at, el_at, ein, eout, temperature_k=20.0)
            )
        )
    )

    # 3. Real >= 10^5 dimension matrix-free Fock scaling test: comb(24, 6) = 134,596
    tracemalloc.start()
    t0 = time.perf_counter()
    basis_big = FockSectorBasis(24, 6)
    h1_big = np.zeros((24, 24), dtype=np.complex128)
    for orb in range(12):
        nxt = (orb + 1) % 12
        for sp in range(2):
            p, q = 2 * orb + sp, 2 * nxt + sp
            h1_big[p, q] = h1_big[q, p] = -0.35
        h1_big[2 * orb, 2 * orb] = 0.05 * (orb % 3)
        h1_big[2 * orb + 1, 2 * orb + 1] = 0.05 * (orb % 3)
    u2_big = [(2 * orb, 2 * orb + 1, 2 * orb, 2 * orb + 1, 4.0) for orb in range(12)]
    h_op_big = MatrixFreeFockHamiltonian(basis_big, h1_big, u2_big, max_memory_mb=1024.0)
    herm_res = h_op_big.check_hermiticity(n_probes=3, seed=7)
    t_mv0 = time.perf_counter()
    v_probe = np.ones(basis_big.dim, dtype=np.complex128) / np.sqrt(basis_big.dim)
    _ = h_op_big.matvec(v_probe)
    matvec_ms = (time.perf_counter() - t_mv0) * 1000.0
    evals_big, evecs_big = eigsh(h_op_big, k=1, which="SA", tol=1e-6, maxiter=300)
    e0_big = float(np.real(evals_big[0]))
    psi0 = evecs_big[:, 0]
    eig_res_big = float(np.linalg.norm(h_op_big.matvec(psi0) - e0_big * psi0))
    total_big_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dense_equiv_gb = float((basis_big.dim ** 2 * 16) / (1024.0 ** 3))

    # 4. S5 (#14) Unified single-ForwardModel UQ & correlated vector covariance comparison
    uq_params = {k: ParameterSpec.from_dict(v.to_dict()) for k, v in base_params.items()}
    uq_params["crystal_field_hole_diag_ev"] = ParameterSpec(
        [1.40, 2.00, 2.00, 0.0, 1.80], "eV", origin="ab_initio_dft", uncertainty=0.10
    )
    uq_params["U_dd_ev"] = ParameterSpec(5.5, "eV", origin="ab_initio_crpa", uncertainty=0.35, notes="cRPA")
    uq_params["j_exch_mev"] = ParameterSpec(63.6, "meV", origin="ab_initio_lr", uncertainty=8.0, notes="TB2J")

    cfg_ind = PredictionConfig(
        material="NdNiO2", mode="ab_initio", edge="Ni_L3", temperature_k=20.0, strict_physics=True, parameters=uq_params
    )
    cfg_ind.geometry.ominc_ev = [852.6, 853.0, 853.4]
    cfg_ind.geometry.eloss_ev = np.linspace(-0.05, 2.45, 101).tolist()
    cfg_ind.channels.local_model_type = "nio6_3d8_ct"
    cfg_ind.instrument.apply_self_absorption = True
    cfg_ind.uncertainty.n_mc_samples = 24
    cfg_ind.uncertainty.mcse_tol_mev = 0.0
    res_ind = predictor.predict(cfg_ind)

    cfg_corr = PredictionConfig.from_dict(cfg_ind.to_dict())
    cfg_corr.uncertainty.parameter_covariance = {
        "names": ["U_dd_ev", "crystal_field_hole_diag_ev[0]", "crystal_field_hole_diag_ev[3]"],
        "cov": [
            [0.35 ** 2, 0.025, -0.020],
            [0.025, 0.10 ** 2, -0.006],
            [-0.020, -0.006, 0.10 ** 2],
        ],
    }
    res_corr = predictor.predict(cfg_corr)

    # Zero-variance nominal vs UQ exact parity check
    z_params = {k: ParameterSpec.from_dict(v.to_dict()) for k, v in base_params.items()}
    z_params["zeta_2p_ev"] = ParameterSpec(11.51, "eV", origin="atomic_hartree_fock", uncertainty=0.0)
    z_params["zeta_3d_ev"] = ParameterSpec(0.083, "eV", origin="atomic_hartree_fock", uncertainty=0.0)
    z_params["core_hole_gamma_ev"] = ParameterSpec(0.30, "eV", origin="atomic_hartree_fock", uncertainty=0.0)
    cfg_z = PredictionConfig(
        material="NdNiO2", mode="ab_initio", edge="Ni_L3", temperature_k=20.0, strict_physics=True, parameters=z_params
    )
    cfg_z.geometry.ominc_ev = [852.6, 853.0, 853.4]
    cfg_z.geometry.eloss_ev = np.linspace(-0.05, 2.45, 51).tolist()
    cfg_z.channels.local_model_type = "nio6_3d8_ct"
    cfg_z.instrument.apply_self_absorption = True
    cfg_z.uncertainty.n_mc_samples = 4
    cfg_z.uncertainty.mcse_tol_mev = 0.0
    cfg_z.uncertainty.parameter_covariance = {"names": ["U_dd_ev"], "cov": [[0.0]]}
    res_z = predictor.predict(cfg_z)
    z_nom = res_z.fixed_ein_slices[round(float(res_z.ominc_ev[int(np.argmax(res_z.xas_intrinsic))]), 4)]
    z_diff = float(np.max(np.abs(res_z.uq_bands["high_95"] - z_nom)))

    report = {
        "schema_version": "1.0.0",
        "benchmark_id": "s1_s3_s5_solver_uq_benchmark",
        "s1_cross_backend_parity": backend_parity,
        "fock_bitstring_atomic_3d9_max_diff": fock_3d9_diff,
        "s1_large_hilbert_scaling": {
            "n_orbitals": 24,
            "n_particles": 6,
            "hilbert_dim": basis_big.dim,
            "materialized_dense_hamiltonian": h_op_big.materialized_dense_hamiltonian,
            "hermiticity_residual": herm_res,
            "single_matvec_ms": matvec_ms,
            "eigsh_ground_energy_ev": e0_big,
            "eigsh_residual": eig_res_big,
            "traced_peak_memory_mb": float(peak_bytes / (1024.0 ** 2)),
            "dense_equivalent_gb": dense_equiv_gb,
            "total_wall_time_s": float(total_big_s),
        },
        "s5_unified_uq_summary": {
            "zero_variance_nominal_uq_max_diff": z_diff,
            "independent_uq_type": res_ind.uq_bands["uq_type"],
            "independent_peak_std_mev": res_ind.uq_bands["peak_std_mev"],
            "independent_mean_95_width": float(np.mean(res_ind.uq_bands["high_95"] - res_ind.uq_bands["low_95"])),
            "independent_mean_total95_width": float(
                np.mean(res_ind.uq_bands["total_high_95"] - res_ind.uq_bands["total_low_95"])
            ),
            "correlated_covariance_used": res_corr.uq_bands["correlated_covariance_used"],
            "correlated_peak_std_mev": res_corr.uq_bands["peak_std_mev"],
            "correlated_mean_95_width": float(np.mean(res_corr.uq_bands["high_95"] - res_corr.uq_bands["low_95"])),
            "sampled_parameters": res_corr.uq_bands["sampled_parameters"],
        },
    }
    out_path = root / "benchmarks" / "results" / "s1_s3_s5_solver_uq_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_benchmark()
    sc = rep["s1_large_hilbert_scaling"]
    print(
        f"S1 Fock Scaling dim={sc['hilbert_dim']:,} | dense_equiv={sc['dense_equivalent_gb']:.1f} GB "
        f"| traced_peak={sc['traced_peak_memory_mb']:.2f} MB | eigsh_res={sc['eigsh_residual']:.2e} "
        f"| 10^5 matvec={sc['single_matvec_ms']:.1f} ms | Fock 3d9 diff={rep['fock_bitstring_atomic_3d9_max_diff']:.2e}"
    )
