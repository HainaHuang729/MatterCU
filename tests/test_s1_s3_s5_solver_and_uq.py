"""Tests for S1 (#10) unified Krylov/Fock solvers, S3 (#12) Ni2O11 predictor integration, and S5 (#14) full-channel UQ."""

from __future__ import annotations

import numpy as np
import pytest

from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    validate_prediction_config,
)
from mattercu.contracts.quantum_solver import (
    MemoryBudgetExceededError,
    QuantumSolverProtocol,
)
from mattercu.electronic.abinitio_params import MissingMicroscopicParameterError
from mattercu.quantum.atomic import dipole_transition_dp
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.matrix_free_fock import (
    FockSectorBasis,
    MatrixFreeFockHamiltonian,
    MatrixFreeKrylovRIXSSolver,
    build_slater_u2_terms_for_atomic_model,
    validate_conserved_symmetries,
)
from mattercu.quantum.ni2o11_cluster import (
    HAS_EDRIXS,
    Ni2O11ClusterModel,
    build_ni2o11_config_from_parameters,
)
from mattercu.quantum.schur_embedding import DirectLanczosRIXSSolver, FeshbachSchurSolver
from mattercu.rixs.predictor import UnifiedRIXSPredictor


def _strict_abinitio_params(uncertainty: float = 0.0) -> dict[str, ParameterSpec]:
    h = "b" * 64
    return {
        "crystal_field_hole_diag_ev": ParameterSpec(
            [1.40, 2.00, 2.00, 0.0, 1.80],
            "eV",
            origin="ab_initio_dft",
            uncertainty=uncertainty,
            output_sha256=h,
        ),
        "U_dd_ev": ParameterSpec(5.5, "eV", origin="ab_initio_crpa", uncertainty=uncertainty, notes="cRPA", output_sha256=h),
        "F0_dp_ev": ParameterSpec(6.4, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA", output_sha256=h),
        "F2_dd_ev": ParameterSpec(9.1, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA", output_sha256=h),
        "F4_dd_ev": ParameterSpec(5.7, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA", output_sha256=h),
        "F2_dp_ev": ParameterSpec(5.8, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA", output_sha256=h),
        "G1_dp_ev": ParameterSpec(4.3, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA", output_sha256=h),
        "G3_dp_ev": ParameterSpec(2.5, "eV", origin="ab_initio_crpa", uncertainty=0.0, notes="cRPA", output_sha256=h),
        "j_exch_mev": ParameterSpec(63.6, "meV", origin="ab_initio_lr", uncertainty=uncertainty * 50.0, notes="TB2J", output_sha256=h),
    }


def test_quantum_solver_protocol_sz_guard_and_memory_budget() -> None:
    m = NiOClusterRIXSModel("atomic_3d9")
    schur = FeshbachSchurSolver.from_cluster_model(m)
    lanczos = DirectLanczosRIXSSolver.from_cluster_model(m)
    mf = MatrixFreeKrylovRIXSSolver.from_cluster_model(m)
    ni2o11 = Ni2O11ClusterModel()
    for solver in (m, schur, lanczos, mf):
        assert isinstance(solver, QuantumSolverProtocol)
    assert not ni2o11.estimate_memory_budget(max_memory_mb=4096.0).exceeds_budget
    assert ni2o11.solver_diagnostics().backend == "edrixs_ni2o11"

    # SOC spin-flip matrix element forbids S_z symmetry restriction
    h1_soc = np.zeros((4, 4), dtype=np.complex128)
    h1_soc[0, 1] = 0.05  # flips spin up <-> down
    with pytest.raises(ValueError, match="S_z"):
        validate_conserved_symmetries(h1_soc, sz_twice=0)
    with pytest.raises(ValueError, match="S_z"):
        FockSectorBasis(4, 2, sz_twice=0, h1_for_symmetry_check=h1_soc)

    # Pre-flight MemoryBudgetExceededError on oversized Fock problem under tiny budget
    big_basis = FockSectorBasis(16, 4)  # dim = 1820
    with pytest.raises(MemoryBudgetExceededError):
        MatrixFreeFockHamiltonian(
            big_basis,
            np.eye(16, dtype=np.complex128),
            max_memory_mb=0.001,
        )


def test_bitstring_matrix_free_fock_parity_and_no_dense_materialization() -> None:
    ein = np.array([1.0, 0.3j, 0.2])
    ein = ein / np.linalg.norm(ein)
    eout = [np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    eloss = np.linspace(0.0, 2.5, 51)

    m = NiOClusterRIXSModel("atomic_3d9")
    om = np.array([m.edge_energy_ev - 0.1, m.edge_energy_ev + 0.25])
    ref_xas = m.compute_xas(om, ein, temperature_k=20.0)
    ref_rixs = m.compute_rixs_2d(om, eloss, ein, eout, intrinsic_fwhm_ev=0.04, temperature_k=20.0)

    h1_d, h1_p = m._build_1body_d_and_p()
    h1_i = np.zeros((16, 16), dtype=np.complex128)
    h1_i[:10, :10] = h1_d
    h1_n = np.zeros((16, 16), dtype=np.complex128)
    h1_n[:10, :10] = h1_d
    h1_n[10:16, 10:16] = h1_p
    u2_i = build_slater_u2_terms_for_atomic_model(5, m.F0_dd_ev, m.F2_dd_ev, m.F4_dd_ev, include_pd=False)
    u2_n = build_slater_u2_terms_for_atomic_model(
        5,
        m.F0_dd_ev,
        m.F2_dd_ev,
        m.F4_dd_ev,
        F0_dp=m.F0_dp_ev,
        F2_dp=m.F2_dp_ev,
        G1_dp=m.G1_dp_ev,
        G3_dp=m.G3_dp_ev,
        d_offset=0,
        p_offset=10,
        include_pd=True,
    )
    t_dp_raw = dipole_transition_dp()
    dip = np.zeros((3, 16, 16), dtype=np.complex128)
    for a in range(3):
        dip[a, 10:16, 0:10] = np.kron(t_dp_raw[a], np.eye(2, dtype=np.complex128)).T

    solver = MatrixFreeKrylovRIXSSolver.from_fock_tensors(
        n_orbitals=16,
        n_particles_init=1,
        n_particles_inter=0,
        core_orbitals=6,
        n_core_particles_init=0,
        n_core_particles_inter=1,
        h1_init=h1_i,
        h1_inter=h1_n,
        u2_terms_init=u2_i,
        u2_terms_inter=u2_n,
        dipole_1body=dip,
        edge_energy_ev=m.edge_energy_ev,
        gamma_ev=m.gamma_ev,
        max_krylov_steps=32,
        n_init_states=10,
    )
    assert solver._h_init.check_hermiticity() < 1e-14
    assert solver._h_inter.check_hermiticity() < 1e-14
    assert np.max(np.abs(solver.compute_xas(om, ein, temperature_k=20.0) - ref_xas)) < 1e-12
    assert np.max(np.abs(solver.compute_rixs_2d(om, eloss, ein, eout, intrinsic_fwhm_ev=0.04, temperature_k=20.0) - ref_rixs)) < 1e-12
    diag = solver.solver_diagnostics()
    assert diag.materialized_dense_hamiltonian is False
    assert diag.max_eigen_residual < 1e-12
    assert diag.max_resolvent_residual < 1e-12


def test_same_yaml_backend_switching_in_strict_predictor() -> None:
    predictor = UnifiedRIXSPredictor()
    outputs: dict[str, np.ndarray] = {}
    for backend in ("dense", "schur", "lanczos", "matrix_free_fock"):
        cfg = PredictionConfig(
            material="NdNiO2",
            mode="ab_initio",
            edge="Ni_L3",
            temperature_k=20.0,
            strict_physics=True,
            parameters=_strict_abinitio_params(uncertainty=0.0),
        )
        cfg.geometry.ominc_ev = [852.6, 853.0, 853.4]
        cfg.geometry.eloss_ev = np.linspace(-0.05, 2.45, 51).tolist()
        cfg.channels.local_model_type = "nio6_3d8_ct"
        cfg.channels.quantum_backend = backend
        cfg.channels.max_krylov_steps = 96
        cfg.uncertainty.propagate_parameter_uq = False
        res = predictor.predict(cfg)
        outputs[backend] = res.rixs_map_instrument
        assert res.channel_breakdown["quantum_backend"] == backend
        assert res.metadata["solver_diagnostics"]["backend"] == backend

    for backend in ("schur", "lanczos", "matrix_free_fock"):
        assert np.max(np.abs(outputs[backend] - outputs["dense"])) < 1e-9

    # Invalid backend rejected
    cfg_bad = PredictionConfig(material="NdNiO2", mode="ab_initio")
    cfg_bad.channels.quantum_backend = "invalid_solver"
    with pytest.raises(ValueError, match="Unsupported quantum_backend"):
        validate_prediction_config(cfg_bad)


def test_ni2o11_predictor_integration_contracts_and_no_silent_downgrade() -> None:
    # Strict Mode A Ni2O11 requires full 40-orbital hoppings (refuses silent Table SI substitution)
    with pytest.raises(ValueError, match="t_dL_intra_ev"):
        build_ni2o11_config_from_parameters(
            _strict_abinitio_params(),
            mode="ab_initio",
            strict_physics=True,
        )

    full_params = {
        **_strict_abinitio_params(),
        "eps_d_ev": ParameterSpec([0.30, -0.18, -0.18, 0.36, -0.27], "eV", origin="ab_initio_dft"),
        "eps_L_ev": ParameterSpec([0.30, -0.30, -0.30, 0.30, -0.30], "eV", origin="ab_initio_dft"),
        "t_dL_intra_ev": ParameterSpec([-2.06, -1.37, -1.37, -2.80, -1.55], "eV", origin="ab_initio_dft"),
        "t_dL_inter_ev": ParameterSpec([1.02, 0.31, 0.31, 0.0, 0.0], "eV", origin="ab_initio_dft"),
        "t_LL_inter_ev": ParameterSpec([-0.39, 0.20, 0.20, 0.0, 0.0], "eV", origin="ab_initio_dft"),
        "delta_ct_ev": ParameterSpec(0.50, "eV", origin="ab_initio_dft"),
        "j_parallel_mev": ParameterSpec(4.0, "meV", origin="ab_initio_lr"),
    }
    ni_cfg = build_ni2o11_config_from_parameters(
        full_params,
        mode="ab_initio",
        strict_physics=True,
        max_ligand_holes=2,
    )
    assert ni_cfg.max_ligand_holes == 2
    assert ni_cfg.t_dL_intra_ev == (-2.06, -1.37, -1.37, -2.80, -1.55)

    # Without external edrixs, UnifiedRIXSPredictor refuses to silently fall back to single-site NiO6
    if not HAS_EDRIXS:
        cfg = PredictionConfig(
            material="La3Ni2O7",
            mode="ab_initio",
            strict_physics=True,
            parameters=full_params,
        )
        cfg.channels.quantum_backend = "edrixs_ni2o11"
        cfg.channels.ni2o11_max_ligand_holes = 2
        with pytest.raises(RuntimeError, match="never silently downgrading"):
            UnifiedRIXSPredictor().predict(cfg)


def test_unified_single_forward_model_uq_zero_var_vector_cov_and_2d() -> None:
    predictor = UnifiedRIXSPredictor()

    # 1. Exact zero-variance nominal vs UQ parity (< 1e-13) with self-absorption & magnon enabled
    p_zero = _strict_abinitio_params(uncertainty=0.0)
    p_zero["zeta_2p_ev"] = ParameterSpec(11.51, "eV", origin="atomic_hartree_fock", uncertainty=0.0)
    p_zero["zeta_3d_ev"] = ParameterSpec(0.083, "eV", origin="atomic_hartree_fock", uncertainty=0.0)
    p_zero["core_hole_gamma_ev"] = ParameterSpec(0.30, "eV", origin="atomic_hartree_fock", uncertainty=0.0)
    cfg_zero = PredictionConfig(
        material="NdNiO2", mode="ab_initio", edge="Ni_L3", temperature_k=20.0, strict_physics=True, parameters=p_zero
    )
    cfg_zero.geometry.ominc_ev = [852.6, 853.0, 853.4]
    cfg_zero.geometry.eloss_ev = np.linspace(-0.05, 2.45, 51).tolist()
    cfg_zero.channels.local_model_type = "nio6_3d8_ct"
    cfg_zero.instrument.apply_self_absorption = True
    cfg_zero.uncertainty.n_mc_samples = 4
    cfg_zero.uncertainty.mcse_tol_mev = 0.0
    cfg_zero.uncertainty.parameter_covariance = {"names": ["U_dd_ev"], "cov": [[0.0]]}
    res_zero = predictor.predict(cfg_zero)
    nom_slice = res_zero.fixed_ein_slices[round(float(res_zero.ominc_ev[int(np.argmax(res_zero.xas_intrinsic))]), 4)]
    assert np.max(np.abs(res_zero.uq_bands["low_95"] - nom_slice)) < 1e-13
    assert np.max(np.abs(res_zero.uq_bands["high_95"] - nom_slice)) < 1e-13
    # Total predictive interval strictly wider than parameter-only interval due to model_discrepancy_rel_intensity
    assert np.all(res_zero.uq_bands["total_high_95"] >= res_zero.uq_bands["high_95"] + 0.1)

    # 2. Vector crystal-field & correlated covariance & full 2D UQ recomputes all channels consistently
    p_vec = _strict_abinitio_params(uncertainty=0.0)
    p_vec["crystal_field_hole_diag_ev"] = ParameterSpec(
        [1.40, 2.00, 2.00, 0.0, 1.80], "eV", origin="ab_initio_dft", uncertainty=0.12, output_sha256="b" * 64
    )
    p_vec["j_exch_mev"] = ParameterSpec(63.6, "meV", origin="ab_initio_lr", uncertainty=12.0, notes="TB2J", output_sha256="b" * 64)
    cfg_uq = PredictionConfig(
        material="NdNiO2", mode="ab_initio", edge="Ni_L3", temperature_k=20.0, strict_physics=True, parameters=p_vec
    )
    cfg_uq.geometry.ominc_ev = [852.6, 853.0, 853.4]
    cfg_uq.geometry.eloss_ev = np.linspace(-0.05, 2.45, 51).tolist()
    cfg_uq.channels.local_model_type = "nio6_3d8_ct"
    cfg_uq.instrument.apply_self_absorption = True
    cfg_uq.uncertainty.n_mc_samples = 8
    cfg_uq.uncertainty.mcse_tol_mev = 0.0
    cfg_uq.uncertainty.propagate_full_2d_uq = True
    cfg_uq.uncertainty.parameter_covariance = {
        "names": ["j_exch_mev", "crystal_field_hole_diag_ev[0]"],
        "cov": [[144.0, 0.6], [0.6, 0.0144]],
    }
    res_uq = predictor.predict(cfg_uq)
    assert res_uq.uq_bands["uq_type"] == "unified_forward_model_full_channel"
    assert res_uq.uq_bands["channels_recomputed_in_uq"] is True
    assert res_uq.uq_bands["correlated_covariance_used"] is True
    assert "crystal_field_hole_diag_ev" in res_uq.uq_bands["sampled_parameters"]
    assert res_uq.uq_bands["map_high_95"].shape == (3, 51)
    assert np.max(res_uq.uq_bands["high_95"] - res_uq.uq_bands["low_95"]) > 1e-3
