"""Slice 6A boundaries, dense-bypass reference physics and public entry points."""

import ast
import importlib.util
from importlib.util import resolve_name
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mattercu import contracts, quantum
from mattercu.contracts import ChannelConfig, FockExecutionConfig, PredictionConfig
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.matrix_free_fock import FockSectorBasis, MatrixFreeFockHamiltonian, MatrixFreeKrylovRIXSSolver
from mattercu.rixs import prediction_config as legacy


def test_relative_and_nested_layer_dependencies():
    root = Path(__file__).resolve().parents[1] / "src" / "mattercu"
    for package in ("contracts", "structure", "electronic", "quantum", "backends"):
        allowed = {"constants", package}
        if package != "contracts":
            allowed.add("contracts")
        if package == "quantum":
            allowed.update(("hamiltonian", "structure"))
        for path in (root / package).rglob("*.py"):
            parent = "mattercu." + ".".join(path.parent.relative_to(root).parts)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in (tree.body if package == "electronic" else ast.walk(tree)):
                if isinstance(node, ast.ImportFrom):
                    module = resolve_name("."*node.level + (node.module or ""), parent)
                    names = [module + "." + alias.name for alias in node.names]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    if name.startswith("mattercu."):
                        dep = name.split(".")[1]
                        if package == "electronic":
                            assert dep not in {"rixs", "inference", "emulator", "discovery", "workflows", "cli"}, path
                        elif package == "backends":
                            assert dep not in {"discovery", "workflows", "cli"}, path
                        else:
                            assert dep in allowed, (path, name)


def test_execution_contract_round_trip_and_legacy_identity(tmp_path):
    for name in ("FockExecutionConfig", "SolverResourcePlan", "SolverProfileReport",
                 "ProfiledQuantumSolver", "ResidentKrylovWorkspace"):
        assert getattr(legacy, name) is getattr(contracts, name)
    policy = FockExecutionConfig(backend="cupy", device="cuda:1", precision="mixed", fallback="cpu_fp64",
                                 reuse_workspace=False, max_peak_shift_ev=.003)
    cfg = PredictionConfig(channels=ChannelConfig(quantum_backend="matrix_free_fock", fock_execution=policy))
    assert PredictionConfig.from_dict(cfg.to_dict()).channels.fock_execution == policy
    if importlib.util.find_spec("yaml") is not None:
        loaded = PredictionConfig.from_yaml(cfg.to_yaml(tmp_path / "predict.yaml"))
        assert loaded.to_dict() == cfg.to_dict() and loaded.channels.fock_execution == policy
    solver = quantum.FockProblemSolver(quantum.build_fock_problem("atomic_3d9"), execution=policy,
                                       max_memory_mb=8, max_krylov_steps=12)
    assert isinstance(solver, contracts.ProfiledQuantumSolver)
    assert isinstance(solver, contracts.QuantumSolverProtocol)
    assert not isinstance(NiOClusterRIXSModel("atomic_3d9"), contracts.ProfiledQuantumSolver)
    profile = solver.profile_report()
    assert profile.requested == policy and profile.effective_precision == "fp64" and profile.fallback_reason
    assert profile.peak_vram_bytes is None and profile.rank_peak_rss_bytes
    with pytest.raises(ValueError, match="CPU reference"):
        quantum.FockProblemSolver(solver.problem, execution=FockExecutionConfig(backend="torch"),
                                  max_memory_mb=8, max_krylov_steps=12)


def test_sector_mask_quantum_numbers_and_two_body_spin():
    with pytest.raises(ValueError, match="S_z"):
        FockSectorBasis(4, 2, sz_twice=0, bitstrings=[0b0101])
    basis = FockSectorBasis(6, 1, core_orbitals=2, n_core_particles=1, sz_twice=0)
    assert basis.bitstrings.tolist() == [18, 24, 33, 36]
    with pytest.raises(ValueError, match="S_z"):
        FockSectorBasis(6, 1, core_orbitals=2, n_core_particles=1, sz_twice=0, bitstrings=[17])
    h1 = np.zeros((4, 4))
    sector = FockSectorBasis(4, 2, sz_twice=0)
    with pytest.raises(ValueError, match="Two-body.*S_z"):
        MatrixFreeFockHamiltonian(sector, h1, [(0, 3, 2, 0, .3j)])
    # Exchange flips both individual spins and preserves total S_z.
    MatrixFreeFockHamiltonian(sector, h1, [(0, 3, 1, 2, .3j), (1, 2, 0, 3, -.3j)])


@pytest.mark.parametrize("model", ["atomic_3d8", "nio6_3d8_ct", "bilayer_ni2o_ct"])
def test_ordered_fock_actions_and_rotated_complex_dipoles(model):
    rng = np.random.default_rng(87)
    u, _ = np.linalg.qr(rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5)))
    kwargs = dict(orbital_basis_unitary=u, local_frame_rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                  v_pd_ev=rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5)))
    problem = quantum.build_fock_problem(model, **kwargs)
    dense = NiOClusterRIXSModel(model, **kwargs)
    for basis, tensor, terms, order, masks, h in (
        (problem.init_basis, problem.h1_init, problem.u2_terms_init, problem.dense_order_init,
         dense._init_basis, dense._H_init),
        (problem.inter_basis, problem.h1_inter, problem.u2_terms_inter, problem.dense_order_inter,
         dense._inter_basis, dense._H_inter),
    ):
        np.testing.assert_array_equal(basis.bitstrings[order], masks)
        op = MatrixFreeFockHamiltonian(basis, tensor, terms)
        x = rng.normal(size=(basis.dim, 2)) + 1j*rng.normal(size=(basis.dim, 2))
        np.testing.assert_allclose(op.matmat(x)[order], h @ x[order], rtol=1e-11, atol=1e-12)
    dip = quantum.MatrixFreeDipoleAction(problem.init_basis, problem.inter_basis, problem.dipole_1body)
    pol = np.array([1j, .2, -.3])
    x = rng.normal(size=problem.init_basis.dim) + 1j*rng.normal(size=problem.init_basis.dim)
    y = rng.normal(size=problem.inter_basis.dim) + 1j*rng.normal(size=problem.inter_basis.dim)
    d = np.tensordot(pol, dense._D_abs, axes=1)
    i, n = problem.dense_order_init, problem.dense_order_inter
    np.testing.assert_allclose(dip.apply(pol, x)[n], d @ x[i], atol=1e-12)
    np.testing.assert_allclose(dip.apply_adjoint(pol, y)[i], d.conj().T @ y[n], atol=1e-12)


def test_dense_provenance_and_coexisting_krylov_bases():
    dense = NiOClusterRIXSModel("atomic_3d8")
    wrapped = MatrixFreeKrylovRIXSSolver.from_cluster_model(dense)
    assert wrapped.solver_diagnostics().dense_input and wrapped.solver_diagnostics().materialized_dense_hamiltonian
    fock = quantum.FockProblemSolver(quantum.build_fock_problem("atomic_3d8"), execution=FockExecutionConfig(),
                                     max_krylov_steps=4, max_memory_mb=8)
    fock.compute_rixs_2d([853], [0, .2], [0, 1, 0], [1, 0, 0])
    plan = fock.resource_plan()
    assert plan.allocations_bytes["initial_q"] + plan.allocations_bytes["intermediate_q"] == (45+60)*4*16
    assert fock.estimate_memory_budget().estimated_memory_mb * 2**20 == plan.estimated_bytes
    diag, profile = fock.solver_diagnostics(), fock.profile_report()
    assert not diag.dense_input and not diag.materialized_dense_hamiltonian and diag.projected_diagonalization
    assert diag.omitted_thermal_states == 29 and not diag.converged
    assert "unconverged_shifted_solve" in diag.truncation_notes
    assert min(profile.matvec_count, profile.shifted_solves, profile.dipole_count, profile.krylov_steps) > 0
    assert min(profile.matvec_s, profile.wall_time_s, profile.basis_prep_s, profile.reorthogonalization_s) > 0


def test_projected_kh_spin_and_l3_pole_share_the_thermal_isometry():
    model = "nio6_3d9_ct"
    dense = NiOClusterRIXSModel(model)
    solver = quantum.FockProblemSolver(quantum.build_fock_problem(model), execution=FockExecutionConfig(),
                                       max_krylov_steps=32, max_memory_mb=8)
    v = solver.spin_isometry(2)[solver.problem.dense_order_init]
    rotation = dense.evecs_init[:, :2].conj().T @ v
    np.testing.assert_allclose(rotation.conj().T @ rotation, np.eye(2), atol=1e-11)
    args = 2, 853.1, [1, .3j, .2], [.1, 0, 1j]
    np.testing.assert_allclose(solver.projected_kh(*args), rotation.conj().T @ dense.projected_kh(*args) @ rotation,
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(solver.projected_spin_basis(2),
                               rotation.conj().T @ dense.projected_spin_basis(2) @ rotation, atol=1e-11)
    np.testing.assert_allclose(solver.l3_scalar_numerator(2), dense.l3_scalar_numerator(2), atol=1e-12)
    np.testing.assert_allclose(solver._boltzmann_weights(30)[:2], dense._boltzmann_weights(30)[:2], atol=1e-11)


def test_clean_gpu_npz_cli_and_uq_without_dense_builder(tmp_path):
    pytest.importorskip("yaml")
    cfg = PredictionConfig(material="NdNiO2", dry_run=True,
                           channels=ChannelConfig(quantum_backend="matrix_free_fock", local_model_type="atomic_3d9",
                                                  required_channels=["local_dd_ct", "one_magnon"]))
    cfg.geometry.ominc_ev, cfg.geometry.eloss_ev = [852.8, 853.2], np.linspace(-.1, 2., 43).tolist()
    cfg.geometry.q_rlu_list = [[.25, 0, 0]]
    cfg.uncertainty.n_mc_samples = 4
    cfg.uncertainty.propagate_full_2d_uq = True
    path = cfg.to_yaml(tmp_path / "fock.yaml")
    code = """
import sys
from pathlib import Path
for mod in ('h5py', 'jax', 'mpi4py', 'numba'):
    sys.modules[mod] = None
import mattercu
from mattercu.backends import batch_rixs, jax_backend
from mattercu.rixs import predictor, gpu_backend
from mattercu.workflows import TaskStore
from mattercu.quantum import cluster_multiplet
from mattercu.rixs.edrixs_interface import parse_edrixs_output
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.cli import main
import numpy as np
def forbidden(*args, **kwargs):
    raise AssertionError("Dense cluster construction in native Fock dispatch")
cluster_multiplet.NiOClusterRIXSModel.__init__ = forbidden
cluster_multiplet.NiOClusterRIXSModel._build_cluster = forbidden
cluster_multiplet._apply_one_body = forbidden
cluster_multiplet._embed_pair_transitions = forbidden
out = Path(sys.argv[2])
store = TaskStore(out/'tasks', code_hash='test')
with store.claim({'sample_id': 0}) as claim:
    store.commit(claim, {'sample': np.array([3.5])})
assert store.recover({'sample_id': 0})['sample'].item() == 3.5
np.savez(out/'ed.npz', eloss_ev=[0,.1], intensity=[0,1])
assert parse_edrixs_output(out/'ed.npz', RIXSGeometry(853., 150., 20.)).intensity.max() == 1
assert main(['predict-rixs', sys.argv[1], '--out-dir', str(out), '--format', 'npz']) == 0
for op in (lambda: predictor.RIXSPredictionResult.from_hdf5(out/'missing.h5'),
           lambda: batch_rixs.BatchCheckpointStore(out/'check.h5', 'model', 'strict', 0)):
    try:
        op()
    except ImportError as exc:
        assert 'HDF5' in str(exc) and 'h5py' in str(exc)
    else:
        raise AssertionError("HDF5 operation unexpectedly succeeded")
"""
    subprocess.run([sys.executable, "-c", code, str(path), str(tmp_path)], check=True)
    with np.load(tmp_path / "rixs_prediction.npz", allow_pickle=False) as arrays:
        summary = json.loads(str(arrays["uq_summary"]))
        assert summary["n_mc_executed"] == 4
        for name in ("channel_local_dd_ct", "channel_one_magnon"):
            assert arrays[name].max() > 0
        assert np.max(arrays["uq_map_high_95"] - arrays["uq_map_low_95"]) > 0
        diag = json.loads(str(arrays["metadata"]))["solver_diagnostics"]
        assert diag["projected_diagonalization"] and not diag["materialized_dense_hamiltonian"]
