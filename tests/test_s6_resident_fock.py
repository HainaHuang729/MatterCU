"""S6B acceptance at the operator, resident solve, resource and predictor boundaries."""

from ctypes import CDLL, c_int, c_int64, c_void_p
from dataclasses import replace
from math import comb
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mattercu.backends import build_fock_solver
from mattercu.backends.fock import ResourceInventory, check_parity, create_operator, estimate, prepare
from mattercu.backends.fock.cupy import CUDA_SOURCE, binomials
from mattercu.backends.fock.krylov import ScanBatchResult
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.quantum_solver import (
    FockExecutionConfig, MemoryBudgetExceededError, ProfiledQuantumSolver, ResidentKrylovWorkspace,
)
from mattercu.contracts.prediction_config import PredictionConfig
from mattercu.contracts.rixs_channels import ScanCondition
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.fock_problem import FockProblem, build_fock_problem
from mattercu.quantum.matrix_free_fock import FockSectorBasis, MatrixFreeKrylovRIXSSolver
from mattercu.rixs.forward import ForwardInputs, evaluate_scan
from mattercu.workflows.hpc import build_predictor


def available(backend):
    device = "cpu"
    if backend == "numba":
        pytest.importorskip("numba")
    elif backend in ("torch", "torch_cuda"):
        torch = pytest.importorskip("torch")
        if backend == "torch_cuda":
            if not torch.cuda.is_available():
                pytest.skip("PyTorch CUDA unavailable")
            backend, device = "torch", "cuda:0"
    elif backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("CuPy CUDA device unavailable")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("CuPy CUDA driver unavailable")
        device = "cuda:0"
    elif backend == "jax":
        pytest.importorskip("jax")
    return FockExecutionConfig(backend=backend, device=device, rhs_batch=3)


def fixture(model):
    rng = np.random.default_rng(915)
    actual = "nio6_3d8_ct" if model == "projected" else model
    cf = np.diag([.35, 1.45, 1.45, 0., 1.30]).astype(complex)
    cf[1,3], cf[3,1] = .12j, -.12j
    hop = rng.normal(size=(5,5)) + 1j*rng.normal(size=(5,5))
    params = dict(crystal_field_ev=cf, v_pd_ev=hop)
    p = build_fock_problem(actual, **params)
    dense = NiOClusterRIXSModel(actual, **params)
    i, n = np.argsort(p.dense_order_init), np.argsort(p.dense_order_inter)
    if model == "projected":
        def project(b):
            sel = np.flatnonzero(np.arange(b.dim) % 3 != 1)
            return FockSectorBasis(b.n_orbitals, b.n_particles, core_orbitals=b.core_orbitals,
                                   n_core_particles=b.n_core_particles, bitstrings=b.bitstrings[sel]), sel
        bi, si = project(p.init_basis)
        bn, sn = project(p.inter_basis)
        p = replace(p, init_basis=bi, inter_basis=bn, dense_order_init=np.arange(bi.dim),
                    dense_order_inter=np.arange(bn.dim))
        i, n = i[si], n[sn]
    assert any({a,b} != {c,d} and abs(v) > 1e-4 for a,b,c,d,v in p.u2_terms_init)
    hi, hn = dense._H_init[np.ix_(i,i)], dense._H_inter[np.ix_(n,n)]
    return p, hi, hn, dense._D_abs[:, n][:, :, i]


def pointer(array):
    if hasattr(array, "data_ptr"):
        return array.data_ptr()
    return array.data.ptr if hasattr(array.data, "ptr") else array.ctypes.data


@pytest.mark.parametrize("backend", ["numpy", "numba", "torch", "torch_cuda", "cupy", "jax"])
@pytest.mark.parametrize("model", ["atomic_3d8", "nio6_3d8_ct", "projected"])
def test_actions_workspace_and_adjoint(backend, model):
    policy = available(backend)
    p, hi, hn, dip = fixture(model)
    plan = estimate(p, policy)
    op = prepare(p, plan, execution=policy)
    work = op.workspace(plan)
    assert isinstance(work, ResidentKrylovWorkspace) and isinstance(op, ProfiledQuantumSolver)
    rng = np.random.default_rng(28)
    def vectors(n):
        return rng.normal(size=(n, 3)) + 1j*rng.normal(size=(n, 3))
    z, y, pol = vectors(len(hi)), vectors(len(hn)), vectors(3)
    pol_dev = op.array(pol)
    for sector, h, x in (("initial", hi, z), ("intermediate", hn, y)):
        xx = op.array(x)
        out = work.rhs[sector]
        before = pointer(out), pointer(work.q[sector])
        upload = op.profile.h2d_bytes
        for _ in range(2):
            work.matmat_into(xx, out, sector=sector)
        assert before == (pointer(op.workspace().rhs[sector]), pointer(op.workspace().q[sector]))
        assert op.profile.h2d_bytes == upload and op.profile.d2h_bytes >= 0
        np.testing.assert_allclose(op.host(out), h@x, rtol=1e-11, atol=1e-12)
        prev = op.profile.d2h_bytes
        op.matmat_into(xx[:, 0], out[:, 0], sector=sector)
        assert op.profile.d2h_bytes == prev and op.profile.h2d_bytes == upload
        np.testing.assert_allclose(op.host(out[:, 0]), h@x[:, 0], rtol=1e-11, atol=1e-12)
        assert abs(np.vdot(x[:,1], op.host(out[:,0])) - np.vdot(h@x[:,1], x[:,0])) < 3e-11
        aliased = op.array(x.copy())
        op.matmat_into(aliased, aliased, sector=sector)
        np.testing.assert_allclose(op.host(aliased), h@x, rtol=1e-11, atol=1e-12)
    d = np.einsum("pa,anm->pnm", pol, dip)
    dz, dy = work.rhs["intermediate"], work.rhs["initial"]
    work.dipole_into(op.array(z), dz, pol_dev)
    work.dipole_into(op.array(y), dy, pol_dev, adjoint=True)
    dz, dy = op.host(dz), op.host(dy)
    for j in range(3):
        np.testing.assert_allclose(dz[:, j], d[j]@z[:,j], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(dy[:, j], d[j].conj().T@y[:,j], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.vdot(y[:,j], dz[:,j]), np.vdot(dy[:,j], z[:,j]), atol=1e-12)


def test_resource_preflight_before_enumeration_upload_and_batch_reduction(monkeypatch):
    p = build_fock_problem("atomic_3d8")
    assert "bitstrings" not in vars(p.init_basis) and "bitstrings" not in vars(p.inter_basis)
    def forbidden(*args, **kwargs):
        pytest.fail("preflight enumerated or uploaded a basis")
    monkeypatch.setattr(FockSectorBasis, "bitstrings", property(forbidden))
    import mattercu.backends.fock as fock
    monkeypatch.setattr(fock, "prepare", forbidden)
    gpu = FockExecutionConfig(backend="cupy", device="cuda:1", rhs_batch=4, memory_headroom=.2)
    inv = ResourceInventory(2**34, {"cuda:0": 1, "cuda:1": 2**34}, 2**30, max_krylov_steps=32)
    one = estimate(p, replace(gpu, rhs_batch=1), inv)
    assert one.allocations_bytes["initial_q"] == 45*32*16
    assert one.allocations_bytes["intermediate_q"] == 60*32*16
    inv = replace(inv, max_memory_bytes=one.estimated_bytes)
    assert estimate(p, gpu, inv).rhs_batch == 1
    with pytest.raises(MemoryBudgetExceededError, match="limiting allocation"):
        estimate(p, replace(gpu, allow_batch_reduction=False), inv)
    with pytest.raises(MemoryBudgetExceededError, match="checkpoint_disk"):
        estimate(p, gpu, replace(inv, checkpoint_free_bytes=1))
    with pytest.raises(MemoryBudgetExceededError, match="resource_exceeded: host"):
        estimate(p, gpu, replace(inv, host_free_bytes=100))
    with pytest.raises(MemoryBudgetExceededError, match="limiting allocation"):
        build_fock_solver(p, execution=gpu, inventory=replace(inv, max_memory_bytes=100))
    ni, nn = FockSectorBasis(38,8,core_orbitals=6), FockSectorBasis(38,7,core_orbitals=6,n_core_particles=1)
    h, d = np.eye(38), np.zeros((3,38,38))
    big = FockProblem(p.parameters, ni, nn, None, None, h, h, (), (), d, 1, 0., 0., 0.)
    full = estimate(big, replace(gpu, rhs_batch=1, precision="mixed"),
                    ResourceInventory(2**51, {"cuda:1": 2**50}, max_krylov_steps=64))
    assert (full.hilbert_dim_init, full.hilbert_dim_inter) == (10518300, 20195136)
    assert full.host_allocations_bytes["strict_reference_and_fallback"] > 16*64*(ni.dim+nn.dim)
    assert full.memory_limit_bytes == int(.8*2**50)


@pytest.mark.parametrize("backend", ["numpy", "numba", "torch", "cupy"])
def test_topology_refresh_uses_private_coefficients(backend):
    cfg = available(backend)
    p = build_fock_problem("atomic_3d8")
    inv = ResourceInventory(2**31, 2**31)
    op = prepare(p, estimate(p,cfg,inv), execution=cfg)
    previous = op.topology
    x = op.array(np.ones(p.init_basis.dim, complex))
    out = op.empty(x.shape, "complex128")
    op.matmat_into(x,out)
    old = op.host(out).copy()
    new = replace(p, h1_init=p.h1_init*1.5)
    plan = estimate(new,cfg,inv)
    other = prepare(new,plan,execution=cfg)
    assert other.topology is previous
    other.matmat_into(x,out)
    updated = op.host(out).copy()
    assert np.max(abs(old-updated)) > .1
    op.matmat_into(x,out)
    np.testing.assert_array_equal(op.host(out),old)
    ws = op.workspace()
    op.prepare(new,plan)
    assert op.topology is previous and op.workspace() is ws
    op.matmat_into(x,out)
    np.testing.assert_allclose(op.host(out),updated, rtol=1e-12)
    h = p.h1_init.copy()
    h[0,2] = h[2,0] = .3
    variants = [replace(p,h1_init=h), replace(p,u2_terms_init=()), replace(p,manifold_dim=1)]
    b = p.init_basis
    variants.append(replace(p,init_basis=FockSectorBasis(b.n_orbitals,b.n_particles,core_orbitals=b.core_orbitals,
                                                          bitstrings=b.bitstrings[1:]),dense_order_init=None))
    for problem in variants:
        op.prepare(problem,estimate(problem,cfg,inv))
        assert op.topology is not previous


def test_invalid_symmetry_and_raw_tensor_dispatch():
    policy = FockExecutionConfig()
    h, d = np.zeros((4,4)), np.zeros((3,4,4))
    kwargs = dict(n_orbitals=4, n_particles_init=2, sz_twice_init=0, h1_init=h, h1_inter=h, u2_terms_inter=(),
                  dipole_1body=d, edge_energy_ev=1., gamma_ev=.2, solver_factory=build_fock_solver, execution=policy)
    with pytest.raises(ValueError, match="S_z"):
        MatrixFreeKrylovRIXSSolver.from_fock_tensors(u2_terms_init=[(0,3,2,0,.5j)], **kwargs)
    solver = MatrixFreeKrylovRIXSSolver.from_fock_tensors(u2_terms_init=[], **kwargs)
    assert isinstance(solver.operator.workspace(), ResidentKrylovWorkspace)
    assert solver.resource_plan().hilbert_dim_init == 4


@pytest.mark.parametrize("backend", ["numpy","numba","torch","torch_cuda","cupy","jax"])
def test_atomic_spectra_and_resident_iterations(backend, monkeypatch):
    pol = available(backend)
    problem = build_fock_problem("atomic_3d9")
    solver = build_fock_solver(problem, execution=pol, max_krylov_steps=16)
    op = solver.operator
    seed = op.array(np.arange(1,7, dtype=complex)[:,None])
    with monkeypatch.context() as m:
        def forbidden(*args, **kwargs):
            pytest.fail("Lanczos transferred data between host and device")
        m.setattr(op,"array",forbidden)
        m.setattr(op,"host",forbidden)
        with op.scope():
            solver._lanczos("intermediate", seed)
    dense = NiOClusterRIXSModel("atomic_3d9")
    om, axis = [852.9,853.25], np.linspace(-.05,2.5,51)
    ein, eout = [1,.3j,.2], [[0,1,0],[0,0,1]]
    for s in (solver, dense):
        assert np.isfinite(s.compute_xas(om,ein,20)).all()
    assert np.max(abs(solver.compute_xas(om,ein,20) - dense.compute_xas(om,ein,20))) < 1e-12
    for aggregation in ("sum","mean"):
        kw = dict(intrinsic_fwhm_ev=.04, temperature_k=20., outgoing_aggregation=aggregation)
        got = solver.compute_rixs_2d(om,axis,ein,eout, **kw)
        assert np.max(abs(got-dense.compute_rixs_2d(om,axis,ein,eout, **kw))) < 1e-12
    report = solver.profile_report()
    assert report.matvec_count and report.krylov_steps and report.shifted_solves
    assert report.projected_eigensolve_s and report.warmup_s and report.rank_peak_rss_bytes
    assert report.halo_bytes is None and report.overlap_s is None


def test_forward_batch_dispatch_exact_measures_and_xas(monkeypatch):
    p = build_fock_problem("atomic_3d8")
    solver = build_fock_solver(p)
    dense = NiOClusterRIXSModel("atomic_3d8")
    cfg = PredictionConfig(material="NdNiO2")
    cfg.channels.include_collective_magnon = False
    cfg.channels.local_model_type = "atomic_3d8"
    cfg.channels.exclude_local_gs_manifold_dim = 3
    cfg.instrument.apply_self_absorption = True
    cfg.instrument.normalization = "none"
    edges = np.array([-.3,-.04,-.025,.11,.27,.93,1.1,2.])
    scans = [ScanCondition(e,[.25,0,0],RIXSGeometry(e,130.,24.,18.),pol_out="unpolarized",temperature_k=20.)
             for e in (852.9,853.2,852.9)]
    calls = []
    original = solver.compute_scan_batch
    def batch(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(solver,"compute_scan_batch",batch)
    for aggregation in ("sum","mean"):
        def run(s):
            return evaluate_scan(cfg,ForwardInputs(local_solver=s,legacy_sampled_local=True),
                                 scans,edges,outgoing_aggregation=aggregation)
        got, ref = run(solver), run(dense)
        for field in ("intrinsic_spectrum","instrument_spectrum","legacy_local_density"):
            np.testing.assert_allclose(getattr(got,field), getattr(ref,field), atol=1e-11, rtol=1e-11)
        tails = got.out_of_window_weights["local_dd_ct"]
        assert min(tails)>0 and np.max(abs(np.array(tails)-ref.out_of_window_weights["local_dd_ct"])) < 1e-11
    assert len(calls) == 2 and len(calls[0][0]) == len(calls[0][3]) == 2
    assert np.isneginf(calls[0][1][0]) and np.isposinf(calls[0][1][-1])
    scans[1] = replace(scans[1], pol_out="sigma")
    np.testing.assert_allclose(run(solver).intrinsic_spectrum, run(dense).intrinsic_spectrum, atol=1e-11)
    assert calls[-1][3].shape == (2, 2, 3)


def test_predictor_resident_dispatch_parity():
    cfg = PredictionConfig(material="NdNiO2",dry_run=True,temperature_k=20.)
    cfg.geometry.ominc_ev = [852.8,853.05,853.3]
    cfg.geometry.eloss_ev = np.linspace(-.1,2.,43).tolist()
    cfg.geometry.q_rlu_list = [[.25,0,0]]
    cfg.uncertainty.propagate_parameter_uq = False
    cfg.channels.include_collective_magnon = False
    cfg.channels.local_model_type = "nio6_3d8_ct"
    predictor = build_predictor()
    cfg.channels.quantum_backend = "dense"
    dense = predictor.predict(cfg)
    cfg.channels.quantum_backend = "matrix_free_fock"
    actual = predictor.predict(cfg)
    assert np.max(abs(actual.rixs_map_instrument - dense.rixs_map_instrument)) < 1e-9
    assert actual.metadata["resource_plan"]["rhs_batch"] > 1
    assert actual.metadata["solver_profile"]["effective_precision"] == "fp64"


@pytest.mark.parametrize("fault", ["polarization","NaN","unsupported"])
def test_per_model_strict_replay_on_failure(fault,monkeypatch):
    policy = FockExecutionConfig(precision="mixed", resolvent_tolerance=2e-5)
    if fault == "unsupported":
        policy = replace(policy, backend="torch",device="unsupported")
    solver = build_fock_solver(build_fock_problem("atomic_3d9"),execution=policy)
    args = [852.9,853.15], np.r_[-np.inf, np.linspace(-.05,2.,42), np.inf], [1,.3j,.2], [[0,1,0],[0,0,1]]
    if fault != "unsupported":
        original = solver.candidate.compute_scan_batch
        def inject(*args, **kwargs):
            result = original(*args,**kwargs)
            if fault == "NaN":
                result.xas[0] = np.nan
            else:
                result.resolved_masses[:,0] *= 1.007
                result.resolved_masses[:,1] *= .993
            return result
        monkeypatch.setattr(solver.candidate,"compute_scan_batch",inject)
    got = solver.compute_scan_batch(*args)
    expected = solver.reference.compute_scan_batch(*args)
    np.testing.assert_array_equal(got.resolved_masses,expected.resolved_masses)
    np.testing.assert_array_equal(got.xas,expected.xas)
    report = solver.profile_report()
    assert report.effective_precision == "fp64" and report.requested == policy and report.fallback_s > 0
    assert not report.parity_passed and report.fallback_reason
    if fault == "polarization":
        assert "polarization" in report.fallback_reason
    elif fault == "NaN":
        assert "nonfinite" in report.fallback_reason
    if fault != "unsupported":
        assert report.parity_s > 0


def test_parity_secondary_peaks_dark_channels_and_residuals():
    policy = FockExecutionConfig()
    with pytest.raises(ValueError, match="allow_unverified_fast"):
        replace(policy,allow_unverified_fast=True)
    edges = np.arange(12)*.01
    a = np.zeros((1,2,11))
    a[0,0,[1,7]] = 1.,.04
    ref = ScanBatchResult(a,None,np.ones(1),0.,0.,"sum")
    kw = dict(loss_edges_ev=edges,xas_energies_ev=[853.])
    assert check_parity(ref,ref,policy,**kw) is None
    b = a.copy()
    b[0,1,5] = .5*policy.dark_channel_atol
    assert check_parity(replace(ref,resolved_masses=b),ref,policy,**kw) is None
    b[0,1,5] = 2*policy.dark_channel_atol
    assert check_parity(replace(ref,resolved_masses=b),ref,policy,**kw)
    b = a.copy()
    a[0,0,8], b[0,0,7], b[0,0,8] = .039, .039, .04
    assert "peak" in check_parity(replace(ref,resolved_masses=b),ref,policy,**kw)
    assert "eigen_residual" in check_parity(ref,replace(ref,eigen_residual=1e-5),policy,**kw)


def test_optional_imports_are_lazy():
    code = """
import sys
for key in ('torch','cupy','numba','jax','h5py','mpi4py'):
    sys.modules[key] = None
from mattercu.backends import build_fock_solver
from mattercu.backends.fock import cupy, torch, numba, jax
from mattercu.quantum.fock_problem import build_fock_problem
assert build_fock_solver(build_fock_problem('atomic_3d9')).resource_plan().backend == 'numpy'
"""
    subprocess.run([sys.executable,"-c",code],check=True)


def test_raw_kernel_cpp_variants_actions_and_large_indices(tmp_path):
    """Execute the shipped CUDA source with one host thread emulating a grid-stride launch."""
    compiler = shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler unavailable for the host CUDA syntax check")
    (tmp_path/"cuComplex.h").write_text("""
struct cuFloatComplex { float x, y; };
struct cuDoubleComplex { double x, y; };
""")
    header = """
#define __device__
#define __global__
#define __ffsll __builtin_ffsll
#define __popcll __builtin_popcountll
struct Dim { unsigned x, y; };
const Dim blockIdx={0,0}, threadIdx={0,0}, gridDim={1,1}, blockDim={1,1};
"""
    probe = """
extern "C" Index roundtrip(Index r, int v, int h, const Mask *choose) {
    Mask m=unrank(r,v,h,choose);
    return lookup(m,nullptr,0,1,v,h,0,0,choose);
}
"""
    source, lib = tmp_path/"fock.cpp", tmp_path/"fock.so"
    source.write_text(header+CUDA_SOURCE+probe)
    flags = []
    if sys.platform == "darwin":
        root = Path(subprocess.check_output(["xcrun","--show-sdk-path"], text=True).strip()).parent
        sdk = root / ("MacOSX" + platform.mac_ver()[0].split(".")[0] + ".sdk")
        if sdk.is_dir():
            flags = ["-isysroot",str(sdk)]
    subprocess.run([compiler,*flags,"-std=c++17","-Wall","-Werror","-shared","-fPIC","-I",str(tmp_path),
                    str(source),"-o",str(lib)],check=True)
    dll = CDLL(str(lib))
    choose = binomials()
    ptr = lambda a: c_void_p(a.ctypes.data)
    dll.roundtrip.argtypes, dll.roundtrip.restype = [c_int64,c_int,c_int,c_void_p], c_int64
    for n,h,rank in ((32,8,comb(32,8)-1),(50,10,2**32+91),(64,1,63),(64,0,0),(64,63,63)):
        assert dll.roundtrip(rank,n,h,ptr(choose)) == rank
    rng = np.random.default_rng(12)
    for model in ("atomic_3d8","projected"):
        problem, hi, hn, dip = fixture(model)
        cfg = FockExecutionConfig(backend="numba")
        # Exercise the common rule encoding without importing Numba or any CUDA runtime.
        from mattercu.backends.fock.base import ResidentOperator, sector_pair
        op = ResidentOperator(cfg).prepare(problem,estimate(problem,cfg))
        for name in ("initial","intermediate","absorption","emission"):
            src,dst = sector_pair(problem,name)
            pol = rng.normal(size=(2,3))+1j*rng.normal(size=(2,3))
            adjoint = name == "emission"
            d = np.einsum("pa,anm->pnm",pol,dip)
            matrices = {"initial":[hi]*2, "intermediate":[hn]*2, "absorption":d,
                        "emission":d.conj().transpose(0,2,1)}[name]
            t = op.tables[name]
            v,c = src.n_orbitals-src.core_orbitals,src.core_orbitals
            vout = dst.n_orbitals-dst.core_orbitals
            dst_masks = dst.bitstrings
            if not dst.explicit:
                dst_masks = np.empty(dst.dim, np.uint64)
                dll.make_masks(ptr(dst_masks),c_int64(dst.dim),c_int(vout),c_int(dst.n_particles),
                               c_int(dst.core_orbitals),c_int(dst.n_core_particles),ptr(choose))
                np.testing.assert_array_equal(dst_masks,dst.bitstrings)
            diagonal = t.get("diagonal",np.zeros(1,complex))
            if name in ("initial","intermediate"):
                from mattercu.backends.fock.base import term_values
                rules = op.topology.rules[name].diagonal
                values = term_values(problem)[name]
                checks = np.array([(c,o) for _,c,o,_ in rules], np.uint64)
                diag_coeff = np.array([values[k]*s for k,_,_,s in rules],complex)
                diagonal = np.empty(dst.dim, complex)
                dll.make_diag(ptr(dst_masks),c_int64(dst.dim),ptr(checks),ptr(diag_coeff),c_int64(len(rules)),
                              ptr(diagonal))
            for dtype, kernel, tol in ((np.complex128,dll.fock128,1e-12),(np.complex64,dll.fock64,1e-5)):
                x = (rng.normal(size=(4,src.dim))+1j*rng.normal(size=(4,src.dim))).astype(dtype)[::2].T
                out = np.zeros((dst.dim,6),dtype)[:,::3]
                args = [dst_masks,src.bitstrings,choose,t["bits"],t["offsets"],t["axes"],t["values"],
                        diagonal,pol,x,out]
                strides = [s//a.itemsize for a in (x,out,pol) for s in a.strides]
                kernel(*map(ptr,args),*map(c_int64,[dst.dim,src.dim,2,*strides]),
                       *map(c_int,[not src.explicit,v,src.n_particles,c,src.n_core_particles,
                                   name in ("emission","absorption"),adjoint]))
                expected = np.column_stack([matrices[i]@x[:,i] for i in range(2)])
                np.testing.assert_allclose(out,expected,rtol=tol,atol=tol)


def test_mixed_success_strict_snapshot_and_ritz_residuals():
    problem = build_fock_problem("nio6_3d8_ct")
    policy = FockExecutionConfig(precision="mixed", resolvent_tolerance=2e-5)
    gated = build_fock_solver(problem, execution=policy)
    # Exercise the same thick-restarted algorithm used by Torch and CuPy on the CT near-degenerate manifold.
    solver = gated.candidate
    e, v = solver._block_ritz("initial", solver.dim_init, solver._states.shape[1])
    np.testing.assert_allclose(e-e[0], solver.evals_init_ev, rtol=0, atol=2e-11)
    assert np.linalg.norm(solver._action("initial",v)-v*e,axis=0).max() < policy.eigen_tolerance
    problem.h1_init[0,0] += .8
    batch = gated.compute_scan_batch([852.9,853.15],[-np.inf,-.1,0.,.65,np.inf],
                                     [1,.3j,.2],[[0,1,0],[0,0,1]],temperature_k=20.)
    profile = gated.profile_report()
    assert profile.parity_passed and profile.effective_precision == "mixed"
    assert profile.problem_hash == gated.reference.profile_report().problem_hash
    assert batch.shifted_residual <= policy.resolvent_tolerance and profile.parity_s > 0
    assert gated.resource_plan().allocations_bytes["strict_reference_and_fallback"] > 0


def test_streamed_pp_exclusion_cutoff_and_zero_width_elastic():
    solver = build_fock_solver(build_fock_problem("atomic_3d9"), execution=FockExecutionConfig(rhs_batch=1))
    dense = NiOClusterRIXSModel("atomic_3d9")
    args = [853.1], np.array([-np.inf,-.2,0.,.2,1.,np.inf]), [1,.3j,.2], [[0,1,0],[0,0,1]]
    for pp, width, exclude in ((True,.025,2),(False,0.,0)):
        kw = dict(temperature_k=400., intrinsic_fwhm_ev=width, exclude_pp_only=pp,
                  exclude_gs_manifold_dim=exclude, energy_cutoff_ev=1.7, bin_integrals=True)
        np.testing.assert_allclose(solver.compute_rixs_2d(*args, **kw), dense.compute_rixs_2d(*args,**kw),
                                   rtol=1e-11, atol=1e-12)


def test_intermediate_projection_count_independent_of_energies_and_analysers(monkeypatch):
    solver = build_fock_solver(build_fock_problem("atomic_3d8"), execution=FockExecutionConfig(rhs_batch=2))
    original = solver._lanczos
    count = []
    def lanczos(sector, rhs):
        if sector == "intermediate":
            count.append(rhs.shape[1])
        return original(sector,rhs)
    monkeypatch.setattr(solver,"_lanczos",lanczos)
    kw = dict(temperature_k=20., xas_energies_ev=[850.,852.,853.,854.])
    solver.compute_scan_batch([853.1],[-np.inf,0.,1.,np.inf],[1,.2j,0],[[0,1,0]],**kw)
    single = sum(count)
    count.clear()
    solver.compute_scan_batch([852.7,853.1,853.4],[-np.inf,0.,1.,np.inf],[1,.2j,0],
                              [[0,1,0],[0,0,1],[1,0,0]], **kw)
    assert sum(count) == single > 0


def test_late_gate_failure_replays_earlier_scan_groups(monkeypatch):
    solver = build_fock_solver(build_fock_problem("atomic_3d9"),
                               execution=FockExecutionConfig(precision="mixed", resolvent_tolerance=2e-5))
    compute = solver.candidate.compute_scan_batch
    def perturb(*args, **opts):
        batch = compute(*args, **opts)
        if solver.accepted_emissions:
            batch.xas[0] = np.nan
        else:
            batch.resolved_masses *= 1.003
        return batch
    monkeypatch.setattr(solver.candidate, "compute_scan_batch", perturb)
    cfg = PredictionConfig(material="NdNiO2")
    cfg.channels.include_collective_magnon = False
    cfg.channels.local_model_type = "atomic_3d9"
    edges = np.linspace(-.1, 1.5, 24)
    scans = [ScanCondition(853., [.2,0,0], RIXSGeometry(853.,130.,24.), pol_in=p,
                           pol_out="unpolarized", temperature_k=20.) for p in ("pi","sigma")]
    got = evaluate_scan(cfg, ForwardInputs(local_solver=solver), scans, edges)
    strict = evaluate_scan(cfg, ForwardInputs(local_solver=solver.reference), scans, edges)
    assert solver.accepted_emissions == 1 and "nonfinite" in solver.reason
    np.testing.assert_array_equal(got.intrinsic_spectrum, strict.intrinsic_spectrum)
    np.testing.assert_array_equal(got.out_of_window_weights["local_dd_ct"], strict.out_of_window_weights["local_dd_ct"])
