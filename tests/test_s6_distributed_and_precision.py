"""Rank-local actions, collective Lanczos, native KH spectra and strict replay."""
from dataclasses import replace
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np
import pytest

from mattercu.backends.fock import DistributedFockOps, HaloPlan, RowPartition, build_fock_solver, estimate, prepare
from mattercu.contracts import FockExecutionConfig
from mattercu.quantum.fock_problem import FockProblem, build_fock_problem
from mattercu.quantum.matrix_free_fock import FockSectorBasis

TOL = dict(rtol=1e-11, atol=1e-12)


def small_problem():
    atomic = build_fock_problem("atomic_3d9")
    h = np.zeros((8, 8), complex)
    u = np.eye(5, dtype=complex)
    u[np.ix_([1, 4], [1, 4])] = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
    h[:5, :5] = (u*np.array([0., 2e-8, .4, 1.3, 2.])) @ u.conj().T
    h[5:, 5:] = [[.1, 0, -.1j], [0, .5, 0], [.1j, 0, .9]]
    d = np.zeros((3, 8, 8), complex)
    d[0, 5, [0, 4]], d[1, 7, [0, 2]], d[2, 6, [1, 3]] = [1, .2j], [.3j, 1.2], [-.4, .5]
    return FockProblem(atomic.parameters, FockSectorBasis(8, 1, core_orbitals=3),
                       FockSectorBasis(8, 0, core_orbitals=3, n_core_particles=1), None, None,
                       h, h.copy(), (), (), d, 1, 0., 0., 0.)


def compare_actions(comm, mode, *, transport="inprocess", backend="numpy", ranks=2):
    p = small_problem()
    cfg = FockExecutionConfig(backend=backend, device="cuda" if transport == "nccl" else "cpu", rhs_batch=2)
    ops = DistributedFockOps(p, execution=cfg, ranks=ranks, comm=comm, transport=transport, transport_mode=mode)
    strict = FockExecutionConfig(rhs_batch=2)
    ref = prepare(p, estimate(p, strict), execution=strict)
    pol = np.array([[1, .2j, -.1], [.3j, .7, -.8]])
    counts = 0
    for name in ("initial", "intermediate", "absorption", "emission"):
        sector = "initial" if name in ("initial", "absorption") else "intermediate"
        dest = "initial" if name in ("initial", "emission") else "intermediate"
        part, output = ops.partitions[sector], ops.partitions[dest]
        x = np.zeros((part.size, 2), complex)
        # Rank zero can obtain any nonzero output only through communication.
        x[part.rows(1)] = [1j, -.7]
        y = np.empty((output.size, 2), complex)
        kw = pol if name in ("absorption", "emission") else None
        if kw is None:
            ref.matmat_into(x, y, sector=sector)
        else:
            ref.dipole_into(x, y, kw, adjoint=name == "emission")
        got = ops.apply(name, ops.shard(x, sector), kw)
        np.testing.assert_allclose(ops.op.host(got), y[output.rows(ops.rank)], **TOL)
        if name == "initial" and ranks == 2:
            assert np.any(y[part.rows(0)])
        plan = ops.actions[name].plan
        np.testing.assert_array_equal(plan.owners, part.owners(plan.remote_rows))
        assert plan.recv_offsets[-1] == len(plan.remote_rows)
        if mode == "halo":
            counts += len(plan.remote_rows)*32
        else:
            counts += (ranks-1)*((part.size+ranks-1)//ranks)*32
    report = ops.profile_report()
    assert report.halo_bytes == sum(ops.comm.gather(counts))
    assert report.halo_s > 0 and 0 <= report.overlap_s <= report.halo_s
    assert len(report.rank_peak_rss_bytes) == ranks and report.comm_compute_ratio > 0
    if transport != "inprocess":
        seed = ops.shard(np.arange(1, 6, dtype=complex))
        e, _, res = ops.ritz("initial", seed, k=2)
        np.testing.assert_allclose(e, [0., 2e-8], **TOL)
        assert res.max() < 1e-12 and ops.profile_report().packed_projection_bytes > 0
    ops.close()
    return report.halo_bytes


def test_uneven_and_empty_shards_and_costed_allgather():
    p = RowPartition(2**35+13, 3)
    np.testing.assert_array_equal(p.owners(p.offsets[1:-1]), [1, 2])
    np.testing.assert_array_equal(p.owners(p.offsets[1:]-1), [0, 1, 2])
    assert p.offsets.dtype == np.int64
    far = 2**32+3
    def requests(parts):
        assert parts[2].tolist() == [far]
        return [np.array([], dtype=np.int64), np.array([far]), np.array([], dtype=np.int64)]
    halo = HaloPlan.build(p, p, 0, [p.offsets[2]+far]*2, requests)
    assert halo.pack_indices.tolist() == [far] and halo.owners.tolist() == [2]
    with pytest.raises(ValueError):
        p.owners(np.array([p.size]))
    for ranks in (2, 6):
        halo, gather = [DistributedFockOps.simulate(ranks, lambda c: compare_actions(c, mode, ranks=ranks))
                        for mode in ("halo", "allgather")]
        assert 0 < halo[0] < gather[0]
        assert len(set(halo)) == len(set(gather)) == 1


def test_sharded_near_degenerate_ritz_and_analyser_resolved_spectra():
    p = small_problem()
    h, hn = p.h1_init[:5, :5], p.h1_inter[5:, 5:]
    energy, states = np.linalg.eigh(h)
    seed = np.arange(1, 6)+np.arange(5)[::-1]*.3j
    edges = np.r_[-np.inf, np.linspace(-.1, 2.2, 25), np.inf]
    incident, ein, outs = [.2, .7], np.array([.8, .2j, .1]), np.array([[1, 0, .3j], [0, 1, .2]])
    def rank(comm):
        op = DistributedFockOps(p, comm=comm)
        rhs = op.shard(seed)
        zero = op.lanczos("initial", rhs*0)
        assert zero.q.shape == (len(rhs), 0) and zero.norm == 0
        q = op.lanczos("initial", rhs)
        stats = op.profile_report()
        assert stats.packed_projection_count == 2*5
        assert stats.packed_projection_bytes == 2*sum(range(1, 6))*16
        assert stats.reduction_s > 0 and stats.reduction_count == 1+1+3*5
        e, v, residual = op.ritz("initial", rhs, k=2)
        ground = op.shard(states[:, 0])
        scalar_energy, _, scalar_residual = op.ritz("initial", ground)
        np.testing.assert_allclose(scalar_energy, energy[:1], **TOL)
        np.testing.assert_allclose(scalar_residual, 0., **TOL)
        scan = op.spectrum(ground, energy[0], incident, edges, ein, outs, gamma=.3)
        dark = op.spectrum(ground, energy[0], incident, edges, ein*0, outs, gamma=.3)
        assert not dark.resolved_masses.any() and not dark.xas.any()
        return q.q, e, v, residual, scan
    result = DistributedFockOps.simulate(2, rank)
    q = np.vstack([row[0] for row in result])
    v = np.vstack([row[2] for row in result])
    np.testing.assert_allclose(q.conj().T @ q, np.eye(5), **TOL)
    np.testing.assert_allclose(v @ v.conj().T, states[:, :2] @ states[:, :2].conj().T, **TOL)
    dip = p.dipole_1body[:, 5:, :5]
    source = np.einsum("a,anm,m->n", ein, dip, states[:, 0])
    expected = []
    for om in incident:
        phi = np.linalg.solve((om+energy[0]+.3j)*np.eye(3)-hn, source)
        weights = [abs(states.conj().T @ np.einsum("a,anm->nm", pol, dip).conj().T @ phi)**2 for pol in outs]
        profiles = np.diff(np.arctan((edges[:, None]-(energy-energy[0]))/.04), axis=0)/np.pi
        expected.append(np.asarray(weights) @ profiles.T)
    for _, e, _, res, scan in result:
        np.testing.assert_allclose(e, energy[:2], **TOL)
        np.testing.assert_allclose(res, np.linalg.norm(h@v-v*e, axis=0), atol=1e-13)
        assert res.max() < 1e-12 and scan.eigen_residual < 1e-12 and scan.shifted_residual < 1e-12
        np.testing.assert_allclose(scan.resolved_masses, expected, **TOL)


def test_exact_breakdown_opens_orthogonal_blocks_for_repeated_ritz_values():
    p = small_problem()
    h = p.h1_init.copy()
    h[:5, :5] = np.diag([0., 0., 0., 1., 2.])
    p = replace(p, h1_init=h)
    def worker(comm):
        op = DistributedFockOps(p, comm=comm)
        return op.ritz("initial", op.shard(np.eye(5, dtype=complex)[-1]), k=3)
    rows = DistributedFockOps.simulate(3, worker)
    v = np.vstack([vectors for _, vectors, _ in rows])
    np.testing.assert_allclose(v @ v.conj().T, np.diag([1, 1, 1, 0, 0]), **TOL)
    for energies, _, residuals in rows:
        np.testing.assert_allclose(energies, 0., **TOL)
        np.testing.assert_allclose(residuals, 0., **TOL)


def test_frozen_scaling_dimensions_and_preflight_without_enumeration(monkeypatch):
    from types import SimpleNamespace
    b = run_path(str(Path(__file__).resolve().parents[1]/"benchmarks/run_s6_hpc_scaling.py"))
    def forbidden(*args):
        pytest.fail("resource preflight enumerated Fock rows")
    monkeypatch.setattr(FockSectorBasis, "bitstrings", property(forbidden))
    strong = [(134596, 255024), (1184040, 2260440), (10518300, 20195136)]
    weak = [(116280, 232560), (1038312, 2076624), (4686825, 9373650)]
    env = SimpleNamespace(size=2, gather=lambda x: [x, x])
    policy = FockExecutionConfig(rhs_batch=1)
    for case, dims in zip(b["STRONG"], strong):
        p = b["problem"](case, 2)
        assert (p.init_basis.dim, p.inter_basis.dim) == case.dimensions(2) == dims
        plan, record = b["preflight"](p, policy, SimpleNamespace(max_memory_mb=1), env, "allgather", True)
        assert plan is None and record["status"] == "resource_exceeded"
        assert "limiting allocation" in record["reason"] and record["limiting_allocation_bytes"] > 0
        assert record["required_bytes"] > record["available_bytes"]
    for case, sizes in zip(b["WEAK"], weak):
        for ranks, size in enumerate(sizes, 1):
            p = b["problem"](case, ranks)
            assert (p.init_basis.dim, p.inter_basis.dim) == (size, size)
            core = p.h1_init[case.v:, case.v:]
            assert np.all(np.count_nonzero(core, axis=1) == 2)
            assert RowPartition(size, ranks).rows(0).stop == sizes[0]


def test_distributed_scaling_replays_failed_mixed_emissions(monkeypatch):
    from types import SimpleNamespace
    from mattercu.backends.fock.base import problem_hash
    from mattercu.backends.fock.distributed import _Comm
    bench = run_path(str(Path(__file__).resolve().parents[1]/"benchmarks/run_s6_hpc_scaling.py"))
    scan = bench["ground_and_scan"]
    def fail_mixed(op, x, policy):
        if policy.precision == "mixed":
            raise FloatingPointError("nonfinite global recurrence")
        return scan(op, x, policy)
    monkeypatch.setitem(bench["scale"].__globals__, "ground_and_scan", fail_mixed)
    args = SimpleNamespace(max_memory_mb=64, repeats=5)
    case = bench["Case"]("small_weak_ring", "weak", 4, 1)
    problem = bench["problem"](case, 2)
    policy = FockExecutionConfig(rhs_batch=1, precision="mixed")
    def worker(comm):
        env = _Comm("inprocess", comm, 2, policy)
        plan, _ = bench["preflight"](problem, policy, args, env, "halo", True)
        row = bench["scale"](case, problem, policy, plan, args, env, "halo")
        profile = row["profile"]
        assert row["status"] == "ok" and row["eigen_residual"] < 1e-12 and row["shifted_residual"] < 1e-12
        assert profile["problem_hash"] == problem_hash(problem) and profile["effective_precision"] == "fp64"
        assert profile["requested"]["precision"] == "mixed" and profile["parity_s"] >= profile["fallback_s"] > 0
        assert len(row["precision_checks"]) == 6
        assert all(c["fallback_reason"] == "nonfinite global recurrence" for c in row["precision_checks"])
        return row["integrated_analyser_weights"]
    weights = DistributedFockOps.simulate(2, worker)
    np.testing.assert_allclose(weights[0], weights[1], **TOL)


@pytest.mark.parametrize("fault", ["polarization", "NaN", "unsupported"])
def test_strict_fallback_preserves_original_problem_even_after_input_changes(monkeypatch, fault):
    p = build_fock_problem("atomic_3d9")
    strict = build_fock_solver(p)
    original_hash = strict.profile_report().problem_hash
    policy = FockExecutionConfig(precision="mixed", resolvent_tolerance=2e-5)
    if fault == "unsupported":
        policy = replace(policy, backend="torch", device="unsupported")
    model = build_fock_solver(p, execution=policy)
    p.h1_init[:] = 0
    if model.candidate is not None:
        evaluate = model.candidate.compute_scan_batch
        def damage(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            if fault == "NaN":
                result.xas[0] = np.nan
            else:
                result.resolved_masses[:, 0] *= 1.007
                result.resolved_masses[:, 1] *= .993
            return result
        monkeypatch.setattr(model.candidate, "compute_scan_batch", damage)
    args = [852.9, 853.15], np.linspace(-.1, 2., 48), [1, .3j, .2], [[0, 1, 0], [0, 0, 1]]
    got, reference = model.compute_scan_batch(*args), strict.compute_scan_batch(*args)
    np.testing.assert_allclose(got.resolved_masses, reference.resolved_masses, **TOL)
    prof = model.profile_report()
    assert prof.problem_hash == original_hash and prof.effective_precision == "fp64"
    assert prof.fallback_reason and prof.fallback_s > 0 and prof.parity_s > 0 and not prof.parity_passed


@pytest.mark.parametrize("transport,backend", [("gloo", "torch"), ("nccl", "cupy"), ("nccl", "torch"), ("mpi", "numpy")])
def test_live_local_transports(transport, backend, tmp_path):
    import shutil
    cmd = [sys.executable, __file__, transport, backend, str(tmp_path/"group")]
    if transport == "mpi":
        pytest.importorskip("mpi4py.MPI")
        launcher = shutil.which("mpiexec")
        if not launcher:
            pytest.skip("MPI launcher unavailable")
        subprocess.run([launcher, "-n", "2", *cmd], timeout=90, check=True)
        return
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not getattr(torch.distributed, f"is_{transport}_available")():
        pytest.skip(f"{transport} transport unavailable")
    if transport == "nccl" and torch.cuda.device_count() < 2:
        pytest.skip("NCCL requires two local GPUs")
    if backend == "cupy":
        pytest.importorskip("cupy")
    jobs = [subprocess.Popen(cmd, env={**os.environ, "RANK": str(r), "LOCAL_RANK": str(r), "WORLD_SIZE": "2"})
            for r in range(2)]
    try:
        assert [job.wait(timeout=90) for job in jobs] == [0, 0]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
                job.wait()


if __name__ == "__main__":
    transport, backend, path = sys.argv[1:]
    if transport != "mpi":
        import torch
        import torch.distributed as dist
        if transport == "nccl":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(transport, init_method=Path(path).as_uri(), rank=int(os.environ["RANK"]), world_size=2)
    for mode in ("halo", "allgather"):
        compare_actions(None, mode, transport=transport, backend=backend)
    if transport != "mpi":
        dist.destroy_process_group()
