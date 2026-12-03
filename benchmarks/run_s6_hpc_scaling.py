"""Frozen S6 Fock workloads. Launch once per placement and pass its JSON to --baseline."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import importlib.metadata
import importlib.util
import json
from math import comb
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
GPU_PYTHON = "/home/user/hnhuang/astroai_env/bin/python"
SEED = 1506
FIXED_STEPS = 8
MAX_STEPS = 64
INCIDENT = (-1., .25)
LOSS = (-.5, 5., 110)
IN = (1., .2j, .15)
OUT = ((0., 1., 0.), (0., 0., 1.))


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    v: int = 0
    h: int = 0
    challenge: bool = False

    def dimensions(self, ranks):
        if self.kind == "weak":
            n = 3*ranks*comb(self.v, self.h)
            return n, n
        if self.kind == "strong":
            return comb(self.v, self.h), 6*comb(self.v, self.h-1)
        if self.kind == "s1":
            return (comb(24, 6),)
        return (45, 60) if self.name == "atomic_3d8" else (190, 120)

    def manifest(self):
        entry = asdict(self)
        entry["dimensions_by_ranks"] = {str(n): self.dimensions(n) for n in (1, 2)}
        if self.kind == "s1":
            entry.update(operation="1 complex128 matvec and eigsh", k=1, which="SA", tolerance=1e-6, maxiter=300)
        elif self.kind == "crossover":
            entry.update(model_overrides={}, relative_to_edge_ev=[-.1, .2], temperature_k=20.,
                         krylov_cap=max(self.dimensions(1)), retained_states=16)
        else:
            entry.update(incident_raw_ev=INCIDENT, fixed_steps=FIXED_STEPS, krylov_cap=MAX_STEPS,
                         ground_state_restarts=6, spectrum_change_tolerance=1e-6,
                         core_orbitals_by_ranks=[3, 6] if self.kind == "weak" else [6, 6])
        return entry


CROSSOVER = (Case("atomic_3d8", "crossover"), Case("nio6_3d8_ct", "crossover"))
STRONG = tuple(Case(f"v{v}h{h}", "strong", v, h, v == 32) for v, h in ((24, 6), (28, 7), (32, 8)))
WEAK = tuple(Case(f"v{v}h{h}", "weak", v, h, v == 26) for v, h in ((20, 6), (24, 7), (26, 8)))
SUITES = {"strong": (*STRONG, Case("s1_hubbard_ring", "s1", 24, 6)), "weak": WEAK, "crossover": CROSSOVER,
          "mpi-tasks": CROSSOVER, "slurm-array": CROSSOVER}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=SUITES, default="crossover")
    p.add_argument("--backend", choices=("numpy", "numba", "cupy", "torch"), default=None,
                   help="Defaults to numpy on CPU and cupy for GPU arrays")
    p.add_argument("--device", choices=("cpu", "cuda"), help="torch and cupy default to CUDA")
    p.add_argument("--transport", choices=("inprocess", "mpi", "gloo", "nccl"))
    p.add_argument("--transport-mode", choices=("both", "halo", "allgather"), default="both")
    p.add_argument("--precision", choices=("fp64", "mixed"), default="fp64")
    p.add_argument("--threads", type=int, default=1, help="BLAS, OpenMP, torch and Numba threads per rank")
    p.add_argument("--repeats", type=int, default=5, help="Warmed repetitions, minimum 5")
    p.add_argument("--challenge", action="store_true")
    p.add_argument("--case", help="One named case from the suite")
    p.add_argument("--ranks", type=int, help="Preview a placement on dry-run, or verify live launcher size")
    p.add_argument("--max-memory-mb", type=float, default=None, help="Additional per-rank allocation cap")
    p.add_argument("--baseline", type=Path, help="One-rank report from the same campaign")
    p.add_argument("--output", type=Path, help="Compact JSON destination (default stdout)")
    p.add_argument("--store", type=Path, default=Path("s6-task-store"), help="Shared resumable NPZ TaskStore")
    p.add_argument("--array-python", default=GPU_PYTHON)
    p.add_argument("--script", type=Path, help="Write the verified slurm-array submission script")
    p.add_argument("--execute", action="store_true", help="Submit the verified slurm-array script with sbatch")
    p.add_argument("--dry-run", action="store_true", help="Inspect manifest and memory plans without enumerating sectors")
    p.add_argument("--array-element", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--expected-code-hash", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.repeats < 5 or a.threads < 1 or (a.ranks is not None and a.ranks < 1):
        p.error("repeats >= 5, threads >= 1 and ranks >= 1 required")
    if a.max_memory_mb is not None and not 0 < a.max_memory_mb < float("inf"):
        p.error("max-memory-mb must be positive and finite")
    if a.execute and (a.suite != "slurm-array" or a.dry_run or a.array_element):
        p.error("--execute submits a slurm-array campaign")
    if a.script and (a.suite != "slurm-array" or a.array_element):
        p.error("--script requires the slurm-array suite")
    if a.case and a.suite in ("mpi-tasks", "slurm-array"):
        p.error("The four-task fan-out manifest is indivisible")
    a.backend = a.backend or ("cupy" if a.suite == "slurm-array" else "numpy")
    a.device = a.device or ("cuda" if a.backend in ("cupy", "torch") else "cpu")
    if (a.backend in ("numpy", "numba") and a.device != "cpu") or (a.backend == "cupy" and a.device != "cuda"):
        p.error("Backend and device are incompatible")
    return a


def problem(case, ranks):
    import numpy as np
    from mattercu.quantum.fock_problem import FockProblem, build_fock_problem
    from mattercu.quantum.matrix_free_fock import FockSectorBasis
    if case.kind == "crossover":
        return build_fock_problem(case.name, temperature_k=20.)
    v, h = case.v, case.h
    core = 3*ranks if case.kind == "weak" else 6
    atomic = build_fock_problem("atomic_3d8")
    hi = np.zeros((v+core, v+core), complex)
    for j in range(v):
        hi[j, (j+1) % v] = hi[(j+1) % v, j] = -.35
        hi[j, j] = .05*(j % 3)
    # Full local Slater block on two spatial orbitals, including exchange and pair hopping.
    terms = tuple(t for t in atomic.u2_terms_init if max(t[:4]) < 4)
    d = np.zeros((3, v+core, v+core), complex)
    if case.kind == "weak":
        for j in range(core):
            a, b = v+j, v+(j+1) % core
            hi[a, b] = hi[b, a] = -.27
            d[0, a, a], d[1, a, b], d[2, b, a] = 1., .5j, -.5j
        bi = bn = FockSectorBasis(v+core, h, core_orbitals=core, n_core_particles=1)
        hn = hi.copy()
    else:
        bi = FockSectorBasis(v+core, h, core_orbitals=core)
        bn = FockSectorBasis(v+core, h-1, core_orbitals=core, n_core_particles=1)
        hn = hi.copy()
        hn[v:, v:] = atomic.h1_inter[10:, 10:]
        d[:, v:, :10] = atomic.dipole_1body[:, 10:, :10]
    return FockProblem(atomic.parameters, bi, bn, None, None, hi, hn, terms, terms, d, 1, 0., 0., 0.)


def seed_shard(partition, rank):
    """Globally indexed Philox blocks give identical input for every partition."""
    import numpy as np
    from mattercu.contracts.quantum_solver import sample_rng
    s = partition.rows(rank)
    out = np.empty(s.stop-s.start, complex)
    for block in range(s.start//4096, (s.stop+4095)//4096):
        a, b = max(s.start, block*4096), min(s.stop, (block+1)*4096)
        rng = sample_rng(SEED, block, 1)
        values = rng.normal(size=4096)+1j*rng.normal(size=4096)
        out[a-s.start:b-s.start] = values[a-block*4096:b-block*4096]
    return out


def command(*args):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=45)
        return {"exit": p.returncode, "output": (p.stdout or p.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"unavailable": str(exc)}


def inventory(gpu, measure_peer):
    from mattercu.contracts.hashing import code_tree_hash, file_hash
    libs = {}
    for name in ("numpy", "scipy", "torch", "numba", "mpi4py", "h5py", "cupy", "cupy-cuda12x"):
        try:
            libs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libs[name] = None
    data = dict(host=platform.node(), machine=platform.machine(), python=sys.executable, libraries=libs,
                cpu_count=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                git=command("git", "-C", str(ROOT), "rev-parse", "HEAD"), code_hash=code_tree_hash(),
                harness_hash=file_hash(Path(__file__).resolve()),
                gpus=command("nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv,noheader"),
                topology=command("nvidia-smi", "topo", "-m"), p2p={"unavailable": "requires two visible CUDA devices"})
    if gpu:
        try:
            import torch
            data["torch_cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                data["nccl"] = torch.cuda.nccl.version()
        except (ImportError, RuntimeError, AttributeError):
            pass
        try:
            import cupy as cp
            data["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
            data["cuda_driver"] = cp.cuda.runtime.driverGetVersion()
            if measure_peer and cp.cuda.runtime.getDeviceCount() >= 2:
                n = 8*2**20
                pairs = []
                for src, dst in ((0, 1), (1, 0)):
                    access = bool(cp.cuda.runtime.deviceCanAccessPeer(dst, src))
                    result = dict(source=src, destination=dst, peer_access=access)
                    if access:
                        with cp.cuda.Device(src):
                            a = cp.ones(n, dtype=cp.uint8)
                            cp.cuda.get_current_stream().synchronize()
                        with cp.cuda.Device(dst):
                            try:
                                cp.cuda.runtime.deviceEnablePeerAccess(src)
                            except cp.cuda.runtime.CUDARuntimeError as exc:
                                if exc.status != 704:  # cudaErrorPeerAccessAlreadyEnabled
                                    raise
                            b = cp.empty(n, dtype=cp.uint8)
                            stream = cp.cuda.get_current_stream()
                            def copy_peer():
                                cp.cuda.runtime.memcpyPeerAsync(b.data.ptr, dst, a.data.ptr, src, n, stream.ptr)
                            copy_peer()
                            stream.synchronize()
                            start, end = cp.cuda.Event(), cp.cuda.Event()
                            start.record()
                            for _ in range(8):
                                copy_peer()
                            end.record()
                            end.synchronize()
                            result["GB_per_s"] = float(8*n/(cp.cuda.get_elapsed_time(start, end)*1e6))
                            result["verified"] = bool(cp.all(b == 1).item())
                    pairs.append(result)
                data["p2p"] = pairs
        except (ImportError, RuntimeError, OSError) as exc:
            data["p2p"] = {"unavailable": str(exc)}
            if measure_peer and shutil.which("p2pBandwidthLatencyTest"):
                data["p2p"] = command("p2pBandwidthLatencyTest")
    return data


def layout(a):
    from types import SimpleNamespace
    mpi_size = int(os.getenv("OMPI_COMM_WORLD_SIZE", os.getenv("PMI_SIZE", "1")))
    world = int(os.getenv("WORLD_SIZE", str(mpi_size)))
    preview_size = a.ranks or world
    use_mpi = mpi_size > 1 or (a.suite == "mpi-tasks" and (preview_size > 1 or importlib.util.find_spec("mpi4py") is not None))
    transport = a.transport or ("mpi" if use_mpi else
                                ("nccl" if a.device == "cuda" else "gloo") if preview_size > 1 else "inprocess")
    if (a.dry_run and world == 1) or (a.suite == "slurm-array" and not a.array_element):
        rank = int(os.getenv("RANK", os.getenv("OMPI_COMM_WORLD_RANK", os.getenv("PMI_RANK", "0"))))
        return SimpleNamespace(size=a.ranks or world, rank=rank, name=transport, gather=lambda x: [x], group=None)
    from mattercu.backends.fock.distributed import _Comm
    from mattercu.contracts import FockExecutionConfig
    if transport == "inprocess" and world > 1:
        raise ValueError("A multi-process launch requires a matching process-group transport")
    return _Comm(transport, None, a.ranks, FockExecutionConfig(backend=a.backend, device=a.device))


def policy_for(a, env):
    from mattercu.contracts import FockExecutionConfig
    device = "cuda:"+os.getenv("LOCAL_RANK", "0") if a.device == "cuda" else "cpu"
    return FockExecutionConfig(backend=a.backend, device=device, precision=a.precision, rhs_batch=1)


def preflight(p, policy, a, env, mode, distributed):
    from mattercu.backends.fock import ResourceInventory, estimate, measure_inventory
    from mattercu.backends.fock.base import CapabilityError
    from mattercu.contracts import MemoryBudgetExceededError
    fault = plan = None
    steps = MAX_STEPS if distributed else max(p.init_basis.dim, p.inter_basis.dim)
    try:
        inv = measure_inventory(policy, max_krylov_steps=steps, retained_states=16 if not distributed else 1,
                                max_memory_mb=float("inf") if a.max_memory_mb is None else a.max_memory_mb)
        # All target ranks share one host. Each process budgets its own device.
        inv = replace(inv, host_free_bytes=inv.host_free_bytes//env.size)
        plan = estimate(p, policy, inv, ranks=env.size if distributed else 1, distributed=distributed, transport_mode=mode)
    except MemoryBudgetExceededError as exc:
        fault = {"status": "resource_exceeded", "reason": str(exc), "limiting_allocation": str(exc), **exc.details}
    except (ImportError, OSError, CapabilityError) as exc:
        # Dry-run sizing is possible without the runtime. These capacities never admit a live job.
        sizing = ResourceInventory(2**62, 2**62, max_krylov_steps=steps, retained_states=1 if distributed else 16)
        sizes = estimate(p, policy, sizing, ranks=env.size if distributed else 1, distributed=distributed,
                         transport_mode=mode)
        values = {**sizes.host_allocations_bytes, **sizes.allocations_bytes}
        largest = max(values, key=values.get)
        fault = {"status": "unavailable", "reason": str(exc), "limiting_allocation": largest,
                 "limiting_allocation_bytes": values[largest], "available_bytes": None}
    faults = env.gather(fault)
    if any(faults):
        return None, {"ranks": faults, **next(f for f in faults if f)}
    allocations = {**plan.host_allocations_bytes, **plan.allocations_bytes}
    limiting = max(allocations, key=allocations.get)
    return plan, {"status": "admitted", "limiting_allocation": limiting,
                  "limiting_allocation_bytes": allocations[limiting], "plans": env.gather(plan.to_dict())}


def distribution(times):
    import numpy as np
    lo, med, hi = np.percentile(times, [25, 50, 75])
    return dict(warm_median_s=float(med), warm_iqr_s=float(hi-lo), warm_quartiles_s=[float(lo), float(hi)],
                samples_s=times)


def timed(env, fn):
    env.gather(None)
    start = perf_counter()
    result = fn()
    return result, max(env.gather(perf_counter()-start))


def crossover(case, p, policy, plan, a, env):
    import numpy as np
    from mattercu.backends.fock import build_fock_solver
    from mattercu.backends.fock.base import problem_hash
    from mattercu.contracts import ParameterSpec, PredictionConfig
    from mattercu.contracts.hashing import canonical_hash
    from mattercu.workflows.hpc import build_predictor
    tic = perf_counter()
    params = p.parameters
    cfg = PredictionConfig(dry_run=True, temperature_k=p.temperature_k)
    cfg.channels.local_model_type = case.name
    cfg.channels.quantum_backend = "matrix_free_fock"
    cfg.channels.fock_execution = policy
    cfg.channels.max_krylov_steps, cfg.channels.max_solver_memory_mb = plan.krylov_steps, plan.memory_limit_bytes/2**20
    cfg.channels.include_collective_magnon = False
    cfg.uncertainty.propagate_parameter_uq = False
    cfg.geometry.ominc_ev = [params.edge_energy_ev+v for v in (-.1, .2)]
    cfg.geometry.eloss_ev, cfg.geometry.q_rlu_list = np.linspace(*LOSS).tolist(), [[.25, 0., 0.]]
    cfg.parameters = {k: ParameterSpec(getattr(params, k)) for k in
                      ("edge_energy_ev", "zeta_2p_ev", "zeta_3d_ev", "F2_dd_ev", "F4_dd_ev",
                       "F0_dp_ev", "F2_dp_ev", "G1_dp_ev", "G3_dp_ev")}
    cfg.parameters.update(crystal_field_hole_diag_ev=ParameterSpec(params.crystal_field_ev.diagonal().real.tolist()),
                          U_dd_ev=ParameterSpec(params.F0_dd_ev), core_hole_gamma_ev=ParameterSpec(params.gamma_ev))
    predictor = build_predictor()
    prediction = predictor.predict(cfg)
    cold_e2e = perf_counter()-tic
    e2e_times = []
    for _ in range(a.repeats):
        prediction, elapsed = timed(env, lambda: predictor.predict(cfg))
        e2e_times.append(elapsed)
    full_profile = prediction.metadata["solver_profile"]
    if full_profile["problem_hash"] != problem_hash(p):
        raise ValueError("Predictor changed the frozen crossover Hamiltonian")
    tic = perf_counter()
    solver = build_fock_solver(p, execution=policy, max_krylov_steps=plan.krylov_steps, n_init_states=plan.retained_states,
                               max_memory_mb=plan.memory_limit_bytes/2**20)
    args = ([p.parameters.edge_energy_ev+e for e in (-.1,.2)], np.linspace(*LOSS), IN, OUT)
    def scan():
        return solver.compute_scan_batch(*args, temperature_k=20.)
    result = scan()
    cold = perf_counter()-tic
    times = [timed(env, scan)[1] for _ in range(a.repeats)]
    summary = distribution(e2e_times)
    op = solver.operator
    with op.scope():
        x = op.array(np.ones(p.init_basis.dim, dtype=complex), op.vector_dtype)
        out = op.empty(tuple(x.shape), op.vector_dtype)
        def matvec():
            op.matmat_into(x, out)
            op.synchronize()
        matvec()
        actions = distribution([timed(env, matvec)[1] for _ in range(a.repeats)])
    profile = solver.profile_report()
    return dict(status="ok" if result.eigen_residual <= policy.eigen_tolerance and
                result.shifted_residual <= policy.resolvent_tolerance else "unconverged",
                cold_wall_s=cold_e2e, **summary, spectra_per_s=len(prediction.scan_conditions)/summary["warm_median_s"],
                matvec=actions, matvecs_per_s=1/actions["warm_median_s"],
                local_cluster_scan=dict(cold_wall_s=cold, **distribution(times)),
                end_to_end=dict(scan_count=len(prediction.scan_conditions), profile=full_profile,
                                detector_spectrum_hash=canonical_hash(prediction.rixs_map_instrument)),
                eigen_residual=result.eigen_residual, shifted_residual=result.shifted_residual,
                profile=profile.to_dict(), integrated_analyser_weights=result.resolved_masses.sum(axis=-1).tolist())


def ground_and_scan(op, x, policy):
    import numpy as np
    p = op.problem
    cap = op.plan.krylov_steps
    residual = np.inf
    # Restart from the best Ritz vector and measure the true residual on every restart.
    for _ in range(6):
        e, v, r = op.ritz("initial", x, steps=cap)
        energy, x, residual = e[0], v[:, 0], r[0]
        if op.comm.decision(residual <= policy.eigen_tolerance):
            break
    edges = np.linspace(*LOSS)
    previous, delta = None, None
    for steps in (max(1, cap//2), cap):
        batch = op.spectrum(x, energy, INCIDENT, edges, IN, OUT, gamma=p.parameters.gamma_ev, steps=steps)
        if previous is not None:
            delta = float(np.max(abs(batch.resolved_masses-previous))/max(1.e-12, np.max(batch.resolved_masses)))
        previous = batch.resolved_masses
    return batch, delta


def scale(case, p, policy, plan, a, env, mode):
    import numpy as np
    from mattercu.backends.fock import DistributedFockOps, check_parity
    from mattercu.backends.fock.base import precision_failure
    from mattercu.backends.fock.precision import _invalid
    def make(pol, resource):
        return DistributedFockOps(p, execution=pol, transport=env.name, comm=env.group,
                                  transport_mode=mode, ranks=env.size, plan=resource)

    def candidate_scan():
        try:
            result, delta = ground_and_scan(op, x, policy)
            return result, delta, None
        except (RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            if policy.precision != "mixed" or not precision_failure(exc):
                raise
            return None, None, str(exc) or type(exc).__name__

    tic = perf_counter()
    op = make(policy, plan)
    seed = seed_shard(op.partitions["initial"], env.rank)
    x = op.op.array(seed, op.op.vector_dtype)
    op.apply("initial", x)
    op.lanczos("initial", x, FIXED_STEPS)
    output = candidate_scan()
    cold = max(env.gather(perf_counter()-tic))
    matvec, krylov, spectra = [], [], []
    emitted = [output]
    for _ in range(a.repeats):
        matvec.append(timed(env, lambda: op.apply("initial", x))[1])
        krylov.append(timed(env, lambda: op.lanczos("initial", x, FIXED_STEPS))[1])
        output, elapsed = timed(env, candidate_scan)
        spectra.append(elapsed)
        emitted.append(output)
    batch, change, _ = emitted[-1]
    profile = op.profile_report()
    per_rank = env.gather({k: (action.transitions, action.plan.destination.rows(env.rank).stop-
                             action.plan.destination.rows(env.rank).start) for k, action in op.actions.items()})
    counts = {}
    for k in op.actions:
        nnz, nrows = zip(*(rank[k] for rank in per_rank))
        counts[k] = dict(transitions_per_row=sum(nnz)/sum(nrows), rank_transitions=nnz, rank_rows=nrows,
                         rank_imbalance=max(nnz)*len(nnz)/sum(nnz) if sum(nnz) else 0.)
    op.close()
    del op, x
    precision_checks = []
    if policy.precision == "mixed":
        strict = replace(policy, precision="fp64")
        strict_plan, checked = preflight(p, strict, a, env, mode, True)
        if strict_plan is None:
            return {"status": "strict_replay_unavailable", "preflight": checked, "profile": profile.to_dict()}
        tic = perf_counter()
        op = make(strict, strict_plan)
        strict_seed = op.op.array(seed)
        if op.profile.problem_hash != profile.problem_hash:
            raise ValueError("Strict replay input hash mismatch")
        setup = max(env.gather(perf_counter()-tic))
        cold += setup
        profile.parity_s, profile.fallback_s = setup, 0.
        for emission, (candidate, candidate_change, failed) in enumerate(emitted):
            def verify():
                reference, strict_change = ground_and_scan(op, strict_seed, strict)
                reason = failed or check_parity(candidate, reference, policy, loss_edges_ev=np.linspace(*LOSS),
                                                xas_energies_ev=INCIDENT)
                if not reason and not (np.isfinite(candidate_change) and candidate_change <= 1e-6):
                    reason = "candidate spectrum change exceeds 1e-6"
                return reference, strict_change, reason
            (reference, strict_change, reason), cost = timed(env, verify)
            if emission:
                spectra[emission-1] += cost
            else:
                cold += cost
            profile.parity_s += cost
            precision_checks.append(dict(emission=emission, parity_s=cost, fallback_reason=reason))
            if reason:
                profile.fallback_s += cost
                if emission == len(emitted)-1:
                    batch, change = reference, strict_change
                    profile.effective_precision, profile.fallback_reason = "fp64", reason
        profile.parity_passed = all(check["fallback_reason"] is None for check in precision_checks)
        op.close()
    ok = _invalid(batch, policy) is None and np.isfinite(change) and change <= 1e-6
    summary = distribution(spectra)
    profile.spectra_per_s = len(INCIDENT)/summary["warm_median_s"]
    return dict(status="ok" if ok else "unconverged", cold_wall_s=cold, **summary, matvec=distribution(matvec),
                fixed_krylov=distribution(krylov), matvecs_per_s=1/float(np.median(matvec)), spectra_per_s=profile.spectra_per_s,
                verified_campaign_wall_s=cold+sum(matvec)+sum(krylov)+sum(spectra),
                eigen_residual=batch.eigen_residual, shifted_residual=batch.shifted_residual, spectrum_relative_change=change,
                transitions=counts, profile=profile.to_dict(), precision_checks=precision_checks,
                integrated_analyser_weights=batch.resolved_masses.sum(-1).tolist())


def s1(a, env):
    import numpy as np
    import resource
    from scipy.sparse.linalg import eigsh
    from mattercu.quantum.matrix_free_fock import FockSectorBasis, MatrixFreeFockHamiltonian
    from mattercu.backends.fock import RowPartition
    tic = perf_counter()
    b, h = FockSectorBasis(24, 6), np.zeros((24, 24), complex)
    u = []
    for site in range(12):
        for spin in (0, 1):
            i, j = 2*site+spin, 2*((site+1)%12)+spin
            h[i,j] = h[j,i] = -.35
            h[i,i] = .05*(site%3)
        i = 2*site
        u.append((i, i+1, i, i+1, 4.))
    op = MatrixFreeFockHamiltonian(b, h, u, max_memory_mb=min(1024., a.max_memory_mb or 1024.))
    probe = np.ones(b.dim, complex)/np.sqrt(b.dim)
    start = seed_shard(RowPartition(b.dim), 0)
    def solve():
        t = perf_counter()
        op.matvec(probe)
        mv = perf_counter()-t
        e, v = eigsh(op, k=1, which="SA", tol=1e-6, maxiter=300, v0=start)
        return mv, e[0], float(np.linalg.norm(op.matvec(v[:,0])-e[0]*v[:,0]))
    solve()
    cold = perf_counter()-tic
    times, mv_times = [], []
    for _ in range(a.repeats):
        (mv, energy, residual), elapsed = timed(env, solve)
        times.append(elapsed)
        mv_times.append(mv)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform == "darwin" else 1024)
    return dict(status="ok", cold_wall_s=cold, **distribution(times), matvec=distribution(mv_times), rank_peak_rss_bytes={0: rss},
                matvecs_per_s=1/float(np.median(mv_times)), eigenvalue=energy, eigen_residual=residual)


def task_manifest():
    return {"root_seed": SEED, "tasks": [dict(sample_id=i, model=CROSSOVER[i%2].name, analyser=i//2)
                                        for i in range(4)]}


def fanout(a, env, policy, code_hash):
    import numpy as np
    from mattercu.backends.fock import build_fock_solver
    from mattercu.workflows.checkpoint import TaskStore
    from mattercu.workflows.hpc import run_manifest
    manifest = task_manifest()
    manifest["defaults"] = dict(execution=policy.to_dict(), threads=a.threads, repeats=a.repeats)
    def worker(task, rng):
        start = perf_counter()
        p = problem(Case(task["model"], "crossover"), 1)
        s = build_fock_solver(p, execution=policy, max_krylov_steps=max(p.init_basis.dim,p.inter_basis.dim),
                              max_memory_mb=a.max_memory_mb or float("inf"))
        def scan():
            return s.compute_scan_batch([p.parameters.edge_energy_ev], np.linspace(*LOSS), IN,
                                        [OUT[task["analyser"]]], temperature_k=20.)
        scan()
        cold = perf_counter()-start
        times = []
        for _ in range(a.repeats):
            start = perf_counter()
            spec = scan()
            times.append(perf_counter()-start)
        profile = s.profile_report()
        summary = dict(sample_id=task["sample_id"], origin_host=platform.node(), cold_wall_s=cold, **distribution(times),
                       spectra_per_s=1/float(np.median(times)), matvecs_per_s=profile.matvecs_per_s,
                       eigen_residual=spec.eigen_residual, shifted_residual=spec.shifted_residual,
                       rank_peak_rss_bytes=profile.rank_peak_rss_bytes, peak_vram_bytes=profile.peak_vram_bytes,
                       parity_s=profile.parity_s, fallback_s=profile.fallback_s, fallback_reason=profile.fallback_reason)
        return dict(spectrum=spec.resolved_masses, xas=spec.xas, eigen_residual=spec.eigen_residual,
                    shifted_residual=spec.shifted_residual, measurement=np.bytes_(json.dumps(summary)))
    mode = "array" if a.array_element else ("mpi" if env.name == "mpi" else "serial")
    store = TaskStore(a.store, code_hash=code_hash)
    tic = perf_counter()
    report = run_manifest(manifest, worker, store=store, mode=mode, comm=env.group)
    cold = max(env.gather(perf_counter()-tic))
    def resume():
        return run_manifest(manifest, worker, store=store, mode=mode, comm=env.group)
    times = [timed(env, resume)[1] for _ in range(a.repeats)]
    return dict(complete=report["complete"], epoch=str(report["epoch"]) if report["epoch"] else None,
                recovered_prefix=len(report["results"]), cold_or_resumed_wall_s=cold,
                checkpoint_resume=distribution(times), store=str(a.store), tasks=manifest,
                completed_measurements=[json.loads(r["measurement"].item()) for r in report["results"]])


def array_script(a, code_hash):
    from mattercu.electronic.workflow import SlurmConfig
    folder = a.store
    cmd = [a.array_python, "benchmarks/run_s6_hpc_scaling.py", "--suite", "slurm-array", "--array-element",
           "--backend", a.backend, "--device", a.device, "--precision", a.precision, "--store", str(folder),
           "--threads", str(a.threads), "--repeats", str(a.repeats), "--expected-code-hash", code_hash]
    if a.max_memory_mb is not None:
        cmd += ["--max-memory-mb", str(a.max_memory_mb)]
    return SlurmConfig(job_name="s6-fock", partition="a", nodelist="a6", ntasks_per_node=1, cpus_per_task=a.threads,
                       gpus=1, mem_gb=32, walltime="02:00:00", modules=(), array="0-3", array_concurrency=2
                       ).render_header() + f'''set -eu
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
element="${{SLURM_ARRAY_TASK_ID:?}}"
cache="/tmp/mattercu-${{SLURM_ARRAY_JOB_ID:?}}-${{element}}"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" CUPY_CACHE_DIR="$cache/cupy"
export NUMBA_CACHE_DIR="$cache/numba" CUDA_CACHE_PATH="$cache/cuda" TORCHINDUCTOR_CACHE_DIR="$cache/torch"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
if [[ "${{S6_VERIFY_ELEMENT:-0}}" == 1 ]]; then echo "$element $TMPDIR"; exit 0; fi
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" {shlex.quote(str(folder))}
exec {shlex.join(cmd)} --output {shlex.quote(str(folder))}/"array-${{SLURM_ARRAY_JOB_ID}}-$element.json"
'''


def verify_array(a, code_hash):
    script = array_script(a, code_hash)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    for i in range(4):
        dry_env = {**os.environ, "SLURM_ARRAY_TASK_ID": str(i), "SLURM_ARRAY_JOB_ID": "123", "S6_VERIFY_ELEMENT": "1"}
        out = subprocess.run(["bash"], input=script, text=True, capture_output=True, check=True, env=dry_env)
        if out.stdout.strip() != f"{i} /tmp/mattercu-123-{i}/tmp":
            raise ValueError("Unexpected array element/cache mapping")
    result = dict(script=script, verified_elements=4, tasks=task_manifest())
    if a.script:
        a.script.parent.mkdir(parents=True, exist_ok=True)
        a.script.write_text(script)
    if a.execute:
        result["submission"] = subprocess.run(["sbatch", "--parsable"], input=script, text=True, check=True,
                                               capture_output=True, cwd=ROOT).stdout.strip()
    return result


def compare(row, baseline, suite):
    if not baseline or row.get("status") not in ("ok", "unconverged"):
        return
    old = next((r for r in baseline["results"] if r["case"] == row["case"] and r.get("status") in ("ok", "unconverged")), None)
    if not old:
        return
    for field in ("matvec", "fixed_krylov"):
        if field in row and field in old:
            speed = old[field]["warm_median_s"]/row[field]["warm_median_s"]
            row[field]["speedup"] = speed
            if suite in ("strong", "weak"):
                row[field]["efficiency"] = speed/2 if suite == "strong" else speed
    if old["status"] == row["status"] == "ok":
        speed = old["warm_median_s"]/row["warm_median_s"]
        if suite == "strong":
            row["profile"].update(strong_speedup=speed, strong_efficiency=speed/2)
        elif suite == "weak":
            row["profile"]["weak_efficiency"] = speed
        else:
            row["cpu_to_gpu_speedup"] = speed


def main():
    a = arguments()
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = str(a.threads)
    from mattercu.backends.fock.base import CapabilityError, problem_hash
    from mattercu.contracts import MemoryBudgetExceededError
    from mattercu.contracts.hashing import canonical_hash
    from scipy.sparse.linalg import ArpackNoConvergence
    started = perf_counter()
    env = layout(a)
    policy = policy_for(a, env)
    if a.suite in ("strong", "weak") and env.size not in (1, 2):
        raise SystemExit("Scaling manifests require one or two ranks")
    if a.suite == "crossover" and env.size != 1:
        raise SystemExit("Crossover measures a single placement")
    if a.suite == "mpi-tasks" and not a.dry_run and env.size > 1 and env.name != "mpi":
        raise SystemExit("mpi-tasks requires MPI.COMM_WORLD")
    hardware = inventory(a.device == "cuda", not a.dry_run) if env.rank == 0 else None
    # All MPI workers key the store with the same executable and benchmark source fingerprints.
    hardware = next((v for v in env.gather(hardware) if v is not None), None)
    if hardware is None:  # Non-root dry-run processes do not publish.
        return
    hardware["rank_placement"] = env.gather(dict(rank=env.rank, host=platform.node(),
        local_rank=os.getenv("LOCAL_RANK"), affinity=hardware["affinity"] if env.size == 1 else
        (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)))
    cases = [c for c in SUITES[a.suite] if (a.challenge or not c.challenge) and (not a.case or a.case == c.name)]
    if not cases:
        raise SystemExit("No matching case (challenge cases require --challenge)")
    manifest = dict(version=1, suite=a.suite, cases=[c.manifest() for c in cases], seed=SEED,
                    loss_linspace_ev=LOSS, incoming=[[z.real,z.imag] for z in IN], outgoing=OUT,
                    source=hardware["harness_hash"])
    if a.suite in ("mpi-tasks", "slurm-array"):
        manifest["tasks"] = task_manifest()
    signature = canonical_hash(manifest)
    code = canonical_hash([hardware["code_hash"], hardware["harness_hash"]])
    if a.expected_code_hash is not None and a.expected_code_hash != code:
        raise ValueError("Benchmark sources changed since the Slurm array was rendered")
    report = dict(manifest=manifest, input_hash=signature, hardware=hardware, execution=policy.to_dict(),
                  ranks=env.size, transport=env.name, threads=a.threads, repeats=a.repeats, dry_run=a.dry_run, results=[])
    baseline = json.loads(a.baseline.read_text()) if a.baseline else None
    if baseline is not None:
        if (baseline["ranks"] != 1 or baseline["input_hash"] != signature or baseline["dry_run"]
                or baseline["hardware"]["code_hash"] != hardware["code_hash"]
                or baseline["hardware"]["host"] != hardware["host"]
                or (a.suite != "crossover" and (env.size != 2 or baseline["execution"]["backend"] != a.backend
                     or baseline["execution"]["device"].split(":")[0] != a.device
                     or baseline["execution"]["precision"] != policy.precision or baseline["threads"] != a.threads))
                or (a.suite == "crossover" and (baseline["execution"]["device"] != "cpu"
                     or baseline["execution"]["precision"] != "fp64"))):
            raise ValueError("Baseline must be the matching one-rank campaign")
        report["baseline"] = str(a.baseline)
    if a.suite == "slurm-array" and not a.array_element:
        report["array"] = verify_array(a, code)
    elif a.suite == "mpi-tasks" or a.array_element:
        report["fanout"] = task_manifest() if a.dry_run else fanout(a, env, policy, code)
    else:
        for case in cases:
            if case.kind == "s1":
                row = dict(case=case.name, dimensions=case.dimensions(env.size), operation="1 matvec + eigsh(k=1, tol=1e-6)")
                if a.backend != "numpy" or a.precision != "fp64" or env.size != 1:
                    row.update(status="cpu_fp64_anchor")
                elif a.max_memory_mb is not None and 88*case.dimensions(1)[0] > a.max_memory_mb*2**20:
                    row.update(status="resource_exceeded", limiting_allocation="S1 Hamiltonian",
                               limiting_allocation_bytes=88*case.dimensions(1)[0])
                elif not a.dry_run:
                    try:
                        row.update(s1(a, env))
                    except ArpackNoConvergence as exc:
                        row.update(status="unconverged", reason=str(exc))
                else:
                    row.update(status="planned")
                report["results"].append(row)
                continue
            modes = (("halo", "allgather") if env.size > 1 else ("halo",)) if a.transport_mode == "both" else (a.transport_mode,)
            for mode in modes:
                tic = perf_counter()
                p = problem(case, env.size)
                if (p.init_basis.dim, p.inter_basis.dim) != case.dimensions(env.size):
                    raise ValueError("Fock dimensions differ from the frozen manifest")
                plan, checked = preflight(p, policy, a, env, mode, case.kind != "crossover")
                row = dict(case=case.name, dimensions=case.dimensions(env.size), mode=mode, preflight=checked,
                           status=checked["status"], problem_hash=problem_hash(p),
                           problem_and_plan_s=max(env.gather(perf_counter()-tic)))
                if plan and not a.dry_run:
                    try:
                        if case.kind == "crossover":
                            row.update(crossover(case, p, policy, plan, a, env))
                        else:
                            row.update(scale(case, p, policy, plan, a, env, mode))
                    except (ArpackNoConvergence, FloatingPointError) as exc:
                        row.update(status="unconverged", reason=str(exc))
                    except MemoryBudgetExceededError as exc:
                        row.update(status="resource_exceeded", limiting_allocation=str(exc))
                    except (ImportError, CapabilityError) as exc:
                        row.update(status="unavailable", reason=str(exc))
                    if "cold_wall_s" in row:
                        row["cold_wall_s"] += row["problem_and_plan_s"]
                    compare(row, baseline, a.suite)
                report["results"].append(row)
            pair = {r["mode"]: r for r in report["results"] if r["case"] == case.name and "fixed_krylov" in r}
            if pair.keys() == {"halo", "allgather"}:
                h, g = pair["halo"], pair["allgather"]
                report.setdefault("transport_comparison", {})[case.name] = dict(
                    allgather_over_halo_matvec_time=g["matvec"]["warm_median_s"]/h["matvec"]["warm_median_s"],
                    allgather_over_halo_krylov_time=g["fixed_krylov"]["warm_median_s"]/h["fixed_krylov"]["warm_median_s"],
                    halo_bytes=h["profile"]["halo_bytes"], allgather_bytes=g["profile"]["halo_bytes"])
    report["campaign_wall_s"] = max(env.gather(perf_counter()-started))
    if env.rank == 0:
        payload = json.dumps(report, separators=(",", ":"), allow_nan=False)+"\n"
        if a.output:
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(payload)
        else:
            sys.stdout.write(payload)


if __name__ == "__main__":
    main()
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_initialized():
        dist.destroy_process_group()
