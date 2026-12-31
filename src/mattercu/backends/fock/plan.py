"""Pre-enumeration budgets for one resident solve, its CPU reference and durable output."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import comb
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from mattercu.contracts.quantum_solver import MemoryBudgetExceededError, SolverResourcePlan
from .base import CapabilityError, inverse_rule, sector_pair, term_values


@dataclass(frozen=True)
class ResourceInventory:
    host_free_bytes: int
    device_free_bytes: int | Mapping[str, int] | None = None
    checkpoint_free_bytes: int | None = None
    max_memory_bytes: int | None = None
    max_krylov_steps: int = 96
    retained_states: int = 16
    checkpoint_bytes: int | None = None
    halo_indices: int = 0
    send_entries: int = 0
    recv_entries: int = 0
    collective_scratch_bytes: int = 0
    scan_output_bytes: int = 0
    device_query_s: float = 0.

    def __post_init__(self):
        for name in ("host_free_bytes", "checkpoint_free_bytes", "checkpoint_bytes", "max_memory_bytes",
                     "halo_indices", "send_entries", "recv_entries", "collective_scratch_bytes", "scan_output_bytes"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"Negative resource inventory: {name}")


def _available_host():
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
    except ImportError:
        if os.uname().sysname == "Darwin":
            import re
            stats = subprocess.check_output(["vm_stat"], text=True)
            page = int(re.search(r"page size of (\d+)", stats)[1])
            available = page * sum(int(re.search(rf"Pages {k}:\s+(\d+)", stats)[1])
                                   for k in ("free", "inactive"))
        else:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    # Slurm commonly exposes the job's actual remaining allowance via cgroup v2.
    membership = Path("/proc/self/cgroup")
    if membership.exists():
        group = next((s[3:] for s in membership.read_text().splitlines() if s.startswith("0::")), "/")
        root = Path("/sys/fs/cgroup")
        path = root / group.lstrip("/")
        for directory in (path, *path.parents):
            limit, current = directory / "memory.max", directory / "memory.current"
            if limit.is_file() and current.is_file() and (cap := limit.read_text().strip()) != "max":
                available = min(available, max(0, int(cap) - int(current.read_text())))
            if directory == root:
                break
    return available


def measure_inventory(execution, *, max_memory_mb=2048., max_krylov_steps=96, retained_states=16,
                      checkpoint_path=None):
    free = None
    start = perf_counter()
    if execution.device.startswith("cuda"):
        index = device_index(execution.device)
        if execution.backend == "torch":
            import torch
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise CapabilityError(f"Unavailable CUDA device {index}")
            free = torch.cuda.mem_get_info(index)[0]
        elif execution.backend in ("cupy", "jax"):
            import cupy as cp
            try:
                with cp.cuda.Device(index):
                    free = cp.cuda.runtime.memGetInfo()[0]
            except cp.cuda.runtime.CUDARuntimeError as exc:
                raise CapabilityError(str(exc)) from exc
        else:
            raise CapabilityError(f"{execution.backend} requires a CPU device")
    elif execution.device != "cpu" or execution.backend == "cupy":
        raise CapabilityError(f"Unsupported placement {execution.backend}/{execution.device}")
    query_time = perf_counter()-start if free is not None else 0.
    disk = shutil.disk_usage(checkpoint_path or tempfile.gettempdir()).free
    cap = int(max_memory_mb * 2**20) if np.isfinite(max_memory_mb) else None
    return ResourceInventory(_available_host(), free, disk, cap, max_krylov_steps, retained_states,
                             device_query_s=query_time)


def device_index(device):
    index = os.environ.get("LOCAL_RANK", "0") if device == "cuda" else device.removeprefix("cuda:")
    if not index.isdecimal():
        raise CapabilityError(f"Invalid CUDA device {device}")
    return int(index)


def ritz_dimension(dim, retained):
    return min(dim, max(48, 4*retained + 16))


def _edge_bound(basis, key):
    check, occ, *_ = inverse_rule(key)
    v = basis.n_orbitals - basis.core_orbitals
    if occ >> basis.n_orbitals:
        return 0
    check &= (1 << basis.n_orbitals) - 1
    def count(n, h, touched, filled):
        slots = n - touched.bit_count()
        k = h - filled.bit_count()
        return comb(slots, k) if 0 <= k <= slots else 0
    low = (1 << v)-1
    return min(basis.dim, count(v, basis.n_particles, check & low, occ & low)
               * count(basis.core_orbitals, basis.n_core_particles, check >> v, occ >> v))


def estimate(problem, execution, inventory=None, *, ranks=1, distributed=False, transport_mode="halo"):
    """Inspect sector cardinalities and microscopic terms only. All sizes are in bytes."""
    if inventory is None:
        inventory = measure_inventory(execution)
    if isinstance(inventory, Mapping):
        inventory = ResourceInventory(**inventory)
    inv = inventory
    if distributed or ranks != 1:
        return _estimate_shards(problem, execution, inv, ranks, transport_mode)
    ni, nn = problem.init_basis.dim, problem.inter_basis.dim
    steps = int(inv.max_krylov_steps)
    keep = min(ni, max(inv.retained_states, problem.manifold_dim))
    if min(ni, nn, steps, keep) < 1:
        raise ValueError("Empty Fock sector or Krylov space")
    terms = term_values(problem)
    entries = sum(len(t) for t in terms.values())
    indexed = execution.backend in ("torch", "jax", "numpy")
    needs_strict = execution.precision == "mixed" or (execution.fallback == "cpu_fp64" and execution.backend != "numpy")
    edges = sum(_edge_bound(sector_pair(problem, name)[1], key) for name, t in terms.items()
                for key in t) if indexed or needs_strict else 0
    qi, qn = min(ni, steps), min(nn, steps)
    v = 8 if execution.precision == "mixed" else 16
    gpu = execution.device.startswith("cuda")
    device = inv.device_free_bytes
    if isinstance(device, Mapping):
        device = device.get(execution.device)
    if gpu and device is None:
        raise CapabilityError(f"Missing measured free memory for {execution.device}")
    margin = 1. - execution.memory_headroom
    host_limit = int(inv.host_free_bytes*margin)
    primary_limit = int(device*margin) if gpu else host_limit
    if inv.max_memory_bytes is not None:
        primary_limit = min(primary_limit, inv.max_memory_bytes)
    disk_limit = None if inv.checkpoint_free_bytes is None else int(inv.checkpoint_free_bytes*margin)
    disk = inv.checkpoint_bytes if inv.checkpoint_bytes is not None else 4096 + 16*(keep + qi + qn) + inv.scan_output_bytes
    if disk_limit is not None and disk > disk_limit:
        raise MemoryBudgetExceededError(f"resource_exceeded: checkpoint_disk needs {disk} bytes, available {disk_limit}")
    size = max(ni, nn)
    # Block Rayleigh-Ritz (GPU) and ARPACK (CPU) both retain additional search vectors.
    ncv_i, ncv_n = ritz_dimension(ni, keep), ritz_dimension(nn, 1)
    eigensolver = 16 * max(ni*ncv_i, nn*ncv_n) * 5 + 64*max(ncv_i, ncv_n)**2

    def allocations(width, word, indexed_backend):
        return dict(initial_q=word*width*ni*qi, intermediate_q=word*width*nn*qn,
                    retained_states=16*ni*keep, eigensolver=eigensolver,
                    block_rhs=word*width*(ni+nn), action_scratch=16*width*(ni+nn+12*size),
                    # FP64 reorthogonalization uses at most eight promoted Q columns at once.
                    reorthogonalization=16*width*size*min(8, max(qi, qn)),
                    projection_coefficients=32*width*(qi+qn), projected_solve=64*width*max(qi, qn)**2,
                    sector_masks_and_diagonals=24*(ni+nn), term_tables=128*entries,
                    ranking_lookup=65**2*8, transition_tables=64*edges if indexed_backend else 0,
                    transition_gather_scratch=48*width*edges if indexed_backend else 0,
                    halo_indices=8*inv.halo_indices, send_buffer=word*width*inv.send_entries,
                    recv_buffer=word*width*inv.recv_entries, collective_scratch=inv.collective_scratch_bytes)

    source_bytes = sum(np.asarray(a).nbytes for a in (problem.h1_init, problem.h1_inter, problem.dipole_1body))
    def staging(indexed_backend):
        # Include seed generation, the host spin isometry and temporary COO-to-CSR sorting.
        return (source_bytes + 8*(ni+nn) + 16*ni*keep + 48*size + 192*entries
                + (96*edges if indexed_backend else 0))

    # A strict CPU reference can coexist with the candidate, including its host index construction.
    strict = 0
    if needs_strict:
        resident = sum(allocations(1, 16, True).values())
        strict = resident + max(4096, resident//16) + staging(True)
    for width in range(execution.rhs_batch, 0, -1):
        alloc = allocations(width, v, indexed)
        alloc["allocator_scratch"] = max(8*2**20 if gpu else 4096, sum(alloc.values())//16)
        host = dict(host_staging=staging(indexed), strict_reference_and_fallback=strict,
                    scan_output=inv.scan_output_bytes*(2 if execution.precision == "mixed" else 1))
        if not gpu:
            alloc.update(host)
            host = {}
        pools = [("host", host, host_limit), ("device" if gpu else "host", alloc, primary_limit)]
        failures = [(label, a, limit) for label, a, limit in pools if sum(a.values()) > limit]
        if not failures:
            return SolverResourcePlan(execution.backend, execution.device, execution.precision, ni, nn, alloc,
                                      primary_limit, rhs_batch=width, krylov_steps=steps, retained_states=keep,
                                      host_allocations_bytes=host, host_limit_bytes=host_limit,
                                      checkpoint_bytes=disk, checkpoint_limit_bytes=disk_limit,
                                      memory_headroom=execution.memory_headroom)
        if not execution.allow_batch_reduction:
            break
    pool, a, limit = failures[0]
    largest = max(a, key=a.get)
    raise MemoryBudgetExceededError(f"resource_exceeded: {pool} needs {sum(a.values())} bytes, available {limit}; "
                                    f"limiting allocation {largest} ({a[largest]} bytes), rhs_batch={width}",
                                    pool=pool, limiting_allocation=largest, limiting_allocation_bytes=a[largest],
                                    required_bytes=sum(a.values()), available_bytes=limit)


def _estimate_shards(problem, execution, inv, ranks, mode):
    """Per-rank upper bounds for cached row CSR, its construction, and sharded projections."""
    if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1 or mode not in ("halo", "allgather"):
        raise ValueError("Invalid distributed placement")
    ni, nn = problem.init_basis.dim, problem.inter_basis.dim
    si, sn = ((n+ranks-1)//ranks for n in (ni, nn))
    steps, width = inv.max_krylov_steps, execution.rhs_batch
    if min(ni, nn, steps) < 1:
        raise ValueError("Empty Fock sector or Krylov space")
    edges = rows = remote = send = 0
    for name, table in term_values(problem).items():
        src, dst = sector_pair(problem, name)
        local = (dst.dim+ranks-1)//ranks
        count = sum(min(local, _edge_bound(dst, key)) for key in table)
        edges += count
        rows += (local+1) * (3 if name in ("absorption", "emission") else 1)
        remote += min(count, src.dim-src.dim//ranks)
        send += min(sum(_edge_bound(dst, key) for key in table),
                    (ranks-1)*((src.dim+ranks-1)//ranks))
    word = 16 if execution.precision == "fp64" else 8
    size = max(si, sn)
    gpu = execution.device.startswith("cuda")
    free = inv.device_free_bytes
    if isinstance(free, Mapping):
        free = free.get(execution.device)
    if gpu and free is None:
        raise CapabilityError(f"Missing measured free memory for {execution.device}")
    margin = 1-execution.memory_headroom
    host_limit = int(inv.host_free_bytes*margin)
    limit = int(free*margin) if gpu else host_limit
    if inv.max_memory_bytes is not None:
        limit = min(limit, inv.max_memory_bytes)
    disk = inv.checkpoint_bytes if inv.checkpoint_bytes is not None else 4096+inv.scan_output_bytes
    disk_limit = None if inv.checkpoint_free_bytes is None else int(inv.checkpoint_free_bytes*margin)
    if disk_limit is not None and disk > disk_limit:
        raise MemoryBudgetExceededError(f"resource_exceeded: checkpoint_disk needs {disk} bytes, available {disk_limit}")
    keep = min(ni, max(1, inv.retained_states, problem.manifold_dim))
    staging = dict(global_host_masks=8*(ni+nn), csr_construction=64*edges+24*rows,
                   host_halo_plans=32*(remote+send), scan_output=inv.scan_output_bytes)
    for width in range(width, 0, -1):
        alloc = dict(initial_q=word*si*min(ni, steps), intermediate_q=word*sn*min(nn, steps),
                     retained_states=16*si*keep, transition_tables=24*edges+16*rows,
                     halo_indices=8*(remote+send+inv.halo_indices),
                     send_buffer=16*width*max(send, inv.send_entries),
                     recv_buffer=16*width*max(remote, inv.recv_entries),
                     allgather_buffer=16*width*size*(ranks+1) if mode == "allgather" else 0,
                     action_scratch=16*width*(si+sn+6*size),
                     reorthogonalization=16*size*min(steps, 8), projected_solve=96*steps**2,
                     collective_scratch=max(inv.collective_scratch_bytes, 32*steps+(8*2**20 if gpu and ranks > 1 else 0)))
        alloc["allocator_scratch"] = max(8*2**20 if gpu else 4096, sum(alloc.values())//16)
        host = dict(staging)
        if execution.precision == "mixed":
            # The benchmark releases the candidate before independent sharded FP64 replay.
            alloc["strict_replay_increment"] = (16-word)*(si*min(ni, steps)+sn*min(nn, steps))
        if not gpu:
            alloc.update(host)
            host = {}
        for pool, values, capacity in (("host", host, host_limit), ("device" if gpu else "host", alloc, limit)):
            if sum(values.values()) > capacity:
                largest = max(values, key=values.get)
                failure = (f"resource_exceeded: {pool} needs {sum(values.values())} bytes, available {capacity}; "
                           f"limiting allocation {largest} ({values[largest]} bytes), rhs_batch={width}")
                break
        else:
            return SolverResourcePlan(execution.backend, execution.device, execution.precision, ni, nn, alloc,
                                      limit, ranks, width, steps, keep, host, host_limit, disk, disk_limit,
                                      execution.memory_headroom)
        if not execution.allow_batch_reduction:
            break
    raise MemoryBudgetExceededError(failure, pool=pool, limiting_allocation=largest,
                                    limiting_allocation_bytes=values[largest], required_bytes=sum(values.values()),
                                    available_bytes=capacity)


def admit_scan(plan, output_bytes):
    """Check the actual incoming grid when a standalone caller supplied no grid at construction."""
    cpu = plan.device == "cpu"
    alloc = dict(plan.allocations_bytes if cpu else plan.host_allocations_bytes)
    need = output_bytes * (2 if plan.precision == "mixed" else 1)
    if alloc.get("scan_output", 0) >= need:
        return plan
    alloc["scan_output"] = need
    limit = plan.memory_limit_bytes if cpu else plan.host_limit_bytes
    if limit is not None and sum(alloc.values()) > limit:
        raise MemoryBudgetExceededError(f"resource_exceeded: host scan_output needs {need} bytes, "
                                        f"total {sum(alloc.values())}, available {limit}")
    return replace(plan, allocations_bytes=alloc) if cpu else replace(plan, host_allocations_bytes=alloc)
