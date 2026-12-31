"""Row-sharded Fock actions and Lanczos. Public vectors contain only this rank's rows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
import os
from threading import Barrier, BrokenBarrierError
from time import perf_counter

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csr_matrix, vstack

from mattercu.contracts.quantum_solver import FockExecutionConfig, MemoryBudgetExceededError
from mattercu.quantum.matrix_free_fock import _popcount_u64
from .base import inverse_rule, problem_hash, sector_pair, term_values
from .krylov import ScanBatchResult, _broaden
from .plan import estimate, measure_inventory


@dataclass(frozen=True)
class RowPartition:
    """Contiguous, balanced ranges in the sector's unsigned mask order."""
    size: int
    ranks: int = 1

    def __post_init__(self):
        if (any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (self.size, self.ranks))
                or self.ranks < 1 or not 0 <= self.size <= np.iinfo(np.int64).max):
            raise ValueError("Invalid row count or rank count")
        object.__setattr__(self, "size", int(self.size))
        object.__setattr__(self, "ranks", int(self.ranks))

    @property
    def offsets(self):
        q, rem = divmod(self.size, self.ranks)
        return np.array([r*q+min(r, rem) for r in range(self.ranks+1)], dtype=np.int64)

    def rows(self, rank):
        if not 0 <= rank < self.ranks:
            raise IndexError(rank)
        a, b = self.offsets[rank:rank+2]
        return slice(int(a), int(b))

    def owners(self, rows):
        rows = np.asarray(rows)
        if rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= self.size):
            raise ValueError("Global source row outside sector")
        return np.searchsorted(self.offsets[1:], rows, side="right")


@dataclass(frozen=True)
class HaloPlan:
    """Remote CSR columns index remote_rows. Slices of pack_indices belong to peers."""
    source: RowPartition
    destination: RowPartition
    rank: int
    remote_rows: np.ndarray
    owners: np.ndarray
    recv_offsets: np.ndarray
    pack_indices: np.ndarray
    send_offsets: np.ndarray

    @classmethod
    def build(cls, source, destination, rank, remote_rows, exchange_requests):
        if source.ranks != destination.ranks:
            raise ValueError("Source and destination must share a communicator")
        rows = np.unique(np.asarray(remote_rows, dtype=np.int64))
        owners = source.owners(rows)
        if np.any(owners == rank):
            raise ValueError("Halo requests must be off-rank")
        counts = np.bincount(owners, minlength=source.ranks)
        offsets = np.cumsum([0, *counts], dtype=np.int64)
        requests = np.split(rows-source.offsets[owners], offsets[1:-1])
        sends = exchange_requests(requests)
        packed = np.concatenate(sends)
        local = source.rows(rank)
        if np.any(packed < 0) or np.any(packed >= local.stop-local.start):
            raise ValueError("Peer requested an unowned source row")
        return cls(source, destination, rank, rows, owners, offsets, packed,
                   np.cumsum([0, *map(len, sends)], dtype=np.int64))


class _SimRank:
    def __init__(self, rank, slots, barrier):
        self.rank, self.slots, self.barrier = rank, slots, barrier

    def allgather(self, value):
        self.slots[self.rank] = value
        self.barrier.wait()
        result = tuple(self.slots)
        self.barrier.wait()
        return result


class _Comm:
    def __init__(self, name, comm, ranks, execution):
        self.name, self.group, self.rank, self.size = name, comm, 0, 1
        if name == "inprocess":
            if comm is not None:
                self.rank, self.size = comm.rank, len(comm.slots)
        elif name == "mpi":
            from mpi4py import MPI
            self.group = MPI.COMM_WORLD if comm is None else comm
            self.rank, self.size = self.group.Get_rank(), self.group.Get_size()
            self.thread_wait = MPI.Query_thread() >= MPI.THREAD_MULTIPLE
        elif name in ("nccl", "gloo"):
            import torch
            import torch.distributed as dist
            if name == "nccl":
                if not execution.device.startswith("cuda"):
                    raise ValueError("NCCL requires a CUDA placement")
                torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            if not dist.is_initialized():
                dist.init_process_group(name)
            if dist.get_backend(comm) != name:
                raise ValueError("Torch process group backend differs from requested transport")
            self.dist, self.torch = dist, torch
            self.rank, self.size = dist.get_rank(comm), dist.get_world_size(comm)
            self.thread_wait = name == "gloo"
        else:
            raise ValueError(f"Unknown distributed transport {name!r}")
        if ranks is not None and ranks != self.size:
            raise ValueError("Rank count differs from communicator size (use simulate for inprocess ranks)")
        if execution.device.startswith("cuda") and name in ("mpi", "gloo"):
            raise ValueError("Select NCCL for inter-GPU transport")

    def gather(self, value):
        if self.size == 1:
            return [value]
        if self.name in ("inprocess", "mpi"):
            return self.group.allgather(value)
        result = [None]*self.size
        self.dist.all_gather_object(result, value, group=self.group)
        return result

    def tensor(self, value):
        t = self.torch.from_dlpack(value) if not isinstance(value, self.torch.Tensor) else value
        return self.torch.view_as_real(t) if t.is_complex() else t

    def exchange(self, send, recv):
        """Post typed P2P operations. Keep all buffers alive until the returned wait completes."""
        if self.size == 1:
            return lambda: None
        if self.name == "inprocess":
            for peer, peer_send in enumerate(self.gather(send)):
                recv[peer][...] = peer_send[self.rank]
            self.group.barrier.wait()
            return lambda: None
        if self.name == "mpi":
            from mpi4py import MPI
            jobs = [self.group.Irecv(a, peer) for peer, a in enumerate(recv) if len(a)]
            jobs += [self.group.Isend(a, peer) for peer, a in enumerate(send) if len(a)]
            return lambda: MPI.Request.Waitall(jobs)
        d = self.dist
        ops = [d.P2POp(fn, self.tensor(a), d.get_global_rank(self.group, peer) if self.group else peer,
                       group=self.group)
               for peer in range(self.size)
               for fn, a in ((d.irecv, recv[peer]), (d.isend, send[peer])) if len(a)]
        jobs = d.batch_isend_irecv(ops) if ops else []
        return lambda: [job.wait() for job in jobs]

    def allgather_into(self, send, recv):
        if self.name == "inprocess":
            for r, part in enumerate(self.gather(send)):
                recv[r][...] = part
            if self.size > 1:
                self.group.barrier.wait()
            return lambda: None
        if self.name == "mpi":
            job = self.group.Iallgather(send, recv)
        elif self.name == "nccl":
            flat = recv.reshape(-1, send.shape[1])
            job = self.dist.all_gather_into_tensor(self.tensor(flat), self.tensor(send),
                                                  group=self.group, async_op=True)
        else:
            job = self.dist.all_gather([self.tensor(a) for a in recv], self.tensor(send),
                                       group=self.group, async_op=True)
        return job.Wait if self.name == "mpi" else job.wait

    def reduce(self, value):
        if self.size == 1:
            return value
        if self.name == "inprocess":
            return sum(self.gather(value))
        if self.name == "mpi":
            from mpi4py import MPI
            self.group.Allreduce(MPI.IN_PLACE, value)
        else:
            self.dist.all_reduce(self.tensor(value), group=self.group)
        return value

    def decision(self, stop):
        if self.size == 1:
            return stop
        if self.name == "inprocess":
            return self.gather(stop)[0]
        if self.name == "mpi":
            return self.group.bcast(stop, root=0)
        flag = self.torch.tensor(int(stop), device="cuda" if self.name == "nccl" else "cpu")
        self.dist.broadcast(flag, self.dist.get_global_rank(self.group, 0) if self.group else 0, group=self.group)
        return bool(flag.item())


def _row_matrices(values, src, dst, rows, axes):
    """Build signed local CSR in bounded batches. Never enumerate another rank's edges."""
    compiled = []
    for key, value in values.items():
        *bits, phase = inverse_rule(key)
        compiled.append((key[4], np.array(bits, np.uint64), value*phase))
    pieces = [[] for _ in range(axes)]
    for start in range(rows.start, rows.stop, 32768):
        masks = dst.bitstrings[start:min(start+32768, rows.stop)]
        entries = [[] for _ in range(axes)]
        for axis, (check, occ, flip, parity), value in compiled:
            r = np.flatnonzero((masks & check) == occ)
            if not len(r):
                continue
            found, c = src.index_of(masks[r] ^ flip)
            r = r[found]
            sign = 1-2*(_popcount_u64(masks[r] & parity) & 1)
            entries[axis].append((r, c[found], sign*value))
        for parts, batch in zip(pieces, entries):
            shape = (len(masks), src.dim)
            if batch:
                r, c, w = (np.concatenate(v) for v in zip(*batch))
                matrix = csr_matrix((w, (r, c)), shape=shape)
                matrix.eliminate_zeros()
            else:
                matrix = csr_matrix(shape, dtype=np.complex128)
            parts.append(matrix)
    return [vstack(parts, format="csr") if parts else csr_matrix((0, src.dim), dtype=np.complex128)
            for parts in pieces]


@lru_cache(maxsize=1)
def _numba_multiply():
    from numba import njit, prange

    @njit(parallel=True)
    def multiply(ptr, col, data, x, out):
        for row in prange(len(ptr)-1):
            for lane in range(x.shape[1]):
                value = 0j
                for edge in range(ptr[row], ptr[row+1]):
                    value += data[edge]*x[col[edge], lane]
                out[row, lane] = value
    return multiply


@dataclass
class _Action:
    plan: HaloPlan
    local: list
    remote: list
    pack: object
    padded_columns: object
    transitions: int


@dataclass
class ShardedLanczos:
    q: object
    alpha: np.ndarray
    beta: np.ndarray
    norm: float

    def eigenpairs(self):
        if len(self.alpha) <= 1:
            return self.alpha.copy(), np.eye(len(self.alpha))
        return eigh_tridiagonal(self.alpha, self.beta, lapack_driver="stev")


class DistributedFockOps:
    """One rank per instance. simulate runs the same rank-local solver in CI threads.

    Communication volumes count bytes received, once per destination. Reduction bytes
    count the FP64 payload of each collective, independent of the library's ring/tree.
    """

    @staticmethod
    def simulate(ranks, worker):
        """Return worker(comm) for every rank, aborting pending collectives on failure."""
        if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1:
            raise ValueError("Expected positive rank count")
        slots, barrier = [None]*ranks, Barrier(ranks)
        def run(rank):
            try:
                return worker(_SimRank(rank, slots, barrier))
            except BaseException:
                barrier.abort()
                raise
        with ThreadPoolExecutor(max_workers=ranks) as pool:
            jobs = [pool.submit(run, r) for r in range(ranks)]
            for job in as_completed(jobs):
                if not isinstance(job.exception(), BrokenBarrierError):
                    job.result()
            return [job.result() for job in jobs]

    def __init__(self, problem, *, execution=None, transport="inprocess", transport_mode="halo",
                 ranks=None, comm=None, inventory=None, plan=None):
        from . import create_operator
        self._started = perf_counter()
        policy = execution or FockExecutionConfig(rhs_batch=1)
        if policy.backend not in ("numpy", "numba", "torch", "cupy"):
            raise ValueError("Sharded actions require numpy, numba, torch or cupy")
        if transport == "nccl":
            policy = replace(policy, device=f"cuda:{int(os.environ['LOCAL_RANK'])}")
        self.comm = _Comm(transport, comm, ranks, policy)
        self.rank, self.ranks = self.comm.rank, self.comm.size
        self.mode, self.problem = transport_mode, problem
        if transport_mode not in ("halo", "allgather"):
            raise ValueError("transport_mode must be halo or allgather")
        if plan is None:
            inv = inventory or measure_inventory(policy)
            if inventory is None:
                inv = replace(inv, host_free_bytes=inv.host_free_bytes//self.ranks)
            failure = None
            try:
                plan = estimate(problem, policy, inv, ranks=self.ranks, distributed=True, transport_mode=self.mode)
            except MemoryBudgetExceededError as exc:
                failure = str(exc)
            failures = self.comm.gather(failure)
            if any(failures):
                raise MemoryBudgetExceededError(next(f for f in failures if f))
        if (plan.ranks, plan.backend, plan.device, plan.precision, plan.hilbert_dim_init, plan.hilbert_dim_inter) != (
                self.ranks, policy.backend, policy.device, policy.precision, problem.init_basis.dim, problem.inter_basis.dim):
            raise ValueError("Distributed resource plan disagrees with placement or sectors")
        identity = problem_hash(problem)
        layouts = self.comm.gather((identity, self.mode, policy.backend, policy.precision, plan.krylov_steps, plan.rhs_batch))
        if len({entry[:-1] for entry in layouts}) != 1:
            raise ValueError("Ranks disagree on the Fock problem, transport or Krylov policy")
        self.plan = replace(plan, rhs_batch=min(entry[-1] for entry in layouts))
        self.op = create_operator(policy)
        self.backend = policy.backend
        if self.op.gpu:
            # Both libraries and all DLPack consumers must address this rank's CUDA device.
            if self.backend == "cupy":
                self.op.xp.cuda.Device(self.op.device.id).use()
            else:
                self.op.xp.cuda.set_device(self.op.device)
        self.comm_stream = self.comm.torch.cuda.Stream() if transport == "nccl" else None
        self.profile = self.op.profile
        p = self.profile
        p.transport, p.transport_mode, p.ranks = transport, self.mode, self.ranks
        p.halo_s = p.reduction_s = p.local_compute_s = p.exposed_comm_s = p.overlap_s = 0.
        p.halo_bytes = p.reduction_count = p.reduction_bytes = 0
        p.decision_broadcast_s = p.packed_projection_s = 0.
        self.partitions = {sector: RowPartition(b.dim, self.ranks) for sector, b in
                           (("initial", problem.init_basis), ("intermediate", problem.inter_basis))}
        start = perf_counter()
        self.actions = {}
        self._buffers = {}
        self._spectra = 0
        with self.op.scope():
            for name, values in term_values(problem).items():
                src, dst = sector_pair(problem, name)
                self.actions[name] = self._prepare(name, values, src, dst)
        p.operator_prep_s = perf_counter()-start
        p.wall_time_s += p.operator_prep_s
        p.problem_hash = identity
        self._sample_device()

    def _sample_device(self):
        if not self.op.gpu:
            return
        self.op.sample_memory()
        if self.backend == "cupy":
            free, total = self.op.xp.cuda.runtime.memGetInfo()
        else:
            free, total = self.op.xp.cuda.mem_get_info(self.op.device)
        key = self.op.execution.device
        old = self.profile.device_total_used_high_water_bytes or {}
        self.profile.device_total_used_high_water_bytes = {key: max(total-free, old.get(key, 0))}

    def _producer_stream(self):
        if self.comm_stream is None or self.backend != "cupy":
            return nullcontext()
        cuda = self.comm.torch.cuda
        pointer = self.op.xp.cuda.get_current_stream().ptr
        if pointer == cuda.current_stream().cuda_stream:
            return nullcontext()
        external = cuda.ExternalStream(pointer, device=cuda.current_device())
        return cuda.stream(external)

    def _requests(self, requests):
        if self.ranks == 1:
            return requests
        if self.comm.name == "mpi":
            return self.comm.group.alltoall(requests)
        if self.comm.name == "inprocess":
            return [a[self.rank] for a in self.comm.gather(requests)]
        counts = self.comm.gather([len(a) for a in requests])
        send = [self.op.array(a) for a in requests]
        recv = [self.op.empty((n[self.rank],), "int64") for n in counts]
        with self._producer_stream():
            self.comm.exchange(send, recv)()
        return [self.op.host(a) for a in recv]

    def _matrix(self, m):
        if not m.nnz:
            return None
        if self.backend == "cupy":
            from cupyx.scipy.sparse import csr_matrix as device_csr
            # cuSPARSE builds without 64-bit indices must never silently narrow them.
            if max(*m.shape, m.nnz) > np.iinfo(np.int32).max:
                raise OverflowError("CuPy CSR exceeds the supported signed 32-bit index range")
            return device_csr(m)
        if self.backend == "torch":
            return self.op.xp.sparse_csr_tensor(self.op.array(m.indptr), self.op.array(m.indices),
                                                self.op.array(m.data), size=m.shape, device=self.op.device)
        return m

    def _prepare(self, name, values, src, dst):
        source, dest = RowPartition(src.dim, self.ranks), RowPartition(dst.dim, self.ranks)
        rows, cols = dest.rows(self.rank), source.rows(self.rank)
        mats = _row_matrices(values, src, dst, rows, 3 if name in ("absorption", "emission") else 1)
        remote = np.unique(np.concatenate([np.unique(m.indices[(m.indices < cols.start) | (m.indices >= cols.stop)])
                                           for m in mats])).astype(np.int64)
        plan = HaloPlan.build(source, dest, self.rank, remote, self._requests)
        local_blocks, remote_blocks = [], []
        for m in mats:
            # CSR column slicing by a huge explicit index list would allocate a global inverse per axis.
            coo = m.tocoo(copy=False)
            inside = (coo.col >= cols.start) & (coo.col < cols.stop)
            for select, idx, ncols, blocks in (
                (inside, coo.col[inside]-cols.start, cols.stop-cols.start, local_blocks),
                (~inside, np.searchsorted(remote, coo.col[~inside]), len(remote), remote_blocks)):
                block = csr_matrix((coo.data[select], (coo.row[select], idx)), shape=(m.shape[0], ncols))
                blocks.append(self._matrix(block))
        stride = (src.dim+self.ranks-1)//self.ranks
        padded = plan.owners*stride + remote-source.offsets[plan.owners]
        return _Action(plan, local_blocks, remote_blocks, self.op.array(plan.pack_indices),
                       self.op.array(padded), sum(m.nnz for m in mats))

    def resource_plan(self):
        return self.plan

    def shard(self, global_array, sector="initial"):
        """Convenience for small reference fixtures. Live callers can supply local arrays directly."""
        return self.op.array(global_array[self.partitions[sector].rows(self.rank)])

    def _blocks(self, matrices, x, out, pol):
        for axis, matrix in enumerate(matrices):
            if matrix is None:
                continue
            if self.backend == "numba":
                y = np.empty(out.shape, dtype=np.complex128)
                _numba_multiply()(matrix.indptr, matrix.indices, matrix.data, x, y)
            else:
                rhs = self.op.cast(x, "complex128")
                if self.backend == "torch" and not rhs.is_contiguous():
                    # PyTorch 2.6 CUDA cuSPARSE silently corrupts strided column slices (e.g. q[:, col]).
                    rhs = rhs.contiguous()
                y = matrix @ rhs
            out += y if pol is None else y*pol[..., axis]

    def _stream(self, stream):
        if self.backend == "cupy":
            return self.op.xp.cuda.ExternalStream(stream.cuda_stream, stream.device.index)
        return nullcontext()

    def _post(self, table, x, dtype):
        plan = table.plan
        width = x.shape[1]
        def buffer(name, shape):
            size = int(np.prod(shape, dtype=np.int64))
            cached = self._buffers.get(name)
            if cached is None or cached[0] != dtype or len(cached[1]) < size:
                cached = self._buffers[name] = (dtype, self.op.empty((size,), dtype))
            return cached[1][:size].reshape(shape)
        if self.mode == "halo":
            send = buffer("send", (len(plan.pack_indices), width))
            if self.backend == "torch":
                self.op.xp.index_select(x, 0, table.pack, out=send)
            else:
                self.op.xp.take(x, table.pack, axis=0, out=send)
            recv = buffer("recv", (len(plan.remote_rows), width))
            def parts(a, offsets):
                return [a[lo:hi] for lo, hi in zip(offsets[:-1], offsets[1:])]
            wait = self.comm.exchange(parts(send, plan.send_offsets), parts(recv, plan.recv_offsets))
            return wait, send, recv
        stride = (plan.source.size+self.ranks-1)//self.ranks
        send = buffer("send", (stride, width))
        send[...] = 0
        send[:len(x)] = x
        recv = buffer("recv", (self.ranks, stride, width))
        return self.comm.allgather_into(send, recv), send, recv

    def apply(self, name, x, pol=None):
        """Apply H, D or D-adjoint to one local vector or a block of local RHS columns."""
        table = self.actions[name]
        p, op = self.profile, self.op
        rows, cols = table.plan.destination.rows(self.rank), table.plan.source.rows(self.rank)
        vec = x.ndim == 1
        if x.ndim not in (1, 2) or x.shape[0] != cols.stop-cols.start:
            raise ValueError("Input must have the local source row count")
        x = x[:, None] if vec else x
        if x.shape[1] < 1 or x.shape[1] > self.plan.rhs_batch:
            raise ValueError("RHS width exceeds the distributed resource plan")
        dtype = "complex64" if str(x.dtype).split(".")[-1] == "complex64" else "complex128"
        x = op.cast(x, dtype)
        word = 8 if dtype == "complex64" else 16
        if name in ("absorption", "emission"):
            pol = op.array(pol, "complex128")
            if tuple(pol.shape) not in ((3,), (1, 3), (x.shape[1], 3)):
                raise ValueError("Expected one Cartesian polarization or one per RHS")
            if name == "emission":
                pol = pol.conj()
        start = perf_counter()
        out = op.empty((rows.stop-rows.start, x.shape[1]), "complex128")
        out[...] = 0
        wire = 0
        if self.ranks == 1:
            self._blocks(table.local, x, out, pol)
            op.synchronize()
            comm_s = exposed = 0.
            compute = perf_counter()-start
        else:
            if self.mode == "halo":
                wire = len(table.plan.remote_rows)*word*x.shape[1]
            else:
                stride = (table.plan.source.size+self.ranks-1)//self.ranks
                wire = (self.ranks-1)*stride*word*x.shape[1]
            if self.comm_stream is not None:
                torch = self.comm.torch
                with self._producer_stream():
                    current = torch.cuda.current_stream()
                stream = self.comm_stream
                stream.wait_stream(current)
                comm_start, comm_end, local_start, local_end, joined = (
                    torch.cuda.Event(enable_timing=True) for _ in range(5))
                with torch.cuda.stream(stream), self._stream(stream):
                    comm_start.record()
                    wait, send, recv = self._post(table, x, dtype)
                    wait()
                    comm_end.record()
                with torch.cuda.stream(current):
                    local_start.record()
                    self._blocks(table.local, x, out, pol)
                    local_end.record()
                    current.wait_event(comm_end)
                    joined.record()
                joined.synchronize()
                comm_s = .001*comm_start.elapsed_time(comm_end)
                compute = .001*local_start.elapsed_time(local_end)
                exposed = min(comm_s, .001*local_end.elapsed_time(joined)
                              + max(0., .001*comm_start.elapsed_time(local_start)))
            else:
                a = perf_counter()
                wait, send, recv = self._post(table, x, dtype)
                if self.comm.name == "mpi" and not self.comm.thread_wait:
                    # MPI_THREAD_SINGLE cannot time completion on an independent waiter.
                    wait()
                posted = perf_counter()
                def complete():
                    wait()
                    return perf_counter()
                if getattr(self.comm, "thread_wait", False):
                    if not hasattr(self, "_waiter"):
                        self._waiter = ThreadPoolExecutor(max_workers=1)
                    finished = self._waiter.submit(complete)
                else:
                    finished = None
                self._blocks(table.local, x, out, pol)
                local_end = perf_counter()
                compute = local_end-posted
                if finished is None:
                    end = posted
                else:
                    end = finished.result()
                comm_s = end-a
                exposed = posted-a + max(0., end-local_end)
            a = perf_counter()
            halo = recv if self.mode == "halo" else recv.reshape(-1, x.shape[1])[table.padded_columns]
            self._blocks(table.remote, halo, out, pol)
            op.synchronize()
            compute += perf_counter()-a
        p.local_compute_s += compute
        p.halo_s += comm_s
        p.exposed_comm_s += exposed
        p.overlap_s += max(0., comm_s-exposed)
        p.halo_bytes += wire
        elapsed = perf_counter()-start
        p.wall_time_s += elapsed
        if name in ("initial", "intermediate"):
            p.matvec_count += x.shape[1]
            p.matvec_s += elapsed
        else:
            p.dipole_count += x.shape[1]
            p.dipole_s += elapsed
        return out[:, 0] if vec else out

    def matmat_into(self, x, out, *, sector="initial"):
        out[...] = self.apply(sector, x)

    def dipole_into(self, x, out, pol, *, adjoint=False):
        out[...] = self.apply("emission" if adjoint else "absorption", x, pol)

    def _sum(self, local, projection=False):
        value = self.op.cast(local.reshape(-1), "complex128")
        if self.ranks == 1:
            return value
        if self.op.gpu:
            begin, end = self.op.events()
            begin.record()
        start = perf_counter()
        with self._producer_stream():
            reduced = self.comm.reduce(value)
        if self.op.gpu:
            end.record()
            end.synchronize()
            cost = self.op.elapsed(begin, end)
        else:
            cost = perf_counter()-start
        p = self.profile
        p.reduction_s += cost
        p.exposed_comm_s += cost
        p.reduction_count += 1
        p.reduction_bytes += 16*len(value)
        if projection:
            p.packed_projection_count += 1
            p.packed_projection_bytes += 16*len(value)
            p.packed_projection_s += cost
        return reduced

    def norm(self, x):
        with self.op.timed("local_compute_s"):
            v = self.op.cast(x, "complex128")
            squared = (v.real*v.real+v.imag*v.imag).sum().reshape(1)
        return float(np.sqrt(self.op.host(self._sum(squared))[0].real))

    def _decision(self, flag):
        start = perf_counter()
        result = self.comm.decision(flag)
        if self.ranks > 1:
            elapsed = perf_counter()-start
            self.profile.decision_broadcast_s += elapsed
            self.profile.exposed_comm_s += elapsed
        return result

    def _project(self, q, w):
        op = self.op
        cols = q.shape[1]
        dots = op.empty((cols,), "complex128")
        with op.timed("local_compute_s"):
            for i in range(0, cols, 8):
                s = slice(i, i+8)
                dots[s] = op.cast(q[:, s], "complex128").conj().T @ w
        dots = self._sum(dots, projection=True)
        with op.timed("local_compute_s"):
            for i in range(0, cols, 8):
                s = slice(i, i+8)
                w -= op.cast(q[:, s], "complex128") @ dots[s]
        return dots

    def lanczos(self, sector, rhs, steps=None, *, tolerance=1e-13, complete_subspace=False):
        """Two CGS passes, one FP64 coefficient collective per pass irrespective of Q width."""
        started = perf_counter()
        dim = self.partitions[sector].size
        steps = min(dim, self.plan.krylov_steps if steps is None else steps)
        local = self.partitions[sector].rows(self.rank)
        if (not 0 < steps <= self.plan.krylov_steps or rhs.ndim != 1 or len(rhs) != local.stop-local.start
                or not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError("Invalid Lanczos depth, tolerance or RHS")
        op = self.op
        norm = self.norm(rhs)
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite global Lanczos norm")
        q = op.empty((len(rhs), steps if norm else 0), op.vector_dtype)
        alpha, beta = [], []
        if not norm:
            return ShardedLanczos(q, np.array(alpha), np.array(beta), norm)
        q[:, 0] = rhs/norm
        self._sample_device()
        next_seed = 0
        for col in range(steps):
            w = self.apply(sector, q[:, col])
            if col:
                w -= beta[-1]*q[:, col-1]
            reorth = perf_counter()
            # Promote a bounded number of columns for mixed precision, then reduce all dots together.
            for sweep in range(2):
                dots = self._project(q[:, :col+1], w)
                if sweep == 0:
                    alpha.append(float(op.host(dots[-1:])[0].real))
            self.profile.reorthogonalization_s += perf_counter()-reorth
            b = self.norm(w)
            if not np.isfinite(b):
                raise FloatingPointError("Nonfinite global Lanczos recurrence")
            if col+1 == steps:
                break
            breakdown = self._decision(b <= tolerance*max(1., abs(alpha[-1])))
            if breakdown:
                if not complete_subspace:
                    break
                # Start an orthogonal invariant block. The zero coupling preserves the
                # tridiagonal projection, including multiplicities at exact degeneracy.
                while next_seed < dim:
                    w[...] = 0
                    if local.start <= next_seed < local.stop:
                        w[next_seed-local.start] = 1
                    next_seed += 1
                    for _ in range(2):
                        self._project(q[:, :col+1], w)
                    b = self.norm(w)
                    if self._decision(b > max(tolerance, 64*np.finfo(float).eps)):
                        break
                else:
                    break
            beta.append(0. if breakdown else b)
            q[:, col+1] = w/b
        self.profile.krylov_steps += len(alpha)
        self.profile.krylov_s += perf_counter()-started
        return ShardedLanczos(q[:, :len(alpha)], np.array(alpha), np.array(beta), norm)

    def ritz(self, sector, rhs, k=1, steps=None):
        basis = self.lanczos(sector, rhs, steps, complete_subspace=k > 1)
        energies, u = self._eigenpairs(basis)
        if not 0 < k <= len(energies):
            raise ValueError("Insufficient independent Ritz vectors")
        vectors = self._lift(basis, u[:, :k])
        residuals = [self.norm(self.apply(sector, vectors[:, j])-energies[j]*vectors[:, j]) for j in range(k)]
        return energies[:k], vectors, np.array(residuals)

    def _eigenpairs(self, basis):
        start = perf_counter()
        projected = basis.eigenpairs()
        self.profile.projected_eigensolves += 1
        self.profile.projected_eigensolve_s += perf_counter()-start
        return projected

    def _lift(self, basis, coefficients):
        coeff = self.op.array(coefficients, "complex128")
        out = self.op.empty((len(basis.q), *coefficients.shape[1:]), "complex128")
        out[...] = 0
        for i in range(0, len(coefficients), 8):
            s = slice(i, i+8)
            out += self.op.cast(basis.q[:, s], "complex128") @ coeff[s]
        return out

    def spectrum(self, state, energy, incident, loss_edges, eps_in, analysers, *, gamma,
                 fwhm=.08, steps=None, sample_axis=None):
        """Zero-temperature KH scan for one normalized prepared state, in raw Hamiltonian energy units."""
        incident, outs = np.atleast_1d(incident), np.atleast_2d(analysers)
        if (not np.isfinite(energy) or not np.isfinite(gamma) or gamma <= 0 or not np.isfinite(fwhm) or fwhm < 0
                or incident.ndim != 1 or not np.isfinite(incident).all() or outs.shape[1:] != (3,)
                or np.ndim(loss_edges) != 1 or len(loss_edges) < 2 or not np.all(np.diff(loss_edges) > 0)):
            raise ValueError("Invalid spectral grid or linewidth")
        eigen_res = self.norm(self.apply("initial", state)-energy*state)
        rhs = self.apply("absorption", state, eps_in)
        inter = self.lanczos("intermediate", rhs, steps)
        poles, u = self._eigenpairs(inter)
        masses = np.zeros((len(incident), len(outs), len(loss_edges)-1))
        samples = None if sample_axis is None else np.zeros((*masses.shape[:2], len(sample_axis)))
        xas, worst = np.zeros(len(incident)), 0.
        if inter.norm:
            for row, omega in enumerate(incident):
                start = perf_counter()
                shift = omega+energy+1j*gamma
                c = inter.norm*u[0]/(shift-poles)
                xas[row] = -inter.norm*(u[0]@c).imag/np.pi
                phi = self._lift(inter, u@c)
                self.op.synchronize()
                self.profile.shifted_solves += 1
                self.profile.shifted_solve_s += perf_counter()-start
                worst = max(worst, self.norm(shift*phi-self.apply("intermediate", phi)-rhs)/inter.norm)
                for idx, pol in enumerate(outs):
                    src = self.apply("emission", phi, pol)
                    final = self.lanczos("initial", src, steps)
                    e, v = self._eigenpairs(final)
                    if final.norm:
                        weights = (final.norm*v[0])**2
                        masses[row, idx] = _broaden(loss_edges, e-energy, weights, fwhm, bins=True)
                        if samples is not None:
                            samples[row, idx] = _broaden(sample_axis, e-energy, weights, fwhm, bins=False)
                    del final  # release this analyser's Q before allocating the next
        self._spectra += len(incident)
        return ScanBatchResult(masses, samples, xas, eigen_res, worst, "mean")

    def profile_report(self):
        """Collective report. Volumes sum over recipients. Simulated ranks share one process RSS."""
        self._sample_device()
        here = self.op.profile_report()
        here.wall_time_s = perf_counter()-self._started
        reports = self.comm.gather(here)
        p = replace(here)
        for field in ("matvec_s", "dipole_s", "halo_s", "reduction_s", "exposed_comm_s", "overlap_s",
                      "decision_broadcast_s", "packed_projection_s", "local_compute_s", "wall_time_s", "krylov_s",
                      "reorthogonalization_s", "operator_prep_s"):
            setattr(p, field, max(getattr(r, field) for r in reports))
        p.halo_bytes = sum(r.halo_bytes for r in reports)
        p.comm_compute_ratio = (sum(r.halo_s+r.reduction_s for r in reports) /
                                sum(r.local_compute_s for r in reports)) if p.local_compute_s else None
        p.rank_peak_rss_bytes = {i: max(r.rank_peak_rss_bytes.values()) for i, r in enumerate(reports)
                                 if r.rank_peak_rss_bytes}
        for field in ("peak_vram_bytes", "device_used_bytes", "device_reserved_bytes", "device_total_used_high_water_bytes"):
            devices = {f"rank{i}/{k}": v for i, r in enumerate(reports) for k,v in (getattr(r, field) or {}).items()}
            setattr(p, field, devices or None)
        p.matvecs_per_s = p.matvec_count/p.matvec_s if p.matvec_s else None
        p.spectra_per_s = self._spectra/p.wall_time_s if self._spectra and p.wall_time_s else None
        return p

    def close(self):
        if hasattr(self, "_waiter"):
            self._waiter.shutdown()
