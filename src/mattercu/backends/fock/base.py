"""Resident, row-owned actions on sorted Fock sectors and reusable Krylov storage."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from hashlib import sha256
import os
import sys
from threading import RLock
from time import perf_counter
from weakref import WeakValueDictionary

import numpy as np

from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.quantum_solver import SolverProfileReport
from mattercu.quantum.matrix_free_fock import validate_conserved_symmetries, _popcount_u64


class CapabilityError(RuntimeError):
    """The selected numerical placement cannot execute the required precision."""


def precision_failure(exc):
    """Recognize native capability and convergence errors without hiding implementation errors."""
    if isinstance(exc, (ImportError, CapabilityError, NotImplementedError, FloatingPointError, np.linalg.LinAlgError)):
        return True
    message = str(exc).lower()
    return any(reason in message for reason in ("no kernel image", "invalid device function", "unsupported gpu arch",
               "invalid value for --gpu-architecture", "driver version is insufficient", "not implemented for 'complex",
               "failed to converge", "libcuda.so", "libnvrtc.so"))


def sector_pair(problem, action):
    i, n = problem.init_basis, problem.inter_basis
    return {"initial": (i, i), "intermediate": (n, n), "absorption": (i, n), "emission": (n, i)}[action]


def term_values(problem):
    """Forward monomials (i,j,a,b,axis) denote c†a c†b cj ci. j=b=-1 denotes c†a ci."""
    result = {}
    for name, basis, h, u in (("initial", problem.init_basis, problem.h1_init, problem.u2_terms_init),
                               ("intermediate", problem.inter_basis, problem.h1_inter, problem.u2_terms_inter)):
        h = np.asarray(h)
        n = basis.n_orbitals
        if h.shape != (n, n) or not np.isfinite(h).all():
            raise ValueError("Invalid one-body tensor")
        validate_conserved_symmetries(h, basis.sz_twice, u, core_orbitals=basis.core_orbitals)
        terms = {(int(i), -1, int(a), -1, 0): h[a, i] for a, i in zip(*np.nonzero(abs(h) > 1e-14))}
        for i, j, a, b, value in u:
            if not 0 <= min(i, j, a, b) <= max(i, j, a, b) < n or not np.isfinite(value):
                raise ValueError("Invalid two-body orbital or coefficient")
            if i != j and a != b and abs(value) > 1e-14:
                key = (int(i), int(j), int(a), int(b), 0)
                terms[key] = terms.get(key, 0j) + value
        result[name] = {key: value for key, value in terms.items() if abs(value) > 1e-14}
    d = np.asarray(problem.dipole_1body)
    n = max(problem.init_basis.n_orbitals, problem.inter_basis.n_orbitals)
    if d.shape != (3, n, n) or not np.isfinite(d).all():
        raise ValueError("Invalid Cartesian dipole tensor")
    result["absorption"] = {(int(i), -1, int(a), -1, int(k)): d[k,a,i]
                            for k, a, i in zip(*np.nonzero(abs(d) > 1e-14))}
    result["emission"] = {(a, -1, i, -1, k): np.conj(value)
                          for (i, _, a, _, k), value in result["absorption"].items()}
    return result


def inverse_rule(key):
    """Compile the four sequential JW operations into an occupancy test, XOR and one parity."""
    i, j, a, b, _ = key
    actions = ((a, 1), (i, 0)) if j < 0 else ((a, 1), (b, 1), (j, 0), (i, 0))
    check = occupied = flip = parity = negative = 0
    for orbital, annihilate in actions:
        bit = 1 << orbital
        needed = annihilate ^ bool(flip & bit)
        check |= bit
        if needed:
            occupied |= bit
        parity ^= bit - 1
        negative ^= (flip & (bit - 1)).bit_count() & 1
        flip ^= bit
    return check, occupied, flip, parity, 1 - 2*negative


def _sector_key(basis):
    masks = sha256(basis.bitstrings.view(np.uint8)).digest() if basis.explicit else None
    return (basis.n_orbitals, basis.n_particles, basis.core_orbitals, basis.n_core_particles,
            basis.sz_twice, masks)


def problem_hash(problem, sectors=None):
    sectors = sectors or (_sector_key(problem.init_basis), _sector_key(problem.inter_basis))
    return canonical_hash([*sectors, problem.manifold_dim, problem.parameters.model_type,
                           problem.parameters.edge_energy_ev, problem.parameters.gamma_ev, problem.temperature_k,
                           problem.h1_init, problem.h1_inter, problem.u2_terms_init, problem.u2_terms_inter,
                           problem.dipole_1body])


@dataclass
class Rules:
    keys: tuple
    bits: np.ndarray
    phases: np.ndarray
    axes: np.ndarray
    offsets: np.ndarray
    diagonal: tuple

    @classmethod
    def build(cls, keys, hamiltonian):
        buckets = [[] for _ in range(65)]
        diagonal = []
        for key in keys:
            check, occupied, flip, parity, phase = inverse_rule(key)
            if hamiltonian and flip == 0:
                diagonal.append((key, check, occupied, phase))
                continue
            pivot = (occupied & -occupied).bit_length()-1 if occupied else 64
            buckets[pivot].append((key, (check, occupied, flip, parity), phase))
        entries = [entry for bucket in buckets for entry in bucket]
        return cls(tuple(e[0] for e in entries), np.array([e[1] for e in entries], np.uint64).reshape(-1, 4),
                   np.array([e[2] for e in entries], np.int8), np.array([e[0][4] for e in entries], np.int32),
                   np.cumsum([0, *map(len, buckets)], dtype=np.int64), tuple(diagonal))


@dataclass
class Topology:
    signature: tuple
    rules: dict
    # Immutable host indices can be shared. Coefficients and solver workspaces stay private.
    edges: dict = field(default_factory=dict)
    placements: dict = field(default_factory=dict)


_TOPOLOGIES = WeakValueDictionary()
_TOPOLOGY_LOCK = RLock()


def topology_for(problem, values, reuse):
    supports = tuple((name, tuple(sorted(table))) for name, table in values.items())
    signature = (_sector_key(problem.init_basis), _sector_key(problem.inter_basis), problem.manifold_dim, supports)
    with _TOPOLOGY_LOCK:
        topology = _TOPOLOGIES.get(signature) if reuse else None
        if topology is None:
            topology = Topology(signature, {name: Rules.build(keys, name in ("initial", "intermediate"))
                                            for name, keys in supports})
            if reuse:
                _TOPOLOGIES[signature] = topology
        return topology


def gather_edges(rules, src, dst):
    """Signed, term-indexed gather for tensor comparators. No Hilbert-space matrix of zeros."""
    chunks = []
    masks = dst.bitstrings
    for term, (check, occ, flip, parity) in enumerate(rules.bits):
        rows = np.flatnonzero((masks & check) == occ)
        selected = masks[rows]
        found, cols = src.index_of(selected ^ flip)
        signs = 1 - 2*(_popcount_u64(selected[found] & parity) & 1)
        chunks.append((rows[found], cols[found], np.full(found.sum(), term, np.int64), signs.astype(np.int8)))
    if not chunks:
        return tuple(np.empty(0, t) for t in (np.int64, np.int64, np.int64, np.int8))
    return tuple(np.concatenate(a) for a in zip(*chunks))


class KrylovWorkspace:
    def __init__(self, operator, plan):
        self.operator = operator
        self.zero, self.one = operator.array(np.array([0., 1.])).reshape(2, 1)
        self.indices = operator.array(np.arange(min(plan.krylov_steps, max(plan.hilbert_dim_init,
                                                                           plan.hilbert_dim_inter)), dtype=np.int64))
        self.q, self.rhs, self.scratch, self.projection, self.alpha, self.beta = {}, {}, {}, {}, {}, {}
        for name, dim in (("initial", plan.hilbert_dim_init), ("intermediate", plan.hilbert_dim_inter)):
            width, steps = plan.rhs_batch, min(plan.krylov_steps, dim)
            self.q[name] = operator.empty((width, steps, dim), operator.vector_dtype)
            self.rhs[name] = operator.empty((dim, width), operator.vector_dtype)
            self.scratch[name] = operator.empty((width, dim), "complex128")
            self.projection[name] = operator.empty((width, steps), "complex128")
            self.alpha[name] = operator.empty((width, steps), "float64")
            self.beta[name] = operator.empty((width, steps), "float64")

    def matmat_into(self, x, out, *, sector="initial"):
        self.operator.matmat_into(x, out, sector=sector)

    def dipole_into(self, x, out, pol, *, adjoint=False):
        self.operator.dipole_into(x, out, pol, adjoint=adjoint)


class ResidentOperator:
    xp = np
    gpu = False

    def __init__(self, execution):
        self.execution = execution
        self.vector_dtype = "complex128" if execution.precision == "fp64" else "complex64"
        self.profile = SolverProfileReport(requested=execution, effective_backend=execution.backend,
                                          effective_precision=execution.precision, effective_device=execution.device,
                                          h2d_s=0., h2d_bytes=0, d2h_s=0., d2h_bytes=0, file_io_s=0.,
                                          file_io_bytes=0, shared_fs_io_s=0., shared_fs_io_bytes=0)
        self._workspace = None
        self._events = []
        self.topology = None
        self._ready = False
        self.tables = {}

    def scope(self):
        return nullcontext()

    def empty(self, shape, dtype):
        return self.xp.empty(shape, dtype=dtype)

    def cast(self, x, dtype):
        return x.astype(dtype, copy=False)

    def array(self, host, dtype=None):
        return np.asarray(host, dtype=dtype)

    def host(self, x):
        return np.asarray(x)

    def store_array(self, table, key, value):
        if key in table:
            table[key][...] = self.array(value)
        else:
            table[key] = self.array(value)

    @contextmanager
    def timed(self, counter):
        if self.gpu:
            start, end = self.events()
            start.record()
            try:
                yield
            finally:
                end.record()
                self._events.append((counter, start, end))
        else:
            start = perf_counter()
            try:
                yield
            finally:
                setattr(self.profile, counter, (getattr(self.profile, counter) or 0.) + perf_counter()-start)

    def synchronize_profile(self):
        for counter, start, end in self._events:
            end.synchronize()
            value = (getattr(self.profile, counter) or 0.) + self.elapsed(start, end)
            setattr(self.profile, counter, value)
        self._events.clear()

    def profile_report(self):
        with self.scope():
            self.synchronize_profile()
            self.sample_memory()
        rank = next((int(os.environ[k]) for k in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID")
                     if k in os.environ), 0)
        peaks = {}
        try:
            import resource
        except ImportError:
            pass
        else:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peaks[rank] = int(rss * (1 if sys.platform == "darwin" else 1024))
        p = self.profile
        return replace(p, rank_peak_rss_bytes=peaks,
                       matvecs_per_s=p.matvec_count/p.matvec_s if p.matvec_s else None)

    def sample_memory(self):
        pass

    def prepare(self, problem, plan):
        if (plan.backend, plan.device, plan.precision) != (
                self.execution.backend, self.execution.device, self.execution.precision):
            raise ValueError("Resource plan and operator placement disagree")
        if (plan.hilbert_dim_init, plan.hilbert_dim_inter) != (problem.init_basis.dim, problem.inter_basis.dim):
            raise ValueError("Resource plan and Fock sector dimensions disagree")
        start = perf_counter()
        with self.scope():
            values = term_values(problem)
            topology = topology_for(problem, values, self.execution.reuse_workspace)
            changed = topology is not self.topology or not self._ready
            self._ready = False
            if changed:
                self.tables = {}
            self.problem, self.topology = problem, topology
            self.profile.problem_hash = problem_hash(problem, topology.signature[:2])
            shape = (plan.hilbert_dim_init, plan.hilbert_dim_inter, plan.krylov_steps, plan.rhs_batch)
            if self._workspace is not None and self._workspace_shape != shape:
                self._workspace = None
            self._workspace_shape = shape
            self.plan = plan
            self.initialize()
            prep = perf_counter()
            if changed:
                self.masks = self.shared("masks", self.make_masks)
            self.profile.basis_prep_s = (self.profile.basis_prep_s or 0.) + perf_counter()-prep + problem.basis_prep_s
            prep = perf_counter()
            for name, table in values.items():
                self.prepare_table(name, table, changed)
            self.profile.operator_prep_s = (self.profile.operator_prep_s or 0.) + perf_counter()-prep + problem.operator_prep_s
            self.sample_memory()
            self._ready = True
        self.profile.wall_time_s += perf_counter()-start + problem.basis_prep_s + problem.operator_prep_s
        return self

    def initialize(self):
        """Initialize backend-specific persistent buffers after resource admission."""

    def shared(self, key, build):
        placement = (type(self), str(getattr(self, "device", self.execution.device)), key)
        with _TOPOLOGY_LOCK:
            cache = self.topology.placements
            if placement not in cache:
                buffers = build()
                # Another solver may first use these immutable buffers on a different stream.
                self.synchronize()
                cache[placement] = buffers
            return cache[placement]

    def make_masks(self):
        return {name: self.array(b.bitstrings) for name, b in
                (("initial", self.problem.init_basis), ("intermediate", self.problem.inter_basis))}

    def prepare_table(self, name, values, changed):
        src, dst = sector_pair(self.problem, name)
        rules = self.topology.rules[name]
        table = self.tables.setdefault(name, {})
        if changed:
            table.update(self.shared(name, lambda: self.prepare_indices(name, rules, src, dst)))
        coefficients = np.asarray([values[k] for k in rules.keys], dtype=np.complex128) * rules.phases
        self.store_array(table, "values", coefficients)
        if name in ("initial", "intermediate"):
            diag = np.zeros(dst.dim, np.complex128)
            for key, check, occ, phase in rules.diagonal:
                diag += (phase*values[key]) * ((dst.bitstrings & np.uint64(check)) == np.uint64(occ))
            self.store_array(table, "diagonal", diag)
        self.refresh_values(name, table, rules)

    def prepare_indices(self, name, rules, src, dst):
        return {key: self.array(getattr(rules, key)) for key in ("bits", "offsets", "axes")}

    def refresh_values(self, name, table, rules):
        pass

    def workspace(self, plan=None):
        if not self._ready:
            raise RuntimeError("Prepare the Fock operator before acquiring its workspace")
        if plan is not None and self.plan != plan:
            raise ValueError("Workspace requires the prepared plan")
        if self._workspace is None:
            with self.scope():
                self._workspace = KrylovWorkspace(self, self.plan)
                self.sample_memory()
        return self._workspace

    def resource_plan(self):
        return self.plan

    def matmat_into(self, x, out, *, sector="initial"):
        if sector not in ("initial", "intermediate"):
            raise ValueError("Expected initial or intermediate sector")
        self._action(sector, x, out, None)

    def dipole_into(self, x, out, pol, *, adjoint=False):
        self._action("emission" if adjoint else "absorption", x, out, pol)

    def _action(self, name, x, out, pol):
        if not self._ready:
            raise RuntimeError("Fock operator preparation is incomplete")
        src, dst = sector_pair(self.problem, name)
        if x.ndim not in (1, 2) or x.shape[0] != src.dim or tuple(out.shape) != (dst.dim, *x.shape[1:]):
            raise ValueError(f"Invalid input or output shape for {name}")
        if x.dtype != out.dtype or str(x.dtype).split(".")[-1] not in ("complex128", "complex64"):
            raise TypeError("Resident actions require matching complex128 or complex64 buffers")
        if self.execution.precision == "fp64" and str(x.dtype).split(".")[-1] != "complex128":
            raise TypeError("Strict Fock actions require complex128 buffers")
        is_dipole = pol is not None
        with self.scope():
            if hasattr(x, "untyped_storage"):
                if x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
                    x = x.clone()
            elif self.xp.may_share_memory(x, out):
                x = x.copy()
            if is_dipole:
                pol = self.polarizations(pol)
                if pol.ndim == 1:
                    pol = pol[None, :]
                if pol.shape[-1] != 3 or pol.ndim != 2 or pol.shape[0] not in (1, 1 if x.ndim == 1 else x.shape[1]):
                    raise ValueError("Expected one Cartesian polarization or one per RHS")
            if x.ndim == 1:
                x, out = x[:, None], out[:, None]
            counter = "dipole" if is_dipole else "matvec"
            with self.timed(counter + "_s"):
                width = self.plan.rhs_batch
                for first in range(0, x.shape[1], width):
                    lanes = slice(first, first+width)
                    selected = pol[lanes] if is_dipole and len(pol) > 1 else pol
                    self.apply(name, x[:, lanes], out[:, lanes], selected)
            attr = counter + "_count"
            setattr(self.profile, attr, getattr(self.profile, attr) + x.shape[1])

    def polarizations(self, pol):
        return self.array(pol, "complex128")

    def synchronize(self):
        pass

    def eigh(self, matrix):
        try:
            return self.xp.linalg.eigh(matrix)
        except getattr(self.xp.linalg, "LinAlgError", np.linalg.LinAlgError) as exc:
            raise FloatingPointError(f"Projected eigensolver failed: {exc}") from exc
