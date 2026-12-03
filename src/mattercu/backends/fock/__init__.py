"""Resident and row-sharded Fock backends. Optional runtimes load on selection."""

from copy import copy
from dataclasses import replace
from importlib import import_module
from time import perf_counter
import numpy as np

from mattercu.contracts.quantum_solver import FockExecutionConfig
from .base import CapabilityError, KrylovWorkspace, ResidentOperator, precision_failure
from .krylov import _ResidentSolver, ScanBatchResult
from .plan import ResourceInventory, estimate, measure_inventory
from .precision import VerifiedSolver, check_parity
from .distributed import DistributedFockOps, HaloPlan, RowPartition

_IMPLEMENTATIONS = {"numpy": ("numpy_ref", "NumPyReference"), "numba": ("numba", "NumbaOperator"),
                    "cupy": ("cupy", "CuPyOperator"), "torch": ("torch", "TorchOperator"),
                    "jax": ("jax", "JAXOperator")}


def __getattr__(name):
    for module, cls in _IMPLEMENTATIONS.values():
        if name == cls:
            return getattr(import_module("." + module, __name__), name)
    raise AttributeError(name)


def create_operator(execution):
    name, cls = _IMPLEMENTATIONS[execution.backend]
    if (execution.backend in ("numpy", "numba") and execution.device != "cpu"
            or execution.backend == "cupy" and not execution.device.startswith("cuda")
            or execution.device != "cpu" and not execution.device.startswith("cuda")):
        raise CapabilityError(f"Unsupported placement {execution.backend}/{execution.device}")
    start = perf_counter()
    op = getattr(import_module("." + name, __name__), cls)(execution)
    op.profile.cold_context_s = max(0., perf_counter()-start-(op.profile.jit_s or 0.))
    op.profile.wall_time_s += perf_counter()-start
    return op


def prepare(problem, plan, *, execution=None):
    policy = execution or FockExecutionConfig(backend=plan.backend, device=plan.device, precision=plan.precision,
                                               rhs_batch=plan.rhs_batch)
    return create_operator(policy).prepare(problem, plan)


def build_fock_solver(problem, *, execution=None, max_krylov_steps=None, max_memory_mb=None, n_init_states=None,
                      inventory=None, checkpoint_path=None, checkpoint_bytes=None, scan_output_bytes=0):
    requested = execution or FockExecutionConfig()
    if requested.precision == "mixed" or requested.fallback == "cpu_fp64":
        # A later parameter sweep may edit the caller's orbital arrays before strict replay.
        tensors = {k: np.array(getattr(problem, k), dtype=np.complex128, copy=True)
                   for k in ("h1_init", "h1_inter", "dipole_1body")}
        for a in tensors.values():
            a.flags.writeable = False
        problem = replace(problem, parameters=copy(problem.parameters), init_basis=copy(problem.init_basis),
                          inter_basis=copy(problem.inter_basis), dense_order_init=vars(problem).get("dense_order_init"),
                          dense_order_inter=vars(problem).get("dense_order_inter"),
                          u2_terms_init=tuple(map(tuple, problem.u2_terms_init)),
                          u2_terms_inter=tuple(map(tuple, problem.u2_terms_inter)), **tensors)

    def build(policy):
        start = perf_counter()
        inv = inventory
        if inv is None:
            inv = measure_inventory(policy, max_krylov_steps=96 if max_krylov_steps is None else max_krylov_steps,
                                    max_memory_mb=2048. if max_memory_mb is None else max_memory_mb,
                                    retained_states=16 if n_init_states is None else n_init_states,
                                    checkpoint_path=checkpoint_path)
        else:
            if isinstance(inv, dict):
                inv = ResourceInventory(**inv)
            cap = inv.max_memory_bytes
            if max_memory_mb is not None and np.isfinite(max_memory_mb):
                cap = min(int(max_memory_mb * 2**20), cap if cap is not None else np.inf)
            inv = replace(inv, max_memory_bytes=cap,
                          retained_states=inv.retained_states if n_init_states is None else n_init_states,
                          max_krylov_steps=inv.max_krylov_steps if max_krylov_steps is None else max_krylov_steps)
        inv = replace(inv, scan_output_bytes=max(scan_output_bytes, inv.scan_output_bytes),
                      checkpoint_bytes=inv.checkpoint_bytes if checkpoint_bytes is None else checkpoint_bytes)
        plan = estimate(problem, policy, inv)
        preflight = perf_counter()-start
        operator = prepare(problem, plan, execution=policy)
        operator.profile.wall_time_s += preflight
        operator.profile.cold_context_s += inv.device_query_s
        with operator.scope():
            start = perf_counter()
            marker = operator.array(np.array([1., 2.**-40], dtype=np.complex128))
            if operator.host(marker.sum()).item() != 1.+2.**-40:
                raise CapabilityError(f"{policy.backend}/{policy.device} failed the FP64 reduction check")
            x = operator.empty((plan.hilbert_dim_init, 1), operator.vector_dtype)
            x[...] = 0.
            operator.matmat_into(x, operator.empty(tuple(x.shape), operator.vector_dtype))
            operator.synchronize()
            operator.profile.warmup_s = perf_counter()-start
            operator.profile.wall_time_s += operator.profile.warmup_s
        return _ResidentSolver(operator)

    def strict():
        return build(replace(requested, backend="numpy", device="cpu", precision="fp64", rhs_batch=1))

    start = perf_counter()
    try:
        solver = build(requested)
    except (ImportError, OSError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        if not precision_failure(exc) or (requested.precision == "fp64" and requested.fallback == "error"):
            raise
        wrapper = VerifiedSolver(None, strict, requested, reason=str(exc))
        wrapper.validation_time = perf_counter()-start
        wrapper.reference
        wrapper.fallback_time = perf_counter()-start
        return wrapper
    return VerifiedSolver(solver, strict, requested) if requested.precision == "mixed" else solver


def from_fock_tensors(**kwargs):
    """Resident dispatch for arbitrary normal-ordered tensors through the quantum factory boundary."""
    from mattercu.quantum.matrix_free_fock import MatrixFreeKrylovRIXSSolver
    return MatrixFreeKrylovRIXSSolver.from_fock_tensors(solver_factory=build_fock_solver, **kwargs)


__all__ = ["CapabilityError", "DistributedFockOps", "HaloPlan", "RowPartition",
           "KrylovWorkspace", "ResidentOperator", "ResourceInventory",
           "ScanBatchResult", "build_fock_solver", "check_parity", "create_operator", "estimate",
           "measure_inventory", "prepare", "from_fock_tensors", *[cls for _, cls in _IMPLEMENTATIONS.values()]]
