"""Compute backends (NumPy, Numba JIT, and optional JAX XLA/GPU)."""

from nickelsim.backends.base import HAS_JAX, HAS_NUMBA, resolve_backend
from nickelsim.backends.jax_backend import JAXLLGSimulator

__all__ = ["HAS_JAX", "HAS_NUMBA", "resolve_backend", "JAXLLGSimulator"]
