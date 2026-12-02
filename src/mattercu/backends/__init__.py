"""Compute backends (NumPy, Numba JIT, and optional JAX XLA/GPU)."""

from mattercu.backends.base import HAS_JAX, HAS_NUMBA, resolve_backend
from mattercu.backends.jax_backend import JAXLLGSimulator

__all__ = ["HAS_JAX", "HAS_NUMBA", "resolve_backend", "JAXLLGSimulator"]
