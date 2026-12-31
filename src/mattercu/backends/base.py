"""Compute backend resolution (CPU/NumPy, Numba JIT, optional JAX GPU/XLA)."""

from __future__ import annotations

from mattercu.backends.jax_backend import HAS_JAX as HAS_JAX, require_jax
from mattercu.backends.numba_backend import HAS_NUMBA


def resolve_backend(backend: str = "auto") -> str:
    """Resolve compute backend name.

    - `"auto"`: `"numba"` if Numba is installed, else `"cpu"`.
    - `"cpu"` / `"numpy"`: pure NumPy CPU backend.
    - `"numba"`: Numba JIT CPU backend (raises `ImportError` if Numba is absent).
    - `"jax"`: JAX CPU/GPU XLA backend (raises `ImportError` if JAX is absent).
    - `"cuda"`: native C++/CUDA backend (raises `NotImplementedError`, scheduled later).
    """
    b = backend.strip().lower()
    if b == "auto":
        return "numba" if HAS_NUMBA else "cpu"
    if b in ("cpu", "numpy"):
        return "cpu"
    if b == "numba":
        if not HAS_NUMBA:
            raise ImportError("Numba backend requested, but `numba` is not installed.")
        return "numba"
    if b in ("jax", "gpu"):
        require_jax()
        return "jax"
    if b == "cuda":
        raise NotImplementedError(
            "Native CUDA C++ backend is not implemented; use backend='jax' (with CUDA-enabled JAX) or 'numba'/'cpu'."
        )
    raise ValueError(f"Unknown backend '{backend}'. Choose from 'auto', 'cpu', 'numpy', 'numba', 'jax'.")
