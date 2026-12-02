"""Compute backend selection (Phase 1: CPU/NumPy; Phase 2: JAX/CUDA)."""

from __future__ import annotations


def resolve_backend(backend: str = "auto") -> str:
    """Resolve compute backend name.

    `"auto"`, `"cpu"`, and `"numpy"` resolve to `"cpu"`.
    `"jax"` and `"cuda"` raise `NotImplementedError` until Phase 2.
    """
    b = backend.strip().lower()
    if b in ("auto", "cpu", "numpy"):
        return "cpu"
    if b in ("jax", "cuda", "gpu"):
        raise NotImplementedError(
            f"Backend '{backend}' (GPU/JAX acceleration) is scheduled for Phase 2. "
            "Use backend='cpu' or backend='auto' in Phase 1."
        )
    raise ValueError(f"Unknown backend '{backend}'. Choose from 'auto', 'cpu', 'numpy'.")
