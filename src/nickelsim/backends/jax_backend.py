"""Optional JAX GPU/XLA-accelerated LLG spin dynamics backend."""

from __future__ import annotations

from typing import Any

import numpy as np

from nickelsim.constants import HBAR_MEV_PS
from nickelsim.hamiltonian.groundstate import neel_state, normalize_to_spin_lengths
from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.spin.llg import SpinDynamicsResult
from nickelsim.spin.observables import spin_length_drift

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_JAX = False
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]


def require_jax() -> None:
    if not HAS_JAX:
        raise ImportError(
            "JAX backend requested, but `jax` is not installed. "
            "Install optional GPU extras via `pip install nickelsim[gpu]` (or `pip install jax`)."
        )


class JAXLLGSimulator:
    """JAX-JIT compiled Implicit Midpoint deterministic LLG simulator (CPU/GPU XLA)."""

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        supercell_size: tuple[int, int, int] = (8, 8, 1),
        dt_ps: float = 0.002,
        damping: float = 0.0,
        initial_spins: np.ndarray | None = None,
        midpoint_iters: int = 20,
    ) -> None:
        require_jax()
        jax.config.update("jax_enable_x64", True)
        self.hamiltonian = hamiltonian
        self.supercell_size = tuple(int(x) for x in supercell_size)
        self.dt_ps = float(dt_ps)
        self.damping = float(damping)
        self.midpoint_iters = int(midpoint_iters)

        if initial_spins is None:
            init = neel_state(hamiltonian, supercell_size=self.supercell_size)
        else:
            init = normalize_to_spin_lengths(
                np.asarray(initial_spins, dtype=np.float64), hamiltonian.spins_mag
            )
        self.spins_np = init
        self._shifts = [
            (dR, jnp.asarray(tensor, dtype=jnp.float64))
            for dR, tensor in hamiltonian.shift_tensors.items()
        ]
        self._aniso = jnp.asarray(hamiltonian.anisotropy, dtype=jnp.float64)
        self._has_aniso = bool(np.any(hamiltonian.anisotropy))
        self._zeeman = jnp.asarray(hamiltonian.zeeman_mev, dtype=jnp.float64)
        self._has_zeeman = bool(np.any(hamiltonian.zeeman_mev))
        self._s_mag = jnp.asarray(hamiltonian.spins_mag[None, None, None, :, None], dtype=jnp.float64)

        shifts = self._shifts
        aniso = self._aniso
        has_aniso = self._has_aniso
        zeeman = self._zeeman
        has_zeeman = self._has_zeeman
        s_mag = self._s_mag
        dt = self.dt_ps
        alpha = self.damping
        n_iters = self.midpoint_iters
        pref = -1.0 / (HBAR_MEV_PS * (1.0 + alpha * alpha))

        def _eff_field(sp: Any) -> Any:
            field = jnp.zeros_like(sp)
            for (dx, dy, dz), j_t in shifts:
                rolled = jnp.roll(sp, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
                field = field - jnp.einsum("abij,xyzbj->xyzai", j_t, rolled)
            if has_aniso:
                field = field - 2.0 * jnp.einsum("aij,xyzaj->xyzai", aniso, sp)
            if has_zeeman:
                field = field + zeeman[None, None, None, :, :]
            return field

        def _rhs(sp: Any) -> Any:
            b = _eff_field(sp)
            sxb = jnp.cross(sp, b)
            if alpha == 0.0:
                return pref * sxb
            return pref * (sxb + (alpha / s_mag) * jnp.cross(sp, sxb))

        def _step_one(sp_n: Any, _unused: Any = None) -> Any:
            def _picard(_k: int, s_next: Any) -> Any:
                s_mid = 0.5 * (sp_n + s_next)
                return sp_n + dt * _rhs(s_mid)
            return jax.lax.fori_loop(0, n_iters, _picard, sp_n)

        from functools import partial

        @partial(jax.jit, static_argnums=(1, 2))
        def _run_chunks(sp0: Any, n_chunks: int, chunk_len: int) -> Any:
            def _chunk(carry: Any, _x: Any) -> tuple[Any, Any]:
                nxt = jax.lax.fori_loop(0, chunk_len, lambda _i, s: _step_one(s), carry)
                return nxt, nxt
            final_sp, traj_tail = jax.lax.scan(_chunk, sp0, None, length=n_chunks)
            return final_sp, traj_tail

        self._run_chunks = _run_chunks

    def run(
        self,
        n_steps: int,
        sample_interval: int = 1,
        store_trajectory: bool = True,
    ) -> SpinDynamicsResult:
        """Integrate for `n_steps` on JAX XLA and return `SpinDynamicsResult`."""
        n_chunks = max(1, int(n_steps) // int(sample_interval))
        sp0 = jnp.asarray(self.spins_np, dtype=jnp.float64)
        final_j, tail_j = self._run_chunks(sp0, n_chunks, int(sample_interval))
        jax.block_until_ready((final_j, tail_j))

        init_np = self.spins_np.copy()
        self.spins_np = np.asarray(final_j, dtype=np.float64)

        if store_trajectory:
            tail_np = np.asarray(tail_j, dtype=np.float64)
            full_traj = np.concatenate([init_np[None, ...], tail_np], axis=0)
            times = np.arange(full_traj.shape[0], dtype=np.float64) * (self.dt_ps * sample_interval)
            energies = np.array([self.hamiltonian.energy(frame) for frame in full_traj], dtype=np.float64)
            mags = np.mean(full_traj, axis=(1, 2, 3))
            max_drift = max(
                spin_length_drift(frame, self.hamiltonian.spins_mag) for frame in full_traj
            )
        else:
            times = np.array([0.0, n_chunks * sample_interval * self.dt_ps], dtype=np.float64)
            energies = np.array(
                [self.hamiltonian.energy(init_np), self.hamiltonian.energy(self.spins_np)],
                dtype=np.float64,
            )
            mags = np.vstack([np.mean(init_np, axis=(0, 1, 2)), np.mean(self.spins_np, axis=(0, 1, 2))])
            max_drift = max(
                spin_length_drift(init_np, self.hamiltonian.spins_mag),
                spin_length_drift(self.spins_np, self.hamiltonian.spins_mag),
            )

        device_platform = str(final_j.devices().pop().platform) if hasattr(final_j, "devices") else "xla"
        meta = dict(self.hamiltonian.metadata)
        meta.update(
            {
                "solver": "jax_implicit_midpoint_llg",
                "jax_platform": device_platform,
                "dt_ps": self.dt_ps,
                "damping": self.damping,
            }
        )
        return SpinDynamicsResult(
            times_ps=times,
            energies_mev=energies,
            magnetization=mags,
            max_spin_length_drift=max_drift,
            trajectory=full_traj if store_trajectory else None,
            dt_samp_ps=self.dt_ps * sample_interval,
            final_spins=self.spins_np.copy(),
            metadata=meta,
        )
