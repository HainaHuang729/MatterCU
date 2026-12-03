"""Module D: Landau-Lifshitz-Gilbert (LLG) & Stochastic LLG Spin Dynamics.

Integrators:
- Deterministic (T = 0): Implicit Midpoint Rule (symplectic-like, preserves |S_i| to ~1e-14
  and conserves total Hamiltonian energy at alpha = 0 to ~1e-13).
- Stochastic (T > 0, alpha > 0): Stratonovich-Heun predictor-corrector with exact
  fluctuation-dissipation thermal field variance 2 * alpha * hbar * k_B * T / (S_i * dt).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mattercu.contracts._hdf5 import require_h5py
import numpy as np

from mattercu.constants import HBAR_MEV_PS, KB_MEV_PER_K
from mattercu.hamiltonian.groundstate import neel_state, normalize_to_spin_lengths
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.spin.observables import magnetization, spin_length_drift


@dataclass
class SpinDynamicsResult:
    """Trajectory and conserved/thermodynamic diagnostics from an LLG simulation."""

    times_ps: np.ndarray
    energies_mev: np.ndarray
    magnetization: np.ndarray
    max_spin_length_drift: float
    trajectory: np.ndarray | None
    dt_samp_ps: float
    final_spins: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class LLGSimulator:
    """Classical and finite-temperature stochastic LLG simulator."""

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        supercell_size: tuple[int, int, int] = (8, 8, 1),
        dt_ps: float = 0.002,
        damping: float = 0.0,
        temperature_K: float = 0.0,
        seed: int = 42,
        initial_spins: np.ndarray | None = None,
        midpoint_tol: float = 1e-14,
        midpoint_max_iter: int = 24,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.supercell_size = tuple(int(x) for x in supercell_size)
        if len(self.supercell_size) != 3 or any(x < 1 for x in self.supercell_size):
            raise ValueError(f"Invalid supercell_size {supercell_size}")
        self.dt_ps = float(dt_ps)
        if self.dt_ps <= 0:
            raise ValueError("dt_ps must be positive.")
        self.damping = float(damping)
        if self.damping < 0:
            raise ValueError("damping alpha must be >= 0.")
        self.temperature_K = float(temperature_K)
        if self.temperature_K < 0:
            raise ValueError("temperature_K must be >= 0.")
        if self.temperature_K > 0 and self.damping <= 0:
            raise ValueError("Finite temperature (T > 0) requires positive damping (alpha > 0) for FDT.")

        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.midpoint_tol = float(midpoint_tol)
        self.midpoint_max_iter = int(midpoint_max_iter)

        self.step_count = 0
        self.time_ps = 0.0

        if initial_spins is None:
            self.spins = neel_state(hamiltonian, supercell_size=self.supercell_size)
        else:
            arr = np.asarray(initial_spins, dtype=np.float64)
            expected = (*self.supercell_size, hamiltonian.n_sub, 3)
            if arr.shape != expected:
                raise ValueError(f"initial_spins must have shape {expected}, got {arr.shape}")
            self.spins = normalize_to_spin_lengths(arr, hamiltonian.spins_mag)

        self._s_mag = hamiltonian.spins_mag[None, None, None, :, None]

    def _llg_rhs(self, spins: np.ndarray, total_field: np.ndarray) -> np.ndarray:
        """Compute dS/dt in [meV-spin / ps] for given spins and total effective field."""
        pref = -1.0 / (HBAR_MEV_PS * (1.0 + self.damping ** 2))
        sx_b = np.cross(spins, total_field)
        if self.damping == 0.0:
            return pref * sx_b
        damping_term = (self.damping / self._s_mag) * np.cross(spins, sx_b)
        return pref * (sx_b + damping_term)

    def _step_implicit_midpoint(self) -> None:
        """Deterministic implicit midpoint step preserving |S_i| and alpha=0 energy."""
        s_n = self.spins
        s_next = s_n.copy()
        for _ in range(self.midpoint_max_iter):
            s_mid = 0.5 * (s_n + s_next)
            b_mid = self.hamiltonian.effective_field(s_mid)
            rhs = self._llg_rhs(s_mid, b_mid)
            s_candidate = s_n + self.dt_ps * rhs
            err = float(np.max(np.abs(s_candidate - s_next)))
            s_next = s_candidate
            if err < self.midpoint_tol:
                break
        self.spins = s_next

    def _step_stratonovich_heun(self) -> None:
        """Stochastic Stratonovich-Heun step with exact FDT noise variance."""
        # sigma_i = sqrt(2 * alpha * hbar * k_B * T / (S_i * dt)) [meV]
        sigma = np.sqrt(
            2.0 * self.damping * HBAR_MEV_PS * KB_MEV_PER_K * self.temperature_K
            / (self._s_mag * self.dt_ps)
        )
        xi = self.rng.normal(size=self.spins.shape)
        b_noise = sigma * xi

        # Predictor
        b_tot1 = self.hamiltonian.effective_field(self.spins) + b_noise
        k1 = self._llg_rhs(self.spins, b_tot1)
        s_pred = normalize_to_spin_lengths(self.spins + self.dt_ps * k1, self.hamiltonian.spins_mag)

        # Corrector (same noise realization for Stratonovich calculus)
        b_tot2 = self.hamiltonian.effective_field(s_pred) + b_noise
        k2 = self._llg_rhs(s_pred, b_tot2)
        s_next = self.spins + 0.5 * self.dt_ps * (k1 + k2)
        self.spins = normalize_to_spin_lengths(s_next, self.hamiltonian.spins_mag)

    def step(self) -> None:
        """Advance simulation by one timestep `dt_ps`."""
        if self.temperature_K > 0.0:
            self._step_stratonovich_heun()
        else:
            self._step_implicit_midpoint()
        self.step_count += 1
        self.time_ps += self.dt_ps

    def thermalize(self, n_steps: int) -> None:
        """Run `n_steps` without recording a trajectory."""
        for _ in range(int(n_steps)):
            self.step()

    def run(
        self,
        n_steps: int,
        sample_interval: int = 1,
        store_trajectory: bool = True,
    ) -> SpinDynamicsResult:
        """Integrate for `n_steps` and record observables every `sample_interval` steps."""
        n_steps = int(n_steps)
        sample_interval = int(sample_interval)
        if sample_interval < 1:
            raise ValueError("sample_interval must be >= 1")

        n_samples = n_steps // sample_interval + 1
        times = np.zeros(n_samples, dtype=np.float64)
        energies = np.zeros(n_samples, dtype=np.float64)
        mags = np.zeros((n_samples, 3), dtype=np.float64)
        traj = (
            np.zeros((n_samples, *self.spins.shape), dtype=np.float64)
            if store_trajectory
            else None
        )

        # Record t=0 state
        times[0] = self.time_ps
        energies[0] = self.hamiltonian.energy(self.spins)
        mags[0] = magnetization(self.spins)
        if traj is not None:
            traj[0] = self.spins
        max_drift = spin_length_drift(self.spins, self.hamiltonian.spins_mag)

        sample_idx = 1
        for step_idx in range(1, n_steps + 1):
            self.step()
            if step_idx % sample_interval == 0:
                times[sample_idx] = self.time_ps
                energies[sample_idx] = self.hamiltonian.energy(self.spins)
                mags[sample_idx] = magnetization(self.spins)
                if traj is not None:
                    traj[sample_idx] = self.spins
                drift = spin_length_drift(self.spins, self.hamiltonian.spins_mag)
                if drift > max_drift:
                    max_drift = drift
                sample_idx += 1

        meta = dict(self.hamiltonian.metadata)
        meta.update(
            {
                "solver": "stratonovich_heun_sllg" if self.temperature_K > 0 else "implicit_midpoint_llg",
                "dt_ps": self.dt_ps,
                "damping": self.damping,
                "temperature_K": self.temperature_K,
                "supercell_size": self.supercell_size,
            }
        )
        return SpinDynamicsResult(
            times_ps=times[:sample_idx],
            energies_mev=energies[:sample_idx],
            magnetization=mags[:sample_idx],
            max_spin_length_drift=max_drift,
            trajectory=traj[:sample_idx] if traj is not None else None,
            dt_samp_ps=self.dt_ps * sample_interval,
            final_spins=self.spins.copy(),
            metadata=meta,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Save full spin configuration, time, step count, and RNG state to HDF5."""
        import json

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        h5py = require_h5py()
        with h5py.File(p, "w") as f:
            f.create_dataset("spins", data=self.spins)
            f.attrs["step_count"] = self.step_count
            f.attrs["time_ps"] = self.time_ps
            f.attrs["dt_ps"] = self.dt_ps
            f.attrs["damping"] = self.damping
            f.attrs["temperature_K"] = self.temperature_K
            f.attrs["supercell_size"] = self.supercell_size
            f.attrs["rng_state_json"] = json.dumps(self.rng.bit_generator.state)

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore spin configuration, time, step count, and RNG state from HDF5."""
        import json

        h5py = require_h5py()
        with h5py.File(path, "r") as f:
            loaded_spins = np.array(f["spins"], dtype=np.float64)
            if loaded_spins.shape != self.spins.shape:
                raise ValueError(
                    f"Checkpoint spin shape {loaded_spins.shape} != expected {self.spins.shape}"
                )
            self.spins = loaded_spins
            self.step_count = int(f.attrs["step_count"])
            self.time_ps = float(f.attrs["time_ps"])
            state = json.loads(f.attrs["rng_state_json"])
            self.rng.bit_generator.state = state
