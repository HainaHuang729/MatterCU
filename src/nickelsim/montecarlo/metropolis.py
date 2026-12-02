"""Module E: Graph-Colored Vectorized CPU Monte Carlo Simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from nickelsim.backends.numba_backend import (
    HAS_NUMBA,
    nb_metropolis_color_heisenberg,
    nb_metropolis_color_ising,
    nb_overrelax_color,
)
from nickelsim.constants import KB_MEV_PER_K
from nickelsim.hamiltonian.groundstate import neel_state, normalize_to_spin_lengths
from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.montecarlo.analysis import (
    binder_cumulant,
    integrated_autocorrelation_time,
    jackknife_error,
)


@dataclass
class MonteCarloResult:
    """Thermodynamics at a single temperature with Madras-Sokal tau_int and jackknife errors."""

    temperature_K: float
    kBT_mev: float
    n_sites: int
    energy_per_site: float
    energy_err: float
    specific_heat: float
    specific_heat_err: float
    magnetization: float
    magnetization_err: float
    staggered_magnetization: float
    staggered_magnetization_err: float
    susceptibility: float
    susceptibility_err: float
    binder_cumulant: float
    binder_err: float
    tau_int_energy: float
    tau_int_order: float
    acceptance_rate: float
    final_spins: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MonteCarloScanResult:
    """Temperature scan results across one or more temperatures."""

    temperatures_K: np.ndarray
    kBT_mev: np.ndarray
    results: list[MonteCarloResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    def array(self, attr: str) -> np.ndarray:
        return np.array([getattr(r, attr) for r in self.results], dtype=np.float64)


class MonteCarloSimulator:
    """Graph-colored vectorized Metropolis Monte Carlo (+ over-relaxation for Heisenberg)."""

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        supercell_size: tuple[int, int, int] = (8, 8, 1),
        spin_type: str = "heisenberg",
        seed: int = 42,
        n_overrelax: int = 2,
        initial_spins: np.ndarray | None = None,
        use_numba: bool = True,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.supercell_size = tuple(int(x) for x in supercell_size)
        self.lx, self.ly, self.lz = self.supercell_size
        self.n_sub = hamiltonian.n_sub
        self.n_sites = self.lx * self.ly * self.lz * self.n_sub
        if spin_type not in ("heisenberg", "ising"):
            raise ValueError(f"spin_type must be 'heisenberg' or 'ising', got '{spin_type}'")
        self.spin_type = spin_type
        self.rng = np.random.default_rng(int(seed))
        self.n_overrelax = int(n_overrelax) if spin_type == "heisenberg" else 0
        self.has_anisotropy = bool(np.any(hamiltonian.anisotropy))
        self.use_numba = bool(use_numba and HAS_NUMBA)

        # Precompute staggered sign pattern for order parameter
        ref_neel = neel_state(hamiltonian, supercell_size=self.supercell_size)
        # Sign along z (default axis) divided by |S|
        self._stag_signs = np.sign(ref_neel[..., 2]).ravel()
        self._stag_signs = np.where(self._stag_signs == 0.0, 1.0, self._stag_signs)

        self._s_mag_flat = np.tile(hamiltonian.spins_mag, self.lx * self.ly * self.lz).astype(np.float64)
        self._aniso_flat = np.tile(hamiltonian.anisotropy, (self.lx * self.ly * self.lz, 1, 1))
        self._zeeman_flat = np.tile(hamiltonian.zeeman_mev, (self.lx * self.ly * self.lz, 1))

        # Build flat adjacency list & graph coloring for exact parallel Metropolis updates
        self._color_batches: list[dict[str, np.ndarray]] = []
        self._build_colored_graph()

        if initial_spins is None:
            if spin_type == "ising":
                signs = np.where(self.rng.random(self.n_sites) < 0.5, 1.0, -1.0)
                s_init = np.zeros((self.n_sites, 3), dtype=np.float64)
                s_init[:, 2] = signs * self._s_mag_flat
                self.spins = s_init.reshape(*self.supercell_size, self.n_sub, 3)
            else:
                vec = self.rng.normal(size=(*self.supercell_size, self.n_sub, 3))
                self.spins = normalize_to_spin_lengths(vec, hamiltonian.spins_mag)
        else:
            arr = np.asarray(initial_spins, dtype=np.float64)
            expected = (*self.supercell_size, self.n_sub, 3)
            if arr.shape != expected:
                raise ValueError(f"initial_spins must have shape {expected}, got {arr.shape}")
            self.spins = normalize_to_spin_lengths(arr, hamiltonian.spins_mag)

        self._cone_sigma = 0.6

    def _flat_index(self, x: int, y: int, z: int, sub: int) -> int:
        return (((x % self.lx) * self.ly + (y % self.ly)) * self.lz + (z % self.lz)) * self.n_sub + sub

    def _build_colored_graph(self) -> None:
        """Greedy graph coloring of the periodic supercell bond graph."""
        # Build neighbor lists for all N_sites
        adj_indices: list[list[int]] = [[] for _ in range(self.n_sites)]
        adj_matrices: list[list[np.ndarray]] = [[] for _ in range(self.n_sites)]

        for x in range(self.lx):
            for y in range(self.ly):
                for z in range(self.lz):
                    for a in range(self.n_sub):
                        i_flat = self._flat_index(x, y, z, a)
                        for b in self.hamiltonian.directed_bonds:
                            if b.sub_a != a:
                                continue
                            j_flat = self._flat_index(x + b.dR[0], y + b.dR[1], z + b.dR[2], b.sub_b)
                            if j_flat == i_flat:
                                continue
                            adj_indices[i_flat].append(j_flat)
                            adj_matrices[i_flat].append(b.matrix)

        # Greedy coloring using unique neighbor set
        colors = np.full(self.n_sites, -1, dtype=int)
        for i in range(self.n_sites):
            used = {colors[j] for j in adj_indices[i] if colors[j] >= 0}
            c = 0
            while c in used:
                c += 1
            colors[i] = c

        n_colors = int(colors.max()) + 1 if self.n_sites > 0 else 0
        self._color_batches.clear()
        for c in range(n_colors):
            sites_c = np.where(colors == c)[0]
            max_deg = max((len(adj_indices[i]) for i in sites_c), default=0)
            n_c = len(sites_c)
            nbr_idx = np.zeros((n_c, max_deg), dtype=int)
            nbr_J = np.zeros((n_c, max_deg, 3, 3), dtype=np.float64)
            for row, site_i in enumerate(sites_c):
                deg = len(adj_indices[site_i])
                if deg > 0:
                    nbr_idx[row, :deg] = adj_indices[site_i]
                    nbr_J[row, :deg] = np.asarray(adj_matrices[site_i], dtype=np.float64)

            self._color_batches.append(
                {
                    "sites": sites_c,
                    "nbr_idx": nbr_idx,
                    "nbr_J": nbr_J,
                    "s_mag": self._s_mag_flat[sites_c],
                    "aniso": self._aniso_flat[sites_c],
                    "zeeman": self._zeeman_flat[sites_c],
                }
            )

    def _batch_local_field(self, spins_flat: np.ndarray, batch: dict[str, np.ndarray]) -> np.ndarray:
        """Effective field B_{other} = -sum_j J_{ij} S_j + h_i for all sites in a color batch."""
        nbr_idx = batch["nbr_idx"]
        if nbr_idx.shape[1] == 0:
            return batch["zeeman"].copy()
        s_nbr = spins_flat[nbr_idx]  # (Nc, K, 3)
        b_exch = -np.einsum("ckij,ckj->ci", batch["nbr_J"], s_nbr)
        return b_exch + batch["zeeman"]

    def metropolis_sweep(self, beta_mev_inv: float) -> float:
        """Perform one full colored-graph Metropolis sweep; return acceptance fraction."""
        spins_flat = self.spins.reshape(self.n_sites, 3)
        accepted_total = 0

        for batch in self._color_batches:
            sites = batch["sites"]
            n_c = len(sites)
            if self.use_numba:
                rand_u = self.rng.random(n_c)
                if self.spin_type == "ising":
                    accepted_total += int(
                        nb_metropolis_color_ising(
                            spins_flat,
                            sites,
                            batch["nbr_idx"],
                            batch["nbr_J"],
                            batch["zeeman"],
                            float(beta_mev_inv),
                            rand_u,
                        )
                    )
                else:
                    rand_norm = self.rng.normal(size=(n_c, 3))
                    accepted_total += int(
                        nb_metropolis_color_heisenberg(
                            spins_flat,
                            sites,
                            batch["nbr_idx"],
                            batch["nbr_J"],
                            batch["s_mag"],
                            batch["aniso"],
                            batch["zeeman"],
                            self.has_anisotropy,
                            float(beta_mev_inv),
                            float(self._cone_sigma),
                            rand_norm,
                            rand_u,
                        )
                    )
                continue

            s_old = spins_flat[sites]
            b_loc = self._batch_local_field(spins_flat, batch)

            if self.spin_type == "ising":
                s_new = -s_old
                dE = 2.0 * np.sum(s_old * b_loc, axis=1)
            else:
                # Gaussian perturbation + sphere projection (symmetric on S^2)
                s_prop = s_old + self._cone_sigma * batch["s_mag"][:, None] * self.rng.normal(size=(n_c, 3))
                norms = np.linalg.norm(s_prop, axis=1, keepdims=True)
                norms = np.where(norms < 1e-14, 1.0, norms)
                s_new = (s_prop / norms) * batch["s_mag"][:, None]
                dE = -np.sum((s_new - s_old) * b_loc, axis=1)
                if self.has_anisotropy:
                    e_new_a = np.einsum("ci,cij,cj->c", s_new, batch["aniso"], s_new)
                    e_old_a = np.einsum("ci,cij,cj->c", s_old, batch["aniso"], s_old)
                    dE += e_new_a - e_old_a

            # Metropolis criterion
            accept = dE <= 0.0
            pos_mask = ~accept
            if np.any(pos_mask):
                probs = np.exp(-np.clip(beta_mev_inv * dE[pos_mask], 0.0, 700.0))
                accept[pos_mask] = self.rng.random(np.sum(pos_mask)) < probs

            spins_flat[sites[accept]] = s_new[accept]
            accepted_total += int(np.sum(accept))

        return accepted_total / max(self.n_sites, 1)

    def overrelaxation_sweep(self) -> None:
        """Microcanonical reflection across local field (exact energy-preserving for Heisenberg)."""
        if self.spin_type != "heisenberg" or self.has_anisotropy:
            return
        spins_flat = self.spins.reshape(self.n_sites, 3)
        for batch in self._color_batches:
            sites = batch["sites"]
            if self.use_numba:
                nb_overrelax_color(
                    spins_flat,
                    sites,
                    batch["nbr_idx"],
                    batch["nbr_J"],
                    batch["s_mag"],
                    batch["zeeman"],
                )
                continue
            s_old = spins_flat[sites]
            b_loc = self._batch_local_field(spins_flat, batch)
            b_sq = np.sum(b_loc * b_loc, axis=1, keepdims=True)
            valid = (b_sq[:, 0] > 1e-20)
            if np.any(valid):
                s_v = s_old[valid]
                b_v = b_loc[valid]
                b_sq_v = b_sq[valid]
                proj = np.sum(s_v * b_v, axis=1, keepdims=True) / b_sq_v
                s_reflected = 2.0 * proj * b_v - s_v
                # Enforce exact norm
                norms = np.linalg.norm(s_reflected, axis=1, keepdims=True)
                s_reflected = (s_reflected / norms) * batch["s_mag"][valid, None]
                spins_flat[sites[valid]] = s_reflected

    def _sweep(self, beta: float) -> float:
        acc = self.metropolis_sweep(beta)
        for _ in range(self.n_overrelax):
            self.overrelaxation_sweep()
        return acc

    def run_temperature(
        self,
        temperature_K: float,
        n_therm: int = 1000,
        n_measure: int = 2000,
        thin: int = 1,
    ) -> MonteCarloResult:
        """Run thermalization + measurement at `temperature_K` with full jackknife uncertainties."""
        if temperature_K <= 0.0:
            raise ValueError("Monte Carlo temperature_K must be strictly positive.")
        kbt = KB_MEV_PER_K * float(temperature_K)
        beta = 1.0 / kbt

        # Thermalize (adapt cone step size in Heisenberg mode)
        for step in range(n_therm):
            acc = self._sweep(beta)
            if self.spin_type == "heisenberg" and (step + 1) % 50 == 0 and step < int(0.8 * n_therm):
                if acc < 0.38:
                    self._cone_sigma = max(0.03, self._cone_sigma * 0.8)
                elif acc > 0.58:
                    self._cone_sigma = min(2.0, self._cone_sigma * 1.25)

        e_samples = np.zeros(n_measure, dtype=np.float64)
        m_vec_samples = np.zeros((n_measure, 3), dtype=np.float64)
        ms_vec_samples = np.zeros((n_measure, 3), dtype=np.float64)
        acc_sum = 0.0

        for idx in range(n_measure):
            for _ in range(thin):
                acc_sum += self._sweep(beta)
            e_samples[idx] = self.hamiltonian.energy(self.spins)
            s_flat = self.spins.reshape(self.n_sites, 3)
            m_vec_samples[idx] = np.mean(s_flat, axis=0)
            ms_vec_samples[idx] = np.mean(s_flat * self._stag_signs[:, None], axis=0)

        acc_rate = acc_sum / max(n_measure * thin, 1)

        # Determine whether uniform FM or staggered AFM is the dominant order parameter
        m_norm_samples = np.linalg.norm(m_vec_samples, axis=1)
        ms_norm_samples = np.linalg.norm(ms_vec_samples, axis=1)
        use_staggered = float(np.mean(ms_norm_samples)) >= float(np.mean(m_norm_samples))

        if self.spin_type == "ising":
            ord_samples = ms_vec_samples[:, 2] if use_staggered else m_vec_samples[:, 2]
            n_comp = 1
        else:
            ord_samples = ms_vec_samples if use_staggered else m_vec_samples
            n_comp = 3

        ord_mag_samples = np.abs(ord_samples) if n_comp == 1 else np.linalg.norm(ord_samples, axis=1)

        # Jackknife observables
        e_mean, e_err = jackknife_error(e_samples / self.n_sites, np.mean)

        def _cv_stat(e_arr: np.ndarray) -> float:
            return float(np.var(e_arr, ddof=0) / (self.n_sites * kbt * kbt))

        cv_val, cv_err = jackknife_error(e_samples, _cv_stat)

        m_val, m_err = jackknife_error(m_norm_samples, np.mean)
        ms_val, ms_err = jackknife_error(ms_norm_samples, np.mean)

        def _chi_stat(m_arr: np.ndarray) -> float:
            # Connected susceptibility: N * beta * (<m^2> - <|m|>^2)
            m_norm = np.abs(m_arr) if m_arr.ndim == 1 else np.linalg.norm(m_arr, axis=1)
            return float(self.n_sites * beta * (np.mean(m_norm ** 2) - np.mean(m_norm) ** 2))

        chi_val, chi_err = jackknife_error(ord_samples, _chi_stat)
        u4_val, u4_err = jackknife_error(ord_samples, lambda x: binder_cumulant(x, n_components=n_comp))

        tau_e = integrated_autocorrelation_time(e_samples)
        tau_m = integrated_autocorrelation_time(ord_mag_samples)

        meta = dict(self.hamiltonian.metadata)
        meta.update(
            {
                "solver": "graph_colored_metropolis_mc",
                "spin_type": self.spin_type,
                "supercell_size": self.supercell_size,
                "order_parameter": "staggered" if use_staggered else "uniform",
                "n_colors": len(self._color_batches),
                "n_therm": n_therm,
                "n_measure": n_measure,
                "thin": thin,
            }
        )

        return MonteCarloResult(
            temperature_K=float(temperature_K),
            kBT_mev=kbt,
            n_sites=self.n_sites,
            energy_per_site=e_mean,
            energy_err=e_err,
            specific_heat=cv_val,
            specific_heat_err=cv_err,
            magnetization=m_val,
            magnetization_err=m_err,
            staggered_magnetization=ms_val,
            staggered_magnetization_err=ms_err,
            susceptibility=chi_val,
            susceptibility_err=chi_err,
            binder_cumulant=u4_val,
            binder_err=u4_err,
            tau_int_energy=tau_e,
            tau_int_order=tau_m,
            acceptance_rate=acc_rate,
            final_spins=self.spins.copy(),
            metadata=meta,
        )

    def scan_temperatures(
        self,
        temperatures_K: Sequence[float],
        n_therm: int = 1000,
        n_measure: int = 2000,
        thin: int = 1,
        anneal_high_to_low: bool = True,
    ) -> MonteCarloScanResult:
        """Scan a temperature list (optionally cooling from high T to low T for annealing)."""
        t_arr = np.asarray(temperatures_K, dtype=np.float64)
        order = np.argsort(t_arr)[::-1] if anneal_high_to_low else np.arange(len(t_arr))
        results_by_idx: dict[int, MonteCarloResult] = {}
        for idx in order:
            results_by_idx[int(idx)] = self.run_temperature(
                float(t_arr[idx]), n_therm=n_therm, n_measure=n_measure, thin=thin
            )
        ordered_results = [results_by_idx[i] for i in range(len(t_arr))]
        return MonteCarloScanResult(
            temperatures_K=t_arr,
            kBT_mev=KB_MEV_PER_K * t_arr,
            results=ordered_results,
            metadata=dict(self.hamiltonian.metadata),
        )
