"""Parallel Tempering (Replica Exchange) Monte Carlo simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from nickelsim.constants import KB_MEV_PER_K
from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.montecarlo.analysis import (
    binder_cumulant,
    integrated_autocorrelation_time,
    jackknife_error,
)
from nickelsim.montecarlo.metropolis import (
    MonteCarloResult,
    MonteCarloScanResult,
    MonteCarloSimulator,
)


def geometric_temperature_ladder(t_min: float, t_max: float, n_replicas: int) -> np.ndarray:
    """Construct a geometric temperature ladder from `t_min` to `t_max`."""
    if t_min <= 0.0 or t_max <= t_min:
        raise ValueError(f"Require 0 < t_min < t_max, got ({t_min}, {t_max})")
    if n_replicas < 2:
        raise ValueError("n_replicas must be >= 2")
    return np.geomspace(float(t_min), float(t_max), int(n_replicas))


@dataclass
class ParallelTemperingResult:
    """Output of a Parallel Tempering Monte Carlo run across all temperature replicas."""

    scan: MonteCarloScanResult
    swap_acceptance_rates: np.ndarray   # (M - 1,) acceptance per adjacent replica pair
    round_trip_count: int
    energy_traces: np.ndarray           # (n_measure, M)
    metadata: dict[str, Any] = field(default_factory=dict)


class ParallelTemperingSimulator:
    """Replica-exchange Monte Carlo combining colored Metropolis + over-relaxation + adjacent swaps."""

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        supercell_size: tuple[int, int, int] = (8, 8, 1),
        temperatures_K: Sequence[float] = (),
        spin_type: str = "heisenberg",
        seed: int = 42,
        n_overrelax: int = 2,
        swap_interval: int = 2,
        use_numba: bool = True,
    ) -> None:
        t_arr = np.sort(np.asarray(temperatures_K, dtype=np.float64))
        if t_arr.ndim != 1 or len(t_arr) < 2:
            raise ValueError("ParallelTemperingSimulator requires at least 2 temperatures.")
        if np.any(t_arr <= 0.0):
            raise ValueError("All temperatures must be strictly positive.")

        self.hamiltonian = hamiltonian
        self.supercell_size = tuple(int(x) for x in supercell_size)
        self.temperatures_K = t_arr
        self.kBT_mev = KB_MEV_PER_K * t_arr
        self.betas = 1.0 / self.kBT_mev
        self.n_replicas = len(t_arr)
        self.spin_type = spin_type
        self.swap_interval = max(1, int(swap_interval))
        self.rng = np.random.default_rng(int(seed))

        self.replicas: list[MonteCarloSimulator] = [
            MonteCarloSimulator(
                hamiltonian,
                supercell_size=self.supercell_size,
                spin_type=spin_type,
                seed=int(seed) + 1000 * (r + 1),
                n_overrelax=n_overrelax,
                use_numba=use_numba,
            )
            for r in range(self.n_replicas)
        ]
        self.n_sites = self.replicas[0].n_sites

    def _attempt_swaps(
        self,
        energies: np.ndarray,
        parity: int,
        swap_attempts: np.ndarray,
        swap_accepts: np.ndarray,
        walker_ids: np.ndarray,
        visited_top: np.ndarray,
        round_trips: list[int],
    ) -> None:
        """Attempt alternating even/odd adjacent replica exchanges preserving exact detailed balance."""
        for r in range(parity, self.n_replicas - 1, 2):
            swap_attempts[r] += 1
            # P_swap = min(1, exp((beta_r - beta_{r+1}) * (E_r - E_{r+1})))
            delta = (self.betas[r] - self.betas[r + 1]) * (energies[r] - energies[r + 1])
            if delta >= 0.0 or (delta > -700.0 and self.rng.random() < np.exp(delta)):
                swap_accepts[r] += 1
                # Swap spin configurations and energies
                sp_tmp = self.replicas[r].spins
                self.replicas[r].spins = self.replicas[r + 1].spins
                self.replicas[r + 1].spins = sp_tmp
                energies[r], energies[r + 1] = energies[r + 1], energies[r]

                # Track round-trip traversal across the ladder
                w_r, w_next = int(walker_ids[r]), int(walker_ids[r + 1])
                walker_ids[r], walker_ids[r + 1] = w_next, w_r
                if r + 1 == self.n_replicas - 1:
                    visited_top[walker_ids[r + 1]] = True
                if r == 0 and visited_top[walker_ids[0]]:
                    round_trips[0] += 1
                    visited_top[walker_ids[0]] = False

    def run(
        self,
        n_therm: int = 800,
        n_measure: int = 2000,
        thin: int = 1,
    ) -> ParallelTemperingResult:
        """Run Parallel Tempering thermalization and measurements across all temperature replicas."""
        m_rep = self.n_replicas
        energies = np.array([self.hamiltonian.energy(rep.spins) for rep in self.replicas], dtype=np.float64)

        dummy_attempts = np.zeros(m_rep - 1, dtype=int)
        dummy_accepts = np.zeros(m_rep - 1, dtype=int)
        walker_ids = np.arange(m_rep, dtype=int)
        visited_top = np.zeros(m_rep, dtype=bool)
        rt_dummy = [0]

        # 1. Thermalization (adapt Heisenberg cone step sizes only in first 80% of n_therm)
        for step in range(n_therm):
            for r, rep in enumerate(self.replicas):
                acc = rep._sweep(self.betas[r])
                if (
                    self.spin_type == "heisenberg"
                    and (step + 1) % 50 == 0
                    and step < int(0.8 * n_therm)
                ):
                    if acc < 0.38:
                        rep._cone_sigma = max(0.03, rep._cone_sigma * 0.8)
                    elif acc > 0.58:
                        rep._cone_sigma = min(2.0, rep._cone_sigma * 1.25)
            if (step + 1) % self.swap_interval == 0:
                energies = np.array([self.hamiltonian.energy(rep.spins) for rep in self.replicas], dtype=np.float64)
                parity = ((step + 1) // self.swap_interval) % 2
                self._attempt_swaps(energies, parity, dummy_attempts, dummy_accepts, walker_ids, visited_top, rt_dummy)

        # 2. Measurement (cone_sigma frozen for strict detailed balance)
        e_samples = np.zeros((n_measure, m_rep), dtype=np.float64)
        m_vec_samples = np.zeros((n_measure, m_rep, 3), dtype=np.float64)
        ms_vec_samples = np.zeros((n_measure, m_rep, 3), dtype=np.float64)
        acc_sums = np.zeros(m_rep, dtype=np.float64)

        swap_attempts = np.zeros(m_rep - 1, dtype=int)
        swap_accepts = np.zeros(m_rep - 1, dtype=int)
        walker_ids = np.arange(m_rep, dtype=int)
        visited_top = np.zeros(m_rep, dtype=bool)
        round_trips = [0]

        sweep_counter = 0
        for idx in range(n_measure):
            for _ in range(thin):
                sweep_counter += 1
                for r, rep in enumerate(self.replicas):
                    acc_sums[r] += rep._sweep(self.betas[r])
                if sweep_counter % self.swap_interval == 0:
                    energies = np.array(
                        [self.hamiltonian.energy(rep.spins) for rep in self.replicas],
                        dtype=np.float64,
                    )
                    parity = (sweep_counter // self.swap_interval) % 2
                    self._attempt_swaps(
                        energies, parity, swap_attempts, swap_accepts, walker_ids, visited_top, round_trips
                    )

            for r, rep in enumerate(self.replicas):
                e_val = self.hamiltonian.energy(rep.spins)
                e_samples[idx, r] = e_val
                s_flat = rep.spins.reshape(self.n_sites, 3)
                m_vec_samples[idx, r] = np.mean(s_flat, axis=0)
                ms_vec_samples[idx, r] = np.mean(s_flat * rep._stag_signs[:, None], axis=0)

        # Build MonteCarloResult per temperature replica
        mc_results: list[MonteCarloResult] = []
        for r, rep in enumerate(self.replicas):
            t_k = float(self.temperatures_K[r])
            kbt = float(self.kBT_mev[r])
            beta = float(self.betas[r])
            e_r = e_samples[:, r]
            m_norm = np.linalg.norm(m_vec_samples[:, r], axis=1)
            ms_norm = np.linalg.norm(ms_vec_samples[:, r], axis=1)
            use_stag = float(np.mean(ms_norm)) >= float(np.mean(m_norm))

            if self.spin_type == "ising":
                ord_s = ms_vec_samples[:, r, 2] if use_stag else m_vec_samples[:, r, 2]
                n_comp = 1
            else:
                ord_s = ms_vec_samples[:, r] if use_stag else m_vec_samples[:, r]
                n_comp = 3
            ord_mag = np.abs(ord_s) if n_comp == 1 else np.linalg.norm(ord_s, axis=1)

            e_mean, e_err = jackknife_error(e_r / self.n_sites, np.mean)
            cv_val, cv_err = jackknife_error(e_r, lambda arr: float(np.var(arr, ddof=0) / (self.n_sites * kbt * kbt)))
            m_val, m_err = jackknife_error(m_norm, np.mean)
            ms_val, ms_err = jackknife_error(ms_norm, np.mean)

            def _chi_stat(arr: np.ndarray, _b: float = beta) -> float:
                mn = np.abs(arr) if arr.ndim == 1 else np.linalg.norm(arr, axis=1)
                return float(self.n_sites * _b * (np.mean(mn ** 2) - np.mean(mn) ** 2))

            chi_val, chi_err = jackknife_error(ord_s, _chi_stat)
            u4_val, u4_err = jackknife_error(ord_s, lambda x: binder_cumulant(x, n_components=n_comp))

            meta = dict(self.hamiltonian.metadata)
            meta.update(
                {
                    "solver": "parallel_tempering_mc",
                    "spin_type": self.spin_type,
                    "supercell_size": self.supercell_size,
                    "order_parameter": "staggered" if use_stag else "uniform",
                    "use_numba": rep.use_numba,
                }
            )
            mc_results.append(
                MonteCarloResult(
                    temperature_K=t_k,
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
                    tau_int_energy=integrated_autocorrelation_time(e_r),
                    tau_int_order=integrated_autocorrelation_time(ord_mag),
                    acceptance_rate=float(acc_sums[r] / max(n_measure * thin, 1)),
                    final_spins=rep.spins.copy(),
                    metadata=meta,
                )
            )

        swap_rates = swap_accepts / np.maximum(swap_attempts, 1)
        scan = MonteCarloScanResult(
            temperatures_K=self.temperatures_K.copy(),
            kBT_mev=self.kBT_mev.copy(),
            results=mc_results,
            metadata={"solver": "parallel_tempering_mc", **self.hamiltonian.metadata},
        )
        return ParallelTemperingResult(
            scan=scan,
            swap_acceptance_rates=swap_rates,
            round_trip_count=int(round_trips[0]),
            energy_traces=e_samples,
            metadata={"swap_interval": self.swap_interval, "n_replicas": m_rep},
        )
