"""Module G: Automated Multi-Parameter Phase Diagram Engine."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from mattercu.contracts._hdf5 import require_h5py
import numpy as np

from mattercu.constants import KB_MEV_PER_K
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.montecarlo.analysis import estimate_tc_binder_crossing
from mattercu.montecarlo.metropolis import MonteCarloScanResult, MonteCarloSimulator
from mattercu.montecarlo.parallel_tempering import ParallelTemperingSimulator


@dataclass
class PhaseBoundaryPoint:
    """Extracted critical temperature T_c at a single Hamiltonian parameter value."""

    param_value: float
    tc_K: float
    tc_err_K: float
    tc_kbt_mev: float
    tc_err_kbt_mev: float
    method: str
    order_phase: str


@dataclass
class PhaseDiagramResult:
    """2D parameter-temperature thermodynamic maps and extracted phase boundary."""

    param_name: str
    param_values: np.ndarray                 # (Np,)
    temperatures_K: np.ndarray               # (Nt,)
    kBT_mev: np.ndarray                      # (Nt,)
    energy_grid: np.ndarray                  # (Np, Nt)
    specific_heat_grid: np.ndarray           # (Np, Nt)
    order_grid: np.ndarray                   # (Np, Nt)
    susceptibility_grid: np.ndarray          # (Np, Nt)
    binder_grid: np.ndarray                  # (Np, Nt)
    boundaries: list[PhaseBoundaryPoint]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_hdf5(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        h5py = require_h5py()
        with h5py.File(p, "w") as f:
            f.create_dataset("param_values", data=self.param_values)
            f.create_dataset("temperatures_K", data=self.temperatures_K)
            f.create_dataset("kBT_mev", data=self.kBT_mev)
            f.create_dataset("energy_grid", data=self.energy_grid)
            f.create_dataset("specific_heat_grid", data=self.specific_heat_grid)
            f.create_dataset("order_grid", data=self.order_grid)
            f.create_dataset("susceptibility_grid", data=self.susceptibility_grid)
            f.create_dataset("binder_grid", data=self.binder_grid)
            f.attrs["param_name"] = self.param_name
            f.attrs["boundaries_json"] = json.dumps([b.__dict__ for b in self.boundaries])
            f.attrs["metadata_json"] = json.dumps(self.metadata)

    @classmethod
    def from_hdf5(cls, path: str | Path) -> PhaseDiagramResult:
        h5py = require_h5py()
        with h5py.File(path, "r") as f:
            b_list = [PhaseBoundaryPoint(**item) for item in json.loads(str(f.attrs["boundaries_json"]))]
            return cls(
                param_name=str(f.attrs["param_name"]),
                param_values=np.array(f["param_values"], dtype=np.float64),
                temperatures_K=np.array(f["temperatures_K"], dtype=np.float64),
                kBT_mev=np.array(f["kBT_mev"], dtype=np.float64),
                energy_grid=np.array(f["energy_grid"], dtype=np.float64),
                specific_heat_grid=np.array(f["specific_heat_grid"], dtype=np.float64),
                order_grid=np.array(f["order_grid"], dtype=np.float64),
                susceptibility_grid=np.array(f["susceptibility_grid"], dtype=np.float64),
                binder_grid=np.array(f["binder_grid"], dtype=np.float64),
                boundaries=b_list,
                metadata=json.loads(str(f.attrs["metadata_json"])),
            )


def _peak_tc_bootstrap(
    temps_K: np.ndarray,
    y: np.ndarray,
    y_err: np.ndarray,
    n_boot: int = 250,
    seed: int = 42,
) -> tuple[float, float]:
    """Locate peak temperature via 3-point parabolic refinement + Monte Carlo bootstrap error."""
    def _parabolic_peak(vals: np.ndarray) -> float:
        idx = int(np.argmax(vals))
        if 0 < idx < len(temps_K) - 1:
            x0, x1, x2 = temps_K[idx - 1], temps_K[idx], temps_K[idx + 1]
            y0, y1, y2 = vals[idx - 1], vals[idx], vals[idx + 1]
            denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if abs(denom) > 1e-18:
                a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
                b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
                if a < -1e-15:
                    xp = -b / (2.0 * a)
                    if x0 <= xp <= x2:
                        return float(xp)
        return float(temps_K[idx])

    tc_est = _parabolic_peak(y)
    rng = np.random.default_rng(seed)
    boots = [
        _parabolic_peak(y + rng.normal(0.0, np.maximum(y_err, 1e-12)))
        for _ in range(n_boot)
    ]
    dt_step = float(np.mean(np.diff(temps_K))) if len(temps_K) > 1 else 0.0
    tc_err = float(np.hypot(np.std(boots, ddof=1), 0.25 * dt_step))
    return tc_est, tc_err


class PhaseDiagramEngine:
    """Automated multi-parameter phase diagram solver (Parallel Tempering / Metropolis / MPI / Threads)."""

    def __init__(
        self,
        hamiltonian_builder: Callable[[float], SpinHamiltonian],
        supercell_size: tuple[int, int, int] = (8, 8, 1),
        spin_type: str = "heisenberg",
        use_parallel_tempering: bool = True,
        n_workers: int = 1,
        use_mpi: bool = False,
        seed: int = 42,
        n_overrelax: int = 2,
        use_numba: bool = True,
    ) -> None:
        self.hamiltonian_builder = hamiltonian_builder
        self.supercell_size = tuple(int(x) for x in supercell_size)
        self.spin_type = spin_type
        self.use_parallel_tempering = bool(use_parallel_tempering)
        self.n_workers = max(1, int(n_workers))
        self.use_mpi = bool(use_mpi)
        self.seed = int(seed)
        self.n_overrelax = int(n_overrelax)
        self.use_numba = bool(use_numba)

    def _run_slice(
        self,
        idx: int,
        pval: float,
        temps_K: np.ndarray,
        n_therm: int,
        n_measure: int,
        boundary_method: str,
        binder_sizes: Sequence[int] | None,
    ) -> tuple[int, MonteCarloScanResult, PhaseBoundaryPoint]:
        ham = self.hamiltonian_builder(float(pval))

        def _exec_for_size(sz: tuple[int, int, int], s_offset: int) -> MonteCarloScanResult:
            if self.use_parallel_tempering and len(temps_K) >= 2:
                pt = ParallelTemperingSimulator(
                    ham,
                    supercell_size=sz,
                    temperatures_K=temps_K,
                    spin_type=self.spin_type,
                    seed=self.seed + idx * 100 + s_offset,
                    n_overrelax=self.n_overrelax,
                    use_numba=self.use_numba,
                )
                return pt.run(n_therm=n_therm, n_measure=n_measure).scan
            mc = MonteCarloSimulator(
                ham,
                supercell_size=sz,
                spin_type=self.spin_type,
                seed=self.seed + idx * 100 + s_offset,
                n_overrelax=self.n_overrelax,
                use_numba=self.use_numba,
            )
            return mc.scan_temperatures(temps_K, n_therm=n_therm, n_measure=n_measure)

        scan = _exec_for_size(self.supercell_size, 0)
        ord_phase = scan.results[0].metadata.get("order_parameter", "staggered")

        if boundary_method == "binder_crossing" and binder_sizes is not None and len(binder_sizes) >= 2:
            u_by_L = {}
            u_err_by_L = {}
            lz = self.supercell_size[2]
            is_3d = lz > 1 and lz == self.supercell_size[0]
            for s_i, L in enumerate(binder_sizes):
                sz = (L, L, L) if is_3d else (L, L, lz)
                sc_L = scan if sz == self.supercell_size else _exec_for_size(sz, s_i + 1)
                u_by_L[L] = sc_L.array("binder_cumulant")
                u_err_by_L[L] = sc_L.array("binder_err")
            tc_k, tc_err_k, _ = estimate_tc_binder_crossing(temps_K, u_by_L, u_err_by_L)
        elif boundary_method == "specific_heat_peak":
            tc_k, tc_err_k = _peak_tc_bootstrap(
                temps_K, scan.array("specific_heat"), scan.array("specific_heat_err"), seed=self.seed + idx
            )
        elif boundary_method == "susceptibility_peak":
            tc_k, tc_err_k = _peak_tc_bootstrap(
                temps_K, scan.array("susceptibility"), scan.array("susceptibility_err"), seed=self.seed + idx
            )
        else:
            raise ValueError(
                f"Unknown boundary_method '{boundary_method}' (or missing binder_sizes for 'binder_crossing')."
            )

        bp = PhaseBoundaryPoint(
            param_value=float(pval),
            tc_K=float(tc_k),
            tc_err_K=float(tc_err_k),
            tc_kbt_mev=float(KB_MEV_PER_K * tc_k),
            tc_err_kbt_mev=float(KB_MEV_PER_K * tc_err_k),
            method=boundary_method,
            order_phase=str(ord_phase),
        )
        return idx, scan, bp

    def scan_2d(
        self,
        param_name: str,
        param_values: Sequence[float],
        temperatures_K: Sequence[float],
        n_therm: int = 800,
        n_measure: int = 1600,
        boundary_method: str = "susceptibility_peak",
        binder_sizes: Sequence[int] | None = None,
    ) -> PhaseDiagramResult:
        """Scan `param_values` x `temperatures_K`, extract phase boundaries with uncertainties."""
        p_arr = np.asarray(param_values, dtype=np.float64)
        t_arr = np.sort(np.asarray(temperatures_K, dtype=np.float64))
        n_p, n_t = len(p_arr), len(t_arr)

        results_map: dict[int, tuple[MonteCarloScanResult, PhaseBoundaryPoint]] = {}

        if self.use_mpi:
            try:
                from mpi4py import MPI
            except ImportError as exc:
                raise ImportError("`use_mpi=True` requires `mpi4py` to be installed.") from exc
            comm = MPI.COMM_WORLD
            rank, size = comm.Get_rank(), comm.Get_size()
            local_items = [
                self._run_slice(i, float(p_arr[i]), t_arr, n_therm, n_measure, boundary_method, binder_sizes)
                for i in range(rank, n_p, size)
            ]
            gathered = comm.allgather(local_items)
            for chunk in gathered:
                for i, sc, bp in chunk:
                    results_map[i] = (sc, bp)
        elif self.n_workers > 1:
            # Numba kernels release GIL (`nogil=True`), so ThreadPoolExecutor avoids closure-pickling issues
            with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
                futs = [
                    pool.submit(
                        self._run_slice,
                        i,
                        float(p_arr[i]),
                        t_arr,
                        n_therm,
                        n_measure,
                        boundary_method,
                        binder_sizes,
                    )
                    for i in range(n_p)
                ]
                for fut in futs:
                    i, sc, bp = fut.result()
                    results_map[i] = (sc, bp)
        else:
            for i in range(n_p):
                _, sc, bp = self._run_slice(
                    i, float(p_arr[i]), t_arr, n_therm, n_measure, boundary_method, binder_sizes
                )
                results_map[i] = (sc, bp)

        e_grid = np.zeros((n_p, n_t), dtype=np.float64)
        cv_grid = np.zeros((n_p, n_t), dtype=np.float64)
        ord_grid = np.zeros((n_p, n_t), dtype=np.float64)
        chi_grid = np.zeros((n_p, n_t), dtype=np.float64)
        u4_grid = np.zeros((n_p, n_t), dtype=np.float64)
        boundaries: list[PhaseBoundaryPoint] = []

        for i in range(n_p):
            sc, bp = results_map[i]
            e_grid[i] = sc.array("energy_per_site")
            cv_grid[i] = sc.array("specific_heat")
            ord_attr = "staggered_magnetization" if bp.order_phase == "staggered" else "magnetization"
            ord_grid[i] = sc.array(ord_attr)
            chi_grid[i] = sc.array("susceptibility")
            u4_grid[i] = sc.array("binder_cumulant")
            boundaries.append(bp)

        return PhaseDiagramResult(
            param_name=param_name,
            param_values=p_arr,
            temperatures_K=t_arr,
            kBT_mev=KB_MEV_PER_K * t_arr,
            energy_grid=e_grid,
            specific_heat_grid=cv_grid,
            order_grid=ord_grid,
            susceptibility_grid=chi_grid,
            binder_grid=u4_grid,
            boundaries=boundaries,
            metadata={
                "spin_type": self.spin_type,
                "supercell_size": self.supercell_size,
                "use_parallel_tempering": self.use_parallel_tempering,
                "boundary_method": boundary_method,
            },
        )
