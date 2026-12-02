"""High-level Simulation workflow API and YAML configuration runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nickelsim.backends.base import resolve_backend
from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.montecarlo.metropolis import MonteCarloResult, MonteCarloScanResult, MonteCarloSimulator
from nickelsim.montecarlo.parallel_tempering import (
    ParallelTemperingResult,
    ParallelTemperingSimulator,
    geometric_temperature_ladder,
)
from nickelsim.spectroscopy.fft_sqw import (
    DynamicalStructureFactorResult,
    compute_dynamical_structure_factor,
    compute_static_structure_factor,
)
from nickelsim.spectroscopy.kpath import KPath, square_2d_path
from nickelsim.spectroscopy.lswt import LSWTResult, LSWTSolver
from nickelsim.spin.llg import LLGSimulator, SpinDynamicsResult
from nickelsim.spin.spin_lattice import SpinLatticeResult, SpinLatticeSimulator
from nickelsim.structure.crystal import Material
from nickelsim.visualization.plots import (
    plot_dynamical_structure_factor,
    plot_lswt_spectrum,
    plot_mc_thermodynamics,
)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        return dict(yaml.safe_load(text))
    except ImportError:
        from ruamel.yaml import YAML
        loader = YAML(typ="safe")
        return dict(loader.load(text))


@dataclass
class SimulationResult:
    """Unified simulation result container supporting `structure_factor()` and `plot()`."""

    mode: str
    model: SpinHamiltonian
    raw_result: (
        LSWTResult
        | SpinDynamicsResult
        | SpinLatticeResult
        | MonteCarloResult
        | MonteCarloScanResult
        | ParallelTemperingResult
    )
    kpath: KPath | None = None
    _cached_sqw: DynamicalStructureFactorResult | np.ndarray | None = None

    def structure_factor(
        self,
        omega_grid: np.ndarray | None = None,
        fwhm_mev: float = 4.0,
        window: str = "hann",
    ) -> Any:
        """Return dynamical or static structure factor for the completed simulation."""
        if self.mode == "lswt":
            assert isinstance(self.raw_result, LSWTResult)
            if omega_grid is None:
                e_max = max(float(np.max(self.raw_result.energies_mev)) * 1.15, 10.0)
                omega_grid = np.linspace(0.0, e_max, 200)
            return self.raw_result.broadened_spectrum(omega_grid, fwhm_mev=fwhm_mev)

        if self.mode in ("llg", "spin_lattice"):
            traj = (
                self.raw_result.trajectory
                if isinstance(self.raw_result, SpinDynamicsResult)
                else self.raw_result.spin_trajectory
            )
            if traj is None:
                raise RuntimeError("Simulation was run with store_trajectory=False.")
            if self.kpath is None:
                lx = self.raw_result.final_spins.shape[0]
                q_pts = np.column_stack(
                    [np.linspace(0.0, 0.5, max(lx // 2 + 1, 2)), np.zeros(max(lx // 2 + 1, 2)), np.zeros(max(lx // 2 + 1, 2))]
                )
            else:
                q_pts = self.kpath.q_rlu
            self._cached_sqw = compute_dynamical_structure_factor(
                traj,
                self.raw_result.dt_samp_ps,
                self.model.material,
                q_rlu=q_pts,
                window=window,
            )
            return self._cached_sqw

        if self.mode == "mc":
            if isinstance(self.raw_result, MonteCarloResult):
                spins = self.raw_result.final_spins
            else:
                spins = self.raw_result.results[-1].final_spins
            return compute_static_structure_factor(spins, self.model.material)

        if self.mode == "pt":
            assert isinstance(self.raw_result, ParallelTemperingResult)
            return compute_static_structure_factor(self.raw_result.scan.results[0].final_spins, self.model.material)

        raise ValueError(f"Unsupported mode '{self.mode}'")

    def plot(
        self,
        save_path: str | Path | None = None,
        fwhm_mev: float = 4.0,
    ) -> tuple[Any, Any]:
        """Generate a summary scientific plot for the simulation result."""
        if self.mode == "lswt":
            assert isinstance(self.raw_result, LSWTResult)
            return plot_lswt_spectrum(self.raw_result, fwhm_mev=fwhm_mev, save_path=save_path)
        if self.mode in ("llg", "spin_lattice"):
            sqw = self._cached_sqw if isinstance(self._cached_sqw, DynamicalStructureFactorResult) else self.structure_factor()
            return plot_dynamical_structure_factor(
                sqw,
                kpath_distance=self.kpath.distance if self.kpath is not None else None,
                tick_positions=self.kpath.tick_positions if self.kpath is not None else None,
                tick_labels=self.kpath.tick_labels if self.kpath is not None else None,
                save_path=save_path,
            )
        if self.mode == "pt":
            assert isinstance(self.raw_result, ParallelTemperingResult)
            return plot_mc_thermodynamics(self.raw_result.scan, save_path=save_path)
        if self.mode == "mc":
            if isinstance(self.raw_result, MonteCarloScanResult):
                return plot_mc_thermodynamics(self.raw_result, save_path=save_path)
            raise ValueError("Single-temperature MC result has no scan curve to plot; pass temperatures list.")
        raise ValueError(f"Unsupported mode '{self.mode}'")


class Simulation:
    """Unified simulation driver supporting LSWT, LLG spin dynamics, and CPU Monte Carlo."""

    def __init__(
        self,
        model: SpinHamiltonian,
        mode: str = "lswt",
        backend: str = "auto",
        temperature: float = 0.0,
        kpath: KPath | None = None,
        supercell_size: tuple[int, int, int] = (8, 8, 1),
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.mode = mode.strip().lower()
        self.backend = resolve_backend(backend)
        self.temperature = float(temperature)
        self.kpath = kpath
        self.supercell_size = tuple(int(x) for x in supercell_size)
        self.kwargs = kwargs

    def run(self) -> SimulationResult:
        """Execute the configured simulation and return a `SimulationResult`."""
        if self.mode == "lswt":
            eff_model = self.model
            # If a primitive cell with intra-sublattice AFM couplings was supplied without explicit
            # ground state, automatically expand to the sqrt(2)xsqrt(2) magnetic cell.
            if "ground_state_sublattices" not in self.kwargs and eff_model.has_intra_sublattice_afm_inplane():
                eff_model = eff_model.to_magnetic_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]))

            kpath = self.kpath
            if kpath is None:
                sc_mat = eff_model.material.metadata.get("supercell_matrix")
                kpath = square_2d_path(
                    n_per_segment=int(self.kwargs.get("n_per_segment", 40)),
                    supercell_matrix=sc_mat,
                    reciprocal_lattice=self.model.material.reciprocal_lattice,
                )
            solver = LSWTSolver(
                eff_model,
                ground_state_sublattices=self.kwargs.get("ground_state_sublattices"),
            )
            res = solver.solve(kpath, temperature_K=self.temperature)
            return SimulationResult(mode="lswt", model=eff_model, raw_result=res, kpath=kpath)

        if self.mode == "llg":
            if self.backend == "jax":
                from nickelsim.backends.jax_backend import JAXLLGSimulator

                if self.temperature > 0.0:
                    raise NotImplementedError("JAXLLGSimulator supports deterministic T=0 LLG; use CPU backend for T>0 stochastic LLG.")
                sim_j = JAXLLGSimulator(
                    self.model,
                    supercell_size=self.supercell_size,
                    dt_ps=float(self.kwargs.get("dt_ps", 0.002)),
                    damping=float(self.kwargs.get("damping", 0.0)),
                    initial_spins=self.kwargs.get("initial_spins"),
                )
                res = sim_j.run(
                    n_steps=int(self.kwargs.get("n_steps", 2000)),
                    sample_interval=int(self.kwargs.get("sample_interval", 5)),
                    store_trajectory=bool(self.kwargs.get("store_trajectory", True)),
                )
                return SimulationResult(mode="llg", model=self.model, raw_result=res, kpath=self.kpath)

            sim = LLGSimulator(
                self.model,
                supercell_size=self.supercell_size,
                dt_ps=float(self.kwargs.get("dt_ps", 0.002)),
                damping=float(self.kwargs.get("damping", 0.01 if self.temperature > 0 else 0.0)),
                temperature_K=self.temperature,
                seed=int(self.kwargs.get("seed", 42)),
                initial_spins=self.kwargs.get("initial_spins"),
            )
            n_therm = int(self.kwargs.get("n_therm", 200 if self.temperature > 0 else 0))
            if n_therm > 0:
                sim.thermalize(n_therm)
            res = sim.run(
                n_steps=int(self.kwargs.get("n_steps", 2000)),
                sample_interval=int(self.kwargs.get("sample_interval", 5)),
                store_trajectory=bool(self.kwargs.get("store_trajectory", True)),
            )
            return SimulationResult(mode="llg", model=self.model, raw_result=res, kpath=self.kpath)

        if self.mode == "spin_lattice":
            sim_sl = SpinLatticeSimulator(
                self.model,
                supercell_size=self.supercell_size,
                dt_ps=float(self.kwargs.get("dt_ps", 0.002)),
                k_spring_mev_a2=float(self.kwargs.get("k_spring_mev_a2", 500.0)),
                k_onsite_mev_a2=float(self.kwargs.get("k_onsite_mev_a2", 200.0)),
                magnetoelastic_exponent=float(self.kwargs.get("magnetoelastic_exponent", 10.0)),
                spin_damping=float(self.kwargs.get("spin_damping", 0.0)),
                lattice_damping=float(self.kwargs.get("lattice_damping", 0.0)),
                initial_spins=self.kwargs.get("initial_spins"),
                initial_displacements=self.kwargs.get("initial_displacements"),
                initial_velocities=self.kwargs.get("initial_velocities"),
            )
            res_sl = sim_sl.run(
                n_steps=int(self.kwargs.get("n_steps", 1000)),
                sample_interval=int(self.kwargs.get("sample_interval", 5)),
                store_trajectory=bool(self.kwargs.get("store_trajectory", True)),
            )
            return SimulationResult(mode="spin_lattice", model=self.model, raw_result=res_sl, kpath=self.kpath)

        if self.mode == "pt":
            temps = self.kwargs.get("temperatures")
            if temps is None:
                t_min = float(self.kwargs.get("t_min", max(self.temperature * 0.5, 5.0)))
                t_max = float(self.kwargs.get("t_max", max(self.temperature * 1.5, 50.0)))
                n_rep = int(self.kwargs.get("n_replicas", 8))
                temps = geometric_temperature_ladder(t_min, t_max, n_rep)
            pt = ParallelTemperingSimulator(
                self.model,
                temperatures_K=temps,
                supercell_size=self.supercell_size,
                spin_type=str(self.kwargs.get("spin_type", "heisenberg")),
                seed=int(self.kwargs.get("seed", 42)),
                n_overrelax=int(self.kwargs.get("n_overrelax", 2)),
                swap_interval=int(self.kwargs.get("swap_interval", 2)),
                use_numba=(self.backend != "numpy"),
            )
            res_pt = pt.run(
                n_therm=int(self.kwargs.get("n_therm", 400)),
                n_measure=int(self.kwargs.get("n_measure", 800)),
                thin=int(self.kwargs.get("thin", 1)),
            )
            return SimulationResult(mode="pt", model=self.model, raw_result=res_pt, kpath=self.kpath)

        if self.mode == "mc":
            mc = MonteCarloSimulator(
                self.model,
                supercell_size=self.supercell_size,
                spin_type=str(self.kwargs.get("spin_type", "heisenberg")),
                seed=int(self.kwargs.get("seed", 42)),
                n_overrelax=int(self.kwargs.get("n_overrelax", 2)),
            )
            temps = self.kwargs.get("temperatures")
            if temps is not None:
                res = mc.scan_temperatures(
                    temps,
                    n_therm=int(self.kwargs.get("n_therm", 800)),
                    n_measure=int(self.kwargs.get("n_measure", 1600)),
                )
            else:
                res = mc.run_temperature(
                    temperature_K=self.temperature,
                    n_therm=int(self.kwargs.get("n_therm", 800)),
                    n_measure=int(self.kwargs.get("n_measure", 1600)),
                )
            return SimulationResult(mode="mc", model=self.model, raw_result=res, kpath=self.kpath)

        raise ValueError(
            f"Unknown simulation mode '{self.mode}'. Expected 'lswt', 'llg', 'mc', 'pt', or 'spin_lattice'."
        )


def run_from_yaml(config_path: str | Path) -> SimulationResult:
    """Load and execute a YAML simulation configuration."""
    cfg_path = Path(config_path)
    cfg = _load_yaml(cfg_path)

    mat_cfg = cfg["material"]
    if "cif" in mat_cfg:
        cif_path = Path(mat_cfg["cif"])
        if not cif_path.is_absolute():
            # Resolve relative to config file first, then repo root
            cand = cfg_path.parent / cif_path
            if cand.exists():
                cif_path = cand
            else:
                cif_path = Path(__file__).resolve().parents[3] / cif_path
        material = Material.from_cif(cif_path, data_category=mat_cfg.get("data_category"))
    elif "preset" in mat_cfg:
        from nickelsim.structure import presets
        preset_fn = getattr(presets, mat_cfg["preset"])
        material = preset_fn(**mat_cfg.get("params", {}))
    else:
        raise ValueError("YAML 'material' block must specify 'cif' or 'preset'.")

    ham_cfg = cfg["hamiltonian"]
    model = SpinHamiltonian.from_parameters(
        material,
        exchange_parameters=ham_cfg["exchange_parameters"],
        anisotropy=ham_cfg.get("anisotropy"),
        magnetic_field=ham_cfg.get("magnetic_field", (0.0, 0.0, 0.0)),
        data_category=ham_cfg.get("data_category"),
        reference=ham_cfg.get("reference"),
    )

    sim_cfg = cfg.get("simulation", {})
    mode = sim_cfg.get("mode", "lswt")
    backend = sim_cfg.get("backend", "auto")
    temperature = sim_cfg.get("temperature", 0.0)
    supercell = tuple(sim_cfg.get("supercell_size", (8, 8, 1)))
    extra = {k: v for k, v in sim_cfg.items() if k not in {"mode", "backend", "temperature", "supercell_size", "output_plot"}}

    sim = Simulation(
        model,
        mode=mode,
        backend=backend,
        temperature=temperature,
        supercell_size=supercell,
        **extra,
    )
    res = sim.run()

    if "output_plot" in sim_cfg:
        out_p = Path(sim_cfg["output_plot"])
        if not out_p.is_absolute():
            out_p = Path.cwd() / out_p
        res.plot(save_path=out_p)
    return res
