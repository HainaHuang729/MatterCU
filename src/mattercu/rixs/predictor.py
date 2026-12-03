"""Unified A/B/C RIXS prediction engine combining local multiplet, collective response, UQ, and instrument response."""

from __future__ import annotations

import csv
import hashlib
import json
from tempfile import TemporaryDirectory
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from mattercu.contracts._hdf5 import require_h5py
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
    validate_prediction_config,
)
from mattercu.contracts.quantum_solver import MemoryBudgetExceededError, ProfiledQuantumSolver, sample_rng, SEED_SCHEME
from mattercu.electronic.abinitio_params import MissingMicroscopicParameterError
from mattercu.contracts.rixs_channels import PhononCouplingData, ScanCondition, bin_edges_from_centers
from mattercu.hamiltonian.spin import ExchangeBond, SpinHamiltonian
from mattercu.quantum.cluster_multiplet import EigenstateKH, NiOClusterRIXSModel
from mattercu.quantum.fock_problem import build_fock_problem
from mattercu.backends.fock import build_fock_solver
from mattercu.quantum.ni2o11_cluster import (
    HAS_EDRIXS as HAS_NI2O11_EDRIXS,
    Ni2O11ClusterModel,
    build_ni2o11_config_from_parameters,
)
from mattercu.quantum.schur_embedding import DirectLanczosRIXSSolver, FeshbachSchurSolver
from mattercu.rixs.edrixs_interface import (
    HAS_EDRIXS,
    EDRIXSConfig,
    run_edrixs_spectrum,
)
from mattercu.rixs.literature_library import (
    LiteratureLibrary,
    calibrate_from_reference_material,
)
from mattercu.rixs import forward
from mattercu.inference.sample_constraints import (
    SampleConstraintResult,
    SampleObservable,
    SampleObservations,
    constrain_parameters_from_sample,
)
from mattercu.contracts.schemas import RIXSSpectrum
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.spectroscopy.scattering import convolve_resolution
from mattercu.structure import presets
from mattercu.structure.crystal import Material


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _resolve_material(config: PredictionConfig, extra_assumptions: list[str] | None = None) -> Material:
    """Resolve `Material` preset or explicit CIF/POSCAR path with optional pressure scaling."""
    if config.structure_path is not None:
        p = Path(config.structure_path)
        if p.suffix.lower() == ".cif":
            mat = Material.from_cif(p)
        else:
            mat = Material.from_poscar(p)
    else:
        preset_map = {
            "la3ni2o7": presets.la3ni2o7,
            "ndnio2": presets.ndnio2,
            "prnio2": presets.prnio2,
            "smnio2": presets.smnio2,
            "la4ni3o10": presets.la4ni3o10,
            "la2cuo4": presets.la2cuo4,
            "srcuo2": presets.srcuo2,
            "sco": presets.srcuo2,
            "slco": presets.slco,
        }
        key = config.material.lower().replace("-", "").replace("_", "")
        if key not in preset_map:
            raise ValueError(f"Unknown material preset '{config.material}'. Provide structure_path.")
        mat = preset_map[key]()

    if abs(float(config.pressure_gpa)) > 1e-9:
        if "bulk_modulus_gpa" in config.parameters:
            b0_gpa = float(config.parameters["bulk_modulus_gpa"].value)
        else:
            b0_gpa = 160.0
            if extra_assumptions is not None:
                extra_assumptions.append("pressure_bulk_modulus_160gpa_approx")
        scale = float(max(1.0 - float(config.pressure_gpa) / (3.0 * b0_gpa), 0.90))
        mat = Material(
            lattice=mat.lattice * scale,
            sites=mat.sites,
            name=f"{mat.name}_{config.pressure_gpa:.1f}GPa",
            metadata={**mat.metadata, "pressure_gpa": float(config.pressure_gpa), "bulk_modulus_gpa": b0_gpa},
        )
    return mat


def _build_afm_spin_hamiltonian(
    mat: Material,
    j_mev: float,
    j_parallel_mev: float | None = None,
    *,
    strict_physics: bool = False,
    extra_assumptions: list[str] | None = None,
) -> SpinHamiltonian:
    """Reuse MatterCU's validated bilayer/square Heisenberg models tailored to lattice params."""
    ni_indices = [i for i, s in enumerate(mat.sites) if s.species == "Ni"]
    vertical = []
    in_plane = float(j_mev)
    if len(ni_indices) >= 2:
        if j_parallel_mev is None:
            if strict_physics:
                raise MissingMicroscopicParameterError(
                    "strict_physics=True forbids empirical bilayer J_parallel = max(0.08*J_perp, 2.5 meV); "
                    "provide TB2J exchange.out or explicit 'j_parallel_mev'."
                )
            j_par = max(0.08 * float(j_mev), 2.5)
            if extra_assumptions is not None:
                extra_assumptions.append("empirical_bilayer_j_parallel_0p08_ratio")
        else:
            j_par = float(j_parallel_mev)
        in_plane = j_par
        sites = mat.magnetic_frac_coords()
        for a, ra in enumerate(sites):
            above = [(rb[2]-ra[2], b) for b, rb in enumerate(sites)
                     if np.allclose(ra[:2], rb[:2]) and rb[2] > ra[2]]
            if above:
                _, b = min(above)
                vertical.append(ExchangeBond(a, b, (0, 0, 0), j_mev*np.eye(3), "J_perp"))
    return SpinHamiltonian.from_square_planes(mat, in_plane, interlayer_bonds=vertical)


class _Ni2O11SolverAdapter:
    """Adapts `Ni2O11ClusterModel` to `QuantumSolverProtocol` inside `UnifiedRIXSPredictor`."""

    def __init__(
        self,
        model: Ni2O11ClusterModel,
        *,
        geometry: RIXSGeometry,
        edrixs_backend: str = "scipy",
        max_ligand_holes: int | None = None,
        max_memory_mb: float = 2048,
        max_krylov_steps: int = 96,
        n_init_states: int = 8,
        crystal_field_hole_ev: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        self.model = model
        self.geometry = geometry
        self.edrixs_backend = str(edrixs_backend)
        self.max_ligand_holes = max_ligand_holes
        self.crystal_field_ev = (
            np.asarray(crystal_field_hole_ev, dtype=np.float64)
            if crystal_field_hole_ev is not None
            else np.asarray([0.35, 1.45, 1.45, 0.0, 1.30], dtype=np.float64)
        )
        self._solver = model.projected_solver(
            backend=edrixs_backend, max_ligand_holes=max_ligand_holes, max_memory_mb=max_memory_mb,
            max_krylov_steps=max_krylov_steps, n_init_states=n_init_states)

    def estimate_memory_budget(self, max_memory_mb=2048.):
        return self.model.estimate_memory_budget(max_memory_mb)

    def solver_diagnostics(self):
        return replace(self._solver.solver_diagnostics(), backend="edrixs_ni2o11")

    def compute_xas(self, ominc_ev, eps_in, temperature_k=300.):
        return self._solver.compute_xas(ominc_ev, eps_in, temperature_k=temperature_k)

    def compute_rixs_2d(self, ominc_ev, eloss_ev, eps_in, eps_out, intrinsic_fwhm_ev=0.03,
                        temperature_k=300., exclude_gs_manifold_dim=0, energy_cutoff_ev=None,
                        *, outgoing_aggregation="mean", bin_integrals=False, exclude_pp_only=False):
        return self._solver.compute_rixs_2d(
            ominc_ev, eloss_ev, eps_in, eps_out, intrinsic_fwhm_ev=intrinsic_fwhm_ev,
            temperature_k=temperature_k, exclude_gs_manifold_dim=exclude_gs_manifold_dim,
            energy_cutoff_ev=energy_cutoff_ev, outgoing_aggregation=outgoing_aggregation,
            bin_integrals=bin_integrals, exclude_pp_only=exclude_pp_only)


def _sample_parameter_overrides(
    cfg: PredictionConfig,
    rng: np.random.Generator,
    scalar_unc_params: list[str],
    vector_unc_params: list[str],
    *,
    zero_variance: bool = False,
) -> dict[str, Any]:
    """Draw correlated/vector/scalar UQ parameter overrides from `cfg.parameters` and optional covariance."""
    pos_keys = frozenset(
        {
            "U_dd_ev",
            "JH_dd_ev",
            "F2_dd_ev",
            "F4_dd_ev",
            "F0_dp_ev",
            "F2_dp_ev",
            "G1_dp_ev",
            "G3_dp_ev",
            "zeta_3d_ev",
            "zeta_2p_ev",
            "t_perp_ev",
            "v_pd_mean_ev",
            "j_exch_mev",
            "j_parallel_mev",
        }
    )
    ov: dict[str, Any] = {}
    if zero_variance:
        return ov

    covered_names: set[str] = set()
    cov_spec = cfg.uncertainty.parameter_covariance
    if cov_spec:
        names = [str(n) for n in cov_spec["names"]]
        cov = np.asarray(cov_spec["cov"], dtype=np.float64)
        if cov.shape != (len(names), len(names)):
            raise ValueError(f"parameter_covariance shape {cov.shape} mismatches names length {len(names)}.")
        sym_cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(sym_cov)
        eigvals = np.maximum(eigvals, 0.0)
        delta = eigvecs @ (np.sqrt(eigvals) * rng.standard_normal(len(names)))
        for name, dval in zip(names, delta):
            if "[" in name and name.endswith("]"):
                base, idx_str = name[:-1].split("[", 1)
                idx = int(idx_str)
                cur = np.asarray(ov.get(base, cfg.parameters[base].value), dtype=np.float64).copy()
                cur[idx] += float(dval)
                ov[base] = cur.tolist()
                covered_names.add(base)
            else:
                base_val = float(cfg.parameters[name].value) + float(dval)
                ov[name] = max(base_val, 0.02) if name in pos_keys else base_val
                covered_names.add(name)

    for pname in scalar_unc_params:
        if pname in covered_names:
            continue
        spec = cfg.parameters[pname]
        val = float(spec.value) + float(spec.uncertainty) * float(rng.standard_normal())
        ov[pname] = max(val, 0.02) if pname in pos_keys else val

    for pname in vector_unc_params:
        if pname in covered_names:
            continue
        spec = cfg.parameters[pname]
        arr = np.asarray(spec.value, dtype=np.float64).copy()
        arr = arr + float(spec.uncertainty) * rng.standard_normal(arr.shape)
        ov[pname] = arr.tolist()

    return ov


@dataclass
class RIXSPredictionResult:
    """Unified output container for A/B/C RIXS predictions with UQ and full provenance."""

    mode: str
    evaluation_class: str
    material: str
    edge: str
    ominc_ev: np.ndarray
    eloss_ev: np.ndarray
    xas_intrinsic: np.ndarray
    xas_instrument: np.ndarray
    rixs_map_intrinsic: np.ndarray
    rixs_map_instrument: np.ndarray
    fixed_ein_slices: dict[float, np.ndarray]
    q_scan: RIXSSpectrum | None
    polarization_scan: dict[str, np.ndarray]
    peak_table: list[dict[str, Any]]
    uq_bands: dict[str, Any]
    model_discrepancy: dict[str, Any]
    channel_breakdown: dict[str, Any]
    missing_channels: list[str]
    assumptions_used: list[str]
    provenance_report: dict[str, Any]
    parameters: dict[str, dict[str, Any]]
    sample_constraint_result: SampleConstraintResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    scan_conditions: tuple[ScanCondition, ...] = ()
    intrinsic_spectrum: np.ndarray | None = None
    instrument_spectrum: np.ndarray | None = None
    channel_sources: dict = field(default_factory=dict)
    truncations: list[str] = field(default_factory=list)
    channel_spectra: dict[str, np.ndarray] = field(default_factory=dict)
    loss_edges_ev: np.ndarray | None = None

    def to_npz(self, path: str | Path) -> Path:
        """Write scan arrays, channel spectra and UQ bands alongside their JSON provenance."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: v for name, v in vars(self).items() if isinstance(v, np.ndarray)}
        arrays.update({"channel_" + k: v for k, v in self.channel_spectra.items()})
        arrays.update({"uq_" + k: v for k, v in self.uq_bands.items() if isinstance(v, np.ndarray)})
        summary = {k: v for k, v in self.uq_bands.items() if not isinstance(v, np.ndarray)}
        with p.open("wb") as stream:
            np.savez(stream, **arrays, uq_summary=json.dumps(summary), metadata=json.dumps(self.metadata),
                     scan_conditions=json.dumps([s.to_dict() for s in self.scan_conditions]))
        return p

    def to_hdf5(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        h5py = require_h5py()
        with h5py.File(p, "w") as f:
            f.create_dataset("ominc_ev", data=self.ominc_ev)
            f.create_dataset("eloss_ev", data=self.eloss_ev)
            f.create_dataset("xas_intrinsic", data=self.xas_intrinsic)
            f.create_dataset("xas_instrument", data=self.xas_instrument)
            f.create_dataset("rixs_map_intrinsic", data=self.rixs_map_intrinsic)
            f.create_dataset("rixs_map_instrument", data=self.rixs_map_instrument)
            for key in ("intrinsic_spectrum", "instrument_spectrum", "loss_edges_ev"):
                if getattr(self, key) is not None:
                    f.create_dataset(key, data=getattr(self, key))
            uq = f.create_group("uq_bands")
            scalars = {}
            for key, value in self.uq_bands.items():
                if isinstance(value, np.ndarray):
                    uq.create_dataset(key, data=value)
                    if key in ("low_68", "high_68", "low_95", "high_95"):
                        f["uq_"+key] = uq[key]
                else:
                    scalars[key] = value
            uq.attrs["summary"] = json.dumps(scalars)
            ch = f.create_group("channel_spectra")
            for key, value in self.channel_spectra.items():
                ch.create_dataset(key, data=value)
            if self.q_scan is not None:
                q = f.create_group("q_scan")
                for key, value in vars(self.q_scan).items():
                    if isinstance(value, np.ndarray):
                        q.create_dataset(key, data=value)
                    else:
                        q.attrs[key] = json.dumps(value)
            if self.sample_constraint_result is not None:
                group = f.create_group("sample_constraint")
                for key, value in vars(self.sample_constraint_result).items():
                    if isinstance(value, np.ndarray):
                        group.create_dataset(key, data=value)
                    else:
                        group.attrs[key] = json.dumps(value)
            for key in ("parameters", "metadata", "channel_sources", "truncations", "assumptions_used"):
                f.create_dataset(key+"_json", data=json.dumps(getattr(self, key)))
            f.create_dataset("scan_conditions_json", data=json.dumps([s.to_dict() for s in self.scan_conditions]))
            for pol, spec in self.polarization_scan.items():
                f.create_dataset(f"pol_{pol}", data=np.asarray(spec, dtype=np.float64))
            f.attrs["mode"] = self.mode
            f.attrs["evaluation_class"] = self.evaluation_class
            f.attrs["material"] = self.material
            f.attrs["edge"] = self.edge
            f.attrs["provenance_json"] = json.dumps(self.provenance_report)
            f.attrs["peak_table_json"] = json.dumps(self.peak_table)
            f.create_dataset("channel_breakdown_json", data=json.dumps(self.channel_breakdown))
            f.attrs["model_discrepancy_json"] = json.dumps(self.model_discrepancy)
            f.attrs["missing_channels_json"] = json.dumps(self.missing_channels)
        return p

    @classmethod
    def from_hdf5(cls, path: str | Path):
        """Load both condition-resolved predictions and legacy map-only files."""
        h5py = require_h5py()
        with h5py.File(path, "r") as f:
            def read_json(key, default):
                name = key+"_json"
                if name in f:
                    return json.loads(f[name][()])
                return json.loads(f.attrs[name]) if name in f.attrs else default

            def read_group(name):
                g = f[name]
                return {**{k: v[()] for k, v in g.items()}, **{k: json.loads(v) for k, v in g.attrs.items()}}

            values = {k: f[k][()] for k in ("ominc_ev", "eloss_ev", "xas_intrinsic", "xas_instrument",
                                              "rixs_map_intrinsic", "rixs_map_instrument")}
            uq = {k[3:]: v[()] for k, v in f.items() if k.startswith("uq_") and isinstance(v, h5py.Dataset)}
            if "uq_bands" in f:
                uq = read_group("uq_bands")
                uq.update(uq.pop("summary"))
            return cls(
                **{k: str(f.attrs[k]) for k in ("material", "edge", "mode", "evaluation_class")},
                **values, uq_bands=uq,
                intrinsic_spectrum=f["intrinsic_spectrum"][()] if "intrinsic_spectrum" in f else values["rixs_map_intrinsic"],
                instrument_spectrum=f["instrument_spectrum"][()] if "instrument_spectrum" in f else values["rixs_map_instrument"],
                loss_edges_ev=f["loss_edges_ev"][()] if "loss_edges_ev" in f else None,
                fixed_ein_slices={round(float(e), 4): v for e, v in zip(values["ominc_ev"], values["rixs_map_instrument"])},
                q_scan=RIXSSpectrum(**read_group("q_scan")) if "q_scan" in f else None,
                polarization_scan={k[4:]: v[()] for k, v in f.items() if k.startswith("pol_")},
                sample_constraint_result=SampleConstraintResult(**read_group("sample_constraint")) if "sample_constraint" in f else None,
                scan_conditions=tuple(ScanCondition.from_dict(d) for d in read_json("scan_conditions", [])),
                channel_spectra=read_group("channel_spectra") if "channel_spectra" in f else {},
                provenance_report=read_json("provenance", {}),
                **{k: read_json(k, {}) for k in ("model_discrepancy", "channel_breakdown", "parameters", "metadata", "channel_sources")},
                **{k: read_json(k, []) for k in ("peak_table", "missing_channels", "assumptions_used", "truncations")})

    def to_csv(self, out_dir: str | Path) -> dict[str, Path]:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        map_csv = d / "rixs_2d_instrument.csv"
        with map_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["omega_in_ev", "eloss_ev", "intensity_intrinsic", "intensity_instrument"])
            for i, om in enumerate(self.ominc_ev):
                for j, el in enumerate(self.eloss_ev):
                    w.writerow([f"{om:.4f}", f"{el:.5f}", f"{self.rixs_map_intrinsic[i, j]:.6e}", f"{self.rixs_map_instrument[i, j]:.6e}"])

        slice_csv = d / "rixs_resonance_slice_uq.csv"
        keys = sorted(self.fixed_ein_slices.keys())
        target_om = float(self.ominc_ev[min(int(np.argmax(self.xas_instrument)), len(self.ominc_ev) - 1)])
        res_om = min(keys, key=lambda k: abs(k - target_om))
        res_slice = self.fixed_ein_slices[res_om]
        with slice_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["eloss_ev", "intensity_instrument", "low_68", "high_68", "low_95", "high_95"])
            for j, el in enumerate(self.eloss_ev):
                w.writerow([
                    f"{el:.5f}",
                    f"{res_slice[j]:.6e}",
                    f"{self.uq_bands['low_68'][j]:.6e}",
                    f"{self.uq_bands['high_68'][j]:.6e}",
                    f"{self.uq_bands['low_95'][j]:.6e}",
                    f"{self.uq_bands['high_95'][j]:.6e}",
                ])
        return {"map_csv": map_csv, "slice_csv": slice_csv}

    def plot_2d_map(self, path: str | Path) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
        im = axes[0].pcolormesh(self.eloss_ev, self.ominc_ev, self.rixs_map_instrument, shading="auto", cmap="inferno")
        fig.colorbar(im, ax=axes[0], label="Normalized intensity")
        axes[0].set_title(f"{self.material} {self.edge} ({self.mode})")
        axes[0].set_xlabel("Energy loss (eV)")
        axes[0].set_ylabel("Incident energy (eV)")

        keys = sorted(self.fixed_ein_slices.keys())
        target_om = float(self.ominc_ev[min(int(np.argmax(self.xas_instrument)), len(self.ominc_ev) - 1)])
        res_om = min(keys, key=lambda k: abs(k - target_om))
        sl = self.fixed_ein_slices[res_om]
        axes[1].fill_between(self.eloss_ev, self.uq_bands["low_95"], self.uq_bands["high_95"], color="#90cdf4", alpha=0.4, label="95% UQ")
        axes[1].fill_between(self.eloss_ev, self.uq_bands["low_68"], self.uq_bands["high_68"], color="#4299e1", alpha=0.5, label="68% UQ")
        axes[1].plot(self.eloss_ev, sl, color="#1a365d", lw=2.0, label=f"E_in={res_om:.2f} eV")
        axes[1].set_title(f"Resonance Slice ({self.evaluation_class})")
        axes[1].set_xlabel("Energy loss (eV)")
        axes[1].set_ylabel("Intensity (arb. u.)")
        axes[1].legend(frameon=False, fontsize=8.5)
        axes[1].grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        return p

    def write_report(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "material": self.material,
            "edge": self.edge,
            "mode": self.mode,
            "evaluation_class": self.evaluation_class,
            "provenance_report": self.provenance_report,
            "scan_conditions": [s.to_dict() for s in self.scan_conditions],
            "channel_sources": self.channel_sources, "truncations": self.truncations,
            "loss_edges_ev": self.loss_edges_ev.tolist() if self.loss_edges_ev is not None else None,
            "eloss_ev": self.eloss_ev.tolist(),
            "intrinsic_spectrum": np.asarray(self.intrinsic_spectrum).tolist(),
            "instrument_spectrum": np.asarray(self.instrument_spectrum).tolist(),
            "metadata": self.metadata,
            "assumptions_used": self.assumptions_used,
            "missing_channels": self.missing_channels,
            "channel_breakdown": self.channel_breakdown,
            "model_discrepancy": self.model_discrepancy,
            "peak_table": self.peak_table,
            "uq_summary": {"peak_std_mev": self.uq_bands.get("peak_std_mev")},
            "parameters": self.parameters,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p


class UnifiedRIXSPredictor:
    """Shared A/B/C Kramers-Heisenberg + collective response + UQ prediction engine."""

    def __init__(self, library: LiteratureLibrary | None = None, *, fock_solver_factory=build_fock_solver) -> None:
        self.fock_solver_factory = fock_solver_factory
        self.library = library or LiteratureLibrary()

    def _prepare_parameters(
        self,
        config: PredictionConfig,
        sample_observations: SampleObservations | None,
        *, build_electronic_model: bool = True,
    ) -> tuple[PredictionConfig, SampleConstraintResult | None]:
        from mattercu.electronic.abinitio_params import (
            MissingMicroscopicParameterError,
            assemble_ab_initio_rixs_parameters,
            get_atomic_edge_reference,
        )

        validate_prediction_config(config)
        cfg = PredictionConfig.from_dict(config.to_dict())

        if cfg.mode == "ab_initio" and build_electronic_model:
            req_core = ("crystal_field_hole_diag_ev", "U_dd_ev")
            if any(k not in cfg.parameters for k in req_core):
                assembled = assemble_ab_initio_rixs_parameters(
                    edge=cfg.edge,
                    workdir=cfg.abinitio_workdir,
                    dry_run=cfg.dry_run,
                    strict_physics=cfg.strict_physics,
                )
                for k, v in assembled.items():
                    cfg.parameters.setdefault(k, v)
        elif cfg.mode == "literature_constrained":
            if cfg.literature.reference_ids and not any(
                v.origin in ("literature_prior", "literature_reference_calibration", "target_spectrum_fit")
                for v in cfg.parameters.values()
            ):
                cfg = calibrate_from_reference_material(
                    cfg,
                    cfg.literature.reference_ids[0],
                    library=self.library,
                )

        # Fill fundamental atomic spin-orbit & core constants from HF table if unset;
        # under strict_physics=True forbid auto-filling heuristic 0.75 * HF Slater reductions.
        ref = get_atomic_edge_reference(cfg.edge)
        if not build_electronic_model:
            defaults_core = {}
        elif cfg.strict_physics:
            required_slater = ("F0_dp_ev", "F2_dd_ev", "F4_dd_ev", "F2_dp_ev", "G1_dp_ev", "G3_dp_ev")
            missing_slater = [
                k for k in required_slater
                if k not in cfg.parameters or cfg.parameters[k].empirical_fallback
            ]
            if missing_slater:
                raise MissingMicroscopicParameterError(
                    f"strict_physics=True forbids silent 0.75*HF Slater reduction or empirical fallbacks; "
                    f"missing/empirical {missing_slater}."
                )
            defaults_core = {
                "edge_energy_ev": (ref.atomic_edge_energy_ev, 1.5, False, ""),
                "zeta_2p_ev": (ref.zeta_2p_ev, 0.10, False, ""),
                "zeta_3d_ev": (ref.zeta_3d_ev, 0.015, False, ""),
                "core_hole_gamma_ev": (ref.core_hole_gamma_ev, 0.05, False, ""),
            }
        else:
            hf_note = "Unverified 0.75 atomic HF Slater reduction fallback (disabled in strict_physics)"
            defaults_core = {
                "edge_energy_ev": (ref.atomic_edge_energy_ev, 1.5, False, ""),
                "zeta_2p_ev": (ref.zeta_2p_ev, 0.10, False, ""),
                "zeta_3d_ev": (ref.zeta_3d_ev, 0.015, False, ""),
                "core_hole_gamma_ev": (ref.core_hole_gamma_ev, 0.05, False, ""),
                "F2_dd_ev": (0.75 * ref.F2_dd_hf_ev, 0.6, True, hf_note),
                "F4_dd_ev": (0.75 * ref.F4_dd_hf_ev, 0.4, True, hf_note),
                "F2_dp_ev": (0.75 * ref.F2_dp_hf_ev, 0.5, True, hf_note),
                "G1_dp_ev": (0.75 * ref.G1_dp_hf_ev, 0.4, True, hf_note),
                "G3_dp_ev": (0.75 * ref.G3_dp_hf_ev, 0.3, True, hf_note),
            }
        for pname, (val, unc, is_assump, pnote) in defaults_core.items():
            cfg.parameters.setdefault(
                pname,
                ParameterSpec(
                    value=val,
                    unit="eV",
                    origin="atomic_hartree_fock",
                    uncertainty=unc,
                    is_assumption=is_assump,
                    notes=pnote,
                ),
            )

        sample_res: SampleConstraintResult | None = None
        obs_obj = sample_observations
        if cfg.mode == "sample_constrained":
            if obs_obj is None and cfg.sample.observables:
                obs_obj = SampleObservations(
                    sample_id=f"{cfg.material}_sample",
                    observables=[SampleObservable(**o) for o in cfg.sample.observables],
                )
            if obs_obj is not None and obs_obj.observables:
                cfg, sample_res = constrain_parameters_from_sample(cfg, obs_obj)

        validate_prediction_config(cfg)
        return cfg, sample_res

    @staticmethod
    def _decode_complex_param(value: Any) -> np.ndarray:
        if isinstance(value, dict) and "real" in value:
            re_a = np.asarray(value["real"], dtype=np.float64)
            im_a = np.asarray(value.get("imag", np.zeros_like(re_a)), dtype=np.float64)
            return re_a + 1j * im_a
        return np.asarray(value, dtype=np.complex128)

    @staticmethod
    def _cluster_parameters(
        cfg: PredictionConfig,
        prov: dict[str, Any],
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = {k: v.value for k, v in cfg.parameters.items()}
        if overrides:
            p.update(overrides)

        if "crystal_field_hole_matrix_ev" in p:
            cf_mat = UnifiedRIXSPredictor._decode_complex_param(p["crystal_field_hole_matrix_ev"])
            # Propagate diagonal UQ shifts if crystal_field_hole_diag_ev was overridden
            if overrides and "crystal_field_hole_diag_ev" in overrides and "crystal_field_hole_diag_ev" in cfg.parameters:
                delta_d = np.asarray(overrides["crystal_field_hole_diag_ev"], dtype=np.float64) - np.asarray(
                    cfg.parameters["crystal_field_hole_diag_ev"].value, dtype=np.float64
                )
                cf_mat = cf_mat + np.diag(delta_d)
        else:
            cf_raw = p.get("crystal_field_hole_diag_ev", [0.35, 1.45, 1.45, 0.0, 1.30])
            cf_mat = np.asarray(cf_raw, dtype=np.complex128)

        edge_shift = float(cfg.literature.edge_shift_ev) if cfg.mode != "ab_initio" else 0.0
        if "v_pd_matrix_ev" in p:
            v_pd: Any = UnifiedRIXSPredictor._decode_complex_param(p["v_pd_matrix_ev"])
        else:
            v_pd = p.get("v_pd_mean_ev", p.get("v_pd_ev", [1.2, 0.7, 0.7, 1.5, 0.7]))

        lig_onsite = (
            UnifiedRIXSPredictor._decode_complex_param(p["ligand_onsite_matrix_ev"])
            if "ligand_onsite_matrix_ev" in p
            else None
        )
        local_rot = (
            np.asarray(p["local_frame_rotation"], dtype=np.float64)
            if "local_frame_rotation" in p
            else None
        )
        orb_unit = (
            UnifiedRIXSPredictor._decode_complex_param(p["orbital_basis_unitary"])
            if "orbital_basis_unitary" in p
            else None
        )

        return dict(
            model_type=cfg.channels.local_model_type,  # type: ignore[arg-type]
            crystal_field_ev=cf_mat,
            zeta_3d_ev=float(p["zeta_3d_ev"]),
            zeta_2p_ev=float(p["zeta_2p_ev"]),
            edge_energy_ev=float(p["edge_energy_ev"]) + edge_shift,
            gamma_ev=float(cfg.instrument.core_hole_gamma_ev),
            F0_dd_ev=float(p.get("U_dd_ev", 6.0)),
            F2_dd_ev=float(p["F2_dd_ev"]),
            F4_dd_ev=float(p["F4_dd_ev"]),
            F0_dp_ev=float(p.get("F0_dp_ev", 1.15 * float(p.get("U_dd_ev", 6.0)))),
            F2_dp_ev=float(p["F2_dp_ev"]),
            G1_dp_ev=float(p["G1_dp_ev"]),
            G3_dp_ev=float(p["G3_dp_ev"]),
            delta_ct_ev=float(p.get("delta_ct_ev", 2.5)),
            v_pd_ev=v_pd,
            ligand_onsite_ev=lig_onsite,
            local_frame_rotation=local_rot,
            orbital_basis_unitary=orb_unit,
            t_perp_ev=float(p.get("t_perp_ev", 0.65)),
            delta_apical_ev=float(p.get("delta_apical_ev", 2.0)),
            data_category=prov["data_category"],
            parameter_source=prov["parameter_source"],
            reference=cfg.reference,
        )

    @classmethod
    def _build_cluster_model(cls, cfg, prov, overrides=None):
        return NiOClusterRIXSModel(**cls._cluster_parameters(cfg, prov, overrides))

    def _build_local_solver(
        self,
        cfg: PredictionConfig,
        prov: dict[str, Any],
        geom: RIXSGeometry,
        overrides: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """Instantiate the configured quantum solver backend and check pre-flight memory budget."""
        backend = str(cfg.channels.quantum_backend)
        if backend == "matrix_free_fock":
            if cfg.channels.local_model_type == "ni2o11_40orb" or cfg.channels.use_external_edrixs:
                raise ValueError("External EDRIXS requires its own quantum backend")
            problem = build_fock_problem(**self._cluster_parameters(cfg, prov, overrides),
                                         temperature_k=cfg.temperature_k,
                                         manifold_dim=cfg.channels.exclude_local_gs_manifold_dim)
            solver = self.fock_solver_factory(problem, execution=cfg.channels.fock_execution,
                                              max_krylov_steps=cfg.channels.max_krylov_steps,
                                              max_memory_mb=cfg.channels.max_solver_memory_mb)
            return solver, solver
        if backend == "edrixs_ni2o11" or cfg.channels.local_model_type == "ni2o11_40orb":
            eff_params = dict(cfg.parameters)
            if overrides:
                for k, v in overrides.items():
                    if k in eff_params:
                        eff_params[k] = ParameterSpec(value=v, unit=eff_params[k].unit, origin=eff_params[k].origin)
                    else:
                        eff_params[k] = ParameterSpec(value=v)
            edge_shift = float(cfg.literature.edge_shift_ev) if cfg.mode != "ab_initio" else 0.0
            edge_e = float(
                eff_params["edge_energy_ev"].value if "edge_energy_ev" in eff_params else 853.0
            ) + edge_shift
            ev_cls = (
                "reproduction_or_calibration"
                if prov["evaluation_class"] == "reproduction_or_calibration"
                else "blind_prediction"
            )
            try:
                ni_cfg = build_ni2o11_config_from_parameters(
                    eff_params,
                    mode=cfg.mode,
                    strict_physics=cfg.strict_physics,
                    edge_energy_ev=edge_e,
                    core_hole_gamma_ev=float(cfg.instrument.core_hole_gamma_ev),
                    resolution_fwhm_mev=0.,
                    max_ligand_holes=cfg.channels.ni2o11_max_ligand_holes,
                    evaluation_class=ev_cls,  # type: ignore[arg-type]
                    data_category=prov["data_category"],
                    parameter_source=prov["parameter_source"],
                    reference=cfg.reference,
                )
            except ValueError as exc:
                raise MissingMicroscopicParameterError(str(exc)) from exc
            ni_model = Ni2O11ClusterModel(ni_cfg)
            budget = ni_model.estimate_memory_budget(float(cfg.channels.max_solver_memory_mb))
            if budget.exceeds_budget:
                raise MemoryBudgetExceededError(
                    f"Ni2O11 memory estimate {budget.estimated_memory_mb:.2f} MB exceeds cap {budget.max_memory_mb:.2f} MB."
                )
            if not HAS_NI2O11_EDRIXS:
                raise RuntimeError(
                    "Backend 'edrixs_ni2o11' requires external `edrixs`; never silently downgrading to single-site NiO6."
                )
            cf_val = eff_params.get("crystal_field_hole_diag_ev", ParameterSpec([0.35, 1.45, 1.45, 0.0, 1.30])).value
            adapter = _Ni2O11SolverAdapter(
                ni_model,
                geometry=geom,
                edrixs_backend=cfg.channels.ni2o11_edrixs_backend,
                max_ligand_holes=cfg.channels.ni2o11_max_ligand_holes,
                crystal_field_hole_ev=cf_val,
                max_krylov_steps=cfg.channels.max_krylov_steps,
                max_memory_mb=cfg.channels.max_solver_memory_mb,
                n_init_states=max(8, (cfg.channels.exclude_local_gs_manifold_dim or 0) + 1),
            )
            return adapter, None

        cluster = self._build_cluster_model(cfg, prov, overrides=overrides)
        if backend == "dense":
            solver: Any = cluster
        elif backend == "schur":
            solver = FeshbachSchurSolver.from_cluster_model(cluster)
        elif backend == "lanczos":
            solver = DirectLanczosRIXSSolver.from_cluster_model(
                cluster, default_max_steps=int(cfg.channels.max_krylov_steps)
            )
        else:
            raise ValueError(f"Unsupported quantum_backend '{backend}'")

        budget = solver.estimate_memory_budget(float(cfg.channels.max_solver_memory_mb))
        if budget.exceeds_budget:
            raise MemoryBudgetExceededError(
                f"Backend '{backend}' estimated memory {budget.estimated_memory_mb:.2f} MB "
                f"exceeds cap {budget.max_memory_mb:.2f} MB."
            )
        return solver, cluster

    @staticmethod
    def _external_atomic_solver(cfg, prov, cluster, geom, workdir):
        if cluster is None:
            raise MissingMicroscopicParameterError("The atomic EDRIXS driver requires an atomic Hamiltonian")
        ed = EDRIXSConfig(
            n_electrons=9 if "3d9" in cluster.model_type else 8,
            crystal_field_ev=-cluster.crystal_field_ev, zeta_3d_ev=cluster.zeta_3d_ev,
            zeta_2p_ev=cluster.zeta_2p_ev, edge_energy_ev=cluster.edge_energy_ev, gamma_ev=cluster.gamma_ev,
            ominc_ev=np.array([geom.omega_in_ev]), eloss_ev=np.array([0.]),
            data_category=prov["data_category"], parameter_source=prov["parameter_source"],
            **{k: getattr(cluster, k+"_ev") for k in ("F0_dd", "F2_dd", "F4_dd", "F0_dp", "F2_dp", "G1_dp", "G3_dp")})
        def load_eigensystem(directory):
            run_edrixs_spectrum(ed, geometry=geom, workdir=directory)
            with np.load(Path(directory) / "edrixs_output.npz") as arrays:
                return EigenstateKH(arrays["eigenvalues_initial_ev"], arrays["eigenvalues_intermediate_ev"],
                                    arrays["absorption_dipoles"], ed.gamma_ev)
        if workdir is not None:
            return load_eigensystem(workdir)
        with TemporaryDirectory() as directory:
            return load_eigensystem(directory)

    @staticmethod
    def _spin_hamiltonian(cfg, mat, eff_p, extra_assumptions):
        from mattercu.electronic.downfolding import HamiltonianBuilder
        from mattercu.electronic.tb2j import parse_tb2j_exchange

        tb_path = (
            Path(cfg.abinitio_workdir) / "05_tb2j" / "TB2J_results" / "exchange.out"
            if cfg.abinitio_workdir
            else None
        )
        if tb_path is not None and tb_path.exists():
            tb_data = parse_tb2j_exchange(tb_path)
            ham = HamiltonianBuilder.from_tb2j(mat, tb_data)
        else:
            if "j_exch_mev" in eff_p:
                j_mev = float(eff_p["j_exch_mev"])
            else:
                if cfg.strict_physics:
                    raise MissingMicroscopicParameterError(
                        "strict_physics=True forbids empirical 4*t^2/U superexchange fallback "
                        "when TB2J exchange.out and 'j_exch_mev' are absent."
                    )
                t_perp = float(eff_p.get("t_perp_ev", 0.65))
                u_ev = float(eff_p.get("U_dd_ev", 6.0))
                j_mev = (
                    1000.0 * (4.0 * (0.45 ** 2) / max(u_ev, 1.0))
                    if "327" not in mat.name
                    else 1000.0 * (4.0 * (t_perp ** 2) / max(u_ev, 1.0)) * 0.25
                )
                extra_assumptions.append("empirical_superexchange_4t2_over_u_fallback")
            j_par_mev = float(eff_p["j_parallel_mev"]) if "j_parallel_mev" in eff_p else None
            ham = _build_afm_spin_hamiltonian(
                mat,
                j_mev,
                j_parallel_mev=j_par_mev,
                strict_physics=cfg.strict_physics,
                extra_assumptions=extra_assumptions,
            )

        return ham

    def _evaluate_forward_state(self, cfg, prov, mat, *, conditions, channel_inputs,
                                phonon_bands, edrixs_workdir, overrides=None, legacy_grid=False):
        """Build one microscopic state and evaluate all its frozen observation coordinates."""
        geom = RIXSGeometry(float(np.mean(cfg.geometry.ominc_ev)), cfg.geometry.two_theta_deg,
                            cfg.geometry.theta_deg, cfg.geometry.phi_deg)
        if overrides and "core_hole_gamma_ev" in overrides:
            # UQ is a displacement about the configured instrumental core width.
            gamma = cfg.instrument.core_hole_gamma_ev + overrides["core_hole_gamma_ev"] - cfg.parameters["core_hole_gamma_ev"].value
            cfg = replace(cfg, instrument=replace(cfg.instrument, core_hole_gamma_ev=max(float(gamma), 1e-6)))
        eff_p = {k: v.value for k, v in cfg.parameters.items()}
        eff_p.update(overrides or {})
        supplied = channel_inputs(cfg, eff_p) if callable(channel_inputs) else channel_inputs
        data = (replace(supplied) if isinstance(supplied, forward.ForwardInputs)
                else forward.ForwardInputs(**(supplied or {})))
        solver, cluster = data.local_solver, data.cluster
        if solver is None and cluster is not None:
            solver = cluster
        if solver is None and (cfg.channels.include_local_multiplet or
                               (cfg.channels.include_collective_magnon and data.block_provider is None
                                and data.kh_blocks is None)):
            solver, cluster = self._build_local_solver(cfg, prov, geom, overrides=overrides)
        data.local_solver, data.cluster = solver, cluster
        extra = []
        if cfg.channels.use_external_edrixs:
            if HAS_EDRIXS:
                data.local_solver = self._external_atomic_solver(cfg, prov, cluster, geom, edrixs_workdir)
                solver = data.local_solver
                data.cluster = None  # external valence eigenbasis has its own projector
            elif not cfg.dry_run:
                raise RuntimeError("External edrixs package is not installed")
            else:
                extra.append("external_edrixs_unavailable_dry_run")
        if cfg.channels.include_collective_magnon and data.spin_hamiltonian is None and data.block_provider is None:
            data.spin_hamiltonian = self._spin_hamiltonian(cfg, mat, eff_p, extra)
        if isinstance(phonon_bands, PhononCouplingData) and data.phonon_coupling is None:
            data.phonon_coupling = phonon_bands
        elif phonon_bands is not None:
            data.phonon_bands = phonon_bands
        if (data.phonon_bands is not None and data.phonon_coupling is None and cfg.channels.include_collective_phonon
                and cfg.channels.phonon_elph_coupling_mev is None):
            extra.append("frequency_only_phonon_bands_without_core_excitation_vertex")
        parameter_hashes = {k: v.output_sha256 or v.input_sha256 for k, v in cfg.parameters.items()
                            if v.output_sha256 or v.input_sha256}
        if any(parameter_hashes[k] != data.input_hashes[k] for k in parameter_hashes.keys() & data.input_hashes.keys()):
            raise ProvenanceViolationError("Conflicting hashes for the same microscopic input")
        data.input_hashes = {**parameter_hashes, **data.input_hashes}
        eloss = np.asarray(cfg.geometry.eloss_ev, float)
        data.loss_centers_ev = eloss
        data.legacy_sampled_local = (legacy_grid and cfg.channels.include_local_multiplet
                                     and not cfg.channels.include_collective_magnon and not cfg.channels.include_collective_phonon
                                     and data.block_provider is None)
        def evaluate(conditions):
            if conditions is None:
                qlist = cfg.geometry.q_rlu_list
                qref = qlist[len(qlist)//2]
                base = ScanCondition(geom.omega_in_ev, qref, geom, cfg.geometry.crystal_orientation,
                                     cfg.geometry.pol_in, cfg.geometry.pol_out, cfg.temperature_k)
                grid = np.asarray(cfg.geometry.ominc_ev)
                anchor = grid[0]
                if solver is not None:
                    xas = solver.compute_xas(grid, forward.analysed_conditions(base)[0].polarizations()[0], cfg.temperature_k)
                    anchor = float(grid[np.argmax(xas)])
                rows = {}
                def append(energy, q, pol):
                    row = replace(base, ein_ev=float(energy), geometry=replace(geom, omega_in_ev=float(energy)),
                                  q_rlu=q, pol_in=pol)
                    rows.setdefault(json.dumps(row.to_dict(), sort_keys=True), row)
                for energy in grid:
                    for q in [qref, *qlist]:
                        append(energy, q, base.pol_in)
                for pol in ("pi", "sigma", "CL", "CR"):
                    append(anchor, qref, pol)
                conditions = tuple(rows.values())

            spectrum = forward.evaluate_scan(cfg, data, conditions, bin_edges_from_centers(eloss))
            scans = spectrum.scan_conditions
            def fixed(scan, varying):
                fields = scan.to_dict()
                if fields["geometry"]:
                    fields["geometry"].pop("omega_in_ev")
                for key in varying:
                    fields.pop(key)
                return fields
            def matching(scan, varying):
                ref = fixed(scan, varying)
                return [i for i, s in enumerate(scans) if fixed(s, varying) == ref]
            map_rows = matching(scans[0], ("ein_ev",))
            rows_by_energy = {scans[i].ein_ev: i for i in map_rows}
            map_rows = [rows_by_energy[e] for e in sorted(rows_by_energy)]
            grid = np.array([scans[i].ein_ev for i in map_rows])
            first = scans[map_rows[0]]
            ein = forward.analysed_conditions(first)[0].polarizations()[0]
            xas = solver.compute_xas(grid, ein, first.temperature_k) if solver is not None else np.zeros(len(grid))
            if solver is None:
                spectrum.missing_channels.append("xas")
                spectrum.channel_sources["xas"] = dict(status="missing", reason="No local XAS solver for the supplied channels")
            return dict(solver=solver, spectrum=spectrum, map_rows=map_rows, matching=matching,
                        xas_intrinsic=xas, grid=grid, extra_assumptions=extra, input_hashes=data.input_hashes)

        previous_reason = getattr(solver, "reason", None)
        accepted = getattr(solver, "accepted_emissions", 0)
        state = evaluate(conditions)
        if previous_reason is None and getattr(solver, "reason", None) and getattr(solver, "accepted_emissions", 0) > accepted:
            # Re-select the nominal resonance and replay all emitted channels on strict fallback.
            state = evaluate(conditions)
        return state

    def predict(
        self,
        config: PredictionConfig,
        sample_observations: SampleObservations | None = None,
        phonon_bands: Any | None = None,
        edrixs_workdir: str | Path | None = None,
        *, conditions: Sequence[ScanCondition] | None = None,
        channel_inputs: forward.ForwardInputs | dict | None = None,
        parameter_rng: np.random.Generator | None = None,
    ) -> RIXSPredictionResult:
        """Predict declared scans. The legacy energy map fixes all coordinates except E_in."""
        supplied = vars(channel_inputs) if isinstance(channel_inputs, forward.ForwardInputs) else channel_inputs
        supplied = supplied if isinstance(supplied, dict) else {}
        build_electronic = supplied.get("cluster") is None and supplied.get("local_solver") is None and (
            config.channels.include_local_multiplet or
            (config.channels.include_collective_magnon and supplied.get("block_provider") is None
             and supplied.get("kh_blocks") is None))
        cfg, sample_res = self._prepare_parameters(config, sample_observations, build_electronic_model=build_electronic)
        prov = validate_prediction_config(cfg)
        extra_assumptions = list(prov["assumptions_used"])
        mat = _resolve_material(cfg, extra_assumptions)
        legacy_grid = conditions is None
        if conditions is not None:
            conditions = tuple(ScanCondition.from_dict(c) if isinstance(c, dict) else c for c in conditions)
        args = dict(channel_inputs=channel_inputs, phonon_bands=phonon_bands,
                    edrixs_workdir=edrixs_workdir, legacy_grid=legacy_grid)
        scalar_unc_params = [
            k for k, v in sorted(cfg.parameters.items())
            if isinstance(v.value, (int, float)) and v.uncertainty > 0.0 and k not in ("edge_energy_ev", "scf_total_energy_ry")
        ]
        vector_unc_params = (
            [
                k for k, v in sorted(cfg.parameters.items())
                if isinstance(v.value, (list, tuple, np.ndarray)) and v.uncertainty > 0.0
            ]
            if cfg.uncertainty.vector_uncertainty_enabled
            else []
        )
        cov_names = list((cfg.uncertainty.parameter_covariance or {}).get("names", []))
        sampled_names = sorted(set(scalar_unc_params) | set(vector_unc_params) | {n.split("[")[0] for n in cov_names})

        # A manifest can evaluate one global sample as its own recoverable task.
        overrides = (_sample_parameter_overrides(cfg, parameter_rng, scalar_unc_params, vector_unc_params)
                     if parameter_rng is not None else None)
        nominal = self._evaluate_forward_state(cfg, prov, mat, conditions=conditions, overrides=overrides, **args)
        spec = nominal["spectrum"]
        scans = spec.scan_conditions
        solver = nominal["solver"]
        extra_assumptions.extend(nominal["extra_assumptions"])
        map_rows = nominal["map_rows"]
        ominc = nominal["grid"]
        eloss = np.asarray(cfg.geometry.eloss_ev)
        xas_intrinsic = nominal["xas_intrinsic"]
        xas_instrument = (convolve_resolution(ominc*1000, xas_intrinsic, cfg.instrument.resolution_fwhm_mev,
                                              cfg.instrument.resolution_kernel)
                          if len(ominc) > 1 else xas_intrinsic.copy())
        res_idx = int(np.argmax(xas_intrinsic))
        reference_row = map_rows[res_idx]
        reference = scans[reference_row]
        rixs_intrinsic = spec.intrinsic_spectrum[map_rows]
        if spec.legacy_local_density is not None:
            rixs_intrinsic = spec.legacy_local_density[map_rows]
        rixs_instrument = spec.instrument_spectrum[map_rows]
        select = nominal["matching"]
        pol_scan = {str(scans[i].pol_in): spec.instrument_spectrum[i] for i in select(reference, ("pol_in",))}
        q_rows = select(reference, ("q_rlu",))
        if legacy_grid:
            q_rows.sort(key=lambda i: cfg.geometry.q_rlu_list.index(scans[i].q_rlu.tolist()))
        qs = np.array([scans[i].q_rlu for i in q_rows])
        q_scan = RIXSSpectrum(qs, qs @ mat.reciprocal_lattice, eloss*1000, spec.instrument_spectrum[q_rows]/1000,
                              reference.ein_ev, str(reference.pol_in), str(reference.pol_out),
                              cfg.instrument.resolution_fwhm_mev,
                              geometry_info=reference.to_dict()["geometry"] or {},
                              metadata={"intensity_density_unit": "per_meV", "scan_rows": q_rows})
        fixed_slices = {round(float(om), 4): rixs_instrument[i].copy() for i, om in enumerate(ominc)}

        # Peak analysis on resonance slice
        res_slice = rixs_instrument[res_idx]
        pk_idx, _ = find_peaks(res_slice, prominence=0.03 * max(float(np.max(res_slice)), 1e-12))
        peak_table: list[dict[str, Any]] = []
        for idx in pk_idx:
            lo = max(idx - 3, 0)
            hi = min(idx + 4, len(eloss))
            area = float(trapezoid(res_slice[lo:hi], eloss[lo:hi]))
            e_val = float(eloss[idx])
            peak_table.append(
                {
                    "energy_ev": e_val,
                    "height": float(res_slice[idx]),
                    "area": area,
                    "channel": max(spec.channels, key=lambda k: spec.channels[k][reference_row, idx]),
                }
            )
        peak_table.sort(key=lambda r: r["height"], reverse=True)

        # Unified single-ForwardModel full-channel UQ (scalar, vector, correlated covariance)
        uq_slices: list[np.ndarray] = [res_slice.copy()]
        uq_maps: list[np.ndarray] = [spec.instrument_spectrum] if cfg.uncertainty.propagate_full_2d_uq else []
        uq_peaks: list[float] = [float(eloss[int(np.argmax(res_slice))])]

        n_mc_executed = 0
        unconverged_samples = []
        omitted_thermal_states = 0
        converged_mcse = False
        peak_mcse_mev = 0.0
        quantile_band_mcse = 0.0
        if parameter_rng is None and cfg.uncertainty.propagate_parameter_uq and sampled_names:
            n_budget = min(max(int(cfg.uncertainty.n_mc_samples), 4), max(int(cfg.uncertainty.max_mc_samples), 4))
            mcse_tol = float(cfg.uncertainty.mcse_tol_mev)
            q_tol = float(cfg.uncertainty.quantile_mcse_tol)
            for idx_mc in range(n_budget):
                rng = sample_rng(cfg.uncertainty.seed, idx_mc, 0)
                ov = _sample_parameter_overrides(cfg, rng, scalar_unc_params, vector_unc_params)
                draw = self._evaluate_forward_state(cfg, prov, mat, conditions=scans, overrides=ov, **args)
                if isinstance(draw["solver"], ProfiledQuantumSolver):
                    diag = draw["solver"].solver_diagnostics()
                    omitted_thermal_states = max(omitted_thermal_states, diag.omitted_thermal_states)
                    if not diag.converged:
                        unconverged_samples.append(idx_mc)
                drawn_spectrum = draw["spectrum"].instrument_spectrum
                d_slice = drawn_spectrum[reference_row]
                uq_slices.append(d_slice)
                if cfg.uncertainty.propagate_full_2d_uq:
                    uq_maps.append(drawn_spectrum)
                uq_peaks.append(float(eloss[int(np.argmax(d_slice))]))
                n_mc_executed = idx_mc + 1
                if n_mc_executed >= 24 and mcse_tol > 0.0:
                    mc_only = np.asarray(uq_peaks[1:], dtype=np.float64)
                    cur_mcse = float(np.std(mc_only, ddof=1) / np.sqrt(len(mc_only)) * 1000.0)
                    s_mc = np.vstack(uq_slices[1:])
                    half_n = len(s_mc) // 2
                    q_cur = np.percentile(s_mc, 97.5, axis=0) - np.percentile(s_mc, 2.5, axis=0)
                    q_prev = np.percentile(s_mc[:half_n], 97.5, axis=0) - np.percentile(s_mc[:half_n], 2.5, axis=0)
                    quantile_band_mcse = float(np.max(np.abs(q_cur - q_prev)))
                    if cur_mcse <= mcse_tol and quantile_band_mcse <= q_tol:
                        converged_mcse = True
                        break

        if len(uq_peaks) > 2:
            mc_arr = np.asarray(uq_peaks[1:], dtype=np.float64)
            peak_mcse_mev = float(np.std(mc_arr, ddof=1) / np.sqrt(len(mc_arr)) * 1000.0)
            s_mc = np.vstack(uq_slices[1:])
            half_n = max(len(s_mc) // 2, 1)
            q_cur = np.percentile(s_mc, 97.5, axis=0) - np.percentile(s_mc, 2.5, axis=0)
            q_prev = np.percentile(s_mc[:half_n], 97.5, axis=0) - np.percentile(s_mc[:half_n], 2.5, axis=0)
            quantile_band_mcse = float(np.max(np.abs(q_cur - q_prev)))

        stack = np.vstack(uq_slices)
        mean_slice = np.mean(stack, axis=0)
        low_68 = np.percentile(stack, 16.0, axis=0)
        high_68 = np.percentile(stack, 84.0, axis=0)
        low_95 = np.percentile(stack, 2.5, axis=0)
        high_95 = np.percentile(stack, 97.5, axis=0)
        rel_disc = float(cfg.uncertainty.model_discrepancy_rel_intensity)
        uq_bands: dict[str, Any] = {
            "low_68": low_68,
            "high_68": high_68,
            "low_95": low_95,
            "high_95": high_95,
            "total_low_68": np.maximum(0.0, mean_slice - np.hypot(mean_slice - low_68, rel_disc)),
            "total_high_68": mean_slice + np.hypot(high_68 - mean_slice, rel_disc),
            "total_low_95": np.maximum(0.0, mean_slice - np.hypot(mean_slice - low_95, 1.96 * rel_disc)),
            "total_high_95": mean_slice + np.hypot(high_95 - mean_slice, 1.96 * rel_disc),
            "peak_std_mev": float(np.std(uq_peaks) * 1000.0),
            "peak_mcse_mev": peak_mcse_mev,
            "quantile_band_mcse": quantile_band_mcse,
            "n_mc_executed": int(n_mc_executed),
            "unconverged_sample_ids": unconverged_samples,
            "max_omitted_thermal_states": omitted_thermal_states,
            "converged_mcse": bool(converged_mcse),
            "sampled_parameters": sampled_names,
            "correlated_covariance_used": bool(cov_names),
            "channels_recomputed_in_uq": True,
            "uq_type": "unified_forward_model_full_channel",
            "rng_seed": int(cfg.uncertainty.seed),
            "seed_scheme": SEED_SCHEME,
        }
        if uq_maps:
            map_stack = np.stack(uq_maps, axis=0)
            for name, percentile in (("low_68", 16), ("high_68", 84), ("low_95", 2.5), ("high_95", 97.5)):
                values = np.percentile(map_stack, percentile, axis=0)
                uq_bands["scan_"+name] = values
                uq_bands["map_"+name] = values[map_rows]

        diag_dict = solver.solver_diagnostics().to_dict() if hasattr(solver, "solver_diagnostics") else {}
        solver_profile = solver.profile_report().to_dict() if isinstance(solver, ProfiledQuantumSolver) else None
        prov["assumptions_used"] = sorted(set(extra_assumptions))
        widths = np.diff(spec.loss_edges_ev)
        total = max(float(np.sum(spec.intrinsic_spectrum @ widths)), 1e-30)
        fractions = {name: float(np.sum(rows @ widths)) / total for name, rows in spec.channels.items()}
        channel_breakdown = dict(spec.channel_breakdown, local_multiplet_fraction=fractions.get("local_dd_ct", 0.),
                                 collective_magnon_fraction=fractions.get("one_magnon", 0.),
                                 collective_phonon_fraction=fractions.get("vibronic", 0.),
                                 heuristic_channel_scaling=False, strict_physics=cfg.strict_physics,
                                 quantum_backend=cfg.channels.quantum_backend, solver_diagnostics=diag_dict)
        model_discrepancy = {
            "energy_ev": float(cfg.uncertainty.model_discrepancy_ev),
            "rel_intensity": rel_disc,
            "notes": (
                "Systematic theory error (DFT/cRPA screening, finite cluster truncation, "
                "uncalibrated edge threshold shift), tracked separately from parameter UQ."
            ),
        }

        config_sha256 = hashlib.sha256(
            json.dumps(cfg.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()

        meta_char = solver.ground_state_character() if hasattr(solver, "ground_state_character") else {}

        return RIXSPredictionResult(
            mode=cfg.mode,
            evaluation_class=prov["evaluation_class"],
            material=cfg.material,
            edge=cfg.edge,
            ominc_ev=ominc,
            eloss_ev=eloss,
            xas_intrinsic=xas_intrinsic,
            xas_instrument=xas_instrument,
            rixs_map_intrinsic=rixs_intrinsic,
            rixs_map_instrument=rixs_instrument,
            fixed_ein_slices=fixed_slices,
            q_scan=q_scan,
            polarization_scan=pol_scan,
            peak_table=peak_table,
            uq_bands=uq_bands,
            model_discrepancy=model_discrepancy,
            channel_breakdown=channel_breakdown,
            missing_channels=spec.missing_channels,
            scan_conditions=scans, intrinsic_spectrum=spec.intrinsic_spectrum,
            instrument_spectrum=spec.instrument_spectrum, channel_sources=spec.channel_sources,
            truncations=sorted(set(spec.truncations).union(diag_dict.get("truncation_notes", ()))),
            channel_spectra=spec.channels, loss_edges_ev=spec.loss_edges_ev,
            assumptions_used=prov["assumptions_used"],
            provenance_report=prov,
            parameters={k: v.to_dict() for k, v in cfg.parameters.items()},
            sample_constraint_result=sample_res,
            metadata={
                "cluster_ground_state_character": meta_char,
                "self_absorption_applied": bool(cfg.instrument.apply_self_absorption),
                "dry_run": bool(cfg.dry_run),
                "temperature_k": float(cfg.temperature_k),
                "pol_in": str(cfg.geometry.pol_in),
                "pol_out": str(cfg.geometry.pol_out),
                "q_rlu_list": [list(q) for q in cfg.geometry.q_rlu_list],
                "resolution_fwhm_mev": float(cfg.instrument.resolution_fwhm_mev),
                "already_instrument_broadened": True,
                "config_sha256": config_sha256,
                "scan_sha256": _digest([s.to_dict() for s in scans]),
                "composition": cfg.metadata.get("composition", mat.metadata.get("nominal_composition", mat.name)),
                "sample_id": cfg.metadata.get("sample_id"),
                "map_rows": map_rows, "reference_row": reference_row,
                "legacy_map_convention": "sampled_local_analyser_mean" if spec.legacy_local_density is not None else "scan_slice",
                "input_hashes": nominal["input_hashes"],
                "solver_diagnostics": diag_dict,
                **({"solver_profile": solver_profile, "resource_plan": solver.resource_plan().to_dict()}
                   if solver_profile is not None else {}),
            },
        )
