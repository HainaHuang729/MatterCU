"""Unified A/B/C RIXS prediction engine combining local multiplet, collective response, UQ, and instrument response."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
    validate_prediction_config,
)
from mattercu.contracts.quantum_solver import MemoryBudgetExceededError
from mattercu.electronic.abinitio_params import MissingMicroscopicParameterError
from mattercu.hamiltonian.groundstate import neel_state
from mattercu.hamiltonian.spin import ExchangeBond, SpinHamiltonian
from mattercu.quantum.atomic import AtomicRIXSModel
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.matrix_free_fock import MatrixFreeKrylovRIXSSolver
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
from mattercu.rixs.operator import ScatteringOperator
from mattercu.rixs.response import CollectiveResponse, contract_rixs_response
from mattercu.inference.sample_constraints import (
    SampleConstraintResult,
    SampleObservable,
    SampleObservations,
    constrain_parameters_from_sample,
)
from mattercu.contracts.schemas import RIXSSpectrum
from mattercu.rixs.spectrometer import (
    RIXSGeometry,
    VirtualSpectrometer,
    apply_instrument_response_2d,
    self_absorption_factor,
)
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.spectroscopy.scattering import convolve_resolution
from mattercu.structure import presets
from mattercu.structure.crystal import Material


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
    a_lat = float(np.linalg.norm(mat.lattice[0]))
    c_lat = float(np.linalg.norm(mat.lattice[2]))
    if "327" in mat.name or len(ni_indices) >= 2:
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
        ham = SpinHamiltonian.la3ni2o7_bilayer_model(
            J_perp=float(j_mev),
            J_parallel=j_par,
            a=a_lat if a_lat < 5.0 else a_lat / np.sqrt(2.0),
            c=c_lat,
        )
        return ham

    ham = SpinHamiltonian.heisenberg_square(
        J1=float(j_mev),
        spin=0.5,
    )
    return ham


class _Ni2O11SolverAdapter:
    """Adapts `Ni2O11ClusterModel` to `QuantumSolverProtocol` inside `UnifiedRIXSPredictor`."""

    def __init__(
        self,
        model: Ni2O11ClusterModel,
        *,
        geometry: RIXSGeometry,
        edrixs_backend: str = "scipy",
        max_ligand_holes: int | None = None,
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
        self._last_char: dict[str, Any] = {}

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0):
        return self.model.estimate_memory_budget(max_memory_mb)

    def solver_diagnostics(self):
        return self.model.solver_diagnostics()

    def ground_state_character(self) -> dict[str, Any]:
        return dict(self._last_char)

    def compute_xas(self, ominc_ev, eps_in, temperature_k: float = 300.0) -> np.ndarray:
        res = self.model.solve_xas_and_rixs(
            ominc_ev,
            np.array([0.0]),
            theta_deg=self.geometry.theta_deg,
            two_theta_deg=self.geometry.two_theta_deg,
            phi_deg=self.geometry.phi_deg,
            temperature_k=temperature_k,
            max_ligand_holes=self.max_ligand_holes,
            backend=self.edrixs_backend,  # type: ignore[arg-type]
            compute_rixs=False,
        )
        self._last_char = dict(res.get("ground_state_character", {}))
        is_sigma = abs(complex(eps_in[1])) > abs(complex(eps_in[0])) + abs(complex(eps_in[2]))
        return np.asarray(res["xas_sigma"] if is_sigma else res["xas_pi"], dtype=np.float64)

    def compute_rixs_2d(
        self,
        ominc_ev,
        eloss_ev,
        eps_in,
        eps_out,
        intrinsic_fwhm_ev: float = 0.03,
        temperature_k: float = 300.0,
        exclude_gs_manifold_dim: int = 0,
        energy_cutoff_ev: float | None = None,
    ) -> np.ndarray:
        del exclude_gs_manifold_dim, energy_cutoff_ev
        res = self.model.solve_xas_and_rixs(
            ominc_ev,
            eloss_ev,
            theta_deg=self.geometry.theta_deg,
            two_theta_deg=self.geometry.two_theta_deg,
            phi_deg=self.geometry.phi_deg,
            temperature_k=temperature_k,
            max_ligand_holes=self.max_ligand_holes,
            backend=self.edrixs_backend,  # type: ignore[arg-type]
            compute_rixs=True,
        )
        self._last_char = dict(res.get("ground_state_character", {}))
        is_sigma = abs(complex(eps_in[1])) > abs(complex(eps_in[0])) + abs(complex(eps_in[2]))
        return np.asarray(res["rixs_sigma_total"] if is_sigma else res["rixs_pi_total"], dtype=np.float64)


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

    def to_hdf5(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(p, "w") as f:
            f.create_dataset("ominc_ev", data=self.ominc_ev)
            f.create_dataset("eloss_ev", data=self.eloss_ev)
            f.create_dataset("xas_intrinsic", data=self.xas_intrinsic)
            f.create_dataset("xas_instrument", data=self.xas_instrument)
            f.create_dataset("rixs_map_intrinsic", data=self.rixs_map_intrinsic)
            f.create_dataset("rixs_map_instrument", data=self.rixs_map_instrument)
            f.create_dataset("uq_low_68", data=np.asarray(self.uq_bands["low_68"], dtype=np.float64))
            f.create_dataset("uq_high_68", data=np.asarray(self.uq_bands["high_68"], dtype=np.float64))
            f.create_dataset("uq_low_95", data=np.asarray(self.uq_bands["low_95"], dtype=np.float64))
            f.create_dataset("uq_high_95", data=np.asarray(self.uq_bands["high_95"], dtype=np.float64))
            for pol, spec in self.polarization_scan.items():
                f.create_dataset(f"pol_{pol}", data=np.asarray(spec, dtype=np.float64))
            f.attrs["mode"] = self.mode
            f.attrs["evaluation_class"] = self.evaluation_class
            f.attrs["material"] = self.material
            f.attrs["edge"] = self.edge
            f.attrs["provenance_json"] = json.dumps(self.provenance_report)
            f.attrs["peak_table_json"] = json.dumps(self.peak_table)
            f.attrs["channel_breakdown_json"] = json.dumps(self.channel_breakdown)
            f.attrs["model_discrepancy_json"] = json.dumps(self.model_discrepancy)
            f.attrs["missing_channels_json"] = json.dumps(self.missing_channels)
        return p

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
            "assumptions_used": self.assumptions_used,
            "missing_channels": self.missing_channels,
            "channel_breakdown": self.channel_breakdown,
            "model_discrepancy": self.model_discrepancy,
            "peak_table": self.peak_table,
            "uq_summary": {"peak_std_mev": float(self.uq_bands["peak_std_mev"])},
            "parameters": self.parameters,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p


class UnifiedRIXSPredictor:
    """Shared A/B/C Kramers-Heisenberg + collective response + UQ prediction engine."""

    def __init__(self, library: LiteratureLibrary | None = None) -> None:
        self.library = library or LiteratureLibrary()

    def _prepare_parameters(
        self,
        config: PredictionConfig,
        sample_observations: SampleObservations | None,
    ) -> tuple[PredictionConfig, SampleConstraintResult | None]:
        from mattercu.electronic.abinitio_params import (
            MissingMicroscopicParameterError,
            assemble_ab_initio_rixs_parameters,
            get_atomic_edge_reference,
        )

        validate_prediction_config(config)
        cfg = PredictionConfig.from_dict(config.to_dict())

        if cfg.mode == "ab_initio":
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
        if cfg.strict_physics:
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
    def _build_cluster_model(
        cfg: PredictionConfig,
        prov: dict[str, Any],
        overrides: dict[str, Any] | None = None,
    ) -> NiOClusterRIXSModel:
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

        return NiOClusterRIXSModel(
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
    def _build_local_solver(
        cls,
        cfg: PredictionConfig,
        prov: dict[str, Any],
        geom: RIXSGeometry,
        overrides: dict[str, Any] | None = None,
    ) -> tuple[Any, NiOClusterRIXSModel | None]:
        """Instantiate the configured quantum solver backend and check pre-flight memory budget."""
        backend = str(cfg.channels.quantum_backend)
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
                    resolution_fwhm_mev=float(cfg.instrument.resolution_fwhm_mev),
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
            )
            return adapter, None

        cluster = cls._build_cluster_model(cfg, prov, overrides=overrides)
        if backend == "dense":
            solver: Any = cluster
        elif backend == "schur":
            solver = FeshbachSchurSolver.from_cluster_model(cluster)
        elif backend == "lanczos":
            solver = DirectLanczosRIXSSolver.from_cluster_model(
                cluster, default_max_steps=int(cfg.channels.max_krylov_steps)
            )
        elif backend == "matrix_free_fock":
            solver = MatrixFreeKrylovRIXSSolver.from_cluster_model(
                cluster,
                max_krylov_steps=int(cfg.channels.max_krylov_steps),
                max_memory_mb=float(cfg.channels.max_solver_memory_mb),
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

    def _evaluate_forward_state(
        self,
        cfg: PredictionConfig,
        prov: dict[str, Any],
        mat: Material,
        geom: RIXSGeometry,
        ominc: np.ndarray,
        eloss: np.ndarray,
        ein: np.ndarray,
        eout_list: list[np.ndarray],
        *,
        use_heuristic_scaling: bool,
        phonon_bands: Any | None,
        edrixs_workdir: str | Path | None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Single unified ForwardModel evaluated identically for nominal and all UQ samples."""
        extra_assumptions: list[str] = []
        missing_channels: list[str] = []
        if not cfg.instrument.absolute_cross_section_calibrated:
            missing_channels.append("absolute_cross_section_calibration")

        eff_p = {k: v.value for k, v in cfg.parameters.items()}
        if overrides:
            eff_p.update(overrides)

        solver, cluster = self._build_local_solver(cfg, prov, geom, overrides=overrides)
        xas_intrinsic = solver.compute_xas(ominc, ein, temperature_k=cfg.temperature_k)
        res_idx = int(np.argmax(xas_intrinsic))
        res_ein = float(ominc[res_idx])

        excl_dim = cfg.channels.exclude_local_gs_manifold_dim
        if excl_dim is None:
            if cfg.channels.include_collective_magnon:
                excl_dim = {
                    "atomic_3d9": 2,
                    "nio6_3d9_ct": 2,
                    "atomic_3d8": 3,
                    "nio6_3d8_ct": 3,
                    "bilayer_ni2o_ct": 9,
                }.get(cfg.channels.local_model_type, 2)
            else:
                excl_dim = 0

        if cfg.channels.include_local_multiplet:
            if cfg.channels.use_external_edrixs and HAS_EDRIXS and cluster is not None:
                ed_cfg = EDRIXSConfig(
                    n_electrons=9 if "3d9" in cfg.channels.local_model_type else 8,
                    F0_dd=float(eff_p.get("U_dd_ev", 6.0)),
                    F2_dd=float(eff_p["F2_dd_ev"]),
                    F4_dd=float(eff_p["F4_dd_ev"]),
                    F0_dp=float(eff_p.get("F0_dp_ev", 6.8)),
                    F2_dp=float(eff_p["F2_dp_ev"]),
                    G1_dp=float(eff_p["G1_dp_ev"]),
                    G3_dp=float(eff_p["G3_dp_ev"]),
                    zeta_3d_ev=float(eff_p["zeta_3d_ev"]),
                    zeta_2p_ev=float(eff_p["zeta_2p_ev"]),
                    edge_energy_ev=float(eff_p["edge_energy_ev"]),
                    gamma_ev=float(cfg.instrument.core_hole_gamma_ev),
                    crystal_field_ev=-np.asarray(cluster.crystal_field_ev, dtype=np.float64),
                    ominc_ev=ominc,
                    eloss_ev=eloss,
                    pol_in=cfg.geometry.pol_in,
                    pol_out=cfg.geometry.pol_out,
                    resolution_fwhm_mev=cfg.instrument.intrinsic_broadening_mev,
                    data_category=prov["data_category"],
                    parameter_source=prov["parameter_source"],
                )
                ed_res = run_edrixs_spectrum(ed_cfg, geometry=geom, workdir=edrixs_workdir or Path("edrixs_run"))
                rixs_local = ed_res.spectrum.intensity
            else:
                rixs_local = solver.compute_rixs_2d(
                    ominc,
                    eloss,
                    ein,
                    eout_list,
                    intrinsic_fwhm_ev=float(cfg.instrument.intrinsic_broadening_mev) / 1000.0,
                    temperature_k=cfg.temperature_k,
                    exclude_gs_manifold_dim=int(excl_dim),
                )
        else:
            rixs_local = np.zeros((len(ominc), len(eloss)), dtype=np.float64)

        # Collective magnon channel
        rixs_magnon = np.zeros_like(rixs_local)
        q_scan: RIXSSpectrum | None = None
        if cfg.channels.include_collective_magnon:
            try:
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

                q_arr = np.asarray(cfg.geometry.q_rlu_list, dtype=np.float64).copy()
                for iq in range(len(q_arr)):
                    if np.linalg.norm(q_arr[iq]) < 1e-6:
                        q_arr[iq] += np.array([1e-3, 1e-3, 0.0])
                sc_mat = ham.material.metadata.get("supercell_matrix", np.eye(3, dtype=int))
                q_eval = q_arr @ np.asarray(sc_mat, dtype=int).T
                lswt = LSWTSolver(ham).solve(q_eval, temperature_K=cfg.temperature_k)
                resp_mag = CollectiveResponse.from_lswt(lswt, ham.material)
                cf_hole = (
                    solver.crystal_field_ev
                    if hasattr(solver, "crystal_field_ev")
                    else np.asarray(eff_p.get("crystal_field_hole_diag_ev", [0.35, 1.45, 1.45, 0.0, 1.30]), dtype=np.float64)
                )
                at_op_model = AtomicRIXSModel(
                    configuration="3d9" if "3d9" in cfg.channels.local_model_type else "3d8",
                    crystal_field_ev=cf_hole,
                    zeta_3d_ev=float(eff_p["zeta_3d_ev"]),
                    zeta_2p_ev=float(eff_p["zeta_2p_ev"]),
                    edge_energy_ev=float(eff_p["edge_energy_ev"]),
                    gamma_ev=float(cfg.instrument.core_hole_gamma_ev),
                    data_category=prov["data_category"],
                    parameter_source=prov["parameter_source"],
                )
                sc_op = ScatteringOperator(at_op_model, n_sublattices=ham.n_sub)
                w_pos = np.maximum(eloss * 1000.0, 0.0)
                vspec = VirtualSpectrometer(
                    sc_op,
                    resp_mag,
                    ham.material,
                    omega_in_ev=res_ein,
                    two_theta_deg=float(cfg.geometry.two_theta_deg),
                    resolution_fwhm_mev=float(cfg.instrument.intrinsic_broadening_mev),
                    resolution_kernel=cfg.instrument.resolution_kernel,
                )
                q_scan = vspec.measure_map(q_eval, w_pos, pol_in=cfg.geometry.pol_in, pol_out=cfg.geometry.pol_out)
                mag_slice_at_res = np.where(eloss >= -0.02, q_scan.intensity[len(q_eval) // 2], 0.0)
                if np.max(mag_slice_at_res) > 0 and np.max(rixs_local) > 0:
                    res_prof = xas_intrinsic / max(float(np.max(xas_intrinsic)), 1e-12)
                    if use_heuristic_scaling:
                        scale_m = 0.35 * float(np.max(rixs_local)) / max(float(np.max(mag_slice_at_res)), 1e-12)
                        rixs_magnon = res_prof[:, None] * (scale_m * mag_slice_at_res)[None, :]
                        extra_assumptions.append("heuristic_35pct_magnon_channel_scaling")
                    else:
                        rixs_magnon = res_prof[:, None] * mag_slice_at_res[None, :]
                        missing_channels.append("collective_to_local_absolute_ratio_uncalibrated")
                elif np.max(mag_slice_at_res) > 0:
                    res_prof = xas_intrinsic / max(float(np.max(xas_intrinsic)), 1e-12)
                    rixs_magnon = res_prof[:, None] * mag_slice_at_res[None, :]
            except (MissingMicroscopicParameterError, ProvenanceViolationError):
                raise
            except Exception as exc:
                missing_channels.append(f"collective_magnon ({type(exc).__name__}: {exc})")
        else:
            missing_channels.append("collective_magnon (disabled)")

        # Collective phonon channel
        rixs_phonon = np.zeros_like(rixs_local)
        if cfg.channels.include_collective_phonon:
            if phonon_bands is not None and cfg.channels.phonon_elph_coupling_mev is not None:
                resp_ph = CollectiveResponse.from_phonopy_bands(
                    phonon_bands,
                    mat,
                    elph_coupling_mev=cfg.channels.phonon_elph_coupling_mev,
                    temperature_k=cfg.temperature_k,
                )
                w_ph = resp_ph.energies_mev[0] / 1000.0
                wt_ph = np.real(
                    np.trace(np.sum(resp_ph.s_sublattice[0], axis=(1, 2)), axis1=-2, axis2=-1)
                )
                hw = max(0.5 * float(cfg.instrument.intrinsic_broadening_mev) / 1000.0, 0.005)
                ph_prof = np.zeros_like(eloss)
                for wp, wt in zip(w_ph, wt_ph):
                    if wp > 1e-3:
                        ph_prof += wt * (hw / np.pi) / ((eloss - wp) ** 2 + hw ** 2)
                res_prof = xas_intrinsic / max(float(np.max(xas_intrinsic)), 1e-12)
                if np.max(ph_prof) > 0 and np.max(rixs_local) > 0 and use_heuristic_scaling:
                    ph_prof = ph_prof * (0.15 * float(np.max(rixs_local)) / float(np.max(ph_prof)))
                    extra_assumptions.append("heuristic_15pct_phonon_channel_scaling")
                rixs_phonon = res_prof[:, None] * ph_prof[None, :]
            else:
                missing_channels.append("collective_phonon (missing Phonopy bands or elph_coupling_mev)")

        missing_channels.append("bimagnon_two_site_exchange")
        rixs_intrinsic = rixs_local + rixs_magnon + rixs_phonon

        # Apply optional self-absorption and instrumental response ONCE cleanly
        sa_weights = None
        if cfg.instrument.apply_self_absorption:
            mu_in = xas_intrinsic + 0.05 * max(float(np.max(xas_intrinsic)), 1e-6)
            sa_weights = np.zeros_like(rixs_intrinsic)
            for i_om, om in enumerate(ominc):
                mu_out = np.interp(om - eloss, ominc, mu_in, left=mu_in[0], right=mu_in[-1])
                sa_weights[i_om] = self_absorption_factor(float(mu_in[i_om]), mu_out, geom)

        rixs_instrument, _ = apply_instrument_response_2d(
            eloss,
            rixs_intrinsic,
            resolution_fwhm_mev=cfg.instrument.resolution_fwhm_mev,
            kernel=cfg.instrument.resolution_kernel,
            detector_efficiency=cfg.instrument.detector_efficiency,
            self_absorption_weights=sa_weights,
            normalization=cfg.instrument.normalization,
        )
        return {
            "solver": solver,
            "xas_intrinsic": xas_intrinsic,
            "res_idx": res_idx,
            "res_ein": res_ein,
            "excl_dim": int(excl_dim),
            "rixs_local": rixs_local,
            "rixs_magnon": rixs_magnon,
            "rixs_phonon": rixs_phonon,
            "rixs_intrinsic": rixs_intrinsic,
            "rixs_instrument": rixs_instrument,
            "q_scan": q_scan,
            "extra_assumptions": extra_assumptions,
            "missing_channels": missing_channels,
        }

    def predict(
        self,
        config: PredictionConfig,
        sample_observations: SampleObservations | None = None,
        phonon_bands: Any | None = None,
        edrixs_workdir: str | Path | None = None,
    ) -> RIXSPredictionResult:
        """Execute unified physics core for Mode A, B, or C and return structured prediction + UQ."""
        cfg, sample_res = self._prepare_parameters(config, sample_observations)
        prov = validate_prediction_config(cfg)
        extra_assumptions: list[str] = list(prov["assumptions_used"])
        mat = _resolve_material(cfg, extra_assumptions=extra_assumptions)
        use_heuristic_scaling = (
            (not cfg.strict_physics)
            if cfg.channels.allow_heuristic_channel_scaling is None
            else bool(cfg.channels.allow_heuristic_channel_scaling)
        )

        ominc = np.asarray(cfg.geometry.ominc_ev, dtype=np.float64)
        eloss = np.asarray(cfg.geometry.eloss_ev, dtype=np.float64)

        if cfg.channels.use_external_edrixs and not HAS_EDRIXS and not cfg.dry_run:
            raise RuntimeError(
                "External `edrixs` package is not installed; install `mattercu[abinitio]` "
                "or set use_external_edrixs=False / dry_run=True."
            )

        res_om0 = float(np.mean(ominc))
        geom = RIXSGeometry(
            omega_in_ev=res_om0,
            two_theta_deg=float(cfg.geometry.two_theta_deg),
            theta_deg=float(cfg.geometry.theta_deg),
            phi_deg=float(cfg.geometry.phi_deg),
        )
        ein = geom.polarization_in(cfg.geometry.pol_in)
        pout_l = cfg.geometry.pol_out.strip().lower()
        pout_names = ("pi", "sigma") if pout_l in ("unpolarized", "all") else (pout_l,)
        eout_list = [geom.polarization_out(p) for p in pout_names]

        nominal = self._evaluate_forward_state(
            cfg,
            prov,
            mat,
            geom,
            ominc,
            eloss,
            ein,
            eout_list,
            use_heuristic_scaling=use_heuristic_scaling,
            phonon_bands=phonon_bands,
            edrixs_workdir=edrixs_workdir,
            overrides=None,
        )
        solver = nominal["solver"]
        xas_intrinsic = nominal["xas_intrinsic"]
        res_idx = nominal["res_idx"]
        res_ein = nominal["res_ein"]
        excl_dim = nominal["excl_dim"]
        rixs_local = nominal["rixs_local"]
        rixs_magnon = nominal["rixs_magnon"]
        rixs_phonon = nominal["rixs_phonon"]
        rixs_intrinsic = nominal["rixs_intrinsic"]
        rixs_instrument = nominal["rixs_instrument"]
        q_scan = nominal["q_scan"]
        extra_assumptions.extend(nominal["extra_assumptions"])
        missing_channels = list(nominal["missing_channels"])

        # Polarization scan at peak XAS resonance energy
        pol_scan: dict[str, np.ndarray] = {}
        for pol in ("pi", "sigma", "CL", "CR"):
            e_pol = geom.polarization_in(pol)
            pol_scan[pol] = solver.compute_rixs_2d(
                [res_ein],
                eloss,
                e_pol,
                eout_list,
                intrinsic_fwhm_ev=float(cfg.instrument.intrinsic_broadening_mev) / 1000.0,
                temperature_k=cfg.temperature_k,
                exclude_gs_manifold_dim=0,
            )[0]

        if len(ominc) >= 3 and np.max(ominc) > np.min(ominc):
            om_mev = ominc * 1000.0
            fwhm_mev = max(float(cfg.instrument.resolution_fwhm_mev), 1e-3)
            diff_om = om_mev[:, None] - om_mev[None, :]
            if cfg.instrument.resolution_kernel == "gaussian":
                sig_om = fwhm_mev / (2.0 * np.sqrt(2.0 * np.log(2.0)))
                w_om = np.exp(-0.5 * (diff_om / sig_om) ** 2)
            else:
                gam_om = 0.5 * fwhm_mev
                w_om = 1.0 / (diff_om ** 2 + gam_om ** 2)
            w_om /= np.sum(w_om, axis=1, keepdims=True)
            xas_instrument = np.maximum(w_om @ xas_intrinsic, 0.0)
        else:
            xas_instrument = xas_intrinsic.copy()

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
                    "channel": "magnon_low_energy" if e_val < 0.4 else "local_dd_ct_multiplet",
                }
            )
        peak_table.sort(key=lambda r: r["height"], reverse=True)

        # Unified single-ForwardModel full-channel UQ (scalar, vector, correlated covariance)
        rng = np.random.default_rng(int(cfg.uncertainty.seed))
        uq_slices: list[np.ndarray] = [res_slice.copy()]
        uq_maps: list[np.ndarray] = [rixs_instrument.copy()] if cfg.uncertainty.propagate_full_2d_uq else []
        uq_peaks: list[float] = [float(eloss[int(np.argmax(res_slice))])]

        scalar_unc_params = [
            k for k, v in cfg.parameters.items()
            if isinstance(v.value, (int, float)) and v.uncertainty > 0.0 and k not in ("edge_energy_ev", "scf_total_energy_ry")
        ]
        vector_unc_params = (
            [
                k for k, v in cfg.parameters.items()
                if isinstance(v.value, (list, tuple, np.ndarray)) and v.uncertainty > 0.0
            ]
            if cfg.uncertainty.vector_uncertainty_enabled
            else []
        )
        cov_names = list((cfg.uncertainty.parameter_covariance or {}).get("names", []))
        sampled_names = sorted(set(scalar_unc_params) | set(vector_unc_params) | {n.split("[")[0] for n in cov_names})

        n_mc_executed = 0
        converged_mcse = False
        peak_mcse_mev = 0.0
        quantile_band_mcse = 0.0
        if cfg.uncertainty.propagate_parameter_uq and (scalar_unc_params or vector_unc_params or cov_names):
            n_budget = min(max(int(cfg.uncertainty.n_mc_samples), 4), max(int(cfg.uncertainty.max_mc_samples), 4))
            mcse_tol = float(cfg.uncertainty.mcse_tol_mev)
            q_tol = float(cfg.uncertainty.quantile_mcse_tol)
            for idx_mc in range(n_budget):
                ov = _sample_parameter_overrides(cfg, rng, scalar_unc_params, vector_unc_params)
                draw = self._evaluate_forward_state(
                    cfg,
                    prov,
                    mat,
                    geom,
                    ominc,
                    eloss,
                    ein,
                    eout_list,
                    use_heuristic_scaling=use_heuristic_scaling,
                    phonon_bands=phonon_bands,
                    edrixs_workdir=edrixs_workdir,
                    overrides=ov,
                )
                d_map = draw["rixs_instrument"]
                d_slice = d_map[draw["res_idx"]]
                uq_slices.append(d_slice)
                if cfg.uncertainty.propagate_full_2d_uq:
                    uq_maps.append(d_map)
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
            "converged_mcse": bool(converged_mcse),
            "sampled_parameters": sampled_names,
            "correlated_covariance_used": bool(cov_names),
            "channels_recomputed_in_uq": True,
            "uq_type": "unified_forward_model_full_channel",
            "rng_seed": int(cfg.uncertainty.seed),
        }
        if uq_maps:
            map_stack = np.stack(uq_maps, axis=0)
            uq_bands["map_low_68"] = np.percentile(map_stack, 16.0, axis=0)
            uq_bands["map_high_68"] = np.percentile(map_stack, 84.0, axis=0)
            uq_bands["map_low_95"] = np.percentile(map_stack, 2.5, axis=0)
            uq_bands["map_high_95"] = np.percentile(map_stack, 97.5, axis=0)

        diag_dict = solver.solver_diagnostics().to_dict() if hasattr(solver, "solver_diagnostics") else {}
        prov["assumptions_used"] = sorted(set(extra_assumptions))
        tot_i = max(float(np.sum(rixs_intrinsic)), 1e-15)
        channel_breakdown = {
            "local_multiplet_fraction": float(np.sum(rixs_local) / tot_i),
            "collective_magnon_fraction": float(np.sum(rixs_magnon) / tot_i),
            "collective_phonon_fraction": float(np.sum(rixs_phonon) / tot_i),
            "exclude_local_gs_manifold_dim": int(excl_dim),
            "double_counting_avoided": bool(cfg.channels.include_collective_magnon and excl_dim > 0),
            "heuristic_channel_scaling": bool(use_heuristic_scaling),
            "strict_physics": bool(cfg.strict_physics),
            "quantum_backend": str(cfg.channels.quantum_backend),
            "solver_diagnostics": diag_dict,
        }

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
            missing_channels=sorted(set(missing_channels)),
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
                "solver_diagnostics": diag_dict,
            },
        )
