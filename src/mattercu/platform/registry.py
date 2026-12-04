"""CU-Suite-inspired plugin registry and `nickelsim doctor` diagnostics (Issue #4 M0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
import platform
import shutil
import sys
from typing import Any, Literal

PluginCategory = Literal["solver", "observable", "instrument", "inference"]


@dataclass(frozen=True)
class PluginEntry:
    """Registered solver, observable, instrument, or inference capability."""

    name: str
    category: PluginCategory
    license_spdx: str
    techniques: tuple[str, ...]
    status: Literal["implemented", "optional_external", "planned"]
    requires: tuple[str, ...] = ()
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class PluginRegistry:
    """Registry decoupling physical observables, forward solvers, detectors, and Bayesian engines."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], PluginEntry] = {}

    def register(self, entry: PluginEntry, overwrite: bool = False) -> None:
        key = (entry.category, entry.name)
        if key in self._entries and not overwrite:
            raise ValueError(f"Plugin '{entry.category}:{entry.name}' is already registered.")
        self._entries[key] = entry

    def get(self, category: PluginCategory, name: str) -> PluginEntry:
        key = (category, name)
        if key not in self._entries:
            raise KeyError(f"Plugin '{category}:{name}' not found.")
        return self._entries[key]

    def list_plugins(self, category: PluginCategory | None = None) -> list[PluginEntry]:
        items = list(self._entries.values())
        if category is not None:
            items = [e for e in items if e.category == category]
        return sorted(items, key=lambda e: (e.category, e.name))


def default_registry() -> PluginRegistry:
    """Return the built-in NickelSim unified platform plugin registry."""
    reg = PluginRegistry()
    builtins = [
        # Solvers
        PluginEntry(
            "dmft_ed",
            "solver",
            "BSD-3-Clause",
            ("dmft_spectral", "arpes"),
            "implemented",
            ("numpy", "scipy"),
            "Finite-bath ED DMFT with retarded Lehmann spectra",
        ),
        PluginEntry(
            "dmft_ipt",
            "solver",
            "BSD-3-Clause",
            ("dmft_spectral",),
            "implemented",
            ("numpy", "scipy"),
            "Particle-hole symmetric single-band IPT DMFT",
        ),
        PluginEntry(
            "triqs_cthyb_external",
            "solver",
            "GPL-3.0-or-later",
            ("dmft_spectral",),
            "optional_external",
            ("triqs", "triqs_cthyb"),
            "Out-of-process TRIQS CT-HYB bundle interface",
        ),
        PluginEntry(
            "gw_bse_external",
            "solver",
            "BSD-3-Clause",
            ("gw", "bse"),
            "optional_external",
            ("external",),
            "External GW quasiparticle import and BSE kernel specification",
        ),
        PluginEntry(
            "lswt",
            "solver",
            "BSD-3-Clause",
            ("ins", "raman", "rixs"),
            "implemented",
            ("numpy", "scipy"),
            "Colpa N-sublattice linear spin-wave solver",
        ),
        PluginEntry(
            "llg_cpu",
            "solver",
            "BSD-3-Clause",
            ("ins",),
            "implemented",
            ("numpy",),
            "Implicit-midpoint & stochastic Heun LLG CPU solver",
        ),
        PluginEntry(
            "llg_jax",
            "solver",
            "BSD-3-Clause",
            ("ins",),
            "implemented",
            ("jax",),
            "XLA/CUDA GPU Implicit-Midpoint LLG solver",
        ),
        PluginEntry(
            "cluster_ed",
            "solver",
            "BSD-3-Clause",
            ("rixs", "xas", "xps"),
            "implemented",
            ("numpy", "scipy"),
            "Exact Slater-Condon & CT multiplet ED solver",
        ),
        PluginEntry(
            "feshbach_schur",
            "solver",
            "BSD-3-Clause",
            ("rixs", "xas"),
            "implemented",
            ("numpy", "scipy"),
            "Feshbach/Schur complement + Block Lanczos resolvent",
        ),
        PluginEntry(
            "direct_lanczos",
            "solver",
            "BSD-3-Clause",
            ("rixs", "xas"),
            "implemented",
            ("numpy", "scipy"),
            "Matrix-free sparse Krylov multi-shift RIXS solver",
        ),
        PluginEntry(
            "bilayer_embedded",
            "solver",
            "BSD-3-Clause",
            ("rixs", "xas"),
            "implemented",
            ("numpy", "scipy"),
            "Bilayer Ni-O dimer + planar bath embedding solver",
        ),
        PluginEntry(
            "edrixs_external",
            "solver",
            "GPL-3.0-or-later",
            ("rixs", "xas"),
            "optional_external",
            ("edrixs",),
            "External EDRIXS interface via file/subprocess I/O",
        ),
        PluginEntry(
            "phonopy_external",
            "solver",
            "BSD-3-Clause",
            ("raman",),
            "optional_external",
            ("phonopy",),
            "External Phonopy harmonic dynamical-matrix interface",
        ),
        # Observables
        PluginEntry(
            "dmft_spectral",
            "observable",
            "BSD-3-Clause",
            ("dmft_spectral",),
            "implemented",
            ("numpy", "scipy"),
            "Local and momentum-resolved single-particle spectral functions",
        ),
        PluginEntry(
            "arpes",
            "observable",
            "BSD-3-Clause",
            ("arpes",),
            "implemented",
            ("numpy", "scipy"),
            "Fermi-weighted photoemission with optional dipole amplitudes and finite resolution",
        ),
        PluginEntry(
            "rixs",
            "observable",
            "BSD-3-Clause",
            ("rixs",),
            "implemented",
            ("numpy", "scipy"),
            "Kramers-Heisenberg local + collective RIXS engine",
        ),
        PluginEntry(
            "xas",
            "observable",
            "BSD-3-Clause",
            ("xas",),
            "implemented",
            ("numpy", "scipy"),
            "Dipole L2,3 XAS cross-section solver",
        ),
        PluginEntry(
            "xps",
            "observable",
            "BSD-3-Clause",
            ("xps",),
            "implemented",
            ("numpy", "scipy"),
            "Sudden-approximation 2p photoemission main-line + CT satellite solver",
        ),
        PluginEntry(
            "raman",
            "observable",
            "BSD-3-Clause",
            ("raman",),
            "implemented",
            ("numpy", "scipy"),
            "Fleury-Loudon B1g/A1g two-magnon & Stokes/anti-Stokes phonon Raman",
        ),
        PluginEntry(
            "ins",
            "observable",
            "BSD-3-Clause",
            ("ins",),
            "implemented",
            ("numpy", "scipy"),
            "Transverse magnetic S(q,w) inelastic neutron scattering",
        ),
        # Instruments
        PluginEntry(
            "virtual_spectrometer",
            "instrument",
            "BSD-3-Clause",
            ("rixs",),
            "implemented",
            ("numpy", "scipy"),
            "2D RIXS scattering geometry & self-absorption spectrometer",
        ),
        PluginEntry(
            "virtual_detector_ccd",
            "instrument",
            "BSD-3-Clause",
            ("rixs", "xas", "xps", "raman", "ins"),
            "implemented",
            ("numpy", "scipy"),
            "Area-conserving PSF/LSF, efficiency, and Philox Poisson CCD counts",
        ),
        # Inference & Emulators
        PluginEntry("discovery_ensembles", "solver", "BSD-3-Clause", ("defects", "pressure", "phonons"),
                    "implemented", ("numpy", "scipy"), "Explicit occupational and pressure ensembles with stability audits"),
        PluginEntry("cross_material_validator", "inference", "BSD-3-Clause", ("cross_material",),
                    "implemented", ("numpy", "scipy"), "Grouped oxide holdouts with native OOD verification"),
        PluginEntry("constrained_inverse_design", "inference", "BSD-3-Clause", ("inverse_design",),
                    "implemented", ("numpy", "scipy"), "Constrained Pareto design with active native recomputation"),
        PluginEntry(
            "importance_sampling",
            "inference",
            "BSD-3-Clause",
            ("rixs", "xas", "xps", "raman", "ins"),
            "implemented",
            ("numpy", "scipy"),
            "Laplace-preconditioned self-normalized importance sampling + log Z",
        ),
        PluginEntry(
            "hmc",
            "inference",
            "BSD-3-Clause",
            ("rixs", "xas", "xps", "raman", "ins"),
            "implemented",
            ("numpy", "scipy"),
            "Fisher-preconditioned HMC with Philox RNG",
        ),
        PluginEntry(
            "mcmc",
            "inference",
            "BSD-3-Clause",
            ("rixs", "xas", "xps", "raman", "ins"),
            "implemented",
            ("numpy", "scipy"),
            "Goodman-Weare affine-invariant ensemble MCMC",
        ),
        PluginEntry(
            "multi_fidelity_emulator",
            "inference",
            "BSD-3-Clause",
            ("rixs",),
            "implemented",
            ("numpy", "scipy"),
            "ResMLP + Matérn-5/2 ARD-GP emulator with OOD native fallback",
        ),
        PluginEntry(
            "inverse_materials_design",
            "inference",
            "BSD-3-Clause",
            ("rixs", "raman", "ins"),
            "implemented",
            ("numpy", "scipy"),
            "Multi-objective Pareto inverse design over chemical/pressure/strain space",
        ),
        PluginEntry(
            "beamtime_eig_optimizer",
            "inference",
            "BSD-3-Clause",
            ("rixs", "xas", "xps", "raman", "ins"),
            "implemented",
            ("numpy", "scipy"),
            "Cost-aware EIG experimental scheduling with OOD anomaly detection",
        ),
    ]
    for entry in builtins:
        reg.register(entry)
    return reg


def _pkg_version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def run_platform_doctor() -> dict[str, Any]:
    """Inspect core dependencies, optional HPC/ab-initio tools, plugin registry, and capability matrix."""
    core_pkgs = ("numpy", "scipy", "matplotlib", "pyyaml")
    opt_pkgs = (
        "h5py",
        "mpi4py",
        "numba",
        "jax",
        "ase",
        "pymatgen",
        "spglib",
        "phonopy",
        "edrixs",
        "triqs",
        "triqs_cthyb",
        "triqs_dft_tools",
    )
    cli_bins = ("pw.x", "hp.x", "wannier90.x", "pw2wannier90.x", "TB2J_wann.py", "phonopy")

    core_status = {p: _pkg_version(p) for p in core_pkgs}
    opt_status = {p: _pkg_version(p) for p in opt_pkgs}
    bin_status = {b: shutil.which(b) for b in cli_bins}

    reg = default_registry()
    plugins = [
        {"category": e.category, "name": e.name, "license": e.license_spdx, "status": e.status}
        for e in reg.list_plugins()
    ]
    counts: dict[str, int] = {}
    for e in reg.list_plugins():
        counts[e.category] = counts.get(e.category, 0) + 1

    capability_matrix = {
        "structure_crystal_cell": "implemented",
        "electronic_qe_wannier_tb2j_phonopy": "implemented_verified_chpc_ndnio2",
        "spin_lswt_llg_jax_mc": "implemented_verified_chpc_l40s",
        "rixs_xas_abc_modes": "implemented_verified_edrixs_and_synthetic",
        "rixs_schur_lanczos_ad_gpu_emulator_joint_inv": "implemented_issue3_m0_m5",
        "multi_observable_xps_raman_ins": "implemented_issue4_m2",
        "cross_material_extrapolation_m4": "implemented_issue4_m4",
        "inverse_design_and_beamtime_eig_m5": "implemented_issue4_m5",
        "cross_material_real_experiment_rixs_la3ni2o7": "unverified_blind_against_raw_counts",
        "full_dmft_solver_internal": "implemented_ed_ipt_and_external_bundle",
        "band_structure_arpes_model": "implemented_spectral_and_dipole_gated_arpes",
        "dynamical_screening_rixs_vertex": "research_exploratory_single_particle_only",
        "s8_defect_pressure_ensembles": "implemented",
        "s8_cross_material_grouped_ood": "implemented",
        "s8_constrained_inverse_design": "implemented",
    }

    return {
        "package": "mattercu",
        "legacy_alias": "nickelsim",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "core_packages": core_status,
        "core_ok": all(v is not None for v in core_status.values()),
        "optional_packages": opt_status,
        "external_binaries": bin_status,
        "registry_counts": counts,
        "plugins": plugins,
        "capability_matrix": capability_matrix,
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format `run_platform_doctor()` dictionary into readable CLI output."""
    lines = [
        f"MatterCU Platform Doctor (formerly NickelSim) | Python {report['python']} | {report['platform']}",
        "Core packages: " + ", ".join(f"{k}={v}" for k, v in report["core_packages"].items()),
        "Optional packages: "
        + ", ".join(f"{k}={v or 'absent'}" for k, v in report["optional_packages"].items()),
        "External DFT/Wannier binaries: "
        + ", ".join(f"{k}={'OK' if v else 'absent'}" for k, v in report["external_binaries"].items()),
        "Registered plugins: " + ", ".join(f"{k}={v}" for k, v in sorted(report["registry_counts"].items())),
        "Capability status:",
    ]
    for cap, st in report["capability_matrix"].items():
        lines.append(f"  - {cap}: {st}")
    return "\n".join(lines)
