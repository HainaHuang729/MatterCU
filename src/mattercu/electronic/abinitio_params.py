"""Ab-initio RIXS parameter assembly: atomic HF references, QE hp.x, cRPA, and p-d downfolding."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from mattercu.contracts.prediction_config import ParameterSpec
from mattercu.electronic.downfolding import (
    MissingMicroscopicParameterError,
    ModelDownfolding,
)
from mattercu.electronic.qe import parse_qe_scf_output
from mattercu.electronic.wannier90 import Wannier90Hamiltonian, parse_wannier90_hr
from mattercu.quantum.atomic import D_ORBITALS

DoubleCountingScheme = Literal["FLL", "AMF", "none"]
VALID_DC_SCHEMES: tuple[str, ...] = ("FLL", "AMF", "none")


@dataclass(frozen=True)
class AtomicEdgeReference:
    """Theoretical Cowan/Hartree-Fock atomic core-level and multiplet reference constants.

    Note: Unscreened atomic Slater integrals F^k, G^k are bare HF values in eV;
    ab-initio RIXS requires explicit solid-state screening factors (typically from cRPA)
    or explicit uncertainty bounds, and uncalibrated core-hole edge energies carry a
    constant DFT Kohn-Sham/self-energy shift relative to synchrotron calibration.
    """

    edge: str
    element: str
    zeta_2p_ev: float
    zeta_3d_ev: float
    core_hole_gamma_ev: float
    atomic_edge_energy_ev: float
    F2_dd_hf_ev: float
    F4_dd_hf_ev: float
    F2_dp_hf_ev: float
    G1_dp_hf_ev: float
    G3_dp_hf_ev: float
    origin: str = "atomic_hartree_fock"
    reference: str = "Cowan Hartree-Fock atomic multiplet tables (de Groot & Kotani 2008)"
    edge_offset_caveat: str = (
        "Uncalibrated theoretical threshold; DFT total-energy differences can differ from "
        "calibrated beamline E_in by several eV and are reported separately."
    )


ATOMIC_CORE_REFERENCE_TABLE: dict[str, AtomicEdgeReference] = {
    "Ni_L3": AtomicEdgeReference(
        edge="Ni_L3",
        element="Ni",
        zeta_2p_ev=11.51,
        zeta_3d_ev=0.083,
        core_hole_gamma_ev=0.30,
        atomic_edge_energy_ev=853.0,
        F2_dd_hf_ev=12.23,
        F4_dd_hf_ev=7.60,
        F2_dp_hf_ev=7.72,
        G1_dp_hf_ev=5.79,
        G3_dp_hf_ev=3.29,
    ),
    "Ni_L2": AtomicEdgeReference(
        edge="Ni_L2",
        element="Ni",
        zeta_2p_ev=11.51,
        zeta_3d_ev=0.083,
        core_hole_gamma_ev=0.45,
        atomic_edge_energy_ev=870.3,
        F2_dd_hf_ev=12.23,
        F4_dd_hf_ev=7.60,
        F2_dp_hf_ev=7.72,
        G1_dp_hf_ev=5.79,
        G3_dp_hf_ev=3.29,
    ),
    "Cu_L3": AtomicEdgeReference(
        edge="Cu_L3",
        element="Cu",
        zeta_2p_ev=13.25,
        zeta_3d_ev=0.102,
        core_hole_gamma_ev=0.30,
        atomic_edge_energy_ev=931.0,
        F2_dd_hf_ev=12.85,
        F4_dd_hf_ev=7.98,
        F2_dp_hf_ev=8.18,
        G1_dp_hf_ev=6.17,
        G3_dp_hf_ev=3.51,
    ),
}


def get_atomic_edge_reference(edge: str) -> AtomicEdgeReference:
    """Return Cowan/HF theoretical atomic core-level constants for an absorption edge."""
    if edge not in ATOMIC_CORE_REFERENCE_TABLE:
        raise MissingMicroscopicParameterError(
            f"Unsupported absorption edge '{edge}'. Available: {sorted(ATOMIC_CORE_REFERENCE_TABLE)}"
        )
    return ATOMIC_CORE_REFERENCE_TABLE[edge]


def generate_qe_hp_input(
    prefix: str,
    outdir: str = "./tmp",
    nq: tuple[int, int, int] = (2, 2, 2),
    conv_thr_chi: float = 1e-8,
    iverbosity: int = 2,
) -> str:
    """Generate a Quantum ESPRESSO `hp.x` DFPT linear-response U/J input file."""
    return "\n".join(
        [
            "&INPUTHP",
            f"  prefix = '{prefix}',",
            f"  outdir = '{outdir}',",
            f"  nq1 = {int(nq[0])},",
            f"  nq2 = {int(nq[1])},",
            f"  nq3 = {int(nq[2])},",
            f"  conv_thr_chi = {conv_thr_chi:.1e},",
            f"  iverbosity = {int(iverbosity)},",
            "/",
        ]
    ) + "\n"


def parse_qe_hp_output(path: str | Path) -> dict[str, Any]:
    """Parse site-resolved linear-response Hubbard U/V/J values from `hp.x` Hubbard_U output."""
    text = Path(path).read_text(encoding="utf-8")
    sites: list[dict[str, Any]] = []
    # Matches QE 7.x hp.x / *.Hubbard_parameters.dat 8-column rows:
    # "  1  1  Cu  1  1  Cu  3d  10.2581"
    pat_qe7 = re.compile(
        r"^\s*(\d+)\s+\d+\s+([A-Za-z0-9_+-]+)\s+\d+\s+\d+\s+[A-Za-z0-9_+-]+\s+([0-9][spdf]|3d|4d|5d|2p)\s+([-+]?\d+\.\d+)",
        re.IGNORECASE | re.MULTILINE,
    )
    for m in pat_qe7.finditer(text):
        sites.append(
            {
                "site_index": int(m.group(1)),
                "species": m.group(2),
                "manifold": m.group(3),
                "u_ev": float(m.group(4)),
            }
        )

    if not sites:
        # Matches compact 4-column summary lines such as:
        # "  1   Ni1   3d    5.1234" or "   1  Ni1  3d  U = 5.1234 eV"
        pat_u = re.compile(
            r"^\s*(\d+)\s+([A-Za-z0-9_+-]+)\s+([0-9][spdf]|3d|4d|5d|2p)\s+(?:U\s*=\s*)?([-+]?\d+\.\d+)",
            re.IGNORECASE | re.MULTILINE,
        )
        for m in pat_u.finditer(text):
            sites.append(
                {
                    "site_index": int(m.group(1)),
                    "species": m.group(2),
                    "manifold": m.group(3),
                    "u_ev": float(m.group(4)),
                }
            )

    pat_j = re.search(r"Hund(?:'s)?\s+J\s*=\s*([-+]?\d+\.\d+)", text, re.IGNORECASE)
    j_ev = float(pat_j.group(1)) if pat_j else None
    if not sites:
        raise MissingMicroscopicParameterError(f"No Hubbard U entries found in QE hp.x output {path}.")

    ni_u = [s["u_ev"] for s in sites if s["species"].lower().startswith("ni") or s["manifold"].lower() == "3d"]
    mean_u = float(np.mean(ni_u if ni_u else [s["u_ev"] for s in sites]))
    return {
        "u_ev": mean_u,
        "j_ev": j_ev,
        "sites": sites,
        "method": "qe_hp_dfpt_linear_response",
        "origin": "ab_initio_lr",
        "double_counting": "FLL",
        "data_category": "dft_computed",
    }


def parse_crpa_uj(path: str | Path) -> dict[str, Any]:
    """Parse screened cRPA Coulomb/Slater parameters with explicit double-counting metadata."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    dc = str(raw.get("double_counting", "FLL"))
    if dc not in VALID_DC_SCHEMES:
        raise ValueError(f"Invalid double_counting '{dc}'. Must be one of {VALID_DC_SCHEMES}.")

    if "F0_dd" in raw:
        f0 = float(raw["F0_dd"])
        f2 = float(raw["F2_dd"])
        f4 = float(raw["F4_dd"])
        jh = (f2 + f4) / 14.0
        u_ev = f0
    elif "U_dd_ev" in raw and "JH_dd_ev" in raw:
        u_ev = float(raw["U_dd_ev"])
        jh = float(raw["JH_dd_ev"])
        f0 = u_ev
        # Racah/Slater F4/F2 = 0.625 ratio for 3d shells
        f2 = jh * 14.0 / 1.625
        f4 = 0.625 * f2
    else:
        raise MissingMicroscopicParameterError(
            f"cRPA file {p} must define (F0_dd, F2_dd, F4_dd) or (U_dd_ev, JH_dd_ev)."
        )

    return {
        "U_dd_ev": float(u_ev),
        "JH_dd_ev": float(jh),
        "F0_dd": float(f0),
        "F2_dd": float(f2),
        "F4_dd": float(f4),
        "F0_dp": float(raw["F0_dp"]) if "F0_dp" in raw else None,
        "F2_dp": float(raw["F2_dp"]) if "F2_dp" in raw else None,
        "G1_dp": float(raw["G1_dp"]) if "G1_dp" in raw else None,
        "G3_dp": float(raw["G3_dp"]) if "G3_dp" in raw else None,
        "screening_model": str(raw.get("screening_model", "cRPA")),
        "target_subspace": str(raw.get("target_subspace", "Ni_3d_O_2p")),
        "double_counting": dc,
        "method": "crpa",
        "origin": "ab_initio_crpa",
        "data_category": "dft_computed",
    }


def extract_dp_cluster_parameters_from_wannier(
    hr: Wannier90Hamiltonian,
    d_orbitals: Sequence[str] = D_ORBITALS,
    p_orbitals: Sequence[str] | None = None,
    double_counting: DoubleCountingScheme = "FLL",
    u_dd_ev: float | None = None,
    n_d_electrons: float | None = None,
) -> dict[str, Any]:
    """Extract 3d crystal field, charge-transfer energy, and p-d hopping from Wannier90 H(R)."""
    if double_counting not in VALID_DC_SCHEMES:
        raise ValueError(f"Invalid double_counting '{double_counting}'.")

    h0 = hr.hopping((0, 0, 0))
    if hr.orbital_labels is None:
        d_idx = list(range(5))
    else:
        missing_d = [o for o in d_orbitals if o not in hr.orbital_labels]
        if missing_d:
            raise MissingMicroscopicParameterError(
                f"Wannier90 Hamiltonian missing required d orbitals {missing_d} (has {hr.orbital_labels})."
            )
        d_idx = [hr.orbital_labels.index(o) for o in d_orbitals]

    h_d = 0.5 * (h0[np.ix_(d_idx, d_idx)] + h0[np.ix_(d_idx, d_idx)].conj().T)
    cf_hole = ModelDownfolding.extract_crystal_field_from_wannier(
        hr, orbital_order=d_orbitals, hole_picture=True
    )

    delta_ct_ev: float | None = None
    v_pd_ev: np.ndarray | None = None
    if p_orbitals is not None and len(p_orbitals) > 0:
        if hr.orbital_labels is None:
            raise MissingMicroscopicParameterError("p_orbitals requires explicit `hr.orbital_labels`.")
        missing_p = [o for o in p_orbitals if o not in hr.orbital_labels]
        if missing_p:
            raise MissingMicroscopicParameterError(
                f"Wannier90 Hamiltonian missing ligand orbitals {missing_p}."
            )
        p_idx = [hr.orbital_labels.index(o) for o in p_orbitals]
        e_d_mean = float(np.mean(np.real(np.diag(h_d))))
        e_p_mean = float(np.mean(np.real(np.diag(h0[np.ix_(p_idx, p_idx)]))))
        raw_charge_transfer = e_d_mean - e_p_mean
        if double_counting == "FLL" and u_dd_ev is not None and n_d_electrons is not None:
            # Zaanen-Sawatzky-Allen bare charge-transfer energy after removing Hartree double counting
            dc_corr = float(u_dd_ev) * (float(n_d_electrons) - 0.5)
            delta_ct_ev = float(raw_charge_transfer - dc_corr)
        else:
            delta_ct_ev = float(raw_charge_transfer)

        # Symmetrized ligand-d hybridization norm across R vectors within first neighbor shell
        v_sq = np.zeros(len(d_idx), dtype=np.float64)
        for r_idx, r_vec in enumerate(hr.r_vectors):
            if np.linalg.norm(r_vec) > 2.5:
                continue
            block = hr.h_r[r_idx][np.ix_(d_idx, p_idx)] / float(hr.degeneracies[r_idx])
            v_sq += np.sum(np.abs(block) ** 2, axis=1)
        v_pd_ev = np.sqrt(v_sq)

    return {
        "crystal_field_hole_ev": np.real(cf_hole),
        "onsite_d_electron_ev": np.real(h_d),
        "delta_ct_ev": delta_ct_ev,
        "v_pd_ev": v_pd_ev,
        "double_counting": double_counting,
        "origin": "ab_initio_dft",
        "data_category": "dft_computed",
    }


@dataclass
class AbInitioCacheManifest:
    """Reproducible workflow cache and resume state for QE -> Wannier90 -> hp.x/cRPA -> EDRIXS."""

    workdir: Path
    material: str
    input_sha256: str
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def hash_file(path: str | Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def record_stage(
        self,
        stage: str,
        converged: bool,
        artifacts: dict[str, str] | None = None,
        software_version: str = "",
        notes: str = "",
    ) -> None:
        self.stages[stage] = {
            "converged": bool(converged),
            "artifacts": dict(artifacts or {}),
            "software_version": software_version,
            "notes": notes,
        }

    def is_stage_complete(self, stage: str) -> bool:
        info = self.stages.get(stage)
        if not info or not info.get("converged", False):
            return False
        for rel in info.get("artifacts", {}).values():
            p = Path(rel) if Path(rel).is_absolute() else (self.workdir / rel)
            if not p.exists():
                return False
        return True

    def save(self, filename: str = "abinitio_manifest.json") -> Path:
        self.workdir.mkdir(parents=True, exist_ok=True)
        out = self.workdir / filename
        out.write_text(
            json.dumps(
                {
                    "workdir": str(self.workdir),
                    "material": self.material,
                    "input_sha256": self.input_sha256,
                    "stages": self.stages,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> AbInitioCacheManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            workdir=Path(raw["workdir"]),
            material=raw["material"],
            input_sha256=raw["input_sha256"],
            stages=dict(raw.get("stages", {})),
        )


def assemble_ab_initio_rixs_parameters(
    edge: str = "Ni_L3",
    workdir: str | Path | None = None,
    hr_path: str | Path | None = None,
    crpa_path: str | Path | None = None,
    hp_out_path: str | Path | None = None,
    scf_out_path: str | Path | None = None,
    slater_reduction_factor: float = 0.75,
    dry_run: bool = False,
    strict_physics: bool = False,
) -> dict[str, Any]:
    """Assemble provenance-tracked Mode A RIXS microscopic parameters from ab-initio outputs.

    Raises `MissingMicroscopicParameterError` when required DFT/Wannier/cRPA/hp.x outputs
    are missing and `dry_run=False`, or when `strict_physics=True` forbids heuristic
    0.75*HF / 1.1*U_dd fallbacks in hp.x-only or partial cRPA workflows. When `dry_run=True`
    and `strict_physics=False`, explicitly marks synthetic fallback values with
    `is_assumption=True` and `empirical_fallback=True`.
    """
    if strict_physics and dry_run:
        raise MissingMicroscopicParameterError(
            "strict_physics=True forbids dry_run=True synthetic placeholder parameters."
        )

    ref = get_atomic_edge_reference(edge)
    wd = Path(workdir) if workdir is not None else None

    hr_p = Path(hr_path) if hr_path else (wd / "04_wannier90" / "wannier90_hr.dat" if wd else None)
    crpa_p = Path(crpa_path) if crpa_path else (wd / "crpa_uj.json" if wd else None)
    hp_p = Path(hp_out_path) if hp_out_path else (wd / "hp.out" if wd else None)
    scf_p = Path(scf_out_path) if scf_out_path else (wd / "02_scf" / "scf.out" if wd else None)

    missing: list[str] = []
    if hr_p is None or not hr_p.exists():
        missing.append("wannier90_hr.dat")
    has_uj = (crpa_p is not None and crpa_p.exists()) or (hp_p is not None and hp_p.exists())
    if not has_uj:
        missing.append("crpa_uj.json or hp.out")

    if missing and not dry_run:
        raise MissingMicroscopicParameterError(
            f"Cannot run Mode A ab-initio RIXS without computed microscopic artifacts {missing}. "
            "Run the QE/Wannier90/(cRPA or hp.x) pipeline first, or pass dry_run=True for a "
            "clearly tagged synthetic structural smoke test."
        )

    params: dict[str, ParameterSpec] = {
        "edge_energy_ev": ParameterSpec(
            value=ref.atomic_edge_energy_ev,
            unit="eV",
            origin="atomic_hartree_fock",
            uncertainty=1.5,
            derivation="atomic_cowan_hartree_fock_edge",
            notes=ref.edge_offset_caveat,
        ),
        "zeta_2p_ev": ParameterSpec(
            value=ref.zeta_2p_ev,
            unit="eV",
            origin="atomic_hartree_fock",
            uncertainty=0.10,
            derivation="atomic_cowan_hartree_fock_2p_soc",
            notes=ref.reference,
        ),
        "zeta_3d_ev": ParameterSpec(
            value=ref.zeta_3d_ev,
            unit="eV",
            origin="atomic_hartree_fock",
            uncertainty=0.015,
            derivation="atomic_cowan_hartree_fock_3d_soc",
            notes=ref.reference,
        ),
        "core_hole_gamma_ev": ParameterSpec(
            value=ref.core_hole_gamma_ev,
            unit="eV",
            origin="atomic_hartree_fock",
            uncertainty=0.05,
            derivation="atomic_core_hole_lifetime",
            notes=ref.reference,
        ),
    }

    if scf_p is not None and scf_p.exists():
        scf = parse_qe_scf_output(scf_p)
        if not scf["converged"]:
            raise MissingMicroscopicParameterError(f"QE SCF at {scf_p} did not converge.")
        scf_sha = AbInitioCacheManifest.hash_file(scf_p)
        params["scf_total_energy_ry"] = ParameterSpec(
            value=scf["total_energy_ry"],
            unit="Ry",
            origin="ab_initio_dft",
            converged=True,
            output_sha256=scf_sha,
            derivation="qe_pw_scf_total_energy",
        )

    if hr_p is not None and hr_p.exists():
        hr_sha = AbInitioCacheManifest.hash_file(hr_p)
        hr_probe = parse_wannier90_hr(hr_p, orbital_labels=None)
        if hr_probe.orbital_labels is None and hr_probe.num_wann == len(D_ORBITALS) and not dry_run:
            hr = Wannier90Hamiltonian(
                num_wann=hr_probe.num_wann,
                r_vectors=hr_probe.r_vectors,
                degeneracies=hr_probe.degeneracies,
                h_r=hr_probe.h_r,
                orbital_labels=D_ORBITALS,
                header=hr_probe.header,
            )
        else:
            hr = hr_probe
        extracted = extract_dp_cluster_parameters_from_wannier(hr, d_orbitals=D_ORBITALS)
        cf_diag = np.diag(extracted["crystal_field_hole_ev"]).tolist()
        params["crystal_field_hole_diag_ev"] = ParameterSpec(
            value=[float(x) for x in cf_diag],
            unit="eV",
            origin="ab_initio_dft",
            uncertainty=0.08,
            output_sha256=hr_sha,
            derivation="wannier90_hr_onsite_hole_diag",
            notes=f"Extracted from {hr_p.name}",
        )
    else:
        params["crystal_field_hole_diag_ev"] = ParameterSpec(
            value=[0.35, 1.45, 1.45, 0.0, 1.30] if "La3Ni2O7" in str(wd or "") else [1.60, 1.90, 1.90, 0.0, 1.75],
            unit="eV",
            origin="explicit_assumption",
            uncertainty=0.15,
            is_assumption=True,
            empirical_fallback=True,
            derivation="dry_run_synthetic_crystal_field",
            notes="DRY-RUN synthetic placeholder crystal field (not DFT-computed).",
        )

    if crpa_p is not None and crpa_p.exists():
        crpa_sha = AbInitioCacheManifest.hash_file(crpa_p)
        crpa = parse_crpa_uj(crpa_p)
        missing_crpa_cv = [k for k in ("F0_dp", "F2_dp", "G1_dp", "G3_dp") if crpa.get(k) is None]
        if strict_physics and missing_crpa_cv:
            raise MissingMicroscopicParameterError(
                f"Partial cRPA JSON at {crpa_p} is missing core-valence integrals {missing_crpa_cv}; "
                "strict_physics=True forbids fallback 1.1*U_dd or 0.75*HF Slater values."
            )
        params["U_dd_ev"] = ParameterSpec(
            value=crpa["U_dd_ev"], unit="eV", origin="ab_initio_crpa", uncertainty=0.5,
            output_sha256=crpa_sha, derivation="crpa_screened_U_dd",
            notes=f"cRPA DC={crpa['double_counting']}",
        )
        params["JH_dd_ev"] = ParameterSpec(
            value=crpa["JH_dd_ev"], unit="eV", origin="ab_initio_crpa", uncertainty=0.08,
            output_sha256=crpa_sha, derivation="crpa_screened_JH_dd",
        )
        params["F2_dd_ev"] = ParameterSpec(
            value=crpa["F2_dd"], unit="eV", origin="ab_initio_crpa", uncertainty=0.6,
            output_sha256=crpa_sha, derivation="crpa_slater_F2_dd",
        )
        params["F4_dd_ev"] = ParameterSpec(
            value=crpa["F4_dd"], unit="eV", origin="ab_initio_crpa", uncertainty=0.4,
            output_sha256=crpa_sha, derivation="crpa_slater_F4_dd",
        )
        params["F0_dp_ev"] = ParameterSpec(
            value=crpa["F0_dp"] if crpa["F0_dp"] is not None else 1.1 * crpa["U_dd_ev"],
            unit="eV",
            origin="ab_initio_crpa" if crpa["F0_dp"] is not None else "explicit_assumption",
            uncertainty=0.6,
            is_assumption=crpa["F0_dp"] is None,
            empirical_fallback=crpa["F0_dp"] is None,
            output_sha256=crpa_sha if crpa["F0_dp"] is not None else "",
            derivation="crpa_screened_F0_dp" if crpa["F0_dp"] is not None else "empirical_1p1_U_dd_fallback",
        )
        params["F2_dp_ev"] = ParameterSpec(
            value=crpa["F2_dp"] if crpa["F2_dp"] is not None else slater_reduction_factor * ref.F2_dp_hf_ev,
            unit="eV",
            origin="ab_initio_crpa" if crpa["F2_dp"] is not None else "atomic_hartree_fock",
            uncertainty=0.5,
            is_assumption=crpa["F2_dp"] is None,
            empirical_fallback=crpa["F2_dp"] is None,
            output_sha256=crpa_sha if crpa["F2_dp"] is not None else "",
            derivation="crpa_slater_F2_dp" if crpa["F2_dp"] is not None else f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["G1_dp_ev"] = ParameterSpec(
            value=crpa["G1_dp"] if crpa["G1_dp"] is not None else slater_reduction_factor * ref.G1_dp_hf_ev,
            unit="eV",
            origin="ab_initio_crpa" if crpa["G1_dp"] is not None else "atomic_hartree_fock",
            uncertainty=0.4,
            is_assumption=crpa["G1_dp"] is None,
            empirical_fallback=crpa["G1_dp"] is None,
            output_sha256=crpa_sha if crpa["G1_dp"] is not None else "",
            derivation="crpa_slater_G1_dp" if crpa["G1_dp"] is not None else f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["G3_dp_ev"] = ParameterSpec(
            value=crpa["G3_dp"] if crpa["G3_dp"] is not None else slater_reduction_factor * ref.G3_dp_hf_ev,
            unit="eV",
            origin="ab_initio_crpa" if crpa["G3_dp"] is not None else "atomic_hartree_fock",
            uncertainty=0.3,
            is_assumption=crpa["G3_dp"] is None,
            empirical_fallback=crpa["G3_dp"] is None,
            output_sha256=crpa_sha if crpa["G3_dp"] is not None else "",
            derivation="crpa_slater_G3_dp" if crpa["G3_dp"] is not None else f"{slater_reduction_factor:.2f}*HF_fallback",
        )
    elif hp_p is not None and hp_p.exists():
        if strict_physics:
            raise MissingMicroscopicParameterError(
                f"hp.x-only workflow at {hp_p} supplies Hubbard U_dd (and optional J_H) without screened "
                "multipole Slater integrals (F2_dd_ev, F4_dd_ev, F0_dp_ev, F2_dp_ev, G1_dp_ev, G3_dp_ev); "
                "strict_physics=True forbids fabricating these via 0.75*HF or 1.15*U_dd."
            )
        hp_sha = AbInitioCacheManifest.hash_file(hp_p)
        hp = parse_qe_hp_output(hp_p)
        u_ev = hp["u_ev"]
        jh_ev = hp["j_ev"] if hp["j_ev"] is not None else 0.75
        f2_dd = slater_reduction_factor * ref.F2_dd_hf_ev
        f4_dd = slater_reduction_factor * ref.F4_dd_hf_ev
        params["U_dd_ev"] = ParameterSpec(
            value=u_ev, unit="eV", origin="ab_initio_lr", uncertainty=0.5,
            output_sha256=hp_sha, derivation="qe_hp_dfpt_linear_response", notes="QE hp.x DFPT",
        )
        params["JH_dd_ev"] = ParameterSpec(
            value=jh_ev,
            unit="eV",
            origin="ab_initio_lr" if hp["j_ev"] is not None else "atomic_hartree_fock",
            uncertainty=0.10,
            is_assumption=hp["j_ev"] is None,
            empirical_fallback=hp["j_ev"] is None,
            output_sha256=hp_sha if hp["j_ev"] is not None else "",
            derivation="qe_hp_dfpt_JH" if hp["j_ev"] is not None else "empirical_0p75eV_JH_fallback",
        )
        params["F2_dd_ev"] = ParameterSpec(
            value=f2_dd, unit="eV", origin="atomic_hartree_fock", uncertainty=0.7,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["F4_dd_ev"] = ParameterSpec(
            value=f4_dd, unit="eV", origin="atomic_hartree_fock", uncertainty=0.5,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["F0_dp_ev"] = ParameterSpec(
            value=1.15 * u_ev, unit="eV", origin="explicit_assumption", uncertainty=0.6,
            is_assumption=True, empirical_fallback=True, derivation="empirical_1p15_U_dd_fallback",
            notes="Screened core-valence monopole U_dp estimate from U_dd",
        )
        params["F2_dp_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.F2_dp_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.5,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["G1_dp_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.G1_dp_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.4,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["G3_dp_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.G3_dp_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.3,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
    else:
        # dry_run synthetic placeholders explicitly labeled as assumptions
        params["U_dd_ev"] = ParameterSpec(
            value=5.5, unit="eV", origin="explicit_assumption", uncertainty=0.6,
            is_assumption=True, empirical_fallback=True, derivation="dry_run_synthetic_U_dd",
            notes="DRY-RUN synthetic Hubbard U_dd",
        )
        params["JH_dd_ev"] = ParameterSpec(
            value=0.75, unit="eV", origin="explicit_assumption", uncertainty=0.10,
            is_assumption=True, empirical_fallback=True, derivation="dry_run_synthetic_JH_dd",
            notes="DRY-RUN synthetic Hund J_H",
        )
        params["F2_dd_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.F2_dd_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.7,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["F4_dd_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.F4_dd_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.5,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["F0_dp_ev"] = ParameterSpec(
            value=6.2, unit="eV", origin="explicit_assumption", uncertainty=0.7,
            is_assumption=True, empirical_fallback=True, derivation="dry_run_synthetic_F0_dp",
        )
        params["F2_dp_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.F2_dp_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.5,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["G1_dp_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.G1_dp_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.4,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )
        params["G3_dp_ev"] = ParameterSpec(
            value=slater_reduction_factor * ref.G3_dp_hf_ev, unit="eV", origin="atomic_hartree_fock", uncertainty=0.3,
            is_assumption=True, empirical_fallback=True, derivation=f"{slater_reduction_factor:.2f}*HF_fallback",
        )

    return params
