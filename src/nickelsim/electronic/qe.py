"""Quantum ESPRESSO (`pw.x`) input generation, output parsing, and subprocess runner."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nickelsim.structure.crystal import Material, Site

RY_TO_EV: float = 13.605693122994
BOHR_TO_ANGSTROM: float = 0.529177210903
KBAR_TO_GPA: float = 0.1

# Standard atomic masses [u] for common quantum-material elements
_ATOMIC_MASSES: dict[str, float] = {
    "H": 1.008,
    "O": 15.999,
    "F": 18.998,
    "Al": 26.982,
    "Fe": 55.845,
    "Co": 58.933,
    "Ni": 58.693,
    "Cu": 63.546,
    "Sr": 87.62,
    "Ba": 137.327,
    "La": 138.905,
    "Pr": 140.908,
    "Nd": 144.242,
    "Sm": 150.36,
    "Eu": 151.964,
}


def _validate_pseudopotentials(material: Material, pseudopotentials: dict[str, str]) -> list[str]:
    unique_species = list(dict.fromkeys(s.species for s in material.sites))
    for sp in unique_species:
        if sp not in pseudopotentials:
            raise ValueError(
                f"Missing pseudopotential filename for species '{sp}' in `pseudopotentials`."
            )
    return unique_species


def _format_pw_cards(
    material: Material,
    unique_species: Sequence[str],
    pseudopotentials: dict[str, str],
    hubbard_u: dict[str, float] | None = None,
) -> list[str]:
    lines = ["ATOMIC_SPECIES"]
    for sp in unique_species:
        mass = _ATOMIC_MASSES.get(sp, 50.0)
        lines.append(f"  {sp:<4s} {mass:8.4f} {pseudopotentials[sp]}")

    lines.append("CELL_PARAMETERS angstrom")
    for row in material.lattice:
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")

    lines.append("ATOMIC_POSITIONS crystal")
    for s in material.sites:
        fx, fy, fz = s.frac_coords
        lines.append(f"  {s.species:<4s} {fx:14.10f} {fy:14.10f} {fz:14.10f}")

    if hubbard_u:
        lines.append("HUBBARD (ortho-atomic)")
        for orbital_key, u_val in hubbard_u.items():
            lines.append(f"  U {orbital_key} {float(u_val):.4f}")
    return lines


def _format_system_magnetization(
    material: Material,
    unique_species: Sequence[str],
    spin_polarized: bool,
    starting_magnetization: dict[str, float] | None,
) -> list[str]:
    if not spin_polarized:
        return []
    lines: list[str] = []
    for idx, sp in enumerate(unique_species, start=1):
        mag = (
            float(starting_magnetization[sp])
            if (starting_magnetization and sp in starting_magnetization)
            else (0.5 if any(s.species == sp and s.magnetic for s in material.sites) else 0.0)
        )
        lines.append(f"  starting_magnetization({idx}) = {mag:.4f},")
    return lines


def generate_qe_scf_input(
    material: Material,
    prefix: str,
    pseudopotentials: dict[str, str],
    ecutwfc_ry: float = 60.0,
    ecutrho_ry: float = 480.0,
    kgrid: tuple[int, int, int] = (8, 8, 4),
    hubbard_u: dict[str, float] | None = None,
    spin_polarized: bool = True,
    starting_magnetization: dict[str, float] | None = None,
) -> str:
    """Generate a Quantum ESPRESSO `pw.x` SCF input script from `Material`.

    Requires explicit `pseudopotentials` mapping for every chemical species present;
    never guesses missing pseudopotential filenames or Hubbard U values.
    """
    unique_species = _validate_pseudopotentials(material, pseudopotentials)
    nspin = 2 if spin_polarized else 1
    lines = [
        "&CONTROL",
        "  calculation = 'scf',",
        f"  prefix = '{prefix}',",
        "  outdir = './tmp',",
        "  pseudo_dir = './pseudo',",
        "  tprnfor = .true.,",
        "  tstress = .true.,",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(material.sites)},",
        f"  ntyp = {len(unique_species)},",
        f"  ecutwfc = {float(ecutwfc_ry):.2f},",
        f"  ecutrho = {float(ecutrho_ry):.2f},",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        "  degauss = 0.01,",
        f"  nspin = {nspin},",
        *_format_system_magnetization(material, unique_species, spin_polarized, starting_magnetization),
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-9,",
        "  mixing_beta = 0.3,",
        "/",
        *_format_pw_cards(material, unique_species, pseudopotentials, hubbard_u=None),
        "K_POINTS automatic",
        f"  {int(kgrid[0])} {int(kgrid[1])} {int(kgrid[2])} 0 0 0",
    ]
    if hubbard_u:
        lines.append("HUBBARD (ortho-atomic)")
        for orbital_key, u_val in hubbard_u.items():
            lines.append(f"  U {orbital_key} {float(u_val):.4f}")
    return "\n".join(lines) + "\n"


def generate_qe_vc_relax_input(
    material: Material,
    prefix: str,
    pseudopotentials: dict[str, str],
    press_gpa: float = 0.0,
    cell_dofree: str = "all",
    ecutwfc_ry: float = 60.0,
    ecutrho_ry: float = 480.0,
    kgrid: tuple[int, int, int] = (8, 8, 4),
    hubbard_u: dict[str, float] | None = None,
    spin_polarized: bool = True,
    starting_magnetization: dict[str, float] | None = None,
    etot_conv_thr: float = 1e-5,
    forc_conv_thr: float = 1e-4,
    press_conv_thr_kbar: float = 0.5,
) -> str:
    """Generate a Quantum ESPRESSO `pw.x` variable-cell relaxation (`vc-relax`) input."""
    unique_species = _validate_pseudopotentials(material, pseudopotentials)
    nspin = 2 if spin_polarized else 1
    press_kbar = float(press_gpa) * 10.0
    lines = [
        "&CONTROL",
        "  calculation = 'vc-relax',",
        f"  prefix = '{prefix}',",
        "  outdir = './tmp',",
        "  pseudo_dir = './pseudo',",
        "  tprnfor = .true.,",
        "  tstress = .true.,",
        f"  etot_conv_thr = {float(etot_conv_thr):.3e},",
        f"  forc_conv_thr = {float(forc_conv_thr):.3e},",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(material.sites)},",
        f"  ntyp = {len(unique_species)},",
        f"  ecutwfc = {float(ecutwfc_ry):.2f},",
        f"  ecutrho = {float(ecutrho_ry):.2f},",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        "  degauss = 0.01,",
        f"  nspin = {nspin},",
        *_format_system_magnetization(material, unique_species, spin_polarized, starting_magnetization),
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-9,",
        "  mixing_beta = 0.3,",
        "/",
        "&IONS",
        "  ion_dynamics = 'bfgs',",
        "/",
        "&CELL",
        "  cell_dynamics = 'bfgs',",
        f"  press = {press_kbar:.4f},",
        f"  press_conv_thr = {float(press_conv_thr_kbar):.4f},",
        f"  cell_dofree = '{cell_dofree}',",
        "/",
        *_format_pw_cards(material, unique_species, pseudopotentials, hubbard_u=None),
        "K_POINTS automatic",
        f"  {int(kgrid[0])} {int(kgrid[1])} {int(kgrid[2])} 0 0 0",
    ]
    if hubbard_u:
        lines.append("HUBBARD (ortho-atomic)")
        for orbital_key, u_val in hubbard_u.items():
            lines.append(f"  U {orbital_key} {float(u_val):.4f}")
    return "\n".join(lines) + "\n"


def generate_qe_nscf_input(
    material: Material,
    prefix: str,
    pseudopotentials: dict[str, str],
    kgrid: tuple[int, int, int] = (8, 8, 4),
    nbnd: int | None = None,
    ecutwfc_ry: float = 60.0,
    ecutrho_ry: float = 480.0,
    hubbard_u: dict[str, float] | None = None,
    spin_polarized: bool = True,
    starting_magnetization: dict[str, float] | None = None,
) -> str:
    """Generate a Quantum ESPRESSO `pw.x` NSCF input with uniform crystal k-mesh for Wannier90."""
    unique_species = _validate_pseudopotentials(material, pseudopotentials)
    nspin = 2 if spin_polarized else 1
    nx, ny, nz = (int(kgrid[0]), int(kgrid[1]), int(kgrid[2]))
    total_k = nx * ny * nz
    weight = 1.0 / float(total_k)

    lines = [
        "&CONTROL",
        "  calculation = 'nscf',",
        f"  prefix = '{prefix}',",
        "  outdir = './tmp',",
        "  pseudo_dir = './pseudo',",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(material.sites)},",
        f"  ntyp = {len(unique_species)},",
        f"  ecutwfc = {float(ecutwfc_ry):.2f},",
        f"  ecutrho = {float(ecutrho_ry):.2f},",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        "  degauss = 0.01,",
        f"  nspin = {nspin},",
        "  nosym = .true.,",
        "  noinv = .true.,",
    ]
    if nbnd is not None:
        lines.append(f"  nbnd = {int(nbnd)},")
    lines.extend(_format_system_magnetization(material, unique_species, spin_polarized, starting_magnetization))
    lines.extend(
        [
            "/",
            "&ELECTRONS",
            "  conv_thr = 1.0d-9,",
            "  mixing_beta = 0.3,",
            "/",
            *_format_pw_cards(material, unique_species, pseudopotentials, hubbard_u=None),
            "K_POINTS crystal",
            f"{total_k}",
        ]
    )
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                lines.append(
                    f"  {ix / nx:12.8f} {iy / ny:12.8f} {iz / nz:12.8f} {weight:14.10f}"
                )
    if hubbard_u:
        lines.append("HUBBARD (ortho-atomic)")
        for orbital_key, u_val in hubbard_u.items():
            lines.append(f"  U {orbital_key} {float(u_val):.4f}")
    return "\n".join(lines) + "\n"


def generate_pw2wannier90_input(
    prefix: str,
    seedname: str,
    spin_component: str = "none",
    outdir: str = "./tmp",
) -> str:
    """Generate a Quantum ESPRESSO `pw2wannier90.x` input file."""
    return "\n".join(
        [
            "&INPUTPP",
            f"  outdir = '{outdir}',",
            f"  prefix = '{prefix}',",
            f"  seedname = '{seedname}',",
            f"  spin_component = '{spin_component}',",
            "  write_mmn = .true.,",
            "  write_amn = .true.,",
            "  write_unk = .false.,",
            "/",
            "",
        ]
    )


def parse_qe_scf_output(path: str | Path) -> dict[str, Any]:
    """Parse converged energy, Fermi energy, and magnetizations from Quantum ESPRESSO `pw.out`."""
    text = Path(path).read_text(encoding="utf-8")
    converged = "convergence has been achieved" in text

    e_matches = re.findall(r"!\s+total energy\s+=\s+([-+]?\d+\.\d+)\s+Ry", text)
    total_energy_ry = float(e_matches[-1]) if e_matches else None

    ef_matches = re.findall(r"the Fermi energy is\s+([-+]?\d+\.\d+)\s+ev", text, flags=re.IGNORECASE)
    fermi_ev = float(ef_matches[-1]) if ef_matches else None

    tot_mag_matches = re.findall(r"total magnetization\s+=\s+([-+]?\d+\.\d+)\s+Bohr mag/cell", text)
    abs_mag_matches = re.findall(r"absolute magnetization\s+=\s+([-+]?\d+\.\d+)\s+Bohr mag/cell", text)

    return {
        "converged": converged,
        "total_energy_ry": total_energy_ry,
        "total_energy_ev": total_energy_ry * RY_TO_EV if total_energy_ry is not None else None,
        "fermi_energy_ev": fermi_ev,
        "total_magnetization_bohr": float(tot_mag_matches[-1]) if tot_mag_matches else None,
        "absolute_magnetization_bohr": float(abs_mag_matches[-1]) if abs_mag_matches else None,
    }


def parse_qe_vc_relax_output(
    path: str | Path,
    template_material: Material | None = None,
) -> dict[str, Any]:
    """Parse final structure, energy, enthalpy, and pressure from QE `vc-relax` output."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()
    base = parse_qe_scf_output(path)
    converged = ("bfgs converged" in text.lower()) or ("final enthalpy" in text.lower()) or base["converged"]

    enth_matches = re.findall(r"Final enthalpy\s*=\s*([-+]?\d+\.\d+)\s*Ry", text)
    enthalpy_ry = float(enth_matches[-1]) if enth_matches else None

    press_matches = re.findall(r"P=\s*([-+]?\d+\.\d+)", text)
    pressure_kbar = float(press_matches[-1]) if press_matches else None

    alat_matches = re.findall(r"celldm\(1\)\s*=\s*([-+]?\d+\.\d+)", text)
    alat_bohr = float(alat_matches[-1]) if alat_matches else None

    # Find last CELL_PARAMETERS block and last ATOMIC_POSITIONS block
    cell_lattice: np.ndarray | None = None
    species_list: list[str] = []
    coords_list: list[np.ndarray] = []
    pos_unit = "crystal"

    for i, line in enumerate(lines):
        s = line.strip()
        if s.upper().startswith("CELL_PARAMETERS"):
            unit_m = re.search(r"CELL_PARAMETERS\s*(?:\(([^)]+)\)|([a-zA-Z]+))?", s, re.IGNORECASE)
            unit_raw = ""
            if unit_m:
                unit_raw = (unit_m.group(1) or unit_m.group(2) or "angstrom").strip().lower()
            rows = []
            for k in range(1, 4):
                if i + k < len(lines):
                    vals = [float(x) for x in lines[i + k].split()[:3]]
                    if len(vals) == 3:
                        rows.append(vals)
            if len(rows) == 3:
                arr = np.asarray(rows, dtype=np.float64)
                if "bohr" in unit_raw:
                    arr = arr * BOHR_TO_ANGSTROM
                elif "alat" in unit_raw and alat_bohr is not None:
                    arr = arr * (alat_bohr * BOHR_TO_ANGSTROM)
                cell_lattice = arr

        elif s.upper().startswith("ATOMIC_POSITIONS"):
            unit_m = re.search(r"ATOMIC_POSITIONS\s*(?:\(([^)]+)\)|([a-zA-Z]+))?", s, re.IGNORECASE)
            pos_unit = "crystal"
            if unit_m:
                pos_unit = (unit_m.group(1) or unit_m.group(2) or "crystal").strip().lower()
            tmp_sp: list[str] = []
            tmp_xyz: list[np.ndarray] = []
            k = i + 1
            while k < len(lines):
                toks = lines[k].strip().split()
                if not toks or toks[0].lower() in ("end", "k_points", "cell_parameters"):
                    break
                if len(toks) >= 4:
                    try:
                        xyz = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
                    except ValueError:
                        break
                    tmp_sp.append(toks[0])
                    tmp_xyz.append(xyz)
                    k += 1
                else:
                    break
            if tmp_sp:
                species_list = tmp_sp
                coords_list = tmp_xyz

    relaxed_material: Material | None = None
    if cell_lattice is not None and species_list:
        raw_coords = np.vstack(coords_list)
        if "angstrom" in pos_unit:
            frac_all = raw_coords @ np.linalg.inv(cell_lattice)
        elif "bohr" in pos_unit:
            frac_all = (raw_coords * BOHR_TO_ANGSTROM) @ np.linalg.inv(cell_lattice)
        else:
            frac_all = raw_coords

        sites: list[Site] = []
        tmpl_sites = template_material.sites if template_material is not None else None
        for idx, (sp, fc) in enumerate(zip(species_list, frac_all)):
            if tmpl_sites is not None and idx < len(tmpl_sites):
                ts = tmpl_sites[idx]
                sites.append(
                    Site(
                        species=sp,
                        frac_coords=fc,
                        spin=ts.spin,
                        g_factor=ts.g_factor,
                        magnetic=ts.magnetic,
                        label=ts.label,
                        ion_type=ts.ion_type,
                    )
                )
            else:
                sites.append(
                    Site(
                        species=sp,
                        frac_coords=fc,
                        spin=0.5 if sp in ("Cu", "Ni", "Fe", "Eu", "Co", "Mn") else 0.0,
                        magnetic=sp in ("Cu", "Ni", "Fe", "Eu", "Co", "Mn"),
                        label=f"{sp}{idx + 1}",
                    )
                )
        name = template_material.name if template_material is not None else Path(path).stem
        relaxed_material = Material(
            lattice=cell_lattice,
            sites=sites,
            name=name,
            metadata={
                "data_category": "dft_computed",
                "parameter_source": "ab_initio",
                "reference": f"Quantum ESPRESSO vc-relax ({Path(path).name})",
                "pressure_gpa": pressure_kbar * KBAR_TO_GPA if pressure_kbar is not None else None,
            },
        )

    return {
        **base,
        "converged": converged,
        "final_enthalpy_ry": enthalpy_ry,
        "final_enthalpy_ev": enthalpy_ry * RY_TO_EV if enthalpy_ry is not None else None,
        "pressure_kbar": pressure_kbar,
        "pressure_gpa": pressure_kbar * KBAR_TO_GPA if pressure_kbar is not None else None,
        "relaxed_material": relaxed_material,
    }


def run_qe_scf(
    input_path: str | Path,
    output_path: str | Path,
    executable: str = "pw.x",
    timeout_s: int = 3600,
) -> dict[str, Any]:
    """Run external Quantum ESPRESSO `pw.x` executable via subprocess (requires QE installed)."""
    exe = shutil.which(executable)
    if exe is None:
        raise FileNotFoundError(
            f"Quantum ESPRESSO executable '{executable}' not found on PATH. "
            "Install Quantum ESPRESSO separately or run on an HPC cluster and parse `pw.out` with `parse_qe_scf_output`."
        )
    in_text = Path(input_path).read_text(encoding="utf-8")
    proc = subprocess.run(
        [exe],
        input=in_text,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=True,
    )
    Path(output_path).write_text(proc.stdout, encoding="utf-8")
    return parse_qe_scf_output(output_path)
