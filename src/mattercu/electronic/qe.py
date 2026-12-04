"""Quantum ESPRESSO (`pw.x`) input generation, output parsing, and subprocess runner."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.structure.crystal import Material, Site

RY_TO_EV: float = 13.605693122994
BOHR_TO_ANGSTROM: float = 0.529177210903
KBAR_TO_GPA: float = 0.1
THZ_TO_MEV: float = 4.135667696
CM1_TO_MEV: float = 0.12398419843320026
CM1_TO_THZ: float = 0.0299792458

# Standard atomic masses [u] for natural isotope compositions.
# Additional dopants use https://ciaaw.org/abridged-atomic-weights.htm (2024).
_ATOMIC_MASSES: dict[str, float] = {
    "H": 1.008,
    "He": 4.0026,
    "Li": 6.94,
    "Be": 9.0122,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Ne": 20.180,
    "Na": 22.990,
    "Mg": 24.305,
    "Al": 26.982,
    "Si": 28.085,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.95,
    "K": 39.098,
    "Ca": 40.078,
    "Sc": 44.956,
    "Ti": 47.867,
    "V": 50.942,
    "Cr": 51.996,
    "Mn": 54.938,
    "Fe": 55.845,
    "Co": 58.933,
    "Ni": 58.693,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.630,
    "As": 74.922,
    "Se": 78.971,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.468,
    "Sr": 87.62,
    "Y": 88.906,
    "Zr": 91.222,
    "Nb": 92.906,
    "Mo": 95.95,
    "Ru": 101.07,
    "Rh": 102.91,
    "Pd": 106.42,
    "Ag": 107.87,
    "Cd": 112.41,
    "In": 114.82,
    "Sn": 118.71,
    "Sb": 121.76,
    "Te": 127.60,
    "I": 126.90,
    "Xe": 131.29,
    "Cs": 132.91,
    "Ba": 137.327,
    "La": 138.905,
    "Ce": 140.12,
    "Pr": 140.908,
    "Nd": 144.242,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.93,
    "Dy": 162.50,
    "Ho": 164.93,
    "Er": 167.26,
    "Tm": 168.93,
    "Yb": 173.05,
    "Lu": 174.97,
    "Hf": 178.49,
    "Ta": 180.95,
    "W": 183.84,
    "Re": 186.21,
    "Os": 190.23,
    "Ir": 192.22,
    "Pt": 195.08,
    "Au": 196.97,
    "Hg": 200.59,
    "Tl": 204.38,
    "Pb": 207.2,
    "Bi": 208.98,
    "Th": 232.04,
    "Pa": 231.04,
    "U": 238.03,
}


def _resolve_qe_species(
    material: Material,
    pseudopotentials: dict[str, str],
    starting_magnetization: dict[str, float] | None = None,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Resolve QE species tags (per-element or per-site-label for AFM) and validate UPFs."""
    site_tags: list[str] = []
    tag_to_element: dict[str, str] = {}
    for s in material.sites:
        tag = s.label if (starting_magnetization and s.label in starting_magnetization) else s.species
        site_tags.append(tag)
        tag_to_element.setdefault(tag, s.species)

    unique_tags = list(dict.fromkeys(site_tags))
    for tag in unique_tags:
        elem = tag_to_element[tag]
        if tag not in pseudopotentials and elem not in pseudopotentials:
            raise ValueError(
                f"Missing pseudopotential filename for species '{elem}' (tag '{tag}') in `pseudopotentials`."
            )
    return unique_tags, site_tags, tag_to_element


def _qe_card_labels(unique_tags: Sequence[str], tag_to_element: dict[str, str]) -> dict[str, str]:
    """Keep short QE labels and assign distinct three-character aliases to longer site labels."""
    labels = {tag: tag for tag in unique_tags if len(tag) <= 3}
    reserved = {tag.casefold() for tag in (*labels, *tag_to_element.values())}
    for tag in unique_tags:
        if tag in labels:
            continue
        elem = tag_to_element[tag]
        if len(elem) not in (1, 2):
            raise ValueError(f"Invalid QE element symbol {elem!r}")
        suffixes = [str(i) for i in range(1, 10 ** (3 - len(elem)))]
        suffixes.extend("0ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        for suffix in suffixes:
            label = elem + suffix
            if label.casefold() not in reserved:
                labels[tag] = label
                reserved.add(label.casefold())
                break
        else:
            raise ValueError(f"Too many distinct {elem} species for QE's three-character labels")
    return labels


def _format_pw_cards(
    material: Material,
    unique_tags: Sequence[str],
    site_tags: Sequence[str],
    tag_to_element: dict[str, str],
    pseudopotentials: dict[str, str],
    atomic_masses: dict[str, float] | None = None,
) -> list[str]:
    labels = _qe_card_labels(unique_tags, tag_to_element)
    lines = ["ATOMIC_SPECIES"]
    for tag in unique_tags:
        elem = tag_to_element[tag]
        if atomic_masses is None:
            mass = _ATOMIC_MASSES.get(elem, 50.0)
        else:
            mass = atomic_masses.get(elem, _ATOMIC_MASSES.get(elem))
            if mass is None or not np.isfinite(mass) or mass <= 0:
                raise ValueError(f"Supply a positive atomic mass in u for {elem}")
        upf = pseudopotentials.get(tag) or pseudopotentials[elem]
        lines.append(f"  {labels[tag]:<4s} {mass:8.4f} {upf}")

    lines.append("CELL_PARAMETERS angstrom")
    for row in material.lattice:
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")

    lines.append("ATOMIC_POSITIONS crystal")
    for tag, s in zip(site_tags, material.sites):
        fx, fy, fz = s.frac_coords
        lines.append(f"  {labels[tag]:<4s} {fx:14.10f} {fy:14.10f} {fz:14.10f}")
    return lines


def _format_hubbard_card(
    hubbard_u: dict[str, float] | None,
    unique_tags: Sequence[str],
    tag_to_element: dict[str, str],
) -> list[str]:
    if not hubbard_u:
        return []
    labels = _qe_card_labels(unique_tags, tag_to_element)
    lines = ["HUBBARD (ortho-atomic)"]
    for orbital_key, u_val in hubbard_u.items():
        if not np.isfinite(float(u_val)):
            raise ValueError(f"Hubbard U for {orbital_key} must be finite")
        if "-" in orbital_key:
            sp_part, orb_part = orbital_key.rsplit("-", 1)
            matching_tags = [t for t in unique_tags if t == sp_part or tag_to_element[t] == sp_part]
            if matching_tags:
                for tag in matching_tags:
                    if sp_part == tag or f"{tag}-{orb_part}" not in hubbard_u:
                        lines.append(f"  U {labels[tag]}-{orb_part} {float(u_val):.4f}")
                continue
        lines.append(f"  U {orbital_key} {float(u_val):.4f}")
    return lines


def _format_spin_and_charge(
    material: Material,
    unique_tags: Sequence[str],
    site_tags: Sequence[str],
    tag_to_element: dict[str, str],
    spin_polarized: bool,
    starting_magnetization: dict[str, float] | None,
    tot_charge: float | None = None,
    tot_magnetization: float | None = None,
) -> list[str]:
    lines = []
    if tot_charge is not None:
        if not np.isfinite(tot_charge):
            raise ValueError("tot_charge must be finite")
        lines.append(f"  tot_charge = {tot_charge:g},")
    if tot_magnetization is not None:
        if not spin_polarized or starting_magnetization or not np.isfinite(tot_magnetization):
            raise ValueError(
                "Fixed total magnetization requires collinear spin and no starting_magnetization"
            )
        return [*lines, f"  tot_magnetization = {tot_magnetization:g},"]
    if not spin_polarized:
        return lines
    for idx, tag in enumerate(unique_tags, start=1):
        elem = tag_to_element[tag]
        if starting_magnetization and tag in starting_magnetization:
            mag = float(starting_magnetization[tag])
        elif starting_magnetization and elem in starting_magnetization:
            mag = float(starting_magnetization[elem])
        else:
            has_mag = any(st == tag and s.magnetic for st, s in zip(site_tags, material.sites))
            mag = 0.5 if has_mag else 0.0
        if not np.isfinite(mag):
            raise ValueError(f"Starting magnetization for {tag} must be finite")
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
    outdir: str = "./tmp",
    pseudo_dir: str = "./pseudo",
    *,
    tot_charge: float | None = None,
    tot_magnetization: float | None = None,
    atomic_masses: dict[str, float] | None = None,
) -> str:
    """Generate a Quantum ESPRESSO `pw.x` SCF input script from `Material`.

    Requires explicit `pseudopotentials` mapping for every chemical species present;
    never guesses missing pseudopotential filenames or Hubbard U values.
    """
    unique_tags, site_tags, tag_to_element = _resolve_qe_species(
        material, pseudopotentials, starting_magnetization if spin_polarized else None
    )
    nspin = 2 if spin_polarized else 1
    lines = [
        "&CONTROL",
        "  calculation = 'scf',",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  pseudo_dir = '{pseudo_dir}',",
        "  tprnfor = .true.,",
        "  tstress = .true.,",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(material.sites)},",
        f"  ntyp = {len(unique_tags)},",
        f"  ecutwfc = {float(ecutwfc_ry):.2f},",
        f"  ecutrho = {float(ecutrho_ry):.2f},",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        "  degauss = 0.01,",
        f"  nspin = {nspin},",
        *_format_spin_and_charge(
            material,
            unique_tags,
            site_tags,
            tag_to_element,
            spin_polarized,
            starting_magnetization,
            tot_charge,
            tot_magnetization,
        ),
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-9,",
        "  mixing_beta = 0.3,",
        "/",
        *_format_pw_cards(material, unique_tags, site_tags, tag_to_element, pseudopotentials, atomic_masses),
        "K_POINTS automatic",
        f"  {int(kgrid[0])} {int(kgrid[1])} {int(kgrid[2])} 0 0 0",
        *_format_hubbard_card(hubbard_u, unique_tags, tag_to_element),
    ]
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
    outdir: str = "./tmp",
    pseudo_dir: str = "./pseudo",
    *,
    variable_cell: bool = True,
    tot_charge: float | None = None,
    tot_magnetization: float | None = None,
    atomic_masses: dict[str, float] | None = None,
) -> str:
    """Generate a QE BFGS relaxation, optionally fixing the cell at its input geometry."""
    unique_tags, site_tags, tag_to_element = _resolve_qe_species(
        material, pseudopotentials, starting_magnetization if spin_polarized else None
    )
    nspin = 2 if spin_polarized else 1
    press_kbar = float(press_gpa) * 10.0
    cell = (
        [
            "&CELL",
            "  cell_dynamics = 'bfgs',",
            f"  press = {press_kbar:.4f},",
            f"  press_conv_thr = {float(press_conv_thr_kbar):.4f},",
            f"  cell_dofree = '{cell_dofree}',",
            "/",
        ]
        if variable_cell
        else []
    )
    lines = [
        "&CONTROL",
        f"  calculation = '{'vc-relax' if variable_cell else 'relax'}',",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  pseudo_dir = '{pseudo_dir}',",
        "  tprnfor = .true.,",
        "  tstress = .true.,",
        f"  etot_conv_thr = {float(etot_conv_thr):.3e},",
        f"  forc_conv_thr = {float(forc_conv_thr):.3e},",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(material.sites)},",
        f"  ntyp = {len(unique_tags)},",
        f"  ecutwfc = {float(ecutwfc_ry):.2f},",
        f"  ecutrho = {float(ecutrho_ry):.2f},",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        "  degauss = 0.01,",
        f"  nspin = {nspin},",
        *_format_spin_and_charge(
            material,
            unique_tags,
            site_tags,
            tag_to_element,
            spin_polarized,
            starting_magnetization,
            tot_charge,
            tot_magnetization,
        ),
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-9,",
        "  mixing_beta = 0.3,",
        "/",
        "&IONS",
        "  ion_dynamics = 'bfgs',",
        "/",
        *cell,
        *_format_pw_cards(material, unique_tags, site_tags, tag_to_element, pseudopotentials, atomic_masses),
        "K_POINTS automatic",
        f"  {int(kgrid[0])} {int(kgrid[1])} {int(kgrid[2])} 0 0 0",
        *_format_hubbard_card(hubbard_u, unique_tags, tag_to_element),
    ]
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
    outdir: str = "./tmp",
    pseudo_dir: str = "./pseudo",
) -> str:
    """Generate a Quantum ESPRESSO `pw.x` NSCF input with uniform crystal k-mesh for Wannier90."""
    unique_tags, site_tags, tag_to_element = _resolve_qe_species(
        material, pseudopotentials, starting_magnetization if spin_polarized else None
    )
    nspin = 2 if spin_polarized else 1
    nx, ny, nz = (int(kgrid[0]), int(kgrid[1]), int(kgrid[2]))
    total_k = nx * ny * nz
    weight = 1.0 / float(total_k)

    lines = [
        "&CONTROL",
        "  calculation = 'nscf',",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  pseudo_dir = '{pseudo_dir}',",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(material.sites)},",
        f"  ntyp = {len(unique_tags)},",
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
    lines.extend(
        _format_spin_and_charge(
            material, unique_tags, site_tags, tag_to_element, spin_polarized, starting_magnetization
        )
    )
    lines.extend(
        [
            "/",
            "&ELECTRONS",
            "  conv_thr = 1.0d-9,",
            "  mixing_beta = 0.3,",
            "/",
            *_format_pw_cards(material, unique_tags, site_tags, tag_to_element, pseudopotentials),
            "K_POINTS crystal",
            f"{total_k}",
        ]
    )
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                lines.append(f"  {ix / nx:12.8f} {iy / ny:12.8f} {iz / nz:12.8f} {weight:14.10f}")
    lines.extend(_format_hubbard_card(hubbard_u, unique_tags, tag_to_element))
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
    """Parse converged energy, Fermi energy, magnetizations, and forces from QE `pw.out`."""
    text = Path(path).read_text(encoding="utf-8")
    converged = "convergence has been achieved" in text

    e_matches = re.findall(r"!\s+total energy\s+=\s+([-+]?\d+\.\d+)\s+Ry", text)
    total_energy_ry = float(e_matches[-1]) if e_matches else None

    ef_matches = re.findall(r"the Fermi energy is\s+([-+]?\d+\.\d+)\s+ev", text, flags=re.IGNORECASE)
    if not ef_matches:
        ef_matches = re.findall(
            r"spin up/down Fermi energies are\s+([-+]?\d+\.\d+)", text, flags=re.IGNORECASE
        )
    fermi_ev = float(ef_matches[-1]) if ef_matches else None

    tot_mag_matches = re.findall(r"total magnetization\s+=\s+([-+]?\d+\.\d+)\s+Bohr mag/cell", text)
    abs_mag_matches = re.findall(r"absolute magnetization\s+=\s+([-+]?\d+\.\d+)\s+Bohr mag/cell", text)

    nat_m = re.search(r"number of atoms/cell\s*=\s*(\d+)", text)
    force_matches = re.findall(
        r"atom\s+\d+\s+type\s+\d+\s+force\s*=\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)",
        text,
    )
    forces_ry_bohr: np.ndarray | None = None
    if force_matches:
        arr = np.array([[float(x) for x in row] for row in force_matches], dtype=np.float64)
        if nat_m is not None:
            nat = int(nat_m.group(1))
            if len(arr) >= nat:
                arr = arr[-nat:]
        forces_ry_bohr = arr

    return {
        "converged": converged,
        "total_energy_ry": total_energy_ry,
        "total_energy_ev": total_energy_ry * RY_TO_EV if total_energy_ry is not None else None,
        "fermi_energy_ev": fermi_ev,
        "total_magnetization_bohr": float(tot_mag_matches[-1]) if tot_mag_matches else None,
        "absolute_magnetization_bohr": float(abs_mag_matches[-1]) if abs_mag_matches else None,
        "forces_ry_bohr": forces_ry_bohr,
    }


def parse_qe_vc_relax_output(
    path: str | Path,
    template_material: Material | None = None,
) -> dict[str, Any]:
    """Parse final structure, energy, enthalpy, and pressure from QE `vc-relax` output."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()
    base = parse_qe_scf_output(path)
    ionic_converged = "bfgs converged" in text.lower()
    converged = ionic_converged or "final enthalpy" in text.lower() or base["converged"]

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
        "ionic_converged": ionic_converged,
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


def generate_qe_ph_input(
    prefix: str,
    outdir: str = "./tmp",
    tr2_ph: float = 1e-14,
    qpoint: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ldisp: bool = False,
    nq: tuple[int, int, int] | None = None,
    fildyn: str | None = None,
    epsil: bool = False,
    alpha_mix: float = 0.3,
) -> str:
    """Generate a Quantum ESPRESSO DFPT `ph.x` input file."""
    dyn_name = fildyn or f"{prefix}.dyn"
    lines = [
        f"DFPT phonons for {prefix}",
        "&INPUTPH",
        f"  prefix = '{prefix}',",
        f"  outdir = '{outdir}',",
        f"  tr2_ph = {float(tr2_ph):.1e},",
        f"  epsil = {'.true.' if epsil else '.false.'},",
        f"  fildyn = '{dyn_name}',",
        f"  alpha_mix(1) = {float(alpha_mix):.3f},",
    ]
    if ldisp:
        nq_eff = nq or (2, 2, 2)
        lines.extend(
            [
                "  ldisp = .true.,",
                f"  nq1 = {int(nq_eff[0])},",
                f"  nq2 = {int(nq_eff[1])},",
                f"  nq3 = {int(nq_eff[2])},",
                "/",
            ]
        )
    else:
        lines.extend(
            [
                "/",
                f"{float(qpoint[0]):.6f} {float(qpoint[1]):.6f} {float(qpoint[2]):.6f}",
            ]
        )
    return "\n".join(lines) + "\n"


def generate_qe_dynmat_input(
    fildyn: str,
    asr: str = "crystal",
    filout: str | None = None,
) -> str:
    """Generate a Quantum ESPRESSO `dynmat.x` input file with acoustic sum rule."""
    lines = [
        "&INPUT",
        f"  fildyn = '{fildyn}',",
        f"  asr = '{asr}',",
    ]
    if filout:
        lines.append(f"  filout = '{filout}',")
    lines.append("/")
    return "\n".join(lines) + "\n"


def _parse_qe_freq_lines(text: str) -> list[dict[str, Any]]:
    pat = re.compile(
        r"freq\s*\(\s*(\d+)\s*\)\s*=\s*([-+]?\d+\.\d+)\s*\[THz\]\s*=\s*([-+]?\d+\.\d+)\s*\[cm-1\](?:[^\S\r\n]*(.*))?",
        re.IGNORECASE,
    )
    modes: list[dict[str, Any]] = []
    for m in pat.finditer(text):
        thz = float(m.group(2))
        cm1 = float(m.group(3))
        extra = (m.group(4) or "").strip()
        modes.append(
            {
                "mode_index": int(m.group(1)),
                "freq_thz": thz,
                "freq_cm1": cm1,
                "freq_mev": float(thz * THZ_TO_MEV),
                "irrep_or_activity": extra,
            }
        )
    return modes


def parse_qe_ph_output(path: str | Path, imaginary_tol_thz: float = 0.05) -> dict[str, Any]:
    """Parse QE ph.x frequencies and convergence. The Gamma screen assumes translations within tolerance."""
    text = Path(path).read_text(encoding="utf-8")
    modes = _parse_qe_freq_lines(text)
    if not modes:
        raise ValueError(f"No phonon mode frequencies found in QE ph.x output {path}.")
    freqs_thz = [m["freq_thz"] for m in modes]
    # At Gamma, unstable optical modes can sort below the near-zero translations.
    n_imag_opt = sum(1 for f in freqs_thz if f < -imaginary_tol_thz)
    return {
        "n_modes": len(modes),
        "modes": modes,
        "frequencies_thz": freqs_thz,
        "frequencies_mev": [m["freq_mev"] for m in modes],
        "frequencies_cm1": [m["freq_cm1"] for m in modes],
        "min_frequency_thz": float(min(freqs_thz)),
        "max_frequency_mev": float(max(m["freq_mev"] for m in modes)),
        "n_imaginary_optical": n_imag_opt,
        "dynamically_stable_gamma": bool(n_imag_opt == 0),
        "converged": "JOB DONE" in text,
        "method": "qe_dfpt_ph",
        "data_category": "dft_computed",
    }


def parse_qe_dynmat_output(path: str | Path, imaginary_tol_thz: float = 0.05) -> dict[str, Any]:
    """Parse ASR-imposed Gamma phonon modes from QE `dynmat.x` stdout/modes output."""
    text = Path(path).read_text(encoding="utf-8")
    # dynmat.x prints `mode   [cm-1]    [THz]      IR` table in stdout AND `freq (...) = ... [THz] = ... [cm-1]` in .modes
    modes = _parse_qe_freq_lines(text)
    if not modes:
        pat_tbl = re.compile(
            r"^[^\S\r\n]*(\d+)[^\S\r\n]+([-+]?\d+\.\d+)[^\S\r\n]+([-+]?\d+\.\d+)(?:[^\S\r\n]+(.*))?$",
            re.MULTILINE,
        )
        for m in pat_tbl.finditer(text):
            cm1 = float(m.group(2))
            thz = float(m.group(3))
            modes.append(
                {
                    "mode_index": int(m.group(1)),
                    "freq_cm1": cm1,
                    "freq_thz": thz,
                    "freq_mev": float(thz * THZ_TO_MEV),
                    "irrep_or_activity": (m.group(4) or "").strip(),
                }
            )
    if not modes:
        raise ValueError(f"No phonon modes found in QE dynmat.x output {path}.")
    freqs_thz = [m["freq_thz"] for m in modes]
    n_imag_opt = sum(1 for f in freqs_thz if f < -imaginary_tol_thz)
    return {
        "n_modes": len(modes),
        "modes": modes,
        "frequencies_thz": freqs_thz,
        "frequencies_mev": [m["freq_mev"] for m in modes],
        "frequencies_cm1": [m["freq_cm1"] for m in modes],
        "min_frequency_thz": float(min(freqs_thz)),
        "max_frequency_mev": float(max(m["freq_mev"] for m in modes)),
        "n_imaginary_optical": n_imag_opt,
        "dynamically_stable_gamma": bool(n_imag_opt == 0),
        "method": "qe_dfpt_dynmat_asr",
        "data_category": "dft_computed",
    }
