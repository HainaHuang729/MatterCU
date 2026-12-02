"""Quantum ESPRESSO (`pw.x`) input generation, output parsing, and subprocess runner."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nickelsim.structure.crystal import Material

RY_TO_EV: float = 13.605693122994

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
    unique_species = list(dict.fromkeys(s.species for s in material.sites))
    for sp in unique_species:
        if sp not in pseudopotentials:
            raise ValueError(
                f"Missing pseudopotential filename for species '{sp}' in `pseudopotentials`."
            )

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
    ]
    if spin_polarized:
        for idx, sp in enumerate(unique_species, start=1):
            mag = (
                float(starting_magnetization[sp])
                if (starting_magnetization and sp in starting_magnetization)
                else (0.5 if any(s.species == sp and s.magnetic for s in material.sites) else 0.0)
            )
            lines.append(f"  starting_magnetization({idx}) = {mag:.4f},")
    lines.extend(
        [
            "/",
            "&ELECTRONS",
            "  conv_thr = 1.0d-9,",
            "  mixing_beta = 0.3,",
            "/",
            "ATOMIC_SPECIES",
        ]
    )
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

    lines.append("K_POINTS automatic")
    lines.append(f"  {int(kgrid[0])} {int(kgrid[1])} {int(kgrid[2])} 0 0 0")

    if hubbard_u:
        lines.append("HUBBARD (ortho-atomic)")
        for orbital_key, u_val in hubbard_u.items():
            lines.append(f"  U {orbital_key} {float(u_val):.4f}")

    return "\n".join(lines) + "\n"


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
