"""Pure-Python parsers and writers for CIF, POSCAR, and XYZ structure files."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

import numpy as np


_UNCERTAINTY_RE = re.compile(r"\(\d+\)$")


def _parse_cif_float(token: str) -> float:
    """Parse a CIF numeric string, stripping optional uncertainty parentheses."""
    cleaned = _UNCERTAINTY_RE.sub("", token.strip())
    return float(cleaned)


def lattice_from_cell_params(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Convert unit-cell lengths (A) and angles (deg) into a 3x3 row-vector lattice matrix."""
    al = np.deg2rad(alpha)
    be = np.deg2rad(beta)
    ga = np.deg2rad(gamma)
    cos_a, cos_b, cos_g = np.cos(al), np.cos(be), np.cos(ga)
    sin_g = np.sin(ga)

    v1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    v2 = np.array([b * cos_g, b * sin_g, 0.0], dtype=np.float64)
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = max(c * c - cx * cx - cy * cy, 0.0)
    v3 = np.array([cx, cy, np.sqrt(cz_sq)], dtype=np.float64)
    return np.vstack([v1, v2, v3])


def cell_params_from_lattice(lattice: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Extract (a, b, c, alpha, beta, gamma) from a 3x3 row-vector lattice matrix."""
    v1, v2, v3 = lattice[0], lattice[1], lattice[2]
    a = float(np.linalg.norm(v1))
    b = float(np.linalg.norm(v2))
    c = float(np.linalg.norm(v3))
    alpha = float(np.rad2deg(np.arccos(np.clip(np.dot(v2, v3) / (b * c), -1.0, 1.0))))
    beta = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v3) / (a * c), -1.0, 1.0))))
    gamma = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / (a * b), -1.0, 1.0))))
    return a, b, c, alpha, beta, gamma


def _clean_species(symbol: str) -> str:
    """Strip oxidation state / numeric suffixes from an atom symbol (e.g. 'Cu2+' -> 'Cu')."""
    m = re.match(r"^([A-Z][a-z]?)", symbol.strip())
    return m.group(1) if m else symbol.strip()


def _parse_symop_expr(expr: str, frac: np.ndarray) -> np.ndarray:
    """Evaluate a CIF symmetry operation expression like '-x+1/2, y, z+1/2'."""
    parts = [p.strip().lower() for p in expr.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid CIF symop expression: '{expr}'")
    env = {"x": float(frac[0]), "y": float(frac[1]), "z": float(frac[2])}
    out = np.zeros(3, dtype=np.float64)
    for i, part in enumerate(parts):
        # Allow only safe arithmetic characters
        if not re.fullmatch(r"[0-9xyz+\-*/.\s()]+", part):
            raise ValueError(f"Unsupported token in CIF symop: '{part}'")
        out[i] = float(eval(part, {"__builtins__": {}}, env)) % 1.0
    return out


def _wrap_diff_min_image(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    d = (f1 - f2) % 1.0
    d = np.where(d > 0.5, d - 1.0, d)
    return d


def read_cif(path: str | Path) -> dict[str, Any]:
    """Read basic crystallographic cell and atomic sites from a CIF file."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()

    scalar_tags: dict[str, str] = {}
    comments: list[str] = []
    symops: list[str] = []
    atom_rows: list[dict[str, str]] = []

    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        if not raw:
            i += 1
            continue
        if raw.startswith("#"):
            comments.append(raw[1:].strip())
            i += 1
            continue
        if raw.lower().startswith("data_"):
            scalar_tags["_data_block"] = raw[5:].strip()
            i += 1
            continue
        if raw.lower() == "loop_":
            i += 1
            headers: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip().split()[0])
                i += 1
            rows: list[list[str]] = []
            while i < len(lines):
                s = lines[i].strip()
                if not s or s.startswith("#"):
                    i += 1
                    continue
                if s.lower() == "loop_" or s.startswith("_") or s.lower().startswith("data_"):
                    break
                tokens = shlex.split(s, posix=True)
                rows.append(tokens)
                i += 1

            if any(h.startswith("_atom_site_") for h in headers):
                for row in rows:
                    if len(row) >= len(headers):
                        atom_rows.append(dict(zip(headers, row)))
            elif any("symop" in h or "space_group_symop" in h for h in headers):
                op_idx = next(
                    (idx for idx, h in enumerate(headers) if "operation_xyz" in h),
                    0,
                )
                for row in rows:
                    if len(row) > op_idx:
                        symops.append(row[op_idx])
            continue

        if raw.startswith("_"):
            tokens = shlex.split(raw, posix=True)
            if len(tokens) >= 2:
                scalar_tags[tokens[0]] = tokens[1]
        i += 1

    a = _parse_cif_float(scalar_tags["_cell_length_a"])
    b = _parse_cif_float(scalar_tags.get("_cell_length_b", scalar_tags["_cell_length_a"]))
    c = _parse_cif_float(scalar_tags.get("_cell_length_c", scalar_tags["_cell_length_a"]))
    alpha = _parse_cif_float(scalar_tags.get("_cell_angle_alpha", "90.0"))
    beta = _parse_cif_float(scalar_tags.get("_cell_angle_beta", "90.0"))
    gamma = _parse_cif_float(scalar_tags.get("_cell_angle_gamma", "90.0"))
    lattice = lattice_from_cell_params(a, b, c, alpha, beta, gamma)

    base_sites: list[dict[str, Any]] = []
    for row in atom_rows:
        sym_raw = row.get("_atom_site_type_symbol") or row.get("_atom_site_label", "X")
        species = _clean_species(sym_raw)
        label = row.get("_atom_site_label", species)
        fx = _parse_cif_float(row["_atom_site_fract_x"]) % 1.0
        fy = _parse_cif_float(row["_atom_site_fract_y"]) % 1.0
        fz = _parse_cif_float(row["_atom_site_fract_z"]) % 1.0
        spin_val = _parse_cif_float(row["_nickelsim_spin"]) if "_nickelsim_spin" in row else None
        g_val = _parse_cif_float(row["_nickelsim_g_factor"]) if "_nickelsim_g_factor" in row else None
        mag_val = (
            row["_nickelsim_magnetic"].lower() in {"1", "true", "yes"}
            if "_nickelsim_magnetic" in row
            else None
        )
        ion_val = row.get("_nickelsim_ion_type")
        base_sites.append(
            {
                "species": species,
                "label": label,
                "frac": np.array([fx, fy, fz], dtype=np.float64),
                "spin": spin_val,
                "g_factor": g_val,
                "magnetic": mag_val,
                "ion_type": ion_val,
            }
        )

    # Expand symops if present (deduplicating images within 1e-4 fractional tolerance)
    if symops:
        expanded: list[dict[str, Any]] = []
        for site in base_sites:
            for op in symops:
                f_new = _parse_symop_expr(op, site["frac"])
                is_dup = any(
                    np.linalg.norm(_wrap_diff_min_image(f_new, ex["frac"])) < 1e-4
                    for ex in expanded
                )
                if not is_dup:
                    s_copy = dict(site)
                    s_copy["frac"] = f_new
                    expanded.append(s_copy)
        sites = expanded
    else:
        sites = base_sites

    # Parse optional metadata comments
    meta: dict[str, Any] = {"cif_comments": comments}
    for line in comments:
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip().lower().replace(" ", "_")
            if key in {"data_category", "reference", "material_name"}:
                meta[key] = v.strip()

    return {
        "name": meta.get("material_name") or scalar_tags.get("_data_block") or Path(path).stem,
        "lattice": lattice,
        "sites": sites,
        "metadata": meta,
    }


def write_cif(
    path: str | Path,
    name: str,
    lattice: np.ndarray,
    sites: list[Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write structure to a clean CIF file including optional NickelSim spin tags."""
    a, b, c, alpha, beta, gamma = cell_params_from_lattice(lattice)
    lines = [
        f"# NickelSim exported CIF",
    ]
    if metadata:
        if "data_category" in metadata:
            lines.append(f"# data_category: {metadata['data_category']}")
        if "reference" in metadata:
            lines.append(f"# reference: {metadata['reference']}")
    safe_name = re.sub(r"\s+", "_", name.strip() or "material")
    lines.extend(
        [
            f"data_{safe_name}",
            f"_cell_length_a   {a:.8f}",
            f"_cell_length_b   {b:.8f}",
            f"_cell_length_c   {c:.8f}",
            f"_cell_angle_alpha {alpha:.6f}",
            f"_cell_angle_beta  {beta:.6f}",
            f"_cell_angle_gamma {gamma:.6f}",
            "",
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_nickelsim_spin",
            "_nickelsim_g_factor",
            "_nickelsim_magnetic",
        ]
    )
    for idx, s in enumerate(sites):
        lbl = s.label or f"{s.species}{idx + 1}"
        fx, fy, fz = s.frac_coords
        lines.append(
            f"{lbl:<8s} {s.species:<4s} {fx:12.8f} {fy:12.8f} {fz:12.8f} "
            f"{s.spin:8.4f} {s.g_factor:8.4f} {'true' if s.magnetic else 'false'}"
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_poscar(path: str | Path) -> dict[str, Any]:
    """Read VASP 5 POSCAR/CONTCAR file."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    comment = lines[0]
    scale = float(lines[1])
    lattice = np.array([[float(x) for x in lines[r].split()[:3]] for r in (2, 3, 4)], dtype=np.float64)
    if scale < 0:
        vol = abs(np.linalg.det(lattice))
        scale = (-scale / vol) ** (1.0 / 3.0)
    lattice *= scale

    tokens5 = lines[5].split()
    if tokens5[0].isalpha():
        species_list = tokens5
        counts = [int(x) for x in lines[6].split()]
        idx = 7
    else:
        raise ValueError("POSCAR without VASP 5 species line is not supported.")

    if lines[idx].lower().startswith("s"):  # Selective dynamics
        idx += 1
    coord_mode = lines[idx][0].lower()
    idx += 1

    sites: list[dict[str, Any]] = []
    inv_lat = np.linalg.inv(lattice)
    for sp, cnt in zip(species_list, counts):
        for k in range(cnt):
            vals = np.array([float(x) for x in lines[idx].split()[:3]], dtype=np.float64)
            idx += 1
            if coord_mode in ("c", "k"):
                frac = (vals * scale) @ inv_lat
            else:
                frac = vals
            sites.append({"species": sp, "label": f"{sp}{k + 1}", "frac": frac % 1.0})

    return {"name": comment or Path(path).stem, "lattice": lattice, "sites": sites, "metadata": {}}


def write_poscar(path: str | Path, name: str, lattice: np.ndarray, sites: list[Any]) -> None:
    """Write VASP 5 POSCAR in Direct coordinates."""
    grouped: dict[str, list[Any]] = {}
    for s in sites:
        grouped.setdefault(s.species, []).append(s)
    species_names = list(grouped.keys())
    counts = [str(len(grouped[sp])) for sp in species_names]

    lines = [name or "NickelSim POSCAR", "1.0"]
    for row in lattice:
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
    lines.append("  " + " ".join(species_names))
    lines.append("  " + " ".join(counts))
    lines.append("Direct")
    for sp in species_names:
        for s in grouped[sp]:
            fx, fy, fz = s.frac_coords
            lines.append(f"  {fx:14.10f} {fy:14.10f} {fz:14.10f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_xyz(path: str | Path) -> dict[str, Any]:
    """Read extended XYZ (or plain XYZ) file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip()
    m = re.search(r'Lattice="([^"]+)"', comment)
    if m:
        nums = [float(x) for x in m.group(1).split()]
        lattice = np.array(nums, dtype=np.float64).reshape(3, 3)
    else:
        lattice = np.eye(3, dtype=np.float64) * 20.0
    inv_lat = np.linalg.inv(lattice)

    sites: list[dict[str, Any]] = []
    for k in range(n_atoms):
        parts = lines[2 + k].split()
        sp = _clean_species(parts[0])
        cart = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        frac = (cart @ inv_lat) % 1.0
        sites.append({"species": sp, "label": f"{sp}{k + 1}", "frac": frac})
    return {"name": Path(path).stem, "lattice": lattice, "sites": sites, "metadata": {}}


def write_xyz(path: str | Path, name: str, lattice: np.ndarray, sites: list[Any]) -> None:
    """Write extended XYZ file with Lattice matrix in comment header."""
    flat_lat = " ".join(f"{x:.8f}" for x in lattice.ravel())
    lines = [
        str(len(sites)),
        f'Lattice="{flat_lat}" Properties=species:S:1:pos:R:3 comment="{name}"',
    ]
    for s in sites:
        cart = s.frac_coords @ lattice
        lines.append(f"{s.species:<4s} {cart[0]:14.8f} {cart[1]:14.8f} {cart[2]:14.8f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
