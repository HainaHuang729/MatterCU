"""TB2J magnetic exchange parser and Hamiltonian-convention converter.

TB2J convention (unit_vector + double_count):
    E = -sum_{i != j} [ J_iso * (e_i . e_j) + e_i^T J_ani e_j + D_{ij} . (e_i x e_j) ]
where |e_i| = 1 and J_iso > 0 is ferromagnetic.

NickelSim convention:
    H = 0.5 * sum_{i, j}^{directed} S_i^T J_{ij}^{NS} S_j
where |S_i| = S_i and J > 0 is antiferromagnetic.
Therefore, for TB2J's unit-vector double-counted output:
    J_{ij}^{NS} = -(2 / (S_i * S_j)) * (J_iso * I_3 + J_ani + M_DM(D_{ij})).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from mattercu.hamiltonian.spin import dm_matrix


@dataclass(frozen=True)
class TB2JBond:
    """Single directed exchange entry parsed from TB2J."""

    sub_a: int
    sub_b: int
    dR: tuple[int, int, int]
    j_iso_mev: float
    dmi_mev: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    j_ani_mev: np.ndarray = field(default_factory=lambda: np.zeros((3, 3), dtype=np.float64))
    distance_ang: float = 0.0
    label_a: str = ""
    label_b: str = ""


@dataclass
class TB2JData:
    """Parsed TB2J magnetic interaction table with explicit convention metadata."""

    bonds: list[TB2JBond]
    spin_convention: Literal["unit_vector", "spin_operator"] = "unit_vector"
    summation_convention: Literal["double_count", "single_count"] = "double_count"
    metadata: dict[str, Any] = field(default_factory=dict)


def tb2j_to_nickelsim_matrix(
    bond: TB2JBond,
    spin_a: float,
    spin_b: float,
    spin_convention: str = "unit_vector",
    summation_convention: str = "double_count",
) -> np.ndarray:
    """Convert a TB2J exchange bond into NickelSim's 3x3 matrix J_{ab}^{NS} [meV]."""
    if spin_convention == "unit_vector":
        spin_scale = 1.0 / (float(spin_a) * float(spin_b))
    elif spin_convention == "spin_operator":
        spin_scale = 1.0
    else:
        raise ValueError(f"Unknown spin_convention '{spin_convention}'")

    if summation_convention == "double_count":
        sum_scale = 2.0
    elif summation_convention == "single_count":
        sum_scale = 1.0
    else:
        raise ValueError(f"Unknown summation_convention '{summation_convention}'")

    mat_tb2j = (
        float(bond.j_iso_mev) * np.eye(3, dtype=np.float64)
        + np.asarray(bond.j_ani_mev, dtype=np.float64)
        + dm_matrix(bond.dmi_mev)
    )
    return -(sum_scale * spin_scale) * mat_tb2j


tb2j_to_mattercu_matrix = tb2j_to_nickelsim_matrix


def _resolve_site_index(token: str, label_map: dict[str, int] | None) -> int:
    t = token.strip()
    if label_map and t in label_map:
        return int(label_map[t])
    # Extract trailing integer or 0-based index (e.g. Ni1 -> 0, Fe2 -> 1, or "0" -> 0)
    if t.isdigit():
        return int(t)
    m = re.search(r"(\d+)$", t)
    if m:
        return int(m.group(1)) - 1
    raise KeyError(f"Cannot map TB2J site label '{token}' to magnetic sublattice index.")


def _parse_tuple_ints(text: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"-?\d+", text)]
    if len(nums) != 3:
        raise ValueError(f"Could not parse 3 integer shifts from '{text}'")
    return (nums[0], nums[1], nums[2])


def _parse_tuple_floats(text: str, count: int) -> np.ndarray:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)]
    if len(nums) < count:
        raise ValueError(f"Expected {count} floats in '{text}', got {len(nums)}")
    return np.array(nums[:count], dtype=np.float64)


def parse_tb2j_exchange(
    path: str | Path,
    site_label_to_sublattice: dict[str, int] | None = None,
    spin_convention: Literal["unit_vector", "spin_operator"] = "unit_vector",
    summation_convention: Literal["double_count", "single_count"] = "double_count",
) -> TB2JData:
    """Parse TB2J exchange couplings from either `exchange.out` text or JSON."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    # JSON format support
    if p.suffix.lower() == ".json" or text.lstrip().startswith("{"):
        payload = json.loads(text)
        bonds: list[TB2JBond] = []
        for entry in payload["bonds"]:
            raw_a = entry["sub_a"]
            raw_b = entry["sub_b"]
            sub_a = raw_a if isinstance(raw_a, int) else _resolve_site_index(str(raw_a), site_label_to_sublattice)
            sub_b = raw_b if isinstance(raw_b, int) else _resolve_site_index(str(raw_b), site_label_to_sublattice)
            j_iso_val = entry["j_iso_mev"] if "j_iso_mev" in entry else entry["J_iso_mev"]
            bonds.append(
                TB2JBond(
                    sub_a=int(sub_a),
                    sub_b=int(sub_b),
                    dR=tuple(int(x) for x in entry["dR"]),
                    j_iso_mev=float(j_iso_val),
                    dmi_mev=np.asarray(entry.get("dmi_mev", [0.0, 0.0, 0.0]), dtype=np.float64),
                    j_ani_mev=np.asarray(entry.get("j_ani_mev", np.zeros((3, 3))), dtype=np.float64),
                    distance_ang=float(entry.get("distance_ang", entry.get("distance", 0.0))),
                    label_a=str(entry.get("label_a", raw_a if isinstance(raw_a, str) else "")),
                    label_b=str(entry.get("label_b", raw_b if isinstance(raw_b, str) else "")),
                )
            )
        return TB2JData(
            bonds=bonds,
            spin_convention=payload.get("spin_convention", spin_convention),
            summation_convention=payload.get("summation_convention", summation_convention),
            metadata=dict(payload.get("metadata", {})),
        )

    # Standard TB2J `exchange.out` text parser
    lines = text.splitlines()
    bonds_out: list[TB2JBond] = []
    meta: dict[str, Any] = {"source_file": str(p)}

    in_exchange = False
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        if raw.startswith("#"):
            if ":" in raw:
                k, v = raw[1:].split(":", 1)
                meta[k.strip().lower().replace(" ", "_")] = v.strip()
            i += 1
            continue
        if raw.startswith("Exchange:") or raw.startswith("Exchange "):
            in_exchange = True
            i += 1
            continue
        if not in_exchange or not raw or raw.startswith("---") or raw.startswith("===") or raw.startswith("i "):
            i += 1
            continue

        # Parse primary bond row:
        # Format 1 (TB2J v0.9.x): "   Ni1   Ni1   (  1,   0,   0)  -16.5000   ( 3.920,  0.000,  0.000)  3.920"
        # Format 2 (simplified):  "Ni1   Ni2   ( 1,  0,  0)   -16.5000   3.9200"
        m_vec = re.match(
            r"^(\S+)\s+(\S+)\s+\(([^)]+)\)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
            r"\s+\(([^)]+)\)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            raw,
        )
        m_paren = (
            None
            if m_vec
            else re.match(
                r"^(\S+)\s+(\S+)\s+\(([^)]+)\)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
                r"(?:\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?",
                raw,
            )
        )
        match = m_vec or m_paren
        if match:
            if m_vec:
                lbl_a, lbl_b, r_str, j_str, _vec_str, dist_str = m_vec.groups()
            else:
                lbl_a, lbl_b, r_str, j_str, dist_str = m_paren.groups()  # type: ignore[union-attr]
            sub_a = _resolve_site_index(lbl_a, site_label_to_sublattice)
            sub_b = _resolve_site_index(lbl_b, site_label_to_sublattice)
            dR = _parse_tuple_ints(r_str)
            j_iso = float(j_str)
            dist = float(dist_str) if dist_str is not None else 0.0
            dmi = np.zeros(3, dtype=np.float64)
            j_ani = np.zeros((3, 3), dtype=np.float64)

            # Look ahead for optional J_iso / DMI / J_ani / Combined J tensor sub-lines
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt or nxt.startswith("---") or nxt.startswith("==="):
                    break
                if nxt.startswith("J_iso:") or nxt.startswith("dJ/dx:") or nxt.startswith("d2J/dx2:"):
                    j += 1
                    continue
                if "DMI:" in nxt and not nxt.startswith("[Debug!]") and not nxt.startswith("[Experimental!]"):
                    dmi = _parse_tuple_floats(nxt.split("DMI:", 1)[1], 3)
                    j += 1
                elif "J_ani:" in nxt:
                    mat_vals: list[float] = []
                    rest = nxt.split("J_ani:", 1)[1].strip()
                    if rest:
                        mat_vals.extend(float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", rest))
                    j += 1
                    while len(mat_vals) < 9 and j < len(lines):
                        row_nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", lines[j])
                        if not row_nums:
                            break
                        mat_vals.extend(float(x) for x in row_nums)
                        j += 1
                    if len(mat_vals) == 9:
                        j_ani = np.array(mat_vals, dtype=np.float64).reshape(3, 3)
                elif nxt.startswith("Combined J tensor"):
                    # Skip the 3-row combined matrix so next iteration moves to the next separator/bond
                    j += 4
                else:
                    break

            bonds_out.append(
                TB2JBond(
                    sub_a=sub_a,
                    sub_b=sub_b,
                    dR=dR,
                    j_iso_mev=j_iso,
                    dmi_mev=dmi,
                    j_ani_mev=j_ani,
                    distance_ang=dist,
                    label_a=lbl_a,
                    label_b=lbl_b,
                )
            )
            i = j
            continue

        i += 1

    if not bonds_out:
        raise ValueError(f"No exchange bonds parsed from TB2J file: {path}")

    return TB2JData(
        bonds=bonds_out,
        spin_convention=spin_convention,
        summation_convention=summation_convention,
        metadata=meta,
    )
