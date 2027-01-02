"""Symmetry-constrained asymmetric-unit crystal model with Wyckoff projection."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.constants import validate_data_category

from ._guards import (
    _cell_orth_matrix,
    _element_symbol,
    _min_distances_from_expanded,
    _model_geometry_fingerprint,
)
from .structure import PowderStructure, _require_gemmi

_AVOGADRO = 6.02214076e23
_AMU_PER_A3_TO_G_PER_CM3 = 1.0 / (_AVOGADRO * 1e-24)
_SITE_DEDUP_TOL = 1e-4
_SPECIAL_POS_CART_TOL = 1e-3
_SNAP_RES_TOL = 1e-12
_STAB_SVD_TOL = 1e-9
_CELL_KEYS = (
    "length_a",
    "length_b",
    "length_c",
    "angle_alpha",
    "angle_beta",
    "angle_gamma",
)


def _wrap_fract(xyz: np.ndarray) -> np.ndarray:
    arr = np.asarray(xyz, dtype=float) % 1.0
    arr[arr >= 1.0 - 1e-15] = 0.0
    return arr


def _wrap_signed(diff: np.ndarray) -> np.ndarray:
    return diff - np.rint(diff)


def _periodic_close(a: np.ndarray, b: np.ndarray, tol: float = _SITE_DEDUP_TOL) -> bool:
    return bool(np.all(np.abs(_wrap_signed(a - b)) < tol))


def _cart_pbc_close(
    pa: Any, pb: Any, cell: Any, cart_tol: float = _SPECIAL_POS_CART_TOL
) -> bool:
    return float(cell.find_nearest_pbc_position(pa, pb, 0).dist(pa)) < cart_tol


def _normalize_hm_tags(block: Any, gemmi: Any) -> None:
    for tag in ("_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M"):
        raw_hm = block.find_value(tag)
        if raw_hm is None:
            continue
        hm_str = gemmi.cif.as_string(raw_hm).strip()
        if hm_str and gemmi.find_spacegroup_by_name(hm_str) is None:
            normalized_hm = re.sub(r"([2346])_([1-5])", r"\1\2", hm_str)
            if (
                normalized_hm != hm_str
                and gemmi.find_spacegroup_by_name(normalized_hm) is not None
            ):
                block.set_pair(tag, gemmi.cif.quote(normalized_hm))


def _extract_ops(sg: Any) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    ops: list[tuple[np.ndarray, np.ndarray]] = []
    for op in sg.operations():
        denom = float(op.DEN)
        rot = np.asarray(op.rot, dtype=float) / denom
        tran = np.asarray(op.tran, dtype=float) / denom
        rot.setflags(write=False)
        tran.setflags(write=False)
        ops.append((rot, tran))
    return tuple(ops)


def _expand_orbit_ops(
    xyz: np.ndarray,
    ops: tuple[tuple[np.ndarray, np.ndarray], ...],
    *,
    tol: float = _SITE_DEDUP_TOL,
    cell: Any = None,
    gemmi: Any = None,
    cart_tol: float = _SPECIAL_POS_CART_TOL,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    orbit: list[np.ndarray] = []
    orbit_cart: list[Any] = []
    stab_ops: list[tuple[np.ndarray, np.ndarray]] = []
    p0 = (
        cell.orthogonalize(gemmi.Fractional(*np.asarray(xyz, dtype=float).tolist()))
        if cell is not None
        else None
    )
    for rot, tran in ops:
        mapped = rot @ xyz + tran
        pos = _wrap_fract(mapped)
        if cell is not None:
            pm = cell.orthogonalize(gemmi.Fractional(*mapped.tolist()))
            if _cart_pbc_close(p0, pm, cell, cart_tol):
                stab_ops.append((rot, tran))
            p_pos = cell.orthogonalize(gemmi.Fractional(*pos.tolist()))
            if not any(_cart_pbc_close(p_pos, prev_c, cell, cart_tol) for prev_c in orbit_cart):
                orbit.append(pos)
                orbit_cart.append(p_pos)
        else:
            if _periodic_close(mapped, xyz, tol):
                stab_ops.append((rot, tran))
            if not any(_periodic_close(pos, prev, tol) for prev in orbit):
                orbit.append(pos)
    return orbit, stab_ops


def _expand_orbit(
    xyz: np.ndarray,
    ops: tuple[tuple[np.ndarray, np.ndarray], ...],
    tol: float = _SITE_DEDUP_TOL,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    orbit, stab_ops = _expand_orbit_ops(xyz, ops, tol=tol)
    return orbit, [rot for rot, _ in stab_ops]


def _snap_to_stabilizer(
    xyz: np.ndarray,
    stab_ops: list[tuple[np.ndarray, np.ndarray]],
    label: str,
) -> np.ndarray:
    """Project a near-special coordinate onto its exact affine stabilizer manifold."""
    if len(stab_ops) <= 1:
        return xyz
    shifts = [_wrap_signed(rot @ xyz + tran - xyz) for rot, tran in stab_ops]
    snapped = _wrap_fract(xyz + np.mean(shifts, axis=0))
    max_res = max(
        float(np.max(np.abs(_wrap_signed(rot @ snapped + tran - snapped))))
        for rot, tran in stab_ops
    )
    if max_res >= _SNAP_RES_TOL:
        raise ValueError(
            f"Ambiguous symmetry expansion at {label}. Supply explicit P1 sites."
        )
    return snapped


def _stabilizer_basis(stab_rots: list[np.ndarray]) -> np.ndarray:
    """Compute an exact orthonormal basis for intersection_k ker(R_k - I_3).

    Uses SVD on the stacked constraints rather than eigh(P) because fractional
    symmetry matrices R_k are non-orthogonal in hexagonal, trigonal, monoclinic,
    and triclinic settings.
    """
    eye = np.eye(3, dtype=float)
    stacked = np.vstack([rot - eye for rot in stab_rots])
    _, singular_values, vt = np.linalg.svd(stacked, full_matrices=True)
    basis = vt[singular_values < _STAB_SVD_TOL].T.copy()
    for col in range(basis.shape[1]):
        vec = basis[:, col]
        idx = int(np.argmax(np.abs(vec)))
        if vec[idx] < 0.0:
            basis[:, col] = -vec
    basis.setflags(write=False)
    return basis


def _symmetry_code(multiplicity: int, stab_order: int, dof: int) -> str:
    return f"m{multiplicity}_g{stab_order}_d{dof}"


def _detect_monoclinic_unique_axis(
    sg: Any, ops: tuple[tuple[np.ndarray, np.ndarray], ...]
) -> str:
    axis = str(sg.monoclinic_unique_axis())
    if axis in {"a", "b", "c"}:
        return axis
    candidates: list[str] = []
    eye = np.eye(3, dtype=float)
    non_trivial = [
        rot
        for rot, _ in ops
        if not np.allclose(rot, eye, atol=1e-9) and not np.allclose(rot, -eye, atol=1e-9)
    ]
    for idx, name in enumerate(("a", "b", "c")):
        unit = eye[:, idx]
        if non_trivial and all(
            np.allclose(np.linalg.det(rot) * (rot @ unit), unit, atol=1e-9)
            for rot in non_trivial
        ):
            candidates.append(name)
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Could not determine monoclinic unique axis for {sg.xhm()!r}")


def _free_cell_spec(
    sg: Any, gemmi: Any, ops: tuple[tuple[np.ndarray, np.ndarray], ...]
) -> tuple[tuple[str, ...], tuple[tuple[str, int | float], ...]]:
    system = sg.crystal_system()
    if system == gemmi.CrystalSystem.Cubic:
        return (
            ("a",),
            (("free", 0), ("free", 0), ("free", 0), ("const", 90.0), ("const", 90.0), ("const", 90.0)),
        )
    if system == gemmi.CrystalSystem.Tetragonal:
        return (
            ("a", "c"),
            (("free", 0), ("free", 0), ("free", 1), ("const", 90.0), ("const", 90.0), ("const", 90.0)),
        )
    if system == gemmi.CrystalSystem.Hexagonal:
        return (
            ("a", "c"),
            (("free", 0), ("free", 0), ("free", 1), ("const", 90.0), ("const", 90.0), ("const", 120.0)),
        )
    if system == gemmi.CrystalSystem.Trigonal:
        if sg.ext == "R":
            return (
                ("a", "alpha"),
                (("free", 0), ("free", 0), ("free", 0), ("free", 1), ("free", 1), ("free", 1)),
            )
        return (
            ("a", "c"),
            (("free", 0), ("free", 0), ("free", 1), ("const", 90.0), ("const", 90.0), ("const", 120.0)),
        )
    if system == gemmi.CrystalSystem.Orthorhombic:
        return (
            ("a", "b", "c"),
            (("free", 0), ("free", 1), ("free", 2), ("const", 90.0), ("const", 90.0), ("const", 90.0)),
        )
    if system == gemmi.CrystalSystem.Monoclinic:
        unique = _detect_monoclinic_unique_axis(sg, ops)
        if unique == "a":
            return (
                ("a", "b", "c", "alpha"),
                (("free", 0), ("free", 1), ("free", 2), ("free", 3), ("const", 90.0), ("const", 90.0)),
            )
        if unique == "b":
            return (
                ("a", "b", "c", "beta"),
                (("free", 0), ("free", 1), ("free", 2), ("const", 90.0), ("free", 3), ("const", 90.0)),
            )
        return (
            ("a", "b", "c", "gamma"),
            (("free", 0), ("free", 1), ("free", 2), ("const", 90.0), ("const", 90.0), ("free", 3)),
        )
    if system == gemmi.CrystalSystem.Triclinic:
        return (
            ("a", "b", "c", "alpha", "beta", "gamma"),
            (("free", 0), ("free", 1), ("free", 2), ("free", 3), ("free", 4), ("free", 5)),
        )
    raise ValueError(f"Unsupported crystal system for space group {sg.xhm()!r}")


def _cell_dict_from_array(cell: np.ndarray) -> dict[str, float]:
    return {key: float(val) for key, val in zip(_CELL_KEYS, cell)}


def _cluster_max_occupancy(expanded: list[tuple[str, str, np.ndarray, float]]) -> float:
    clusters: list[tuple[np.ndarray, float]] = []
    for _, _, pos, occ in expanded:
        for idx, (ref_pos, total_occ) in enumerate(clusters):
            if _periodic_close(pos, ref_pos):
                clusters[idx] = (ref_pos, total_occ + occ)
                break
        else:
            clusters.append((pos, occ))
    return float(max((total for _, total in clusters), default=0.0))


def _validate_cell(cell: np.ndarray, sg: Any, gemmi: Any) -> None:
    if cell.shape != (6,) or not np.all(np.isfinite(cell)):
        raise ValueError("cell must be finite with shape (6,)")
    if sg.crystal_system() == gemmi.CrystalSystem.Trigonal and sg.ext == "R":
        if not 0.0 < float(cell[3]) < 120.0:
            raise ValueError("Rhombohedral angle alpha must lie strictly in (0, 120) degrees")
    _cell_orth_matrix(_cell_dict_from_array(cell))
    uc = gemmi.UnitCell(*cell.tolist())
    if not uc.is_compatible_with_spacegroup(sg):
        raise ValueError(f"Cell {cell.tolist()} is incompatible with space group {sg.xhm()!r}")


def _make_readonly_array(values: Sequence[float] | np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.array(values, dtype=float, copy=True)
    if arr.shape != shape or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False)
class AsymmetricSite:
    """Single symmetry-independent atomic site with Wyckoff stabilizer basis."""

    label: str
    element: str
    fract_xyz: np.ndarray
    occupancy: float
    u_iso: float
    multiplicity: int
    symmetry_code: str
    coord_basis: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Site label must be a non-empty string")
        elem = _element_symbol(self.element)
        if not re.fullmatch("[A-Z][a-z]?", elem):
            raise ValueError(f"Invalid element symbol {self.element!r} at {self.label}")
        object.__setattr__(self, "element", elem)

        xyz = _wrap_fract(_make_readonly_array(self.fract_xyz, (3,), "fract_xyz"))
        xyz.setflags(write=False)
        object.__setattr__(self, "fract_xyz", xyz)

        basis = np.array(self.coord_basis, dtype=float, copy=True)
        if (
            basis.ndim != 2
            or basis.shape[0] != 3
            or basis.shape[1] not in (0, 1, 2, 3)
            or not np.all(np.isfinite(basis))
        ):
            raise ValueError("coord_basis must be finite with shape (3, d), d in {0, 1, 2, 3}")
        if basis.shape[1] > 0 and not np.allclose(
            basis.T @ basis, np.eye(basis.shape[1]), atol=1e-9
        ):
            raise ValueError("coord_basis columns must be orthonormal")
        basis.setflags(write=False)
        object.__setattr__(self, "coord_basis", basis)

        occ = float(self.occupancy)
        u_iso = float(self.u_iso)
        mult = int(self.multiplicity)
        if not math.isfinite(occ) or not 0.0 <= occ <= 1.0:
            raise ValueError(f"Invalid occupancy {occ} at {self.label}")
        if not math.isfinite(u_iso) or u_iso < 0.0:
            raise ValueError(f"Invalid u_iso {u_iso} at {self.label}")
        if mult < 1:
            raise ValueError(f"Invalid multiplicity {mult} at {self.label}")
        object.__setattr__(self, "occupancy", occ)
        object.__setattr__(self, "u_iso", u_iso)
        object.__setattr__(self, "multiplicity", mult)


@dataclass(frozen=True, eq=False)
class AsymmetricCrystal:
    """Symmetry-constrained asymmetric-unit crystal model backed by Gemmi space groups."""

    cell: np.ndarray
    sites: tuple[AsymmetricSite, ...]
    space_group_hm: str
    space_group_number: int
    crystal_system: str
    name: str
    data_category: str
    _spacegroup: Any
    _ops: tuple[tuple[np.ndarray, np.ndarray], ...]
    _free_names: tuple[str, ...]
    _cell_map: tuple[tuple[str, int | float], ...]

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        cell = _make_readonly_array(self.cell, (6,), "cell")
        object.__setattr__(self, "cell", cell)
        sites = tuple(self.sites)
        if not sites:
            raise ValueError("Crystal must contain at least one asymmetric site")
        if len({site.label for site in sites}) != len(sites):
            raise ValueError("Asymmetric site labels must be unique")
        if not any(site.occupancy > 0.0 for site in sites):
            raise ValueError("At least one asymmetric site must have positive occupancy")
        object.__setattr__(self, "sites", sites)

    @classmethod
    def from_cif(
        cls, path: str | Path, *, data_category: str | None = None
    ) -> AsymmetricCrystal:
        """Load a single-block isotropic CIF into a symmetry-constrained crystal model."""
        gemmi = _require_gemmi()
        text = Path(path).read_text(encoding="utf-8-sig")
        if data_category is None:
            header = re.search(r"^#\s*data_category:\s*(\S+)", text, re.MULTILINE)
            data_category = header[1] if header else "unverified_prediction"
        validate_data_category(data_category)
        doc = gemmi.cif.read_string(text)
        if len(doc) != 1:
            raise ValueError("Expected one CIF data block")
        block = doc.sole_block()

        for dim in _CELL_KEYS:
            value = gemmi.cif.as_number(block.find_value("_cell_" + dim) or "?")
            if not math.isfinite(value) or value <= 0.0 or (
                dim.startswith("angle") and value >= 180.0
            ):
                raise ValueError(f"Missing or invalid _cell_{dim}")
        if block.find_values("_atom_site_aniso_label") or any(
            "ani" in token.lower()
            for tag in ("_atom_site_adp_type", "_atom_site_thermal_displace_type")
            for token in block.find_values(tag)
        ):
            raise NotImplementedError("Anisotropic displacement parameters are unsupported")
        if block.find_values("_atom_site_U_iso_or_equiv") and block.find_values(
            "_atom_site_B_iso_or_equiv"
        ):
            raise ValueError("Specify only one of U_iso_or_equiv and B_iso_or_equiv")

        numeric = ["fract_x", "fract_y", "fract_z"]
        for field in ("occupancy", "U_iso_or_equiv", "B_iso_or_equiv"):
            if block.find_values("_atom_site_" + field):
                numeric.append(field)
        rows = block.find("_atom_site_", ["label", *numeric])
        if not len(rows):
            raise ValueError("Missing CIF atom site labels or fractional coordinates")
        for row in rows:
            for i, field in enumerate(numeric, 1):
                if not math.isfinite(gemmi.cif.as_number(row[i])):
                    raise ValueError(f"Unknown _atom_site_{field} at {row[0]}")

        for tag in ("_space_group_IT_number", "_symmetry_Int_Tables_number"):
            number = block.find_value(tag)
            if number is not None and gemmi.cif.as_int(number, 0) not in range(1, 231):
                raise ValueError(f"Invalid space group number in {tag}")
        _normalize_hm_tags(block, gemmi)

        crystal = gemmi.make_small_structure_from_block(block)
        if crystal.spacegroup is None and (crystal.spacegroup_number or crystal.spacegroup_hm):
            crystal.determine_and_set_spacegroup("n")
        problem = crystal.check_spacegroup()
        if problem:
            raise ValueError(f"Invalid or inconsistent CIF symmetry: {problem.strip()}")
        if crystal.spacegroup is None and any(
            block.find_values(tag)
            for tag in (
                "_space_group_name_H-M_alt",
                "_symmetry_space_group_name_H-M",
                "_space_group_name_Hall",
                "_symmetry_space_group_name_Hall",
            )
        ):
            raise ValueError("Unknown CIF symmetry. Supply the space group or explicit P1 sites.")
        sg = crystal.spacegroup if crystal.spacegroup is not None else gemmi.find_spacegroup_by_name("P 1")
        if any(site.element.atomic_number == 0 for site in crystal.sites):
            raise ValueError("CIF contains an unrecognized element")

        cell_arr = np.array(
            [
                crystal.cell.a,
                crystal.cell.b,
                crystal.cell.c,
                crystal.cell.alpha,
                crystal.cell.beta,
                crystal.cell.gamma,
            ],
            dtype=float,
        )
        _validate_cell(cell_arr, sg, gemmi)
        ops = _extract_ops(sg)
        group_order = len(ops)
        free_names, cell_map = _free_cell_spec(sg, gemmi, ops)

        # Align special-position classification with PowderStructure.from_cif (1e-3 Å
        # Gemmi stabilizer check against Gemmi's 0.4 Å-merging orbit expansion) and snap
        # near-special sites onto their exact affine stabilizer fixed-point manifold.
        gemmi_counts = Counter(site.label for site in crystal.get_all_unit_cell_sites())
        gemmi_group_order = 1 + len(crystal.cell.images)

        sites: list[AsymmetricSite] = []
        expanded: list[tuple[str, str, np.ndarray, float]] = []
        counts: Counter[str] = Counter()
        for raw_site in crystal.sites:
            label = str(raw_site.label)
            gemmi_stab = 1 + crystal.cell.is_special_position(
                raw_site.fract, _SPECIAL_POS_CART_TOL
            )
            if (
                gemmi_group_order != group_order
                or gemmi_counts[label] * gemmi_stab != gemmi_group_order
            ):
                raise ValueError(
                    f"Ambiguous symmetry expansion at {label}. Supply explicit P1 sites."
                )
            xyz = _wrap_fract(np.asarray(raw_site.fract.tolist(), dtype=float))
            orbit, stab_ops = _expand_orbit_ops(
                xyz,
                ops,
                cell=crystal.cell,
                gemmi=gemmi,
                cart_tol=_SPECIAL_POS_CART_TOL,
            )
            if (
                len(orbit) != gemmi_counts[label]
                or len(stab_ops) != gemmi_stab
                or len(orbit) * len(stab_ops) != group_order
            ):
                raise ValueError(
                    f"Ambiguous symmetry expansion at {label}. Supply explicit P1 sites."
                )
            xyz = _snap_to_stabilizer(xyz, stab_ops, label)
            orbit, stab_ops = _expand_orbit_ops(
                xyz,
                ops,
                cell=crystal.cell,
                gemmi=gemmi,
                cart_tol=_SPECIAL_POS_CART_TOL,
            )
            mult = len(orbit)
            if (
                mult != gemmi_counts[label]
                or len(stab_ops) != gemmi_stab
                or mult * len(stab_ops) != group_order
            ):
                raise ValueError(
                    f"Ambiguous symmetry expansion at {label}. Supply explicit P1 sites."
                )
            basis = _stabilizer_basis([rot for rot, _ in stab_ops])
            elem = raw_site.element.name
            occ = float(raw_site.occ)
            u_iso = float(raw_site.u_iso)
            site = AsymmetricSite(
                label=label,
                element=elem,
                fract_xyz=xyz,
                occupancy=occ,
                u_iso=u_iso,
                multiplicity=mult,
                symmetry_code=_symmetry_code(mult, len(stab_ops), basis.shape[1]),
                coord_basis=basis,
            )
            sites.append(site)
            counts[site.label] = mult
            for pos in orbit:
                expanded.append((site.element, site.label, pos, site.occupancy))

        for field in ("symmetry_multiplicity", "site_symmetry_multiplicity"):
            for label, mult_tok in block.find("_atom_site_", ["label", field]):
                label_str = gemmi.cif.as_string(label)
                if counts[label_str] != gemmi.cif.as_number(mult_tok):
                    raise ValueError(f"Inconsistent CIF multiplicity at {label}")

        if _cluster_max_occupancy(expanded) > 1.0 + 1e-8:
            raise ValueError("Summed site occupancy exceeds one")

        return cls(
            cell=cell_arr,
            sites=tuple(sites),
            space_group_hm=sg.xhm(),
            space_group_number=int(sg.number),
            crystal_system=sg.crystal_system_str(),
            name=crystal.name or "AsymmetricCrystal",
            data_category=data_category,
            _spacegroup=sg,
            _ops=ops,
            _free_names=free_names,
            _cell_map=cell_map,
        )

    def _expand_all(self) -> list[tuple[str, str, np.ndarray, float, float]]:
        expanded: list[tuple[str, str, np.ndarray, float, float]] = []
        for site in self.sites:
            orbit, _ = _expand_orbit(site.fract_xyz, self._ops)
            for pos in orbit:
                expanded.append((site.element, site.label, pos, site.occupancy, site.u_iso))
        return expanded

    def _full_cell_from_free(self, free_values: Sequence[float] | np.ndarray) -> np.ndarray:
        vals = np.asarray(free_values, dtype=float)
        if vals.shape != (len(self._free_names),) or not np.all(np.isfinite(vals)):
            raise ValueError(
                f"free_values must be finite with shape ({len(self._free_names)},)"
            )
        return np.array(
            [float(vals[idx]) if kind == "free" else float(idx) for kind, idx in self._cell_map],
            dtype=float,
        )

    def free_cell_names(self) -> tuple[str, ...]:
        """Return minimal symmetry-allowed free cell parameter names."""
        return self._free_names

    def free_cell_values(self) -> np.ndarray:
        """Return current values of the minimal free cell parameters."""
        values = np.empty(len(self._free_names), dtype=float)
        seen: set[int] = set()
        for row, (kind, idx) in enumerate(self._cell_map):
            if kind == "free" and idx not in seen:
                values[int(idx)] = float(self.cell[row])
                seen.add(int(idx))
        return values

    def with_cell_params(self, free_values: Sequence[float] | np.ndarray) -> AsymmetricCrystal:
        """Return a new crystal with symmetry-constrained cell parameters updated."""
        gemmi = _require_gemmi()
        new_cell = self._full_cell_from_free(free_values)
        _validate_cell(new_cell, self._spacegroup, gemmi)
        return AsymmetricCrystal(
            cell=new_cell,
            sites=self.sites,
            space_group_hm=self.space_group_hm,
            space_group_number=self.space_group_number,
            crystal_system=self.crystal_system,
            name=self.name,
            data_category=self.data_category,
            _spacegroup=self._spacegroup,
            _ops=self._ops,
            _free_names=self._free_names,
            _cell_map=self._cell_map,
        )

    def cell_jacobian(
        self, free_values: Sequence[float] | np.ndarray | None = None
    ) -> np.ndarray:
        """Return exact analytic Jacobian (6, n_free) mapping free params to cell 6-vector."""
        if free_values is not None:
            self._full_cell_from_free(free_values)
        jac = np.zeros((6, len(self._free_names)), dtype=float)
        for row, (kind, idx) in enumerate(self._cell_map):
            if kind == "free":
                jac[row, int(idx)] = 1.0
        return jac

    def free_coord_count(self) -> int:
        """Return total number of Wyckoff-allowed free fractional coordinate parameters."""
        return sum(site.coord_basis.shape[1] for site in self.sites)

    def floating_origin_basis(self) -> np.ndarray:
        """Return orthonormal basis (3, k) for global translations fixed by all rotations."""
        return _stabilizer_basis([rot for rot, _ in self._ops])

    def with_site_updates(
        self,
        dx_free: Sequence[float] | np.ndarray | None = None,
        u_isos: Sequence[float] | np.ndarray | None = None,
        occupancies: Sequence[float] | np.ndarray | None = None,
    ) -> AsymmetricCrystal:
        """Return a new crystal with Wyckoff-projected coordinates, U_iso, or occupancies."""
        n_sites = len(self.sites)
        n_coord = self.free_coord_count()
        dx_arr: np.ndarray | None = None
        if dx_free is not None:
            dx_arr = np.asarray(dx_free, dtype=float)
            if dx_arr.shape != (n_coord,) or not np.all(np.isfinite(dx_arr)):
                raise ValueError(f"dx_free must be finite with shape ({n_coord},)")
        u_arr: np.ndarray | None = None
        if u_isos is not None:
            u_arr = np.asarray(u_isos, dtype=float)
            if u_arr.shape != (n_sites,) or not np.all(np.isfinite(u_arr)):
                raise ValueError(f"u_isos must be finite with shape ({n_sites},)")
        occ_arr: np.ndarray | None = None
        if occupancies is not None:
            occ_arr = np.asarray(occupancies, dtype=float)
            if occ_arr.shape != (n_sites,) or not np.all(np.isfinite(occ_arr)):
                raise ValueError(f"occupancies must be finite with shape ({n_sites},)")

        new_sites: list[AsymmetricSite] = []
        expanded: list[tuple[str, str, np.ndarray, float]] = []
        group_order = len(self._ops)
        offset = 0
        for i, site in enumerate(self.sites):
            dof = site.coord_basis.shape[1]
            if dx_arr is not None and dof > 0:
                du = dx_arr[offset : offset + dof]
                new_xyz = _wrap_fract(site.fract_xyz + site.coord_basis @ du)
            else:
                new_xyz = site.fract_xyz
            offset += dof

            orbit, stab_rots = _expand_orbit(new_xyz, self._ops)
            if dx_arr is not None and (
                len(orbit) != site.multiplicity or len(orbit) * len(stab_rots) != group_order
            ):
                raise ValueError(
                    f"Coordinate update at {site.label} changed Wyckoff multiplicity "
                    f"from {site.multiplicity} to {len(orbit)}"
                )

            new_occ = float(occ_arr[i]) if occ_arr is not None else site.occupancy
            new_u = float(u_arr[i]) if u_arr is not None else site.u_iso
            updated = AsymmetricSite(
                label=site.label,
                element=site.element,
                fract_xyz=new_xyz,
                occupancy=new_occ,
                u_iso=new_u,
                multiplicity=site.multiplicity,
                symmetry_code=site.symmetry_code,
                coord_basis=site.coord_basis,
            )
            new_sites.append(updated)
            for pos in orbit:
                expanded.append((updated.element, updated.label, pos, updated.occupancy))

        if _cluster_max_occupancy(expanded) > 1.0 + 1e-8:
            raise ValueError("Summed site occupancy exceeds one")

        return AsymmetricCrystal(
            cell=self.cell,
            sites=tuple(new_sites),
            space_group_hm=self.space_group_hm,
            space_group_number=self.space_group_number,
            crystal_system=self.crystal_system,
            name=self.name,
            data_category=self.data_category,
            _spacegroup=self._spacegroup,
            _ops=self._ops,
            _free_names=self._free_names,
            _cell_map=self._cell_map,
        )

    def expand_to_powder_structure(self) -> PowderStructure:
        """Expand asymmetric-unit sites into a full unit-cell PowderStructure."""
        gemmi = _require_gemmi()
        uc = gemmi.UnitCell(*self.cell.tolist())
        lattice = np.asarray(uc.orth.mat.tolist(), dtype=float).T
        expanded = self._expand_all()
        return PowderStructure(
            lattice=lattice,
            frac_coords=np.asarray([row[2] for row in expanded], dtype=float),
            species=tuple(row[0] for row in expanded),
            occupancies=np.asarray([row[3] for row in expanded], dtype=float),
            b_iso=8.0 * np.pi**2 * np.asarray([row[4] for row in expanded], dtype=float),
            name=self.name,
            data_category=self.data_category,
        )

    def snapshot_dict(self) -> dict[str, Any]:
        """Return a structural snapshot compatible with _guards._check_structure."""
        gemmi = _require_gemmi()
        volume = float(gemmi.UnitCell(*self.cell.tolist()).volume)
        cell_dict = {
            "length_a": float(self.cell[0]),
            "length_b": float(self.cell[1]),
            "length_c": float(self.cell[2]),
            "angle_alpha": float(self.cell[3]),
            "angle_beta": float(self.cell[4]),
            "angle_gamma": float(self.cell[5]),
            "volume": volume,
        }
        expanded_raw = self._expand_all()
        expanded = [(el, lbl, pos, occ) for el, lbl, pos, occ, _ in expanded_raw]
        max_occ = _cluster_max_occupancy(expanded)
        min_non_h, pair_non_h, min_h, pair_h = _min_distances_from_expanded(expanded, cell_dict)
        sites_list = [
            {
                "label": site.label,
                "element": site.element,
                "xyz": site.fract_xyz.tolist(),
                "symmetry": site.symmetry_code,
                "multiplicity": int(site.multiplicity),
                "occupancy": float(site.occupancy),
                "u_iso": float(site.u_iso),
            }
            for site in self.sites
        ]
        snap: dict[str, Any] = {
            "space_group": self.space_group_hm,
            "max_site_occupancy": max_occ,
            "cell": cell_dict,
            "sites": sites_list,
            "min_non_h_distance_angstrom": min_non_h,
            "min_non_h_pair": list(pair_non_h) if pair_non_h is not None else None,
            "min_h_distance_angstrom": min_h,
            "min_h_pair": list(pair_h) if pair_h is not None else None,
        }
        snap["geometry_fingerprint"] = _model_geometry_fingerprint(snap)
        return snap

    def cell_mass_amu(self) -> float:
        """Return total unit-cell mass in atomic mass units (u / Da)."""
        gemmi = _require_gemmi()
        return float(
            sum(
                site.multiplicity * site.occupancy * gemmi.Element(site.element).weight
                for site in self.sites
            )
        )

    def density_g_cm3(self) -> float:
        """Return crystallographic mass density in g/cm^3."""
        gemmi = _require_gemmi()
        volume = float(gemmi.UnitCell(*self.cell.tolist()).volume)
        return float(self.cell_mass_amu() / volume * _AMU_PER_A3_TO_G_PER_CM3)

    def to_cif_string(self, *, data_category: str | None = None) -> str:
        """Serialize the crystal model to a standard isotropic CIF string."""
        category = self.data_category if data_category is None else data_category
        validate_data_category(category)
        gemmi = _require_gemmi()
        doc = gemmi.cif.Document()
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", self.name or "structure").strip("_") or "structure"
        block = doc.add_new_block(safe_name)
        for key, val in zip(_CELL_KEYS, self.cell):
            block.set_pair(f"_cell_{key}", f"{float(val):.8f}")
        volume = float(gemmi.UnitCell(*self.cell.tolist()).volume)
        block.set_pair("_cell_volume", f"{volume:.8f}")
        block.set_pair("_space_group_name_H-M_alt", gemmi.cif.quote(self.space_group_hm))
        block.set_pair("_space_group_IT_number", str(self.space_group_number))

        loop = block.init_loop(
            "_atom_site_",
            [
                "label",
                "type_symbol",
                "fract_x",
                "fract_y",
                "fract_z",
                "occupancy",
                "U_iso_or_equiv",
                "adp_type",
                "symmetry_multiplicity",
            ],
        )
        for site in self.sites:
            loop.add_row(
                [
                    gemmi.cif.quote(site.label),
                    site.element,
                    f"{float(site.fract_xyz[0]):.10f}",
                    f"{float(site.fract_xyz[1]):.10f}",
                    f"{float(site.fract_xyz[2]):.10f}",
                    f"{float(site.occupancy):.8f}",
                    f"{float(site.u_iso):.8f}",
                    "Uiso",
                    str(site.multiplicity),
                ]
            )
        return f"# data_category: {category}\n{doc.as_string()}"
