"""Explicit unit-cell sites for kinematic powder diffraction."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from mattercu.constants import validate_data_category

if TYPE_CHECKING:
    from mattercu.structure import Material


def _require_gemmi() -> ModuleType:
    try:
        import gemmi
    except ImportError as exc:
        raise ImportError("Install mattercu[diffraction] for Gemmi CIF and X-ray support.") from exc
    return gemmi


@dataclass(frozen=True, eq=False)
class PowderStructure:
    """Full unit cell with row lattice vectors (Å), site fractions and isotropic B (Å²).

    Each row is a single atom or a partially occupied component of a mixed site.
    Species are neutral element symbols. The data category describes this input
    structure, independently of the provenance of any calculation made with it.
    """

    lattice: np.ndarray
    frac_coords: np.ndarray
    species: tuple[str, ...]
    occupancies: np.ndarray
    b_iso: np.ndarray
    name: str = "PowderStructure"
    data_category: str = "synthetic"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        species = tuple(self.species)
        if (
            isinstance(self.species, str)
            or not species
            or any(not isinstance(s, str) or not re.fullmatch("[A-Z][a-z]?", s) for s in species)
        ):
            raise ValueError("species must be a non-empty sequence of element symbols")
        object.__setattr__(self, "species", species)
        n = len(species)
        for field, shape in (
            ("lattice", (3, 3)),
            ("frac_coords", (n, 3)),
            ("occupancies", (n,)),
            ("b_iso", (n,)),
        ):
            arr = np.array(getattr(self, field), dtype=float, copy=True)
            if arr.shape != shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"{field} must be finite with shape {shape}")
            if field == "frac_coords":
                arr %= 1.0
            arr.setflags(write=False)
            object.__setattr__(self, field, arr)

        if np.linalg.matrix_rank(self.lattice) < 3:
            raise ValueError("lattice must be nonsingular")
        if np.any(self.b_iso < 0):
            raise ValueError("b_iso must be non-negative")
        occ = self.occupancies
        if np.any((occ < 0) | (occ > 1)) or not np.any(occ > 0):
            raise ValueError("occupancies must be in [0, 1] with at least one occupied site")
        # Protect against expanding an already symmetry-expanded site list twice.
        sites = np.round(self.frac_coords, decimals=9) % 1.0
        _, index = np.unique(sites, axis=0, return_inverse=True)
        if np.any(np.bincount(index.ravel(), weights=occ) > 1.0 + 1e-9):
            raise ValueError("summed occupancies at a single position exceed one")

    @classmethod
    def from_material(cls, material: Material) -> PowderStructure:
        """Use all explicit Material sites with unit occupancy and zero B.

        Material does not preserve CIF occupancies or displacement parameters.
        For those data and crystallographic symmetry expansion use from_cif directly.
        """
        n = len(material.sites)
        return cls(
            material.lattice,
            material.frac_coords,
            tuple(s.species for s in material.sites),
            np.ones(n),
            np.zeros(n),
            material.name,
            material.metadata["data_category"],
        )

    @classmethod
    def from_cif(cls, path: str | Path, *, data_category: str | None = None) -> PowderStructure:
        """Expand one small-molecule CIF block with chemical site occupancies.

        Absent symmetry means explicit unit-cell sites (P1). Absent occupancy
        and isotropic displacement columns mean occupancy 1 and B = 0. Ionic
        labels use neutral-atom form factors. The default provenance comes from
        the MatterCU comment header, falling back to unverified_prediction.
        """
        gemmi = _require_gemmi()
        text = Path(path).read_text(encoding="utf-8-sig")
        if data_category is None:
            header = re.search(r"^#\s*data_category:\s*(\S+)", text, re.MULTILINE)
            data_category = header[1] if header else "unverified_prediction"
        doc = gemmi.cif.read_string(text)
        if len(doc) != 1:
            raise ValueError("Expected one CIF data block")
        block = doc.sole_block()

        # Gemmi fills in absent dimensions and substitutes occupancy 1 or B 0
        # for unknown values. Reject those cases before constructing the cell.
        dims = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
        for dim in dims:
            value = gemmi.cif.as_number(block.find_value("_cell_" + dim) or "?")
            if not np.isfinite(value) or value <= 0 or (dim.startswith("angle") and value >= 180):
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
                if not np.isfinite(gemmi.cif.as_number(row[i])):
                    raise ValueError(f"Unknown _atom_site_{field} at {row[0]}")

        for tag in ("_space_group_IT_number", "_symmetry_Int_Tables_number"):
            number = block.find_value(tag)
            if number is not None and gemmi.cif.as_int(number, 0) not in range(1, 231):
                raise ValueError(f"Invalid space group number in {tag}")
        for tag in ("_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M"):
            raw_hm = block.find_value(tag)
            if raw_hm is None:
                continue
            hm_str = gemmi.cif.as_string(raw_hm).strip()
            if hm_str and gemmi.find_spacegroup_by_name(hm_str) is None:
                # Normalize standard CIF/pymatgen screw-axis subscripts (e.g. P2_1/c -> P21/c)
                # before SmallStructure construction only when valid in International Tables.
                normalized_hm = re.sub(r"([2346])_([1-5])", r"\1\2", hm_str)
                if (
                    normalized_hm != hm_str
                    and gemmi.find_spacegroup_by_name(normalized_hm) is not None
                ):
                    block.set_pair(tag, gemmi.cif.quote(normalized_hm))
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
        if crystal.spacegroup and not crystal.cell.is_compatible_with_spacegroup(crystal.spacegroup):
            raise ValueError("Space group incompatible with cell dimensions")
        if any(site.element.atomic_number == 0 for site in crystal.sites):
            raise ValueError("CIF contains an unrecognized element")

        sites = crystal.get_all_unit_cell_sites()
        # Gemmi's expansion can merge split sites up to 0.4 Å apart. Check
        # orbit sizes with a tighter tolerance for rounded special positions.
        counts = Counter(site.label for site in sites)
        group_order = 1 + len(crystal.cell.images)
        for site in crystal.sites:
            stabilizer = 1 + crystal.cell.is_special_position(site.fract, 1e-3)
            if counts[site.label] * stabilizer != group_order:
                raise ValueError(
                    f"Ambiguous symmetry expansion at {site.label}. Supply explicit P1 sites."
                )
        for field in ("symmetry_multiplicity", "site_symmetry_multiplicity"):
            for label, mult in block.find("_atom_site_", ["label", field]):
                if counts[gemmi.cif.as_string(label)] != gemmi.cif.as_number(mult):
                    raise ValueError(f"Inconsistent CIF multiplicity at {label}")
        return cls(
            np.asarray(crystal.cell.orth.mat.tolist()).T,
            np.array([s.fract.tolist() for s in sites]),
            tuple(s.element.name for s in sites),
            np.array([s.occ for s in sites]),
            8 * np.pi**2 * np.array([s.u_iso for s in sites]),
            crystal.name,
            data_category,
        )
