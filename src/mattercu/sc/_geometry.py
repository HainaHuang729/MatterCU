"""Nominal composition and periodic local environments for the FP1 cells."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import re

import numpy as np

from mattercu.sc._inputs import cif_path, group, missing
from mattercu.structure.crystal import Material, Site

# Pauling EN, neutral valence count (including 3d or 4f), Cordero single-bond radius in Å.
# Use the elemental Fe radius convention (low-spin entry) throughout the composition table.
ELEMENT_TABLE = "FP1 elements v1 (Pauling/Allred, Eu=1.20 per Guo & Liu 2011, Cordero 10.1039/B801115J)"
_ELEMENTS = {
    "La": (1.10, 3, 2.07),
    "Sr": (0.95, 2, 1.95),
    "Cu": (1.90, 11, 1.32),
    "O": (3.44, 6, 0.66),
    "Nd": (1.14, 6, 2.01),
    "Pr": (1.13, 5, 2.03),
    "Sm": (1.17, 8, 1.98),
    "Ni": (1.91, 10, 1.24),
    "Fe": (1.83, 8, 1.32),
    "Eu": (1.20, 9, 1.98),
    "Al": (1.61, 3, 1.21),
}
_COUNTERION = {"La": 3, "Sr": 2, "Nd": 3, "Pr": 3, "Sm": 3, "O": -2}
_TM = {"Cu", "Ni", "Fe"}
_IMAGES = np.array(list(product((-1, 0, 1), repeat=3)))
_NO_APICAL = "structure has no apical oxygen coordination"


def composition(row):
    formula = row.formula.removeprefix("alpha-")
    tokens = re.findall(r"([A-Z][a-z]?)(\d+(?:\.\d+)?|\.\d+)?", formula)
    if not tokens or "".join(s + n for s, n in tokens) != formula:
        raise ValueError(f"Unresolved stoichiometry in {row.formula}")
    counts = Counter()
    for element, number in tokens:
        counts[element] += float(number or 1)
    if any(x <= 0 for x in counts.values()) or not counts.keys() <= _ELEMENTS.keys():
        raise ValueError(f"Unresolved elemental table or nonpositive stoichiometry in {row.formula}")
    fractions = np.array(list(counts.values())) / counts.total()
    table = np.array([_ELEMENTS[s] for s in counts])
    en, ve, radius = fractions @ table
    values = dict(
        comp_en_mean=en,
        comp_valence_e_mean=ve,
        comp_covalent_r_mean=radius,
        comp_en_std=np.sqrt(fractions @ (table[:, 0] - en) ** 2),
    )
    tm = sum(counts[s] for s in _TM)
    if counts["O"] > 0 and tm:
        values["comp_tm_o_ratio"] = tm / counts["O"]
        if counts.keys() - _TM <= _COUNTERION.keys():
            values["comp_tm_formal_valence"] = -sum(counts[s] * q for s, q in _COUNTERION.items()) / tm
    result = group(
        values,
        "Atomic-fraction statistics and formula charge neutrality",
        "Nominal composition",
        f"{row.formula}, {ELEMENT_TABLE}",
        parameter="Neutral s,p,d,f counts. O=-2, Sr=+2, trivalent rare earths.",
        physical="Formal charges are ionic counts.",
    )
    if not counts["O"]:
        result["comp_tm_o_ratio"] = missing("formula contains no oxygen", "not_applicable")
    if not tm:
        result["comp_tm_formal_valence"] = missing(
            "formula contains no transition-metal sublattice", "not_applicable"
        )
    return result


def structure_domain(row, uid):
    oxide = row.material_family in ("cuprate", "nickelate")
    eu = row.parent_compound == "EuAl4"
    if uid == "struct_d_apical_o_ang" and row.parent_compound in (
        "SrCuO2",
        "SLCO",
        "NdNiO2",
        "PrNiO2",
        "SmNiO2",
        "alpha-Fe2O3",
        "EuAl4",
    ):
        return _NO_APICAL
    if uid in ("struct_d_interlayer_ang", "struct_c_over_a") and not oxide:
        return "layer spacing is defined for stacked Cu/Ni oxide planes"
    if eu and uid in ("struct_d_tm_o_ab_ang", "struct_tm_o_tm_angle_deg", "struct_a_plane_ang"):
        return "EuAl4 has no transition-metal oxide network"
    return None


def load_structure(row, inputs):
    material = inputs.cif(row.structure_ref)
    if row.parent_compound == "alpha-Fe2O3" and cif_path(row.structure_ref).endswith("/alpha_Fe2O3.cif"):
        # The preset lists one R motif and only one inversion partner of each O.
        # Expand the same R-3c motif as discovery._native.hematite_primitive in the hexagonal frame.
        motif = material.sites + [
            Site("O", -s.frac_coords, magnetic=False) for s in material.sites if s.species == "O"
        ]
        sites = [
            Site(
                s.species,
                s.frac_coords + np.array(shift) / 3,
                s.spin,
                s.g_factor,
                s.magnetic,
                s.label,
                s.ion_type,
            )
            for shift in ((0, 0, 0), (2, 1, 1), (1, 2, 2))
            for s in motif
        ]
        material = Material(material.lattice, sites, material.name, material.metadata)
    if row.epitaxial_strain_pct and not row.is_experimental_condition:
        strain = row.epitaxial_strain_pct / 100
        normal = _normal(row, material)
        material = material.apply_strain(strain * (np.eye(3) - np.outer(normal, normal)))
    return material


def _normal(row, material):
    a, b, c = np.linalg.solve(material.metadata["supercell_matrix"], material.lattice)
    # bct primitive (a1-a2, a1-a3) are the two conventional basal translations.
    if cif_path(row.structure_ref).endswith("_I4mmm_prim.cif"):
        # Primitive row lengths coincide by I4/mmm symmetry. Unit directions recover
        # the basal frame even if a CIF reader dropped a diagonal supercell's metadata.
        a, b, c = (v / np.linalg.norm(v) for v in (a, b, c))
        a, b = a - b, a - c
    n = np.cross(a, b)
    return n / np.linalg.norm(n)


def _vectors(center, sites, lattice):
    delta = sites - center
    wrapped = delta - np.rint(delta)
    return ((wrapped[:, None, :] + _IMAGES) @ lattice).reshape(-1, 3)


def _planar_repeats(vectors, normal):
    plane = vectors[np.abs(vectors @ normal) < 1e-7]
    lengths = np.linalg.norm(plane, axis=1)
    order = np.argsort(lengths)
    axes = plane[order[lengths[order] > 1e-6]]
    if len(axes):
        areas = np.linalg.norm(np.cross(axes[0], axes), axis=1)
        independent = np.flatnonzero(areas > 1e-5)
        if len(independent):
            second = independent[0]
            return np.linalg.norm(axes[0]), np.linalg.norm(axes[second]), areas[second]
    raise ValueError("No two independent basal translations of the metal sublattice")


def geometry(row, material, source):
    eu = row.parent_compound == "EuAl4"
    fe = row.parent_compound == "alpha-Fe2O3"
    species = np.array([s.species for s in material.sites])
    coords = material.frac_coords
    tm = coords[np.isin(species, ("Eu",) if eu else tuple(_TM))]
    ligands = coords[species == ("Al" if eu else "O")]
    if not len(tm):
        raise ValueError("CIF lacks metal sites for the specified structure")
    normal = _normal(row, material)
    tm_vectors = np.vstack([_vectors(center, tm, material.lattice) for center in tm])
    a, b, area = _planar_repeats(tm_vectors, normal)
    values = dict(struct_b_over_a=b / a)
    if not eu:
        values["struct_a_plane_ang"] = a
    if not (eu or fe):
        heights = abs(tm_vectors @ normal)
        values["struct_d_interlayer_ang"] = heights[heights > 1.5].min()
        values["struct_c_over_a"] = material.volume / (len(tm) * area * a)

    coord, equatorial, apical, angles = [], [], [], []
    for center in tm:
        v = _vectors(center, ligands, material.lattice)
        length = np.linalg.norm(v, axis=1)
        axial = abs(v @ normal) > 0.85 * length
        eq = (length < 2.35) & (~axial | fe)
        equatorial.extend(length[eq])
        ap = axial & (length >= 2.1) & (length <= 3.1)
        if ap.any():
            apical.append(length[ap].min())
        shell = (length < 3.8) if eu else eq | (axial & (length <= 3.1) & (not fe))
        coord.append(np.count_nonzero(shell))
    for oxygen in ligands if not eu else ():
        v = _vectors(oxygen, tm, material.lattice)
        length = np.linalg.norm(v, axis=1)
        bonds = v[(length < 2.35) & ((abs(v @ normal) < 0.6 * length) | fe)]
        for left, right in combinations(bonds, 2):
            angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(left, right)), left @ right)))
    if equatorial and not eu:
        values["struct_d_tm_o_ab_ang"] = min(equatorial)
    if angles:
        values["struct_tm_o_tm_angle_deg"] = np.mean(angles)
    if len(apical) == len(tm) and not structure_domain(row, "struct_d_apical_o_ang"):
        values["struct_d_apical_o_ang"] = np.mean(apical)

    # The ambient RP presets are site lists without a space-group expansion. Missing outer
    # apical sites cannot be reconstructed from their formula or from a different pressure.
    partial = (
        row.parent_compound in ("La3Ni2O7", "La4Ni3O10")
        and len(ligands) / len(tm) < (3.5 if row.n_layers == 2 else 10 / 3) - 1e-7
    )
    if ligands.size and all(coord) and not partial:
        values["struct_tm_coord_num"] = np.mean(coord)
    note = "Listed sites in incomplete oxygen motif. " if partial else ""
    if fe:
        note += "R centering and O inversion partners expanded as in discovery/_native.py. "
    if eu:
        note += "Eu–Al first shell below 3.8 Å. "
    result = group(
        values,
        "Periodic neighbor images in the crystal basal/stacking frame",
        "Periodic CIF geometry",
        source + ". " + note,
        numerical="Cartesian bond vectors from wrapped fractional coordinates and 27 periodic images.",
        parameter="Equatorial shell <2.35 Å, long apical 2.1–3.1 Å, axial coordination through 3.1 Å.",
        physical="Per-plane mean repeat from volume / (TM count × basal primitive area).",
    )
    if partial:
        for feature in ("struct_tm_coord_num", "struct_d_apical_o_ang"):
            result[feature] = missing(
                "incomplete oxygen site list in the bundled CIF, including missing outer apical positions",
                source=source,
            )
    return result
