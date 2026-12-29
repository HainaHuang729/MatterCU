"""Analytical lattice builders and curated real-material structural presets."""

from __future__ import annotations

import sysconfig
from pathlib import Path

import numpy as np

from mattercu.structure.crystal import Material, Site

_DATA_STRUCTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "structures"


def chain_1d(a: float = 4.0, interchain: float = 12.0, spin: float = 1.0) -> Material:
    """1D spin chain along the a-axis (`analytical_benchmark`)."""
    lattice = np.diag([a, interchain, interchain])
    sites = [Site(species="M", frac_coords=np.array([0.0, 0.0, 0.0]), spin=spin, magnetic=True, label="M1")]
    return Material(
        lattice=lattice,
        sites=sites,
        name="Chain_1D",
        metadata={"data_category": "analytical_benchmark", "reference": "Exact 1D spin chain"},
    )


def square_lattice_2d(
    a: float = 3.8,
    c: float = 13.0,
    spin: float = 0.5,
    magnetic_cell: str = "sqrt2",
    ion_type: str = "Cu2+",
) -> Material:
    """2D square lattice (`analytical_benchmark`).

    magnetic_cell:
        - "primitive": 1 magnetic site per cell (FM or Q=(0.5,0.5,0) spiral)
        - "sqrt2": rotated sqrt(2)xsqrt(2) cell with 2 sublattices for collinear Neel AFM
        - "2x2": 2x2 supercell with 4 sublattices
    """
    lattice = np.diag([a, a, c])
    sites = [
        Site(
            species="M",
            frac_coords=np.array([0.0, 0.0, 0.0]),
            spin=spin,
            magnetic=True,
            label="M1",
            ion_type=ion_type,
        )
    ]
    base = Material(
        lattice=lattice,
        sites=sites,
        name="Square_2D",
        metadata={"data_category": "analytical_benchmark", "reference": "2D square-lattice Heisenberg model"},
    )
    if magnetic_cell == "primitive":
        return base
    if magnetic_cell == "sqrt2":
        return base.make_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]))
    if magnetic_cell == "2x2":
        return base.make_supercell((2, 2, 1))
    raise ValueError(f"Unknown magnetic_cell '{magnetic_cell}'")


def bilayer_square_lattice(
    a: float = 3.83,
    d_perp: float = 3.87,
    c: float = 20.5,
    spin: float = 0.5,
    magnetic_cell: str = "sqrt2",
    ion_type: str = "Ni2+",
) -> Material:
    """2D bilayer square lattice with two z-planes separated by `d_perp` (`analytical_benchmark`)."""
    dz = d_perp / c
    if dz >= 0.5:
        raise ValueError("c must be greater than 2 * d_perp to avoid periodic z-overlap.")
    lattice = np.diag([a, a, c])
    sites = [
        Site("M", np.array([0.0, 0.0, 0.0]), spin=spin, magnetic=True, label="M_L1", ion_type=ion_type),
        Site("M", np.array([0.0, 0.0, dz]), spin=spin, magnetic=True, label="M_L2", ion_type=ion_type),
    ]
    base = Material(
        lattice=lattice,
        sites=sites,
        name="Bilayer_Square_2D",
        metadata={
            "data_category": "analytical_benchmark",
            "reference": "Bilayer square-lattice Heisenberg model",
            "d_perp_angstrom": d_perp,
        },
    )
    if magnetic_cell == "primitive":
        return base
    if magnetic_cell == "sqrt2":
        return base.make_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]))
    raise ValueError(f"Unknown magnetic_cell '{magnetic_cell}'")


def trilayer_square_lattice(
    a: float = 3.83,
    d_perp: float = 3.87,
    c: float = 28.0,
    spin: float = 0.5,
    magnetic_cell: str = "sqrt2",
    ion_type: str = "Ni2+",
) -> Material:
    """2D trilayer square lattice with three z-planes at 0, d_perp, 2*d_perp (`analytical_benchmark`)."""
    dz = d_perp / c
    if 3 * d_perp >= c:
        raise ValueError("c must exceed 3 * d_perp.")
    lattice = np.diag([a, a, c])
    sites = [
        Site("M", np.array([0.0, 0.0, 0.0]), spin=spin, magnetic=True, label="M_L1", ion_type=ion_type),
        Site("M", np.array([0.0, 0.0, dz]), spin=spin, magnetic=True, label="M_L2", ion_type=ion_type),
        Site("M", np.array([0.0, 0.0, 2.0 * dz]), spin=spin, magnetic=True, label="M_L3", ion_type=ion_type),
    ]
    base = Material(
        lattice=lattice,
        sites=sites,
        name="Trilayer_Square_2D",
        metadata={
            "data_category": "analytical_benchmark",
            "reference": "Trilayer square-lattice Heisenberg model",
            "d_perp_angstrom": d_perp,
        },
    )
    if magnetic_cell == "primitive":
        return base
    if magnetic_cell == "sqrt2":
        return base.make_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]))
    raise ValueError(f"Unknown magnetic_cell '{magnetic_cell}'")


def simple_cubic_3d(a: float = 4.0, spin: float = 1.0) -> Material:
    """3D simple cubic lattice (`analytical_benchmark`)."""
    lattice = np.diag([a, a, a])
    sites = [Site("M", np.array([0.0, 0.0, 0.0]), spin=spin, magnetic=True, label="M1")]
    return Material(
        lattice=lattice,
        sites=sites,
        name="Simple_Cubic_3D",
        metadata={"data_category": "analytical_benchmark", "reference": "3D simple cubic lattice"},
    )


def _load_bundled_cif(filename: str, *, structure_type: str | None = None) -> Material:
    # pip --target puts wheel data beside the imported package, even if the
    # interpreter prefix contains a different installation of MatterCU.
    shared = Path("share/mattercu/structures") / filename
    candidates = (
        Path(__file__).resolve().parents[2] / shared,
        _DATA_STRUCTURES_DIR / filename,
        Path(sysconfig.get_path("data")) / shared,
    )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        locations = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Bundled CIF file not found: {locations}")
    material = Material.from_cif(path)
    if structure_type is not None:
        material.metadata["structure_type"] = structure_type
    return material


def la2cuo4() -> Material:
    """Load bundled La2CuO4 tetragonal I4/mmm CuO2-plane structural cell (`published_experiment`)."""
    return _load_bundled_cif("La2CuO4.cif")


def la3ni2o7() -> Material:
    """Load bundled La3Ni2O7 bilayer nickelate structural cell (`published_experiment`)."""
    return _load_bundled_cif("La3Ni2O7.cif", structure_type="pseudo-tetragonal bilayer")


def la3ni2o7_i4mmm_primitive() -> Material:
    """Load stoichiometric Z=1 primitive I4/mmm 12-atom La3Ni2O7 cell (`published_experiment`)."""
    return _load_bundled_cif("La3Ni2O7_I4mmm_prim.cif", structure_type="I4/mmm")


def ndnio2() -> Material:
    """Load bundled NdNiO2 infinite-layer nickelate structural cell (`published_experiment`)."""
    return _load_bundled_cif("NdNiO2.cif", structure_type="P4/mmm")


def prnio2() -> Material:
    """Load bundled PrNiO2 infinite-layer nickelate structural cell (`published_experiment`)."""
    return _load_bundled_cif("PrNiO2.cif")


def smnio2() -> Material:
    """Load bundled SmNiO2 infinite-layer nickelate structural cell (`published_experiment`)."""
    return _load_bundled_cif("SmNiO2.cif")


def la4ni3o10() -> Material:
    """Load bundled La4Ni3O10 trilayer nickelate structural cell (`published_experiment`)."""
    return _load_bundled_cif("La4Ni3O10.cif")


def alpha_fe2o3() -> Material:
    """Load bundled alpha-Fe2O3 (hematite) altermagnet structural cell (`published_experiment`)."""
    return _load_bundled_cif("alpha_Fe2O3.cif")


def eual4() -> Material:
    """Load bundled EuAl4 body-centered tetragonal structural cell (`published_experiment`)."""
    return _load_bundled_cif("EuAl4.cif")


def srcuo2() -> Material:
    """Load bundled infinite-layer SrCuO2 P4/mmm parent cuprate cell (`published_experiment`)."""
    return _load_bundled_cif("SrCuO2.cif", structure_type="P4/mmm")


def slco() -> Material:
    """Load bundled electron-doped Sr_{0.9}La_{0.1}CuO2 (SLCO) P4/mmm cell (`published_experiment`)."""
    mat = _load_bundled_cif("SLCO.cif")
    mat.metadata.update(
        nominal_composition="Sr0.9La0.1CuO2",
        explicit_la_sites=False,
        composition_model="average structural cell with Sr on the A site",
    )
    return mat
