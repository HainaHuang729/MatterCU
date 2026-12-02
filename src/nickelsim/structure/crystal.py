"""Core Crystal / Material representation and periodic geometry operations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nickelsim.constants import DEFAULT_G_FACTOR, validate_data_category
from nickelsim.structure.io import (
    lattice_from_cell_params,
    read_cif,
    read_poscar,
    read_xyz,
    write_cif,
    write_poscar,
    write_xyz,
)

# Default magnetic heuristic for transition-metal / rare-earth ions when loading raw CIFs
_DEFAULT_MAGNETIC_SPECIES: dict[str, tuple[float, str]] = {
    "Cu": (0.5, "Cu2+"),
    "Ni": (0.5, "Ni2+"),
    "Fe": (2.5, "Fe3+"),
    "Eu": (3.5, "Eu2+"),
    "Co": (1.5, "Co2+"),
    "Mn": (2.5, "Mn2+"),
    "Cr": (1.5, "Cr3+"),
}


@dataclass
class Site:
    """Single atomic site in a unit cell."""

    species: str
    frac_coords: np.ndarray
    spin: float = 0.0
    g_factor: float = DEFAULT_G_FACTOR
    magnetic: bool = True
    label: str = ""
    ion_type: str | None = None

    def __post_init__(self) -> None:
        self.frac_coords = np.asarray(self.frac_coords, dtype=np.float64) % 1.0
        if self.frac_coords.shape != (3,):
            raise ValueError(f"frac_coords must have shape (3,), got {self.frac_coords.shape}")
        self.spin = float(self.spin)
        self.g_factor = float(self.g_factor)
        if not self.label:
            self.label = self.species
        if self.magnetic and self.spin <= 0.0:
            raise ValueError(f"Magnetic site {self.label} must have spin > 0, got {self.spin}")


@dataclass(frozen=True)
class NeighborBond:
    """Directed periodic neighbor pair between magnetic sublattices."""

    sub_a: int
    sub_b: int
    dR: tuple[int, int, int]
    distance: float
    displacement_cart: np.ndarray


class Material:
    """Crystal structure and magnetic sublattice container.

    Lattice vectors are stored as rows of a 3x3 matrix `lattice` in Angstroms.
    Reciprocal lattice `B = 2 * pi * inv(A).T` obeys `A @ B.T == 2 * pi * I`.
    """

    def __init__(
        self,
        lattice: np.ndarray,
        sites: Sequence[Site],
        name: str = "Material",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.lattice = np.asarray(lattice, dtype=np.float64)
        if self.lattice.shape != (3, 3):
            raise ValueError(f"lattice must have shape (3, 3), got {self.lattice.shape}")
        if abs(np.linalg.det(self.lattice)) < 1e-12:
            raise ValueError("Lattice matrix is singular (zero unit-cell volume).")
        self.sites: list[Site] = [deepcopy(s) for s in sites]
        self.name = str(name)
        self.metadata: dict[str, Any] = dict(metadata or {})
        cat = self.metadata.get("data_category", "synthetic")
        validate_data_category(cat)
        self.metadata["data_category"] = cat
        if "supercell_matrix" not in self.metadata:
            self.metadata["supercell_matrix"] = np.eye(3, dtype=int)

    @property
    def volume(self) -> float:
        """Unit-cell volume in Angstrom^3."""
        return float(abs(np.linalg.det(self.lattice)))

    @property
    def reciprocal_lattice(self) -> np.ndarray:
        """Reciprocal lattice matrix B (rows b1, b2, b3 in A^-1) with A @ B.T == 2*pi*I."""
        return 2.0 * np.pi * np.linalg.inv(self.lattice).T

    @property
    def frac_coords(self) -> np.ndarray:
        """All site fractional coordinates, shape (N_sites, 3)."""
        if not self.sites:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack([s.frac_coords for s in self.sites])

    @property
    def cart_coords(self) -> np.ndarray:
        """All site Cartesian coordinates (A), shape (N_sites, 3)."""
        return self.frac_coords @ self.lattice

    @property
    def magnetic_indices(self) -> list[int]:
        """Indices into `self.sites` of magnetic sites."""
        return [i for i, s in enumerate(self.sites) if s.magnetic]

    @property
    def magnetic_sites(self) -> list[Site]:
        """List of magnetic Site objects defining the magnetic sublattices."""
        return [s for s in self.sites if s.magnetic]

    @property
    def n_magnetic(self) -> int:
        return len(self.magnetic_sites)

    def magnetic_frac_coords(self) -> np.ndarray:
        """Fractional coordinates of magnetic sublattices, shape (N_mag, 3)."""
        mag = self.magnetic_sites
        if not mag:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack([s.frac_coords for s in mag])

    @classmethod
    def from_cell_parameters(
        cls,
        a: float,
        b: float,
        c: float,
        alpha: float = 90.0,
        beta: float = 90.0,
        gamma: float = 90.0,
        sites: Sequence[Site] = (),
        name: str = "Material",
        metadata: dict[str, Any] | None = None,
    ) -> Material:
        lattice = lattice_from_cell_params(a, b, c, alpha, beta, gamma)
        return cls(lattice=lattice, sites=sites, name=name, metadata=metadata)

    @classmethod
    def from_cif(
        cls,
        path: str | Path,
        magnetic_species: Sequence[str] | None = None,
        spin_map: dict[str, float] | None = None,
        data_category: str | None = None,
    ) -> Material:
        """Load crystal structure from a CIF file.

        If the CIF does not embed `_nickelsim_spin` tags, `magnetic_species` or
        standard transition-metal heuristics identify magnetic sublattices.
        """
        parsed = read_cif(path)
        meta = dict(parsed["metadata"])
        if data_category is not None:
            meta["data_category"] = data_category
        elif "data_category" not in meta:
            meta["data_category"] = "published_experiment"

        sites: list[Site] = []
        for idx, row in enumerate(parsed["sites"]):
            sp = row["species"]
            explicit_mag = row.get("magnetic")
            explicit_spin = row.get("spin")
            if explicit_mag is not None:
                is_mag = explicit_mag
                spin_val = float(explicit_spin or 0.0)
            elif spin_map and sp in spin_map:
                is_mag = spin_map[sp] > 0
                spin_val = float(spin_map[sp])
            elif magnetic_species is not None:
                is_mag = sp in magnetic_species
                spin_val = _DEFAULT_MAGNETIC_SPECIES.get(sp, (0.5, None))[0] if is_mag else 0.0
            else:
                is_mag = sp in _DEFAULT_MAGNETIC_SPECIES
                spin_val = _DEFAULT_MAGNETIC_SPECIES[sp][0] if is_mag else 0.0

            ion_type = row.get("ion_type") or (_DEFAULT_MAGNETIC_SPECIES[sp][1] if sp in _DEFAULT_MAGNETIC_SPECIES else None)
            sites.append(
                Site(
                    species=sp,
                    frac_coords=row["frac"],
                    spin=spin_val,
                    g_factor=float(row.get("g_factor") or DEFAULT_G_FACTOR),
                    magnetic=is_mag,
                    label=row.get("label") or f"{sp}{idx + 1}",
                    ion_type=ion_type,
                )
            )
        return cls(lattice=parsed["lattice"], sites=sites, name=parsed["name"], metadata=meta)

    def to_cif(self, path: str | Path) -> None:
        write_cif(path, self.name, self.lattice, self.sites, self.metadata)

    @classmethod
    def from_poscar(
        cls,
        path: str | Path,
        magnetic_species: Sequence[str] | None = None,
        spin_map: dict[str, float] | None = None,
    ) -> Material:
        parsed = read_poscar(path)
        sites: list[Site] = []
        for row in parsed["sites"]:
            sp = row["species"]
            if spin_map and sp in spin_map:
                is_mag = spin_map[sp] > 0
                spin_val = float(spin_map[sp])
            elif magnetic_species is not None:
                is_mag = sp in magnetic_species
                spin_val = _DEFAULT_MAGNETIC_SPECIES.get(sp, (0.5, None))[0] if is_mag else 0.0
            else:
                is_mag = sp in _DEFAULT_MAGNETIC_SPECIES
                spin_val = _DEFAULT_MAGNETIC_SPECIES[sp][0] if is_mag else 0.0
            sites.append(
                Site(
                    species=sp,
                    frac_coords=row["frac"],
                    spin=spin_val,
                    magnetic=is_mag,
                    label=row["label"],
                )
            )
        return cls(
            lattice=parsed["lattice"],
            sites=sites,
            name=parsed["name"],
            metadata={"data_category": "synthetic"},
        )

    def to_poscar(self, path: str | Path) -> None:
        write_poscar(path, self.name, self.lattice, self.sites)

    @classmethod
    def from_xyz(
        cls,
        path: str | Path,
        magnetic_species: Sequence[str] | None = None,
        spin_map: dict[str, float] | None = None,
    ) -> Material:
        parsed = read_xyz(path)
        sites: list[Site] = []
        for row in parsed["sites"]:
            sp = row["species"]
            if spin_map and sp in spin_map:
                is_mag = spin_map[sp] > 0
                spin_val = float(spin_map[sp])
            elif magnetic_species is not None:
                is_mag = sp in magnetic_species
                spin_val = _DEFAULT_MAGNETIC_SPECIES.get(sp, (0.5, None))[0] if is_mag else 0.0
            else:
                is_mag = sp in _DEFAULT_MAGNETIC_SPECIES
                spin_val = _DEFAULT_MAGNETIC_SPECIES[sp][0] if is_mag else 0.0
            sites.append(
                Site(
                    species=sp,
                    frac_coords=row["frac"],
                    spin=spin_val,
                    magnetic=is_mag,
                    label=row["label"],
                )
            )
        return cls(
            lattice=parsed["lattice"],
            sites=sites,
            name=parsed["name"],
            metadata={"data_category": "synthetic"},
        )

    def to_xyz(self, path: str | Path) -> None:
        write_xyz(path, self.name, self.lattice, self.sites)

    def make_supercell(self, scaling: Sequence[int] | np.ndarray) -> Material:
        """Build a periodic supercell from a 3-tuple `(nx, ny, nz)` or 3x3 integer matrix `P`.

        For example, `[[1, 1, 0], [1, -1, 0], [0, 0, 1]]` creates the sqrt(2) x sqrt(2)
        in-plane magnetic unit cell for a square-lattice Neel antiferromagnet.
        """
        arr = np.asarray(scaling, dtype=int)
        if arr.shape == (3,):
            P = np.diag(arr)
        elif arr.shape == (3, 3):
            P = arr.copy()
        else:
            raise ValueError(f"scaling must have shape (3,) or (3, 3), got {arr.shape}")

        det = int(round(np.linalg.det(P)))
        if det == 0:
            raise ValueError("Supercell transformation matrix must have non-zero determinant.")
        if det < 0:
            # Flip third row sign or reject? Better to preserve right-handedness or flip sign cleanly.
            raise ValueError("Supercell transformation matrix must have positive determinant.")

        new_lattice = P @ self.lattice
        inv_P = np.linalg.inv(P)

        # Enumerate integer translations inside the parallelepiped spanned by P
        corners = np.array(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
            dtype=np.float64,
        )
        cart_corners = corners @ P
        mins = np.floor(cart_corners.min(axis=0)).astype(int) - 1
        maxs = np.ceil(cart_corners.max(axis=0)).astype(int) + 1

        shifts: list[np.ndarray] = []
        seen_frac: list[np.ndarray] = []
        for ix in range(mins[0], maxs[0] + 1):
            for iy in range(mins[1], maxs[1] + 1):
                for iz in range(mins[2], maxs[2] + 1):
                    R_old = np.array([ix, iy, iz], dtype=np.float64)
                    f_new = (R_old @ inv_P) % 1.0
                    # Snap numerical noise near 1.0 to 0.0
                    f_new = np.where(np.isclose(f_new, 1.0, atol=1e-10), 0.0, f_new)
                    if not any(np.linalg.norm(((f_new - s + 0.5) % 1.0) - 0.5) < 1e-7 for s in seen_frac):
                        seen_frac.append(f_new)
                        shifts.append(R_old)
                    if len(shifts) == det:
                        break
                if len(shifts) == det:
                    break
            if len(shifts) == det:
                break

        if len(shifts) != det:
            raise RuntimeError(f"Supercell enumeration found {len(shifts)} shifts, expected {det}.")

        new_sites: list[Site] = []
        for r_idx, R_old in enumerate(shifts):
            for s in self.sites:
                f_new = ((s.frac_coords + R_old) @ inv_P) % 1.0
                new_sites.append(
                    Site(
                        species=s.species,
                        frac_coords=f_new,
                        spin=s.spin,
                        g_factor=s.g_factor,
                        magnetic=s.magnetic,
                        label=f"{s.label}_sc{r_idx}",
                        ion_type=s.ion_type,
                    )
                )

        new_meta = deepcopy(self.metadata)
        prev_P = np.asarray(new_meta.get("supercell_matrix", np.eye(3, dtype=int)), dtype=int)
        new_meta["supercell_matrix"] = P @ prev_P
        return Material(lattice=new_lattice, sites=new_sites, name=f"{self.name}_supercell", metadata=new_meta)

    def apply_strain(
        self,
        strain: Sequence[float] | np.ndarray,
    ) -> Material:
        """Apply homogeneous engineering strain tensor or (exx, eyy, ezz) diagonal strain.

        Fractional coordinates are held fixed (homogeneous cell deformation).
        """
        arr = np.asarray(strain, dtype=np.float64)
        if arr.shape == (3,):
            eps = np.diag(arr)
        elif arr.shape == (3, 3):
            eps = arr
        else:
            raise ValueError(f"strain must have shape (3,) or (3, 3), got {arr.shape}")

        deform = np.eye(3, dtype=np.float64) + eps
        new_lattice = self.lattice @ deform.T
        new_meta = deepcopy(self.metadata)
        new_meta["applied_strain"] = eps.tolist()
        return Material(lattice=new_lattice, sites=self.sites, name=self.name, metadata=new_meta)

    def substitute_species(
        self,
        target: int | str,
        new_species: str,
        fraction: float = 1.0,
        new_spin: float | None = None,
        magnetic: bool | None = None,
        seed: int = 42,
    ) -> Material:
        """Substitute site(s) by index or species name with optional random doping fraction."""
        new_sites = deepcopy(self.sites)
        if isinstance(target, int):
            indices = [target]
        else:
            indices = [i for i, s in enumerate(new_sites) if s.species == target]
        if not indices:
            raise ValueError(f"No matching sites found for target={target!r}")

        if fraction < 1.0:
            rng = np.random.default_rng(seed)
            n_sub = int(round(fraction * len(indices)))
            indices = list(rng.choice(indices, size=n_sub, replace=False))

        for idx in indices:
            s = new_sites[idx]
            s.species = new_species
            if magnetic is not None:
                s.magnetic = magnetic
            if new_spin is not None:
                s.spin = float(new_spin)
            elif not s.magnetic:
                s.spin = 0.0
            s.label = f"{new_species}{idx + 1}"

        return Material(lattice=self.lattice, sites=new_sites, name=self.name, metadata=self.metadata)

    def create_vacancy(self, indices: Sequence[int]) -> Material:
        """Remove sites at specified indices (e.g., oxygen vacancies)."""
        remove = set(int(i) for i in indices)
        new_sites = [deepcopy(s) for i, s in enumerate(self.sites) if i not in remove]
        return Material(lattice=self.lattice, sites=new_sites, name=self.name, metadata=self.metadata)

    def find_neighbors(
        self,
        r_min: float,
        r_max: float,
        magnetic_only: bool = True,
        species_pair: tuple[str, str] | None = None,
        unique_undirected: bool = False,
    ) -> list[NeighborBond]:
        """Find periodic neighbor pairs with distance in [r_min, r_max] (Angstroms).

        Parameters
        ----------
        magnetic_only:
            If True (default), sub_a and sub_b index into `self.magnetic_sites`.
            If False, they index into `self.sites`.
        unique_undirected:
            If True, keep only one representative per unordered pair `(a, b, dR)` vs `(b, a, -dR)`.
        """
        if r_max < r_min or r_min < 0:
            raise ValueError(f"Invalid distance range [{r_min}, {r_max}]")

        target_sites = self.magnetic_sites if magnetic_only else self.sites
        n = len(target_sites)
        if n == 0:
            return []

        # Bounding integer cell shifts needed to cover radius r_max
        inv_lat = np.linalg.inv(self.lattice)
        # Dual norm ||inv_lat[:, k]|| gives reciprocal spacing
        n_bounds = np.ceil(r_max * np.linalg.norm(inv_lat, axis=0)).astype(int) + 1
        rx = range(-n_bounds[0], n_bounds[0] + 1)
        ry = range(-n_bounds[1], n_bounds[1] + 1)
        rz = range(-n_bounds[2], n_bounds[2] + 1)
        shifts = np.array([(i, j, k) for i in rx for j in ry for k in rz], dtype=int)
        shift_cart = shifts @ self.lattice

        cart = np.vstack([s.frac_coords for s in target_sites]) @ self.lattice
        bonds: list[NeighborBond] = []
        seen_undirected: set[tuple[int, int, int, int, int]] = set()

        for a in range(n):
            for b in range(n):
                if species_pair is not None:
                    sp_a, sp_b = target_sites[a].species, target_sites[b].species
                    if not ((sp_a == species_pair[0] and sp_b == species_pair[1]) or (sp_a == species_pair[1] and sp_b == species_pair[0])):
                        continue
                disp = (cart[b] - cart[a])[None, :] + shift_cart
                dists = np.linalg.norm(disp, axis=1)
                mask = (dists >= r_min) & (dists <= r_max)
                for idx in np.where(mask)[0]:
                    dR = (int(shifts[idx, 0]), int(shifts[idx, 1]), int(shifts[idx, 2]))
                    if a == b and dR == (0, 0, 0):
                        continue
                    if unique_undirected:
                        fwd = (a, b, dR[0], dR[1], dR[2])
                        rev = (b, a, -dR[0], -dR[1], -dR[2])
                        canon = min(fwd, rev)
                        if canon in seen_undirected:
                            continue
                        seen_undirected.add(canon)
                    bonds.append(
                        NeighborBond(
                            sub_a=a,
                            sub_b=b,
                            dR=dR,
                            distance=float(dists[idx]),
                            displacement_cart=disp[idx].copy(),
                        )
                    )
        bonds.sort(key=lambda x: (round(x.distance, 6), x.sub_a, x.sub_b, x.dR))
        return bonds

    # Optional external ecosystem adapters
    def to_ase(self) -> Any:
        try:
            from ase import Atoms
        except ImportError as exc:
            raise ImportError("Install optional dependency `ase` (`pip install nickelsim[structure]`).") from exc
        symbols = [s.species for s in self.sites]
        return Atoms(symbols=symbols, scaled_positions=self.frac_coords, cell=self.lattice, pbc=True)

    @classmethod
    def from_ase(cls, atoms: Any, magnetic_species: Sequence[str] | None = None) -> Material:
        frac = atoms.get_scaled_positions(wrap=True)
        sites: list[Site] = []
        for idx, (sym, f) in enumerate(zip(atoms.get_chemical_symbols(), frac)):
            is_mag = (sym in magnetic_species) if magnetic_species is not None else (sym in _DEFAULT_MAGNETIC_SPECIES)
            spin_val = _DEFAULT_MAGNETIC_SPECIES.get(sym, (0.5, None))[0] if is_mag else 0.0
            sites.append(Site(species=sym, frac_coords=f, spin=spin_val, magnetic=is_mag, label=f"{sym}{idx+1}"))
        return cls(lattice=np.asarray(atoms.cell[:]), sites=sites, name="ASE_Structure")

    def to_pymatgen(self) -> Any:
        try:
            from pymatgen.core import Structure
        except ImportError as exc:
            raise ImportError("Install optional dependency `pymatgen` (`pip install nickelsim[structure]`).") from exc
        return Structure(self.lattice, [s.species for s in self.sites], self.frac_coords)

    @classmethod
    def from_pymatgen(cls, structure: Any, magnetic_species: Sequence[str] | None = None) -> Material:
        sites: list[Site] = []
        for idx, site in enumerate(structure.sites):
            sym = str(site.specie.symbol)
            is_mag = (sym in magnetic_species) if magnetic_species is not None else (sym in _DEFAULT_MAGNETIC_SPECIES)
            spin_val = _DEFAULT_MAGNETIC_SPECIES.get(sym, (0.5, None))[0] if is_mag else 0.0
            sites.append(Site(species=sym, frac_coords=site.frac_coords, spin=spin_val, magnetic=is_mag, label=f"{sym}{idx+1}"))
        return cls(lattice=np.asarray(structure.lattice.matrix), sites=sites, name=structure.formula)

    def get_spacegroup(self, symprec: float = 1e-4) -> str:
        try:
            import spglib
        except ImportError as exc:
            raise ImportError("Install optional dependency `spglib` (`pip install nickelsim[structure]`).") from exc
        numbers = [sum(ord(c) for c in s.species) for s in self.sites]
        return str(spglib.get_spacegroup((self.lattice, self.frac_coords, numbers), symprec=symprec))


Crystal = Material
