"""Module C: Extensible Spin Hamiltonian Engine.

Convention:
    H = 0.5 * sum_{i,j}^{directed} S_i^T J_{ij} S_j + sum_i S_i^T A_i S_i - sum_i h_i . S_i
where J > 0 is antiferromagnetic, J < 0 is ferromagnetic, and h_i = g_i * mu_B * B_ext [meV].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from mattercu.constants import MU_B_MEV_PER_T, validate_data_category
from mattercu.structure.crystal import Material
from mattercu.structure.presets import (
    bilayer_square_lattice,
    chain_1d,
    la2cuo4,
    la3ni2o7,
    simple_cubic_3d,
    square_lattice_2d,
    trilayer_square_lattice,
)


def dm_matrix(dm_vector: Sequence[float]) -> np.ndarray:
    """Return 3x3 antisymmetric matrix M such that S_i^T M S_j = D . (S_i x S_j)."""
    dx, dy, dz = [float(x) for x in dm_vector]
    return np.array(
        [
            [0.0, dz, -dy],
            [-dz, 0.0, dx],
            [dy, -dx, 0.0],
        ],
        dtype=np.float64,
    )


def build_exchange_matrix(
    J: float | Sequence[float] | np.ndarray = 0.0,
    xxz_delta: float = 1.0,
    dm_vector: Sequence[float] | None = None,
) -> np.ndarray:
    """Construct a 3x3 exchange matrix from isotropic/XXZ/tensor J and optional DM vector."""
    arr = np.asarray(J, dtype=np.float64)
    if arr.ndim == 0:
        j_val = float(arr)
        mat = np.diag([j_val, j_val, j_val * float(xxz_delta)])
    elif arr.shape == (3,):
        mat = np.diag(arr)
    elif arr.shape == (3, 3):
        mat = arr.copy()
    else:
        raise ValueError(f"Exchange J must be scalar, (3,), or (3, 3), got {arr.shape}")

    if dm_vector is not None:
        mat = mat + dm_matrix(dm_vector)
    return mat


@dataclass(frozen=True)
class ExchangeBond:
    """Undirected exchange bond (sub_a, sub_b, dR) with 3x3 exchange matrix J_{ab}."""

    sub_a: int
    sub_b: int
    dR: tuple[int, int, int]
    matrix: np.ndarray
    label: str = ""

    def __post_init__(self) -> None:
        mat = np.asarray(self.matrix, dtype=np.float64)
        if mat.shape != (3, 3):
            raise ValueError(f"Exchange matrix must be 3x3, got {mat.shape}")
        object.__setattr__(self, "matrix", mat)
        object.__setattr__(self, "dR", (int(self.dR[0]), int(self.dR[1]), int(self.dR[2])))


CellSite = tuple[int, tuple[int, int, int]]


@dataclass(frozen=True)
class RingExchange:
    """One oriented cycle per unit cell, with energy K(P_1234 + P_4321) in meV.

    Sites are (sublattice, cell offset) in cyclic order. An integer denotes
    a sublattice in the reference cell.
    """

    sites: tuple[CellSite, ...]
    k_mev: float

    def __post_init__(self):
        normalized = []
        for site in self.sites:
            sub, offset = (site, (0, 0, 0)) if isinstance(site, (int, np.integer)) else site
            if len(offset) != 3 or tuple(offset) != tuple(map(int, offset)) or sub != int(sub):
                raise ValueError("A plaquette site needs an integer sublattice and integer cell offset")
            normalized.append((int(sub), tuple(map(int, offset))))
        if len(normalized) != 4 or len(set(normalized)) != 4 or not np.isfinite(self.k_mev):
            raise ValueError("A ring requires four distinct sites and a finite exchange")
        object.__setattr__(self, "sites", tuple(normalized))

    @staticmethod
    def permutation_indices(dimensions, sites):
        """Map each product-basis ket to its forward cyclic permutation."""
        if len(set(sites)) != 4 or len({dimensions[i] for i in sites}) != 1:
            raise ValueError("Periodic ring must contain four distinct sites of equal spin")
        sites = tuple(sites)
        digits = np.array(np.unravel_index(np.arange(np.prod(dimensions)), dimensions))
        digits[list(sites)] = digits[list(sites[-1:] + sites[:-1])]
        return np.ravel_multi_index(digits, dimensions)

    def bond_products(self):
        """Spin-1/2 identity: 1/4 + sum of six B + 4 sum sign * B_ab B_cd."""
        a, b, c, d = self.sites
        return ((1, (a, b), (c, d)), (1, (a, d), (b, c)), (-1, (a, c), (b, d)))


class SpinHamiltonian:
    """Vectorized periodic spin Hamiltonian over `material.magnetic_sites`."""

    def __init__(
        self,
        material: Material,
        bonds: Sequence[ExchangeBond] = (),
        anisotropy: np.ndarray | None = None,
        magnetic_field: Sequence[float] = (0.0, 0.0, 0.0),
        data_category: str | None = None,
        reference: str | None = None,
        model_notes: str = "",
        ring_exchanges: Sequence[RingExchange] = (),
    ) -> None:
        self.material = material
        self.mag_sites = material.magnetic_sites
        self.n_sub = len(self.mag_sites)
        if self.n_sub == 0:
            raise ValueError("Material contains no magnetic sites.")

        self.spins_mag = np.array([s.spin for s in self.mag_sites], dtype=np.float64)
        self.g_factors = np.array([s.g_factor for s in self.mag_sites], dtype=np.float64)
        self.bonds: list[ExchangeBond] = list(bonds)

        if anisotropy is None:
            self.anisotropy = np.zeros((self.n_sub, 3, 3), dtype=np.float64)
        else:
            A = np.asarray(anisotropy, dtype=np.float64)
            if A.shape == (3, 3):
                A = np.broadcast_to(A, (self.n_sub, 3, 3)).copy()
            elif A.shape != (self.n_sub, 3, 3):
                raise ValueError(f"anisotropy must have shape (3, 3) or ({self.n_sub}, 3, 3), got {A.shape}")
            # Symmetrize single-ion anisotropy tensor
            self.anisotropy = 0.5 * (A + np.swapaxes(A, -1, -2))

        self.magnetic_field = np.asarray(magnetic_field, dtype=np.float64)
        if self.magnetic_field.shape != (3,):
            raise ValueError(f"magnetic_field must have shape (3,), got {self.magnetic_field.shape}")
        # h_i = g_i * mu_B * B_ext [meV], shape (N_sub, 3)
        self.zeeman_mev = self.g_factors[:, None] * MU_B_MEV_PER_T * self.magnetic_field[None, :]

        cat = data_category or material.metadata.get("data_category", "synthetic")
        validate_data_category(cat)
        self.metadata: dict[str, Any] = {
            "data_category": cat,
            "reference": reference or material.metadata.get("reference", ""),
            "model_regime": "classical_or_semiclassical_spin",
            "notes": model_notes,
        }

        self.ring_exchanges = tuple(ring_exchanges)
        for ring in self.ring_exchanges:
            if any(not 0 <= sub < self.n_sub for sub, _ in ring.sites):
                raise ValueError("Ring sublattice outside the magnetic cell")
            if len({self.spins_mag[sub] for sub, _ in ring.sites}) != 1:
                raise ValueError("Permutation exchange needs equal local spin dimensions")

        # Expand undirected bonds into directed tensors grouped by shift dR
        self._directed_bonds: list[ExchangeBond] = []
        self._shift_tensors: dict[tuple[int, int, int], np.ndarray] = {}
        self._rebuild_directed_cache()

    def _rebuild_directed_cache(self) -> None:
        self._directed_bonds.clear()
        self._shift_tensors.clear()
        for b in self.bonds:
            if not (0 <= b.sub_a < self.n_sub and 0 <= b.sub_b < self.n_sub):
                raise IndexError(f"Bond sublattice index out of range [0, {self.n_sub}): {b}")
            fwd = ExchangeBond(b.sub_a, b.sub_b, b.dR, b.matrix, b.label)
            rev_dR = (-b.dR[0], -b.dR[1], -b.dR[2])
            rev = ExchangeBond(b.sub_b, b.sub_a, rev_dR, b.matrix.T, b.label)
            for db in (fwd, rev):
                self._directed_bonds.append(db)
                if db.dR not in self._shift_tensors:
                    self._shift_tensors[db.dR] = np.zeros((self.n_sub, self.n_sub, 3, 3), dtype=np.float64)
                self._shift_tensors[db.dR][db.sub_a, db.sub_b] += db.matrix

    @property
    def directed_bonds(self) -> list[ExchangeBond]:
        return list(self._directed_bonds)

    @property
    def shift_tensors(self) -> dict[tuple[int, int, int], np.ndarray]:
        return self._shift_tensors

    @classmethod
    def from_parameters(
        cls,
        material: Material,
        exchange_parameters: dict[str, Any] | Sequence[dict[str, Any]],
        anisotropy: np.ndarray | dict[str, float] | None = None,
        magnetic_field: Sequence[float] = (0.0, 0.0, 0.0),
        data_category: str | None = None,
        reference: str | None = None,
        model_notes: str = "",
        ring_exchanges: Sequence[RingExchange] = (),
    ) -> SpinHamiltonian:
        """Build SpinHamiltonian from high-level exchange specification.

        Supported `exchange_parameters` forms:
        1. Dict with named layered couplings: `J_parallel` (or `J1`), optional `J_perp`,
           optional `J2/J3`, optional `xxz_delta`, optional `dm_vector`, optional `r_max`.
           Automatically separates in-plane bonds (`|dz| < 0.8 A`) from interlayer
           apical bonds (`|dz| >= 0.8 A`) within the nearest-neighbor distance shell.
        2. Dict with `"shells"`: list of `{r_min, r_max, J, xxz_delta?, dm_vector?, label?}`.
        3. List of explicit bond dicts: `{sub_a, sub_b, dR, J, xxz_delta?, dm_vector?, label?}`.
        """
        bonds: list[ExchangeBond] = []

        if isinstance(exchange_parameters, Sequence) and not isinstance(exchange_parameters, (str, bytes)):
            for item in exchange_parameters:
                mat = build_exchange_matrix(
                    item["J"],
                    xxz_delta=item.get("xxz_delta", 1.0),
                    dm_vector=item.get("dm_vector"),
                )
                bonds.append(
                    ExchangeBond(
                        sub_a=int(item["sub_a"]),
                        sub_b=int(item["sub_b"]),
                        dR=tuple(item["dR"]),
                        matrix=mat,
                        label=item.get("label", ""),
                    )
                )
        elif isinstance(exchange_parameters, dict):
            if "shells" in exchange_parameters:
                for sh in exchange_parameters["shells"]:
                    mat = build_exchange_matrix(
                        sh["J"],
                        xxz_delta=sh.get("xxz_delta", 1.0),
                        dm_vector=sh.get("dm_vector"),
                    )
                    nbrs = material.find_neighbors(
                        float(sh["r_min"]),
                        float(sh["r_max"]),
                        magnetic_only=True,
                        unique_undirected=True,
                    )
                    for nb in nbrs:
                        bonds.append(ExchangeBond(nb.sub_a, nb.sub_b, nb.dR, mat, sh.get("label", "")))
            elif "bonds" in exchange_parameters:
                return cls.from_parameters(
                    material,
                    exchange_parameters["bonds"],
                    anisotropy=anisotropy,
                    magnetic_field=magnetic_field,
                    data_category=data_category,
                    reference=reference,
                    model_notes=model_notes,
                    ring_exchanges=ring_exchanges,
                )
            else:
                # Layered vs isotropic 3D parameter dictionary
                has_layered_keys = ("J_parallel" in exchange_parameters) or ("J_perp" in exchange_parameters)
                j_par = exchange_parameters.get("J_parallel", exchange_parameters.get("J1"))
                j_perp = exchange_parameters.get("J_perp", 0.0)
                j2 = exchange_parameters.get("J2", 0.0)
                j3 = exchange_parameters.get("J3", 0.0)
                xxz_delta = float(exchange_parameters.get("xxz_delta", 1.0))
                dm_vec = exchange_parameters.get("dm_vector")

                # Determine NN distance automatically
                r_max_search = float(exchange_parameters.get("r_max", 6.5))
                nbrs = material.find_neighbors(0.5, r_max_search, magnetic_only=True, unique_undirected=True)
                if not nbrs:
                    raise ValueError(f"No magnetic neighbors found within {r_max_search} A.")

                if not has_layered_keys:
                    # Pure 3D isotropic shell assignment for J1 / J2
                    d1 = min(nb.distance for nb in nbrs)
                    if j_par is not None:
                        mat_j1 = build_exchange_matrix(j_par, xxz_delta=xxz_delta, dm_vector=dm_vec)
                        for nb in nbrs:
                            if abs(nb.distance - d1) <= 0.15:
                                bonds.append(ExchangeBond(nb.sub_a, nb.sub_b, nb.dR, mat_j1, "J1"))
                    shell_neighbors = nbrs
                    nearest = d1
                else:
                    in_plane = [nb for nb in nbrs if abs(nb.displacement_cart[2]) < 0.8]
                    out_plane = [nb for nb in nbrs if abs(nb.displacement_cart[2]) >= 0.8]

                    if j_par is not None and in_plane:
                        d1_par = min(nb.distance for nb in in_plane)
                        mat_par = build_exchange_matrix(j_par, xxz_delta=xxz_delta, dm_vector=dm_vec)
                        for nb in in_plane:
                            if abs(nb.distance - d1_par) <= 0.15:
                                bonds.append(ExchangeBond(nb.sub_a, nb.sub_b, nb.dR, mat_par, "J_parallel"))

                    shell_neighbors = in_plane
                    nearest = min((nb.distance for nb in in_plane), default=0.)

                # Assign J2 and J3 by shell index even when the intervening J2 is zero.
                if (j2 or j3) and (not has_layered_keys or (j_par is not None and in_plane)):
                    if j3 and "r_max" not in exchange_parameters:
                        wider = material.find_neighbors(0.5, max(r_max_search, 2*nearest + 0.15),
                                                        magnetic_only=True, unique_undirected=True)
                        shell_neighbors = ([nb for nb in wider if abs(nb.displacement_cart[2]) < 0.8]
                                           if has_layered_keys else wider)
                    for idx, value in enumerate((j2, j3), start=2):
                        remaining = [nb for nb in shell_neighbors if nb.distance > nearest + 0.15]
                        if not remaining:
                            if j3:
                                raise ValueError("Insufficient neighbor shell coverage for J3; increase r_max")
                            break
                        nearest = min(nb.distance for nb in remaining)
                        if value:
                            matrix = build_exchange_matrix(value, xxz_delta=xxz_delta)
                            for nb in remaining:
                                if abs(nb.distance - nearest) <= 0.15:
                                    bonds.append(ExchangeBond(nb.sub_a, nb.sub_b, nb.dR, matrix, f"J{idx}"))

                if has_layered_keys and j_perp != 0.0 and out_plane:
                    d1_perp = min(nb.distance for nb in out_plane)
                    mat_perp = build_exchange_matrix(j_perp, xxz_delta=xxz_delta)
                    for nb in out_plane:
                        if abs(nb.distance - d1_perp) <= 0.25:
                            bonds.append(ExchangeBond(nb.sub_a, nb.sub_b, nb.dR, mat_perp, "J_perp"))
        else:
            raise TypeError("exchange_parameters must be a dict or list of bond dicts.")

        aniso_arr: np.ndarray | None = None
        if isinstance(anisotropy, dict):
            kz = float(anisotropy.get("Kz", anisotropy.get("easy_axis_z", 0.0)))
            kx = float(anisotropy.get("Kx", 0.0))
            ky = float(anisotropy.get("Ky", 0.0))
            aniso_arr = np.diag([kx, ky, kz])
        elif anisotropy is not None:
            aniso_arr = np.asarray(anisotropy, dtype=np.float64)

        return cls(
            material=material,
            bonds=bonds,
            anisotropy=aniso_arr,
            magnetic_field=magnetic_field,
            data_category=data_category,
            reference=reference,
            model_notes=model_notes,
            ring_exchanges=ring_exchanges,
        )

    # ------------------------------------------------------------------
    # Convenience analytical & real-material model factories
    # ------------------------------------------------------------------
    @classmethod
    def heisenberg_chain(cls, J: float = -10.0, spin: float = 1.0, Kz: float = 0.0) -> SpinHamiltonian:
        mat = chain_1d(spin=spin)
        aniso = np.diag([0.0, 0.0, Kz]) if Kz != 0.0 else None
        return cls.from_parameters(
            mat,
            {"J1": J, "r_max": 4.5},
            anisotropy=aniso,
            data_category="analytical_benchmark",
            reference="1D Heisenberg chain exact LSWT benchmark",
        )

    @classmethod
    def from_square_planes(cls, material, j1_mev, j2_mev=0., j3_mev=0., *, interlayer_bonds=()):
        """Fold explicit axial and diagonal in-plane exchange from the supplied structural cell."""
        bonds = list(interlayer_bonds)
        for label, strength, offsets in (("J1", j1_mev, ((1, 0, 0), (0, 1, 0))),
                                         ("J2", j2_mev, ((1, 1, 0), (1, -1, 0))),
                                         ("J3", j3_mev, ((2, 0, 0), (0, 2, 0)))):
            if strength:
                bonds.extend(ExchangeBond(i, i, dr, strength*np.eye(3), label)
                             for i in range(material.n_magnetic) for dr in offsets)
        return cls(material, bonds).to_magnetic_supercell([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])

    @classmethod
    def heisenberg_square(
        cls,
        J1: float = 100.0,
        J2: float = 0.0,
        spin: float = 0.5,
        Kz: float = 0.0,
        xxz_delta: float = 1.0,
        magnetic_cell: str = "sqrt2",
        J3: float = 0.0,
        ring_exchanges: Sequence[RingExchange] = (),
    ) -> SpinHamiltonian:
        mat = square_lattice_2d(spin=spin, magnetic_cell=magnetic_cell)
        aniso = np.diag([0.0, 0.0, Kz]) if Kz != 0.0 else None
        return cls.from_parameters(
            mat,
            {"J1": J1, "J2": J2, "J3": J3, "xxz_delta": xxz_delta, "r_max": 8.0 if J3 else 5.8},
            ring_exchanges=ring_exchanges,
            anisotropy=aniso,
            data_category="analytical_benchmark",
            reference="2D square-lattice Heisenberg AFM analytical benchmark",
        )

    @classmethod
    def bilayer_heisenberg(
        cls,
        J_parallel: float = 5.0,
        J_perp: float = 60.0,
        J2_parallel: float = 0.0,
        spin: float = 0.5,
        Kz: float = 0.0,
        magnetic_cell: str = "sqrt2",
        d_perp: float = 3.87,
    ) -> SpinHamiltonian:
        mat = bilayer_square_lattice(d_perp=d_perp, spin=spin, magnetic_cell=magnetic_cell)
        aniso = np.diag([0.0, 0.0, Kz]) if Kz != 0.0 else None
        return cls.from_parameters(
            mat,
            {"J_parallel": J_parallel, "J_perp": J_perp, "J2": J2_parallel, "r_max": 6.0},
            anisotropy=aniso,
            data_category="analytical_benchmark",
            reference="Bilayer square-lattice Heisenberg AFM analytical benchmark",
        )

    @classmethod
    def trilayer_heisenberg(
        cls,
        J_parallel: float = 5.0,
        J_perp: float = 50.0,
        spin: float = 0.5,
        Kz: float = 0.0,
        magnetic_cell: str = "sqrt2",
        d_perp: float = 3.87,
    ) -> SpinHamiltonian:
        mat = trilayer_square_lattice(d_perp=d_perp, spin=spin, magnetic_cell=magnetic_cell)
        aniso = np.diag([0.0, 0.0, Kz]) if Kz != 0.0 else None
        return cls.from_parameters(
            mat,
            {"J_parallel": J_parallel, "J_perp": J_perp, "r_max": 6.0},
            anisotropy=aniso,
            data_category="analytical_benchmark",
            reference="Trilayer square-lattice Heisenberg AFM analytical benchmark",
        )

    @classmethod
    def heisenberg_cubic(cls, J1: float = 1.0, spin: float = 1.0) -> SpinHamiltonian:
        mat = simple_cubic_3d(spin=spin)
        return cls.from_parameters(
            mat,
            {"J1": J1, "r_max": 4.5},
            data_category="analytical_benchmark",
            reference="3D simple cubic Heisenberg model (Chen, Ferrenberg & Landau, PRB 48, 3249 (1993))",
        )

    @classmethod
    def la2cuo4_coldea2001(cls, temperature_label: str = "10K") -> SpinHamiltonian:
        """La2CuO4 effective 2D spin-1/2 Heisenberg model from Coldea et al., PRL 86, 5377 (2001).

        Uses effective nearest-neighbor exchange J_eff incorporating quantum renormalization Z_c
        and ring-exchange bandwidth mapping for LSWT comparison against INS dispersion.
        """
        if temperature_label == "10K":
            j_nn, j_nnn = 146.3, 2.0  # Effective 10 K parameters (Coldea et al., PRL 86, 5377)
        elif temperature_label == "295K":
            j_nn, j_nnn = 138.3, 2.0
        else:
            raise ValueError("temperature_label must be '10K' or '295K'")
        mat = square_lattice_2d(a=3.803, c=13.153, spin=0.5, magnetic_cell="sqrt2", ion_type="Cu2+")
        ham = cls.from_parameters(
            mat,
            {"J1": j_nn, "J2": j_nnn, "r_max": 5.8},
            data_category="published_experiment",
            reference=f"Coldea et al., Phys. Rev. Lett. 86, 5377 (2001) [{temperature_label}]",
            model_notes=(
                "Effective bilinear spin-wave parameterization of INS dispersion; full four-spin ring "
                "exchange J_c is mapped onto effective J1/J2 in classical LSWT."
            ),
        )

        ham.metadata["effective_ring_fit"] = True
        return ham

    @classmethod
    def la3ni2o7_bilayer_model(
        cls,
        J_perp: float = 64.0,
        J_parallel: float = 3.5,
        J2_parallel: float = 0.0,
    ) -> SpinHamiltonian:
        """La3Ni2O7 strong-interlayer bilayer Heisenberg model (Chen et al., Nat. Commun. 15, 9597 (2024))."""
        mat = bilayer_square_lattice(a=3.833, d_perp=3.87, c=20.51, spin=0.5, magnetic_cell="sqrt2", ion_type="Ni2+")
        return cls.from_parameters(
            mat,
            {"J_parallel": J_parallel, "J_perp": J_perp, "J2": J2_parallel, "r_max": 6.0},
            data_category="published_experiment",
            reference="Chen et al., Nat. Commun. 15, 9597 (2024)",
            model_notes=(
                "Strong-J_perp bilayer Heisenberg effective model capturing high-energy optical/acoustic "
                "spin excitations; ideal Neel bilayer omits ambient-pressure stripe/SDW charge modulation."
            ),
        )

    # ------------------------------------------------------------------
    # Vectorized Field & Energy Evaluation on (Lx, Ly, Lz, N_sub, 3)
    # ------------------------------------------------------------------
    def _validate_spins_shape(self, spins: np.ndarray) -> np.ndarray:
        arr = np.asarray(spins, dtype=np.float64)
        if arr.ndim != 5 or arr.shape[-2:] != (self.n_sub, 3):
            raise ValueError(
                f"spins must have shape (Lx, Ly, Lz, {self.n_sub}, 3), got {arr.shape}"
            )
        return arr

    def exchange_field(self, spins: np.ndarray) -> np.ndarray:
        """Exchange-only effective field -sum_j J_{ij} S_j, shape (Lx, Ly, Lz, N_sub, 3)."""
        arr = self._validate_spins_shape(spins)
        field = np.zeros_like(arr)
        for (dx, dy, dz), j_tensor in self._shift_tensors.items():
            shifted = np.roll(arr, shift=(-dx, -dy, -dz), axis=(0, 1, 2))
            field -= np.einsum("abij,xyzbj->xyzai", j_tensor, shifted)
        return field

    def validate_ring_exchange(self, *, spin_wave=False):
        if self.ring_exchanges and self.metadata.get("effective_ring_fit"):
            raise ValueError("Explicit ring exchange double counts the Coldea effective bilinears")
        if spin_wave and any(self.spins_mag[sub] != 0.5 for ring in self.ring_exchanges for sub, _ in ring.sites):
            raise ValueError("The semiclassical permutation expansion requires spin 1/2")

    def harmonic_bonds(self, reference_spins):
        """Bilinear Hessian of the spin-1/2 ring polynomial about collinear order."""
        self.validate_ring_exchange(spin_wave=True)
        bonds = list(self.bonds)
        for ring in self.ring_exchanges:
            for sign, left, right in ring.bond_products():
                for (a, b), (c, d) in ((left, right), (right, left)):
                    weight = ring.k_mev * (1 + 4 * sign * (reference_spins[c[0]] @ reference_spins[d[0]]))
                    offset = tuple(np.subtract(b[1], a[1]))
                    bonds.append(ExchangeBond(a[0], b[0], offset, weight * np.eye(3), "ring_harmonic"))
        return bonds

    def _ring_energy_field(self, spins, field=None):
        self.validate_ring_exchange(spin_wave=True)
        energy = 0.
        for ring in self.ring_exchanges:
            vectors = {site: np.roll(spins[..., site[0], :], np.negative(site[1]), (0, 1, 2))
                       for site in ring.sites}
            energy += ring.k_mev * np.prod(spins.shape[:3]) / 4
            for sign, (a, b), (c, d) in ring.bond_products():
                left = np.sum(vectors[a] * vectors[b], axis=-1)
                right = np.sum(vectors[c] * vectors[d], axis=-1)
                energy += ring.k_mev * np.sum(left + right + 4 * sign * left * right)
                if field is not None:
                    for i, j, other in ((a, b, right), (b, a, right), (c, d, left), (d, c, left)):
                        grad = ring.k_mev * (1 + 4 * sign * other[..., None]) * vectors[j]
                        field[..., i[0], :] -= np.roll(grad, i[1], (0, 1, 2))
        return energy

    def effective_field(self, spins: np.ndarray) -> np.ndarray:
        """Total effective field B_eff = -dH/dS, shape (Lx, Ly, Lz, N_sub, 3), units [meV]."""
        arr = self._validate_spins_shape(spins)
        b_eff = self.exchange_field(arr)
        if np.any(self.anisotropy):
            b_eff -= 2.0 * np.einsum("aij,xyzaj->xyzai", self.anisotropy, arr)
        if np.any(self.zeeman_mev):
            b_eff += self.zeeman_mev[None, None, None, :, :]
        if self.ring_exchanges:
            self._ring_energy_field(arr, b_eff)
        return b_eff

    def energy(self, spins: np.ndarray) -> float:
        """Total Hamiltonian energy H in meV."""
        arr = self._validate_spins_shape(spins)
        b_exch = self.exchange_field(arr)
        # H_exch = -0.5 * sum_i S_i . B_exch_i
        e_exch = -0.5 * float(np.sum(arr * b_exch))
        e_aniso = 0.0
        if np.any(self.anisotropy):
            e_aniso = float(np.einsum("xyzai,aij,xyzaj->", arr, self.anisotropy, arr))
        e_zeeman = 0.0
        if np.any(self.zeeman_mev):
            e_zeeman = -float(np.einsum("ai,xyzai->", self.zeeman_mev, arr))
        return e_exch + e_aniso + e_zeeman + self._ring_energy_field(arr)

    def energy_per_spin(self, spins: np.ndarray) -> float:
        arr = self._validate_spins_shape(spins)
        n_total = int(arr.shape[0] * arr.shape[1] * arr.shape[2] * self.n_sub)
        return self.energy(arr) / n_total

    def fourier_exchange(self, q_rlu: np.ndarray, include_anisotropy: bool = True) -> np.ndarray:
        """Compute J_{mn}(q) = sum_{dR} J_{mn}(dR) exp(i * 2*pi * q . dR).

        Parameters
        ----------
        q_rlu:
            Wavevector(s) in reciprocal lattice units of `self.material`. Shape `(3,)` or `(Nq, 3)`.

        Returns
        -------
        np.ndarray of shape `(N_sub, N_sub, 3, 3)` if input is `(3,)`, else `(Nq, N_sub, N_sub, 3, 3)`.
        """
        q_arr = np.asarray(q_rlu, dtype=np.float64)
        single = q_arr.ndim == 1
        if single:
            q_arr = q_arr[None, :]
        nq = q_arr.shape[0]
        jq = np.zeros((nq, self.n_sub, self.n_sub, 3, 3), dtype=np.complex128)
        for dR, j_tensor in self._shift_tensors.items():
            phase = np.exp(1j * 2.0 * np.pi * (q_arr @ np.asarray(dR, dtype=np.float64)))
            jq += phase[:, None, None, None, None] * j_tensor[None, :, :, :, :]
        if include_anisotropy and np.any(self.anisotropy):
            idx = np.arange(self.n_sub)
            jq[:, idx, idx, :, :] += 2.0 * self.anisotropy[None, :, :, :]
        return jq[0] if single else jq

    def has_intra_sublattice_afm_inplane(self) -> bool:
        """Return True if an undirected AFM bond connects a sublattice to its own in-plane image."""
        for b in self.bonds:
            j_iso = float(np.trace(b.matrix)) / 3.0
            if b.sub_a == b.sub_b and j_iso > 0 and (b.dR[0] != 0 or b.dR[1] != 0):
                return True
        return False

    def to_magnetic_supercell(self, scaling: Sequence[int] | np.ndarray) -> SpinHamiltonian:
        """Transform this SpinHamiltonian onto a supercell of `self.material`."""
        sc_mat = self.material.make_supercell(scaling)
        P = np.asarray(scaling, dtype=int)
        if P.shape == (3,):
            P = np.diag(P)
        inv_P = np.linalg.inv(P)

        # Map each supercell magnetic site back to (shift_R_old, orig_sublattice)
        orig_fracs = self.material.magnetic_frac_coords()
        sc_fracs = sc_mat.magnetic_frac_coords()
        sc_cart = sc_fracs @ sc_mat.lattice

        # Identify integer shift R_old for each supercell magnetic site
        sc_map: dict[tuple[int, int, int, int], int] = {}
        sc_info: list[tuple[np.ndarray, int]] = []
        inv_orig_lat = np.linalg.inv(self.material.lattice)
        for idx, rc in enumerate(sc_cart):
            f_in_orig = rc @ inv_orig_lat
            # Match original sublattice
            matched_sub = -1
            matched_R = np.zeros(3, dtype=int)
            for s_idx, f0 in enumerate(orig_fracs):
                diff = f_in_orig - f0
                R_int = np.round(diff).astype(int)
                if np.linalg.norm(diff - R_int) < 1e-5:
                    matched_sub = s_idx
                    matched_R = R_int
                    break
            if matched_sub < 0:
                raise RuntimeError("Failed to map supercell site back to parent magnetic sublattice.")
            # Wrap R_old into supercell coordinates? Actually (f_in_orig) = R_old + f0
            sc_info.append((matched_R, matched_sub))
            sc_map[(matched_R[0], matched_R[1], matched_R[2], matched_sub)] = idx

        # Helper to fold arbitrary (R_old, orig_sub) into (sc_idx, dR_sc)
        def fold_site(R_old: np.ndarray, orig_sub: int) -> tuple[int, tuple[int, int, int]]:
            # R_old + f0 expressed in supercell fractional coords:
            f_sc = (R_old + orig_fracs[orig_sub]) @ inv_P
            dR_sc = np.floor(f_sc + 1e-9).astype(int)
            f_wrapped = f_sc - dR_sc
            # Find matching supercell sublattice
            dists = np.linalg.norm(((sc_fracs - f_wrapped[None, :] + 0.5) % 1.0) - 0.5, axis=1)
            sc_idx = int(np.argmin(dists))
            if dists[sc_idx] > 1e-4:
                raise RuntimeError(f"Could not fold site ({R_old}, {orig_sub}) into supercell.")
            # Re-compute exact integer dR_sc using exact fractional difference
            dR_exact = np.round(f_sc - sc_fracs[sc_idx]).astype(int)
            return sc_idx, (int(dR_exact[0]), int(dR_exact[1]), int(dR_exact[2]))

        new_bonds: list[ExchangeBond] = []
        seen_undir: set[tuple[int, int, int, int, int]] = set()
        for sc_a, (R_a, orig_a) in enumerate(sc_info):
            for b in self.directed_bonds:
                if b.sub_a != orig_a:
                    continue
                R_target = R_a + np.array(b.dR, dtype=int)
                sc_b, dR_sc = fold_site(R_target, b.sub_b)
                fwd = (sc_a, sc_b, dR_sc[0], dR_sc[1], dR_sc[2])
                rev = (sc_b, sc_a, -dR_sc[0], -dR_sc[1], -dR_sc[2])
                canon = min(fwd, rev)
                if canon in seen_undir:
                    continue
                seen_undir.add(canon)
                if canon == fwd:
                    new_bonds.append(ExchangeBond(sc_a, sc_b, dR_sc, b.matrix.copy(), b.label))
                else:
                    new_bonds.append(ExchangeBond(sc_b, sc_a, (-dR_sc[0], -dR_sc[1], -dR_sc[2]), b.matrix.T.copy(), b.label))

        new_aniso = np.zeros((sc_mat.n_magnetic, 3, 3), dtype=np.float64)
        for sc_a, (_, orig_a) in enumerate(sc_info):
            new_aniso[sc_a] = self.anisotropy[orig_a]

        rings = []
        for ring in self.ring_exchanges:
            anchor, shift = ring.sites[0]
            for origin, sub in sc_info:
                if sub == anchor:
                    sites = tuple(fold_site(origin - shift + np.array(offset), site) for site, offset in ring.sites)
                    rings.append(RingExchange(sites, ring.k_mev))

        out_ham = SpinHamiltonian(
            material=sc_mat,
            bonds=new_bonds,
            ring_exchanges=rings,
            anisotropy=new_aniso,
            magnetic_field=self.magnetic_field,
            data_category=self.metadata["data_category"],
            reference=self.metadata.get("reference", ""),
            model_notes=self.metadata.get("notes", ""),
        )
        for extra_key in ("parameter_source", "downfolding_diagnostics", "effective_ring_fit"):
            if extra_key in self.metadata:
                out_ham.metadata[extra_key] = self.metadata[extra_key]
        return out_ham
