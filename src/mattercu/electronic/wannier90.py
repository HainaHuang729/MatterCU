"""Wannier90 tight-binding Hamiltonian (`*_hr.dat`) parser, writer, and Bloch evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class Wannier90Hamiltonian:
    """Real-space tight-binding Hamiltonian loaded from a Wannier90 `*_hr.dat` file.

    Energies are in eV; `h_r` stores raw H(R) matrices of shape `(Nr, Nw, Nw)`,
    and `degeneracies` stores the Wigner-Seitz multiplicity `g(R)` of each R vector.
    """

    num_wann: int
    r_vectors: np.ndarray            # (Nr, 3) int
    degeneracies: np.ndarray         # (Nr,) int
    h_r: np.ndarray                  # (Nr, Nw, Nw) complex128 [eV]
    orbital_labels: tuple[str, ...] | None = None
    header: str = "Wannier90 tight-binding Hamiltonian"

    def __post_init__(self) -> None:
        self.r_vectors = np.asarray(self.r_vectors, dtype=int)
        self.degeneracies = np.asarray(self.degeneracies, dtype=int)
        self.h_r = np.asarray(self.h_r, dtype=np.complex128)
        nr = self.r_vectors.shape[0]
        if self.r_vectors.shape != (nr, 3):
            raise ValueError(f"r_vectors must have shape ({nr}, 3), got {self.r_vectors.shape}")
        if self.degeneracies.shape != (nr,):
            raise ValueError(f"degeneracies must have shape ({nr},), got {self.degeneracies.shape}")
        if self.h_r.shape != (nr, self.num_wann, self.num_wann):
            raise ValueError(
                f"h_r must have shape ({nr}, {self.num_wann}, {self.num_wann}), got {self.h_r.shape}"
            )
        if self.orbital_labels is not None:
            self.orbital_labels = tuple(self.orbital_labels)
            if len(self.orbital_labels) != self.num_wann:
                raise ValueError(
                    f"orbital_labels length {len(self.orbital_labels)} != num_wann {self.num_wann}"
                )

    def _find_r_index(self, dR: Sequence[int]) -> int:
        target = np.asarray(dR, dtype=int)
        matches = np.where(np.all(self.r_vectors == target[None, :], axis=1))[0]
        if len(matches) == 0:
            raise KeyError(f"Lattice vector R={tuple(int(x) for x in target)} not present in Wannier90 hr.")
        return int(matches[0])

    def hopping(self, dR: Sequence[int]) -> np.ndarray:
        """Return degeneracy-weighted hopping matrix H(dR) / g(dR) in eV."""
        idx = self._find_r_index(dR)
        return self.h_r[idx] / float(self.degeneracies[idx])

    def onsite_matrix(self) -> np.ndarray:
        """Return Hermitian R=(0, 0, 0) on-site Hamiltonian block in eV."""
        h0 = self.hopping((0, 0, 0))
        return 0.5 * (h0 + h0.conj().T)

    def check_hermiticity(self) -> float:
        """Return the largest elementwise residual H(R)/g(R) - H(-R)†/g(-R), counting absent hoppings as zero."""
        r_map = {tuple(int(x) for x in r): i for i, r in enumerate(self.r_vectors)}
        max_err = 0.0
        for idx, r_vec in enumerate(self.r_vectors):
            key = (int(r_vec[0]), int(r_vec[1]), int(r_vec[2]))
            neg_key = (-key[0], -key[1], -key[2])
            h_fwd = self.h_r[idx] / float(self.degeneracies[idx])
            neg_idx = r_map.get(neg_key)
            if neg_idx is not None:
                h_fwd = h_fwd - self.h_r[neg_idx].conj().T / float(self.degeneracies[neg_idx])
            max_err = max(max_err, float(np.max(np.abs(h_fwd))))
        return float(max_err)

    def transform_basis(
        self,
        unitary: np.ndarray,
        *,
        new_orbital_labels: Sequence[str] | None = None,
    ) -> Wannier90Hamiltonian:
        """Apply a complex orbital-basis unitary gauge transformation H'(R) = U^dag H(R) U."""
        u = np.asarray(unitary, dtype=np.complex128)
        if u.shape != (self.num_wann, self.num_wann):
            raise ValueError(
                f"Expected unitary of shape ({self.num_wann}, {self.num_wann}), got {u.shape}."
            )
        unit_err = float(np.max(np.abs(u.conj().T @ u - np.eye(self.num_wann))))
        if unit_err > 1e-8:
            raise ValueError(f"Basis transform matrix is not unitary (max error {unit_err:.3e}).")
        h_rot = np.einsum("ia,rij,jb->rab", u.conj(), self.h_r, u)
        return Wannier90Hamiltonian(
            num_wann=self.num_wann,
            r_vectors=self.r_vectors.copy(),
            degeneracies=self.degeneracies.copy(),
            h_r=h_rot,
            orbital_labels=tuple(new_orbital_labels) if new_orbital_labels is not None else self.orbital_labels,
            header=f"{self.header} [basis_rotated]",
        )

    def bloch_hamiltonian(self, k_rlu: np.ndarray) -> np.ndarray:
        """Compute Bloch Hamiltonian H(k) = sum_R (H(R)/g(R)) exp(i * 2*pi * k . R) in eV."""
        k_arr = np.asarray(k_rlu, dtype=np.float64)
        single = k_arr.ndim == 1
        if single:
            k_arr = k_arr[None, :]
        weights = self.h_r / self.degeneracies[:, None, None].astype(np.float64)
        phases = np.exp(1j * 2.0 * np.pi * (k_arr @ self.r_vectors.T))  # (Nk, Nr)
        hk = np.einsum("kr,rij->kij", phases, weights)
        hk = 0.5 * (hk + np.swapaxes(hk.conj(), -1, -2))
        return hk[0] if single else hk

    def band_energies(self, k_rlu: np.ndarray) -> np.ndarray:
        """Compute sorted eigenvalues of H(k) in eV."""
        hk = self.bloch_hamiltonian(k_rlu)
        return np.linalg.eigvalsh(hk)

    def dos(
        self,
        energies_ev: np.ndarray,
        kgrid: tuple[int, int, int] = (12, 12, 4),
        sigma_ev: float = 0.05,
    ) -> dict[str, np.ndarray]:
        """Compute Gaussian-broadened total DOS and orbital-projected PDOS on a uniform k-grid.

        Normalized such that trapz(dos_total, energies_ev) == num_wann (in infinite grid/range limit).
        """
        e_grid = np.asarray(energies_ev, dtype=np.float64)
        nx, ny, nz = (int(kgrid[0]), int(kgrid[1]), int(kgrid[2]))
        kx = np.arange(nx, dtype=np.float64) / nx
        ky = np.arange(ny, dtype=np.float64) / ny
        kz = np.arange(nz, dtype=np.float64) / nz
        gx, gy, gz = np.meshgrid(kx, ky, kz, indexing="ij")
        k_rlu = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        hk = self.bloch_hamiltonian(k_rlu)  # (Nk, Nw, Nw)
        evals, evecs = np.linalg.eigh(hk)    # evals: (Nk, Nw), evecs: (Nk, Nw, Nw)
        weights = np.abs(evecs) ** 2         # (Nk, orb_m, band_n)

        nk = k_rlu.shape[0]
        sig = float(sigma_ev)
        if sig <= 0.0:
            raise ValueError("sigma_ev must be positive.")
        diff = e_grid[None, None, :] - evals[:, :, None]  # (Nk, Nw, Ne)
        gauss = np.exp(-0.5 * (diff / sig) ** 2) / (sig * np.sqrt(2.0 * np.pi))

        dos_total = np.sum(gauss, axis=(0, 1)) / float(nk)
        pdos = np.einsum("kmn,kne->me", weights, gauss) / float(nk)
        return {
            "energies_ev": e_grid,
            "dos_total": dos_total,
            "pdos": pdos,
        }


def parse_wannier90_hr(
    path: str | Path,
    orbital_labels: Sequence[str] | None = None,
) -> Wannier90Hamiltonian:
    """Parse a Wannier90 `*_hr.dat` real-space Hamiltonian file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Invalid Wannier90 hr.dat file: {path}")

    header = lines[0].strip()
    # Allow optional `# orbitals: ...` metadata comment in header
    inferred_labels = orbital_labels
    if inferred_labels is None and "orbitals:" in header:
        part = header.split("orbitals:", 1)[1].split("|")[0].strip()
        inferred_labels = [x.strip() for x in part.split(",") if x.strip()]

    num_wann = int(lines[1].strip().split()[0])
    nrpts = int(lines[2].strip().split()[0])

    degen: list[int] = []
    idx = 3
    while len(degen) < nrpts and idx < len(lines):
        tokens = lines[idx].strip().split()
        degen.extend(int(t) for t in tokens)
        idx += 1
    if len(degen) != nrpts:
        raise ValueError(f"Expected {nrpts} degeneracy weights in {path}, found {len(degen)}.")

    r_vecs: list[tuple[int, int, int]] = []
    r_map: dict[tuple[int, int, int], int] = {}
    h_r = np.zeros((nrpts, num_wann, num_wann), dtype=np.complex128)

    for line in lines[idx:]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 7:
            continue
        rx, ry, rz = int(parts[0]), int(parts[1]), int(parts[2])
        m = int(parts[3]) - 1
        n = int(parts[4]) - 1
        val = float(parts[5]) + 1j * float(parts[6])
        key = (rx, ry, rz)
        if key not in r_map:
            r_map[key] = len(r_vecs)
            r_vecs.append(key)
        r_idx = r_map[key]
        h_r[r_idx, m, n] = val

    if len(r_vecs) != nrpts:
        raise ValueError(f"Expected {nrpts} distinct R vectors in {path}, parsed {len(r_vecs)}.")

    return Wannier90Hamiltonian(
        num_wann=num_wann,
        r_vectors=np.array(r_vecs, dtype=int),
        degeneracies=np.array(degen, dtype=int),
        h_r=h_r,
        orbital_labels=tuple(inferred_labels) if inferred_labels else None,
        header=header,
    )


def write_wannier90_hr(path: str | Path, hr: Wannier90Hamiltonian) -> None:
    """Write a `Wannier90Hamiltonian` to standard `*_hr.dat` format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = hr.header
    if hr.orbital_labels is not None and "orbitals:" not in header:
        header = f"{header} | orbitals: {','.join(hr.orbital_labels)}"

    lines = [header, f"{hr.num_wann:12d}", f"{len(hr.degeneracies):12d}"]
    # 15 integers per line for degeneracies
    deg_list = [int(x) for x in hr.degeneracies]
    for start in range(0, len(deg_list), 15):
        lines.append("".join(f"{val:5d}" for val in deg_list[start : start + 15]))

    for r_idx, (rx, ry, rz) in enumerate(hr.r_vectors):
        for n in range(hr.num_wann):
            for m in range(hr.num_wann):
                val = hr.h_r[r_idx, m, n]
                lines.append(
                    f"{int(rx):5d}{int(ry):5d}{int(rz):5d}{m + 1:5d}{n + 1:5d}"
                    f"{float(np.real(val)):14.8f}{float(np.imag(val)):14.8f}"
                )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_wannier90_win(
    material: object,
    seedname: str,
    num_wann: int,
    num_bands: int,
    projections: Sequence[str],
    mp_grid: tuple[int, int, int] = (8, 8, 4),
    dis_win_min: float | None = None,
    dis_win_max: float | None = None,
    dis_froz_min: float | None = None,
    dis_froz_max: float | None = None,
    spinors: bool = False,
    write_hr: bool = True,
    write_xyz: bool = True,
    exclude_bands: str | None = None,
    num_iter: int = 500,
    dis_num_iter: int = 1000,
) -> str:
    """Generate a Wannier90 `<seedname>.win` input file from `Material`."""
    nx, ny, nz = (int(mp_grid[0]), int(mp_grid[1]), int(mp_grid[2]))
    lines = [
        f"# Generated by NickelSim for {seedname}",
        f"num_wann = {int(num_wann)}",
        f"num_bands = {int(num_bands)}",
        f"spinors = {'.true.' if spinors else '.false.'}",
        f"write_hr = {'.true.' if write_hr else '.false.'}",
        f"write_xyz = {'.true.' if write_xyz else '.false.'}",
        f"num_iter = {int(num_iter)}",
        f"dis_num_iter = {int(dis_num_iter)}",
    ]
    if exclude_bands:
        lines.append(f"exclude_bands = {exclude_bands}")
    if dis_win_min is not None:
        lines.append(f"dis_win_min = {float(dis_win_min):.4f}")
    if dis_win_max is not None:
        lines.append(f"dis_win_max = {float(dis_win_max):.4f}")
    if dis_froz_min is not None:
        lines.append(f"dis_froz_min = {float(dis_froz_min):.4f}")
    if dis_froz_max is not None:
        lines.append(f"dis_froz_max = {float(dis_froz_max):.4f}")

    lines.append("")
    lines.append("begin unit_cell_cart")
    lines.append("ang")
    for row in getattr(material, "lattice"):
        lines.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
    lines.append("end unit_cell_cart")
    lines.append("")

    lines.append("begin atoms_frac")
    for site in getattr(material, "sites"):
        fx, fy, fz = site.frac_coords
        lines.append(f"  {site.species:<4s} {fx:14.10f} {fy:14.10f} {fz:14.10f}")
    lines.append("end atoms_frac")
    lines.append("")

    lines.append("begin projections")
    for proj in projections:
        lines.append(f"  {proj}")
    lines.append("end projections")
    lines.append("")

    lines.append(f"mp_grid = {nx} {ny} {nz}")
    lines.append("begin kpoints")
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                lines.append(f"  {ix / nx:12.8f} {iy / ny:12.8f} {iz / nz:12.8f}")
    lines.append("end kpoints")
    return "\n".join(lines) + "\n"
