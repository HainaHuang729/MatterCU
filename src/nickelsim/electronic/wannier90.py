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
