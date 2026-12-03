"""Phonopy lattice dynamics, harmonic dynamical matrix, and stability diagnostics."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mattercu.electronic.qe import _ATOMIC_MASSES, generate_qe_scf_input
from mattercu.structure.crystal import Material, Site

THZ_TO_MEV: float = 4.135667696
EV_A2_AMU_TO_THZ: float = 15.633302
HAS_PHONOPY: bool = importlib.util.find_spec("phonopy") is not None


@dataclass
class PhononStabilityReport:
    """Dynamical stability assessment across a sampled Brillouin-zone path/mesh."""

    is_stable: bool
    min_frequency_thz: float
    min_frequency_mev: float
    n_imaginary_points: int
    imaginary_q_points: np.ndarray
    imaginary_tol_thz: float
    data_category: str = "dft_computed"
    reference: str = ""


@dataclass
class PhononBandResult:
    """Phonon dispersion bands (THz and meV) along reciprocal-space points."""

    q_points_rlu: np.ndarray       # (Nq, 3)
    distances: np.ndarray          # (Nq,)
    frequencies_thz: np.ndarray    # (Nq, 3*Nat) signed: negative indicates imaginary mode
    frequencies_mev: np.ndarray    # (Nq, 3*Nat)
    labels: list[tuple[int, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Unit eigenvectors of the mass-weighted dynamical matrix [q, branch, atom, xyz].
    eigenvectors: np.ndarray | None = None

    def stability_report(self, imaginary_tol_thz: float = 0.1) -> PhononStabilityReport:
        """Evaluate whether any mode exhibits significant imaginary frequency (< -tol)."""
        min_freq = float(np.min(self.frequencies_thz))
        imag_mask = np.any(self.frequencies_thz < -float(imaginary_tol_thz), axis=1)
        imag_q = self.q_points_rlu[imag_mask]
        return PhononStabilityReport(
            is_stable=bool(not np.any(imag_mask)),
            min_frequency_thz=min_freq,
            min_frequency_mev=min_freq * THZ_TO_MEV,
            n_imaginary_points=int(np.sum(imag_mask)),
            imaginary_q_points=imag_q,
            imaginary_tol_thz=float(imaginary_tol_thz),
            data_category=str(self.metadata.get("data_category", "dft_computed")),
            reference=str(self.metadata.get("reference", "")),
        )


def generate_phonopy_supercell_inputs(
    material: Material,
    supercell_matrix: Sequence[int] | np.ndarray = (2, 2, 1),
    displacement_ang: float = 0.01,
    workdir: str | Path | None = None,
    pseudopotentials: dict[str, str] | None = None,
    prefix: str = "ph",
    kgrid: tuple[int, int, int] = (4, 4, 2),
) -> list[dict[str, Any]]:
    """Generate finite-displacement Phonopy supercells and optional QE SCF inputs.

    Uses `phonopy.Phonopy` when installed, or deterministic primitive-cell Cartesian
    displacements (+x, +y, +z) in the supercell otherwise.
    """
    sc_arr = np.asarray(supercell_matrix, dtype=int)
    if sc_arr.shape == (3,):
        sc_mat = np.diag(sc_arr)
    elif sc_arr.shape == (3, 3):
        sc_mat = sc_arr
    else:
        raise ValueError(f"supercell_matrix must have shape (3,) or (3, 3), got {sc_arr.shape}")

    displaced_records: list[dict[str, Any]] = []
    if HAS_PHONOPY:
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms

        ph_atoms = PhonopyAtoms(
            symbols=[s.species for s in material.sites],
            cell=material.lattice,
            scaled_positions=material.frac_coords,
        )
        ph = Phonopy(ph_atoms, supercell_matrix=sc_mat)
        ph.generate_displacements(distance=float(displacement_ang))
        supercells = ph.supercells_with_displacements
        for idx, sc in enumerate(supercells, start=1):
            frac = sc.scaled_positions
            sites = [
                Site(
                    species=sym,
                    frac_coords=f,
                    spin=0.5 if sym in ("Cu", "Ni", "Fe", "Eu", "Co", "Mn") else 0.0,
                    magnetic=sym in ("Cu", "Ni", "Fe", "Eu", "Co", "Mn"),
                    label=f"{sym}{j + 1}",
                )
                for j, (sym, f) in enumerate(zip(sc.symbols, frac))
            ]
            sc_mat_obj = Material(
                lattice=np.asarray(sc.cell, dtype=np.float64),
                sites=sites,
                name=f"{material.name}_ph_{idx:03d}",
                metadata={"data_category": "dft_computed"},
            )
            displaced_records.append(
                {
                    "disp_index": idx,
                    "material": sc_mat_obj,
                }
            )
    else:
        base_sc = material.make_supercell(sc_mat)
        inv_lat = np.linalg.inv(base_sc.lattice)
        n_prim = len(material.sites)
        disp_idx = 1
        for prim_i in range(n_prim):
            for axis in range(3):
                disp_cart = np.zeros(3, dtype=np.float64)
                disp_cart[axis] = float(displacement_ang)
                disp_frac = disp_cart @ inv_lat
                new_sites = []
                for j, s in enumerate(base_sc.sites):
                    fc = s.frac_coords.copy()
                    if j == prim_i:
                        fc = (fc + disp_frac) % 1.0
                    new_sites.append(
                        Site(
                            species=s.species,
                            frac_coords=fc,
                            spin=s.spin,
                            g_factor=s.g_factor,
                            magnetic=s.magnetic,
                            label=s.label,
                            ion_type=s.ion_type,
                        )
                    )
                displaced_records.append(
                    {
                        "disp_index": disp_idx,
                        "site_index": prim_i,
                        "axis": axis,
                        "displacement_ang": float(displacement_ang),
                        "material": Material(
                            lattice=base_sc.lattice,
                            sites=new_sites,
                            name=f"{material.name}_ph_{disp_idx:03d}",
                            metadata={"data_category": "dft_computed"},
                        ),
                    }
                )
                disp_idx += 1

    if workdir is not None:
        wdir = Path(workdir)
        wdir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for rec in displaced_records:
            tag = f"disp-{rec['disp_index']:03d}"
            mat_rec: Material = rec["material"]
            if pseudopotentials is not None:
                in_path = wdir / f"{tag}.in"
                in_text = generate_qe_scf_input(
                    mat_rec,
                    prefix=f"{prefix}_{tag}",
                    pseudopotentials=pseudopotentials,
                    kgrid=kgrid,
                )
                in_path.write_text(in_text, encoding="utf-8")
                rec["input_path"] = str(in_path)
            manifest.append(
                {
                    "disp_index": rec["disp_index"],
                    "name": mat_rec.name,
                    "input_path": rec.get("input_path"),
                }
            )
        (wdir / "phonopy_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return displaced_records


def compute_harmonic_phonons_from_force_constants(
    material: Material,
    force_constants_ev_a2: np.ndarray,
    r_vectors: np.ndarray,
    q_points_rlu: np.ndarray,
    masses_amu: Sequence[float] | None = None,
    imaginary_tol_thz: float = 0.1,
    reference: str = "Harmonic force-constant dynamical matrix",
) -> PhononBandResult:
    """Compute exact harmonic phonon frequencies from real-space force constants Phi(R) [eV/A^2].

    Parameters
    ----------
    force_constants_ev_a2:
        Shape `(Nr, Nat, Nat, 3, 3)` where `Phi[r, a, b, alpha, beta]` couples
        atom `a` in unit cell `0` with atom `b` in cell `R`.
    r_vectors:
        Integer lattice translation vectors `R`, shape `(Nr, 3)`.
    q_points_rlu:
        Reciprocal-space points in RLU, shape `(Nq, 3)`.
    """
    phi = np.asarray(force_constants_ev_a2, dtype=np.float64)
    r_arr = np.asarray(r_vectors, dtype=np.float64)
    q_arr = np.asarray(q_points_rlu, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    nat = len(material.sites)
    if phi.shape != (r_arr.shape[0], nat, nat, 3, 3):
        raise ValueError(
            f"Expected force_constants shape ({r_arr.shape[0]}, {nat}, {nat}, 3, 3), got {phi.shape}"
        )

    if masses_amu is None:
        m = np.array([_ATOMIC_MASSES.get(s.species, 50.0) for s in material.sites], dtype=np.float64)
    else:
        m = np.asarray(masses_amu, dtype=np.float64)
        if m.shape != (nat,):
            raise ValueError(f"Expected {nat} masses, got {m.shape}")

    if not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("Atomic masses must be finite and positive")
    inv_sqrt_m = 1.0 / np.sqrt(m)
    mass_prefactor = inv_sqrt_m[:, None] * inv_sqrt_m[None, :]  # (Nat, Nat)

    nq = q_arr.shape[0]
    freqs_thz = np.zeros((nq, 3 * nat), dtype=np.float64)
    eigenvectors = np.empty((nq, 3 * nat, nat, 3), dtype=complex)
    # Cumulative reciprocal Cartesian path distance
    q_cart = q_arr @ material.reciprocal_lattice
    dists = np.zeros(nq, dtype=np.float64)
    if nq > 1:
        dists[1:] = np.cumsum(np.linalg.norm(np.diff(q_cart, axis=0), axis=1))

    phases = np.exp(1j * 2.0 * np.pi * (q_arr @ r_arr.T))  # (Nq, Nr)
    # D(q)_{a alpha, b beta}
    for iq in range(nq):
        dyn = np.einsum("r,rabij->aibj", phases[iq], phi)
        dyn *= mass_prefactor[:, None, :, None]
        dyn_mat = dyn.reshape(3 * nat, 3 * nat)
        dyn_mat = 0.5 * (dyn_mat + dyn_mat.conj().T)
        evals, columns = np.linalg.eigh(dyn_mat)
        eigenvectors[iq] = columns.T.reshape(3 * nat, nat, 3)
        freqs_thz[iq] = np.sign(evals) * np.sqrt(np.abs(evals)) * EV_A2_AMU_TO_THZ

    return PhononBandResult(
        q_points_rlu=q_arr,
        distances=dists,
        frequencies_thz=freqs_thz,
        frequencies_mev=freqs_thz * THZ_TO_MEV,
        eigenvectors=eigenvectors,
        metadata={
            "data_category": "dft_computed",
            "imaginary_tol_thz": float(imaginary_tol_thz),
            "phase_convention": "cell",
            "atom_order": [s.species for s in material.sites],
            "masses_amu": m.tolist(),
            "reference": reference,
        },
    )


def parse_phonopy_band_yaml(path: str | Path) -> PhononBandResult:
    """Parse Phonopy `band.yaml` into `PhononBandResult`."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    phonon_list = data.get("phonon", [])
    if not phonon_list:
        raise ValueError(f"No 'phonon' entries found in {path}")

    q_points = []
    distances = []
    freqs = []
    labels: list[tuple[int, str]] = []
    for idx, entry in enumerate(phonon_list):
        q_points.append(entry["q-position"])
        distances.append(float(entry["distance"]))
        freqs.append([float(b["frequency"]) for b in entry["band"]])
        if "label" in entry and entry["label"]:
            labels.append((idx, str(entry["label"])))

    bands = [band for entry in phonon_list for band in entry["band"]]
    eigenvectors = None
    phase_convention = "atomic"
    points = data.get("points", data.get("atoms", []))
    if any("eigenvector" in band for band in bands):
        if not all("eigenvector" in band for band in bands):
            raise ValueError("Incomplete Phonopy eigenvectors")
        pairs = np.asarray([[b["eigenvector"] for b in entry["band"]] for entry in phonon_list], float)
        eigenvectors = pairs[..., 0] + 1j * pairs[..., 1]
        # Phonopy includes the atomic basis positions in the Bloch exponential.
        if points:
            tau = np.asarray([atom["coordinates"] for atom in points])
            phase = np.exp(2j * np.pi * (np.asarray(q_points) @ tau.T))
            eigenvectors *= phase[:, None, :, None]
            phase_convention = "cell"
        elif np.allclose(q_points, 0):
            phase_convention = "cell"
    freq_arr = np.asarray(freqs, dtype=np.float64)
    return PhononBandResult(
        q_points_rlu=np.asarray(q_points, dtype=np.float64),
        distances=np.asarray(distances, dtype=np.float64),
        frequencies_thz=freq_arr,
        frequencies_mev=freq_arr * THZ_TO_MEV,
        labels=labels,
        eigenvectors=eigenvectors,
        metadata={
            "data_category": "dft_computed",
            "phase_convention": phase_convention,
            **({"atom_order": [atom["symbol"] for atom in points]} if points and all("symbol" in a for a in points) else {}),
            **({"masses_amu": [atom["mass"] for atom in points]} if points and all("mass" in a for a in points) else {}),
            "reference": f"Phonopy band.yaml ({Path(path).name})",
        },
    )


def parse_phonopy_thermal_yaml(path: str | Path) -> dict[str, np.ndarray]:
    """Parse Phonopy `thermal_properties.yaml` (temperatures, free energy, entropy, Cv)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    props = data.get("thermal_properties", [])
    if not props:
        raise ValueError(f"No 'thermal_properties' entries found in {path}")
    return {
        "temperatures_k": np.array([float(p["temperature"]) for p in props], dtype=np.float64),
        "free_energy_kj_mol": np.array([float(p["free_energy"]) for p in props], dtype=np.float64),
        "entropy_j_k_mol": np.array([float(p["entropy"]) for p in props], dtype=np.float64),
        "heat_capacity_j_k_mol": np.array([float(p["heat_capacity"]) for p in props], dtype=np.float64),
    }
