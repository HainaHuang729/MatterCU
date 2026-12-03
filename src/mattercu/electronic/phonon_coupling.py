"""Projection of a localized core-excitation force quench onto harmonic normal modes."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
from scipy.constants import angstrom, atomic_mass, electron_volt, hbar

from mattercu.contracts.rixs_channels import MissingMicroscopicParameterError, PhononCouplingData
from .phonopy_io import PhononBandResult


def project_core_force_difference(modes: PhononBandResult, delta_forces_ev_per_angstrom,
                                  masses_amu, cell_offsets, provenance, *, q_rlu=None) -> PhononCouplingData:
    """Project core-minus-ground forces [absorber, cell, atom, xyz] in the cell-phase gauge.

    Offsets index the supplied real-space force cells. The Born–von Karman
    normalization defaults to their count, or uses an explicit provenance['n_cells'].
    An optional q selection requires exact archive coverage modulo reciprocal vectors.
    """
    if modes.eigenvectors is None or delta_forces_ev_per_angstrom is None:
        raise MissingMicroscopicParameterError("Core-hole phonon coupling requires eigenvectors and force differences")
    if modes.metadata.get("phase_convention", "cell") != "cell":
        raise MissingMicroscopicParameterError("Atomic basis coordinates required to convert eigenvectors to cell phases")
    forces = np.asarray(delta_forces_ev_per_angstrom, float)
    if forces.ndim == 3:
        forces = forces[None]
    mass = np.asarray(masses_amu, float)
    offsets = np.atleast_2d(np.asarray(cell_offsets, float))
    if (mass.ndim != 1 or np.any(mass <= 0) or offsets.shape[1] != 3
            or not np.array_equal(offsets, offsets.round()) or len(np.unique(offsets, axis=0)) != len(offsets)
            or forces.ndim != 4 or forces.shape[1:] != (len(offsets), len(mass), 3)
            or not np.isfinite(mass).all() or not np.isfinite(forces).all()):
        raise ValueError("Force cells, positive masses and integer cell offsets must match")
    if "masses_amu" in modes.metadata and not np.allclose(modes.metadata["masses_amu"], mass):
        raise ValueError("Projection masses disagree with the dynamical matrix")
    q = np.asarray(modes.q_points_rlu, float)
    en = np.asarray(modes.frequencies_mev, float) * 1e-3
    ev = np.asarray(modes.eigenvectors, complex)
    if (q.ndim != 2 or q.shape[1] != 3 or en.ndim != 2 or en.shape[0] != len(q)
            or not np.isfinite(en).all() or not np.isfinite(q).all()):
        raise ValueError("Phonon energies and q coordinates must be finite and aligned")
    if ev.shape != (*en.shape, len(mass), 3):
        raise ValueError("Expected eigenvectors[q, branch, atom, xyz]")
    if q_rlu is not None:
        indices = []
        requested = np.atleast_2d(np.asarray(q_rlu, float))
        if requested.shape[1] != 3 or not np.isfinite(requested).all():
            raise ValueError("Expected finite q triples for mode selection")
        for wanted in requested:
            delta = q - wanted
            hits = np.flatnonzero(np.all(abs(delta - delta.round()) < 1e-9, axis=1))
            if not hits.size:
                raise MissingMicroscopicParameterError(f"No phonon eigenvectors at q={wanted}")
            indices.append(hits[0])
        q, en, ev = q[indices], en[indices], ev[indices]
    flat = ev.reshape(*en.shape, -1)
    if not np.allclose(flat @ flat.conj().swapaxes(1, 2), np.eye(en.shape[1]), atol=1e-7):
        raise ValueError("Eigenvectors must be orthonormal in mass-weighted coordinates")
    records = dict(provenance)
    n_cells = records.get("n_cells", len(offsets))
    if n_cells != int(n_cells) or n_cells < len(offsets):
        raise ValueError("n_cells must cover the supplied force cells")
    phase = np.exp(-2j * np.pi * (q @ offsets.T))
    displacements = ev / np.sqrt(mass)[None, None, :, None]
    projected = np.einsum("lraj,qbaj,qr->lqb", forces, displacements.conj(), phase)
    # The acoustic sum rule is gauge invariant, including rotations in a degenerate triplet.
    gamma = np.all(abs(q - q.round()) < 1e-9, axis=1)
    rigid = np.max(abs(displacements - displacements[:, :, :1]), axis=(2, 3)) < 1e-7
    zero = abs(en) <= max(1e-12, 3e-8 * np.max(abs(en)))
    acoustic = zero & rigid & gamma[:, None]
    if np.any((en < 0) & ~acoustic):
        raise ValueError("Imaginary/unstable phonon mode in the requested mode space")
    if np.any(zero & ~acoustic):
        raise ValueError("Non-translational zero-frequency phonon mode")
    if np.any(abs(projected[:, acoustic]) > 1e-9 * max(1., np.linalg.norm(forces))):
        raise ValueError("Core force difference drives a zero-frequency acoustic translation")
    factor = hbar / (angstrom * np.sqrt(2 * atomic_mass * electron_volt * n_cells))
    g = np.zeros_like(projected)
    g[:, ~acoustic] = -factor * projected[:, ~acoustic] / np.sqrt(en[~acoustic])
    records.update(n_cells=int(n_cells), phase_convention="cell", masses_amu=mass.tolist(),
                   cell_offsets=offsets.tolist(), acoustic_zero_mask=acoustic.tolist())
    if "atom_order" in modes.metadata:
        records["atom_order"] = modes.metadata["atom_order"]
    records["force_difference_sha256"] = sha256(forces.tobytes()).hexdigest()
    basis = sha256(q.tobytes() + en.tobytes() + ev.tobytes()).hexdigest()
    return PhononCouplingData(q, en, g, basis, records)

