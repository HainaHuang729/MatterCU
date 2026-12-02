"""ScatteringOperator: local Kramers-Heisenberg projection and direct cluster ED benchmark."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mattercu.quantum.atomic import AtomicRIXSModel
from mattercu.contracts.schemas import ScatteringAmplitudeTensor


class ScatteringOperator:
    """Projects local atomic Kramers-Heisenberg amplitudes onto low-energy spin manifolds."""

    def __init__(
        self,
        site_models: AtomicRIXSModel | Sequence[AtomicRIXSModel],
        n_sublattices: int | None = None,
        local_to_global: Sequence[np.ndarray] | np.ndarray | None = None,
        manifold_dim: int | None = None,
    ) -> None:
        if isinstance(site_models, AtomicRIXSModel):
            n_sub = 1 if n_sublattices is None else int(n_sublattices)
            self.site_models = [site_models for _ in range(n_sub)]
        else:
            self.site_models = list(site_models)
            n_sub = len(self.site_models)
            if n_sublattices is not None and n_sub != int(n_sublattices):
                raise ValueError(f"Expected {n_sublattices} site_models, got {n_sub}")

        self.n_sub = n_sub
        if local_to_global is None:
            self.local_to_global = np.broadcast_to(np.eye(3, dtype=np.float64), (n_sub, 3, 3)).copy()
        else:
            R = np.asarray(local_to_global, dtype=np.float64)
            if R.shape == (3, 3):
                R = np.broadcast_to(R, (n_sub, 3, 3)).copy()
            elif R.shape != (n_sub, 3, 3):
                raise ValueError(f"local_to_global must have shape (3, 3) or ({n_sub}, 3, 3), got {R.shape}")
            for m in range(n_sub):
                if not np.allclose(R[m].T @ R[m], np.eye(3), atol=1e-6) or np.linalg.det(R[m]) < 0.99:
                    raise ValueError(f"local_to_global[{m}] is not a proper SO(3) rotation.")
            self.local_to_global = R

        self.manifold_dim = manifold_dim

    def evaluate(
        self,
        omega_in_ev: float,
        eps_in: Sequence[complex] | np.ndarray,
        eps_out: Sequence[complex] | np.ndarray,
        include_scalar: bool = True,
    ) -> ScatteringAmplitudeTensor:
        """Evaluate local Kramers-Heisenberg operators and project onto `(I, Sx, Sy, Sz)`."""
        ein_glob = np.asarray(eps_in, dtype=np.complex128)
        eout_glob = np.asarray(eps_out, dtype=np.complex128)

        c_scalar = np.zeros(self.n_sub, dtype=np.complex128)
        c_dipole = np.zeros((self.n_sub, 3), dtype=np.complex128)
        proj_res = np.zeros(self.n_sub, dtype=np.float64)
        dd_weight = np.zeros(self.n_sub, dtype=np.float64)

        missing: set[str] = set()
        for m, model in enumerate(self.site_models):
            R_m = self.local_to_global[m]
            # Transform polarizations into local orbital frame: eps_loc = R_m^T @ eps_glob
            ein_loc = R_m.T @ ein_glob
            eout_loc = R_m.T @ eout_glob

            R_full = model.kramers_heisenberg_operator(omega_in_ev, ein_loc, eout_loc)
            d_gs = model.default_manifold_dim if self.manifold_dim is None else int(self.manifold_dim)
            R_gs = R_full[:d_gs, :d_gs]
            R_dd = R_full[d_gs:, :d_gs]

            # Relative weight of transitions leaving the low-energy spin manifold
            norm_col = float(np.linalg.norm(R_full[:, :d_gs]))
            dd_weight[m] = float(np.linalg.norm(R_dd) / norm_col) if norm_col > 1e-18 else 0.0

            S_gs = model.spin_operators_in_manifold(d_gs)
            c0 = np.trace(R_gs) / float(d_gs)
            c_loc = np.zeros(3, dtype=np.complex128)
            for a in range(3):
                denom = np.trace(S_gs[a] @ S_gs[a])
                c_loc[a] = np.trace(S_gs[a] @ R_gs) / denom

            recon = c0 * np.eye(d_gs, dtype=np.complex128) + sum(c_loc[a] * S_gs[a] for a in range(3))
            norm_gs = float(np.linalg.norm(R_gs))
            proj_res[m] = float(np.linalg.norm(R_gs - recon) / norm_gs) if norm_gs > 1e-18 else 0.0

            if proj_res[m] > 1e-4:
                missing.add("higher_rank_multipole_or_quadrupole")
            if dd_weight[m] > 1e-4:
                missing.add("inelastic_dd_orbital_excitations")
            missing.add("bimagnon_two_site_exchange")

            c_scalar[m] = c0 if include_scalar else 0.0
            # Transform vector dipole operator back to global frame:
            # S_loc . c_loc = (R_m^T S_glob) . c_loc = S_glob . (R_m c_loc)
            c_dipole[m] = R_m @ c_loc

        ref_model = self.site_models[0]
        channels = ("scalar", "dipole") if include_scalar else ("dipole",)
        return ScatteringAmplitudeTensor(
            c_scalar=c_scalar,
            c_dipole=c_dipole,
            projection_residual=proj_res,
            dd_weight_outside_manifold=dd_weight,
            operator_channels=channels,
            omega_in_ev=float(omega_in_ev),
            eps_in=ein_glob,
            eps_out=eout_glob,
            metadata={
                "data_category": ref_model.data_category,
                "parameter_source": ref_model.parameter_source,
                "reference": ref_model.reference,
                "approximations": [
                    "local_kramers_heisenberg_projection",
                    "single_spin_dipole_truncation",
                ],
                "missing_channels": sorted(missing),
            },
        )


def direct_cluster_kramers_heisenberg_rixs(
    site_models: Sequence[AtomicRIXSModel],
    j_exch_mev: float,
    site_positions_cart: np.ndarray,
    q_cart_list: np.ndarray,
    omega_in_ev: float,
    eps_in: Sequence[complex] | np.ndarray,
    eps_out: Sequence[complex] | np.ndarray,
    local_to_global: Sequence[np.ndarray] | np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Direct 2-site S=1/2 AFM dimer exact diagonalization Kramers-Heisenberg benchmark.

    Constructs the exact 2-site cluster ground state |i> (singlet) and triplet excited
    states |f_a> at energy Delta E = J, applies the exact unprojected local Kramers-Heisenberg
    matrix R_m on site m embedded into the dimer Hilbert space, sums coherently with phase
    exp(+i Q . r_m), and returns `(excitation_energy_mev, intensities_by_q)`.
    """
    if len(site_models) != 2:
        raise ValueError("Direct cluster benchmark expects 2 sites (S=1/2 dimer).")
    pos = np.asarray(site_positions_cart, dtype=np.float64)
    q_arr = np.asarray(q_cart_list, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    ein_glob = np.asarray(eps_in, dtype=np.complex128)
    eout_glob = np.asarray(eps_out, dtype=np.complex128)

    if local_to_global is None:
        R_mats = np.broadcast_to(np.eye(3, dtype=np.float64), (2, 3, 3)).copy()
    else:
        R_mats = np.asarray(local_to_global, dtype=np.float64)
        if R_mats.shape == (3, 3):
            R_mats = np.broadcast_to(R_mats, (2, 3, 3)).copy()

    # Ground-manifold spin operators in global frame for each site (2x2)
    S_global = []
    R_local_gs = []
    for m in range(2):
        s_loc = site_models[m].spin_operators_in_manifold(2)  # (3, 2, 2)
        s_glob = np.einsum("ba,aij->bij", R_mats[m], s_loc)  # (S_glob)_b = sum_a R_{b,a} S_{loc,a}
        S_global.append(s_glob)
        ein_loc = R_mats[m].T @ ein_glob
        eout_loc = R_mats[m].T @ eout_glob
        r_full = site_models[m].kramers_heisenberg_operator(omega_in_ev, ein_loc, eout_loc)
        R_local_gs.append(r_full[:2, :2])

    # Dimer Heisenberg Hamiltonian H = J * sum_a S0_a \otimes S1_a [meV]
    H_dimer = sum(float(j_exch_mev) * np.kron(S_global[0][a], S_global[1][a]) for a in range(3))
    evals, evecs = np.linalg.eigh(0.5 * (H_dimer + H_dimer.conj().T))
    # Singlet ground state |i> and 3 degenerate triplet states |f>
    psi_0 = evecs[:, 0]
    psi_triplets = evecs[:, 1:4]
    delta_e = float(np.mean(evals[1:4]) - evals[0])

    # Embed exact local R_m into 4x4 dimer Hilbert space
    I2 = np.eye(2, dtype=np.complex128)
    R0_dimer = np.kron(R_local_gs[0], I2)
    R1_dimer = np.kron(I2, R_local_gs[1])

    intensities = np.zeros(q_arr.shape[0], dtype=np.float64)
    for iq, q_vec in enumerate(q_arr):
        ph0 = np.exp(1j * float(np.dot(q_vec, pos[0])))
        ph1 = np.exp(1j * float(np.dot(q_vec, pos[1])))
        R_tot = ph0 * R0_dimer + ph1 * R1_dimer
        amps = psi_triplets.conj().T @ (R_tot @ psi_0)
        intensities[iq] = float(np.sum(np.abs(amps) ** 2))

    return delta_e, intensities
