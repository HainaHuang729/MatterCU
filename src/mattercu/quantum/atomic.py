"""CPU reference atomic Kramers-Heisenberg engine for 2p <-> 3d L-edge RIXS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

D_ORBITALS: tuple[str, ...] = ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
P_ORBITALS: tuple[str, ...] = ("px", "py", "pz")


def dipole_transition_dp() -> np.ndarray:
    """Return 2p -> 3d real-harmonic dipole matrices `(Tx, Ty, Tz)` of shape `(3, 5, 3)`.

    Indices:
        axis 0: photon polarization alpha in (x, y, z)
        axis 1: 3d real orbital mu in (dz2, dxz, dyz, dx2-y2, dxy)
        axis 2: 2p real orbital nu in (px, py, pz)

    Satisfies exact Gaunt normalization:
        sum_alpha T_alpha^dag @ T_alpha == (2/3) * I_3
        sum_alpha T_alpha @ T_alpha^dag == (2/5) * I_5
    """
    s5 = 1.0 / np.sqrt(5.0)
    s15 = 1.0 / np.sqrt(15.0)
    T = np.zeros((3, 5, 3), dtype=np.complex128)

    # alpha = x
    T[0, 0, 0] = -s15   # dz2 <- px
    T[0, 1, 2] = s5     # dxz <- pz
    T[0, 3, 0] = s5     # dx2-y2 <- px
    T[0, 4, 1] = s5     # dxy <- py

    # alpha = y
    T[1, 0, 1] = -s15   # dz2 <- py
    T[1, 2, 2] = s5     # dyz <- pz
    T[1, 3, 1] = -s5    # dx2-y2 <- py
    T[1, 4, 0] = s5     # dxy <- px

    # alpha = z
    T[2, 0, 2] = 2.0 * s15  # dz2 <- pz
    T[2, 1, 0] = s5         # dxz <- px
    T[2, 2, 1] = s5         # dyz <- py
    return T


def angular_momentum_p() -> np.ndarray:
    """Orbital angular momentum `(Lx, Ly, Lz)` of shape `(3, 3, 3)` in `[px, py, pz]`."""
    L = np.zeros((3, 3, 3), dtype=np.complex128)
    # (L_gamma)_{mu, nu} = -i * eps_{gamma, mu, nu}
    L[0, 1, 2] = -1j
    L[0, 2, 1] = 1j
    L[1, 0, 2] = 1j
    L[1, 2, 0] = -1j
    L[2, 0, 1] = -1j
    L[2, 1, 0] = 1j
    return L


def angular_momentum_d() -> np.ndarray:
    """Orbital angular momentum `(Lx, Ly, Lz)` of shape `(3, 5, 5)` in `[dz2, dxz, dyz, dx2-y2, dxy]`."""
    s3 = np.sqrt(3.0)
    L = np.zeros((3, 5, 5), dtype=np.complex128)

    # Lx = -i (y d_z - z d_y)
    L[0, 2, 0] = -1j * s3   # Lx |dz2> = -i sqrt(3) |dyz>
    L[0, 0, 2] = 1j * s3
    L[0, 4, 1] = -1j        # Lx |dxz> = -i |dxy>
    L[0, 1, 4] = 1j
    L[0, 2, 3] = -1j        # Lx |dx2-y2> = -i |dyz>
    L[0, 3, 2] = 1j

    # Ly = -i (z d_x - x d_z)
    L[1, 1, 0] = 1j * s3    # Ly |dz2> = +i sqrt(3) |dxz>
    L[1, 0, 1] = -1j * s3
    L[1, 3, 1] = 1j         # Ly |dxz> = -i sqrt(3) |dz2> + i |dx2-y2>
    L[1, 1, 3] = -1j
    L[1, 4, 2] = 1j         # Ly |dyz> = +i |dxy>
    L[1, 2, 4] = -1j

    # Lz = -i (x d_y - y d_x)
    L[2, 2, 1] = 1j         # Lz |dxz> = +i |dyz>
    L[2, 1, 2] = -1j
    L[2, 4, 3] = 2j         # Lz |dx2-y2> = +2i |dxy>
    L[2, 3, 4] = -2j
    return L


def spin_matrices_half() -> np.ndarray:
    """Spin-1/2 matrices `(Sx, Sy, Sz)` of shape `(3, 2, 2)` in `[up, down]`."""
    return 0.5 * np.array(
        [
            [[0.0, 1.0], [1.0, 0.0]],
            [[0.0, -1j], [1j, 0.0]],
            [[1.0, 0.0], [0.0, -1.0]],
        ],
        dtype=np.complex128,
    )


def _spin_orbit_matrix(l_mats: np.ndarray) -> np.ndarray:
    """Construct L . S on `(n_orb * 2)` spin-orbital basis indexed `(orb, spin)`."""
    s_mats = spin_matrices_half()
    return sum(np.kron(l_mats[a], s_mats[a]) for a in range(3))


_D_TRACELESS_BASIS: np.ndarray = np.array(
    [
        [[-1.0 / np.sqrt(6.0), 0.0, 0.0], [0.0, -1.0 / np.sqrt(6.0), 0.0], [0.0, 0.0, 2.0 / np.sqrt(6.0)]],
        [[0.0, 0.0, 1.0 / np.sqrt(2.0)], [0.0, 0.0, 0.0], [1.0 / np.sqrt(2.0), 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0 / np.sqrt(2.0)], [0.0, 1.0 / np.sqrt(2.0), 0.0]],
        [[1.0 / np.sqrt(2.0), 0.0, 0.0], [0.0, -1.0 / np.sqrt(2.0), 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 1.0 / np.sqrt(2.0), 0.0], [1.0 / np.sqrt(2.0), 0.0, 0.0], [0.0, 0.0, 0.0]],
    ],
    dtype=np.float64,
)


def wigner_d_real_p_orbitals(rot_3x3: np.ndarray) -> np.ndarray:
    """Return 3x3 orthogonal representation of `rot_3x3` on `[px, py, pz]`."""
    r = np.asarray(rot_3x3, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {r.shape}.")
    ortho_err = float(np.max(np.abs(r.T @ r - np.eye(3))))
    if ortho_err > 1e-8:
        raise ValueError(f"Rotation matrix is not orthogonal (max error {ortho_err:.3e}).")
    return r.copy()


def wigner_d_real_d_orbitals(rot_3x3: np.ndarray) -> np.ndarray:
    """Return 5x5 orthogonal representation of `rot_3x3` on `(dz2, dxz, dyz, dx2-y2, dxy)`."""
    r = wigner_d_real_p_orbitals(rot_3x3)
    return np.asarray(np.einsum("mij,ik,nkl,jl->mn", _D_TRACELESS_BASIS, r, _D_TRACELESS_BASIS, r), dtype=np.float64)


def _slater_kanamori_2hole_matrix(
    n_so: int, U_ev: float, JH_ev: float
) -> np.ndarray:
    """Build two-hole Kanamori Coulomb interaction on antisymmetric 2-hole basis (dim=45).

    Uses orbital-rotationally invariant Kanamori parameters (U, U' = U - 2 J_H, J_H, J_pair = J_H)
    over the 5 real 3d orbitals, favoring high-spin S=1 Hund's triplet ground state.
    """
    # Enumerate antisymmetric pairs (i < j) in 10 spin-orbitals (orb*2 + spin)
    pairs = [(i, j) for i in range(n_so) for j in range(i + 1, n_so)]
    n2 = len(pairs)
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    H = np.zeros((n2, n2), dtype=np.float64)

    U_prime = U_ev - 2.0 * JH_ev

    # Precompute 2-body matrix elements <a b | V | c d> (non-antisymmetrized)
    # V = U sum_m n_{m,up} n_{m,dn}
    #   + U' sum_{m != m', s, s'} 0.5 n_{m,s} n_{m',s'}
    #   - J_H sum_{m != m', s, s'} 0.5 c^+_{m,s} c_{m,s'} c^+_{m',s'} c_{m',s}
    #   + J_H sum_{m != m'} c^+_{m,up} c^+_{m,dn} c_{m',dn} c_{m',up}
    # Directly apply operator on Slater determinant |i, j> (i < j):
    for col, (i, j) in enumerate(pairs):
        m_i, s_i = divmod(i, 2)
        m_j, s_j = divmod(j, 2)

        if m_i == m_j and s_i != s_j:
            # Intra-orbital U + pair hopping to (m', up, m', dn)
            H[col, col] += U_ev
            for mp in range(5):
                if mp != m_i:
                    row = pair_idx[(2 * mp, 2 * mp + 1)]
                    H[row, col] += JH_ev
        elif m_i != m_j:
            # Inter-orbital density U'
            H[col, col] += U_prime
            if s_i == s_j:
                # Hund exchange -J_H for parallel spins
                H[col, col] -= JH_ev
            else:
                # Spin-flip exchange -J_H |m_i s_j, m_j s_i>
                a, b = 2 * m_i + s_j, 2 * m_j + s_i
                sign = 1.0 if a < b else -1.0
                row = pair_idx[(min(a, b), max(a, b))]
                H[row, col] -= sign * JH_ev

    return H


def _embed_1body_to_2hole(h1: np.ndarray) -> np.ndarray:
    """Embed a 1-body `(10, 10)` Hermitian operator onto the 45-dim 2-hole basis."""
    n_so = h1.shape[0]
    pairs = [(i, j) for i in range(n_so) for j in range(i + 1, n_so)]
    n2 = len(pairs)
    pair_idx = {p: idx for idx, p in enumerate(pairs)}
    H2 = np.zeros((n2, n2), dtype=np.complex128)

    for col, (i, j) in enumerate(pairs):
        # Act on first particle i -> a (keep j), then on second particle j -> b (keep i)
        for a in range(n_so):
            if abs(h1[a, i]) > 1e-15 and a != j:
                sign = 1.0 if a < j else -1.0
                row = pair_idx[(min(a, j), max(a, j))]
                H2[row, col] += sign * h1[a, i]
        for b in range(n_so):
            if abs(h1[b, j]) > 1e-15 and b != i:
                sign = 1.0 if i < b else -1.0
                row = pair_idx[(min(i, b), max(i, b))]
                H2[row, col] += sign * h1[b, j]
    return H2


def _embed_1body_to_1d1p(h_d: np.ndarray, h_p: np.ndarray) -> np.ndarray:
    """Embed 1-hole d operator (10,10) and 1-hole p operator (6,6) on `d_so x p_so` (60,60)."""
    return np.kron(h_d, np.eye(6, dtype=np.complex128)) + np.kron(np.eye(10, dtype=np.complex128), h_p)


@dataclass
class AtomicRIXSModel:
    """CPU reference local atomic Kramers-Heisenberg model for 3d^9 (1-hole) or 3d^8 (2-hole).

    All energies in eV. Crystal field `crystal_field_ev` is specified as the 5-orbital
    **hole** Hamiltonian (diagonal `[dz2, dxz, dyz, dx2-y2, dxy]` or 5x5 matrix), so the
    lowest-energy hole orbital occupies the ground state.
    """

    configuration: str = "3d9"
    crystal_field_ev: np.ndarray = field(
        default_factory=lambda: np.diag([1.5, 2.2, 2.2, 0.0, 2.0])
    )
    zeta_3d_ev: float = 0.0
    zeta_2p_ev: float = 11.5
    edge_energy_ev: float = 853.0
    gamma_ev: float = 0.3
    U_dd_ev: float = 6.0
    JH_dd_ev: float = 0.8
    zeeman_splitting_ev: float = 1e-6
    data_category: str = "published_experiment"
    parameter_source: str = "fitted_model"
    reference: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.configuration not in ("3d9", "3d8"):
            raise ValueError(f"Unsupported configuration '{self.configuration}'; expected '3d9' or '3d8'.")
        cf = np.asarray(self.crystal_field_ev, dtype=np.complex128)
        if cf.shape == (5,):
            cf = np.diag(cf)
        elif cf.shape != (5, 5):
            raise ValueError(f"crystal_field_ev must have shape (5,) or (5, 5), got {cf.shape}")
        self.crystal_field_ev = 0.5 * (cf + cf.conj().T)

        self._T_dp = dipole_transition_dp()
        self._L_d = angular_momentum_d()
        self._L_p = angular_momentum_p()
        self._S_half = spin_matrices_half()

        # Spin operators in 1-hole 10-dim spin-orbital basis:
        # Electron spin S_el = -S_hole; for single hole this global sign is consistent with
        # spin-1/2 basis [up_e, dn_e] if we map hole_spin |sigma> -> S_el = -S_hole.
        # Note: (-S_hole) flips all 3 spin components uniformly (proper spin-space inversion
        # preserves S_a S_b correlators and leaves |c . S|^2 invariant!).
        self._S_1hole = np.array([np.kron(np.eye(5), self._S_half[a]) for a in range(3)], dtype=np.complex128)
        self._L_1hole = np.array([np.kron(self._L_d[a], np.eye(2)) for a in range(3)], dtype=np.complex128)

        self._build_eigensystem()

    def _build_eigensystem(self) -> None:
        # 1-hole valence Hamiltonian in 10-dim (orb, spin) basis
        ls_d = _spin_orbit_matrix(self._L_d)
        h_d1 = np.kron(self.crystal_field_ev, np.eye(2, dtype=np.complex128)) - float(self.zeta_3d_ev) * ls_d
        # Tiny z-field lifts Kramers degeneracy deterministically without perturbing physics
        if self.zeeman_splitting_ev != 0.0:
            h_d1 = h_d1 - float(self.zeeman_splitting_ev) * self._S_1hole[2]

        # 1-hole core 2p Hamiltonian in 6-dim (p_orb, spin) basis:
        # Hole picture: -zeta_2p * L_p . S_p places j=3/2 (L3) at -0.5*zeta_2p and j=1/2 (L2) at +zeta_2p.
        # Shift by +0.5*zeta_2p so L3 core-hole threshold equals `edge_energy_ev`!
        ls_p = _spin_orbit_matrix(self._L_p)
        h_p1 = (
            (float(self.edge_energy_ev) + 0.5 * float(self.zeta_2p_ev)) * np.eye(6, dtype=np.complex128)
            - float(self.zeta_2p_ev) * ls_p
        )

        # Dipole matrices in spin-orbital basis: T_so[alpha, d_so, p_so] (10 x 6)
        T_so = np.array([np.kron(self._T_dp[a], np.eye(2, dtype=np.complex128)) for a in range(3)])

        if self.configuration == "3d9":
            self._H_init = 0.5 * (h_d1 + h_d1.conj().T)
            self._H_inter = 0.5 * (h_p1 + h_p1.conj().T)
            # In 1-hole picture, absorption fills the d-hole and creates a p-hole:
            # |p_so> <- |d_so> via T_so^T (i.e. shape (6, 10))
            self._D_abs = np.transpose(T_so, (0, 2, 1))
            self._S_init_basis = self._S_1hole
            self._default_manifold_dim = 2
        else:
            # 3d^8 (2-hole initial, dim=45; 2p^5 3d^9 intermediate = 1 d-hole x 1 p-hole, dim=60)
            h_coul = _slater_kanamori_2hole_matrix(10, self.U_dd_ev, self.JH_dd_ev)
            h_init = _embed_1body_to_2hole(h_d1) + h_coul
            self._H_init = 0.5 * (h_init + h_init.conj().T)

            h_inter = _embed_1body_to_1d1p(h_d1, h_p1)
            self._H_inter = 0.5 * (h_inter + h_inter.conj().T)

            # Absorption destroys one d-hole in |i < j> and creates one p-hole in |d_so, p_so>:
            # D_abs[alpha, (d_rem * 6 + p_so), pair_idx(i, j)]
            pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)]
            D_abs = np.zeros((3, 60, len(pairs)), dtype=np.complex128)
            for col, (i, j) in enumerate(pairs):
                for a in range(3):
                    for p_so in range(6):
                        # Remove i -> T_so[a, i, p_so], leave j as d_rem (sign +1)
                        val_i = T_so[a, i, p_so]
                        if abs(val_i) > 1e-15:
                            D_abs[a, j * 6 + p_so, col] += val_i
                        # Remove j -> -T_so[a, j, p_so], leave i as d_rem (sign -1)
                        val_j = T_so[a, j, p_so]
                        if abs(val_j) > 1e-15:
                            D_abs[a, i * 6 + p_so, col] -= val_j
            self._D_abs = D_abs
            self._S_init_basis = np.array(
                [_embed_1body_to_2hole(self._S_1hole[a]) for a in range(3)],
                dtype=np.complex128,
            )
            self._default_manifold_dim = 3

        e_init, v_init = np.linalg.eigh(self._H_init)
        e_inter, v_inter = np.linalg.eigh(self._H_inter)
        self.evals_init_ev = e_init - e_init[0]
        self.evecs_init = v_init
        self.evals_inter_ev = e_inter - e_init[0]
        self.evecs_inter = v_inter

        # Transform absorption operator into (inter_eig, init_eig) basis
        self._D_eig = np.einsum(
            "mi,amj,jn->ain",
            self.evecs_inter.conj(),
            self._D_abs,
            self.evecs_init,
        )
        self._S_eig = np.einsum(
            "mi,amj,jn->ain",
            self.evecs_init.conj(),
            self._S_init_basis,
            self.evecs_init,
        )

    @property
    def default_manifold_dim(self) -> int:
        return self._default_manifold_dim

    def spin_operators_in_manifold(self, manifold_dim: int | None = None) -> np.ndarray:
        """Return `(3, d_gs, d_gs)` spin matrices in the lowest-energy `d_gs` eigenstates."""
        d = self._default_manifold_dim if manifold_dim is None else int(manifold_dim)
        return self._S_eig[:, :d, :d].copy()

    def kramers_heisenberg_operator(
        self,
        omega_in_ev: float,
        eps_in: Sequence[complex] | np.ndarray,
        eps_out: Sequence[complex] | np.ndarray,
    ) -> np.ndarray:
        """Compute exact local Kramers-Heisenberg scattering matrix R in initial eigenbasis."""
        ein = np.asarray(eps_in, dtype=np.complex128)
        eout = np.asarray(eps_out, dtype=np.complex128)
        # D_in = sum_a eps_in[a] * D_a ; D_out = sum_b eps_out[b] * D_b  => D_out^dag uses conj(eps_out)
        d_in = np.einsum("a,ain->in", ein, self._D_eig)
        d_out = np.einsum("b,bin->in", eout, self._D_eig)
        denom = (omega_in_ev - self.evals_inter_ev[:, None]) + self.evals_init_ev + 1j*self.gamma_ev
        return d_out.conj().T @ (d_in / denom)

    # ------------------------------------------------------------------
    # Curated material & benchmark presets
    # ------------------------------------------------------------------
    @classmethod
    def pure_dx2_y2(
        cls,
        edge_energy_ev: float = 853.0,
        zeta_2p_ev: float = 11.5,
        gamma_ev: float = 0.3,
        cf_gap_ev: float = 2.0,
    ) -> AtomicRIXSModel:
        """Pure 3d^9 d_{x2-y2} hole model (zeta_3d = 0) for analytical Haverkort/Ament limits."""
        cf = np.diag([cf_gap_ev, cf_gap_ev, cf_gap_ev, 0.0, cf_gap_ev])
        return cls(
            configuration="3d9",
            crystal_field_ev=cf,
            zeta_3d_ev=0.0,
            zeta_2p_ev=zeta_2p_ev,
            edge_energy_ev=edge_energy_ev,
            gamma_ev=gamma_ev,
            zeeman_splitting_ev=0.0,  # Exact zero-field selection rules for the Kramers doublet.
            data_category="analytical_benchmark",
            parameter_source="analytical_benchmark",
            reference="Ament et al., PRL 103, 117003 (2009); Haverkort, PRL 105, 167404 (2010)",
        )

    @classmethod
    def pure_dz2(
        cls,
        edge_energy_ev: float = 853.0,
        zeta_2p_ev: float = 11.5,
        gamma_ev: float = 0.3,
        cf_gap_ev: float = 2.0,
    ) -> AtomicRIXSModel:
        """Pure 3d^9 d_{3z^2-r^2} hole model (zeta_3d = 0) for analytical selection-rule checks."""
        cf = np.diag([0.0, cf_gap_ev, cf_gap_ev, cf_gap_ev, cf_gap_ev])
        return cls(
            configuration="3d9",
            crystal_field_ev=cf,
            zeta_3d_ev=0.0,
            zeta_2p_ev=zeta_2p_ev,
            edge_energy_ev=edge_energy_ev,
            gamma_ev=gamma_ev,
            zeeman_splitting_ev=0.0,  # Exact zero-field selection rules for the Kramers doublet.
            data_category="analytical_benchmark",
            parameter_source="analytical_benchmark",
            reference="Haverkort, PRL 105, 167404 (2010)",
        )

    @classmethod
    def ni_l3_d9(cls, zeta_3d_ev: float = 0.08) -> AtomicRIXSModel:
        """Infinite-layer NdNiO2 Ni^{1+} (3d^9) L3-edge model (Lu et al., Science 2021)."""
        # Hole energies [dz2, dxz, dyz, dx2-y2, dxy] in eV
        cf = np.diag([1.4, 2.0, 2.0, 0.0, 1.8])
        return cls(
            configuration="3d9",
            crystal_field_ev=cf,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=11.5,
            edge_energy_ev=853.0,
            gamma_ev=0.30,
            data_category="published_experiment",
            parameter_source="fitted_model",
            reference="Lu et al., Science 373, 213 (2021) [NdNiO2 Ni L3-edge]",
        )

    @classmethod
    def cu_l3_d9(cls, zeta_3d_ev: float = 0.10) -> AtomicRIXSModel:
        """Cuprate Cu^{2+} (3d^9) L3-edge model (La2CuO4)."""
        cf = np.diag([1.7, 2.1, 2.1, 0.0, 1.8])
        return cls(
            configuration="3d9",
            crystal_field_ev=cf,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=13.0,
            edge_energy_ev=931.0,
            gamma_ev=0.30,
            data_category="published_experiment",
            parameter_source="fitted_model",
            reference="Braicovich et al., PRL 104, 077002 (2010) [Cu L3-edge]",
        )

    @classmethod
    def ni_l3_hybrid_eg(cls, dz2_mixing: float = 0.35, zeta_3d_ev: float = 0.08) -> AtomicRIXSModel:
        """Effective 1-hole e_g-hybridized Ni L3 model for bilayer La3Ni2O7 (Chen et al. 2024).

        Mixes d_{x^2-y^2} and d_{3z^2-r^2} holes in the ground Kramers doublet via an
        effective off-diagonal crystal-field hybridization term.
        """
        theta = np.arcsin(np.clip(np.sqrt(dz2_mixing), 0.0, 1.0))
        u_eg = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        e_eg = np.diag([1.2, 0.0])  # excited vs ground hybrid hole
        h_eg = u_eg @ e_eg @ u_eg.T
        cf = np.diag([1.2, 2.0, 2.0, 0.0, 1.8])
        cf[np.ix_([0, 3], [0, 3])] = h_eg
        return cls(
            configuration="3d9",
            crystal_field_ev=cf,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=11.5,
            edge_energy_ev=853.0,
            gamma_ev=0.35,
            data_category="published_experiment",
            parameter_source="fitted_model",
            reference="Chen et al., Nat. Commun. 15, 9597 (2024) [effective eg hole approximation]",
        )

    @classmethod
    def ni_l3_d8(cls, U_dd_ev: float = 6.0, JH_dd_ev: float = 0.8, zeta_3d_ev: float = 0.08) -> AtomicRIXSModel:
        """High-spin Ni^{2+} (3d^8, S=1) L3-edge model."""
        cf = np.diag([0.2, 1.5, 1.5, 0.0, 1.4])
        return cls(
            configuration="3d8",
            crystal_field_ev=cf,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=11.5,
            edge_energy_ev=853.0,
            gamma_ev=0.35,
            U_dd_ev=U_dd_ev,
            JH_dd_ev=JH_dd_ev,
            data_category="published_experiment",
            parameter_source="fitted_model",
            reference="Atomic 3d^8 Ni2+ multiplet reference",
        )

    @classmethod
    def from_edrixs_params(cls, params: dict[str, Any]) -> AtomicRIXSModel:
        """Construct AtomicRIXSModel from an EDRIXS-compatible parameter dictionary."""
        return cls(
            configuration=params.get("configuration", "3d9"),
            crystal_field_ev=np.asarray(params["crystal_field_ev"], dtype=np.complex128),
            zeta_3d_ev=float(params.get("zeta_3d_ev", 0.08)),
            zeta_2p_ev=float(params.get("zeta_2p_ev", 11.5)),
            edge_energy_ev=float(params.get("edge_energy_ev", 853.0)),
            gamma_ev=float(params.get("gamma_ev", 0.30)),
            U_dd_ev=float(params.get("U_dd_ev", 6.0)),
            JH_dd_ev=float(params.get("JH_dd_ev", 0.8)),
            data_category=params.get("data_category", "dft_computed"),
            parameter_source=params.get("parameter_source", "ab_initio"),
            reference=params.get("reference", "EDRIXS-compatible parameter set"),
        )
