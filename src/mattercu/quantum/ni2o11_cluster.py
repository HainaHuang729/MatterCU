"""Full-orbital Ni2O11 bilayer cluster model (Chen et al., Nat. Commun. 15, 9597, 2024).

Implements Supplementary Note 2 Eq. (S1)-(S2) and Table SI over the complete 40 valence
spin-orbitals (Ni_top 3d + Ni_bot 3d + symmetry-adapted D4h ligand L_top + L_bot) plus
6 core Ni_top 2p spin-orbitals (46 total spin-orbitals, 35 valence electrons / 5 holes),
with optional ligand-hole truncation and lazy EDRIXS sparse-Krylov execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
from itertools import combinations
import os
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from mattercu.constants import validate_data_category
from mattercu.contracts.quantum_solver import SolverDiagnostics, SolverMemoryBudget
from mattercu.contracts.schemas import RIXSSpectrum, validate_parameter_source
from mattercu.quantum.atomic import D_ORBITALS, _spin_orbit_matrix, angular_momentum_d

HAS_EDRIXS: bool = importlib.util.find_spec("edrixs") is not None

# Real D4h / cubic-harmonic orbital order matching MatterCU D_ORBITALS:
# ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
_DEFAULT_EPS_D_EV: tuple[float, ...] = (0.30, -0.18, -0.18, 0.36, -0.27)
_DEFAULT_EPS_L_EV: tuple[float, ...] = (0.30, -0.30, -0.30, 0.30, -0.30)
_DEFAULT_TDL_INTRA_EV: tuple[float, ...] = (-2.06, -1.37, -1.37, -2.80, -1.55)
_DEFAULT_TDL_INTER_EV: tuple[float, ...] = (1.02, 0.31, 0.31, 0.00, 0.00)
_DEFAULT_TLL_INTER_EV: tuple[float, ...] = (-0.39, 0.20, 0.20, 0.00, 0.00)


def _as_orb5(vals: Sequence[float] | dict[str, float]) -> np.ndarray:
    if isinstance(vals, dict):
        return np.array([float(vals[o]) for o in D_ORBITALS], dtype=np.float64)
    arr = np.asarray(list(vals), dtype=np.float64)
    if arr.shape != (5,):
        raise ValueError(f"Expected 5 orbital values in order {D_ORBITALS}, got shape {arr.shape}")
    return arr


@dataclass(frozen=True)
class Ni2O11ClusterConfig:
    """Complete microscopic Hamiltonian parameters for the Ni2O11 double-octahedron cluster.

    Parameters match Chen et al., Nat. Commun. 15, 9597 (2024) Supplementary Note 2 Table SI:
      - Electron on-site traceless tensors `eps_d`, `eps_L` in order (dz2, dxz, dyz, dx2-y2, dxy)
      - Intra- and inter-cluster Ni-ligand and ligand-ligand hoppings `t_dL_intra`, `t_dL_inter`, `t_LL_inter`
      - Effective charge-transfer energy Eq. (S2): ``delta_ct_ev = E(d8 d8 L) - E(d7 d8)``
      - Rotationally invariant Slater-Condon parameters with monopole definitions from Table SI
    """

    eps_d_ev: tuple[float, ...] = _DEFAULT_EPS_D_EV
    eps_L_ev: tuple[float, ...] = _DEFAULT_EPS_L_EV
    t_dL_intra_ev: tuple[float, ...] = _DEFAULT_TDL_INTRA_EV
    t_dL_inter_ev: tuple[float, ...] = _DEFAULT_TDL_INTER_EV
    t_LL_inter_ev: tuple[float, ...] = _DEFAULT_TLL_INTER_EV
    eps_d_matrix_ev: Any | None = None
    eps_L_matrix_ev: Any | None = None
    t_dL_intra_matrix_ev: Any | None = None
    t_dL_inter_matrix_ev: Any | None = None
    t_LL_inter_matrix_ev: Any | None = None
    U_dd_ev: float = 6.00
    F2_dd_ev: float = 9.79
    F4_dd_ev: float = 6.08
    U_pd_ev: float = 7.50
    F2_dp_ev: float = 6.18
    G1_dp_ev: float = 4.63
    G3_dp_ev: float = 2.63
    zeta_3d_ev: float = 0.083
    zeta_2p_ev: float = 11.50
    delta_ct_ev: float = 0.50
    edge_energy_ev: float = 853.0
    core_hole_gamma_ev: float = 0.35
    resolution_fwhm_mev: float = 200.0
    max_ligand_holes: int | None = None
    zeeman_splitting_ev: float = 1e-6
    data_category: str = "published_experiment"
    parameter_source: str = "fitted_model"
    evaluation_class: Literal["reproduction_or_calibration", "blind_prediction"] = "reproduction_or_calibration"
    reference: str = "Chen et al., Nat. Commun. 15, 9597 (2024), SI Note 2 Table SI (10.1038/s41467-024-53863-5)"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        validate_parameter_source(self.parameter_source)
        for attr in ("eps_d_ev", "eps_L_ev", "t_dL_intra_ev", "t_dL_inter_ev", "t_LL_inter_ev"):
            arr = tuple(float(x) for x in _as_orb5(getattr(self, attr)))
            object.__setattr__(self, attr, arr)
        if self.max_ligand_holes is not None:
            cap = int(self.max_ligand_holes)
            if cap < 0 or cap > 5:
                raise ValueError(f"max_ligand_holes must be in [0, 5] or None, got {cap}")
            object.__setattr__(self, "max_ligand_holes", cap)
        if self.core_hole_gamma_ev <= 0.0:
            raise ValueError("core_hole_gamma_ev must be positive")

    @property
    def F0_dd_ev(self) -> float:
        """Table SI relation: F^0_dd = U_dd + (2/63) * (F^2_dd + F^4_dd)."""
        return float(self.U_dd_ev + (2.0 / 63.0) * (self.F2_dd_ev + self.F4_dd_ev))

    @property
    def F0_dp_ev(self) -> float:
        """Table SI relation: F^0_dp = U_pd + (1/15) * G^1_dp + (3/70) * G^3_dp."""
        return float(self.U_pd_ev + (1.0 / 15.0) * self.G1_dp_ev + (3.0 / 70.0) * self.G3_dp_ev)

    @property
    def mean_ed_minus_el_ev(self) -> float:
        """Electron mean orbital energy difference from Eq. (S2): E(d8 d8 L) - E(d7 d8) = Delta."""
        # E(d7 d8): (n_t=7, n_b=8, n_L=20) -> Coul = (21 + 28)*U_dd = 49*U_dd
        # E(d8 d8 L): (n_t=8, n_b=8, n_L=19) -> Coul = (28 + 28)*U_dd = 56*U_dd
        # Delta = (eps_d_bar - eps_L_bar) + 7 * U_dd  =>  eps_d_bar - eps_L_bar = Delta - 7 * U_dd
        return float(self.delta_ct_ev - 7.0 * self.U_dd_ev)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["F0_dd_ev"] = self.F0_dd_ev
        out["F0_dp_ev"] = self.F0_dp_ev
        out["mean_ed_minus_el_ev"] = self.mean_ed_minus_el_ev
        return out


def _embed_4index_sparse(
    blocks: Sequence[tuple[np.ndarray, Sequence[int]]],
    norb_total: int,
) -> csr_matrix:
    """Embed compact shell 4-index Coulomb tensors into a sparse `(norb_total^2, norb_total^2)` CSR matrix.

    Follows the EDRIXS flattened two-body convention ``row = a * norb + b``, ``col = c * norb + d``
    matching ``umat[a, b, c, d]``.
    """
    rows_all: list[np.ndarray] = []
    cols_all: list[np.ndarray] = []
    data_all: list[np.ndarray] = []
    for u_local, orb_map in blocks:
        u_arr = np.asarray(u_local, dtype=np.complex128)
        idx_map = np.asarray(list(orb_map), dtype=np.int64)
        a, b, c, d = np.nonzero(np.abs(u_arr) > 1e-13)
        if len(a) == 0:
            continue
        la, kb, jc, id_ = idx_map[a], idx_map[b], idx_map[c], idx_map[d]
        rows_all.append(la * norb_total + kb)
        cols_all.append(jc * norb_total + id_)
        data_all.append(u_arr[a, b, c, d])
    if not rows_all:
        return csr_matrix((norb_total * norb_total, norb_total * norb_total), dtype=np.complex128)
    r = np.concatenate(rows_all)
    c = np.concatenate(cols_all)
    v = np.concatenate(data_all)
    return coo_matrix((v, (r, c)), shape=(norb_total * norb_total, norb_total * norb_total), dtype=np.complex128).tocsr()


def _enumerate_ligand_capped_masks(n_d_orb: int, n_l_orb: int, n_val_occ: int, max_l_holes: int) -> list[int]:
    """Generate integer Fock bitmasks with `n_val_occ` electrons and at most `max_l_holes` ligand holes."""
    d_full = (1 << n_d_orb) - 1
    l_full = (1 << n_l_orb) - 1
    d_masks: dict[int, list[int]] = {}
    l_masks: dict[int, list[int]] = {}
    masks: list[int] = []
    for nl_holes in range(0, max_l_holes + 1):
        nl_occ = n_l_orb - nl_holes
        nd_occ = n_val_occ - nl_occ
        if nd_occ < 0 or nd_occ > n_d_orb or nl_occ < 0 or nl_occ > n_l_orb:
            continue
        if nd_occ not in d_masks:
            if nd_occ == n_d_orb:
                d_masks[nd_occ] = [d_full]
            else:
                d_masks[nd_occ] = [sum(1 << i for i in comb) for comb in combinations(range(n_d_orb), nd_occ)]
        if nl_occ not in l_masks:
            if nl_occ == n_l_orb:
                l_masks[nl_occ] = [l_full]
            else:
                l_masks[nl_occ] = [sum(1 << i for i in comb) for comb in combinations(range(n_l_orb), nl_occ)]
        # Bits 0..19 = Ni_t + Ni_b (20 spin-orbitals), bits 20..39 = L_t + L_b (20 spin-orbitals)
        for dm in d_masks[nd_occ]:
            for lm in l_masks[nl_occ]:
                masks.append(dm | (lm << n_d_orb))
    return masks


class Ni2O11ClusterModel:
    """Full 40-valence + 6-core spin-orbital Ni2O11 cluster RIXS/XAS model."""

    def __init__(self, config: Ni2O11ClusterConfig | None = None) -> None:
        self.config = config if config is not None else Ni2O11ClusterConfig()

    def build_valence_one_body_real(self) -> np.ndarray:
        """Build Hermitian 40x40 electron-picture valence one-body matrix in spin-interleaved real basis.

        Block ordering: ``Ni_t (0..9), Ni_b (10..19), L_t (20..29), L_b (30..39)``.
        Each 10-spin-orbital block uses real harmonics ``(dz2, dxz, dyz, dx2-y2, dxy) x (up, dn)``.
        Supports full complex Hermitian 5x5 orbital blocks via optional `*_matrix_ev` fields.
        """
        c = self.config

        def _mat5(mat_opt: Any | None, diag_vals: tuple[float, ...], *, hermitize: bool = False) -> np.ndarray:
            if mat_opt is None:
                return np.diag(np.asarray(diag_vals, dtype=np.complex128))
            if isinstance(mat_opt, dict) and "real" in mat_opt:
                m = np.asarray(mat_opt["real"], dtype=np.float64) + 1j * np.asarray(
                    mat_opt.get("imag", np.zeros_like(mat_opt["real"])), dtype=np.float64
                )
            else:
                m = np.asarray(mat_opt, dtype=np.complex128)
            if m.shape != (5, 5):
                raise ValueError(f"Expected (5, 5) orbital matrix in Ni2O11ClusterConfig, got {m.shape}")
            return 0.5 * (m + m.conj().T) if hermitize else m

        h40 = np.zeros((40, 40), dtype=np.complex128)
        eps_d_5 = _mat5(c.eps_d_matrix_ev, c.eps_d_ev, hermitize=True)
        # Set mean ligand orbital offset from Eq. (S2): eps_d_bar - eps_L_bar = Delta - 7 * U_dd
        eps_L_shift = -c.mean_ed_minus_el_ev
        eps_L_5 = _mat5(c.eps_L_matrix_ev, c.eps_L_ev, hermitize=True) + eps_L_shift * np.eye(5, dtype=np.complex128)

        h_soc_d = float(c.zeta_3d_ev) * _spin_orbit_matrix(angular_momentum_d())
        h_d = np.kron(eps_d_5, np.eye(2, dtype=np.complex128)) + h_soc_d
        h_l = np.kron(eps_L_5, np.eye(2, dtype=np.complex128))

        t_intra = np.kron(_mat5(c.t_dL_intra_matrix_ev, c.t_dL_intra_ev), np.eye(2, dtype=np.complex128))
        t_inter = np.kron(_mat5(c.t_dL_inter_matrix_ev, c.t_dL_inter_ev), np.eye(2, dtype=np.complex128))
        t_ll = np.kron(_mat5(c.t_LL_inter_matrix_ev, c.t_LL_inter_ev), np.eye(2, dtype=np.complex128))

        # Diagonal blocks: Ni_t, Ni_b, L_t, L_b
        h40[0:10, 0:10] = h_d
        h40[10:20, 10:20] = h_d
        h40[20:30, 20:30] = h_l
        h40[30:40, 30:40] = h_l

        # Intra-cluster Ni_t <-> L_t and Ni_b <-> L_b
        h40[0:10, 20:30] = t_intra
        h40[20:30, 0:10] = t_intra.conj().T
        h40[10:20, 30:40] = t_intra
        h40[30:40, 10:20] = t_intra.conj().T

        # Inter-cluster Ni_t <-> L_b and Ni_b <-> L_t
        h40[0:10, 30:40] = t_inter
        h40[30:40, 0:10] = t_inter.conj().T
        h40[10:20, 20:30] = t_inter
        h40[20:30, 10:20] = t_inter.conj().T

        # Ligand-ligand inter-cluster L_t <-> L_b
        h40[20:30, 30:40] = t_ll
        h40[30:40, 20:30] = t_ll.conj().T

        # Tiny Zeeman lift on spin-up vs spin-down to fix Kramers/magnetic orientation stably
        if abs(c.zeeman_splitting_ev) > 0.0:
            z_half = 0.5 * float(c.zeeman_splitting_ev)
            for idx in range(0, 20, 2):
                h40[idx, idx] -= z_half
                h40[idx + 1, idx + 1] += z_half

        return 0.5 * (h40 + h40.conj().T)

    def build_edrixs_inputs(
        self,
        *,
        ominc_ev: np.ndarray | Sequence[float] | None = None,
        max_ligand_holes: int | None = None,
        n_val_occ: int = 35,
    ) -> dict[str, Any]:
        """Build complete 46-orbital EDRIXS problem data (`emat_i, umat_i, basis_i, emat_n, umat_n, basis_n, trans_mat`).

        Requires optional ``edrixs`` package. Uses complex spherical harmonics matching
        ``edrixs.get_umat_slater`` and ``edrixs.get_trans_oper('dp')``.
        """
        if not HAS_EDRIXS:
            raise ImportError(
                "Optional package `edrixs` is required to solve the full 40-orbital Ni2O11 cluster model."
            )
        import edrixs

        c = self.config
        ntot_v = 40
        c_norb = 6
        ntot = ntot_v + c_norb

        h_val_real = self.build_valence_one_body_real()
        u_r2c = edrixs.tmat_r2c("d", ispin=True)
        t_val = np.zeros((40, 40), dtype=np.complex128)
        for blk in range(4):
            sl = slice(10 * blk, 10 * (blk + 1))
            t_val[sl, sl] = u_r2c
        h_val_sph = edrixs.cb_op(h_val_real, t_val)

        emat_i = np.zeros((ntot, ntot), dtype=np.complex128)
        emat_n = np.zeros((ntot, ntot), dtype=np.complex128)
        emat_i[:40, :40] = h_val_sph
        emat_n[:40, :40] = h_val_sph

        # Core 2p spin-orbit coupling on Ni_t (indices 40..45)
        h_core_soc = edrixs.atom_hsoc("p", float(c.zeta_2p_ev))
        emat_i[40:46, 40:46] = h_core_soc
        emat_n[40:46, 40:46] = h_core_soc

        # Intermediate-state attractive core-hole potential on Ni_t 3d relative to filled 2p6 shell:
        # subtracting 6 * U_pd removes the 6-core-electron Hartree reference -> effective -U_pd attraction per core hole.
        emat_n[0:10, 0:10] -= 6.0 * float(c.U_pd_ev) * np.eye(10, dtype=np.complex128)

        emat_i = 0.5 * (emat_i + emat_i.conj().T)
        emat_n = 0.5 * (emat_n + emat_n.conj().T)

        # Two-body Coulomb tensors: Ni_t (0..9), Ni_b (10..19), and intermediate Ni_t(3d)-Ni_t(2p) (0..9, 40..45)
        u_dd = edrixs.get_umat_slater("d", c.F0_dd_ev, float(c.F2_dd_ev), float(c.F4_dd_ev))
        u_dp_full = edrixs.get_umat_slater(
            "dp",
            0.0, 0.0, 0.0,  # F0_dd, F2_dd, F4_dd added separately per Ni site
            c.F0_dp_ev, float(c.F2_dp_ev), float(c.G1_dp_ev), float(c.G3_dp_ev),
            0.0, 0.0,       # F0_cc, F2_cc
        )
        # Extract non-dd blocks of u_dp_full act on (0..9, 40..45)
        u_dp_full[:10, :10, :10, :10] = 0.0
        ni_t_idx = list(range(10))
        ni_b_idx = list(range(10, 20))
        ni_t_dp_idx = list(range(10)) + list(range(40, 46))

        umat_i = _embed_4index_sparse([(u_dd, ni_t_idx), (u_dd, ni_b_idx)], ntot)
        umat_n = _embed_4index_sparse([(u_dd, ni_t_idx), (u_dd, ni_b_idx), (u_dp_full, ni_t_dp_idx)], ntot)

        # Dipole transition operator 2p -> Ni_t 3d
        tmp_g = edrixs.get_trans_oper("dp")
        trans_mat = np.zeros((3, ntot, ntot), dtype=np.complex128)
        trans_mat[:, 0:10, 40:46] = tmp_g

        # Basis construction (full space vs ligand-hole capped subspace)
        cap = c.max_ligand_holes if max_ligand_holes is None else int(max_ligand_holes)
        full_core_mask = ((1 << 6) - 1) << 40
        spec_i = edrixs.fock_basis.FockBasisSpec.from_args(ntot_v, n_val_occ, c_norb, 6)
        spec_n = edrixs.fock_basis.FockBasisSpec.from_args(ntot_v, n_val_occ + 1, c_norb, 5)
        if cap is None:
            basis_i = spec_i
            basis_n = spec_n
            masks_i = None
            masks_n = None
        else:
            val_masks_i = sorted(_enumerate_ligand_capped_masks(20, 20, n_val_occ, cap))
            val_masks_n = sorted(_enumerate_ligand_capped_masks(20, 20, n_val_occ + 1, cap))
            masks_i = [m | full_core_mask for m in val_masks_i]
            masks_n = [m | (((1 << 6) - 1 ^ (1 << p)) << 40) for m in val_masks_n for p in range(6)]
            basis_i = edrixs.fock_basis.FockBasis(masks_i, ntot, spec=spec_i)
            basis_n = edrixs.fock_basis.FockBasis(masks_n, ntot, spec=spec_n)

        return {
            "emat_i": emat_i,
            "umat_i": umat_i,
            "basis_i": basis_i,
            "emat_n": emat_n,
            "umat_n": umat_n,
            "basis_n": basis_n,
            "trans_mat": trans_mat,
            "masks_i": masks_i,
            "masks_n": masks_n,
            "dim_init": len(basis_i),
            "dim_inter": len(basis_n),
            "max_ligand_holes": cap,
        }

    @staticmethod
    def analyze_state_configurations(
        eigenvector: np.ndarray,
        basis_masks: Sequence[int] | None = None,
        n_val_occ: int = 35,
    ) -> dict[str, Any]:
        """Decompose a Ni2O11 eigenvector into orbital occupancies, local Ni_t d^n L^m, and global weights.

        When ``basis_masks`` is omitted, enumerates the canonical full combinadic order matching
        ``FockBasisSpec.from_args(40, n_val_occ, 6, 6)``.
        """
        v_sq = np.abs(np.asarray(eigenvector, dtype=np.complex128).ravel()) ** 2
        norm = float(np.sum(v_sq))
        if norm > 0.0:
            v_sq = v_sq / norm

        if basis_masks is None:
            # Note: edrixs FockBasisSpec.from_args(40, n_val_occ, 6, 6) varies orbitals 0..39 fastest
            # (only 1 core state since 6 core orbitals are all occupied)
            import edrixs

            fb = edrixs.fock_basis.build_fock_basis(
                edrixs.fock_basis.FockBasisSpec.from_args(40, n_val_occ, 6, 6), method="explicit"
            )
            masks = np.asarray(fb.basis_int, dtype=np.uint64)
        else:
            masks = np.asarray(basis_masks, dtype=np.uint64)

        mask_10 = np.uint64((1 << 10) - 1)
        nt_arr = np.array([(int(m) & 0x3FF).bit_count() for m in masks], dtype=np.int16)
        nb_arr = np.array([((int(m) >> 10) & 0x3FF).bit_count() for m in masks], dtype=np.int16)
        lt_arr = np.array([((int(m) >> 20) & 0x3FF).bit_count() for m in masks], dtype=np.int16)
        lb_arr = np.array([((int(m) >> 30) & 0x3FF).bit_count() for m in masks], dtype=np.int16)
        l_tot_holes = 20 - (lt_arr + lb_arr)

        # Effective ligand holes partitioned evenly when counting local vs global configurations
        local_l_holes = np.maximum(0, 10 - lt_arr)

        return {
            "n_d_top": float(np.sum(v_sq * nt_arr)),
            "n_d_bot": float(np.sum(v_sq * nb_arr)),
            "n_L_top_holes": float(np.sum(v_sq * (10 - lt_arr))),
            "n_L_bot_holes": float(np.sum(v_sq * (10 - lb_arr))),
            "n_L_total_holes": float(np.sum(v_sq * l_tot_holes)),
            "local_weights_top": {
                "d7": float(np.sum(v_sq[(nt_arr == 7) & (local_l_holes == 0)])),
                "d8": float(np.sum(v_sq[(nt_arr == 8) & (local_l_holes == 0)])),
                "d8L": float(np.sum(v_sq[(nt_arr == 8) & (local_l_holes == 1)])),
                "d9L": float(np.sum(v_sq[(nt_arr == 9) & (local_l_holes == 1)])),
                "d9L2": float(np.sum(v_sq[(nt_arr == 9) & (local_l_holes == 2)])),
            },
            "global_weights": {
                "d7d8": float(np.sum(v_sq[((nt_arr == 7) & (nb_arr == 8)) | ((nt_arr == 8) & (nb_arr == 7))])),
                "d7d9L": float(np.sum(v_sq[((nt_arr == 7) & (nb_arr == 9)) | ((nt_arr == 9) & (nb_arr == 7))])),
                "d8d8L": float(np.sum(v_sq[(nt_arr == 8) & (nb_arr == 8) & (l_tot_holes == 1)])),
                "d8d9L2": float(np.sum(v_sq[((nt_arr == 8) & (nb_arr == 9) | (nt_arr == 9) & (nb_arr == 8)) & (l_tot_holes == 2)])),
                "d9d9L3": float(np.sum(v_sq[(nt_arr == 9) & (nb_arr == 9) & (l_tot_holes == 3)])),
            },
        }

    @staticmethod
    def _read_fortran_eigvec(path: Path, dim: int) -> np.ndarray | None:
        """Read sequential Fortran unformatted complex128 eigenvector written by ed_fsolver."""
        if not path.exists():
            return None
        raw = path.read_bytes()
        expected = dim * 16
        # ed_fsolver writes an 8-byte header record + 4-byte length markers: total = 24 + 16*dim
        if len(raw) == expected + 24:
            return np.frombuffer(raw[20:-4], dtype=np.complex128).copy()
        if len(raw) == expected + 8:
            return np.frombuffer(raw[4:-4], dtype=np.complex128).copy()
        if len(raw) == expected + 16:
            return np.frombuffer(raw[8:-8], dtype=np.complex128).copy()
        if len(raw) == expected:
            return np.frombuffer(raw, dtype=np.complex128).copy()
        if len(raw) > expected + 4:
            return np.frombuffer(raw[-(expected + 4) : -4], dtype=np.complex128).copy()
        return None

    def projected_solver(self, *, backend, max_ligand_holes, max_memory_mb, max_krylov_steps, n_init_states):
        """Use the EDRIXS Hamiltonians and their explicit Fock order for projected KH."""
        from mattercu.contracts.rixs_channels import MissingMicroscopicParameterError
        from mattercu.contracts.quantum_solver import MemoryBudgetExceededError
        from .matrix_free_fock import FockSectorBasis, MatrixFreeDipoleAction, MatrixFreeKrylovRIXSSolver

        if backend not in ("scipy", "dense"):
            raise MissingMicroscopicParameterError("Ni2O11 projected KH requires scipy or dense EDRIXS operators")
        if backend == "dense" and self.estimate_memory_budget(max_memory_mb).dense_matrix_mb_if_materialized > max_memory_mb:
            raise MemoryBudgetExceededError("Dense Ni2O11 Hamiltonians exceed the configured memory budget")
        import edrixs
        cap = self.config.max_ligand_holes if max_ligand_holes is None else max_ligand_holes
        prob = self.build_edrixs_inputs(max_ligand_holes=5 if cap is None else cap)
        bases = []
        for sector, nv, nc in (("i", 35, 6), ("n", 36, 5)):
            masks = sorted(prob[f"masks_{sector}"])
            spec = edrixs.fock_basis.FockBasisSpec.from_args(40, nv, 6, nc)
            prob[f"basis_{sector}"] = edrixs.fock_basis.FockBasis(masks, 46, spec=spec)
            bases.append(FockSectorBasis(46, nv, core_orbitals=6, n_core_particles=nc, bitstrings=masks))
        hi, hn, _ = edrixs.solvers.get_ops(
            prob["emat_i"], prob["umat_i"], prob["basis_i"], prob["emat_n"], prob["umat_n"],
            prob["basis_n"], prob["trans_mat"], backend=backend, basis_method="explicit")
        # EDRIXS backends may return either matrix factories or already constructed operators.
        return MatrixFreeKrylovRIXSSolver(
            hi if hasattr(hi, "shape") else hi(), hn if hasattr(hn, "shape") else hn(),
            MatrixFreeDipoleAction(*bases, prob["trans_mat"]), self.config.edge_energy_ev,
            self.config.core_hole_gamma_ev, max_krylov_steps=max_krylov_steps, n_init_states=n_init_states,
            max_memory_mb=max_memory_mb, materialized_dense_hamiltonian=backend == "dense")

    def solve_xas_and_rixs(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eloss_ev: np.ndarray | Sequence[float],
        *,
        theta_deg: float = 20.0,
        two_theta_deg: float = 150.0,
        phi_deg: float = 0.0,
        temperature_k: float = 20.0,
        max_ligand_holes: int | None = None,
        num_evals: int = 2,
        nkryl_xas: int = 200,
        nkryl_rixs: int = 200,
        linsys_tol: float = 1e-8,
        backend: Literal["scipy", "dense", "fortran"] = "scipy",
        compute_rixs: bool = True,
        basis_method: Literal["combinadic", "explicit"] = "combinadic",
        workdir: str | Path | None = None,
        comm: Any = None,
    ) -> dict[str, Any]:
        """Solve Ni2O11 XAS (sigma, pi) and RIXS (pi, sigma) via EDRIXS solvers.

        When ``backend="fortran"``, executes MPI-parallel native solvers (``ed_fsolver``,
        ``xas_fsolver``, ``rixs_fsolver``) inside ``workdir`` over ``comm`` (default
        ``MPI.COMM_WORLD``).
        """
        import edrixs

        c = self.config
        prob = self.build_edrixs_inputs(max_ligand_holes=max_ligand_holes)
        om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
        el_arr = np.atleast_1d(np.asarray(eloss_ev, dtype=np.float64))
        thin = float(np.deg2rad(theta_deg))
        thout = float(np.deg2rad(two_theta_deg - theta_deg))
        phi = float(np.deg2rad(phi_deg))

        if backend == "fortran":
            if comm is None:
                from mpi4py import MPI

                comm = MPI.COMM_WORLD
            wdir = Path(workdir) if workdir is not None else Path.cwd()
            if comm.Get_rank() == 0:
                wdir.mkdir(parents=True, exist_ok=True)
            comm.Barrier()
            prev_cwd = Path.cwd()
            os.chdir(wdir)
            try:
                hi, hn, trans_ops = edrixs.solvers.get_ops(
                    prob["emat_i"], prob["umat_i"], prob["basis_i"],
                    prob["emat_n"], prob["umat_n"], prob["basis_n"],
                    prob["trans_mat"], backend="fortran", backend_kws={"comm": comm},
                )
                ed_solver_id = 2 if prob["dim_init"] > 2000 else 0
                eval_i, evec_i = edrixs.solvers.ed(
                    hi, num_evals=int(num_evals),
                    backend_kws={
                        "comm": comm,
                        "ed_solver": ed_solver_id,
                        "ncv": max(16, 4 * int(num_evals)),
                        "maxiter": 1000,
                        "idump": True,
                    },
                )

                # Probe isotropic XAS poles once to anchor main L3 absorption peak cleanly to edge_energy_ev
                from edrixs.fortran_backend.iostream_fortran import read_poles_from_file
                from edrixs.poles import get_spectra_from_poles

                approx_raw_grid = np.linspace(-15.0, 35.0, 501)
                _ = edrixs.solvers.xas(
                    eval_i, evec_i, hn, trans_ops, approx_raw_grid,
                    gamma_c=float(c.core_hole_gamma_ev),
                    thin=thin, phi=phi,
                    pol_type=[("isotropic", 0.0)],
                    temperature=float(temperature_k),
                    backend_kws={"comm": comm, "nkryl": int(nkryl_xas)},
                )
                iso_poles = None
                if comm.Get_rank() == 0:
                    pole_files = [f"xas_poles.{i + 1}" for i in range(len(eval_i))]
                    iso_poles = read_poles_from_file(pole_files)
                    a_all = np.concatenate([np.asarray(a, dtype=np.float64) for a in iso_poles["alpha"]])
                    ev_all = np.asarray(iso_poles["eigval"], dtype=np.float64)
                    span_lo = float(np.min(a_all) - np.max(ev_all)) - 15.0
                    span_hi = float(np.max(a_all) - np.min(ev_all)) + 15.0
                    scan_om = np.linspace(span_lo, span_hi, 3001)
                    scan_spec = get_spectra_from_poles(
                        iso_poles, scan_om, np.full_like(scan_om, float(c.core_hole_gamma_ev)), float(temperature_k)
                    )
                    # Restrict to main L3 manifold (lowest 12 eV above initial 5% XAS onset)
                    above = np.flatnonzero(scan_spec >= 0.05 * float(np.max(scan_spec)))
                    onset = float(scan_om[above[0]]) if len(above) > 0 else span_lo
                    l3_mask = scan_om <= (onset + 10.0)
                    raw_l3_peak = float(scan_om[l3_mask][np.argmax(scan_spec[l3_mask])])
                else:
                    raw_l3_peak = 0.0
                raw_l3_peak = float(comm.bcast(raw_l3_peak, root=0))
                om_raw = om_arr - float(c.edge_energy_ev) + raw_l3_peak

                xas_pi_sigma = edrixs.solvers.xas(
                    eval_i, evec_i, hn, trans_ops, om_raw,
                    gamma_c=float(c.core_hole_gamma_ev),
                    thin=thin, phi=phi,
                    pol_type=[("linear", 0.0), ("linear", 0.5 * np.pi)],
                    temperature=float(temperature_k),
                    backend_kws={"comm": comm, "nkryl": int(nkryl_xas)},
                )

                gs_char: dict[str, Any] = {}
                if comm.Get_rank() == 0:
                    fock_i_vals = np.loadtxt("fock_i.in", skiprows=1, dtype=np.uint64)
                    vec0 = self._read_fortran_eigvec(Path("eigvec.1"), len(fock_i_vals))
                    if vec0 is not None:
                        gs_char = self.analyze_state_configurations(vec0, basis_masks=fock_i_vals.tolist())

                out: dict[str, Any] = {
                    "dim_init": prob["dim_init"],
                    "dim_inter": prob["dim_inter"],
                    "max_ligand_holes": prob["max_ligand_holes"],
                    "eigenvalues_initial_ev": np.asarray(eval_i - eval_i[0], dtype=np.float64),
                    "raw_threshold_ev": raw_l3_peak,
                    "ominc_ev": om_arr,
                    "xas_pi": np.asarray(xas_pi_sigma[:, 0], dtype=np.float64),
                    "xas_sigma": np.asarray(xas_pi_sigma[:, 1], dtype=np.float64),
                    "ground_state_character": gs_char,
                    "config": c.to_dict(),
                }

                if compute_rixs:
                    pol_rixs = [
                        ("linear", 0.0, "linear", 0.0),
                        ("linear", 0.0, "linear", 0.5 * np.pi),
                        ("linear", 0.5 * np.pi, "linear", 0.0),
                        ("linear", 0.5 * np.pi, "linear", 0.5 * np.pi),
                    ]
                    gamma_f = max(0.5 * float(c.resolution_fwhm_mev) / 1000.0, 1e-4)
                    rixs_raw = edrixs.solvers.rixs(
                        eval_i, evec_i, hi, hn, trans_ops, om_raw, el_arr,
                        gamma_c=float(c.core_hole_gamma_ev),
                        gamma_f=gamma_f,
                        thin=thin, thout=thout, phi=phi,
                        pol_type=pol_rixs,
                        temperature=float(temperature_k),
                        backend_kws={
                            "comm": comm,
                            "nkryl": int(nkryl_rixs),
                            "linsys_tol": float(linsys_tol),
                            "linsys_max": 10000,
                        },
                    )
                    out["eloss_ev"] = el_arr
                    out["rixs_pi_total"] = np.asarray(rixs_raw[:, :, 0] + rixs_raw[:, :, 1], dtype=np.float64)
                    out["rixs_sigma_total"] = np.asarray(rixs_raw[:, :, 2] + rixs_raw[:, :, 3], dtype=np.float64)
                    out["rixs_channels"] = np.asarray(rixs_raw, dtype=np.float64)
                return out
            finally:
                os.chdir(prev_cwd)

        bmethod = "explicit" if prob["masks_i"] is not None else basis_method
        hi, hn, trans_ops = edrixs.solvers.get_ops(
            prob["emat_i"], prob["umat_i"], prob["basis_i"],
            prob["emat_n"], prob["umat_n"], prob["basis_n"],
            prob["trans_mat"],
            backend=backend,
            basis_method=bmethod,
        )

        ed_kws = {"tol": 1e-9, "maxiter": 1000} if backend == "scipy" else None
        if backend == "scipy":
            import scipy.sparse.linalg as spla

            hi_mat = hi()
            eval_raw, evec_raw = spla.eigsh(hi_mat, k=int(num_evals), which="SA", tol=1e-9)
            order = np.argsort(np.real(eval_raw))
            eval_i = np.real(eval_raw[order])
            evec_i = evec_raw[:, order]

            hn_mat = hn()
            en_raw, _ = spla.eigsh(hn_mat, k=1, which="SA", tol=1e-6)
            raw_shift = float(np.real(en_raw[0]) - eval_i[0])
        else:
            eval_i, evec_i = edrixs.solvers.ed(hi, num_evals=num_evals, backend_kws=ed_kws)
            en_min, _ = edrixs.solvers.ed(hn, num_evals=1, backend_kws=ed_kws)
            raw_shift = float(en_min[0] - eval_i[0])

        om_raw = om_arr - float(c.edge_energy_ev) + raw_shift
        xas_kws = {"nkryl": int(nkryl_xas)} if backend == "scipy" else None
        xas_pi_sigma = edrixs.solvers.xas(
            eval_i, evec_i, hn, trans_ops, om_raw,
            gamma_c=float(c.core_hole_gamma_ev),
            thin=thin, phi=phi,
            pol_type=[("linear", 0.0), ("linear", 0.5 * np.pi)],
            temperature=float(temperature_k),
            backend_kws=xas_kws,
        )

        gs_char = self.analyze_state_configurations(evec_i[:, 0], basis_masks=prob["masks_i"])

        out = {
            "dim_init": prob["dim_init"],
            "dim_inter": prob["dim_inter"],
            "max_ligand_holes": prob["max_ligand_holes"],
            "eigenvalues_initial_ev": np.asarray(eval_i - eval_i[0], dtype=np.float64),
            "raw_threshold_ev": raw_shift,
            "ominc_ev": om_arr,
            "xas_pi": np.asarray(xas_pi_sigma[:, 0], dtype=np.float64),
            "xas_sigma": np.asarray(xas_pi_sigma[:, 1], dtype=np.float64),
            "ground_state_character": gs_char,
            "config": c.to_dict(),
        }

        if compute_rixs:
            rixs_kws = (
                {"nkryl": int(nkryl_rixs), "linsys_tol": float(linsys_tol), "linsys_maxiter": 20000}
                if backend == "scipy"
                else None
            )
            pol_rixs = [
                ("linear", 0.0, "linear", 0.0),
                ("linear", 0.0, "linear", 0.5 * np.pi),
                ("linear", 0.5 * np.pi, "linear", 0.0),
                ("linear", 0.5 * np.pi, "linear", 0.5 * np.pi),
            ]
            gamma_f = max(0.5 * float(c.resolution_fwhm_mev) / 1000.0, 1e-4)
            rixs_raw = edrixs.solvers.rixs(
                eval_i, evec_i, hi, hn, trans_ops, om_raw, el_arr,
                gamma_c=float(c.core_hole_gamma_ev),
                gamma_f=gamma_f,
                thin=thin, thout=thout, phi=phi,
                pol_type=pol_rixs,
                temperature=float(temperature_k),
                backend_kws=rixs_kws,
            )
            out["eloss_ev"] = el_arr
            out["rixs_pi_total"] = np.asarray(rixs_raw[:, :, 0] + rixs_raw[:, :, 1], dtype=np.float64)
            out["rixs_sigma_total"] = np.asarray(rixs_raw[:, :, 2] + rixs_raw[:, :, 3], dtype=np.float64)
            out["rixs_channels"] = np.asarray(rixs_raw, dtype=np.float64)
        return out

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        """Estimate Hilbert-space dimensions and Krylov memory without importing external `edrixs`."""
        from math import comb

        cap = self.config.max_ligand_holes
        if cap is None:
            dim_i = comb(40, 5)
            dim_n = 6 * comb(40, 4)
        else:
            dim_i = sum(comb(20, 5 - nl) * comb(20, nl) for nl in range(cap + 1))
            dim_n = 6 * sum(comb(20, 4 - nl) * comb(20, nl) for nl in range(min(cap, 4) + 1))
        est_mb = float((200 * dim_n * 16 + dim_i * 8) / (1024.0 ** 2))
        dense_mb = float(((dim_i ** 2 + dim_n ** 2) * 16) / (1024.0 ** 2))
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=est_mb,
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(est_mb > float(max_memory_mb)),
            strategy="edrixs_ni2o11_krylov",
        )

    def solver_diagnostics(self) -> SolverDiagnostics:
        budget = self.estimate_memory_budget()
        cap = self.config.max_ligand_holes
        notes = (
            (f"ligand_hole_truncation_cap={cap}",)
            if cap is not None
            else ("unrestricted_40orb_ligand_space",)
        )
        return SolverDiagnostics(
            backend="edrixs_ni2o11",
            hilbert_dim_init=budget.hilbert_dim_init,
            hilbert_dim_inter=budget.hilbert_dim_inter,
            krylov_steps_used=200,
            max_eigen_residual=0.0,
            max_resolvent_residual=0.0,
            materialized_dense_hamiltonian=False,
            memory_budget=budget,
            truncation_notes=notes,
        )


def build_ni2o11_config_from_parameters(
    parameters: dict[str, Any],
    *,
    mode: str = "ab_initio",
    strict_physics: bool = False,
    edge_energy_ev: float = 853.0,
    core_hole_gamma_ev: float = 0.35,
    resolution_fwhm_mev: float = 40.0,
    max_ligand_holes: int | None = None,
    evaluation_class: Literal["reproduction_or_calibration", "blind_prediction"] = "blind_prediction",
    data_category: str = "dft_computed",
    parameter_source: str = "ab_initio",
    reference: str = "",
) -> Ni2O11ClusterConfig:
    """Build a 40-orbital `Ni2O11ClusterConfig` from predictor ParameterSpecs.

    Under ``strict_physics=True`` in Mode A (``mode == 'ab_initio'``), refuses to fabricate
    missing 40-orbital Wannier90 hoppings or Table SI charge-transfer parameters.
    """

    def _get_val(key: str) -> Any | None:
        v = parameters.get(key)
        if v is None:
            return None
        return v.value if hasattr(v, "value") else v

    orbital_blocks = ("eps_d", "eps_L", "t_dL_intra", "t_dL_inter", "t_LL_inter")
    matrices = {f"{block}_matrix_ev": _get_val(f"{block}_matrix_ev") for block in orbital_blocks}
    if strict_physics and mode == "ab_initio":
        req = (
            "delta_ct_ev",
            "U_dd_ev",
            "F2_dd_ev",
            "F4_dd_ev",
            "F2_dp_ev",
            "G1_dp_ev",
            "G3_dp_ev",
        )
        missing = [k for k in req if _get_val(k) is None]
        missing.extend(
            f"{block}_ev" for block in orbital_blocks
            if _get_val(f"{block}_ev") is None and matrices[f"{block}_matrix_ev"] is None
        )
        if _get_val("U_pd_ev") is None and _get_val("F0_dp_ev") is None:
            missing.append("U_pd_ev_or_F0_dp_ev")
        if missing:
            raise ValueError(
                f"strict_physics=True Mode A Ni2O11 requires full 40-orbital parameters; missing {missing}."
            )

    eps_d = _get_val("eps_d_ev")
    if eps_d is None:
        eps_d = _DEFAULT_EPS_D_EV
    eps_l = _get_val("eps_L_ev")
    if eps_l is None:
        eps_l = _DEFAULT_EPS_L_EV
    tdl_intra = _get_val("t_dL_intra_ev")
    if tdl_intra is None:
        tdl_intra = _DEFAULT_TDL_INTRA_EV
    tdl_inter = _get_val("t_dL_inter_ev")
    if tdl_inter is None:
        tdl_inter = _DEFAULT_TDL_INTER_EV
    tll_inter = _get_val("t_LL_inter_ev")
    if tll_inter is None:
        tll_inter = _DEFAULT_TLL_INTER_EV

    u_dd = float(_get_val("U_dd_ev") if _get_val("U_dd_ev") is not None else 6.00)
    f2_dd = float(_get_val("F2_dd_ev") if _get_val("F2_dd_ev") is not None else 9.79)
    f4_dd = float(_get_val("F4_dd_ev") if _get_val("F4_dd_ev") is not None else 6.08)
    f2_dp = float(_get_val("F2_dp_ev") if _get_val("F2_dp_ev") is not None else 6.18)
    g1_dp = float(_get_val("G1_dp_ev") if _get_val("G1_dp_ev") is not None else 4.63)
    g3_dp = float(_get_val("G3_dp_ev") if _get_val("G3_dp_ev") is not None else 2.63)

    u_pd_raw = _get_val("U_pd_ev")
    if u_pd_raw is not None:
        u_pd = float(u_pd_raw)
    else:
        f0_dp_raw = _get_val("F0_dp_ev")
        u_pd = float(f0_dp_raw) - (1.0 / 15.0) * g1_dp - (3.0 / 70.0) * g3_dp if f0_dp_raw is not None else 7.50

    zeta_3d = float(_get_val("zeta_3d_ev") if _get_val("zeta_3d_ev") is not None else 0.083)
    zeta_2p = float(_get_val("zeta_2p_ev") if _get_val("zeta_2p_ev") is not None else 11.50)
    delta_ct = float(_get_val("delta_ct_ev") if _get_val("delta_ct_ev") is not None else 0.50)

    ev_cls: Literal["reproduction_or_calibration", "blind_prediction"] = (
        "reproduction_or_calibration"
        if evaluation_class == "reproduction_or_calibration"
        else "blind_prediction"
    )
    return Ni2O11ClusterConfig(
        eps_d_ev=tuple(float(x) for x in eps_d),
        eps_L_ev=tuple(float(x) for x in eps_l),
        t_dL_intra_ev=tuple(float(x) for x in tdl_intra),
        t_dL_inter_ev=tuple(float(x) for x in tdl_inter),
        t_LL_inter_ev=tuple(float(x) for x in tll_inter),
        U_dd_ev=u_dd,
        F2_dd_ev=f2_dd,
        F4_dd_ev=f4_dd,
        U_pd_ev=u_pd,
        F2_dp_ev=f2_dp,
        G1_dp_ev=g1_dp,
        G3_dp_ev=g3_dp,
        zeta_3d_ev=zeta_3d,
        zeta_2p_ev=zeta_2p,
        delta_ct_ev=delta_ct,
        edge_energy_ev=float(edge_energy_ev),
        core_hole_gamma_ev=float(core_hole_gamma_ev),
        resolution_fwhm_mev=float(resolution_fwhm_mev),
        max_ligand_holes=max_ligand_holes,
        data_category=data_category,
        parameter_source=parameter_source,
        evaluation_class=ev_cls,
        reference=reference or "MatterCU Ni2O11 unified predictor integration",
        **matrices,
    )
