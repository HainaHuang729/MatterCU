"""Multi-sector Ni 3d + O 2p + Rare-earth 5d (d^9 + d^10 L_hole + d^8 R^1) RIXS model.

Addresses the missing d^8 R^1 charge sector and full 5x5 Ni-Sm Wannier hybridization
from Issues #22 and #23, with strict zero-target-fit provenance and both exact dense ED
and sparse matrix-free/Lanczos Krylov solvers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from time import perf_counter
import tracemalloc
from typing import Any, Literal

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional runtime guard
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.quantum_solver import SolverDiagnostics, SolverMemoryBudget, outgoing_weight
from mattercu.contracts.rixs_channels import loss_profiles
from mattercu.quantum.atomic import (
    angular_momentum_d,
    angular_momentum_p,
    dipole_transition_dp,
    spin_matrices_half,
)
from mattercu.quantum.cluster_multiplet import (
    EigenstateKH,
    _spin_orbit_matrix,
    slater_2p3d_1d1p_matrix,
    slater_3d_2hole_matrix,
)
from mattercu.quantum.cuprate_bath import discretize_ligand_bath

_FWHM_TO_SIGMA = 1.0 / np.sqrt(8.0 * np.log(2.0))


def _as_5x5_hermitian(val: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.complex128)
    if arr.shape == (5,):
        arr = np.diag(arr)
    elif arr.shape != (5, 5):
        raise ValueError(f"{name} must have shape (5,) or (5, 5), got {arr.shape}")
    return 0.5 * (arr + arr.conj().T)


def _as_5x5_matrix(val: Sequence[float] | np.ndarray | float, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.complex128)
    if arr.ndim == 0:
        return complex(arr) * np.eye(5, dtype=np.complex128)
    if arr.shape == (5,):
        return np.diag(arr)
    if arr.shape == (5, 5):
        return arr.copy()
    raise ValueError(f"{name} must be scalar, (5,), or (5, 5), got {arr.shape}")


def extract_5x5_ni_r_hybridization(
    w16_entry: Mapping[str, Any],
    *,
    mode: Literal["rms_shells", "r000_only", "diagonal_proxy"] = "rms_shells",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute effective 5x5 Ni(3d)-R(5d) hybridization, R CF (eV), and R half-bandwidth from 16-WF shells.

    ``mode='rms_shells'`` aggregates all real-space Ni-Sm hoppings in quadrature
    ``sqrt(sum_R |H_dR(R)|^2 / g(R))`` so both on-cell and adjacent-cell Sm bonds
    contribute in a basis-faithful manner without empirical scaling.
    ``mode='diagonal_proxy'`` retains only the legacy 2-scalar diagonal approximation from #22.
    """
    shells = w16_entry["shells"]
    h0_entry = next(s for s in shells if s["r"] == [0, 0, 0])
    h0 = np.asarray(h0_entry["h_real_ev"], dtype=np.float64) / float(h0_entry["degeneracy"])
    ni_diag = np.diag(h0[:5, :5])
    sm_diag = np.diag(h0[5:10, 5:10])
    sm_min = float(np.min(sm_diag))
    sm_cf = sm_diag - sm_min

    # Sm-Sm RMS hopping scale estimates the 5d band half-width strictly from Wannier R-shells.
    hop_sq = 0.0
    for s in shells:
        if s["r"] == [0, 0, 0]:
            continue
        hr_sm = np.asarray(s["h_real_ev"], dtype=np.float64)[5:10, 5:10] / float(s["degeneracy"])
        hop_sq += float(np.sum(hr_sm * hr_sm)) / 5.0
    r_bandwidth_ev = max(0.2, 2.0 * float(np.sqrt(hop_sq)))

    if mode == "rms_shells":
        v_sq = np.zeros((5, 5), dtype=np.float64)
        for s in shells:
            vr = np.asarray(s["h_real_ev"], dtype=np.float64)[:5, 5:10]
            deg = float(s["degeneracy"])
            # Each cell multiplicity scales as 1/deg in H(R)/g(R); variance sums over inequivalent bonds.
            v_sq += (vr * vr) / deg
        v_dr = np.sqrt(v_sq).astype(np.complex128)
    elif mode == "r000_only":
        v_dr = h0[:5, 5:10].astype(np.complex128)
    elif mode == "diagonal_proxy":
        t_z2 = abs(float(h0[0, 5]))
        max_abs = max(float(np.max(np.abs(np.asarray(s["h_real_ev"])[:5, 5:10]))) for s in shells)
        v_dr = np.diag([t_z2, 0.0, 0.0, max_abs, 0.0]).astype(np.complex128)
    else:
        raise ValueError(f"Unsupported Ni-R extraction mode {mode!r}")

    _ = ni_diag
    return v_dr, sm_cf, float(r_bandwidth_ev)


@dataclass(frozen=True)
class NiORMultiSectorConfig:
    """Configuration for the multi-sector Ni 3d + O 2p + Rare-earth 5d (d^9 + d^10 L + d^8 R^1) model."""

    bare_cf_hole_ev: np.ndarray | Sequence[float] = (0.39, 0.31, 0.31, 0.0, 0.42)
    v_pd_ev: np.ndarray | Sequence[float] | float = (1.375, 0.90, 0.90, 2.39, 1.32)
    delta_ct_ev: float = 2.65
    ligand_bandwidth_ev: float = 2.40
    n_o_bath_per_orbital: int = 4
    ligand_cf_ev: np.ndarray | Sequence[float] | None = None
    include_o_sector: bool = True
    include_d8r_sector: bool = True
    v_dr_5x5_ev: np.ndarray | Sequence[float] | float = 0.0
    delta_d8r_ev: float = 3.00
    rare_earth_cf_ev: np.ndarray | Sequence[float] = (0.30, 2.16, 2.16, 1.74, 0.0)
    rare_earth_bandwidth_ev: float = 2.0
    n_r_bath_per_orbital: int = 1
    bath_profile: Literal["semi_elliptic", "uniform"] = "semi_elliptic"
    u_dd_ev: float = 4.50
    j_h_ev: float = 0.70
    f4_over_f2_dd: float = 0.625
    u_pd_ev: float = 5.50
    f2_dp_ev: float = 6.18
    g1_dp_ev: float = 4.63
    g3_dp_ev: float = 2.63
    zeta_3d_ev: float = 0.083
    zeta_2p_ev: float = 11.51
    edge_energy_ev: float = 853.0
    gamma_ev: float = 0.50
    zeeman_splitting_ev: float = 1e-6
    orbital_self_energy_ev: np.ndarray | Sequence[float] | None = None
    double_counting_ev: float = 0.0
    dc_scheme: str = "d9_reference_hartree"
    rare_earth_4f_treatment: str = "frozen_core_open_shell_excluded_justified"
    data_category: str = "dft_computed"
    parameter_source: str = "ab_initio_16wf"

    def __post_init__(self) -> None:
        if int(self.n_o_bath_per_orbital) < 0 or int(self.n_r_bath_per_orbital) < 0:
            raise ValueError("n_o_bath_per_orbital and n_r_bath_per_orbital must be >= 0")
        if self.gamma_ev <= 0.0 or self.u_dd_ev < 0.0 or self.j_h_ev < 0.0:
            raise ValueError("gamma_ev must be > 0 and U_dd / J_H must be >= 0")

    @property
    def f2_dd_ev(self) -> float:
        return float((14.0 * self.j_h_ev) / (1.0 + self.f4_over_f2_dd))

    @property
    def f4_dd_ev(self) -> float:
        return float(self.f4_over_f2_dd * self.f2_dd_ev)

    @property
    def f0_dd_ev(self) -> float:
        return float(self.u_dd_ev + (2.0 / 63.0) * (self.f2_dd_ev + self.f4_dd_ev))

    @property
    def f0_dp_ev(self) -> float:
        return float(self.u_pd_ev + (1.0 / 15.0) * self.g1_dp_ev + (3.0 / 70.0) * self.g3_dp_ev)

    @classmethod
    def from_wannier_shells(
        cls,
        material_models: Mapping[str, Any],
        *,
        u_dd_ev: float = 4.50,
        j_h_ev: float = 0.70,
        u_pd_ev: float = 5.50,
        dc_scheme: Literal["d9_reference_hartree", "fll", "amf"] = "d9_reference_hartree",
        ni_r_mode: Literal["rms_shells", "r000_only", "diagonal_proxy"] = "rms_shells",
        n_o_bath_per_orbital: int = 4,
        n_r_bath_per_orbital: int = 1,
        include_o_sector: bool = True,
        include_d8r_sector: bool = True,
        delta_ct_ev: float | None = None,
        orbital_self_energy_ev: np.ndarray | Sequence[float] | None = None,
        edge_energy_ev: float = 853.0,
        gamma_ev: float = 0.50,
        parameter_source: str = "ab_initio_16wf",
    ) -> NiORMultiSectorConfig:
        """Build strict Mode A multi-sector configuration from extracted 5/11/16-WF Wannier shells."""
        w5 = material_models["5wf"]
        w11 = material_models["11wf"]
        w16 = material_models["16wf"]

        h0_5 = np.asarray(next(s for s in w5["shells"] if s["r"] == [0, 0, 0])["h_real_ev"], dtype=float)
        h0_11 = np.asarray(next(s for s in w11["shells"] if s["r"] == [0, 0, 0])["h_real_ev"], dtype=float)
        h0_16 = np.asarray(next(s for s in w16["shells"] if s["r"] == [0, 0, 0])["h_real_ev"], dtype=float)

        ed_11 = np.diag(h0_11[:5, :5])
        ep_11 = np.diag(h0_11[5:11, 5:11])
        bare_cf_11 = float(ed_11[3]) - ed_11

        # 11-WF O:p order: Ox=(pz,px,py)[5,6,7], Oy=(pz,px,py)[8,9,10]
        from mattercu.quantum.cuprate_bath import CuO4BathConfig

        w11_summary = {
            "bare_cf_hole_diag_ev": bare_cf_11,
            "onsite_p_electron_ev": ep_11,
            "t_dz2_ox_px_ev": abs(float(h0_11[0, 6])),
            "t_dxz_ox_pz_ev": abs(float(h0_11[1, 5])),
            "t_dx2y2_ox_px_ev": abs(float(h0_11[3, 6])),
            "t_dxy_ox_py_ev": abs(float(h0_11[4, 7])),
        }
        ed_5 = np.diag(h0_5[:5, :5])
        w5_summary = {"cf_hole_diag_ev": float(ed_5[3]) - ed_5}

        if delta_ct_ev is None:
            ct = float(ed_11[3] - np.mean(ep_11))
        else:
            ct = float(delta_ct_ev)

        if include_o_sector and n_o_bath_per_orbital > 0:
            with threadpool_limits(limits=1):
                hybrid_cfg = CuO4BathConfig.from_wannier_5wf_11wf_hybrid(
                    w5_summary,
                    w11_summary,
                    delta_ct_ev=ct,
                    n_bath_per_orbital=max(int(n_o_bath_per_orbital), 2),
                    edge_energy_ev=edge_energy_ev,
                    gamma_ev=gamma_ev,
                    zeta_3d_ev=0.083,
                    zeta_2p_ev=11.51,
                    parameter_source=parameter_source,
                )
            bare_cf = np.asarray(hybrid_cfg.bare_cf_hole_ev, dtype=np.float64)
            v_pd = np.asarray(hybrid_cfg.v_pd_ev, dtype=np.float64)
        else:
            bare_cf = float(np.diag(h0_16[:5, :5])[3]) - np.diag(h0_16[:5, :5])
            v_pd = np.zeros(5, dtype=np.float64)

        v_dr, sm_cf, sm_bw = extract_5x5_ni_r_hybridization(w16, mode=ni_r_mode)

        ni_x2y2_16 = float(np.diag(h0_16[:5, :5])[3])
        sm_min_16 = float(np.min(np.diag(h0_16[5:10, 5:10])))
        # DFT one-body cost of moving 1 electron from Ni x2-y2 to lowest Sm 5d orbital
        ks_ni_to_r = sm_min_16 - ni_x2y2_16

        if dc_scheme == "d9_reference_hartree":
            # DFT eigenvalues already sit around d9 occupancy; double counting absorbs static U_dd mean.
            dc_ev = float(u_dd_ev)
        elif dc_scheme == "fll":
            dc_ev = float(u_dd_ev * 0.5)
        elif dc_scheme == "amf":
            dc_ev = float(0.8 * u_dd_ev * 0.5)
        else:
            raise ValueError(f"Unsupported dc_scheme {dc_scheme!r}")

        return cls(
            bare_cf_hole_ev=bare_cf,
            v_pd_ev=v_pd,
            delta_ct_ev=ct,
            ligand_bandwidth_ev=2.6,
            n_o_bath_per_orbital=int(n_o_bath_per_orbital) if include_o_sector else 0,
            include_o_sector=bool(include_o_sector),
            include_d8r_sector=bool(include_d8r_sector),
            v_dr_5x5_ev=v_dr,
            delta_d8r_ev=float(ks_ni_to_r),
            rare_earth_cf_ev=sm_cf,
            rare_earth_bandwidth_ev=sm_bw,
            n_r_bath_per_orbital=int(n_r_bath_per_orbital) if include_d8r_sector else 0,
            u_dd_ev=float(u_dd_ev),
            j_h_ev=float(j_h_ev),
            u_pd_ev=float(u_pd_ev),
            edge_energy_ev=float(edge_energy_ev),
            gamma_ev=float(gamma_ev),
            orbital_self_energy_ev=orbital_self_energy_ev,
            double_counting_ev=dc_ev,
            dc_scheme=str(dc_scheme),
            parameter_source=parameter_source,
        )


def _broaden_poles_to_grid(
    poles: np.ndarray,
    weights: np.ndarray,
    el_arr: np.ndarray,
    sigma_ev: float,
    *,
    bin_integrals: bool,
) -> np.ndarray:
    """Broaden non-negative Lehmann poles using normalized Gaussian kernels or bin integrals."""
    if len(poles) == 0:
        size = max(0, len(el_arr) - 1) if bin_integrals else len(el_arr)
        return np.zeros(size, dtype=np.float64)
    return np.maximum(loss_profiles(el_arr, poles, sigma_ev, bin_integrals=bin_integrals) @ weights, 0.0)


def _reortho_lanczos_poles(
    h_mat: sparse.spmatrix | np.ndarray,
    vec: np.ndarray,
    e0: float,
    *,
    n_steps: int = 160,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Run fully reorthogonalized Hermitian Lanczos from ``vec`` to obtain positive Ritz poles and weights."""
    norm0 = float(np.linalg.norm(vec))
    if norm0 <= 1e-15:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    dim = h_mat.shape[0]
    m_max = min(int(n_steps), dim)
    q = np.zeros((m_max, dim), dtype=np.complex128)
    alphas = np.zeros(m_max, dtype=np.float64)
    betas = np.zeros(max(m_max - 1, 0), dtype=np.float64)

    q[0] = vec / norm0
    actual_steps = 1
    for j in range(m_max):
        w = h_mat @ q[j]
        if j > 0:
            w = w - betas[j - 1] * q[j - 1]
        alpha = float(np.real(np.vdot(q[j], w)))
        alphas[j] = alpha
        w = w - alpha * q[j]
        # Full reorthogonalization guarantees orthogonality and suppresses spurious Ritz ghosts.
        coeffs = q[: j + 1].conj() @ w
        w = w - coeffs @ q[: j + 1]
        if j + 1 == m_max:
            actual_steps = m_max
            break
        beta = float(np.linalg.norm(w))
        if beta <= tol:
            actual_steps = j + 1
            break
        betas[j] = beta
        q[j + 1] = w / beta
        actual_steps = j + 2

    evals, evecs = linalg.eigh_tridiagonal(alphas[:actual_steps], betas[: max(actual_steps - 1, 0)])
    poles = evals - float(e0)
    weights = (norm0**2) * (np.abs(evecs[0, :]) ** 2)
    return poles, weights


class NiORMultiSectorRIXSModel:
    """Exact and Krylov Kramers-Heisenberg solver on d^9 + d^10 L_hole + d^8 R^1."""

    def __init__(
        self,
        config: NiORMultiSectorConfig | None = None,
        *,
        solver: Literal["auto", "dense", "krylov"] = "auto",
        krylov_steps: int = 160,
    ) -> None:
        self.config = config or NiORMultiSectorConfig()
        self.solver_requested = str(solver)
        self.krylov_steps = int(krylov_steps)
        self.gamma_ev = float(self.config.gamma_ev)
        self.edge_energy_ev = float(self.config.edge_energy_ev)

        self._L_d = angular_momentum_d()
        self._L_p = angular_momentum_p()
        self._S_half = spin_matrices_half()
        self._T_dp = dipole_transition_dp()

        self._build_operators()
        self._solve()

    def _build_operators(self) -> None:
        cfg = self.config
        eye2 = np.eye(2, dtype=np.complex128)
        cf_5x5 = _as_5x5_hermitian(cfg.bare_cf_hole_ev, "bare_cf_hole_ev")
        ls_d = _spin_orbit_matrix(self._L_d)
        h_d = np.kron(cf_5x5, eye2) - float(cfg.zeta_3d_ev) * ls_d
        if cfg.orbital_self_energy_ev is not None:
            h_d = h_d + np.kron(_as_5x5_hermitian(cfg.orbital_self_energy_ev, "orbital_self_energy_ev"), eye2)
        if cfg.zeeman_splitting_ev != 0.0:
            h_d = h_d - float(cfg.zeeman_splitting_ev) * np.kron(
                np.eye(5, dtype=np.complex128), self._S_half[2]
            )
        h_d = 0.5 * (h_d + h_d.conj().T)
        self._h_d = h_d

        h_p = -float(cfg.zeta_2p_ev) * _spin_orbit_matrix(self._L_p)
        h_p = 0.5 * (h_p + h_p.conj().T)
        self._h_p = h_p

        # Partition offsets in H_init
        n_o = int(cfg.n_o_bath_per_orbital) if cfg.include_o_sector else 0
        n_r = int(cfg.n_r_bath_per_orbital) if cfg.include_d8r_sector else 0
        self._n_o = n_o
        self._n_r = n_r

        self._dim_d9 = 10
        self._o_start = 10
        self._dim_d10L = 10 * n_o
        self._r_start = self._o_start + self._dim_d10L
        self._d8_pairs = list(combinations(range(10), 2))
        self._n_d8 = len(self._d8_pairs)  # 45
        self._dim_r1 = 10 * n_r
        self._dim_d8r = self._n_d8 * self._dim_r1
        self._dim_init = self._r_start + self._dim_d8r

        rows_i: list[int] = []
        cols_i: list[int] = []
        vals_i: list[complex] = []

        def add_block(r0: int, c0: int, mat: np.ndarray) -> None:
            rr, cc = np.nonzero(np.abs(mat) > 1e-14)
            if len(rr):
                rows_i.extend((r0 + rr).tolist())
                cols_i.extend((c0 + cc).tolist())
                vals_i.extend(mat[rr, cc].tolist())

        # Block 0: d^9
        add_block(0, 0, h_d)

        # Block 1: d^10 L_hole
        if n_o > 0:
            eo, wo = discretize_ligand_bath(cfg.ligand_bandwidth_ev, n_o, cfg.bath_profile)
            lig_cf = (
                _as_5x5_hermitian(cfg.ligand_cf_ev, "ligand_cf_ev")
                if cfg.ligand_cf_ev is not None
                else np.zeros((5, 5), dtype=np.complex128)
            )
            ct_center = float(np.real(np.trace(cf_5x5)) / 5.0) + float(cfg.delta_ct_ev)
            onsite_o = np.kron(lig_cf + ct_center * np.eye(5, dtype=np.complex128), eye2)
            v_pd_so = np.kron(_as_5x5_matrix(cfg.v_pd_ev, "v_pd_ev"), eye2)
            for k, (eps_k, w_k) in enumerate(zip(eo, wo)):
                sl = self._o_start + 10 * k
                add_block(sl, sl, onsite_o + float(eps_k) * np.eye(10, dtype=np.complex128))
                coup = np.sqrt(float(w_k)) * v_pd_so
                add_block(0, sl, coup)
                add_block(sl, 0, coup.conj().T)

        # Block 2: d^8 R^1
        self._er = np.empty(0, dtype=np.float64)
        self._wr = np.empty(0, dtype=np.float64)
        h_r1_full = np.zeros((0, 0), dtype=np.complex128)
        if n_r > 0:
            er, wr = discretize_ligand_bath(cfg.rare_earth_bandwidth_ev, n_r, cfg.bath_profile)
            if len(er) != n_r:
                er = np.zeros(n_r, dtype=np.float64)
                wr = np.full(n_r, 1.0 / n_r, dtype=np.float64)
            self._er = er
            self._wr = wr

            # Two-hole d^8 Hamiltonian on 45-state antisymmetric basis
            v_dd = slater_3d_2hole_matrix(cfg.f0_dd_ev, cfg.f2_dd_ev, cfg.f4_dd_ev)
            h_d8 = np.zeros((self._n_d8, self._n_d8), dtype=np.complex128)
            for col, (c, d) in enumerate(self._d8_pairs):
                for row, (a, b) in enumerate(self._d8_pairs):
                    val = 0.0j
                    if b == d:
                        val += h_d[a, c]
                    if b == c:
                        val -= h_d[a, d]
                    if a == d:
                        val -= h_d[b, c]
                    if a == c:
                        val += h_d[b, d]
                    h_d8[row, col] = val
            h_d8 = (
                h_d8
                + v_dd
                + (float(cfg.delta_d8r_ev) - float(cfg.double_counting_ev))
                * np.eye(self._n_d8, dtype=np.complex128)
            )
            h_d8 = 0.5 * (h_d8 + h_d8.conj().T)

            # One-electron R^1 bath matrix (dim 10 * n_r)
            r_cf_so = np.kron(_as_5x5_hermitian(cfg.rare_earth_cf_ev, "rare_earth_cf_ev"), eye2)
            h_r1_full = np.zeros((self._dim_r1, self._dim_r1), dtype=np.complex128)
            for k, eps_k in enumerate(er):
                s0 = 10 * k
                h_r1_full[s0 : s0 + 10, s0 : s0 + 10] = r_cf_so + float(eps_k) * np.eye(
                    10, dtype=np.complex128
                )

            # Sparse Kronecker sum: H_d8 x I_{R1} + I_{d8} x H_{R1}
            h_d8_sp = sparse.csr_matrix(h_d8)
            h_r1_sp = sparse.csr_matrix(h_r1_full)
            h_d8r_sp = (
                sparse.kron(h_d8_sp, sparse.eye(self._dim_r1, format="csr"), format="csr")
                + sparse.kron(sparse.eye(self._n_d8, format="csr"), h_r1_sp, format="csr")
            ).tocoo()
            rows_i.extend((self._r_start + h_d8r_sp.row).tolist())
            cols_i.extend((self._r_start + h_d8r_sp.col).tolist())
            vals_i.extend(h_d8r_sp.data.tolist())

            # Exact fermionic coupling <d^8(a<b), R(r) | V_dR | d^9(m)>
            v_dr_so = np.kron(_as_5x5_matrix(cfg.v_dr_5x5_ev, "v_dr_5x5_ev"), eye2)  # (10_d, 10_R)
            v_coup = np.zeros((self._dim_d8r, 10), dtype=np.complex128)
            for p_idx, (a, b) in enumerate(self._d8_pairs):
                for k, w_k in enumerate(wr):
                    sw = np.sqrt(float(w_k))
                    for r_so in range(10):
                        row = p_idx * self._dim_r1 + 10 * k + r_so
                        # m == b => a is added hole in front with (+1): r^dag_r h^dag_a |b> = +|a,b,r>
                        v_coup[row, b] += sw * np.conj(v_dr_so[a, r_so])
                        # m == a => b is added hole: h^dag_b h^dag_a = -h^dag_a h^dag_b => -|a,b,r>
                        v_coup[row, a] -= sw * np.conj(v_dr_so[b, r_so])
            add_block(self._r_start, 0, v_coup)
            add_block(0, self._r_start, v_coup.conj().T)

        h_init = sparse.coo_matrix((vals_i, (rows_i, cols_i)), shape=(self._dim_init, self._dim_init)).tocsr()
        self._H_init_sparse = 0.5 * (h_init + h_init.conj().T)

        # Intermediate sector: 2p^5 3d^10 (6) [+ 2p^5 3d^9 R^1 (6 * 10 * 10 * n_r)]
        self._dim_inter_d10 = 6
        self._dim_inter_d9r = 6 * 10 * self._dim_r1 if n_r > 0 else 0
        self._dim_inter = self._dim_inter_d10 + self._dim_inter_d9r

        rows_n: list[int] = []
        cols_n: list[int] = []
        vals_n: list[complex] = []
        rr_p, cc_p = np.nonzero(np.abs(h_p) > 1e-14)
        rows_n.extend(rr_p.tolist())
        cols_n.extend(cc_p.tolist())
        vals_n.extend(h_p[rr_p, cc_p].tolist())

        if n_r > 0:
            # 2p-3d Slater matrix is on d*6 + p; convert to p*10 + d for clean Kronecker with R
            h_dp_slater = slater_2p3d_1d1p_matrix(cfg.f0_dp_ev, cfg.f2_dp_ev, cfg.g1_dp_ev, cfg.g3_dp_ev)
            h_dp_pd = np.zeros((60, 60), dtype=np.complex128)
            for p_c in range(6):
                for d_c in range(10):
                    for p_r in range(6):
                        for d_r in range(10):
                            h_dp_pd[p_r * 10 + d_r, p_c * 10 + d_c] = h_dp_slater[
                                d_r * 6 + p_r, d_c * 6 + p_c
                            ]
            h_p_d_base = (
                np.kron(h_p, np.eye(10, dtype=np.complex128))
                + np.kron(np.eye(6, dtype=np.complex128), h_d)
                + h_dp_pd
                + (float(cfg.delta_d8r_ev) - float(cfg.double_counting_ev)) * np.eye(60, dtype=np.complex128)
            )
            h_p_d_base = 0.5 * (h_p_d_base + h_p_d_base.conj().T)
            self._h_p_d_base = h_p_d_base
            self._h_r1_full = h_r1_full
            h_pd_r_sp = (
                sparse.kron(
                    sparse.csr_matrix(h_p_d_base), sparse.eye(self._dim_r1, format="csr"), format="csr"
                )
                + sparse.kron(sparse.eye(60, format="csr"), sparse.csr_matrix(h_r1_full), format="csr")
            ).tocoo()
            rows_n.extend((self._dim_inter_d10 + h_pd_r_sp.row).tolist())
            cols_n.extend((self._dim_inter_d10 + h_pd_r_sp.col).tolist())
            vals_n.extend(h_pd_r_sp.data.tolist())
        else:
            self._h_p_d_base = np.zeros((0, 0), dtype=np.complex128)
            self._h_r1_full = np.zeros((0, 0), dtype=np.complex128)

        h_inter = sparse.coo_matrix(
            (vals_n, (rows_n, cols_n)), shape=(self._dim_inter, self._dim_inter)
        ).tocsr()
        self._H_inter_sparse = 0.5 * (h_inter + h_inter.conj().T)

        # Dipole absorption D_a: H_init -> H_inter (3 x dim_inter x dim_init)
        t_so = np.array([np.kron(self._T_dp[a], eye2).T for a in range(3)], dtype=np.complex128)  # (3, 6, 10)
        self._D_sparse: list[sparse.csr_matrix] = []
        for a in range(3):
            dr: list[int] = []
            dc: list[int] = []
            dv: list[complex] = []
            # d^9 -> 2p^5 3d^10
            rr, cc = np.nonzero(np.abs(t_so[a]) > 1e-14)
            dr.extend(rr.tolist())
            dc.extend(cc.tolist())
            dv.extend(t_so[a, rr, cc].tolist())
            # d^8 R^1 -> 2p^5 3d^9 R^1
            if n_r > 0:
                d_sub = np.zeros((60, self._n_d8), dtype=np.complex128)
                for p_idx, (i_h, j_h) in enumerate(self._d8_pairs):
                    for c_so in range(6):
                        if abs(t_so[a, c_so, i_h]) > 1e-14:
                            d_sub[c_so * 10 + j_h, p_idx] += t_so[a, c_so, i_h]
                        if abs(t_so[a, c_so, j_h]) > 1e-14:
                            d_sub[c_so * 10 + i_h, p_idx] -= t_so[a, c_so, j_h]
                d_block = sparse.kron(
                    sparse.csr_matrix(d_sub), sparse.eye(self._dim_r1, format="csr"), format="coo"
                )
                dr.extend((self._dim_inter_d10 + d_block.row).tolist())
                dc.extend((self._r_start + d_block.col).tolist())
                dv.extend(d_block.data.tolist())
            self._D_sparse.append(
                sparse.coo_matrix((dv, (dr, dc)), shape=(self._dim_inter, self._dim_init)).tocsr()
            )

    def _solve(self) -> None:
        use_dense = self.solver_requested == "dense" or (
            self.solver_requested == "auto" and self._dim_init <= 200
        )
        t0 = perf_counter()
        owns_trace = not tracemalloc.is_tracing()
        if owns_trace:
            tracemalloc.start()
        start_bytes = tracemalloc.get_traced_memory()[0]
        try:
            self._solver_used = "dense" if use_dense else "krylov"
            with threadpool_limits(limits=1):
                # Factorized exact diagonalization of H_inter blocks (6x6 [+ 60x60 (+) 10*n_r]).
                e_p, v_p = linalg.eigh(self._h_p)
                self._v_p = v_p
                self._e_p = np.real(e_p)
                if self._n_r > 0:
                    e_pd, v_pd = linalg.eigh(self._h_p_d_base)
                    e_r, v_r = linalg.eigh(self._h_r1_full)
                    self._v_pd = v_pd
                    self._v_r = v_r
                    self._e_pd_r = np.real(e_pd[:, None] + e_r[None, :])
                    e0_n = float(min(self._e_p.min(), self._e_pd_r.min()))
                else:
                    self._v_pd = np.empty((0, 0), dtype=np.complex128)
                    self._v_r = np.empty((0, 0), dtype=np.complex128)
                    self._e_pd_r = np.empty((0, 0), dtype=np.float64)
                    e0_n = float(self._e_p.min())
                self._edge_ref_ev = e0_n

                if use_dense:
                    h_init_d = self._H_init_sparse.toarray()
                    e_i, v_i = linalg.eigh(h_init_d)
                    e_n = (
                        np.concatenate([self._e_p, self._e_pd_r.ravel()])
                        if self._n_r > 0
                        else self._e_p.copy()
                    )
                    v_n = np.zeros((self._dim_inter, self._dim_inter), dtype=np.complex128)
                    v_n[:6, :6] = self._v_p
                    if self._n_r > 0:
                        v_n[6:, 6:] = np.kron(self._v_pd, self._v_r)
                    order_n = np.argsort(e_n)
                    e_n = e_n[order_n]
                    v_n = v_n[:, order_n]
                    self._gs_energy_ev = float(np.real(e_i[0]))
                    self.evals_init_ev = np.real(e_i - e_i[0])
                    self.evecs_init = v_i
                    self.evals_inter_ev = np.real(e_n - e0_n) + self.edge_energy_ev
                    self.evecs_inter = v_n
                    self._D_eig = np.array(
                        [v_n.conj().T @ self._D_sparse[a].toarray() @ v_i for a in range(3)],
                        dtype=np.complex128,
                    )
                    self._kh = EigenstateKH(
                        self.evals_init_ev, self.evals_inter_ev, self._D_eig, self.gamma_ev
                    )
                    self._eigen_residual = float(np.linalg.norm(h_init_d @ v_i[:, :2] - v_i[:, :2] * e_i[:2]))
                    self._resolvent_residual = 0.0
                else:
                    k_gs = min(4, self._dim_init - 2)
                    e_i, v_i = eigsh(self._H_init_sparse, k=k_gs, which="SA", tol=1e-12)
                    order_i = np.argsort(e_i)
                    e_i = np.real(e_i[order_i])
                    v_i = v_i[:, order_i]
                    self._gs_energy_ev = float(e_i[0])
                    self.evals_init_ev = np.real(e_i - e_i[0])
                    self.evecs_init = v_i
                    self.evals_inter_ev = np.array([self.edge_energy_ev], dtype=np.float64)
                    self.evecs_inter = np.empty((self._dim_inter, 0), dtype=np.complex128)
                    self._D_eig = None
                    self._kh = None
                    res_vec = self._H_init_sparse @ v_i[:, :2] - v_i[:, :2] * e_i[:2]
                    self._eigen_residual = float(np.linalg.norm(res_vec))
                    self._resolvent_residual = 0.0
        finally:
            peak_bytes = max(0, tracemalloc.get_traced_memory()[1] - start_bytes)
            if owns_trace:
                tracemalloc.stop()
        self._solve_wall_time_s = float(perf_counter() - t0)
        self._solve_peak_memory_mb = float(peak_bytes / (1024.0**2))

    def _boltzmann_low_states(self, temperature_k: float) -> tuple[np.ndarray, np.ndarray]:
        t_k = max(float(temperature_k), 1e-6)
        beta = 1.0 / ((1e-3 * KB_MEV_PER_K) * t_k)
        energies = self.evals_init_ev[: min(len(self.evals_init_ev), 4)]
        raw = np.exp(-np.clip(energies * beta, 0.0, 500.0))
        weights = raw / np.sum(raw)
        keep = np.where(weights > 1e-8)[0]
        return keep, weights[keep]

    def _dipole_vec(self, pol: Sequence[complex] | np.ndarray) -> sparse.csr_matrix:
        p = np.asarray(pol, dtype=np.complex128)
        return p[0] * self._D_sparse[0] + p[1] * self._D_sparse[1] + p[2] * self._D_sparse[2]

    def _solve_intermediate_resolvent(
        self, omega_in_ev: float, e_init_rel: float, rhs: np.ndarray
    ) -> np.ndarray:
        """Exact Kronecker-eigenbasis resolvent (z - H_inter)^(-1) @ rhs in O(dim) time."""
        z = (
            float(omega_in_ev)
            - self.edge_energy_ev
            + self._edge_ref_ev
            + float(e_init_rel)
            + 1j * self.gamma_ev
        )
        sol = np.empty_like(rhs)
        rhs_p = rhs[:6]
        sol[:6] = self._v_p @ ((self._v_p.conj().T @ rhs_p) / (z - self._e_p))
        if self._n_r > 0:
            mat_rhs = rhs[6:].reshape(60, self._dim_r1)
            proj = self._v_pd.conj().T @ mat_rhs @ self._v_r.conj()
            scaled = proj / (z - self._e_pd_r)
            sol[6:] = (self._v_pd @ scaled @ self._v_r.T).ravel()
        res = float(
            np.linalg.norm(z * sol - self._H_inter_sparse @ sol - rhs)
            / max(float(np.linalg.norm(rhs)), 1e-30)
        )
        self._resolvent_residual = max(self._resolvent_residual, res)
        return sol

    def compute_xas(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        temperature_k: float = 30.0,
    ) -> np.ndarray:
        """Compute L3/L2 XAS intensity on ``ominc_ev``."""
        with threadpool_limits(limits=1):
            if self._kh is not None:
                return self._kh.compute_xas(ominc_ev, eps_in, temperature_k=temperature_k)
            om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
            d_in = self._dipole_vec(eps_in)
            keep, weights = self._boltzmann_low_states(temperature_k)
            xas = np.zeros_like(om_arr, dtype=np.float64)
            for idx, w in zip(keep, weights):
                psi_0 = self.evecs_init[:, idx]
                e_rel = float(self.evals_init_ev[idx])
                src = d_in @ psi_0
                for k_om, om in enumerate(om_arr):
                    phi = self._solve_intermediate_resolvent(float(om), e_rel, src)
                    xas[k_om] += float(w) * float(-np.imag(np.vdot(src, phi)) / np.pi)
            return np.maximum(xas, 0.0)

    def compute_rixs_2d(
        self,
        ominc_ev: np.ndarray | Sequence[float],
        eloss_ev: np.ndarray | Sequence[float],
        eps_in: Sequence[complex] | np.ndarray,
        eps_out: Sequence[complex] | np.ndarray | Sequence[Sequence[complex]],
        intrinsic_fwhm_ev: float = 0.03,
        temperature_k: float = 30.0,
        exclude_gs_manifold_dim: int = 2,
        *,
        outgoing_aggregation: str = "mean",
        bin_integrals: bool = False,
    ) -> np.ndarray:
        """Compute intrinsic 2D Kramers-Heisenberg RIXS spectrum I(E_in, E_loss)."""
        with threadpool_limits(limits=1):
            if self._kh is not None:
                return self._kh.compute_rixs_2d(
                    ominc_ev,
                    eloss_ev,
                    eps_in,
                    eps_out,
                    intrinsic_fwhm_ev=intrinsic_fwhm_ev,
                    temperature_k=temperature_k,
                    exclude_gs_manifold_dim=exclude_gs_manifold_dim,
                    outgoing_aggregation=outgoing_aggregation,
                    bin_integrals=bin_integrals,
                )

            om_arr = np.atleast_1d(np.asarray(ominc_ev, dtype=np.float64))
            el_arr = np.atleast_1d(np.asarray(eloss_ev, dtype=np.float64))
            eout_arr = np.asarray(eps_out, dtype=np.complex128)
            eout_list = [eout_arr] if eout_arr.ndim == 1 else list(eout_arr)
            d_in = self._dipole_vec(eps_in)
            d_outs = [self._dipole_vec(eout).conj().T for eout in eout_list]
            keep, weights = self._boltzmann_low_states(temperature_k)
            scale = outgoing_weight(outgoing_aggregation, len(eout_list))
            n_el = len(el_arr) - 1 if bin_integrals else len(el_arr)
            out = np.zeros((len(om_arr), n_el), dtype=np.float64)

            excl_vecs = self.evecs_init[:, : max(0, int(exclude_gs_manifold_dim))]
            for idx, w in zip(keep, weights):
                psi_0 = self.evecs_init[:, idx]
                e_rel = float(self.evals_init_ev[idx])
                e_raw = self._gs_energy_ev + e_rel
                src = d_in @ psi_0
                for k_om, om in enumerate(om_arr):
                    phi = self._solve_intermediate_resolvent(float(om), e_rel, src)
                    for d_out_dag in d_outs:
                        psi_f = d_out_dag @ phi
                        if excl_vecs.shape[1] > 0:
                            proj = excl_vecs.conj().T @ psi_f
                            psi_f = psi_f - excl_vecs @ proj
                        poles, p_weights = _reortho_lanczos_poles(
                            self._H_init_sparse, psi_f, e_raw, n_steps=self.krylov_steps
                        )
                        out[k_om] += (
                            float(w)
                            * scale
                            * _broaden_poles_to_grid(
                                poles, p_weights, el_arr, intrinsic_fwhm_ev, bin_integrals=bin_integrals
                            )
                        )
            return np.maximum(out, 0.0)

    def ground_state_character(self) -> dict[str, Any]:
        """Return thermal ground-manifold weights across d^9, d^10 L_hole, and d^8 R^1 sectors."""
        # Trace over ground doublet (dim 2) when quasi-degenerate for cross-BLAS invariance.
        n_gs = (
            min(2, self.evecs_init.shape[1])
            if abs(float(self.evals_init_ev[min(1, len(self.evals_init_ev) - 1)])) < 1e-3
            else 1
        )
        rho_diag = np.mean(np.abs(self.evecs_init[:, :n_gs]) ** 2, axis=1)
        w_d9 = float(np.sum(rho_diag[: self._dim_d9]))
        w_d10L = float(np.sum(rho_diag[self._o_start : self._r_start]))
        w_d8r = float(np.sum(rho_diag[self._r_start :]))
        n_d_holes = w_d9 + 2.0 * w_d8r
        return {
            "n_d9": w_d9,
            "n_d10L": w_d10L,
            "n_d8R": w_d8r,
            "n_d_holes": float(n_d_holes),
            "n_r_electrons": w_d8r,
            "dim_init": int(self._dim_init),
            "dim_inter": int(self._dim_inter),
            "solver_used": self._solver_used,
            "gs_manifold_traced": int(n_gs),
            "rare_earth_4f_treatment": self.config.rare_earth_4f_treatment,
        }

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        nnz_i = int(self._H_init_sparse.nnz)
        nnz_n = int(self._H_inter_sparse.nnz)
        dense_mb = float(((self._dim_init**2 + self._dim_inter**2) * 16) / (1024.0**2))
        sparse_mb = float(((nnz_i + nnz_n) * 24) / (1024.0**2))
        est = dense_mb if self._solver_used == "dense" else max(sparse_mb, 1.0)
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=float(est),
            hilbert_dim_init=int(self._dim_init),
            hilbert_dim_inter=int(self._dim_inter),
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(est > float(max_memory_mb)),
            strategy=f"ni_o_r_multisector_{self._solver_used}",
        )

    def solver_diagnostics(self) -> SolverDiagnostics:
        return SolverDiagnostics(
            backend=f"ni_o_r_multisector_{self._solver_used}",
            hilbert_dim_init=int(self._dim_init),
            hilbert_dim_inter=int(self._dim_inter),
            krylov_steps_used=0 if self._solver_used == "dense" else self.krylov_steps,
            max_eigen_residual=float(self._eigen_residual),
            max_resolvent_residual=float(self._resolvent_residual),
            materialized_dense_hamiltonian=bool(self._solver_used == "dense"),
            memory_budget=self.estimate_memory_budget(),
            truncation_notes=(self.config.rare_earth_4f_treatment,),
        )


def replace_config_for_ablation(cfg: NiORMultiSectorConfig, **updates: Any) -> NiORMultiSectorConfig:
    return replace(cfg, **updates)


__all__ = [
    "NiORMultiSectorConfig",
    "NiORMultiSectorRIXSModel",
    "extract_5x5_ni_r_hybridization",
]
