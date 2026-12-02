"""General N-sublattice Colpa Linear Spin-Wave Theory (LSWT) solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nickelsim.constants import KB_MEV_PER_K
from nickelsim.hamiltonian.groundstate import neel_state, normalize_to_spin_lengths
from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.spectroscopy.kpath import KPath


class UnstableMagneticStateError(RuntimeError):
    """Raised when the classical reference state is not a stable local energy minimum."""


def _local_spin_frame(spin_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct right-handed orthonormal frame (e1, e2, e3) with e3 along `spin_vec`."""
    norm = float(np.linalg.norm(spin_vec))
    if norm < 1e-12:
        raise ValueError("Spin vector magnitude cannot be zero.")
    e3 = spin_vec / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, e3)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2, e3


@dataclass
class LSWTResult:
    """Output of a Linear Spin-Wave Theory calculation."""

    q_rlu: np.ndarray
    energies_mev: np.ndarray        # (Nq, N_sub) ascending per q
    s_alpha_beta: np.ndarray        # (Nq, N_sub, 3, 3) complex dynamical weights
    s_trace: np.ndarray             # (Nq, N_sub) trace Re(sum_a S^{aa})
    kpath: KPath | None = None
    temperature_K: float = 0.0
    v_sublattice: np.ndarray | None = None  # (Nq, N_sub, N_sub, 3) [iq, nu, m, alpha]
    bose_factors: np.ndarray | None = None  # (Nq, N_sub)
    metadata: dict[str, Any] = field(default_factory=dict)

    def broadened_spectrum(
        self,
        omega_grid: np.ndarray,
        fwhm_mev: float = 4.0,
        kernel: str = "gaussian",
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Broaden delta-function LSWT modes onto `omega_grid`, returning shape `(Nq, N_omega)`."""
        w_arr = np.asarray(omega_grid, dtype=np.float64)
        mode_w = self.s_trace if weights is None else np.asarray(weights, dtype=np.float64)
        diff = w_arr[None, None, :] - self.energies_mev[:, :, None]
        if kernel == "gaussian":
            sigma = fwhm_mev / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            prof = np.exp(-0.5 * (diff / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
        elif kernel == "lorentzian":
            gamma = 0.5 * fwhm_mev
            prof = (gamma / np.pi) / (diff ** 2 + gamma ** 2)
        else:
            raise ValueError(f"Unknown broadening kernel '{kernel}'")
        return np.sum(mode_w[:, :, None] * prof, axis=1)


class LSWTSolver:
    """Colpa Bogoliubov-de Gennes LSWT solver for arbitrary periodic spin Hamiltonians."""

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        ground_state_sublattices: np.ndarray | None = None,
        torque_tol: float = 1e-5,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.n_sub = hamiltonian.n_sub
        self.spin_lengths = hamiltonian.spins_mag

        if ground_state_sublattices is None:
            # Default: infer bipartite Neel state on the unit cell
            gs = neel_state(hamiltonian, supercell_size=(1, 1, 1))[0, 0, 0]
        else:
            gs = np.asarray(ground_state_sublattices, dtype=np.float64)
            if gs.shape == (1, 1, 1, self.n_sub, 3):
                gs = gs[0, 0, 0]
            if gs.shape != (self.n_sub, 3):
                raise ValueError(
                    f"ground_state_sublattices must have shape ({self.n_sub}, 3), got {gs.shape}"
                )
        self.gs_spins = normalize_to_spin_lengths(
            gs[None, None, None, :, :], self.spin_lengths
        )[0, 0, 0]

        # Validate classical equilibrium at q=0
        b_eff = hamiltonian.effective_field(self.gs_spins[None, None, None, :, :])[0, 0, 0]
        torques = np.linalg.norm(np.cross(self.gs_spins, b_eff), axis=-1)
        max_torque = float(np.max(torques))
        if max_torque > torque_tol:
            raise UnstableMagneticStateError(
                f"Reference state is not a classical equilibrium (max |S x B_eff| = {max_torque:.3e} meV). "
                "Relax the ground state or use an appropriate magnetic supercell (e.g. sqrt(2)xsqrt(2))."
            )

        # Build local frames u_m = e1 + i e2, v_m = e3
        self.u = np.zeros((self.n_sub, 3), dtype=np.complex128)
        self.v = np.zeros((self.n_sub, 3), dtype=np.float64)
        for m in range(self.n_sub):
            e1, e2, e3 = _local_spin_frame(self.gs_spins[m])
            self.u[m] = e1 + 1j * e2
            self.v[m] = e3

        # Precompute q=0 exchange matrix (including 2*A_m) and static longitudinal terms
        self._j0 = hamiltonian.fourier_exchange(np.zeros(3), include_anisotropy=True)
        self._diag_shift = np.zeros(self.n_sub, dtype=np.float64)
        for m in range(self.n_sub):
            ex_sum = 0.0
            for l in range(self.n_sub):
                ex_sum += self.spin_lengths[l] * float(np.real(self.v[m] @ self._j0[m, l] @ self.v[l]))
            # Note: single-ion A_m contributes -2 S_m (v_m^T A_m v_m) to diagonal shift, which is
            # already inside _j0[m, m] = J_{mm}(0) + 2*A_m!
            # Wait: check single-ion anisotropy S_m^T A_m S_m expansion carefully:
            # S_m = (S_m - b_m^\dagger b_m) v_m + sqrt(S_m/2)(u_m^* b_m + u_m b_m^\dagger)
            # Linear-in-b^\dagger b from S_m^T A_m S_m is:
            # S_m * (u_m^T A_m u_m^*) b_m^\dagger b_m - 2 S_m (v_m^T A_m v_m) b_m^\dagger b_m
            # Because J_{mm}(0) has +2*A_m:
            # 0.5 * S_m * u_m^T (2 A_m) u_m^* = S_m * u_m^T A_m u_m^* (exact!)
            # - S_m * v_m^T (2 A_m) v_m = -2 S_m v_m^T A_m v_m (exact!)
            # Wait: in a classical bilinear term 0.5*(S_i^T J S_j + S_j^T J^T S_i), expanding S_i and S_j
            # gives -S_l v_m^T J_{ml}(0) v_l. Since A_m has NO 0.5 factor, its expansion is -2 S_m v_m^T A_m v_m
            # which equals -S_m v_m^T (2 A_m) v_m! Both match 2*A_m identically!
            zeeman_proj = float(np.dot(hamiltonian.zeeman_mev[m], self.v[m]))
            self._diag_shift[m] = ex_sum - zeeman_proj

        self._sqrt_S = np.sqrt(self.spin_lengths)
        self._frac_mag = hamiltonian.material.magnetic_frac_coords()

    def _build_bdg(self, jq: np.ndarray) -> np.ndarray:
        """Build 2N x 2N Hermitian Bogoliubov-de Gennes matrix H_BdG(q) from J(q)."""
        n = self.n_sub
        sqrt_ss = self._sqrt_S[:, None] * self._sqrt_S[None, :]

        # A_{mn}(q) = 0.5 * sqrt(S_m S_n) * u_m^T J_{mn}(q) u_n^* - delta_{mn} * diag_shift_m
        # B_{mn}(q) = 0.5 * sqrt(S_m S_n) * u_m^T J_{mn}(q) u_n
        A = 0.5 * sqrt_ss * np.einsum("mi,mnij,nj->mn", self.u, jq, self.u.conj())
        A[np.arange(n), np.arange(n)] -= self._diag_shift
        B = 0.5 * sqrt_ss * np.einsum("mi,mnij,nj->mn", self.u, jq, self.u)

        # Ensure exact Hermiticity of H_BdG
        H = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        H[:n, :n] = A
        H[:n, n:] = B
        H[n:, :n] = B.conj().T
        H[n:, n:] = A.conj()
        return 0.5 * (H + H.conj().T)

    def _colpa_diagonalize(self, H_bdg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Colpa Cholesky para-unitary diagonalization returning `(energies_asc, T_matrix)`."""
        n = self.n_sub
        eigs = np.linalg.eigvalsh(H_bdg)
        scale = max(float(np.max(np.abs(eigs))), 1.0)
        min_eig = float(np.min(eigs))
        if min_eig < -1e-5 * scale:
            raise UnstableMagneticStateError(
                f"Magnon instability detected: H_BdG has negative eigenvalue {min_eig:.4e} meV."
            )

        g = np.diag(np.concatenate([np.ones(n), -np.ones(n)]))

        # Exact para-unitary frequencies from g @ H_bdg avoid O(sqrt(eps)) Goldstone bias
        if min_eig > 1e-10 * scale:
            eps = 0.0
            H_reg = H_bdg
        else:
            eps = max(1e-12 * scale, -min_eig + 1e-13 * scale)
            H_reg = H_bdg + eps * np.eye(2 * n, dtype=np.complex128)

        L = np.linalg.cholesky(H_reg)
        K = L.conj().T

        M = K @ g @ K.conj().T
        M = 0.5 * (M + M.conj().T)
        evals, U = np.linalg.eigh(M)

        order_desc = np.argsort(evals)[::-1]
        evals = evals[order_desc]
        U = U[:, order_desc]

        abs_evals = np.maximum(np.abs(evals), 0.0)
        T = np.linalg.solve(K, U * np.sqrt(abs_evals)[None, :])

        if eps > 0.0:
            # At near-singular / Goldstone q-points, compute exact frequencies via g @ H_bdg.
            # Defective Jordan zero blocks incur O(sqrt(eps_mach)) ~ 1e-8 * scale noise, which
            # we snap cleanly when H_bdg itself has exact zero eigenvalues.
            d_eigs = np.linalg.eigvals(g @ H_bdg)
            d_real = np.sort(np.real(d_eigs))[::-1][:n]
            energies = np.maximum(np.sort(d_real), 0.0)
            if min_eig < 1e-11 * scale:
                energies = np.where(energies < 1e-6 * scale, 0.0, energies)
            asc = np.argsort(evals[:n])
            T_phys = T[:, asc]
        else:
            pos_energies = evals[:n]
            asc = np.argsort(pos_energies)
            energies = np.maximum(pos_energies[asc], 0.0)
            T_phys = T[:, asc]

        return energies, T_phys

    def solve(
        self,
        q_points: np.ndarray | KPath,
        temperature_K: float = 0.0,
    ) -> LSWTResult:
        """Solve spin-wave energies and 3x3 dynamical structure factors along `q_points`."""
        kpath = q_points if isinstance(q_points, KPath) else None
        q_arr = kpath.q_rlu if kpath is not None else np.asarray(q_points, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]

        nq = q_arr.shape[0]
        n = self.n_sub
        jq_all = self.hamiltonian.fourier_exchange(q_arr, include_anisotropy=True)

        energies = np.zeros((nq, n), dtype=np.float64)
        s_ab = np.zeros((nq, n, 3, 3), dtype=np.complex128)
        v_sub = np.zeros((nq, n, n, 3), dtype=np.complex128)
        bose_all = np.ones((nq, n), dtype=np.float64)

        # Precompute sqrt(S_m / 2) / sqrt(N_sub)
        pref = np.sqrt(self.spin_lengths / 2.0) / np.sqrt(n)

        for iq in range(nq):
            H_bdg = self._build_bdg(jq_all[iq])
            w_q, T_phys = self._colpa_diagonalize(H_bdg)
            energies[iq] = w_q

            # Phase e^{-i 2 pi q . f_m}
            phases = np.exp(-1j * 2.0 * np.pi * (self._frac_mag @ q_arr[iq]))

            T_top = T_phys[:n, :]      # (n, n)
            T_bot = T_phys[n:, :]      # (n, n)
            c_u = (pref * phases)[:, None] * self.u            # (n, 3)
            c_u_star = (pref * phases)[:, None] * self.u.conj()  # (n, 3)

            # Sublattice-resolved transition amplitudes V_{nu, m, alpha}
            # Summing over m yields V_{alpha, nu} = (c_u.T @ T_bot + c_u_star.T @ T_top)[alpha, nu]
            v_iq = (
                c_u[None, :, :] * T_bot.T[:, :, None]
                + c_u_star[None, :, :] * T_top.T[:, :, None]
            )  # (n_modes, n_sub, 3)
            v_sub[iq] = v_iq
            V = np.sum(v_iq, axis=1).T  # (3, n_modes)

            bose = np.ones(n, dtype=np.float64)
            if temperature_K > 0.0:
                beta = 1.0 / (KB_MEV_PER_K * temperature_K)
                safe_w = np.maximum(w_q, 1e-4)
                bose = 1.0 + 1.0 / np.expm1(beta * safe_w)
            bose_all[iq] = bose

            for nu in range(n):
                v_nu = V[:, nu]
                s_ab[iq, nu] = bose[nu] * np.outer(v_nu, v_nu.conj())

        s_trace = np.real(np.trace(s_ab, axis1=-2, axis2=-1))
        meta = dict(self.hamiltonian.metadata)
        meta["solver"] = "colpa_lswt"
        return LSWTResult(
            q_rlu=q_arr,
            energies_mev=energies,
            s_alpha_beta=s_ab,
            s_trace=s_trace,
            kpath=kpath,
            temperature_K=float(temperature_K),
            v_sublattice=v_sub,
            bose_factors=bose_all,
            metadata=meta,
        )


def altermagnetic_magnon_chirality(
    lswt_result: LSWTResult,
    neel_axis: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> dict[str, Any]:
    """Compute circular magnon chirality C_nu(q) = 2 Im(e1^T S_nu(q) e2) and chiral splitting.

    Separates positive-chirality and negative-chirality magnon branches across `q_rlu`
    and quantifies altermagnetic band splitting even when spin polarization is staggered.
    """
    e1, e2, _ = _local_spin_frame(np.asarray(neel_axis, dtype=np.float64))
    nq, n_sub = lswt_result.energies_mev.shape
    if n_sub < 2 or n_sub % 2 != 0:
        raise ValueError(f"altermagnetic_magnon_chirality requires an even number of sublattices >= 2, got {n_sub}.")

    s_ab = lswt_result.s_alpha_beta
    v_sub = lswt_result.v_sublattice
    chirality = np.zeros((nq, n_sub), dtype=np.float64)
    coherent_chirality = np.zeros((nq, n_sub), dtype=np.float64)
    for iq in range(nq):
        for nu in range(n_sub):
            coh = float(2.0 * np.imag(e1 @ s_ab[iq, nu] @ e2))
            coherent_chirality[iq, nu] = coh
            if v_sub is not None:
                v_modes = v_sub[iq, nu]  # (N_sub, 3)
                p1 = v_modes @ e1
                p2 = v_modes @ e2
                bose_nu = float(lswt_result.bose_factors[iq, nu]) if lswt_result.bose_factors is not None else 1.0
                chirality[iq, nu] = float(bose_nu * 2.0 * np.sum(np.imag(p1 * np.conj(p2))))
            else:
                chirality[iq, nu] = coh

    half = n_sub // 2
    branch_w_plus = np.zeros((nq, half), dtype=np.float64)
    branch_w_minus = np.zeros((nq, half), dtype=np.float64)
    omega_plus = np.zeros(nq, dtype=np.float64)
    omega_minus = np.zeros(nq, dtype=np.float64)
    chiral_splitting = np.zeros(nq, dtype=np.float64)

    for iq in range(nq):
        order = np.argsort(chirality[iq])
        neg_idx = order[:half]
        pos_idx = order[half:]
        w_neg = np.sort(lswt_result.energies_mev[iq, neg_idx])
        w_pos = np.sort(lswt_result.energies_mev[iq, pos_idx])
        branch_w_minus[iq] = w_neg
        branch_w_plus[iq] = w_pos
        diff = w_pos - w_neg
        k_best = int(np.argmax(np.abs(diff)))
        omega_plus[iq] = w_pos[k_best]
        omega_minus[iq] = w_neg[k_best]
        chiral_splitting[iq] = diff[k_best]

    branch_splitting = branch_w_plus - branch_w_minus
    return {
        "q_rlu": lswt_result.q_rlu,
        "chirality": chirality,
        "coherent_chirality": coherent_chirality,
        "omega_plus_mev": omega_plus,
        "omega_minus_mev": omega_minus,
        "chiral_splitting_mev": chiral_splitting,
        "branch_splitting_mev": branch_splitting,
        "max_abs_splitting_mev": float(np.max(np.abs(branch_splitting))),
    }
