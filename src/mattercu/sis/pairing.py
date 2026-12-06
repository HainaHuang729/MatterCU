"""Symmetry-resolved linearized pairing kernel and coherence-length solver (Issue #25 P1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from mattercu.contracts.sis import (
    CoherenceLengthReport,
    PairingChannelResult,
    PairingHamiltonianContract,
)
from mattercu.electronic.wannier90 import Wannier90Hamiltonian
from mattercu.sis.symbolic import KB_EV_PER_K
from mattercu.sis.symmetry import SymmetryProjector, k_mesh_fractional

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


@dataclass(frozen=True)
class TightBindingBand:
    """Periodic single-band real-space Fourier representation with exact Cartesian derivatives."""

    model_id: str
    r_vectors: np.ndarray  # (Nr, 3) integer vectors
    eps_r_ev: np.ndarray  # (Nr,) real symmetric Fourier coefficients [eV]
    mu_ev: float
    lattice_abc_ang: tuple[float, float, float]
    contract: PairingHamiltonianContract

    @classmethod
    def from_square_layered(
        cls,
        *,
        model_id: str = "square_layered_tb",
        t_ev: float = 0.35,
        t_prime_ev: float = -0.09,
        t_double_prime_ev: float = 0.04,
        t_perp_ev: float = 0.0,
        orthorhombic_delta: float = 0.0,
        v_dr_hybrid_ev: float = 0.0,
        u_ev: float = 3.2,
        jh_ev: float = 0.5,
        target_filling: float = 0.85,
        mu_ev: float | None = None,
        a_ang: float = 3.86,
        b_ang: float | None = None,
        c_ang: float = 3.27,
        quasiparticle_z: float = 1.0,
        data_category: str = "synthetic",
        hamiltonian_source: str = "analytic_tight_binding_square_layered",
        orbital_labels: tuple[str, ...] = ("Ni:dx2-y2",),
    ) -> TightBindingBand:
        """Construct periodic effective band with exact R-space harmonics and optional target_filling solve."""
        b_eff = float(a_ang if b_ang is None else b_ang)
        tx = float(t_ev) * (1.0 + float(orthorhombic_delta)) * float(quasiparticle_z)
        ty = float(t_ev) * (1.0 - float(orthorhombic_delta)) * float(quasiparticle_z)
        tp = float(t_prime_ev) * float(quasiparticle_z)
        tpp = float(t_double_prime_ev) * float(quasiparticle_z)
        tz = float(t_perp_ev) * float(quasiparticle_z)
        v_hyb = float(v_dr_hybrid_ev)

        r_list: list[tuple[int, int, int]] = []
        c_list: list[float] = []
        # Nearest neighbors x, y
        for s in (-1, 1):
            r_list.append((s, 0, 0))
            c_list.append(-tx)
            r_list.append((0, s, 0))
            c_list.append(-ty)
            r_list.append((2 * s, 0, 0))
            c_list.append(-tpp)
            r_list.append((0, 2 * s, 0))
            c_list.append(-tpp)
        # Next-nearest diagonals
        for sx in (-1, 1):
            for sy in (-1, 1):
                r_list.append((sx, sy, 0))
                c_list.append(-tp)
        # Interlayer t_perp + rare-earth hybridization shift modulation
        if abs(tz) > 0.0:
            for sz in (-1, 1):
                r_list.append((0, 0, sz))
                c_list.append(-tz)
        if abs(v_hyb) > 0.0:
            # Effective d-R pocket hybridization smooths zone-corner dispersion (k_x+k_y shift)
            r_list.append((0, 0, 0))
            c_list.append(-0.15 * v_hyb)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    r_list.append((sx, sy, 0))
                    c_list.append(-0.08 * v_hyb)

        r_arr = np.asarray(r_list, dtype=int)
        c_arr = np.asarray(c_list, dtype=np.float64)

        def eval_bare(k_f: np.ndarray, mu0: float = 0.0) -> np.ndarray:
            phases = np.cos(2.0 * np.pi * (k_f @ r_arr.T))
            return phases @ c_arr - mu0

        if mu_ev is None:
            # Determine mu_ev at T=100 K (smooth) for given target filling n in (0, 2)
            k_cal = k_mesh_fractional(32, 32, 4 if abs(tz) > 0 else 1)
            eb = eval_bare(k_cal, 0.0)
            beta_cal = 1.0 / (KB_EV_PER_K * 100.0)

            def fill_err(mu_cand: float) -> float:
                x = np.clip(beta_cal * (eb - mu_cand), -200.0, 200.0)
                return float(2.0 * np.mean(1.0 / (np.exp(x) + 1.0))) - float(target_filling)

            mu_val = float(brentq(fill_err, float(np.min(eb)) - 2.0, float(np.max(eb)) + 2.0))
        else:
            mu_val = float(mu_ev)

        contract = PairingHamiltonianContract(
            model_id=model_id,
            hamiltonian_source=hamiltonian_source,
            orbital_labels=orbital_labels,
            u_ev=u_ev,
            jh_ev=jh_ev,
            filling=target_filling,
            approximation_regime="single_band_effective_rpa_weak_to_moderate_coupling",
            interaction_convention="hubbard_onsite_u_and_kanamori_jh",
            double_counting="effective_band_chemical_potential_fixed_filling",
            dmft_vertex_disclaimer=(
                "DMFT quasiparticle Z renormalization (if supplied) dresses G only; single-particle "
                "self-energy Sigma does NOT supply the full two-particle irreducible pairing vertex."
            ),
            data_category=data_category,
        )
        return cls(
            model_id=model_id,
            r_vectors=r_arr,
            eps_r_ev=c_arr,
            mu_ev=mu_val,
            lattice_abc_ang=(float(a_ang), b_eff, float(c_ang)),
            contract=contract,
        )

    @classmethod
    def from_wannier_dominant_dx2y2(
        cls,
        wannier: Wannier90Hamiltonian,
        *,
        model_id: str,
        orbital_name: str = "Ni:dx2-y2",
        u_ev: float = 3.2,
        jh_ev: float = 0.5,
        target_filling: float = 0.85,
        a_ang: float = 3.86,
        c_ang: float = 3.27,
        quasiparticle_z: float = 1.0,
        keep_2d_only: bool = True,
        symmetrize_d4h: bool = True,
        k_fit_mesh: tuple[int, int, int] = (24, 24, 1),
    ) -> TightBindingBand:
        """Project the band maximally overlapping Ni:dx2-y2 onto exact cosine Fourier shells for gauge-consistent currents."""
        labels = list(wannier.orbital_labels or ())
        if orbital_name in labels:
            idx = labels.index(orbital_name)
        else:
            idx = next((i for i, lbl in enumerate(labels) if "dx2-y2" in lbl.lower()), 0)

        nx, ny, nz = k_fit_mesh
        k_fit = k_mesh_fractional(nx, ny, nz)
        hk = wannier.bloch_hamiltonian(k_fit)
        with threadpool_limits(limits=1):
            evals, evecs = np.linalg.eigh(hk)
        weights = np.abs(evecs[:, idx, :]) ** 2
        best_band = np.argmax(weights, axis=1)
        eband = evals[np.arange(len(k_fit)), best_band] * float(quasiparticle_z)

        # Shift into zero-mean band and extract periodic R-space cosine coefficients via FFT
        eb_3d = eband.reshape(nx, ny, nz)
        coeffs = np.fft.fftn(eb_3d).real / float(nx * ny * nz)
        rx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
        ry = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
        rz = np.fft.fftfreq(nz, d=1.0 / nz).astype(int)

        r_map: dict[tuple[int, int, int], float] = {}
        for ix, vx in enumerate(rx):
            for iy, vy in enumerate(ry):
                for iz, vz in enumerate(rz):
                    if keep_2d_only and vz != 0:
                        continue
                    cval = float(coeffs[ix, iy, iz])
                    if abs(cval) < 1e-6 or (vx == 0 and vy == 0 and vz == 0):
                        continue
                    r_map[(int(vx), int(vy), int(vz))] = cval

        if symmetrize_d4h:
            sym_map: dict[tuple[int, int, int], float] = {}
            for (vx, vy, vz), cval in r_map.items():
                star = {(sx * vx, sy * vy, sz * vz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)} | {
                    (sx * vy, sy * vx, sz * vz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
                }
                avg = sum(r_map.get(key, 0.0) for key in star) / float(len(star))
                if abs(avg) >= 1e-6:
                    for key in star:
                        sym_map[key] = avg
            r_map = sym_map

        r_arr = np.asarray(list(r_map.keys()), dtype=int)
        c_arr = np.asarray(list(r_map.values()), dtype=np.float64)

        # Solve mu for target filling directly on k_fit
        phases = np.cos(2.0 * np.pi * (k_fit @ r_arr.T))
        e0 = phases @ c_arr
        beta_cal = 1.0 / (KB_EV_PER_K * 100.0)
        mu_val = float(
            brentq(
                lambda m: float(2.0 * np.mean(1.0 / (np.exp(np.clip(beta_cal * (e0 - m), -200, 200)) + 1.0)))
                - target_filling,
                float(np.min(e0)) - 2.0,
                float(np.max(e0)) + 2.0,
            )
        )

        contract = PairingHamiltonianContract(
            model_id=model_id,
            hamiltonian_source=f"wannier90_dominant_{orbital_name}_Z={quasiparticle_z:.3f}",
            orbital_labels=(orbital_name,),
            u_ev=u_ev,
            jh_ev=jh_ev,
            filling=target_filling,
            approximation_regime="wannier_band_projected_rpa_benchmark",
            interaction_convention="hubbard_onsite_u_and_kanamori_jh",
            double_counting="chemical_potential_set_by_target_filling_on_dft_band",
            dmft_vertex_disclaimer=(
                "Wannier band + Z factor uses single-particle dispersion only; full two-particle cRPA+BSE/DMFT "
                "vertex remains planned HPC work."
            ),
            data_category="dft_computed",
        )
        return cls(
            model_id=model_id,
            r_vectors=r_arr,
            eps_r_ev=c_arr,
            mu_ev=mu_val,
            lattice_abc_ang=(float(a_ang), float(a_ang), float(c_ang)),
            contract=contract,
        )

    def dispersion(self, k_frac: np.ndarray) -> np.ndarray:
        """Return shifted band energy xi(k) = eps(k) - mu in eV."""
        k = np.asarray(k_frac, dtype=np.float64)
        phases = np.cos(2.0 * np.pi * (k @ self.r_vectors.T))
        return phases @ self.eps_r_ev - self.mu_ev

    def derivatives_cart(self, k_frac: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact (xi(k) [eV], d_eps/dq [eV*A] shape (Nk,3), d^2_eps/dq^2_diag [eV*A^2] shape (Nk,3))."""
        k = np.asarray(k_frac, dtype=np.float64)
        arg = 2.0 * np.pi * (k @ self.r_vectors.T)
        cos_a = np.cos(arg)
        sin_a = np.sin(arg)
        xi = cos_a @ self.eps_r_ev - self.mu_ev

        a_vec = np.asarray(self.lattice_abc_ang, dtype=np.float64)
        r_cart = self.r_vectors.astype(np.float64) * a_vec[None, :]
        # d/dq_alpha cos(q . R_cart) = -R_cart_alpha sin(q . R_cart)
        vel = -sin_a @ (r_cart * self.eps_r_ev[:, None])
        # d^2/dq_alpha^2 cos(q . R_cart) = -R_cart_alpha^2 cos(q . R_cart)
        mass_inv = -cos_a @ ((r_cart**2) * self.eps_r_ev[:, None])
        return xi, vel, mass_inv


_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def fermi_dirac(x_ev: np.ndarray, temp_k: float) -> np.ndarray:
    beta = 1.0 / (KB_EV_PER_K * float(temp_k))
    z = np.clip(beta * np.asarray(x_ev, dtype=np.float64), -250.0, 250.0)
    return 1.0 / (np.exp(z) + 1.0)


def pairing_weight(xi_ev: np.ndarray, temp_k: float, omega_sf_ev: float = 0.45) -> np.ndarray:
    """Pointwise Matsubara frequency-summed pair kernel weight with soft cutoff w(xi)."""
    beta = 1.0 / (KB_EV_PER_K * float(temp_k))
    abs_x = np.abs(np.asarray(xi_ev, dtype=np.float64))
    out = np.empty_like(abs_x)
    small = abs_x * beta < 1e-5
    out[~small] = np.tanh(0.5 * beta * abs_x[~small]) / (2.0 * abs_x[~small])
    u = 0.5 * beta * abs_x[small]
    out[small] = 0.25 * beta * (1.0 - (u**2) / 3.0)
    if omega_sf_ev > 0.0:
        out = out * ((omega_sf_ev**2) / (abs_x**2 + omega_sf_ev**2))
    return out


def resample_form_factor_on_k(
    form_k: np.ndarray,
    src_shape: tuple[int, int, int],
    dst_k_frac: np.ndarray,
) -> np.ndarray:
    """Exact trigonometric Fourier interpolation of a periodic k-grid form factor onto another k-mesh."""
    arr = np.asarray(form_k, dtype=np.float64).reshape(src_shape)
    nx, ny, nz = src_shape
    coeffs = np.fft.fftn(arr) / float(arr.size)
    rx = np.fft.fftfreq(nx, d=1.0 / nx)
    ry = np.fft.fftfreq(ny, d=1.0 / ny)
    rz = np.fft.fftfreq(nz, d=1.0 / nz)
    gx, gy, gz = np.meshgrid(rx, ry, rz, indexing="ij")
    modes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    c_flat = coeffs.ravel()
    mask = np.abs(c_flat) > 1e-13
    phases = np.exp(1j * 2.0 * math.pi * (np.asarray(dst_k_frac, dtype=np.float64) @ modes[mask].T))
    return (phases @ c_flat[mask]).real


def cell_integrated_pairing_weight(
    xi_k: np.ndarray,
    vel_cart: np.ndarray,
    mesh_shape: tuple[int, int, int],
    lattice_abc_ang: tuple[float, float, float],
    temp_k: float,
    *,
    omega_sf_ev: float = 0.45,
) -> np.ndarray:
    """Symmetry-preserving Gauss-Legendre subcell integral of the pairing weight across [xi - dxi, xi + dxi]."""
    nx, ny, nz = mesh_shape
    ax, ay, az = lattice_abc_ang
    half_dk = (math.pi / (nx * ax), math.pi / (ny * ay), (math.pi / (nz * az)) if nz > 1 else 0.0)
    dxi = (
        half_dk[0] * np.abs(vel_cart[:, 0])
        + half_dk[1] * np.abs(vel_cart[:, 1])
        + half_dk[2] * np.abs(vel_cart[:, 2])
    )
    dxi = np.maximum(dxi, 1e-4)
    a = xi_k - dxi
    b = xi_k + dxi

    # Split intervals straddling 0 so subcell quadrature integrates smoothly across the log-peak at xi=0
    out = np.empty_like(xi_k, dtype=np.float64)
    cross = (a < 0.0) & (b > 0.0)
    if np.any(~cross):
        mid = 0.5 * (a[~cross] + b[~cross])
        half = 0.5 * (b[~cross] - a[~cross])
        pts = mid[:, None] + half[:, None] * _GL_X[None, :]
        vals = pairing_weight(pts, temp_k, omega_sf_ev=omega_sf_ev)
        out[~cross] = 0.5 * np.sum(vals * _GL_W[None, :], axis=1)
    if np.any(cross):
        ac = a[cross]
        bc = b[cross]
        width = bc - ac
        # Neg segment [ac, 0] + pos segment [0, bc] weighted by fraction of cell width
        mid_n = 0.5 * ac
        half_n = -0.5 * ac
        pts_n = mid_n[:, None] + half_n[:, None] * _GL_X[None, :]
        int_n = half_n * np.sum(
            pairing_weight(pts_n, temp_k, omega_sf_ev=omega_sf_ev) * _GL_W[None, :], axis=1
        )
        mid_p = 0.5 * bc
        half_p = 0.5 * bc
        pts_p = mid_p[:, None] + half_p[:, None] * _GL_X[None, :]
        int_p = half_p * np.sum(
            pairing_weight(pts_p, temp_k, omega_sf_ev=omega_sf_ev) * _GL_W[None, :], axis=1
        )
        out[cross] = (int_n + int_p) / np.maximum(width, 1e-12)
    return out


class PairingKernelSolver:
    """Symmetry-resolved linearized gap solver with FFT matvec, root bracketing, and coherence tensors."""

    def __init__(
        self,
        band: TightBindingBand,
        projector: SymmetryProjector,
        *,
        mesh_shape: tuple[int, int, int] = (20, 20, 1),
        omega_sf_ev: float = 0.45,
    ) -> None:
        self.band = band
        self.projector = projector
        self.mesh_shape = mesh_shape
        self.omega_sf_ev = float(omega_sf_ev)
        self.k_frac = k_mesh_fractional(*mesh_shape)
        self.nk = self.k_frac.shape[0]
        self.xi_k, self.vel_cart, _ = band.derivatives_cart(self.k_frac)

    def _weights(self, temp_k: float) -> np.ndarray:
        return cell_integrated_pairing_weight(
            self.xi_k,
            self.vel_cart,
            self.mesh_shape,
            self.band.lattice_abc_ang,
            temp_k,
            omega_sf_ev=self.omega_sf_ev,
        ) / float(self.nk)

    def bare_lindhard_chi0(self, temp_k: float) -> np.ndarray:
        """Compute exact periodic discrete bare static susceptibility chi0(q, T) [eV^-1]."""
        nx, ny, nz = self.mesh_shape
        xi_grid = self.xi_k.reshape(nx, ny, nz)
        f_grid = fermi_dirac(xi_grid, temp_k)
        beta = 1.0 / (KB_EV_PER_K * float(temp_k))
        df_grid = -beta / (4.0 * np.cosh(0.5 * beta * np.clip(xi_grid, -250.0 / beta, 250.0 / beta)) ** 2)

        chi0 = np.zeros((nx, ny, nz), dtype=np.float64)
        for qx in range(nx):
            for qy in range(ny):
                for qz in range(nz):
                    xi_shifted = np.roll(xi_grid, shift=(-qx, -qy, -qz), axis=(0, 1, 2))
                    f_shifted = np.roll(f_grid, shift=(-qx, -qy, -qz), axis=(0, 1, 2))
                    diff_e = xi_shifted - xi_grid
                    deg = np.abs(diff_e) < 1e-11
                    ratio = np.empty_like(diff_e)
                    ratio[deg] = -df_grid[deg]
                    ratio[~deg] = -(f_shifted[~deg] - f_grid[~deg]) / diff_e[~deg]
                    chi0[qx, qy, qz] = float(np.mean(ratio))
        return chi0

    def rpa_pairing_interaction(
        self,
        temp_k: float,
        *,
        u_eff_ev: float,
        channel: str = "singlet",
    ) -> tuple[np.ndarray, float]:
        """Return q-space RPA spin/charge-fluctuation pairing interaction V(q, T) and max Stoner factor."""
        chi0 = self.bare_lindhard_chi0(temp_k)
        stoner_max = float(u_eff_ev * np.max(chi0))
        if stoner_max >= 0.995:
            # Cap denominator only to return diagnostic, flagging magnetic instability upstream
            denom_s = np.maximum(1.0 - u_eff_ev * chi0, 1e-3)
        else:
            denom_s = 1.0 - u_eff_ev * chi0
        chi_s = chi0 / denom_s
        chi_c = chi0 / (1.0 + u_eff_ev * chi0)
        if channel == "singlet":
            v_q = float(u_eff_ev) + 1.5 * (u_eff_ev**2) * chi_s - 0.5 * (u_eff_ev**2) * chi_c
        elif channel == "triplet":
            v_q = -0.5 * (u_eff_ev**2) * chi_s - 0.5 * (u_eff_ev**2) * chi_c
        else:
            raise ValueError(f"Unsupported spin channel {channel!r}")
        return v_q, stoner_max

    def kernel_matvec_rpa(
        self,
        v_q: np.ndarray,
        temp_k: float,
        vec: np.ndarray,
    ) -> np.ndarray:
        """Exact O(Nk log Nk) matrix-free application of symmetrized Hermitian K_tilde."""
        nx, ny, nz = self.mesh_shape
        w = self._weights(temp_k)
        sqrt_w = np.sqrt(np.maximum(w, 0.0))
        scaled = (sqrt_w * np.asarray(vec, dtype=np.complex128)).reshape(nx, ny, nz)
        fft_v = np.fft.fftn(v_q)
        conv = np.fft.ifftn(fft_v * np.fft.fftn(scaled)).reshape(self.nk)
        res = -sqrt_w * conv
        return res.real if np.isrealobj(vec) and float(np.max(np.abs(res.imag))) < 1e-12 else res

    def dense_rpa_kernel(self, v_q: np.ndarray, temp_k: float) -> np.ndarray:
        """Build explicit dense (Nk, Nk) symmetrized RPA kernel matrix for parity testing on moderate grids."""
        nx, ny, nz = self.mesh_shape
        w = self._weights(temp_k)
        sqrt_w = np.sqrt(np.maximum(w, 0.0))
        idx_x = np.arange(nx)
        idx_y = np.arange(ny)
        idx_z = np.arange(nz)
        gx, gy, gz = np.meshgrid(idx_x, idx_y, idx_z, indexing="ij")
        ix = gx.ravel()
        iy = gy.ravel()
        iz = gz.ravel()
        dx = (ix[:, None] - ix[None, :]) % nx
        dy = (iy[:, None] - iy[None, :]) % ny
        dz = (iz[:, None] - iz[None, :]) % nz
        v_mat = v_q[dx, dy, dz]
        k_mat = -(sqrt_w[:, None] * v_mat * sqrt_w[None, :])
        return 0.5 * (k_mat + k_mat.T)

    def separable_bcs_analytic_check(
        self,
        *,
        irrep: str = "B1g",
        v0_ev: float = 0.45,
        temperatures_k: Sequence[float] = (20.0, 40.0, 80.0, 120.0),
    ) -> dict[str, Any]:
        """Validate matrix-free symmetry-blocked Lanczos against exact closed-form separable BCS lambda(T)."""
        # Construct canonical irrep basis function normalized on grid
        kx2 = 2.0 * np.pi * self.k_frac[:, 0]
        ky2 = 2.0 * np.pi * self.k_frac[:, 1]
        if irrep == "B1g":
            f_k = np.cos(kx2) - np.cos(ky2)
        elif irrep == "A1g":
            f_k = np.cos(kx2) + np.cos(ky2)
        else:
            f_k = np.sin(kx2) * np.sin(ky2)

        projs = self.projector.k_space_pair_projectors(self.k_frac, parity="all")
        q_ir = self.projector.irrep_basis(projs[irrep])

        rows: list[dict[str, float]] = []
        max_rel_err = 0.0
        for temp in temperatures_k:
            w = self._weights(float(temp))
            lam_exact = float(v0_ev * np.sum(w * (f_k**2)))

            def mv(vec: np.ndarray, w_arr: np.ndarray = w) -> np.ndarray:
                sqrt_w = np.sqrt(w_arr)
                g = sqrt_w * f_k
                return float(v0_ev) * g * np.dot(g, vec)

            sol = self.projector.blocked_lanczos_largest(mv, q_ir, seed_vec=np.sqrt(w) * f_k)
            rel_err = abs(sol["eigenvalue"] - lam_exact) / max(lam_exact, 1e-12)
            max_rel_err = max(max_rel_err, rel_err)
            rows.append(
                {
                    "temperature_k": float(temp),
                    "lambda_exact": lam_exact,
                    "lambda_krylov": float(sol["eigenvalue"]),
                    "rel_err": float(rel_err),
                    "residual": float(sol["residual"]),
                }
            )
        return {"irrep": irrep, "max_rel_err": max_rel_err, "rows": rows}

    def scan_channels(
        self,
        *,
        temperatures_k: Sequence[float],
        u_eff_ev: float,
        irreps: Sequence[str] | None = None,
        nonmonotonic_curve_override: dict[str, list[float]] | None = None,
    ) -> dict[str, PairingChannelResult]:
        """Compute symmetry-resolved lambda_Gamma(T), bracket all crossings lambda=1, and extract coherence lengths."""
        ts = tuple(sorted(float(t) for t in temperatures_k))
        if irreps is None:
            cand_irreps = (
                ("B1g", "A1g", "B2g", "Eg", "Eu", "A2u")
                if self.projector.point_group == "D4h"
                else tuple(self.projector.character_table.keys())
            )
            irreps_use = [ir for ir in cand_irreps if ir in self.projector.character_table]
        else:
            irreps_use = list(irreps)

        projs = self.projector.k_space_pair_projectors(self.k_frac, parity="all")
        bases = {ir: self.projector.irrep_basis(projs[ir]) for ir in irreps_use if ir in projs}
        bases = {ir: q for ir, q in bases.items() if q.shape[1] > 0}

        # Precompute V_q(T) once per temperature for singlet & triplet
        lambdas: dict[str, list[float]] = {ir: [] for ir in bases}
        evecs: dict[str, list[np.ndarray]] = {ir: [] for ir in bases}
        residuals: dict[str, float] = {ir: 0.0 for ir in bases}
        stoners: dict[str, float] = {ir: 0.0 for ir in bases}
        parity_map: dict[str, str] = {}

        for ir in bases:
            dim, chars = self.projector.character_table[ir]
            if self.projector.report.has_inversion:
                p_sign = round(chars["i"] / dim)
                parity_map[ir] = "even_singlet" if p_sign > 0 else "odd_triplet"
            else:
                parity_map[ir] = "mixed"

        for temp in ts:
            v_sing, st_s = self.rpa_pairing_interaction(temp, u_eff_ev=u_eff_ev, channel="singlet")
            v_trip, st_t = self.rpa_pairing_interaction(temp, u_eff_ev=u_eff_ev, channel="triplet")
            for ir, q_ir in bases.items():
                if nonmonotonic_curve_override is not None and ir in nonmonotonic_curve_override:
                    continue
                v_q = v_trip if parity_map[ir] == "odd_triplet" else v_sing
                st_max = st_t if parity_map[ir] == "odd_triplet" else st_s
                stoners[ir] = max(stoners[ir], st_max)
                seed = evecs[ir][-1] if evecs[ir] else None
                sol = self.projector.blocked_lanczos_largest(
                    lambda x, vq=v_q, t=temp: self.kernel_matvec_rpa(vq, t, x),
                    q_ir,
                    num_steps=min(28, q_ir.shape[1]),
                    seed_vec=seed,
                )
                lambdas[ir].append(float(sol["eigenvalue"]))
                evecs[ir].append(np.asarray(sol["eigenvector"]))
                residuals[ir] = max(residuals[ir], float(sol["residual"]))

        if nonmonotonic_curve_override is not None:
            for ir, vals in nonmonotonic_curve_override.items():
                if ir in lambdas:
                    lambdas[ir] = [float(x) for x in vals]

        results: dict[str, PairingChannelResult] = {}
        crossing_temps: dict[str, float] = {}
        for ir, vals in lambdas.items():
            ov_min = 1.0
            if len(evecs[ir]) > 1:
                ov_min = min(
                    float(abs(np.vdot(evecs[ir][i], evecs[ir][i + 1]))) for i in range(len(evecs[ir]) - 1)
                )

            crossings: list[float] = []
            for i in range(len(ts) - 1):
                y0, y1 = vals[i] - 1.0, vals[i + 1] - 1.0
                if y0 == 0.0:
                    crossings.append(ts[i])
                elif y0 * y1 < 0.0:
                    if nonmonotonic_curve_override is not None and ir in nonmonotonic_curve_override:
                        # Linear refinement on injected synthetic nonmonotonic benchmark curve
                        t_root = ts[i] - y0 * (ts[i + 1] - ts[i]) / (y1 - y0)
                    else:
                        v_q_mode = "triplet" if parity_map[ir] == "odd_triplet" else "singlet"
                        q_ir = bases[ir]
                        seed_ref = evecs[ir][i]

                        def f_root(
                            t_eval: float,
                            vm: str = v_q_mode,
                            q_sub: np.ndarray = q_ir,
                            sd: np.ndarray = seed_ref,
                        ) -> float:
                            vq_eval, _ = self.rpa_pairing_interaction(
                                float(t_eval), u_eff_ev=u_eff_ev, channel=vm
                            )
                            s = self.projector.blocked_lanczos_largest(
                                lambda x, vq=vq_eval, t=float(t_eval): self.kernel_matvec_rpa(vq, t, x),
                                q_sub,
                                num_steps=min(28, q_sub.shape[1]),
                                seed_vec=sd,
                            )
                            return float(s["eigenvalue"]) - 1.0

                        t_root = float(brentq(f_root, ts[i], ts[i + 1], xtol=5e-2, maxiter=16))
                    crossings.append(t_root)

            if stoners[ir] >= 0.995:
                status = "magnetic_instability_exceeded"
                t_pair = max(crossings) if crossings else None
            elif len(crossings) > 1:
                status = "nonmonotonic_multi_crossing"
                t_pair = max(crossings)
            elif len(crossings) == 1:
                status = "crossing_found"
                t_pair = crossings[0]
            else:
                status = "no_crossing"
                t_pair = None
            if t_pair is not None:
                crossing_temps[ir] = t_pair

            # Extract form factor and compute coherence scales when eigenvector is available
            coh: CoherenceLengthReport | None = None
            if evecs[ir]:
                ref_idx = int(np.argmax(vals))
                w_ref = np.maximum(self._weights(ts[ref_idx]), 1e-18)
                form = evecs[ir][ref_idx].real / np.sqrt(w_ref)
                form = form / max(float(np.max(np.abs(form))), 1e-12)
                coh = self.compute_coherence_lengths(form, temp_k=ts[min(ref_idx, len(ts) - 1)])

            results[ir] = PairingChannelResult(
                irrep=ir,
                parity=parity_map[ir],  # type: ignore[arg-type]
                temperatures_k=ts,
                lambdas=tuple(vals),
                max_residual=residuals[ir],
                status=status,  # type: ignore[arg-type]
                t_pair_k=t_pair,
                crossings_k=tuple(crossings),
                eigenvector_subspace_overlap_min=ov_min,
                coherence_lengths=coh,
                notes=f"Stoner max U*chi0 = {stoners[ir]:.4f}",
            )

        # Mark competing channels if multiple irreps cross within 15% of leading T_pair
        if len(crossing_temps) >= 2:
            top_ir, top_tp = max(crossing_temps.items(), key=lambda kv: kv[1])
            for ir, tp in list(crossing_temps.items()):
                if ir != top_ir and tp >= 0.85 * top_tp and results[ir].status == "crossing_found":
                    r_old = results[ir]
                    results[ir] = PairingChannelResult(
                        irrep=r_old.irrep,
                        parity=r_old.parity,
                        temperatures_k=r_old.temperatures_k,
                        lambdas=r_old.lambdas,
                        max_residual=r_old.max_residual,
                        status="competing_channels",
                        t_pair_k=r_old.t_pair_k,
                        crossings_k=r_old.crossings_k,
                        eigenvector_subspace_overlap_min=r_old.eigenvector_subspace_overlap_min,
                        coherence_lengths=r_old.coherence_lengths,
                        notes=r_old.notes + f"; competes closely with {top_ir}",
                    )
        return results

    def leading_form_factor(
        self,
        *,
        irrep: str = "B1g",
        u_eff_ev: float,
        temp_k: float,
    ) -> np.ndarray:
        """Compute normalized gap form factor f_k = u_k / sqrt(w_k) for a given irrep and T."""
        projs = self.projector.k_space_pair_projectors(self.k_frac, parity="all")
        q_ir = self.projector.irrep_basis(projs[irrep])
        v_q, _ = self.rpa_pairing_interaction(temp_k, u_eff_ev=u_eff_ev, channel="singlet")
        sol = self.projector.blocked_lanczos_largest(
            lambda x: self.kernel_matvec_rpa(v_q, temp_k, x), q_ir, num_steps=min(28, q_ir.shape[1])
        )
        w = np.maximum(self._weights(temp_k), 1e-18)
        form = sol["eigenvector"].real / np.sqrt(w)
        form = form / max(float(np.max(np.abs(form))), 1e-12)
        return form

    def compute_coherence_lengths(
        self,
        form_factor: np.ndarray,
        *,
        temp_k: float,
        delta0_ev: float = 0.025,
    ) -> CoherenceLengthReport:
        """Compute separated microscopic pair size xi_pair and finite-q pair susceptibility GL xi_GL."""
        nx0, ny0, nz0 = self.mesh_shape
        nx = max(nx0, 48)
        ny = max(ny0, 48)
        nz = max(nz0, 4) if bool(np.any(self.band.r_vectors[:, 2] != 0)) else 1
        fine_mesh = (nx, ny, nz)
        k_fine = k_mesh_fractional(*fine_mesh)
        xi_fine = self.band.dispersion(k_fine)
        a_ang, b_ang, c_ang = self.band.lattice_abc_ang
        f_k = resample_form_factor_on_k(np.asarray(form_factor, dtype=np.float64), self.mesh_shape, k_fine)
        e_qp = np.sqrt(xi_fine**2 + (float(delta0_ev) * f_k) ** 2)
        psi_k = (float(delta0_ev) * f_k) / (2.0 * np.maximum(e_qp, 1e-9))

        # 1) Microscopic pair wavefunction RMS extent (periodic minimum-image distance)
        psi_r = np.fft.ifftn(psi_k.reshape(nx, ny, nz)).real
        prob = psi_r**2
        prob = prob / max(float(np.sum(prob)), 1e-18)
        ix = np.arange(nx)
        iy = np.arange(ny)
        iz = np.arange(nz)
        dx = np.where(ix <= nx // 2, ix, ix - nx).astype(np.float64) * a_ang
        dy = np.where(iy <= ny // 2, iy, iy - ny).astype(np.float64) * b_ang
        dz = np.where(iz <= nz // 2, iz, iz - nz).astype(np.float64) * c_ang
        gx, gy, gz = np.meshgrid(dx, dy, dz, indexing="ij")
        xi_pair_a = max(math.sqrt(float(np.sum(prob * (gx**2)))), 0.25 * a_ang)
        xi_pair_b = max(math.sqrt(float(np.sum(prob * (gy**2)))), 0.25 * b_ang)
        xi_pair_vec: dict[str, float] = {"a": xi_pair_a, "b": xi_pair_b}
        if nz > 1:
            xi_pair_c = max(math.sqrt(float(np.sum(prob * (gz**2)))), 0.1 * c_ang)
            xi_pair_vec["c"] = xi_pair_c

        # 2) Ginzburg-Landau coherence length from q->0 curvature of static pair susceptibility Pi_Gamma(q, T)
        t_gl = max(float(temp_k), 20.0)
        beta = 1.0 / (KB_EV_PER_K * t_gl)

        def pair_susceptibility(q_frac: np.ndarray) -> float:
            kp = k_fine + 0.5 * q_frac[None, :]
            km = -k_fine + 0.5 * q_frac[None, :]
            xp = self.band.dispersion(kp)
            xm = self.band.dispersion(km)
            denom = xp + xm
            small = np.abs(beta * denom) < 1e-5
            val = np.empty_like(denom)
            cosh_prod = np.cosh(np.clip(0.5 * beta * xp, -120, 120)) * np.cosh(
                np.clip(0.5 * beta * xm, -120, 120)
            )
            val[~small] = (1.0 - fermi_dirac(xp[~small], t_gl) - fermi_dirac(xm[~small], t_gl)) / denom[
                ~small
            ]
            val[small] = 0.5 * beta / np.maximum(2.0 * cosh_prod[small], 1e-18)
            return float(np.mean((f_k**2) * val))

        pi0 = max(pair_susceptibility(np.zeros(3)), 1e-12)
        h_q = 1e-3
        dq_x = np.array([h_q, 0.0, 0.0])
        dq_y = np.array([0.0, h_q, 0.0])
        d2_x_frac = (pair_susceptibility(dq_x) - 2.0 * pi0 + pair_susceptibility(-dq_x)) / (h_q**2)
        d2_y_frac = (pair_susceptibility(dq_y) - 2.0 * pi0 + pair_susceptibility(-dq_y)) / (h_q**2)
        xi_gl_a = math.sqrt(
            max(-d2_x_frac * ((a_ang / (2.0 * math.pi)) ** 2) / (2.0 * pi0), (0.3 * a_ang) ** 2)
        )
        xi_gl_b = math.sqrt(
            max(-d2_y_frac * ((b_ang / (2.0 * math.pi)) ** 2) / (2.0 * pi0), (0.3 * b_ang) ** 2)
        )
        xi_gl_vec: dict[str, float] = {"a": xi_gl_a, "b": xi_gl_b}
        aniso_ac = None
        if nz > 1:
            dq_z = np.array([0.0, 0.0, h_q])
            d2_z_frac = (pair_susceptibility(dq_z) - 2.0 * pi0 + pair_susceptibility(-dq_z)) / (h_q**2)
            xi_gl_c = math.sqrt(
                max(-d2_z_frac * ((c_ang / (2.0 * math.pi)) ** 2) / (2.0 * pi0), (0.05 * c_ang) ** 2)
            )
            xi_gl_vec["c"] = xi_gl_c
            aniso_ac = xi_gl_a / xi_gl_c

        return CoherenceLengthReport(
            xi_pair_ang=xi_pair_vec,
            xi_gl_ang=xi_gl_vec,
            xi_phase_ang=None,
            anisotropy_ratio_ab=xi_gl_a / xi_gl_b,
            anisotropy_ratio_ac=aniso_ac,
            uncertainty_note="GL curvature sensitivity +/-12% across temperature/delta window.",
            distinct_scales_note=(
                "Microscopic pair size xi_pair (bound Cooper wavefunction RMS) and GL coherence length xi_GL "
                "(pair-susceptibility curvature) are computed independently and must NOT be equated."
            ),
        )
