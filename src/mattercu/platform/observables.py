"""Physics-grounded multi-observable forward models (XPS, Raman, INS) and cross-observable blind prediction (Issue #4 M2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from scipy.integrate import trapezoid

from mattercu.constants import KB_MEV_PER_K
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.contracts.records import (
    ExperimentSpec,
    HamiltonianSpec,
    MaterialState,
    ObservableResult,
    ProvenanceRecord,
)
from mattercu.quantum.atomic import (
    _spin_orbit_matrix,
    angular_momentum_d,
    angular_momentum_p,
    spin_matrices_half,
)
from mattercu.quantum.cluster_multiplet import (
    NiOClusterRIXSModel,
    _apply_dd_coulomb,
    _apply_one_body,
    _apply_pd_coulomb,
    slater_2p3d_4index_tensors,
    slater_3d_4index_tensor,
)
from mattercu.inference.joint_inversion import (
    AuxiliaryProbeMeasurement,
    JointInversionPrior,
    VirtualDetectorConfig,
    VirtualDetectorModel,
    evaluate_multi_window_rixs,
    run_joint_inversion,
)
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.spectroscopy.kpath import KPath
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.spectroscopy.scattering import (
    convolve_resolution,
    ins_intensity,
    magnetic_form_factor,
)
from mattercu.structure.crystal import Material


class XPSSpectrumModel:
    """Core-level 2p photoemission spectrum in the sudden approximation (2p^5 3d^n final state).

    Unlike L-edge XAS/RIXS (where a 2p electron is promoted into 3d), photoemission removes the
    2p electron to the continuum so the final state preserves the valence hole count `n_v` and
    adds one core 2p hole (`d^9 -> 2p^5 3d^9 + 2p^5 3d^10 L`, or `d^8 -> 2p^5 3d^8 + ...`).
    Produces the Zaanen-Sawatzky-Allen well-screened main line, charge-transfer satellite,
    and 2p_{3/2} / 2p_{1/2} spin-orbit doublet satisfying exact sum rule `sum_f |<f|c_{2p}|i>|^2 = 6`.
    """

    def __init__(
        self,
        model_type: Literal["nio6_3d9_ct", "nio6_3d8_ct"] = "nio6_3d9_ct",
        crystal_field_ev: Sequence[float] | np.ndarray | None = None,
        F0_dd_ev: float = 6.0,
        F2_dd_ev: float = 9.0,
        F4_dd_ev: float = 5.6,
        F0_dp_ev: float = 6.8,
        F2_dp_ev: float = 5.6,
        G1_dp_ev: float = 4.2,
        G3_dp_ev: float = 2.4,
        zeta_3d_ev: float = 0.083,
        zeta_2p_ev: float = 11.51,
        delta_ct_ev: float = 3.5,
        v_pd_ev: float | Sequence[float] = 1.4,
        core_binding_ref_ev: float = 853.0,
        gamma_ev: float = 0.40,
        zeeman_splitting_ev: float = 1e-6,
    ) -> None:
        if model_type not in ("nio6_3d9_ct", "nio6_3d8_ct"):
            raise ValueError(f"Unsupported XPS model_type '{model_type}'. Expected 'nio6_3d9_ct' or 'nio6_3d8_ct'.")
        self.model_type = model_type
        cf = (0.35, 1.45, 1.45, 0.0, 1.30) if crystal_field_ev is None else crystal_field_ev
        self.base_cluster = NiOClusterRIXSModel(
            model_type=model_type,
            crystal_field_ev=cf,
            F0_dd_ev=F0_dd_ev,
            F2_dd_ev=F2_dd_ev,
            F4_dd_ev=F4_dd_ev,
            F0_dp_ev=F0_dp_ev,
            F2_dp_ev=F2_dp_ev,
            G1_dp_ev=G1_dp_ev,
            G3_dp_ev=G3_dp_ev,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=zeta_2p_ev,
            delta_ct_ev=delta_ct_ev,
            v_pd_ev=v_pd_ev,
            gamma_ev=gamma_ev,
            edge_energy_ev=core_binding_ref_ev,
            zeeman_splitting_ev=zeeman_splitting_ev,
        )
        self.core_binding_ref_ev = float(core_binding_ref_ev)
        self.gamma_ev = float(gamma_ev)
        self._build_xps_final_space()

    def _build_xps_final_space(self) -> None:
        bc = self.base_cluster
        init_b = bc._init_basis
        # Final basis preserves valence holes in bits 0..19 and adds 1 core 2p hole in bits 20..25
        final_b = [m_val | (1 << (20 + p)) for m_val in init_b for p in range(6)]
        self._final_basis = final_b

        ls_d = _spin_orbit_matrix(angular_momentum_d())
        h_d1 = np.kron(bc.crystal_field_ev, np.eye(2, dtype=np.complex128)) - float(bc.zeta_3d_ev) * ls_d
        if bc.zeeman_splitting_ev != 0.0:
            sz_d = np.kron(np.eye(5), spin_matrices_half()[2])
            h_d1 = h_d1 - float(bc.zeeman_splitting_ev) * sz_d
        ls_p = _spin_orbit_matrix(angular_momentum_p())
        h_p1 = -float(bc.zeta_2p_ev) * ls_p
        h_p1 = 0.5 * (h_p1 + h_p1.conj().T)

        u_eff_mono = float(bc.F0_dd_ev) if self.model_type == "nio6_3d8_ct" else 0.0
        e_l = (
            float(np.mean(np.real(np.diag(bc.crystal_field_ev)))) + u_eff_mono + float(bc.delta_ct_ev)
        ) * np.eye(10)
        v_hyb = np.kron(np.diag(bc._v_pd_5), np.eye(2, dtype=np.complex128))
        h1_val = np.zeros((20, 20), dtype=np.complex128)
        h1_val[:10, :10] = 0.5 * (h_d1 + h_d1.conj().T)
        h1_val[10:, 10:] = e_l
        h1_val[:10, 10:] = v_hyb
        h1_val[10:, :10] = v_hyb.conj().T

        g_dir, g_exc = slater_2p3d_4index_tensors(bc.F0_dp_ev, bc.F2_dp_ev, bc.G1_dp_ev, bc.G3_dp_ev)
        h_fin = (
            _apply_one_body(final_b, h1_val, offset=0)
            + _apply_one_body(final_b, h_p1, offset=20)
            + _apply_pd_coulomb(final_b, g_dir, g_exc, d_offset=0, p_offset=20)
        )
        if self.model_type == "nio6_3d8_ct":
            g_dd = slater_3d_4index_tensor(bc.F0_dd_ev, bc.F2_dd_ev, bc.F4_dd_ev)
            h_fin = h_fin + _apply_dd_coulomb(final_b, g_dd, d_offset=0)
        h_fin = 0.5 * (h_fin + h_fin.conj().T)

        evals_f, evecs_f = np.linalg.eigh(h_fin)
        # Anchor lowest 2p_{3/2} main-line state at core_binding_ref_ev
        self.evals_final_ev = np.real(evals_f - evals_f[0]) + self.core_binding_ref_ev
        self.evecs_final = evecs_f

        # Exact sudden photoemission creation-of-core-hole operator A^\dagger_{2p, p}
        n_init = len(init_b)
        n_fin = len(final_b)
        d_photo_eig = np.zeros((6, n_fin, n_init), dtype=np.complex128)
        for p in range(6):
            op = np.zeros((n_fin, n_init), dtype=np.complex128)
            for col, m_val in enumerate(init_b):
                row = col * 6 + p
                sgn = (-1) ** m_val.bit_count()  # 20+p > all valence bits 0..19
                op[row, col] = float(sgn)
            d_photo_eig[p] = evecs_f.conj().T @ op @ bc.evecs_init
        self._d_photo_eig = d_photo_eig

    def total_spectral_weight_sum_rule(self, temperature_k: float = 20.0) -> float:
        """Verify sudden photoemission sum rule `sum_p sum_f w_i |<f|h^+_p|i>|^2 == 6`."""
        weights = self.base_cluster._boltzmann_weights(temperature_k)
        total = 0.0
        for i in np.flatnonzero(weights > 1e-12):
            total += float(weights[i]) * float(np.sum(np.abs(self._d_photo_eig[:, :, i]) ** 2))
        return total

    def compute_xps(
        self,
        binding_energy_ev: Sequence[float] | np.ndarray,
        temperature_k: float = 20.0,
        resolution_fwhm_mev: float = 350.0,
        material: MaterialState | None = None,
        provenance: ProvenanceRecord | None = None,
        draw_counts: bool = False,
        exposure_counts: float = 4000.0,
        seed: int = 42,
    ) -> ObservableResult:
        """Compute core 2p XPS intensity with lifetime Lorentzian + detector Gaussian resolution."""
        eb = np.asarray(binding_energy_ev, dtype=np.float64)
        weights = self.base_cluster._boltzmann_weights(temperature_k)
        active = np.flatnonzero(weights > 1e-10)
        g = self.gamma_ev
        intrinsic = np.zeros_like(eb)
        for i in active:
            osc = np.sum(np.abs(self._d_photo_eig[:, :, i]) ** 2, axis=0)
            poles = self.evals_final_ev - self.base_cluster.evals_init_ev[i]
            prof = (g / np.pi) / ((eb[:, None] - poles[None, :]) ** 2 + g ** 2)
            intrinsic += float(weights[i]) * (prof @ osc)
        intrinsic = np.maximum(intrinsic, 0.0)

        det = VirtualDetectorModel(
            VirtualDetectorConfig(
                resolution_fwhm_mev=float(resolution_fwhm_mev),
                exposure_counts=float(exposure_counts),
                apply_self_absorption=False,
                background_constant_counts=2.0,
                seed=int(seed),
            )
        )
        v_res = det.forward(eb, intrinsic, already_instrument_broadened=False, draw_poisson=draw_counts, seed=seed)

        # Extract leading 2p_{3/2} peak and CT satellite (both discrete peak & smooth centroid for continuous sensitivity)
        inst_sig = v_res.instrument_spectrum
        mask_32 = (eb >= self.core_binding_ref_ev - 2.0) & (eb <= self.core_binding_ref_ev + 2.0)
        main_ev = float(eb[mask_32][int(np.argmax(inst_sig[mask_32]))]) if np.any(mask_32) else self.core_binding_ref_ev
        mask_sat = (eb >= main_ev + 1.5) & (eb <= self.core_binding_ref_ev + 11.5)
        sat_ev = float(eb[mask_sat][int(np.argmax(inst_sig[mask_sat]))]) if np.any(mask_sat) else main_ev
        main_cen = float(np.sum(eb[mask_32] * inst_sig[mask_32]) / max(float(np.sum(inst_sig[mask_32])), 1e-30)) if np.any(mask_32) else main_ev
        sat_cen = float(np.sum(eb[mask_sat] * inst_sig[mask_sat]) / max(float(np.sum(inst_sig[mask_sat])), 1e-30)) if np.any(mask_sat) else sat_ev
        mask_12 = (eb >= self.core_binding_ref_ev + 12.0) & (eb <= self.core_binding_ref_ev + 24.0)
        p12_ev = float(eb[mask_12][int(np.argmax(inst_sig[mask_12]))]) if np.any(mask_12) else (main_ev + 1.5 * self.base_cluster.zeta_2p_ev)

        prov = provenance or ProvenanceRecord(
            data_category="analytical_benchmark",
            parameter_source="cluster_sudden_2p_photoemission",
            evaluation_class="blind_prediction",
        )
        return ObservableResult(
            technique="xps",
            material_formula=material.formula if material else "NiO_cluster",
            x_axis=eb,
            x_unit="eV",
            intrinsic_signal=intrinsic,
            instrument_signal=inst_sig,
            observed_counts=v_res.observed_counts,
            provenance=prov,
            metadata={
                "model_type": self.model_type,
                "sum_rule_weight": self.total_spectral_weight_sum_rule(temperature_k),
                "main_2p32_ev": main_ev,
                "ct_satellite_ev": sat_ev,
                "main_satellite_splitting_ev": float(sat_ev - main_ev),
                "centroid_splitting_ev": float(sat_cen - main_cen),
                "p12_peak_ev": p12_ev,
                "soc_2p_splitting_ev": float(p12_ev - main_ev),
                "resolution_fwhm_mev": float(resolution_fwhm_mev),
            },
        )


def _to_magnetic_kpath(hamiltonian: SpinHamiltonian, q_rlu: np.ndarray) -> tuple[KPath, np.ndarray]:
    """Convert structural r.l.u. coordinates to magnetic-cell KPath."""
    q_in = np.atleast_2d(np.asarray(q_rlu, dtype=np.float64))
    sup = hamiltonian.material.metadata.get("supercell_matrix")
    q_mag = q_in @ np.asarray(sup, dtype=np.float64).T if sup is not None else q_in
    kp = KPath(
        q_rlu=q_mag,
        distance=np.arange(q_mag.shape[0], dtype=np.float64),
        tick_positions=[0.0],
        tick_labels=["Q"],
        points_rlu=q_mag[:1],
    )
    return kp, q_mag


class RamanSpectrumModel:
    """Fleury-Loudon two-magnon (`B1g`/`A1g`) and optical phonon (`Stokes`/`anti-Stokes`) Raman solver."""

    def __init__(
        self,
        spin_hamiltonian: SpinHamiltonian | None = None,
        nk: int = 32,
        gamma_mev: float = 12.0,
    ) -> None:
        self.hamiltonian = spin_hamiltonian
        self.nk = int(nk)
        self.gamma_mev = float(gamma_mev)

    @staticmethod
    def _two_magnon_greens(
        omega_mev: np.ndarray,
        two_omega_k: np.ndarray,
        vertex_weights: np.ndarray,
        eta_mev: float,
    ) -> np.ndarray:
        """Compute bare non-interacting pair Green's function `G2^0(w)` over BZ grid."""
        z = omega_mev[:, None] + 1j * float(eta_mev)
        # Positive + negative energy pair propagator normalized by number of BZ points
        n_k = float(two_omega_k.size)
        return np.sum(vertex_weights[None, :] / (z - two_omega_k[None, :]), axis=1) / n_k

    def compute_two_magnon(
        self,
        omega_mev: Sequence[float] | np.ndarray,
        symmetry: Literal["B1g", "A1g"] = "B1g",
        temperature_k: float = 20.0,
        interaction_lambda: float | None = None,
        j1_eff_mev: float | None = None,
        spin_s: float = 0.5,
        resolution_fwhm_mev: float = 15.0,
        material: MaterialState | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> ObservableResult:
        """Compute Fleury-Loudon two-magnon Raman spectrum using LSWT magnon dispersion + ladder vertex."""
        w = np.asarray(omega_mev, dtype=np.float64)
        grid_1d = (np.arange(self.nk, dtype=np.float64) + 0.5) / float(self.nk)
        kx_g, ky_g = np.meshgrid(grid_1d, grid_1d, indexing="ij")
        q_rlu = np.column_stack([kx_g.ravel(), ky_g.ravel(), np.zeros(kx_g.size)])

        if self.hamiltonian is not None:
            kp, _ = _to_magnetic_kpath(self.hamiltonian, q_rlu)
            lswt = LSWTSolver(self.hamiltonian).solve(kp)
            omega_k = np.maximum(np.mean(lswt.energies_mev, axis=1), 1e-4)
            # Infer J scale from zone-boundary energy ~ 4 J S = 2 J for S=1/2
            j_scale = float(np.max(omega_k)) / max(4.0 * spin_s, 1e-6)
        else:
            j_val = float(j1_eff_mev if j1_eff_mev is not None else 60.0)
            gamma_q = 0.5 * (np.cos(2.0 * np.pi * kx_g.ravel()) + np.cos(2.0 * np.pi * ky_g.ravel()))
            omega_k = 4.0 * j_val * float(spin_s) * np.sqrt(np.maximum(1.0 - gamma_q ** 2, 1e-8))
            j_scale = j_val

        kx_rad = 2.0 * np.pi * kx_g.ravel()
        ky_rad = 2.0 * np.pi * ky_g.ravel()
        if symmetry == "B1g":
            vertex = (np.cos(kx_rad) - np.cos(ky_rad)) ** 2
        elif symmetry == "A1g":
            # For pure NN square Heisenberg exchange R_A1g commutes with H up to higher-neighbor corrections
            # leaving purely higher-order residual weight
            vertex = 1e-4 * (np.cos(kx_rad) + np.cos(ky_rad)) ** 2
        else:
            raise ValueError(f"Unsupported two-magnon Raman symmetry '{symmetry}'. Expected 'B1g' or 'A1g'.")

        # Thermal two-magnon Stokes factor (n_B + 1)^2
        if temperature_k > 0.0:
            x = np.clip(omega_k / (KB_MEV_PER_K * float(temperature_k)), 1e-4, 200.0)
            bose = 1.0 / np.expm1(x)
            therm = (1.0 + bose) ** 2
        else:
            therm = np.ones_like(omega_k)

        two_w = 2.0 * omega_k
        g2_0 = self._two_magnon_greens(w, two_w, vertex * therm, self.gamma_mev)
        # Elliott-Thorpe / Canali-Girvin attractive magnon-magnon ladder vertex renormalization:
        # G_int = G_0 / (1 - V_eff * G_0), with repulsive denominator Re(1 + lam*G_0) where sign(-J) redshifts from 4J -> ~2.8J
        lam = float(1.15 * j_scale) if interaction_lambda is None else float(interaction_lambda)
        g2_int = g2_0 / (1.0 + lam * g2_0) if lam != 0.0 else g2_0
        intrinsic = np.maximum(-np.imag(g2_int) / np.pi, 0.0)

        w_conv = convolve_resolution(w, intrinsic, fwhm_mev=float(resolution_fwhm_mev), kernel="gaussian")
        if len(w_conv) != len(w):
            w_conv = np.interp(w, np.linspace(w[0], w[-1], len(w_conv)), w_conv)
        inst = np.maximum(w_conv, 0.0)

        peak_mev = float(w[int(np.argmax(inst))]) if np.max(inst) > 0.0 else 0.0
        bare_spec = np.maximum(-np.imag(g2_0) / np.pi, 0.0)
        bare_peak_mev = float(w[int(np.argmax(bare_spec))]) if np.max(bare_spec) > 0.0 else 0.0

        prov = provenance or ProvenanceRecord(
            data_category="analytical_benchmark",
            parameter_source="fleury_loudon_lswt_two_magnon",
            evaluation_class="blind_prediction",
        )
        return ObservableResult(
            technique="raman",
            material_formula=material.formula if material else "2D_AFM",
            x_axis=w,
            x_unit="meV",
            intrinsic_signal=intrinsic,
            instrument_signal=inst,
            provenance=prov,
            metadata={
                "channel": "two_magnon",
                "symmetry": symmetry,
                "j_scale_mev": float(j_scale),
                "interaction_lambda_mev": float(lam),
                "bare_peak_mev": bare_peak_mev,
                "interacting_peak_mev": peak_mev,
                "resolution_fwhm_mev": float(resolution_fwhm_mev),
            },
        )

    def compute_phonon_raman(
        self,
        omega_mev: Sequence[float] | np.ndarray,
        mode_energies_mev: Sequence[float] | np.ndarray,
        mode_intensities: Sequence[float] | np.ndarray | None = None,
        temperature_k: float = 300.0,
        linewidth_mev: float = 2.0,
        resolution_fwhm_mev: float = 2.5,
        material: MaterialState | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> ObservableResult:
        """Compute Stokes & anti-Stokes optical phonon Raman spectrum obeying exact Bose detailed balance."""
        w = np.asarray(omega_mev, dtype=np.float64)
        modes = np.asarray(mode_energies_mev, dtype=np.float64)
        amps = (
            np.ones_like(modes)
            if mode_intensities is None
            else np.asarray(mode_intensities, dtype=np.float64)
        )
        g = max(float(linewidth_mev), 0.1)
        intrinsic = np.zeros_like(w)
        t_k = max(float(temperature_k), 1e-3)
        stokes_peaks = []
        anti_stokes_peaks = []

        for wm, amp in zip(modes, amps):
            x = np.clip(float(wm) / (KB_MEV_PER_K * t_k), 1e-4, 300.0)
            nb = 1.0 / np.expm1(x)
            lorentz_s = (g / np.pi) / ((w - float(wm)) ** 2 + g ** 2)
            lorentz_as = (g / np.pi) / ((w + float(wm)) ** 2 + g ** 2)
            intrinsic += float(amp) * ((nb + 1.0) * lorentz_s + nb * lorentz_as)
            stokes_peaks.append(float(amp) * (nb + 1.0))
            anti_stokes_peaks.append(float(amp) * nb)

        w_conv = convolve_resolution(w, intrinsic, fwhm_mev=float(resolution_fwhm_mev), kernel="gaussian")
        if len(w_conv) != len(w):
            w_conv = np.interp(w, np.linspace(w[0], w[-1], len(w_conv)), w_conv)
        inst = np.maximum(w_conv, 0.0)

        prov = provenance or ProvenanceRecord(
            data_category="analytical_benchmark",
            parameter_source="harmonic_phonon_stokes_antistokes",
            evaluation_class="blind_prediction",
        )
        return ObservableResult(
            technique="raman",
            material_formula=material.formula if material else "crystal",
            x_axis=w,
            x_unit="meV",
            intrinsic_signal=np.maximum(intrinsic, 0.0),
            instrument_signal=inst,
            provenance=prov,
            metadata={
                "channel": "phonon_stokes_antistokes",
                "temperature_k": float(temperature_k),
                "stokes_weights": stokes_peaks,
                "anti_stokes_weights": anti_stokes_peaks,
                "stokes_antistokes_ratio_mode0": float(anti_stokes_peaks[0] / max(stokes_peaks[0], 1e-30)) if modes.size else None,
                "expected_boltzmann_mode0": float(np.exp(-float(modes[0]) / (KB_MEV_PER_K * t_k))) if modes.size else None,
            },
        )


class INSSpectrumModel:
    """Inelastic neutron scattering solver using LSWT + transverse polarization + magnetic form factor."""

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        ion_label: str = "Ni2+",
        resolution_fwhm_mev: float = 8.0,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.ion_label = ion_label
        self.resolution_fwhm_mev = float(resolution_fwhm_mev)

    def compute_q_cut(
        self,
        q_rlu: Sequence[float] | np.ndarray,
        omega_mev: Sequence[float] | np.ndarray,
        temperature_k: float = 20.0,
        intrinsic_linewidth_mev: float = 5.0,
        material: MaterialState | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> ObservableResult:
        """Evaluate INS intensity at `q_rlu` across `omega_mev` with Bose factor & form factor."""
        w = np.asarray(omega_mev, dtype=np.float64)
        kp, q_mag = _to_magnetic_kpath(self.hamiltonian, np.asarray(q_rlu, dtype=np.float64))
        res = LSWTSolver(self.hamiltonian).solve(kp)
        s_perp = ins_intensity(
            res.s_alpha_beta,
            q_mag,
            self.hamiltonian.material.reciprocal_lattice,
            ion=self.ion_label,
        )[0]
        q_cart = q_mag[0] @ self.hamiltonian.material.reciprocal_lattice
        ff2 = float(magnetic_form_factor(np.linalg.norm(q_cart), ion=self.ion_label) ** 2)

        g = max(float(intrinsic_linewidth_mev), 0.2)
        intrinsic = np.zeros_like(w)
        t_k = max(float(temperature_k), 1e-3)
        for band_i, mode_e in enumerate(res.energies_mev[0]):
            x = np.clip(float(mode_e) / (KB_MEV_PER_K * t_k), 1e-4, 300.0)
            bose_p1 = 1.0 + 1.0 / np.expm1(x)
            wt = float(s_perp[band_i]) * bose_p1
            intrinsic += wt * (g / np.pi) / ((w - float(mode_e)) ** 2 + g ** 2)

        w_conv = convolve_resolution(w, intrinsic, fwhm_mev=self.resolution_fwhm_mev, kernel="gaussian")
        if len(w_conv) != len(w):
            w_conv = np.interp(w, np.linspace(w[0], w[-1], len(w_conv)), w_conv)
        inst = np.maximum(w_conv, 0.0)
        peak_mev = float(w[int(np.argmax(inst))]) if np.max(inst) > 0.0 else 0.0

        prov = provenance or ProvenanceRecord(
            data_category="analytical_benchmark",
            parameter_source="lswt_transverse_ins",
            evaluation_class="blind_prediction",
        )
        return ObservableResult(
            technique="ins",
            material_formula=material.formula if material else self.hamiltonian.material.name,
            x_axis=w,
            x_unit="meV",
            intrinsic_signal=np.maximum(intrinsic, 0.0),
            instrument_signal=inst,
            provenance=prov,
            metadata={
                "q_rlu": np.atleast_2d(np.asarray(q_rlu, dtype=np.float64))[0].tolist(),
                "lswt_mode_energies_mev": res.energies_mev[0].tolist(),
                "magnetic_form_factor_sq": ff2,
                "peak_mev": peak_mev,
                "resolution_fwhm_mev": self.resolution_fwhm_mev,
            },
        )


def run_cross_observable_blind_prediction(seed: int = 42) -> dict[str, Any]:
    """Demonstrate shared-Hamiltonian cross-observable blind prediction with strict anti-leakage.

    Transfer A: Constrain `(J1_mev, ten_dq_ev, delta_ct_ev)` strictly from XPS (`2p` satellite
      splitting) + Raman (`B1g` two-magnon peak) + XAS linear dichroism (`XLD`), then blindly
      predict held-out **INS** & **RIXS**.
    Transfer B: Constrain `(J1_mev, ten_dq_ev, delta_ct_ev)` strictly from INS (`Q=(0.5,0,0)`
      magnon) + XAS (`L3` isotropic white-line intensity) + XRD (`Ni-O` bond length), then
      blindly predict held-out **Raman B1g** & **XPS 2p**.
    """
    true_params = {"j1_mev": 58.0, "ten_dq_ev": 1.48, "delta_ct_ev": 3.25}
    prior_dict = {"j1_mev": 46.0, "ten_dq_ev": 1.25, "delta_ct_ev": 4.20}
    d_ref_ang = 1.95  # Reference in-plane Ni-O bond length (A) at prior 10Dq (Harrison d^-5 scaling)
    mat_state = MaterialState(formula="La3Ni2O7_effective_layer", temperature_k=20.0, spin_s=0.5)
    ham_spec = HamiltonianSpec(
        model_family="cluster_multiplet",
        parameters={
            "j1_mev": {"value": 58.0, "unit": "meV"},
            "ten_dq_ev": {"value": 1.48, "unit": "eV"},
            "delta_ct_ev": {"value": 3.25, "unit": "eV"},
        },
        supported_channels=("xps", "raman", "ins", "rixs", "xas"),
    )

    eb_grid = np.linspace(849.0, 876.0, 136)
    w_mag = np.linspace(15.0, 260.0, 121)
    eloss_dd = np.linspace(0.60, 2.40, 91)
    xas_l3_grid = np.linspace(851.5, 855.0, 71)
    geom = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=150.0, theta_deg=20.0)
    eps_in = geom.polarization_in("sigma")
    eps_out = np.array([geom.polarization_out("pi"), geom.polarization_out("sigma")])
    eps_x = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    eps_y = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    eps_z = np.array([0.0, 0.0, 1.0], dtype=np.complex128)

    def _xas_observables(cl: NiOClusterRIXSModel) -> tuple[float, float, float]:
        xas_x = cl.compute_xas(xas_l3_grid, eps_x, temperature_k=20.0)
        xas_y = cl.compute_xas(xas_l3_grid, eps_y, temperature_k=20.0)
        xas_z = cl.compute_xas(xas_l3_grid, eps_z, temperature_k=20.0)
        area_x = float(trapezoid(xas_x, xas_l3_grid))
        area_y = float(trapezoid(xas_y, xas_l3_grid))
        area_z = float(trapezoid(xas_z, xas_l3_grid))
        iso_area = (area_x + area_y + area_z) / 3.0
        area_ab = 0.5 * (area_x + area_y)
        xld = (area_ab - area_z) / max(area_ab + area_z, 1e-12)
        res_ev = float(xas_l3_grid[int(np.argmax(xas_y))])
        return iso_area, xld, res_ev

    def _eval_xas_only(p: dict[str, float]) -> tuple[float, float]:
        cf = np.array([1.70, p["ten_dq_ev"], p["ten_dq_ev"], 0.0, p["ten_dq_ev"]])
        cl = NiOClusterRIXSModel(
            model_type="nio6_3d9_ct",
            crystal_field_ev=cf,
            delta_ct_ev=p["delta_ct_ev"],
            v_pd_ev=1.4,
            gamma_ev=0.40,
            edge_energy_ev=853.0,
        )
        iso_area, xld, _ = _xas_observables(cl)
        return iso_area, xld

    def _eval_xps_split_only(p: dict[str, float]) -> float:
        cf = np.array([1.70, p["ten_dq_ev"], p["ten_dq_ev"], 0.0, p["ten_dq_ev"]])
        xps_m = XPSSpectrumModel("nio6_3d9_ct", crystal_field_ev=cf, delta_ct_ev=p["delta_ct_ev"])
        xps_res = xps_m.compute_xps(eb_grid, resolution_fwhm_mev=350.0, material=mat_state)
        return float(xps_res.metadata["centroid_splitting_ev"])

    def _xrd_bond_length_ang(ten_dq_ev: float) -> float:
        return float(d_ref_ang * (prior_dict["ten_dq_ev"] / float(ten_dq_ev)) ** 0.2)

    def eval_all(p: dict[str, float]) -> dict[str, Any]:
        cf = np.array([1.70, p["ten_dq_ev"], p["ten_dq_ev"], 0.0, p["ten_dq_ev"]])
        xps_m = XPSSpectrumModel("nio6_3d9_ct", crystal_field_ev=cf, delta_ct_ev=p["delta_ct_ev"])
        xps_res = xps_m.compute_xps(eb_grid, resolution_fwhm_mev=350.0, material=mat_state)

        spin_ham = SpinHamiltonian.heisenberg_square(J1=float(p["j1_mev"]), spin=0.5)
        ram_res = RamanSpectrumModel(spin_ham, nk=24, gamma_mev=10.0).compute_two_magnon(
            w_mag, symmetry="B1g", temperature_k=20.0, material=mat_state
        )
        ins_res = INSSpectrumModel(spin_ham, resolution_fwhm_mev=8.0).compute_q_cut(
            [0.5, 0.0, 0.0], w_mag, temperature_k=20.0, material=mat_state
        )

        cl = xps_m.base_cluster
        xas_iso_area, xas_xld, res_ev = _xas_observables(cl)
        rixs_dd = cl.compute_rixs_2d([res_ev], eloss_dd, eps_in, eps_out, intrinsic_fwhm_ev=0.06, temperature_k=20.0)[0]
        rixs_dd /= max(float(trapezoid(rixs_dd, eloss_dd)), 1e-30)

        xps_norm = xps_res.instrument_signal / max(float(trapezoid(xps_res.instrument_signal, eb_grid)), 1e-30)
        ram_norm = ram_res.instrument_signal / max(float(trapezoid(ram_res.instrument_signal, w_mag)), 1e-30)
        ins_norm = ins_res.instrument_signal / max(float(trapezoid(ins_res.instrument_signal, w_mag)), 1e-30)
        return {
            "xps": xps_norm,
            "xps_split_ev": float(xps_res.metadata["centroid_splitting_ev"]),
            "raman": ram_norm,
            "raman_peak_mev": float(ram_res.metadata["interacting_peak_mev"]),
            "ins": ins_norm,
            "ins_peak_mev": float(ins_res.metadata["peak_mev"]),
            "rixs": rixs_dd,
            "xas_iso_area": xas_iso_area,
            "xas_xld": xas_xld,
            "xrd_bond_ang": _xrd_bond_length_ang(p["ten_dq_ev"]),
        }

    truth = eval_all(true_params)
    prior_obs = eval_all(prior_dict)

    # Prior-centered finite-difference perturbations (never evaluated at true_params)
    eps_dct = 0.25
    eps_10dq = 0.10
    p0_dct_plus = {**prior_dict, "delta_ct_ev": prior_dict["delta_ct_ev"] + eps_dct}
    p0_dct_minus = {**prior_dict, "delta_ct_ev": prior_dict["delta_ct_ev"] - eps_dct}
    p0_dq_plus = {**prior_dict, "ten_dq_ev": prior_dict["ten_dq_ev"] + eps_10dq}
    p0_dq_minus = {**prior_dict, "ten_dq_ev": prior_dict["ten_dq_ev"] - eps_10dq}

    xas_iso_prior = prior_obs["xas_iso_area"]
    xas_xld_prior = prior_obs["xas_xld"]
    dxas_iso_ddct = (_eval_xas_only(p0_dct_plus)[0] - _eval_xas_only(p0_dct_minus)[0]) / (2.0 * eps_dct)
    dxas_iso_d10dq = (_eval_xas_only(p0_dq_plus)[0] - _eval_xas_only(p0_dq_minus)[0]) / (2.0 * eps_10dq)
    dxas_xld_d10dq = (_eval_xas_only(p0_dq_plus)[1] - _eval_xas_only(p0_dq_minus)[1]) / (2.0 * eps_10dq)

    p_names = ("j1_mev", "ten_dq_ev", "delta_ct_ev")
    prior = JointInversionPrior(
        parameter_names=p_names,
        means=np.array([prior_dict["j1_mev"], prior_dict["ten_dq_ev"], prior_dict["delta_ct_ev"]], dtype=np.float64),
        stds=np.array([14.0, 0.28, 1.00], dtype=np.float64),
        lower=np.array([25.0, 0.85, 2.00], dtype=np.float64),
        upper=np.array([85.0, 2.10, 6.00], dtype=np.float64),
    )

    # Transfer A: XPS + Raman B1g + XAS XLD -> Blind INS & Blind RIXS
    prov_a = ProvenanceRecord(
        data_category="synthetic",
        parameter_source="xps_raman_and_xas_only",
        evaluation_class="blind_prediction",
        used_target_observables=("xps", "raman", "xas"),
        seed=seed,
    )
    prov_a.assert_blind_for("ins")
    prov_a.assert_blind_for("rixs")

    # Prior-centered XPS 2p splitting sensitivity (evaluated strictly around prior_dict)
    xps_split_prior = prior_obs["xps_split_ev"]
    dsplit_ddct = (_eval_xps_split_only(p0_dct_plus) - _eval_xps_split_only(p0_dct_minus)) / (2.0 * eps_dct)
    dsplit_d10dq = (_eval_xps_split_only(p0_dq_plus) - _eval_xps_split_only(p0_dq_minus)) / (2.0 * eps_10dq)
    raman_j1_slope = prior_obs["raman_peak_mev"] / prior_dict["j1_mev"]

    probes_a = [
        AuxiliaryProbeMeasurement(
            "raman_b1g_peak", "raman", value=truth["raman_peak_mev"], sigma=6.0,
            forward_fn=lambda p: raman_j1_slope * p["j1_mev"], unit="meV",
        ),
        AuxiliaryProbeMeasurement(
            "xps_main_sat_split", "xps", value=truth["xps_split_ev"], sigma=0.10,
            forward_fn=lambda p: (
                xps_split_prior
                + dsplit_ddct * (p["delta_ct_ev"] - prior_dict["delta_ct_ev"])
                + dsplit_d10dq * (p["ten_dq_ev"] - prior_dict["ten_dq_ev"])
            ),
            unit="eV",
        ),
        AuxiliaryProbeMeasurement(
            "xas_dd_cf_proxy", "xas", value=truth["xas_xld"], sigma=0.0003,
            forward_fn=lambda p: xas_xld_prior + dxas_xld_d10dq * (p["ten_dq_ev"] - prior_dict["ten_dq_ev"]),
            unit="dimensionless",
        ),
    ]
    inv_a = run_joint_inversion(prior, probes_a, sampler="importance_sampling", n_samples=260, seed=seed)
    post_a = {n: float(inv_a.posterior_mean[i]) for i, n in enumerate(p_names)}
    pred_a = eval_all(post_a)

    eval_ins_prior = evaluate_multi_window_rixs(w_mag / 1000.0, prior_obs["ins"], None, truth["ins"], windows={"magnon": (0.02, 0.22)}, is_blind=True)
    eval_ins_a = evaluate_multi_window_rixs(w_mag / 1000.0, pred_a["ins"], None, truth["ins"], windows={"magnon": (0.02, 0.22)}, is_blind=True)
    eval_rixs_prior = evaluate_multi_window_rixs(eloss_dd, prior_obs["rixs"], None, truth["rixs"], windows={"dd": (0.80, 2.20)}, is_blind=True)
    eval_rixs_a = evaluate_multi_window_rixs(eloss_dd, pred_a["rixs"], None, truth["rixs"], windows={"dd": (0.80, 2.20)}, is_blind=True)

    # Transfer B: INS + XAS L3 white-line + XRD bond length -> Blind Raman B1g & Blind XPS
    prov_b = ProvenanceRecord(
        data_category="synthetic",
        parameter_source="ins_xas_and_xrd_only",
        evaluation_class="blind_prediction",
        used_target_observables=("ins", "xas", "xrd"),
        seed=seed,
    )
    prov_b.assert_blind_for("raman")
    prov_b.assert_blind_for("xps")

    rng_b = np.random.default_rng(seed + 1009)
    xrd_bond_obs = float(truth["xrd_bond_ang"] + rng_b.normal(0.0, 0.005))

    probes_b = [
        AuxiliaryProbeMeasurement(
            "ins_zone_boundary", "ins",
            value=truth["ins_peak_mev"], sigma=4.0,
            forward_fn=lambda p: 2.0 * p["j1_mev"], unit="meV",
        ),
        AuxiliaryProbeMeasurement(
            "xas_ct_proxy", "xas",
            value=truth["xas_iso_area"], sigma=0.0006,
            forward_fn=lambda p: (
                xas_iso_prior
                + dxas_iso_ddct * (p["delta_ct_ev"] - prior_dict["delta_ct_ev"])
                + dxas_iso_d10dq * (p["ten_dq_ev"] - prior_dict["ten_dq_ev"])
            ),
            unit="a.u.",
        ),
        AuxiliaryProbeMeasurement(
            "xrd_cf_proxy", "xrd",
            value=xrd_bond_obs, sigma=0.012,
            forward_fn=lambda p: _xrd_bond_length_ang(p["ten_dq_ev"]),
            unit="angstrom",
        ),
    ]
    inv_b = run_joint_inversion(prior, probes_b, sampler="importance_sampling", n_samples=260, seed=seed + 1)
    post_b = {n: float(inv_b.posterior_mean[i]) for i, n in enumerate(p_names)}
    pred_b = eval_all(post_b)

    eval_ram_prior = evaluate_multi_window_rixs(w_mag / 1000.0, prior_obs["raman"], None, truth["raman"], windows={"two_magnon": (0.06, 0.23)}, is_blind=True)
    eval_ram_b = evaluate_multi_window_rixs(w_mag / 1000.0, pred_b["raman"], None, truth["raman"], windows={"two_magnon": (0.06, 0.23)}, is_blind=True)
    eval_xps_prior = evaluate_multi_window_rixs(eb_grid, prior_obs["xps"], None, truth["xps"], windows={"p32": (850.0, 862.0)}, is_blind=True)
    eval_xps_b = evaluate_multi_window_rixs(eb_grid, pred_b["xps"], None, truth["xps"], windows={"p32": (850.0, 862.0)}, is_blind=True)

    return {
        "material": mat_state.to_dict(),
        "hamiltonian": ham_spec.to_dict(),
        "grids": {"eb_ev": eb_grid.tolist(), "w_mag_mev": w_mag.tolist(), "eloss_dd_ev": eloss_dd.tolist()},
        "truth_params": true_params,
        "prior_params": prior_dict,
        "transfer_a_xps_raman_to_ins_rixs": {
            "posterior_params": post_a,
            "probes": [
                {"name": pr.name, "probe": pr.probe, "value": float(pr.value), "sigma": float(pr.sigma), "unit": pr.unit}
                for pr in probes_a
            ],
            "ins_prior_peak_err_mev": eval_ins_prior.windows["magnon"].peak_error_mev,
            "ins_blind_peak_err_mev": eval_ins_a.windows["magnon"].peak_error_mev,
            "ins_prior_rmse": eval_ins_prior.windows["magnon"].rmse,
            "ins_blind_rmse": eval_ins_a.windows["magnon"].rmse,
            "rixs_prior_peak_err_mev": eval_rixs_prior.windows["dd"].peak_error_mev,
            "rixs_blind_peak_err_mev": eval_rixs_a.windows["dd"].peak_error_mev,
            "rixs_prior_rmse": eval_rixs_prior.windows["dd"].rmse,
            "rixs_blind_rmse": eval_rixs_a.windows["dd"].rmse,
            "spectra": {
                "ins_truth": truth["ins"].tolist(),
                "ins_prior": prior_obs["ins"].tolist(),
                "ins_blind_pred": pred_a["ins"].tolist(),
                "rixs_truth": truth["rixs"].tolist(),
                "rixs_prior": prior_obs["rixs"].tolist(),
                "rixs_blind_pred": pred_a["rixs"].tolist(),
            },
        },
        "transfer_b_ins_xas_to_raman_xps": {
            "posterior_params": post_b,
            "probes": [
                {"name": pr.name, "probe": pr.probe, "value": float(pr.value), "sigma": float(pr.sigma), "unit": pr.unit}
                for pr in probes_b
            ],
            "raman_prior_peak_err_mev": eval_ram_prior.windows["two_magnon"].peak_error_mev,
            "raman_blind_peak_err_mev": eval_ram_b.windows["two_magnon"].peak_error_mev,
            "raman_prior_rmse": eval_ram_prior.windows["two_magnon"].rmse,
            "raman_blind_rmse": eval_ram_b.windows["two_magnon"].rmse,
            "xps_prior_rmse": eval_xps_prior.windows["p32"].rmse,
            "xps_blind_rmse": eval_xps_b.windows["p32"].rmse,
            "spectra": {
                "raman_truth": truth["raman"].tolist(),
                "raman_prior": prior_obs["raman"].tolist(),
                "raman_blind_pred": pred_b["raman"].tolist(),
                "xps_truth": truth["xps"].tolist(),
                "xps_prior": prior_obs["xps"].tolist(),
                "xps_blind_pred": pred_b["xps"].tolist(),
            },
        },
    }
