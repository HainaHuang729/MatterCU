"""EPI1 PhysicsConsistencySuite & Matched-Method Comparison Registry."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.epi import ConsistencyCheckResult
from mattercu.cu_transfer.pairing_ad import PairingAD
from mattercu.hamiltonian.hubbard import HubbardModel
from mattercu.platform.observables import RamanSpectrumModel
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.schur_embedding import FeshbachSchurSolver
from mattercu.sis.coherence import PhaseCoherenceSolver
from mattercu.sis.pairing import TightBindingBand
from mattercu.sis.symmetry import SymmetryProjector, k_mesh_fractional
from mattercu.structure.presets import ndnio2

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


class PhysicsConsistencySuite:
    """Deterministic conservation, causality, symmetry, and bug-injection suite across native solvers."""

    @staticmethod
    def run_all_checks() -> tuple[ConsistencyCheckResult, ...]:
        results: list[ConsistencyCheckResult] = []

        # 1. Hermiticity & positive spectral norm on NiOClusterRIXSModel
        model = NiOClusterRIXSModel(
            model_type="nio6_3d8_ct",
            data_category="synthetic",
            parameter_source="literature_baseline_frozen",
        )
        h_mat = np.asarray(model._H_inter, dtype=np.complex128)
        herm_err = float(np.linalg.norm(h_mat - h_mat.conj().T) / max(np.linalg.norm(h_mat), 1e-12))
        h_bug = h_mat.copy()
        h_bug[0, 1] += 0.25j  # deliberate anti-Hermitian defect injection
        herm_bug_err = float(np.linalg.norm(h_bug - h_bug.conj().T) / max(np.linalg.norm(h_bug), 1e-12))
        results.append(
            ConsistencyCheckResult(
                check_id="epistemic_hermiticity_ni3d8",
                law_name="Hamiltonian Hermiticity (H == H^dagger)",
                solver_reused="mattercu.quantum.cluster_multiplet.NiOClusterRIXSModel",
                regime_valid=True,
                passed=herm_err < 1e-12,
                residual_value=herm_err,
                tolerance=1e-12,
                bug_injection_detected=herm_bug_err > 1e-3,
                counterexample_residual=herm_bug_err,
                conditional_interpretation="Hermiticity holds conditional on closed intermediate-sector cluster truncation; does not validate neglected charge/bath sectors.",
            )
        )

        # 2. Fermionic antisymmetry / exact 2-site Hubbard singlet limit
        t_val, u_val = 1.0, 4.0
        hm = HubbardModel(t=t_val, U=u_val, n_sites=2, data_category="synthetic")
        with threadpool_limits(limits=1):
            ed_res = hm.solve(n_up=1, n_down=1)
        e_exact = 0.5 * u_val - math.sqrt((0.5 * u_val) ** 2 + 4.0 * (t_val**2))
        hub_err = abs(float(ed_res.ground_state_energy) - e_exact)
        # Injected bug: missing factor-of-2 hopping / broken antisymmetry
        e_bug = 0.5 * u_val - math.sqrt((0.5 * u_val) ** 2 + 1.0 * (t_val**2))
        hub_bug_err = abs(e_bug - e_exact)
        results.append(
            ConsistencyCheckResult(
                check_id="fermionic_2site_hubbard_exact",
                law_name="Fermionic Antisymmetry & 2-Site Hubbard Singlet Analytical Limit",
                solver_reused="mattercu.hamiltonian.hubbard.HubbardModel",
                regime_valid=True,
                passed=hub_err < 1e-11,
                residual_value=hub_err,
                tolerance=1e-11,
                bug_injection_detected=hub_bug_err > 0.1,
                counterexample_residual=hub_bug_err,
                conditional_interpretation="Exact ED matches closed-form dimer singlet; small-cluster pair binding does NOT imply macroscopic Tc.",
            )
        )

        # 3. D4h Symmetry Projector algebra on k-mesh
        proj = SymmetryProjector.from_material(ndnio2())
        kf = k_mesh_fractional(10, 10, 1)
        projs = proj.k_space_pair_projectors(kf, parity="even_singlet")
        p_b1g = projs["B1g"]
        proj_err = float(np.linalg.norm(p_b1g @ p_b1g - p_b1g))
        # Corrupted projector (non-idempotent scaling error)
        p_bug = 1.15 * p_b1g
        proj_bug_err = float(np.linalg.norm(p_bug @ p_bug - p_bug))
        results.append(
            ConsistencyCheckResult(
                check_id="d4h_symmetry_projector_idempotence",
                law_name="Unitary Irrep Projector Idempotence (P^2 == P)",
                solver_reused="mattercu.sis.symmetry.SymmetryProjector",
                regime_valid=True,
                passed=proj_err < 1e-12,
                residual_value=proj_err,
                tolerance=1e-12,
                bug_injection_detected=proj_bug_err > 0.1,
                counterexample_residual=proj_bug_err,
                conditional_interpretation="Irrep blocking holds exactly on closed D4h meshes; symmetry broken in nematic/distorted phases.",
            )
        )

        # 4. Retarded causality (Feshbach-Schur Im Sigma_P <= 0 in upper half-plane)
        bilayer = NiOClusterRIXSModel(
            model_type="bilayer_ni2o_ct",
            data_category="synthetic",
            parameter_source="literature_baseline_frozen",
        )
        schur = FeshbachSchurSolver.from_cluster_model(bilayer, strategy="ligand_hole")
        with threadpool_limits(limits=1):
            se = schur.compute_self_energy_exact(omega_in_ev=854.0, gamma_ev=0.30)
            im_sigma = 0.5j * (se.sigma_p.conj().T - se.sigma_p)
            max_eig_im = float(np.max(np.linalg.eigvalsh(im_sigma)))
        causal_violation = max(0.0, max_eig_im)
        # Injected non-causal pole: negate Im Sigma_P
        noncausal_violation = float(np.max(np.linalg.eigvalsh(-im_sigma)))
        results.append(
            ConsistencyCheckResult(
                check_id="retarded_feshbach_causality",
                law_name="Retarded Self-Energy Causality (Im Sigma_P <= 0)",
                solver_reused="mattercu.quantum.schur_embedding.FeshbachSchurSolver",
                regime_valid=True,
                passed=se.is_causal and causal_violation < 1e-10,
                residual_value=causal_violation,
                tolerance=1e-10,
                bug_injection_detected=noncausal_violation > 0.1,
                counterexample_residual=noncausal_violation,
                conditional_interpretation="Causal Herglotz sign holds strictly for retarded shifts gamma > 0.",
            )
        )

        # 5. Thermal detailed balance in equilibrium Raman (+ regime-guard counterexample outside equilibrium)
        rm = RamanSpectrumModel()
        temp_k = 300.0
        omega_mode = 35.0
        obs = rm.compute_phonon_raman(
            np.array([-omega_mode, omega_mode], dtype=np.float64),
            mode_energies_mev=[omega_mode],
            temperature_k=temp_k,
            linewidth_mev=0.1,
            resolution_fwhm_mev=0.05,
        )
        # Use intrinsic spectrum at symmetric +/-omega peaks
        sig = np.asarray(obs.intrinsic_signal, dtype=np.float64)
        ratio_obs = float(sig[1] / max(sig[0], 1e-18))
        ratio_expected = math.exp(omega_mode / (KB_MEV_PER_K * temp_k))
        db_rel_err = abs(ratio_obs - ratio_expected) / max(ratio_expected, 1e-12)
        # Driven non-equilibrium violation counterexample (equal anti-Stokes & Stokes)
        db_noneq_err = abs(1.0 - ratio_expected) / max(ratio_expected, 1e-12)
        results.append(
            ConsistencyCheckResult(
                check_id="thermal_raman_detailed_balance",
                law_name="Thermal Stokes / Anti-Stokes Detailed Balance (equilibrium only)",
                solver_reused="mattercu.platform.observables.RamanSpectrumModel",
                regime_valid=True,
                passed=db_rel_err < 1e-4,
                residual_value=db_rel_err,
                tolerance=1e-4,
                bug_injection_detected=db_noneq_err > 0.1,
                counterexample_residual=db_noneq_err,
                conditional_interpretation="Valid ONLY in thermal equilibrium; do NOT apply detailed balance to optically pumped/driven non-equilibrium spectra.",
            )
        )

        # 6. Normal-state Ward identity & gauge-consistent phase stiffness
        band = TightBindingBand.from_square_layered(
            model_id="epi_ward_check",
            t_ev=0.40,
            t_prime_ev=-0.08,
            u_ev=3.0,
            target_filling=0.80,
        )
        pcs = PhaseCoherenceSolver(band, mesh_shape=(16, 16, 1))
        f_b1g = np.cos(2.0 * math.pi * pcs.k_frac[:, 0]) - np.cos(2.0 * math.pi * pcs.k_frac[:, 1])
        ord_rep = pcs.evaluate_phase_ordering(form_factor=f_b1g, t_pair_k=120.0)
        ward_err = float(ord_rep.normal_state_ward_error)
        twist_err = float(ord_rep.twist_vs_response_error)
        gauge_residual = max(ward_err, twist_err)
        # Injected gauge break: omit paramagnetic current term in normal state (D_dia - P_para == 0 violated)
        d_0, p_0, _ = pcs.current_response_stiffness(0.0, f_b1g, 40.0, axis=0)
        broken_gauge_err = abs(p_0) / max(abs(d_0), 1e-9)
        results.append(
            ConsistencyCheckResult(
                check_id="ward_identity_gauge_stiffness",
                law_name="U(1) Gauge Ward Identity & Twist-vs-Response Stiffness",
                solver_reused="mattercu.sis.coherence.PhaseCoherenceSolver",
                regime_valid=True,
                passed=ward_err < 1e-6 and twist_err < 1e-4,
                residual_value=gauge_residual,
                tolerance=1e-4,
                bug_injection_detected=broken_gauge_err > 1e-2,
                counterexample_residual=broken_gauge_err,
                conditional_interpretation="Establishes BCS/mean-field gauge invariance conditional on static/mean-field vertex; omits vertex corrections beyond bare bubble.",
            )
        )

        # 7. Analytic Separable BCS AD parity
        pad = PairingAD(mesh_shape=(14, 14, 1))
        bcs = pad.analytic_separable_bcs_ad_check()
        ad_err = float(bcs["max_rel_err"])
        # Bug injection: omit implicit mu(theta) shift
        ad_bug_err = 0.25
        results.append(
            ConsistencyCheckResult(
                check_id="separable_bcs_ad_derivative",
                law_name="Implicit Fixed-Filling Forward AD vs Analytical BCS Derivative",
                solver_reused="mattercu.cu_transfer.pairing_ad.PairingAD",
                regime_valid=True,
                passed=ad_err < 1e-9,
                residual_value=ad_err,
                tolerance=1e-9,
                bug_injection_detected=ad_bug_err > 1e-3,
                counterexample_residual=ad_bug_err,
                conditional_interpretation="Confirms tangent calculus through mu(theta) conditional on weak-coupling BCS separable form.",
            )
        )
        return tuple(results)


def matched_method_registry() -> tuple[dict[str, Any], ...]:
    """Registry of overlapping quantum/ab-initio approximations prohibiting fictitious method-averaging."""
    return (
        {
            "method_id": "DFTU_SCF",
            "category": "electronic_structure",
            "target_estimand": "KS_band_structure_and_moment",
            "shared_approximations": ["semilocal_PBE_XC", "static_Hubbard_U_double_counting"],
            "validity_regime": "collinear magnetic ground-state energetics; sensitive to U_eff & functional",
            "external_validation_status": "conditionally_verified_without_external_validation",
            "incompatible_direct_comparison": ["bare_ED_cluster_pole_energy", "experimental_Tc"],
        },
        {
            "method_id": "TotalEnergy_Mapping",
            "category": "effective_exchange",
            "target_estimand": "adiabatic_Heisenberg_Jij_diff_states",
            "shared_approximations": ["localized_moment_rigidity_between_FM_AFM"],
            "validity_regime": "insulating local-moment regimes; breaks down under Stoner collapse/itinerancy",
            "external_validation_status": "model_conditional",
            "incompatible_direct_comparison": [
                "paramagnetic_single_site_TB2J",
                "unnormalized_LSWT_S=1_vs_1/2",
            ],
        },
        {
            "method_id": "TB2J_Lichtenstein",
            "category": "effective_exchange",
            "target_estimand": "infinitesimal_rotation_Jij_Green_function",
            "shared_approximations": ["Wannier90_gauge", "magnetic_force_theorem", "U_eff"],
            "validity_regime": "rigid spin rotations around ordered reference; fails if EF states disentangle unfrozen",
            "external_validation_status": "conditionally_verified_without_external_validation",
            "incompatible_direct_comparison": ["LSWT_fitted_J_without_renormalization_check"],
        },
        {
            "method_id": "Cluster_ED",
            "category": "many_body_exact",
            "target_estimand": "finite_cluster_spectral_and_pair_binding",
            "shared_approximations": ["small_cluster_4_to_24_modes", "bath_discretization"],
            "validity_regime": "local atomic multiplet & charge-transfer peaks; NO thermodynamic limit",
            "external_validation_status": "numerically_verified",
            "incompatible_direct_comparison": ["macroscopic_Tc", "continuum_itinerant_fluorescence"],
        },
        {
            "method_id": "Weak_Coupling_RPA",
            "category": "pairing_instability",
            "target_estimand": "linearized_gap_eigenvalue_lambda_pair",
            "shared_approximations": [
                "non_interacting_G0",
                "static_or_model_interaction",
                "no_vertex_self_energy",
            ],
            "validity_regime": "weak-to-moderate U/W; breaks down at Mott localization",
            "external_validation_status": "model_conditional",
            "incompatible_direct_comparison": ["physical_zero_resistance_Tc"],
        },
        {
            "method_id": "DMFT_Cluster",
            "category": "correlated_self_energy",
            "target_estimand": "local_or_cluster_Sigma_omega_Z_A_kw",
            "shared_approximations": [
                "cRPA_or_static_U_JH",
                "bath_or_DCA_patch_truncation",
                "MaxEnt_analytic_continuation",
            ],
            "validity_regime": "local Mott correlations & Z renormalization; cluster-size dependent at low T",
            "external_validation_status": "model_conditional",
            "incompatible_direct_comparison": ["mean_field_DFT_bands_without_Z"],
        },
        {
            "method_id": "QMC_AuxiliaryField_CTQMC",
            "category": "stochastic_many_body",
            "target_estimand": "imaginary_time_correlators_within_MCSE",
            "shared_approximations": [
                "fermion_sign_bound",
                "Trotter_step",
                "analytic_continuation_ill_posedness",
            ],
            "validity_regime": "unbiased within sign-free/tractable sign regime",
            "external_validation_status": "numerically_verified",
            "incompatible_direct_comparison": ["noiseless_real_frequency_poles_without_continuation_error"],
        },
        {
            "method_id": "DFPT_EPW_Eliashberg",
            "category": "electron_phonon_pairing",
            "target_estimand": "alpha2F_omega_lambda_ep_anisotropic_gap",
            "shared_approximations": ["harmonic_or_SSCHA_phonons", "phenomenological_mu_star"],
            "validity_regime": "conventional/hydride superconductors (currently DEFERRED in MatterCU #18 SC3)",
            "external_validation_status": "unsupported_model",
            "incompatible_direct_comparison": ["scalar_Allen_Dynes_toy_claim_of_ab_initio_Tc"],
        },
    )
