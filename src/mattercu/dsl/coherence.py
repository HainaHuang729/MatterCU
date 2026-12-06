"""DSL2 gauge-consistent superfluid stiffness, twist-vs-Kubo parity, pair hopping, and KT-RG maps."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from mattercu.dsl.hubbard_lab import ExactFermionCluster
from mattercu.sis.coherence import PhaseCoherenceSolver, integrate_kt_rg
from mattercu.sis.pairing import TightBindingBand


def compute_ed_twist_and_kubo_stiffness(
    cluster: ExactFermionCluster,
    *,
    n_up: int,
    n_down: int,
    temp: float,
    delta_a: float = 1e-3,
    length_l: float = 4.0,
) -> dict[str, float]:
    """Compute exact ED isothermal twist stiffness, Lehmann Kubo stiffness, and Drude weight on a 1D ring."""
    beta = 1.0 / float(temp)
    s0 = cluster.solve_sector(n_up, n_down, a_x=0.0)
    sp = cluster.solve_sector(n_up, n_down, a_x=+float(delta_a))
    sm = cluster.solve_sector(n_up, n_down, a_x=-float(delta_a))

    def free_e(evals: np.ndarray) -> float:
        e_min = float(np.min(evals))
        return e_min - float(temp) * float(np.log(np.sum(np.exp(-beta * (evals - e_min)))))

    f0 = free_e(s0["evals"])
    fp = free_e(sp["evals"])
    fm = free_e(sm["evals"])
    ds_twist = ((fp - 2.0 * f0 + fm) / (float(delta_a) ** 2)) / float(length_l)

    evals = s0["evals"]
    evecs = s0["evecs"]
    e_min = float(np.min(evals))
    boltz = np.exp(-beta * (evals - e_min))
    z = float(np.sum(boltz))
    probs = boltz / z

    kx_eig = evecs.conj().T @ s0["kx_diamag_op"] @ evecs
    jx_eig = evecs.conj().T @ s0["jx_op"] @ evecs
    jx2 = np.abs(jx_eig) ** 2
    diamag_mean = float(np.real(np.sum(probs * np.diag(kx_eig))))

    de = evals[None, :] - evals[:, None]
    deg_mask = np.abs(de) < 1e-10
    p_diff = probs[:, None] - probs[None, :]
    de_safe = np.where(deg_mask, 1.0, de)

    lambda_nondeg = float(np.sum(np.where(deg_mask, 0.0, (p_diff / de_safe) * jx2)))
    lambda_deg = float(np.sum(np.where(deg_mask, beta * probs[:, None] * jx2, 0.0)))
    lambda_iso = lambda_nondeg + lambda_deg

    ds_kubo = (diamag_mean - lambda_iso) / float(length_l)
    d_drude = (diamag_mean - lambda_nondeg) / float(length_l)
    return {
        "ds_twist": float(ds_twist),
        "ds_kubo": float(ds_kubo),
        "d_drude": float(d_drude),
        "diamagnetic_weight": float(diamag_mean / float(length_l)),
        "paramagnetic_isothermal": float(lambda_iso / float(length_l)),
        "paramagnetic_nondeg": float(lambda_nondeg / float(length_l)),
        "twist_vs_kubo_err": float(abs(ds_twist - ds_kubo)),
    }


def run_dsl2_coherence_experiments(
    *,
    u_sweep_values: Sequence[float] = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0),
) -> dict[str, Any]:
    """Run DSL2 stiffness, Byers-Yang flux harmonics, 2t^2/|U| pair hopping & SIS KT-RG map."""
    # 1. Gauge-consistent twist vs Kubo & step-size convergence on 4-site ring (n=0.5, kBT/t=0.1)
    ring_u4 = ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=-4.0)
    stiff_1e3 = compute_ed_twist_and_kubo_stiffness(ring_u4, n_up=1, n_down=1, temp=0.10, delta_a=1e-3)
    stiff_5e4 = compute_ed_twist_and_kubo_stiffness(ring_u4, n_up=1, n_down=1, temp=0.10, delta_a=5e-4)
    stiff_normal = compute_ed_twist_and_kubo_stiffness(
        ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=0.0),
        n_up=1,
        n_down=1,
        temp=0.10,
        delta_a=1e-3,
    )

    # 2. Flux periodicity Phi / Phi0 in [0, 1] -> Phi0 and Phi0/2 harmonics (U = 0, -4, -8)
    flux_grid = np.linspace(0.0, 1.0, 41)
    flux_curves: dict[str, list[float]] = {}
    flux_harmonics = {}
    max_phi0_periodicity_err = 0.0
    for label, u_val in (("U0", 0.0), ("U-4", -4.0), ("U-8", -8.0)):
        cl = ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=u_val)
        free_energies = []
        for phi in flux_grid:
            a_x = (2.0 * np.pi * float(phi)) / 4.0
            evals = cl.solve_sector(1, 1, a_x=a_x)["evals"]
            e0 = float(evals[0])
            f_val = e0 - 0.10 * float(np.log(np.sum(np.exp(-(evals - e0) / 0.10))))
            free_energies.append(f_val)
        arr = np.asarray(free_energies, dtype=np.float64) - free_energies[0]
        max_phi0_periodicity_err = max(max_phi0_periodicity_err, abs(free_energies[-1] - free_energies[0]))
        flux_curves[label] = [float(x) for x in arr]
        # Cosine harmonic projection on [0, 1) using first 40 points
        th = 2.0 * np.pi * flux_grid[:-1]
        y_pts = arr[:-1]
        c1 = abs(2.0 * float(np.mean(y_pts * np.cos(th))))
        c2 = abs(2.0 * float(np.mean(y_pts * np.cos(2.0 * th))))
        flux_harmonics[label] = {
            "first_harmonic_h_over_e": float(c1),
            "second_harmonic_h_over_2e": float(c2),
            "h2e_dominance_ratio": float(c2 / max(c1 + c2, 1e-12)),
        }

    # 3. Strong-coupling 2-site pair hopping scaling: (E_pair_anti - E_pair_sym)/2 vs 2 t^2 / |U|
    pair_hopping_law = []
    for u_abs in (2.0, 4.0, 8.0, 12.0, 20.0):
        # For 2-site canonical (n_up=1, n_down=1), singlet energies are symmetric GS E_- and antisymmetric E_+ = 0!
        # Effective pair-hopping amplitude in Schrieffer-Wolff: t_pair = 2 t^2 / |U| gives splitting 2 t_pair = 4 t^2 / |U|,
        # while exact singlet gap from doubly-occupied pair manifold is (-U - sqrt(U^2 + 16 t^2)) / 2? Wait:
        # In 2-site (1,1), E_-(bond singlet) = (U - sqrt(U^2 + 16 t^2))/2, E_+(pair anti) = U!
        # Wait: let's check both low-energy doubly-occupied states:
        # {|updn, 0> +/- |0, updn>} / sqrt(2). The antisymmetric combination is an EXACT eigenstate with energy E_anti = U!
        # Whereas the symmetric combination hybridizes with |up, dn> - |dn, up> and moves to E_- = (U - sqrt(U^2 + 16t^2))/2!
        # Expanding E_anti - E_- = (U + sqrt(U^2 + 16t^2))/2 - ? Wait: at large |U| (U = -|U| < 0):
        # E_anti = -|U|, E_- = (-|U| - sqrt(U^2 + 16 t^2))/2 = -|U| - 4 t^2 / |U| + O(t^4/|U|^3)!
        # So splitting E_anti - E_- = 4 t^2 / |U| = 2 * t_pair, giving t_pair = (E_anti - E_-) / 2 -> 2 t^2 / |U|!
        cl2 = ExactFermionCluster.from_geometry("dimer_2site", t=1.0, U=-u_abs)
        evals2 = cl2.solve_sector(1, 1)["evals"]
        # E_- is evals2[0], E_anti = U is the exact state at -u_abs among the 4 eigenvalues of (1,1)
        e_gs = float(evals2[0])
        e_anti = float(-u_abs)
        t_pair_ed = 0.5 * (e_anti - e_gs)
        t_pair_sw = 2.0 / float(u_abs)
        rel_err = abs(t_pair_ed - t_pair_sw) / t_pair_sw
        pair_hopping_law.append(
            {
                "abs_U_over_t": float(u_abs),
                "t_pair_ed_over_t": float(t_pair_ed),
                "t_pair_analytic_2t2_over_U": float(t_pair_sw),
                "rel_err": float(rel_err),
            }
        )

    # 4. Pairing vs stiffness competition on ring_4site (n=0.5, kBT/t=0.05) across |U|/t
    pairing_vs_stiffness = []
    for u_abs in u_sweep_values:
        u_val = -float(u_abs)
        ring = ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=u_val)
        stiff = compute_ed_twist_and_kubo_stiffness(ring, n_up=1, n_down=1, temp=0.05, delta_a=1e-3)
        e11 = float(ring.solve_sector(1, 1)["evals"][0])
        e10 = float(ring.solve_sector(1, 0)["evals"][0])
        e00 = 0.0
        # Attraction-only binding magnitude: -(E(2)+E(0)-2E(1))
        e_bind = e11 + e00 - 2.0 * e10
        pairing_vs_stiffness.append(
            {
                "abs_U_over_t": float(u_abs),
                "pair_binding_abs_over_t": float(max(0.0, -e_bind)),
                "ds_twist_over_t": float(stiff["ds_twist"]),
                "ds_kubo_over_t": float(stiff["ds_kubo"]),
                "d_drude_over_t": float(stiff["d_drude"]),
            }
        )

    # 5. Lattice KT-RG & monolayer vs bilayer pairing-coherence map via #25 SIS PhaseCoherenceSolver
    # Model-unit convention: set t_ev = 1.0, so energies/stiffnesses reported directly in units of t!
    t_pair_ratios = (0.05, 0.10, 0.16, 0.24)
    sis_kt_map = []
    for label, tp_t, filling, z_corr in (
        ("monolayer_doped_n0.75", 0.0, 0.75, 1.0),
        ("monolayer_correlated_z0.45_n0.75", 0.0, 0.75, 0.45),
        ("bilayer_tperp0.25_n0.75", 0.25, 0.75, 1.0),
        ("bilayer_tperp0.50_n0.75", 0.50, 0.75, 1.0),
        ("monolayer_half_filling_n1.00_control", 0.0, 1.00, 1.0),
    ):
        band = TightBindingBand.from_square_layered(
            model_id=label,
            t_ev=1.0,
            t_prime_ev=-0.20,
            t_double_prime_ev=0.05,
            t_perp_ev=float(tp_t),
            target_filling=float(filling),
            a_ang=1.0,
            c_ang=1.0,
            quasiparticle_z=float(z_corr),
            data_category="synthetic",
            hamiltonian_source=f"dsl2_tight_binding_{label}",
        )
        mesh = (16, 16, 4 if abs(tp_t) > 0.0 else 1)
        coherence = PhaseCoherenceSolver(band, mesh_shape=mesh)
        f_s = np.ones(coherence.nk, dtype=np.float64)
        from mattercu.sis.symbolic import KB_EV_PER_K

        rows_model = []
        for tp_model in t_pair_ratios:
            # Convert dimensionless kB*T_pair / t -> Kelvin inside SIS solver (with t=1 eV)
            t_pair_k = float(tp_model) / KB_EV_PER_K
            d0 = coherence.mean_field_gap(f_s, 0.05 * t_pair_k, t_pair_k)
            _, _, rho_low = coherence.current_response_stiffness(d0, f_s, 0.05 * t_pair_k, axis=0)
            rep = coherence.evaluate_phase_ordering(
                form_factor=f_s,
                t_pair_k=t_pair_k,
                temperatures_k=np.linspace(0.08 * t_pair_k, 1.02 * t_pair_k, 16),
            )
            t_bkt_bare_t = None if rep.t_bkt_bare_k is None else float(rep.t_bkt_bare_k * KB_EV_PER_K)
            t_bkt_rg_t = None if rep.t_bkt_rg_k is None else float(rep.t_bkt_rg_k * KB_EV_PER_K)
            rows_model.append(
                {
                    "t_pair_over_t": float(tp_model),
                    "delta0_over_t": float(d0),
                    "rho_s_low_t_over_t": float(rho_low),
                    "t_bkt_bare_over_t": t_bkt_bare_t,
                    "t_bkt_rg_over_t": t_bkt_rg_t,
                    "ward_identity_err": float(rep.normal_state_ward_error),
                    "twist_parity_err": float(rep.twist_vs_response_error),
                    "bkt_suppression_guard_ok": (
                        t_bkt_rg_t is None
                        or (
                            t_bkt_bare_t is not None
                            and t_bkt_rg_t <= t_bkt_bare_t + 1e-9
                            and t_bkt_rg_t <= tp_model + 1e-9
                        )
                    ),
                }
            )
        sis_kt_map.append(
            {
                "config_id": label,
                "t_perp_over_t": float(tp_t),
                "filling": float(filling),
                "quasiparticle_z": float(z_corr),
                "pseudospin_half_filling_control": bool(abs(filling - 1.0) < 1e-9),
                "note": (
                    "Exact nearest-neighbor bipartite half-filling (n=1.0) has SU(2) SC=CDW degeneracy suppressing BKT Tc -> 0; kept solely as symmetry control."
                    if abs(filling - 1.0) < 1e-9
                    else "Doped away from SU(2) point; KT-RG vortex renormalized ordering strictly below bare mean-field pairing scale."
                ),
                "sweep": rows_model,
            }
        )

    # Standalone KT-RG jump check: bare K >~ 1.35 * (2/pi) survives vortex unbinding; 0.70 * (2/pi) flows to disordered phase
    _, _, sf_above = integrate_kt_rg((2.0 / np.pi) * 1.40)
    _, _, sf_below = integrate_kt_rg((2.0 / np.pi) * 0.70)

    return {
        "evidence_tier": "B_microscopic_emergence",
        "observable_claim_level": "thermodynamic_phase_transition",
        "units": {"energy": "t", "temperature": "kB*T/t", "stiffness": "t"},
        "guardrail_note": (
            "ED ring_4site stiffness and Byers-Yang flux harmonics remain finite_size_diagnostic_only "
            "(no thermodynamic Tc from L=4); 2D thermodynamic phase ordering uses #25 SIS Ward-checked stiffness "
            "and KT-RG flow kB T_BKT = (pi/2) rho_s^R, keeping nearest-neighbor half-filling explicitly flagged."
        ),
        "checks": {
            "ed_twist_vs_kubo_err_1e3": float(stiff_1e3["twist_vs_kubo_err"]),
            "ed_twist_vs_kubo_err_5e4": float(stiff_5e4["twist_vs_kubo_err"]),
            "ed_twist_step_convergence": float(abs(stiff_1e3["ds_twist"] - stiff_5e4["ds_twist"])),
            "ed_normal_u0_isothermal_vs_drude": {
                "ds_twist": float(stiff_normal["ds_twist"]),
                "d_drude": float(stiff_normal["d_drude"]),
            },
            "flux_phi0_gauge_periodicity_err": float(max_phi0_periodicity_err),
            "pair_hopping_rel_err_at_U20": float(pair_hopping_law[-1]["rel_err"]),
            "kt_rg_threshold_above_ok": bool(sf_above),
            "kt_rg_threshold_below_disordered": bool(not sf_below),
            "max_sis_ward_err": float(max(r["ward_identity_err"] for m in sis_kt_map for r in m["sweep"])),
            "max_sis_twist_err": float(max(r["twist_parity_err"] for m in sis_kt_map for r in m["sweep"])),
        },
        "ed_flux_periodicity": {
            "phi_over_phi0": [float(x) for x in flux_grid],
            "free_energy_shift_by_u": flux_curves,
            "harmonics": flux_harmonics,
        },
        "strong_coupling_pair_hopping_2site": pair_hopping_law,
        "ring4_pairing_vs_stiffness_u_sweep": pairing_vs_stiffness,
        "sis_monolayer_bilayer_kt_map": sis_kt_map,
    }
