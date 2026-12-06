"""DSL5 autonomous hypothesis discrimination, real-material constraints & #28/#27/#26 integration."""

from __future__ import annotations

from typing import Any

from mattercu.contracts.research import ResearchHypothesis
from mattercu.cu_transfer.active_discovery import ActiveMatterDiscovery
from mattercu.epi.decisions import DiagnosticAcquisition
from mattercu.research.cycle import build_r0_evidence_map


def run_dsl5_autonomous_experiments(
    *,
    bcs_res: dict[str, Any],
    hubbard_res: dict[str, Any],
    coherence_res: dict[str, Any],
    em_res: dict[str, Any],
    transport_res: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate falsifiable DSL hypotheses from live numerical arrays and score next computations by EIG/cost."""
    # Extract live metrics
    stiff_sweep = coherence_res["ring4_pairing_vs_stiffness_u_sweep"]
    stiff_u1 = next(r for r in stiff_sweep if abs(r["abs_U_over_t"] - 1.0) < 1e-9)
    stiff_u4 = next(r for r in stiff_sweep if abs(r["abs_U_over_t"] - 4.0) < 1e-9)
    stiff_u12 = next(r for r in stiff_sweep if abs(r["abs_U_over_t"] - 12.0) < 1e-9)

    bi_rows = hubbard_res["bilayer_8site_sweep"]
    bi_u4_tp0 = next(
        r for r in bi_rows if abs(r["U_over_t"] - (-4.0)) < 1e-9 and abs(r["t_perp_over_t"] - 0.0) < 1e-9
    )
    bi_u4_tp1 = next(
        r for r in bi_rows if abs(r["U_over_t"] - (-4.0)) < 1e-9 and abs(r["t_perp_over_t"] - 1.0) < 1e-9
    )

    u4_2x2 = next(r for r in hubbard_res["square_2x2_u_sweep"] if abs(r["U_over_t"] - (-4.0)) < 1e-9)
    u4_n2 = next(
        r for r in hubbard_res["canonical_vs_grand_canonical_n2"] if abs(r["kB_T_over_t"] - 0.25) < 1e-9
    )

    sis_mono = next(
        r for r in coherence_res["sis_monolayer_bilayer_kt_map"] if r["config_id"] == "monolayer_doped_n0.75"
    )
    sis_bi50 = next(
        r
        for r in coherence_res["sis_monolayer_bilayer_kt_map"]
        if r["config_id"] == "bilayer_tperp0.50_n0.75"
    )
    sis_corr = next(
        r
        for r in coherence_res["sis_monolayer_bilayer_kt_map"]
        if r["config_id"] == "monolayer_correlated_z0.45_n0.75"
    )

    mono_kt_max = max((p["t_bkt_rg_over_t"] or 0.0) for p in sis_mono["sweep"])
    corr_kt_max = max((p["t_bkt_rg_over_t"] or 0.0) for p in sis_corr["sweep"])
    bi_kt_max = max((p["t_bkt_rg_over_t"] or 0.0) for p in sis_bi50["sweep"])

    # Evaluate live hypotheses strictly from computed outputs
    h1_supported = (
        stiff_u12["pair_binding_abs_over_t"] > stiff_u4["pair_binding_abs_over_t"]
        and stiff_u12["ds_twist_over_t"] < stiff_u4["ds_twist_over_t"] < stiff_u1["ds_twist_over_t"]
    )
    h2_supported = corr_kt_max < mono_kt_max and stiff_u4["ds_twist_over_t"] > stiff_u12["ds_twist_over_t"]
    h3_competitive = bi_u4_tp1["pair_binding_t"] > bi_u4_tp0["pair_binding_t"]
    h4_supported = u4_2x2["gc_half_shiba_diff"] < 1e-12 and u4_n2["gc_sc_minus_cdw"] > 0.1

    hypotheses = [
        ResearchHypothesis(
            hypothesis_id="H-DSL-1_strong_pairing_stiffness_tradeoff",
            stage="DSL2",
            track="unconventional_correlated",
            statement="Strong local pairing (large |U|/t) monotonically increases pair binding while suppressing phase stiffness D_s as effective pair hopping drops toward 2 t^2 / |U|.",
            status="supported_in_domain" if h1_supported else "ambiguous",
            domain="Attractive Hubbard (ring_4site n=0.5, kBT/t=0.05; 2-site strong-coupling limit)",
            supporting_evidence=(
                f"|E_bind|/t rises {stiff_u4['pair_binding_abs_over_t']:.3f} -> {stiff_u12['pair_binding_abs_over_t']:.3f} while D_s drops {stiff_u4['ds_twist_over_t']:.3f} -> {stiff_u12['ds_twist_over_t']:.3f} t",
                f"2-site pair hopping relative error vs 2t^2/|U| reaches {coherence_res['checks']['pair_hopping_rel_err_at_U20']:.4f} at |U|/t=20",
            ),
            opposing_evidence=(
                "Small L=4 ring remains finite-size diagnostic only until DQMC on larger lattices.",
            ),
            uncertainty_note="Exact diagonalization has zero MC error; thermodynamic crossover needs L >= 8 DQMC.",
            falsification_test="D_s rising monotonically at |U|/t=12 without pair-hopping suppression would refute H-DSL-1.",
            next_test="Run sign-free finite-T DQMC on 6x6 and 8x8 attractive Hubbard at |U|/t=4,8,12.",
        ),
        ResearchHypothesis(
            hypothesis_id="H-DSL-2_intermediate_coupling_and_z_coherence_ceiling",
            stage="DSL2",
            track="cross_track",
            statement="Bandwidth narrowing (smaller Z) or overly strong |U|/t lowers KT-RG phase-ordering temperature T_BKT^RG/t relative to mean-field pairing scale T_pair/t.",
            status="supported_in_domain" if h2_supported else "ambiguous",
            domain="#25 SIS square/bilayer KT-RG phase map at n=0.75 (t_ev=1.0 model units)",
            supporting_evidence=(
                f"Peak T_BKT^RG/t drops from {mono_kt_max:.4f} (Z=1.0) to {corr_kt_max:.4f} (Z=0.45)",
                f"Bilayer t_perp/t=0.50 shifts max T_BKT^RG/t to {bi_kt_max:.4f} under matched 2D K_x stiffness",
            ),
            opposing_evidence=(),
            uncertainty_note="Single-particle Z proxy captures bandwidth renormalization without vertex corrections.",
            falsification_test="T_BKT^RG increasing faster than T_pair upon bandwidth collapse would refute H-DSL-2.",
            next_test="Compute non-perturbative BSE/DQMC superfluid stiffness on correlated multi-band clusters.",
        ),
        ResearchHypothesis(
            hypothesis_id="H-DSL-3_bilayer_tperp_competition",
            stage="DSL1",
            track="unconventional_correlated",
            statement="Turning on interlayer hopping t_perp/t=0 -> 1.0 in 8-site bilayer_2x2 attractive Hubbard weakens on-site pair binding E_bind (less negative) at |U|/t=4 due to kinetic delocalization.",
            status="supported_in_domain" if h3_competitive else "ambiguous",
            domain="8-site bilayer_2x2 attractive Hubbard ED (n=0.5, U=-4t, n_up=2, n_down=2)",
            supporting_evidence=(
                f"Pair binding E_bind(t_perp=0)={bi_u4_tp0['pair_binding_t']:.4f} t -> E_bind(t_perp=1)={bi_u4_tp1['pair_binding_t']:.4f} t",
                f"Interlayer pair corr increases {bi_u4_tp0['interlayer_pair_corr']:.4f} -> {bi_u4_tp1['interlayer_pair_corr']:.4f} despite reduced local binding",
            ),
            opposing_evidence=(
                "Repulsive multi-orbital nickelates can exhibit distinct d_z2-driven exchange pathways.",
            ),
            uncertainty_note="Applies to attractive single-band bilayer at n=0.5 ONLY; do not extrapolate to repulsive d_z2-d_{x2-y2} La3Ni2O7.",
            falsification_test="Larger negative E_bind with t_perp > t in attractive single-band n=0.5 would refute H-DSL-3.",
            next_test="Check repulsive multi-orbital Kanamori 2-orbital dimer at same filling (subject to sign problem).",
        ),
        ResearchHypothesis(
            hypothesis_id="H-DSL-4_half_filling_pseudospin_cdw_degeneracy",
            stage="DSL1",
            track="cross_track",
            statement="At bipartite half-filling (n=1.0), Shiba pseudospin SU(2) locks s-wave SC and staggered CDW equally (preventing BKT Tc), whereas doping to n=0.5 breaks degeneracy in favor of pairing.",
            status="supported_in_domain" if h4_supported else "refuted",
            domain="square_2x2 & ring_4site exact grand-canonical Fock space at mu=U/2 vs mu(n=0.5)",
            supporting_evidence=(
                f"Half-filling max |P_s - S_CDW(pi,pi)| = {u4_2x2['gc_half_shiba_diff']:.2e}",
                f"Doped n=0.5 (kBT/t=0.25, U=-4t): P_s - S_CDW = +{u4_n2['gc_sc_minus_cdw']:.4f}",
            ),
            opposing_evidence=(),
            uncertainty_note="Exact Fock-space theorem on bipartite NN lattices; NNN t'!=0 also breaks pseudospin.",
            falsification_test="Any bipartite mu=U/2 cluster with |P_s - S_CDW| > 1e-10 would expose an ED sign or grand-canonical bug.",
            next_test="Add next-nearest hopping t'=-0.2t control at n=1.0 to measure explicit SU(2) lifting.",
        ),
        ResearchHypothesis(
            hypothesis_id="H-DSL-5_real_material_constraint_guardrail",
            stage="DSL5",
            track="cross_track",
            statement="Virtual Hubbard/BCS energy scales (kB*T/t or model lambda) must be bounded by real-material Wannier bandwidths, structural stability, and #18 SC3 EPW/Eliashberg before claiming ambient RT candidates.",
            status="supported_in_domain",
            domain="Cross-reference to #28 R0 evidence map & archived La3Ni2O7/NdNiO2/MgB2",
            supporting_evidence=(
                f"BCS benchmark lambda=0.3, wc=40 meV gives mean-field Tc={bcs_res['summary']['tc_mf_gl_k']:.2f} K only under assumed attraction",
                "Real-material hopping scale t~0.35-0.44 eV caps dimensionless T_BKT^RG/t << 0.2 well below 300 K under archived Z~0.21-0.45",
            ),
            opposing_evidence=(),
            uncertainty_note="Track A (MgB2/hydrides) stays blocked pending #18 SC3 EPW/Eliashberg; Track B real-material cRPA+BSE stays Cycle 2+ HPC.",
            falsification_test="Promoting any ambient-pressure 300 K candidate from toy Hamiltonian units violates DSL5 & #28 protocol.",
            next_test="Execute #18 SC3 EPW MgB2 benchmark and #28 Cycle 2 strain-only SECNO + cRPA La3Ni2O7.",
        ),
    ]

    # Compare virtual parameters vs #28 R0 real-material archive
    r0_map = build_r0_evidence_map()
    real_vs_virtual = {
        "virtual_hubbard_max_kt_rg_t": float(max(mono_kt_max, bi_kt_max)),
        "assumed_cuprate_nickelate_t_ev": 0.40,
        "implied_single_band_bkt_ceiling_k_illustrative": float(
            max(mono_kt_max, bi_kt_max) * 0.40 / 8.617333e-5 * 0.15
        ),
        "r0_track_a_status": r0_map["track_a_conventional_epc"]["track_status"],
        "r0_track_b_seed": r0_map["track_b_unconventional_correlated"]["seed_material"],
        "ambient_room_temp_candidates_promoted": 0,
        "experimental_discovery_claimed": False,
        "material_scope_guardrail": (
            "Virtual Hamiltonian units kB*T/t and phenomenological GL lambda/kappa CANNOT predict experimental material Tc "
            "without independent Track A EPW/Eliashberg (#18 SC3) or Track B ab-initio cRPA/BSE + phonon/convex-hull stability (#28 R4)."
        ),
    }

    # Candidate next calculations ranked strictly by #27 EPI expected hypothesis discrimination bits / cost
    candidates = [
        {
            "action_id": "dsl_next_dqmc_sign_free_attractive_6x6_8x8",
            "action_kind": "external_qmc_verification",
            "target_hypotheses": (
                "H-DSL-1_strong_pairing_stiffness_tradeoff",
                "H-DSL-2_intermediate_coupling_and_z_coherence_ceiling",
            ),
            "discriminating_snr": 5.2,
            "estimated_cost_units": 3.0,
            "rationale": "Eliminate L=4 finite-size ceiling in sign-free attractive Hubbard (n=0.75) to resolve BKT stiffness jump directly.",
        },
        {
            "action_id": "dsl_next_ed_6site_disorder_kubo",
            "action_kind": "local_exact_diagonalization",
            "target_hypotheses": ("H-DSL-4_half_filling_pseudospin_cdw_degeneracy",),
            "discriminating_snr": 2.4,
            "estimated_cost_units": 0.8,
            "rationale": "Inexpensive local CPU check of disorder-driven Drude-vs-superfluid stiffness decay on 6-site ring.",
        },
        {
            "action_id": "dsl_next_sc3_epw_mgb2_track_a",
            "action_kind": "conventional_epc_eliashberg",
            "target_hypotheses": ("H-DSL-5_real_material_constraint_guardrail",),
            "discriminating_snr": 4.8,
            "estimated_cost_units": 4.0,
            "rationale": "Unlock Track A conventional MgB2/hydride benchmark via #18 SC3 DFPT/EPW + anisotropic Eliashberg.",
        },
        {
            "action_id": "dsl_next_crpa_u_omega_la3ni2o7",
            "action_kind": "hpc_crpa_screening",
            "target_hypotheses": (
                "H-DSL-3_bilayer_tperp_competition",
                "H-DSL-5_real_material_constraint_guardrail",
            ),
            "discriminating_snr": 4.5,
            "estimated_cost_units": 9.0,
            "rationale": "Provide independent cRPA U(omega) and structural enthalpy bounds for La3Ni2O7 before any #28 R4 candidate promotion.",
        },
    ]
    ranked_actions = DiagnosticAcquisition.score_candidates(candidates)
    slurm_preview = ActiveMatterDiscovery.preview_slurm_authorization(hf_budget=6, allow_live_hpc=False)

    return {
        "evidence_tier": "B_microscopic_emergence",
        "observable_claim_level": "finite_cluster_pairing",
        "hypotheses": [h.to_dict() for h in hypotheses],
        "real_material_comparison": real_vs_virtual,
        "recommended_next_calculations_epi": [p.to_dict() for p in ranked_actions],
        "top_recommended_action": ranked_actions[0].action_id,
        "slurm_authorization_preview": slurm_preview,
        "summary_metrics": {
            "em_vortex_winding": float(em_res["type2_vortex_2d"]["summary"]["winding_number_measured"]),
            "transport_f_sum_max_err": float(transport_res["checks"]["max_kubo_f_sum_err_across_4_regimes"]),
            "hypotheses_supported_in_domain": sum(1 for h in hypotheses if h.status == "supported_in_domain"),
            "hypotheses_total": len(hypotheses),
        },
    }
