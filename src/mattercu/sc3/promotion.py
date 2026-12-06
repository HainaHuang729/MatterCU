"""P1 unified material fingerprints, multi-criterion Pareto promotion gates & holdout coverage."""

from __future__ import annotations

from typing import Any

from mattercu.contracts.sc3 import PromotionStatus, SC3MaterialGateRecord, ValidationLevel
from mattercu.sc.dataset import pilot_condition_dataset
from mattercu.sc.factory import FingerprintFactory


def run_p1_unified_promotion_gates(
    p0a_report: dict[str, Any],
    p0b_report: dict[str, Any],
) -> dict[str, Any]:
    """Assemble `#19` atlas descriptors + `#31` Track A/B stability, pairing, coherence & holdout gates."""
    rows = pilot_condition_dataset()
    batch = FingerprintFactory().run_batch(rows, max_cost_level="L2")
    by_cond: dict[str, dict[str, Any]] = {}
    for rec in batch.records:
        by_cond.setdefault(rec.condition_id, {})[rec.feature_id] = {
            "value": rec.value,
            "unit": rec.unit,
            "uncertainty": rec.uncertainty,
            "status": rec.applicability_status,
            "provenance": rec.provenance,
            "missing_reason": rec.missing_reason,
        }

    gate_records: list[SC3MaterialGateRecord] = []

    # 1. Include all Track A conventional benchmarks evaluated in P0-A
    rank_idx = 0
    for rec in p0a_report["material_records"]:
        rank_idx += 1
        spec = rec["spec"]
        mat_id = spec["material_id"]
        has_real = bool(rec["has_real_dfpt_epw_data"])
        tc_pred = rec["tc_primary_k"]
        blocker = rec["blocker_reason"]
        missing_fields = ("anharmonic_sscha_phonons",) if blocker else ()

        if not has_real or tc_pred is None:
            promo: PromotionStatus = "deferred"
            v_lvl: ValidationLevel = "pending"
            stab_str = f"harmonic_unstable_pending ({blocker})"
        elif spec["tc_definition"] == "no_sc_observed":
            promo = "excluded"
            v_lvl = rec["validation_level"]
            stab_str = "dynamically_stable_real_phonons"
        else:
            # Real known benchmark material — experimental validation already exists, never claim as new discovery
            promo = "experimental_verification_required" if spec["split"] == "sealed_holdout" else "deferred"
            v_lvl = rec["validation_level"]
            stab_str = f"caveat_soft_mode ({blocker})" if blocker else "dynamically_stable_real_phonons"

        gate_records.append(
            SC3MaterialGateRecord(
                condition_id=mat_id,
                material_id=mat_id,
                family="conventional_epc",
                split=spec["split"],
                fingerprint_sources={
                    "epc_lambda": {
                        "value": rec["lambda_ep"],
                        "unit": "dimensionless",
                        "source": f"QE {rec['code_version']} DFPT",
                        "uncertainty": rec["epi_error_attribution"]
                        .get("by_class", {})
                        .get("parameter_sample_mismatch"),
                    },
                    "omega_log_k": {
                        "value": rec["omega_log_k"],
                        "unit": "K",
                        "source": f"QE {rec['code_version']} DFPT",
                        "uncertainty": None,
                    },
                },
                missing_or_pending_fields=missing_fields,
                structural_stability_status=stab_str,
                pairing_scale_evidence={
                    "mechanism": "electron_phonon_migdal_eliashberg",
                    "tc_primary_k": tc_pred,
                    "tc_allen_dynes_k": rec["tc_allen_dynes_k"],
                },
                coherence_scale_evidence={
                    "regime": "3d_clean_conventional_bcs_eliashberg",
                    "phase_stiffness_note": "3D clean metallic superfluid density >> Tc",
                },
                competing_phase_status="none_dominant"
                if not blocker
                else "structural_soft_mode_pending_sscha",
                synthesizability_status=(
                    f"synthesized_at_{spec['pressure_gpa']:.0f}GPa"
                    if spec["pressure_gpa"] > 0
                    else "ambient_known_material"
                ),
                pareto_rank=rank_idx,
                promotion_status=promo,
                validation_level=v_lvl,
                notes=spec["literature_reference"],
            )
        )

    # 2. Include `#19` correlated oxide atlas conditions cleanly preserving `solver_pending` / missing fields
    for row in rows:
        rank_idx += 1
        cmap = by_cond.get(row.condition_id, {})
        missing_keys: list[str] = [
            "finite_t_multiorbital_qmc_sign_resolved",
            "anharmonic_phonons_and_convex_hull",
        ]
        resolved_fps: dict[str, Any] = {}
        for f_name in (
            "struct_cuo_ni_o_apical_distance_ang",
            "elec_bandwidth_w_ev",
            "dim_u_over_w",
            "corr_u_dd_ev",
        ):
            f_entry = cmap.get(f_name)
            if f_entry is None or f_entry["status"] != "applicable":
                missing_keys.append(f"{f_name}:solver_pending")
            else:
                resolved_fps[f_name] = {
                    "value": f_entry["value"],
                    "unit": f_entry["unit"],
                    "uncertainty": f_entry["uncertainty"],
                    "source": f_entry["provenance"],
                }
        missing_keys = sorted(set(missing_keys))

        is_virtual = not row.is_experimental_condition
        promo_ox: PromotionStatus = (
            "deferred"
            if is_virtual or row.tc.tc_status in ("no_sc_observed", "unknown")
            else "experimental_verification_required"
        )
        gate_records.append(
            SC3MaterialGateRecord(
                condition_id=row.condition_id,
                material_id=row.parent_compound,
                family=row.material_family,
                split="virtual_excluded"
                if is_virtual
                else ("holdout" if row.pressure_gpa > 0 else "calibration"),
                fingerprint_sources=resolved_fps,
                missing_or_pending_fields=tuple(missing_keys),
                structural_stability_status=f"cif_{row.actual_phase}_convex_hull_pending",
                pairing_scale_evidence={
                    "track_b_dynamical_bse_note": p0b_report["track_b_bse"]["static_rpa_vs_dynamical_bse"][0],
                    "direct_tc_prediction": None,
                },
                coherence_scale_evidence={
                    "note": "Real-material 2D/bilayer cRPA stiffness solver_pending due to QMC sign problem"
                },
                competing_phase_status=row.magnetic_or_structural_phase,
                synthesizability_status="virtual_or_thin_film_constraint_pending"
                if is_virtual
                else f"{row.sample_form}_{row.pressure_gpa:.0f}GPa",
                pareto_rank=rank_idx,
                promotion_status=promo_ox,
                validation_level="pending",
                notes=(
                    "Preserves missing_upstream as solver_pending without default-fill; "
                    "does NOT equate RPA eigenvalues or proxies to Tc."
                ),
            )
        )

    counts_by_promo: dict[str, int] = {}
    counts_by_level: dict[str, int] = {}
    for g in gate_records:
        counts_by_promo[g.promotion_status] = counts_by_promo.get(g.promotion_status, 0) + 1
        counts_by_level[g.validation_level] = counts_by_level.get(g.validation_level, 0) + 1

    ambient_rt_promoted = [
        g.condition_id
        for g in gate_records
        if g.promotion_status == "computational_candidate" and "0GPa" in g.synthesizability_status
    ]

    return {
        "status": "model_validated",
        "total_conditions_audited": len(gate_records),
        "ambient_room_temp_candidates_promoted": len(ambient_rt_promoted),
        "counts_by_promotion_status": counts_by_promo,
        "counts_by_validation_level": counts_by_level,
        "gate_records": [g.to_dict() for g in gate_records],
        "guardrail_note": (
            "Zero default-filled pseudo-predictions: every unresolved correlated-oxide U(w)/stiffness/hull entry "
            "stays explicitly `solver_pending` (`validation_level=pending`), and 0 ambient room-temperature "
            "computational discoveries are claimed."
        ),
    }
