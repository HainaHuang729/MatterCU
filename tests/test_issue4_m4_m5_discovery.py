"""Tests for Issue #4 M4 (cross-material extrapolation) & M5 (inverse design & beamtime optimizer)."""

from __future__ import annotations

import numpy as np

from nickelsim.platform import (
    InverseDesignTarget,
    default_registry,
    optimize_experimental_beamtime,
    run_cross_material_extrapolation,
    run_inverse_materials_design,
    run_platform_doctor,
)


def test_cross_material_families_and_altermagnet_symmetries() -> None:
    report = run_cross_material_extrapolation(seed=42)
    assert len(report.entries) == 4
    families = {e.family: e for e in report.entries}
    assert set(families.keys()) == {
        "bilayer_nickelate",
        "infinite_layer_nickelate",
        "parent_cuprate",
        "altermagnet",
    }

    # Check quantitative physical scales across all 4 families
    lno = families["bilayer_nickelate"].metrics
    assert lno["bilayer_splitting_mev"] > 20.0
    assert lno["ins_peak_mev"] > 18.0
    assert lno["optical_mode_mev"] > lno["acoustic_mode_mev"]

    nd = families["infinite_layer_nickelate"].metrics
    assert 160.0 < nd["ins_zone_boundary_mev"] < 230.0

    lco = families["parent_cuprate"].metrics
    assert 260.0 < lco["ins_zone_boundary_mev"] < 340.0
    assert lco["raman_b1g_peak_mev"] > 300.0

    am = families["altermagnet"].metrics
    assert am["max_splitting_h00_mev"] > 1.0
    assert am["nodal_hh0_max_splitting_mev"] < 1e-10
    assert am["c4t_sign_reversal_residual_mev"] < 1e-10

    # Extrapolation coverage + explicit high-pressure/cross-family negative results
    in_dom = [d for d in report.extrapolation_diagnostics if d.in_domain]
    ood_dom = [d for d in report.extrapolation_diagnostics if not d.in_domain]
    assert len(in_dom) == 4
    assert all(d.within_95ci for d in in_dom)
    assert len(ood_dom) == 1
    assert not ood_dom[0].within_95ci
    assert "structural_phase_transition" in ood_dom[0].failure_mode

    assert len(report.negative_results) == 2
    assert report.summary["altermagnet_nodal_residual_mev"] < 1e-10
    assert report.summary["altermagnet_c4t_reversal_residual_mev"] < 1e-10


def test_inverse_materials_design_pareto_and_degeneracy() -> None:
    target = InverseDesignTarget(
        target_magnon_bandwidth_mev=165.0,
        target_raman_b1g_mev=198.0,
        target_dd_peak_ev=1.65,
        target_dz2_hole_fraction=None,
        max_pressure_gpa=15.0,
        max_abs_strain=0.03,
    )
    res = run_inverse_materials_design(target=target, seed=42)
    assert len(res.candidates) >= 24
    assert len(res.pareto_front) >= 2
    assert all(c.passed_stability and c.pareto_rank == 0 for c in res.pareto_front)
    assert any((not c.passed_stability) and c.pressure_gpa > 15.0 for c in res.candidates)
    # Multiple chemically/mechanically distinct routes must appear as degenerate solutions
    assert len(res.degenerate_solutions) >= 2
    assert "NEVER predicts Tc" in res.scientific_disclaimer
    d = res.to_dict()
    assert d["n_pareto_front"] == len(res.pareto_front)


def test_beamtime_eig_optimizer_and_ood_trigger() -> None:
    res = optimize_experimental_beamtime(target_risk_mev=12.0, seed=42)
    assert len(res.channels) == 6
    assert len(res.cost_aware_schedule) == 6
    assert len(res.expensive_first_baseline) == 6

    # Monotonic EIG accumulation and monotonic uncertainty reduction
    eigs = [s.cumulative_eig_nats for s in res.cost_aware_schedule]
    assert all(eigs[i + 1] >= eigs[i] for i in range(len(eigs) - 1))
    assert res.cost_aware_schedule[-1].blind_rixs_peak_std_mev < res.cost_aware_schedule[0].blind_rixs_peak_std_mev

    # Cost-aware schedule reaches target risk strictly faster (fewer hours) than starting with INS+RIXS
    assert res.beamtime_saved_hours > 0.0
    assert res.beamtime_reduction_fraction > 0.1

    # OOD anomaly trigger cleanly distinguishes in-model draw vs unmodeled physics anomaly
    assert not res.ood_nominal.ood_detected
    assert not res.ood_nominal.recommend_real_experiment
    assert res.ood_anomaly.ood_detected
    assert res.ood_anomaly.recommend_real_experiment
    assert res.ood_anomaly.chi2_per_dof > 5.0

    # Plugin registry & doctor integration
    reg = default_registry()
    assert reg.get("inference", "inverse_materials_design").status == "implemented"
    assert reg.get("inference", "beamtime_eig_optimizer").status == "implemented"
    doc = run_platform_doctor()
    assert doc["capability_matrix"]["cross_material_extrapolation_m4"] == "implemented_issue4_m4"
    assert doc["capability_matrix"]["inverse_design_and_beamtime_eig_m5"] == "implemented_issue4_m5"
