"""Tests for beamline-aware fast RIXS scan planner and offline rehearsal demo CSV fixtures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.rixs.scan.cli.audit import add_fast_plan_parser, run_fast_plan
from mattercu.rixs.scan.fast_planner import (
    BEAMLINE_PRESETS,
    BeamlinePreset,
    FastScanItem,
    build_fast_schedule,
    evaluate_candidate_geometry,
    get_beamline_preset,
    load_fast_scan_candidates,
)
from mattercu.rixs.scan.signed_counts import fit_signed_counts

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


# ---------------------------------------------------------------------------
# 1. Beamline presets & custom overrides
# ---------------------------------------------------------------------------


def test_beamline_presets_and_custom_overrides():
    assert set(BEAMLINE_PRESETS) == {"TPS_41A", "DIAMOND_I21", "ESRF_ID32"}

    tps = BEAMLINE_PRESETS["TPS_41A"]
    assert tps.two_theta_range_deg == (17.0, 163.0)
    assert tps.default_two_theta_deg == 150.0
    assert tps.min_grazing_deg == 10.0
    assert tps.resolution_mev == 67.0
    assert tps.arm_move_and_recal_min == 25.0
    assert tps.per_theta_align_min == 15.0
    assert tps.pol_switch_min == 5.0
    assert tps.has_in_vacuum_phi is False

    i21 = BEAMLINE_PRESETS["DIAMOND_I21"]
    assert i21.two_theta_range_deg == (0.0, 154.0)
    assert i21.default_two_theta_deg == 154.0
    assert i21.resolution_mev == 46.0
    assert i21.arm_move_and_recal_min == 20.0
    assert i21.per_theta_align_min == 10.0
    assert i21.pol_switch_min == 4.0
    assert i21.has_in_vacuum_phi is True
    assert i21.chi_range_deg == (-30.0, 45.0)
    assert i21.phi_range_deg == (-90.0, 90.0)

    id32 = BEAMLINE_PRESETS["ESRF_ID32"]
    assert id32.two_theta_range_deg == (50.0, 149.5)
    assert id32.default_two_theta_deg == 149.5
    assert id32.resolution_mev == 40.0
    assert id32.has_in_vacuum_phi is True

    # Custom overrides of every field + alias resolution
    custom = get_beamline_preset(
        "tps-41a",
        two_theta_range_deg=(20.0, 160.0),
        default_two_theta_deg=140.0,
        min_grazing_deg=12.0,
        resolution_mev=55.0,
        arm_move_and_recal_min=30.0,
        per_theta_align_min=12.0,
        pol_switch_min=6.0,
        has_in_vacuum_phi=True,
        chi_range_deg=(-15.0, 15.0),
        phi_range_deg=(-60.0, 60.0),
    )
    assert isinstance(custom, BeamlinePreset)
    assert custom.two_theta_range_deg == (20.0, 160.0)
    assert custom.default_two_theta_deg == 140.0
    assert custom.min_grazing_deg == 12.0
    assert custom.resolution_mev == 55.0
    assert custom.arm_move_and_recal_min == 30.0
    assert custom.per_theta_align_min == 12.0
    assert custom.pol_switch_min == 6.0
    assert custom.has_in_vacuum_phi is True
    assert custom.chi_range_deg == (-15.0, 15.0)
    assert custom.phi_range_deg == (-60.0, 60.0)


# ---------------------------------------------------------------------------
# 2. Exact SECNO scattering kinematics & safety filter
# ---------------------------------------------------------------------------


def test_secno_exact_geometry_and_safety_filter():
    kw = dict(a_ang=3.86, c_ang=3.27, incident_ev=847.5, grazing_mode="out", preset="TPS_41A")

    # (0.34, 0.33) at 150 deg -> exit ~6.635 deg -> REJECTED under min_grazing_deg=10.0
    g_rej = evaluate_candidate_geometry(0.34, 0.33, two_theta_deg=150.0, **kw)
    assert g_rej.kinematically_reachable is True
    assert g_rej.surface_accessible is True
    assert g_rej.accepted is False
    assert g_rej.beta_deg == pytest.approx(6.635, abs=0.05)
    assert g_rej.min_surface_angle_deg == pytest.approx(6.635, abs=0.05)
    assert any("grazing_angle_below_min" in r for r in g_rej.rejection_reasons)

    # (0.35, 0.29) at 150 deg -> exit ~11.909 deg -> ACCEPTED
    g_acc = evaluate_candidate_geometry(0.35, 0.29, two_theta_deg=150.0, **kw)
    assert g_acc.kinematically_reachable is True
    assert g_acc.surface_accessible is True
    assert g_acc.accepted is True
    assert g_acc.beta_deg == pytest.approx(11.909, abs=0.05)
    assert g_acc.alpha_deg == pytest.approx(150.0 - g_acc.beta_deg, abs=1e-6)
    assert g_acc.min_surface_angle_deg == pytest.approx(11.909, abs=0.05)
    assert g_acc.azimuth_phi_deg == pytest.approx(np.rad2deg(np.arctan2(0.29, 0.35)), abs=1e-6)

    # Grazing-in swap exchanges alpha and beta while preserving L and min_surface_angle
    g_in = evaluate_candidate_geometry(
        0.35, 0.29, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=150.0, grazing_mode="in", preset="TPS_41A"
    )
    assert g_in.accepted is True
    assert g_in.alpha_deg == pytest.approx(g_acc.beta_deg, abs=1e-6)
    assert g_in.beta_deg == pytest.approx(g_acc.alpha_deg, abs=1e-6)
    assert g_in.l_rlu == pytest.approx(g_acc.l_rlu, abs=1e-6)

    # (0.05, 0.00) L-dependence across 150 / 90 / 60 / 50.7 deg
    expected_l_and_beta = [
        (150.0, 0.430, 69.37),
        (90.0, 0.313, 37.30),
        (60.0, 0.219, 19.08),
        (50.7, 0.187, 12.56),
    ]
    for two_theta, exp_l, exp_beta in expected_l_and_beta:
        ev = evaluate_candidate_geometry(0.05, 0.00, two_theta_deg=two_theta, **kw)
        assert ev.accepted is True
        assert ev.l_rlu == pytest.approx(exp_l, abs=0.005)
        assert ev.beta_deg == pytest.approx(exp_beta, abs=0.1)
        assert ev.azimuth_phi_deg == pytest.approx(0.0, abs=1e-6)
        assert ev.k_inv_ang == pytest.approx(847.5 / 1973.269804, rel=1e-9)

    # Kinematically unreachable point outside Ewald sphere
    g_unreach = evaluate_candidate_geometry(0.50, 0.50, two_theta_deg=150.0, **kw)
    assert g_unreach.kinematically_reachable is False
    assert g_unreach.accepted is False
    assert any("kinematically_unreachable" in r for r in g_unreach.rejection_reasons)

    # Below-surface ray inside Ewald sphere
    g_below = evaluate_candidate_geometry(0.20, 0.00, two_theta_deg=60.0, **kw)
    assert g_below.kinematically_reachable is True
    assert g_below.surface_accessible is False
    assert g_below.accepted is False
    assert any("below_surface" in r for r in g_below.rejection_reasons)

    # Beamline hardware 2theta limit check
    g_id32_oob = evaluate_candidate_geometry(
        0.05, 0.00, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=45.0, preset="ESRF_ID32"
    )
    assert g_id32_oob.accepted is False
    assert any("two_theta_out_of_range" in r for r in g_id32_oob.rejection_reasons)


# ---------------------------------------------------------------------------
# 3. TPS 41A vs Diamond I21 azimuthal phi warnings
# ---------------------------------------------------------------------------


def test_tps41a_off_axis_phi_warning_vs_diamond_i21():
    ev_tps = evaluate_candidate_geometry(
        0.35, 0.29, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=150.0, preset="TPS_41A"
    )
    assert ev_tps.accepted is True
    assert len(ev_tps.warnings) >= 1
    assert any("off_axis_azimuth" in w for w in ev_tps.warnings)

    ev_i21 = evaluate_candidate_geometry(
        0.35, 0.29, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=150.0, preset="DIAMOND_I21"
    )
    assert ev_i21.accepted is True
    assert ev_i21.warnings == ()

    ev_id32 = evaluate_candidate_geometry(
        0.35, 0.29, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=149.5, preset="ESRF_ID32"
    )
    assert ev_id32.accepted is True
    assert ev_id32.warnings == ()

    # Standard 0 deg and 45 deg single points should NOT warn individually on TPS 41A
    ev_0 = evaluate_candidate_geometry(
        0.20, 0.00, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=150.0, preset="TPS_41A"
    )
    ev_45 = evaluate_candidate_geometry(
        0.20, 0.20, a_ang=3.86, c_ang=3.27, incident_ev=847.5, two_theta_deg=150.0, preset="TPS_41A"
    )
    assert ev_0.warnings == ()
    assert ev_45.warnings == ()

    # Scheduling BOTH 0 deg and 45 deg on TPS 41A should trigger a schedule-level mixed-azimuth warning,
    # whereas Diamond I21 should not warn.
    mixed_items = [
        FastScanItem("H0", 0.20, 0.00, two_theta_deg=150.0, exposure_min=20.0),
        FastScanItem("HH", 0.20, 0.20, two_theta_deg=150.0, exposure_min=20.0),
    ]
    res_tps = build_fast_schedule(
        mixed_items, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=4.0
    )
    assert any("multiple_azimuths_without_in_vacuum_phi" in w for w in res_tps.warnings)

    res_i21 = build_fast_schedule(
        mixed_items, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="DIAMOND_I21", budget_hours=4.0
    )
    assert res_i21.warnings == ()


# ---------------------------------------------------------------------------
# 4. Zero spectrometer arm ping-pong & monotonic inner motor ordering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("two_theta_order", ["descending", "ascending"])
def test_zero_arm_ping_pong_and_monotonic_motor_ordering(two_theta_order):
    # Deliberately interleaved 2theta and polarization input order
    items = [
        FastScanItem("Q150_c", 0.30, 0.00, two_theta_deg=150.0, polarization="sigma", exposure_min=15.0, priority=2.0),
        FastScanItem("Q60_a", 0.05, 0.00, two_theta_deg=60.0, polarization="pi", exposure_min=15.0, priority=2.0),
        FastScanItem("Q150_a", 0.05, 0.00, two_theta_deg=150.0, polarization="pi", exposure_min=15.0, priority=2.0),
        FastScanItem("Q90_b", 0.05, 0.00, two_theta_deg=90.0, polarization="sigma", exposure_min=15.0, priority=2.0),
        FastScanItem("Q50_a", 0.05, 0.00, two_theta_deg=50.7, polarization="pi", exposure_min=15.0, priority=2.0),
        FastScanItem("Q150_b", 0.20, 0.00, two_theta_deg=150.0, polarization="pi", exposure_min=15.0, priority=2.0),
        FastScanItem("Q90_a", 0.10, 0.00, two_theta_deg=90.0, polarization="pi", exposure_min=15.0, priority=2.0),
        FastScanItem("Q150_d", 0.10, 0.00, two_theta_deg=150.0, polarization="sigma", exposure_min=15.0, priority=2.0),
        FastScanItem("Q150_rej", 0.34, 0.33, two_theta_deg=150.0, polarization="pi", exposure_min=15.0, priority=5.0),
    ]

    result = build_fast_schedule(
        items,
        a_ang=3.86,
        c_ang=3.27,
        incident_ev=847.5,
        preset="TPS_41A",
        budget_hours=12.0,
        two_theta_order=two_theta_order,
    )

    assert len(result.scheduled) == 8
    assert [r.scan_id for r in result.rejected] == ["Q150_rej"]

    # Zero arm ping-pong: number of 2theta transitions == n_unique_two_theta - 1
    tt_list = [s.two_theta_deg for s in result.scheduled]
    n_unique_tt = len(set(tt_list))
    n_transitions = sum(1 for a, b in zip(tt_list, tt_list[1:]) if not np.isclose(a, b))
    assert n_unique_tt == 4
    assert n_transitions == n_unique_tt - 1
    assert result.time_breakdown.n_arm_moves == n_unique_tt - 1
    assert result.time_breakdown.n_two_theta_groups == n_unique_tt

    if two_theta_order == "descending":
        assert all(a >= b - 1e-9 for a, b in zip(tt_list, tt_list[1:]))
    else:
        assert all(a <= b + 1e-9 for a, b in zip(tt_list, tt_list[1:]))

    # Within each 2theta group, polarizations are contiguous and (azimuth_phi, alpha) is monotonic
    by_tt: dict[float, list] = defaultdict(list)
    for step in result.scheduled:
        by_tt[step.two_theta_deg].append(step)

    for grp in by_tt.values():
        seen_pols: set[str] = set()
        prev_pol = None
        for step in grp:
            if step.polarization != prev_pol:
                assert step.polarization not in seen_pols, "Polarization ping-pong inside a 2theta group!"
                seen_pols.add(step.polarization)
                prev_pol = step.polarization

        by_pol: dict[str, list] = defaultdict(list)
        for step in grp:
            by_pol[step.polarization].append(step)
        for psteps in by_pol.values():
            keys = [(round(s.azimuth_phi_deg, 6), s.alpha_deg) for s in psteps]
            assert keys == sorted(keys), "Motor angles (phi, alpha) not monotonic within (2theta, pol) block!"

    # Unbatched input order had 7 arm moves vs 3 batched -> 4 arm recalibrations saved!
    assert result.baseline_comparison.unbatched_selected_arm_moves == 7
    assert result.baseline_comparison.arm_recalibrations_avoided == 4
    assert result.baseline_comparison.hours_saved > 1.0


# ---------------------------------------------------------------------------
# 5. Realistic time budget enforcement & exact overhead accounting
# ---------------------------------------------------------------------------


def test_time_budget_enforcement_and_exact_overhead_accounting():
    # Exact hand-checked arithmetic on TPS_41A:
    # per_theta_align_min=15, arm_move_and_recal_min=25, pol_switch_min=5
    exact_items = [
        FastScanItem("S1", 0.10, 0.00, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, required=True),
        # Same (H, K, 2theta) as S1, different polarization -> 0 extra theta align, +5 pol switch!
        FastScanItem("S2", 0.10, 0.00, two_theta_deg=150.0, polarization="sigma", exposure_min=20.0, required=True),
        # Different 2theta (90 deg), keeps sigma -> +25 arm move, +15 theta align, 0 extra pol switch!
        FastScanItem("S3", 0.05, 0.00, two_theta_deg=90.0, polarization="sigma", exposure_min=30.0, required=True),
    ]
    res = build_fast_schedule(
        exact_items,
        a_ang=3.86,
        c_ang=3.27,
        incident_ev=847.5,
        preset="TPS_41A",
        budget_hours=4.0,
        initial_setup_min=45.0,
        baseline_uniform_count=12,
    )
    tb = res.time_breakdown
    assert tb.initial_setup_min == pytest.approx(45.0)
    assert tb.exposure_min == pytest.approx(70.0)
    assert tb.n_theta_aligns == 2  # S1+S2 share (0.10, 0.00, 150.0), S3 is (0.05, 0.00, 90.0)
    assert tb.theta_align_min == pytest.approx(30.0)
    assert tb.n_arm_moves == 1  # 150 -> 90
    assert tb.arm_move_min == pytest.approx(25.0)
    assert tb.n_pol_switches == 1  # pi -> sigma (90 deg stays sigma!)
    assert tb.pol_switch_min == pytest.approx(5.0)
    assert tb.total_min == pytest.approx(45.0 + 70.0 + 30.0 + 25.0 + 5.0)  # 175.0 min
    assert tb.total_hours == pytest.approx(175.0 / 60.0)
    assert res.scheduled[-1].cumulative_min == pytest.approx(175.0)
    assert res.baseline_comparison.baseline_mode == "uniform_count"
    assert res.baseline_comparison.baseline_scan_count == 12
    assert res.baseline_comparison.baseline_arm_moves == 0
    assert res.baseline_comparison.baseline_total_min == pytest.approx(505.0)
    assert res.baseline_comparison.reordering_hours_saved == pytest.approx(0.0)
    assert res.baseline_comparison.hours_saved == pytest.approx(0.0)
    assert res.baseline_comparison.scope_reduction_hours_freed == pytest.approx(330.0 / 60.0)
    assert res.baseline_comparison.realignments_avoided == 0

    # Strict budget cap: 8 candidates each taking 20 + 15 = 35 min at 150 deg; budget = 2.0 h = 120 min
    # Fits at most 3 scans (3 * 35 = 105 min <= 120 min; 4th scan would be 140 min > 120 min).
    many = [
        FastScanItem(f"P{i}", 0.05 + 0.04 * i, 0.0, two_theta_deg=150.0, exposure_min=20.0, priority=float(10 - i))
        for i in range(8)
    ]
    tight = build_fast_schedule(
        many,
        a_ang=3.86,
        c_ang=3.27,
        incident_ev=847.5,
        preset="TPS_41A",
        budget_hours=2.0,
    )
    assert len(tight.scheduled) == 3
    assert len(tight.deferred) == 5
    assert tight.time_breakdown.total_min == pytest.approx(105.0)
    assert tight.time_breakdown.total_hours <= 2.0 + 1e-12
    assert {s.scan_id for s in tight.scheduled} == {"P0", "P1", "P2"}

    # Required scans exceeding budget must raise ValueError
    with pytest.raises(ValueError, match="Insufficient budget"):
        build_fast_schedule(
            exact_items,
            a_ang=3.86,
            c_ang=3.27,
            incident_ev=847.5,
            preset="TPS_41A",
            budget_hours=1.5,
            initial_setup_min=45.0,
        )


# ---------------------------------------------------------------------------
# 6. CLI hook (add_fast_plan_parser & run_fast_plan)
# ---------------------------------------------------------------------------


def test_fast_plan_cli_hook_outputs(tmp_path):
    cand_csv = tmp_path / "candidates.csv"
    cand_csv.write_text(
        "scan_id,H,K,two_theta_deg,polarization,exposure_min,info_gain,required\n"
        "A1,0.05,0.00,150.0,pi,20,3.0,true\n"
        "A2,0.05,0.00,90.0,pi,20,2.5,false\n"
        "A3,0.35,0.29,150.0,pi,20,2.0,false\n"
        "A4,0.34,0.33,150.0,pi,20,4.0,false\n"
        "A5,0.05,0.00,60.0,pi,20,1.5,false\n",
        encoding="utf-8",
    )

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    add_fast_plan_parser(sub)

    out_dir = tmp_path / "fast_plan_out"
    args = parser.parse_args(
        [
            "fast-plan",
            str(cand_csv),
            "--out",
            str(out_dir),
            "--beamline",
            "TPS_41A",
            "--a-ang",
            "3.86",
            "--c-ang",
            "3.27",
            "--incident-ev",
            "847.5",
            "--budget-hours",
            "5.0",
            "--baseline-uniform-count",
            "14",
        ]
    )
    assert run_fast_plan(args) == 0

    sched_rows = _read_csv(out_dir / "schedule.csv")
    rej_rows = _read_csv(out_dir / "rejected.csv")
    summary = json.loads((out_dir / "schedule_summary.json").read_text(encoding="utf-8"))

    assert len(sched_rows) == 4
    assert [r["scan_id"] for r in rej_rows] == ["A4"]
    assert "grazing_angle_below_min" in rej_rows[0]["rejection_reason"]
    assert summary["beamline"]["name"] == "TPS_41A"
    assert summary["counts"] == {"scheduled": 4, "rejected": 1, "deferred": 0}
    assert summary["time_breakdown"]["total_hours"] <= 5.0
    assert summary["time_breakdown"]["n_arm_moves"] == 2
    assert summary["baseline_comparison"]["hours_saved"] == pytest.approx(25.0 / 60.0, abs=1e-4)
    assert summary["baseline_comparison"]["reordering_hours_saved"] == pytest.approx(25.0 / 60.0, abs=1e-4)
    assert summary["baseline_comparison"]["scope_reduction_hours_freed"] == pytest.approx(5.0, abs=1e-4)
    assert summary["baseline_comparison"]["no_scans_scheduled"] is False
    assert "momentum_azimuth_deg" in sched_rows[0]
    assert "internal_geometry_phi_deg" in sched_rows[0]
    assert any("off_axis_azimuth" in w for w in summary["warnings"])

    # Guard against overwriting an existing output directory
    with pytest.raises(ValueError, match="fresh"):
        run_fast_plan(args)


# ---------------------------------------------------------------------------
# 6b. Adversarial regression tests: B11, B12, I6, I7
# ---------------------------------------------------------------------------


def test_b11_grazing_mode_and_motor_angle_alignment_cost(tmp_path):
    """B11: Changing grazing_mode or actual motor angles MUST always charge per_theta_align_min."""
    items = [
        FastScanItem(
            "A", 0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, grazing_mode="in", required=True
        ),
        FastScanItem(
            "B", 0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, grazing_mode="out", required=True
        ),
    ]

    # Exact B11 counterexample: A=(0.2,0,in) alpha~51.9 deg, B=(0.2,0,out) alpha~98.1 deg (46.2 deg motor move).
    # Total required = (20+15) + (20+15) = 70 min > 60 min -> MUST reject under budget=1.0 h.
    with pytest.raises(ValueError, match="Insufficient budget"):
        build_fast_schedule(
            items, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=1.0
        )

    # Under budget=1.2 h (72 min), MUST succeed with total_hours = 70/60 and alignment_min = 30.0.
    res = build_fast_schedule(
        items, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=1.2
    )
    assert len(res.scheduled) == 2
    assert res.time_breakdown.exposure_min == pytest.approx(40.0)
    assert res.time_breakdown.theta_align_min == pytest.approx(30.0)
    assert res.time_breakdown.n_theta_aligns == 2
    assert res.time_breakdown.total_min == pytest.approx(70.0)
    assert res.time_breakdown.total_hours == pytest.approx(70.0 / 60.0)
    assert all(step.theta_align_min == pytest.approx(15.0) for step in res.scheduled)
    assert abs(res.scheduled[1].alpha_deg - res.scheduled[0].alpha_deg) == pytest.approx(46.2, abs=0.2)

    # Also verify via CLI (run_fast_plan): rejects at 1.0 h, succeeds at 1.2 h.
    b11_csv = tmp_path / "b11.csv"
    b11_csv.write_text(
        "scan_id,H,K,two_theta_deg,polarization,exposure_min,grazing_mode,required\n"
        "A,0.2,0.0,150.0,pi,20,in,true\n"
        "B,0.2,0.0,150.0,pi,20,out,true\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    add_fast_plan_parser(sub)

    args_1h = parser.parse_args(
        ["fast-plan", str(b11_csv), "--out", str(tmp_path / "out_1h"), "--beamline", "TPS_41A", "--budget-hours", "1.0"]
    )
    with pytest.raises(ValueError, match="Insufficient budget"):
        run_fast_plan(args_1h)

    args_12h = parser.parse_args(
        ["fast-plan", str(b11_csv), "--out", str(tmp_path / "out_12h"), "--beamline", "TPS_41A", "--budget-hours", "1.2"]
    )
    assert run_fast_plan(args_12h) == 0
    summary = json.loads((tmp_path / "out_12h" / "schedule_summary.json").read_text(encoding="utf-8"))
    assert summary["time_breakdown"]["theta_align_min"] == pytest.approx(30.0)
    assert summary["time_breakdown"]["total_hours"] == pytest.approx(70.0 / 60.0, abs=1e-4)

    # Opposite azimuth (-0.2, 0) vs (+0.2, 0) shares alpha/beta but rotates phi by 180 deg -> MUST charge 30 min align.
    opp_phi = [
        FastScanItem("P_pos", 0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, grazing_mode="out", required=True),
        FastScanItem("P_neg", -0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, grazing_mode="out", required=True),
    ]
    res_opp = build_fast_schedule(
        opp_phi, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=1.5
    )
    assert res_opp.time_breakdown.theta_align_min == pytest.approx(30.0)
    assert res_opp.time_breakdown.n_theta_aligns == 2

    # Contrast: changing ONLY polarization at exact same (2theta, grazing_mode, alpha, beta, phi) avoids re-alignment.
    same_motor = [
        FastScanItem("M_pi", 0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, grazing_mode="out", required=True),
        FastScanItem("M_sig", 0.2, 0.0, two_theta_deg=150.0, polarization="sigma", exposure_min=20.0, grazing_mode="out", required=True),
    ]
    res_same = build_fast_schedule(
        same_motor, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=1.0
    )
    assert res_same.time_breakdown.theta_align_min == pytest.approx(15.0)
    assert res_same.time_breakdown.n_theta_aligns == 1
    assert res_same.time_breakdown.pol_switch_min == pytest.approx(5.0)
    assert res_same.time_breakdown.total_min == pytest.approx(60.0)


def test_b12_honest_time_savings_decomposition(tmp_path):
    """B12: Never conflate deferred/unmeasured points or zero-scan runs with scheduling hours_saved."""
    same_setting_8 = [
        FastScanItem(f"P{i}", 0.05 + 0.04 * i, 0.0, two_theta_deg=150.0, exposure_min=20.0, priority=float(10 - i))
        for i in range(8)
    ]

    # Case 1: 8 same-setting points at budget=2.0 h -> 3 scheduled (105 min), 5 deferred.
    # Input order and batched order have identical 105 min cost -> reordering_hours_saved == hours_saved == 0.0!
    res_2h = build_fast_schedule(
        same_setting_8, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=2.0
    )
    bc_2h = res_2h.baseline_comparison
    assert len(res_2h.scheduled) == 3
    assert len(res_2h.deferred) == 5
    assert bc_2h.no_scans_scheduled is False
    assert bc_2h.reordering_hours_saved == pytest.approx(0.0)
    assert bc_2h.hours_saved == pytest.approx(0.0)
    assert bc_2h.realignments_avoided == 0
    assert bc_2h.scope_reduction_hours_freed == pytest.approx(175.0 / 60.0)
    assert bc_2h.baseline_hours == pytest.approx(280.0 / 60.0)
    assert bc_2h.baseline_description

    # Case 2: 8 same-setting points at budget=0.5 h -> 0 scheduled, 8 deferred.
    # Doing nothing MUST report 0.0 for reordering_hours_saved, hours_saved, AND scope_reduction_hours_freed!
    res_05h = build_fast_schedule(
        same_setting_8, a_ang=3.86, c_ang=3.27, incident_ev=847.5, preset="TPS_41A", budget_hours=0.5
    )
    bc_05h = res_05h.baseline_comparison
    assert len(res_05h.scheduled) == 0
    assert len(res_05h.deferred) == 8
    assert bc_05h.no_scans_scheduled is True
    assert bc_05h.reordering_hours_saved == pytest.approx(0.0)
    assert bc_05h.hours_saved == pytest.approx(0.0)
    assert bc_05h.scope_reduction_hours_freed == pytest.approx(0.0)
    assert bc_05h.realignments_avoided == 0

    # Even with baseline_uniform_count set, 0 scheduled scans MUST still report 0.0 scope_reduction_hours_freed.
    res_05h_unif = build_fast_schedule(
        same_setting_8,
        a_ang=3.86,
        c_ang=3.27,
        incident_ev=847.5,
        preset="TPS_41A",
        budget_hours=0.5,
        baseline_uniform_count=10,
    )
    assert res_05h_unif.baseline_comparison.no_scans_scheduled is True
    assert res_05h_unif.baseline_comparison.hours_saved == pytest.approx(0.0)
    assert res_05h_unif.baseline_comparison.scope_reduction_hours_freed == pytest.approx(0.0)

    # Case 3: 150->90->150->90 input with baseline_uniform_count=1.
    # Single-point uniform baseline MUST be 35.0 min (0 arm moves, NOT 110.0 min!).
    alternating = [
        FastScanItem("T1", 0.05, 0.0, two_theta_deg=150.0, exposure_min=20.0),
        FastScanItem("T2", 0.05, 0.0, two_theta_deg=90.0, exposure_min=20.0),
        FastScanItem("T3", 0.10, 0.0, two_theta_deg=150.0, exposure_min=20.0),
        FastScanItem("T4", 0.10, 0.0, two_theta_deg=90.0, exposure_min=20.0),
    ]
    res_alt = build_fast_schedule(
        alternating,
        a_ang=3.86,
        c_ang=3.27,
        incident_ev=847.5,
        preset="TPS_41A",
        budget_hours=5.0,
        baseline_uniform_count=1,
    )
    bc_alt = res_alt.baseline_comparison
    assert bc_alt.baseline_total_min == pytest.approx(35.0)
    assert bc_alt.baseline_hours == pytest.approx(35.0 / 60.0)
    assert bc_alt.baseline_arm_moves == 0
    assert bc_alt.unbatched_selected_arm_moves == 3
    assert res_alt.time_breakdown.n_arm_moves == 1
    assert bc_alt.reordering_hours_saved == pytest.approx(50.0 / 60.0)
    assert bc_alt.hours_saved == pytest.approx(50.0 / 60.0)
    assert bc_alt.scope_reduction_hours_freed == pytest.approx(0.0)

    # Verify JSON summary exposes all three decomposed metrics cleanly.
    b12_csv = tmp_path / "b12.csv"
    b12_csv.write_text(
        "scan_id,H,K,two_theta_deg,exposure_min,priority\n"
        + "\n".join(f"P{i},{0.05 + 0.04 * i:.2f},0.0,150.0,20.0,{10 - i}" for i in range(8))
        + "\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    add_fast_plan_parser(sub)
    out_05 = tmp_path / "b12_05h"
    args_05 = parser.parse_args(
        ["fast-plan", str(b12_csv), "--out", str(out_05), "--beamline", "TPS_41A", "--budget-hours", "0.5"]
    )
    assert run_fast_plan(args_05) == 0
    summary_05 = json.loads((out_05 / "schedule_summary.json").read_text(encoding="utf-8"))
    bc_json = summary_05["baseline_comparison"]
    assert bc_json["no_scans_scheduled"] is True
    assert bc_json["reordering_hours_saved"] == pytest.approx(0.0)
    assert bc_json["hours_saved"] == pytest.approx(0.0)
    assert bc_json["scope_reduction_hours_freed"] == pytest.approx(0.0)
    assert "baseline_description" in bc_json and "baseline_hours" in bc_json


def test_i6_azimuth_conventions_and_optimal_intra_block_sweep(tmp_path):
    """I6: Export explicit momentum & RIXSGeometry azimuths, and optimize block sweep direction."""
    a_ang, c_ang, incident_ev = 3.86, 3.27, 847.5
    recip = np.diag([2.0 * np.pi / a_ang, 2.0 * np.pi / a_ang, 2.0 * np.pi / c_ang])
    inv_recip = np.linalg.inv(recip)

    # 1. Round-trip into RIXSGeometry using internal_geometry_phi_deg MUST preserve (+H, +K) sign!
    test_cases = [
        (0.20, 0.00, "out", 0.0, 180.0),
        (0.20, 0.00, "in", 0.0, 0.0),
        (-0.20, 0.00, "out", 180.0, 0.0),
        (0.35, 0.29, "out", float(np.rad2deg(np.arctan2(0.29, 0.35))), (float(np.rad2deg(np.arctan2(0.29, 0.35))) + 180.0) % 360.0),
        (0.00, 0.00, "out", 0.0, 180.0),
    ]
    for h, k, gm, exp_mom_az, exp_geom_phi in test_cases:
        ev = evaluate_candidate_geometry(
            h, k, a_ang=a_ang, c_ang=c_ang, incident_ev=incident_ev, two_theta_deg=150.0, grazing_mode=gm, preset="TPS_41A"
        )
        assert ev.accepted is True
        assert ev.momentum_azimuth_deg == pytest.approx(exp_mom_az, abs=1e-6)
        assert ev.internal_geometry_phi_deg == pytest.approx(exp_geom_phi, abs=1e-6)
        g_rt = RIXSGeometry(
            omega_in_ev=incident_ev,
            two_theta_deg=ev.two_theta_deg,
            theta_deg=ev.alpha_deg,
            phi_deg=ev.internal_geometry_phi_deg,
        )
        hkl_rt = g_rt.q_cart @ inv_recip
        assert hkl_rt[0] == pytest.approx(h, abs=1e-6)
        assert hkl_rt[1] == pytest.approx(k, abs=1e-6)
        assert abs(hkl_rt[2]) == pytest.approx(ev.l_rlu, abs=1e-6)

    # 2. Exact I6 counterexample: [(0.2, 0, pi), (0.1, 0, pi), (0.1, 0, sigma)] (all required).
    # Optimal descending pi sweep: (0.2, pi) -> (0.1, pi) -> (0.1, sigma) = 35 + 35 + 25 = 95 min (<= 100 min budget)!
    i6_items = [
        FastScanItem("Q02_pi", 0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, required=True),
        FastScanItem("Q01_pi", 0.1, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, required=True),
        FastScanItem("Q01_sig", 0.1, 0.0, two_theta_deg=150.0, polarization="sigma", exposure_min=20.0, required=True),
    ]
    res = build_fast_schedule(
        i6_items,
        a_ang=a_ang,
        c_ang=c_ang,
        incident_ev=incident_ev,
        preset="TPS_41A",
        budget_hours=100.0 / 60.0,
    )
    assert len(res.scheduled) == 3
    assert res.time_breakdown.total_min == pytest.approx(95.0)
    assert res.time_breakdown.theta_align_min == pytest.approx(30.0)
    assert res.time_breakdown.n_theta_aligns == 2
    assert res.time_breakdown.pol_switch_min == pytest.approx(5.0)
    assert [s.scan_id for s in res.scheduled] == ["Q02_pi", "Q01_pi", "Q01_sig"]
    assert res.scheduled[2].theta_align_min == pytest.approx(0.0)
    assert res.scheduled[2].pol_switch_min == pytest.approx(5.0)

    # Verify schedule.csv exports both momentum_azimuth_deg and internal_geometry_phi_deg and round-trips cleanly.
    i6_csv = tmp_path / "i6.csv"
    i6_csv.write_text(
        "scan_id,H,K,two_theta_deg,polarization,exposure_min,required\n"
        "Q02_pi,0.2,0.0,150.0,pi,20,true\n"
        "Q01_pi,0.1,0.0,150.0,pi,20,true\n"
        "Q01_sig,0.1,0.0,150.0,sigma,20,true\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    add_fast_plan_parser(sub)
    out_i6 = tmp_path / "out_i6"
    args_i6 = parser.parse_args(
        [
            "fast-plan",
            str(i6_csv),
            "--out",
            str(out_i6),
            "--beamline",
            "TPS_41A",
            "--budget-hours",
            str(100.0 / 60.0),
        ]
    )
    assert run_fast_plan(args_i6) == 0
    rows = _read_csv(out_i6 / "schedule.csv")
    assert len(rows) == 3
    for row in rows:
        g_csv = RIXSGeometry(
            omega_in_ev=incident_ev,
            two_theta_deg=float(row["two_theta_deg"]),
            theta_deg=float(row["alpha_deg"]),
            phi_deg=float(row["internal_geometry_phi_deg"]),
        )
        hkl_csv = g_csv.q_cart @ inv_recip
        assert hkl_csv[0] == pytest.approx(float(row["H"]), abs=1e-4)
        assert hkl_csv[1] == pytest.approx(float(row["K"]), abs=1e-4)
        assert float(row["momentum_azimuth_deg"]) == pytest.approx(0.0, abs=1e-4)
        assert float(row["internal_geometry_phi_deg"]) == pytest.approx(180.0, abs=1e-4)

    # 3. Serpentine sweep across two full polarization blocks saves 15 min alignment.
    serpentine = [
        FastScanItem("S01_pi", 0.1, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, required=True),
        FastScanItem("S02_pi", 0.2, 0.0, two_theta_deg=150.0, polarization="pi", exposure_min=20.0, required=True),
        FastScanItem("S01_sig", 0.1, 0.0, two_theta_deg=150.0, polarization="sigma", exposure_min=20.0, required=True),
        FastScanItem("S02_sig", 0.2, 0.0, two_theta_deg=150.0, polarization="sigma", exposure_min=20.0, required=True),
    ]
    res_serp = build_fast_schedule(
        serpentine, a_ang=a_ang, c_ang=c_ang, incident_ev=incident_ev, preset="TPS_41A", budget_hours=2.5
    )
    assert res_serp.time_breakdown.n_theta_aligns == 3
    assert res_serp.time_breakdown.total_min == pytest.approx(130.0)


def test_i7_audit_recommendations_csv_interop(tmp_path):
    """I7: Direct interoperability with audit's recommendations.csv (missing scan_id / exposure_min)."""
    # 1. Minimal audit-style recommendations.csv with uppercase H, K and no scan_id / exposure_min / polarization.
    rec_min = tmp_path / "recommendations_min.csv"
    rec_min.write_text(
        "H,K,two_theta_deg,separation_mev,score_mev_per_cost\n"
        "0.05,0.00,150.0,18.0,18.0\n"
        "0.20,0.00,150.0,12.0,12.0\n"
        "0.05,0.00,90.0,22.0,14.5\n"
        "0.34,0.33,150.0,25.0,25.0\n",
        encoding="utf-8",
    )
    cands = load_fast_scan_candidates(rec_min)
    assert [c.scan_id for c in cands] == ["cand_01", "cand_02", "cand_03", "cand_04"]
    assert all(c.exposure_min == pytest.approx(20.0) for c in cands)
    assert all(c.polarization == "pi" for c in cands)
    assert all(c.grazing_mode == "out" for c in cands)
    assert [c.info_gain for c in cands] == pytest.approx([18.0, 12.0, 14.5, 25.0])
    assert [c.priority for c in cands] == pytest.approx([18.0, 12.0, 14.5, 25.0])

    # Run end-to-end via fast-plan CLI.
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    add_fast_plan_parser(sub)
    out_min = tmp_path / "out_rec_min"
    args_min = parser.parse_args(
        ["fast-plan", str(rec_min), "--out", str(out_min), "--beamline", "TPS_41A", "--budget-hours", "3.0"]
    )
    assert run_fast_plan(args_min) == 0
    sched_rows = _read_csv(out_min / "schedule.csv")
    rej_rows = _read_csv(out_min / "rejected.csv")
    assert len(sched_rows) == 3
    assert [r["scan_id"] for r in rej_rows] == ["cand_04"]  # 6.6 deg grazing rejected cleanly

    # 2. Full 17-column audit_cli.py recommendations.csv schema (lowercase h, k + rationale).
    rec_full = tmp_path / "recommendations.csv"
    rec_full.write_text(
        "rank,h,k,l_rlu,two_theta_deg,alpha_deg,grazing_out_deg,grazing_in_deg,phi_deg,"
        "pred_a_mev,pred_b_mev,separation_mev,cost,score_mev_per_cost,label_a,label_b,rationale\n"
        "1,0.05,0.00,0.430,150.0,80.63,69.37,80.63,0.0,112.0,96.0,16.0,1.0,16.0,J2_neg,J2_zero,zone-center check\n"
        "2,0.25,0.00,0.382,150.0,104.3,45.7,104.3,0.0,140.0,118.0,22.0,1.0,22.0,J2_neg,J2_zero,zone-boundary check\n"
        "3,0.05,0.00,0.313,90.0,52.7,37.3,52.7,0.0,108.0,98.0,10.0,1.5,6.67,J2_neg,J2_zero,L-dependence\n",
        encoding="utf-8",
    )
    out_full = tmp_path / "out_rec_full"
    # Tight budget (1.3 h = 78 min): fits the two highest-scoring 150-deg scans (2*35=70 min), defers 90-deg scan!
    args_full = parser.parse_args(
        [
            "fast-plan",
            str(rec_full),
            "--out",
            str(out_full),
            "--beamline",
            "TPS_41A",
            "--budget-hours",
            "1.3",
            "--grazing-mode",
            "in",
        ]
    )
    assert run_fast_plan(args_full) == 0
    full_rows = _read_csv(out_full / "schedule.csv")
    full_summary = json.loads((out_full / "schedule_summary.json").read_text(encoding="utf-8"))
    assert {r["scan_id"] for r in full_rows} == {"cand_01", "cand_02"}
    assert all(r["grazing_mode"] == "in" for r in full_rows)  # CLI --grazing-mode respected!
    assert full_summary["counts"] == {"scheduled": 2, "rejected": 0, "deferred": 1}

    # 3. Fallback to separation_mev when score_mev_per_cost is absent.
    rec_sep = tmp_path / "recommendations_sep.csv"
    rec_sep.write_text(
        "h,k,two_theta_deg,separation_mev\n"
        "0.10,0.00,150.0,9.5\n"
        "0.20,0.00,150.0,19.5\n",
        encoding="utf-8",
    )
    sep_cands = load_fast_scan_candidates(rec_sep)
    assert [c.scan_id for c in sep_cands] == ["cand_01", "cand_02"]
    assert [c.score for c in sep_cands] == pytest.approx([9.5, 19.5])


# ---------------------------------------------------------------------------
# 7. Offline rehearsal demo CSV fixtures
# ---------------------------------------------------------------------------


def test_xas_demo_csv_fixture():
    path = EXAMPLES_DIR / "rixs_xas_demo.csv"
    assert path.is_file()
    rows = _read_csv(path)
    assert len(rows) > 0
    required_cols = {"spot_id", "x_mm", "y_mm", "energy_ev", "intensity", "i0"}
    assert required_cols <= set(rows[0].keys())

    by_spot: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        vals = [float(row[c]) for c in ("x_mm", "y_mm", "energy_ev", "intensity", "i0")]
        assert np.isfinite(vals).all()
        assert vals[3] > 0.0 and vals[4] > 0.0
        by_spot[row["spot_id"]][0].append(vals[2])
        by_spot[row["spot_id"]][1].append(vals[3])

    assert len(by_spot) == 4
    good_spots = []
    under_reduced = []
    bad_saturated = []
    for sid, (ev_list, inten_list) in by_spot.items():
        ev = np.asarray(ev_list)
        inten = np.asarray(inten_list)
        assert np.all(np.diff(ev) > 0)
        peak_ev = float(ev[int(np.argmax(inten))])
        i_main = float(np.interp(847.5, ev, inten))
        i_shoulder = float(np.interp(849.3, ev, inten))
        flat_top = int(np.sum(np.isclose(inten, inten.max(), atol=1e-4)))
        if flat_top >= 10 or inten.max() < 0.5:
            bad_saturated.append(sid)
        elif i_shoulder / i_main > 0.60:
            under_reduced.append(sid)
        elif abs(peak_ev - 847.5) <= 0.25 and i_shoulder / i_main < 0.40:
            good_spots.append(sid)

    assert len(good_spots) == 2
    assert len(under_reduced) == 1
    assert len(bad_saturated) == 1


def test_emap_demo_csv_fixture():
    path = EXAMPLES_DIR / "rixs_emap_demo.csv"
    assert path.is_file()
    rows = _read_csv(path)
    assert len(rows) > 0
    required_cols = {
        "scan_id",
        "sample",
        "H",
        "K",
        "L",
        "two_theta_deg",
        "temperature_k",
        "resolution_mev",
        "polarization",
        "incident_ev",
        "loss_mev",
        "intensity",
    }
    assert required_cols <= set(rows[0].keys())

    by_ein: dict[float, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        nums = [
            float(row[c])
            for c in ("H", "K", "L", "two_theta_deg", "temperature_k", "resolution_mev", "incident_ev", "loss_mev", "intensity")
        ]
        assert np.isfinite(nums).all()
        assert nums[-1] > 0.0
        by_ein[round(nums[6], 2)][0].append(nums[7])
        by_ein[round(nums[6], 2)][1].append(nums[8])

    expected_energies = [846.5, 847.0, 847.5, 848.0, 848.5]
    assert sorted(by_ein.keys()) == expected_energies

    mag_peaks = {}
    mag_heights = {}
    fl_peaks = []
    for ein in expected_energies:
        loss = np.asarray(by_ein[ein][0])
        inten = np.asarray(by_ein[ein][1])
        assert np.all(np.diff(loss) > 0)
        mag_mask = (loss >= 70.0) & (loss <= 190.0)
        fl_mask = (loss >= 260.0) & (loss <= 2600.0)
        mag_peaks[ein] = float(loss[mag_mask][int(np.argmax(inten[mag_mask]))])
        mag_heights[ein] = float(np.max(inten[mag_mask]))
        fl_peaks.append(float(loss[fl_mask][int(np.argmax(inten[fl_mask]))]))

    # Fixed-energy-loss Raman magnetic peak (~110 meV) peaking at 847.5 eV
    for ein, pk in mag_peaks.items():
        assert 95.0 <= pk <= 125.0, f"Magnetic peak at E={ein} drifted to {pk} meV"
    assert max(mag_heights, key=mag_heights.get) == 847.5
    assert mag_heights[847.5] > 1.4 * mag_heights[847.0]
    assert mag_heights[847.5] > 2.5 * mag_heights[846.5]

    # Fluorescence peak shifts linearly with incident energy (slope ~ 1000 meV/eV)
    slope_mev_per_ev = float(np.polyfit(expected_energies, fl_peaks, 1)[0])
    assert slope_mev_per_ev == pytest.approx(1000.0, abs=40.0)


def test_live_frames_demo_csv_fixture():
    path = EXAMPLES_DIR / "rixs_live_frames_demo.csv"
    assert path.is_file()
    rows = _read_csv(path)
    assert len(rows) > 0
    required_cols = {
        "scan_id",
        "frame_id",
        "exposure_s",
        "sample",
        "H",
        "K",
        "L",
        "two_theta_deg",
        "temperature_k",
        "resolution_mev",
        "polarization",
        "loss_mev",
        "counts",
    }
    assert required_cols <= set(rows[0].keys())

    by_frame: dict[int, tuple[list[float], list[int]]] = defaultdict(lambda: ([], []))
    for row in rows:
        fid = int(row["frame_id"])
        exp_s = float(row["exposure_s"])
        loss = float(row["loss_mev"])
        cnt_f = float(row["counts"])
        assert exp_s == pytest.approx(120.0)
        assert np.isfinite([loss, cnt_f]).all()
        assert cnt_f >= 0.0 and cnt_f == np.floor(cnt_f)
        by_frame[fid][0].append(loss)
        by_frame[fid][1].append(int(cnt_f))

    assert sorted(by_frame.keys()) == list(range(1, 9))
    ref_loss = np.asarray(by_frame[1][0], dtype=float)
    assert np.all(np.diff(ref_loss) > 0)
    frame_matrix = []
    for fid in range(1, 9):
        assert np.array_equal(np.asarray(by_frame[fid][0], dtype=float), ref_loss)
        frame_matrix.append(by_frame[fid][1])

    cum_counts = np.cumsum(np.asarray(frame_matrix, dtype=float), axis=0)
    fit = fit_signed_counts(ref_loss, cum_counts, resolution_mev=67.0, temperature_k=30.0)
    assert bool(fit.valid[-1]) is True
    assert float(fit.peak_mev[-1]) == pytest.approx(115.0, abs=6.0)
    assert float(fit.peak_se_mev[-1]) < float(fit.peak_se_mev[0])
    assert 0.4 <= float(fit.reduced_chi2[-1]) <= 2.0
