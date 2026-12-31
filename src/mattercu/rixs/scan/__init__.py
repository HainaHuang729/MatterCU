"""Beamline RIXS scan planning, live triage, physics conclusion auditing, and alignment (PEP 562 lazy)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    "inspect_screen": ("mattercu.rixs.scan.screen_read", "inspect_screen"),
    "advise_screens": ("mattercu.rixs.scan.screen_policy", "advise_screens"),
    "advise_angle": ("mattercu.rixs.scan.angle_guide", "advise_angle"),
    "segment_bands": ("mattercu.rixs.scan.stripe", "segment_bands"),
    "segment_stripe": ("mattercu.rixs.scan.stripe", "segment_stripe"),
    "fit_camera": ("mattercu.rixs.scan.stripe", "fit_camera"),
    "register_views": ("mattercu.rixs.scan.stripe", "register_views"),
    "stripe_correction": ("mattercu.rixs.scan.stripe", "stripe_correction"),
    "subpixel_shift": ("mattercu.rixs.scan.stripe", "subpixel_shift"),
    "RIXSLocator": ("mattercu.rixs.scan.positioning", "Locator"),
    "calibrate_rixs_pivot": ("mattercu.rixs.scan.positioning", "calibrate"),
    "replay_location": ("mattercu.rixs.scan.cli.alignment", "replay_location"),
    "AuditDataset": ("mattercu.rixs.scan.audit", "AuditDataset"),
    "AuditResult": ("mattercu.rixs.scan.audit", "AuditResult"),
    "DiscriminatingPoint": ("mattercu.rixs.scan.audit", "DiscriminatingPoint"),
    "load_audit_spectra": ("mattercu.rixs.scan.audit", "load_audit_spectra"),
    "audit_magnon_dataset": ("mattercu.rixs.scan.audit", "audit_magnon_dataset"),
    "recommend_discriminating_points": ("mattercu.rixs.scan.audit", "recommend_discriminating_points"),
    "render_audit_html": ("mattercu.rixs.scan.audit_report", "render_audit_html"),
    "XASSpotInput": ("mattercu.rixs.scan.live_triage", "XASSpotInput"),
    "XASSpotScore": ("mattercu.rixs.scan.live_triage", "XASSpotScore"),
    "screen_xas_spots": ("mattercu.rixs.scan.live_triage", "screen_xas_spots"),
    "EMapScanInput": ("mattercu.rixs.scan.live_triage", "EMapScanInput"),
    "EMapAnalysis": ("mattercu.rixs.scan.live_triage", "EMapAnalysis"),
    "analyze_incident_energy_map": ("mattercu.rixs.scan.live_triage", "analyze_incident_energy_map"),
    "LiveFrameInput": ("mattercu.rixs.scan.live_triage", "LiveFrameInput"),
    "LiveTriageResult": ("mattercu.rixs.scan.live_triage", "LiveTriageResult"),
    "triage_live_frames": ("mattercu.rixs.scan.live_triage", "triage_live_frames"),
    "render_live_report_html": ("mattercu.rixs.scan.live_report", "render_live_report_html"),
    "BEAMLINE_PRESETS": ("mattercu.rixs.scan.fast_planner", "BEAMLINE_PRESETS"),
    "BeamlinePreset": ("mattercu.rixs.scan.fast_planner", "BeamlinePreset"),
    "get_beamline_preset": ("mattercu.rixs.scan.fast_planner", "get_beamline_preset"),
    "evaluate_candidate_geometry": ("mattercu.rixs.scan.fast_planner", "evaluate_candidate_geometry"),
    "build_fast_schedule": ("mattercu.rixs.scan.fast_planner", "build_fast_schedule"),
    "thermal_factor": ("mattercu.rixs.scan.balance", "thermal_factor"),
    "invert_balanced_line": ("mattercu.rixs.scan.balance", "invert_balanced_line"),
    "SignedCounts": ("mattercu.rixs.scan.signed_counts", "SignedCounts"),
    "fit_signed_counts": ("mattercu.rixs.scan.signed_counts", "fit_signed_counts"),
    "CampaignRule": ("mattercu.rixs.scan.campaign", "CampaignRule"),
    "CampaignAction": ("mattercu.rixs.scan.campaign", "CampaignAction"),
    "next_campaign_action": ("mattercu.rixs.scan.campaign", "next_campaign_action"),
    "after_campaign_pilot": ("mattercu.rixs.scan.campaign", "after_campaign_pilot"),
    "exposure_ticks": ("mattercu.rixs.scan.campaign", "exposure_ticks"),
    "replay_campaign": ("mattercu.rixs.scan.cli.lines", "replay_campaign"),
    "UnpairedFit": ("mattercu.rixs.scan.unpaired", "UnpairedFit"),
    "invert_unpaired_line": ("mattercu.rixs.scan.unpaired", "invert_unpaired_line"),
    "DriftConfig": ("mattercu.rixs.scan.drift", "DriftConfig"),
    "DriftState": ("mattercu.rixs.scan.drift", "DriftState"),
    "DriftDecision": ("mattercu.rixs.scan.drift", "DriftDecision"),
    "monitor_zero": ("mattercu.rixs.scan.drift", "monitor_zero"),
    "PairCalibration": ("mattercu.rixs.scan.joint", "PairCalibration"),
    "JointFit": ("mattercu.rixs.scan.joint", "JointFit"),
    "calibrate_pair": ("mattercu.rixs.scan.joint", "calibrate_pair"),
    "combine_references": ("mattercu.rixs.scan.joint", "combine_references"),
    "fit_joint_pairs": ("mattercu.rixs.scan.joint", "fit_joint_pairs"),
    "pilot_target": ("mattercu.rixs.scan.joint", "pilot_target"),
    "pilot_review": ("mattercu.rixs.scan.joint", "pilot_review"),
    "PairFit": ("mattercu.rixs.scan.counting", "PairFit"),
    "fit_count_pairs": ("mattercu.rixs.scan.counting", "fit_count_pairs"),
    "magnetic_shapes": ("mattercu.rixs.scan.counting", "magnetic_shapes"),
    "ExposureRule": ("mattercu.rixs.scan.adaptive", "ExposureRule"),
    "LineObservation": ("mattercu.rixs.scan.adaptive", "LineObservation"),
    "TimeCosts": ("mattercu.rixs.scan.adaptive", "TimeCosts"),
    "next_line_point": ("mattercu.rixs.scan.adaptive", "next_line_point"),
    "next_look": ("mattercu.rixs.scan.adaptive", "next_look"),
    "stop_mask": ("mattercu.rixs.scan.adaptive", "stop_mask"),
    "ElasticReference": ("mattercu.rixs.scan.calibration", "ElasticReference"),
    "fit_elastic_reference": ("mattercu.rixs.scan.calibration", "fit_elastic_reference"),
    "film_transmission": ("mattercu.rixs.scan.calibration", "film_transmission"),
    "ScanGeometry": ("mattercu.rixs.scan.scan_design", "ScanGeometry"),
    "scan_geometry": ("mattercu.rixs.scan.scan_design", "scan_geometry"),
    "ScanCandidate": ("mattercu.rixs.scan.scan_design", "ScanCandidate"),
    "PlannedScan": ("mattercu.rixs.scan.scan_design", "PlannedScan"),
    "plan_rixs_scans": ("mattercu.rixs.scan.scan_design", "plan_rixs_scans"),
    "predict_scan_values": ("mattercu.rixs.scan.scan_design", "predict_scan_values"),
}

_SUBMODULES = frozenset(
    {
        "adaptive",
        "angle_guide",
        "audit",
        "audit_fit",
        "audit_io",
        "audit_models",
        "audit_report",
        "balance",
        "calibration",
        "campaign",
        "cli",
        "counting",
        "drift",
        "fast_planner",
        "joint",
        "live_emap",
        "live_report",
        "live_triage",
        "live_xas",
        "positioning",
        "reference_series",
        "scan_anchors",
        "scan_design",
        "screen_policy",
        "screen_read",
        "signed_counts",
        "stripe",
        "unpaired",
    }
)

__all__ = list(_LAZY_SYMBOLS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_SYMBOLS:
        mod_path, attr = _LAZY_SYMBOLS[name]
        val = getattr(importlib.import_module(mod_path), attr)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
