"""Beamline-aware fast RIXS scan scheduler and realistic time-budget planner.

Provides verified hardware presets for soft X-ray RIXS beamlines (TPS 41A,
Diamond I21, ESRF ID32), exact coplanar elastic-limit kinematics and grazing
safety filtering (reusing :func:`mattercu.rixs.scan_design.scan_geometry`),
strict spectrometer-arm batching (zero ping-pong), monotonic motor ordering,
and honest time-budget accounting with baseline comparisons.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import hashlib
from itertools import permutations
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mattercu.constants import VALID_DATA_CATEGORIES
from mattercu.contracts.geometry import HBAR_C_EV_ANG, RIXSGeometry
from mattercu.rixs.scan_design import scan_geometry

__all__ = [
    "BEAMLINE_PRESETS",
    "BaselineComparison",
    "BeamlinePreset",
    "DeferredScanItem",
    "FastScanItem",
    "FastScheduleResult",
    "GeometryEvaluation",
    "RejectedScanItem",
    "ScheduledScanStep",
    "TimeBreakdown",
    "add_fast_plan_parser",
    "build_fast_schedule",
    "evaluate_candidate_geometry",
    "get_beamline_preset",
    "load_fast_scan_candidates",
    "run_fast_plan",
]

_POLARIZATION_ALIASES: dict[str, str] = {
    "pi": "pi",
    "lh": "pi",
    "sigma": "sigma",
    "lv": "sigma",
    "cl": "CL",
    "circular_left": "CL",
    "cr": "CR",
    "circular_right": "CR",
}

_POLARIZATION_ORDER: dict[str, int] = {
    "pi": 0,
    "sigma": 1,
    "CL": 2,
    "CR": 3,
}

_PRESET_ALIASES: dict[str, str] = {
    "tps_41a": "TPS_41A",
    "tps41a": "TPS_41A",
    "tps-41a": "TPS_41A",
    "41a": "TPS_41A",
    "diamond_i21": "DIAMOND_I21",
    "diamond-i21": "DIAMOND_I21",
    "diamondi21": "DIAMOND_I21",
    "i21": "DIAMOND_I21",
    "esrf_id32": "ESRF_ID32",
    "esrf-id32": "ESRF_ID32",
    "esrfid32": "ESRF_ID32",
    "id32": "ESRF_ID32",
}


def _normalize_polarization(pol: str) -> str:
    raw = str(pol).strip()
    if not raw:
        raise ValueError("Polarization must be a nonempty string.")
    key = raw.lower()
    if key in _POLARIZATION_ALIASES:
        return _POLARIZATION_ALIASES[key]
    raise ValueError(f"Unknown polarization '{pol}'. Expected 'pi', 'sigma', 'CL', or 'CR'.")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y"):
        return True
    if text in ("0", "false", "f", "no", "n", ""):
        return False
    raise ValueError(f"Cannot interpret '{value}' as a boolean.")


def _validate_range(pair: tuple[float, float], name: str, *, lo_bound: float = -360.0, hi_bound: float = 360.0) -> tuple[float, float]:
    if len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple (min, max).")
    lo, hi = float(pair[0]), float(pair[1])
    if not np.isfinite([lo, hi]).all() or lo > hi or lo < lo_bound or hi > hi_bound:
        raise ValueError(f"{name} must contain finite ordered bounds within [{lo_bound}, {hi_bound}].")
    return (lo, hi)


@dataclass(frozen=True)
class BeamlinePreset:
    """Verified hardware geometry and overhead parameters for a soft X-ray RIXS beamline."""

    name: str
    two_theta_range_deg: tuple[float, float]
    default_two_theta_deg: float
    min_grazing_deg: float = 10.0
    resolution_mev: float = 50.0
    arm_move_and_recal_min: float = 20.0
    per_theta_align_min: float = 10.0
    pol_switch_min: float = 4.0
    has_in_vacuum_phi: bool = True
    chi_range_deg: tuple[float, float] | None = None
    phi_range_deg: tuple[float, float] | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Beamline preset name must be a nonempty string.")
        lo, hi = _validate_range(self.two_theta_range_deg, "two_theta_range_deg", lo_bound=0.0, hi_bound=180.0)
        if lo == hi:
            raise ValueError("two_theta_range_deg must have strictly increasing bounds.")
        object.__setattr__(self, "two_theta_range_deg", (lo, hi))
        if not np.isfinite(self.default_two_theta_deg) or not (lo <= self.default_two_theta_deg <= hi):
            raise ValueError(
                f"default_two_theta_deg ({self.default_two_theta_deg}) must lie within two_theta_range_deg [{lo}, {hi}]."
            )
        if not np.isfinite(self.min_grazing_deg) or not (0.0 <= self.min_grazing_deg < 90.0):
            raise ValueError("min_grazing_deg must be finite and in [0, 90).")
        if not np.isfinite(self.resolution_mev) or self.resolution_mev <= 0.0:
            raise ValueError("resolution_mev must be finite and positive.")
        for field_name in ("arm_move_and_recal_min", "per_theta_align_min", "pol_switch_min"):
            val = getattr(self, field_name)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{field_name} must be finite and nonnegative.")
        if self.chi_range_deg is not None:
            object.__setattr__(
                self, "chi_range_deg", _validate_range(self.chi_range_deg, "chi_range_deg", lo_bound=-180.0, hi_bound=180.0)
            )
        if self.phi_range_deg is not None:
            object.__setattr__(
                self, "phi_range_deg", _validate_range(self.phi_range_deg, "phi_range_deg", lo_bound=-360.0, hi_bound=360.0)
            )

    def with_overrides(self, **overrides: Any) -> BeamlinePreset:
        """Return a new :class:`BeamlinePreset` with any supplied non-None fields overridden."""
        clean = {k: v for k, v in overrides.items() if v is not None}
        if not clean:
            return self
        return replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "two_theta_range_deg": list(self.two_theta_range_deg),
            "default_two_theta_deg": float(self.default_two_theta_deg),
            "min_grazing_deg": float(self.min_grazing_deg),
            "resolution_mev": float(self.resolution_mev),
            "arm_move_and_recal_min": float(self.arm_move_and_recal_min),
            "per_theta_align_min": float(self.per_theta_align_min),
            "pol_switch_min": float(self.pol_switch_min),
            "has_in_vacuum_phi": bool(self.has_in_vacuum_phi),
            "chi_range_deg": list(self.chi_range_deg) if self.chi_range_deg is not None else None,
            "phi_range_deg": list(self.phi_range_deg) if self.phi_range_deg is not None else None,
            "notes": self.notes,
        }


BEAMLINE_PRESETS: dict[str, BeamlinePreset] = {
    "TPS_41A": BeamlinePreset(
        name="TPS_41A",
        two_theta_range_deg=(17.0, 163.0),
        default_two_theta_deg=150.0,
        min_grazing_deg=10.0,
        resolution_mev=67.0,
        arm_move_and_recal_min=25.0,
        per_theta_align_min=15.0,
        pol_switch_min=5.0,
        has_in_vacuum_phi=False,
        chi_range_deg=None,
        phi_range_deg=None,
        notes=(
            "No in-vacuum azimuthal phi rotation assumed by default; off-axis azimuths "
            "(phi != 0 or 45 deg) or mixed azimuths require a pre-mounted wedge or confirming sample-holder phi."
        ),
    ),
    "DIAMOND_I21": BeamlinePreset(
        name="DIAMOND_I21",
        two_theta_range_deg=(0.0, 154.0),
        default_two_theta_deg=154.0,
        min_grazing_deg=10.0,
        resolution_mev=46.0,
        arm_move_and_recal_min=20.0,
        per_theta_align_min=10.0,
        pol_switch_min=4.0,
        has_in_vacuum_phi=True,
        chi_range_deg=(-30.0, 45.0),
        phi_range_deg=(-90.0, 90.0),
        notes="In-vacuum chi (-30 to +45 deg) and phi (-90 to +90 deg) rotation available.",
    ),
    "ESRF_ID32": BeamlinePreset(
        name="ESRF_ID32",
        two_theta_range_deg=(50.0, 149.5),
        default_two_theta_deg=149.5,
        min_grazing_deg=10.0,
        resolution_mev=40.0,
        arm_move_and_recal_min=20.0,
        per_theta_align_min=10.0,
        pol_switch_min=4.0,
        has_in_vacuum_phi=True,
        chi_range_deg=None,
        phi_range_deg=None,
        notes="High-resolution soft X-ray spectrometer (2theta 50.0 to 149.5 deg) with in-vacuum phi.",
    ),
}


def get_beamline_preset(
    preset: str | BeamlinePreset = "TPS_41A",
    **overrides: Any,
) -> BeamlinePreset:
    """Resolve a beamline preset by name or instance and apply optional field overrides."""
    if isinstance(preset, BeamlinePreset):
        base = preset
    elif isinstance(preset, str):
        key = preset.strip()
        if key in BEAMLINE_PRESETS:
            base = BEAMLINE_PRESETS[key]
        else:
            canonical = _PRESET_ALIASES.get(key.lower())
            if canonical is None:
                valid = ", ".join(sorted(BEAMLINE_PRESETS))
                raise ValueError(f"Unknown beamline preset '{preset}'. Choose from {valid} or pass a BeamlinePreset.")
            base = BEAMLINE_PRESETS[canonical]
    else:
        raise TypeError("preset must be a preset name string or a BeamlinePreset instance.")
    return base.with_overrides(**overrides)


def _is_standard_mount_azimuth(phi_deg: float, tol_deg: float = 1e-2) -> bool:
    """Return True if azimuth lies along the standard [100] (0 deg) or [110] (45 deg) scattering planes."""
    phi_plane = float(phi_deg) % 180.0
    dist_0 = min(phi_plane, 180.0 - phi_plane)
    dist_45 = abs(phi_plane - 45.0)
    return dist_0 <= tol_deg or dist_45 <= tol_deg


def _azimuth_plane_deg(phi_deg: float) -> float:
    """Canonical scattering-plane azimuth in [0, 180) deg."""
    plane = float(phi_deg) % 180.0
    if abs(plane - 180.0) < 1e-6 or abs(plane) < 1e-6:
        return 0.0
    return round(plane, 2)


def _normalize_azimuth_deg(angle_deg: float) -> float:
    """Normalize an azimuth angle so -0.0 becomes 0.0 and -180.0 becomes 180.0."""
    val = float(angle_deg)
    if abs(val) < 1e-12:
        return 0.0
    if abs(val + 180.0) < 1e-9:
        return 180.0
    return val


@dataclass(frozen=True)
class GeometryEvaluation:
    """Exact elastic-limit kinematics, beamline safety status, and warnings for one candidate Q-point.

    Azimuth conventions:
        - ``momentum_azimuth_deg``: in-plane momentum direction ``atan2(K, H)`` in degrees.
        - ``internal_geometry_phi_deg``: exact ``RIXSGeometry.phi_deg`` returned by
          :func:`mattercu.rixs.scan_design.scan_geometry` so passing
          ``(two_theta_deg, alpha_deg, internal_geometry_phi_deg)`` into :class:`RIXSGeometry`
          reproduces ``(+H, +K)`` without flipping sign under grazing-exit branch exchange.
    """

    h: float
    k: float
    two_theta_deg: float
    incident_ev: float
    grazing_mode: str
    beamline: str
    k_inv_ang: float
    q_total_inv_ang: float
    q_parallel_inv_ang: float
    kinematically_reachable: bool
    surface_accessible: bool
    accepted: bool
    l_rlu: float | None
    alpha_deg: float | None
    beta_deg: float | None
    min_surface_angle_deg: float | None
    momentum_azimuth_deg: float
    internal_geometry_phi_deg: float | None
    rejection_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    geometry: RIXSGeometry | None = None

    @property
    def azimuth_phi_deg(self) -> float:
        """Backward-compatible alias for ``momentum_azimuth_deg`` (``atan2(K, H)``)."""
        return self.momentum_azimuth_deg

    @property
    def rejection_reason(self) -> str:
        return "; ".join(self.rejection_reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "H": float(self.h),
            "K": float(self.k),
            "L": None if self.l_rlu is None else float(self.l_rlu),
            "two_theta_deg": float(self.two_theta_deg),
            "incident_ev": float(self.incident_ev),
            "grazing_mode": self.grazing_mode,
            "beamline": self.beamline,
            "k_inv_ang": float(self.k_inv_ang),
            "q_total_inv_ang": float(self.q_total_inv_ang),
            "q_parallel_inv_ang": float(self.q_parallel_inv_ang),
            "kinematically_reachable": bool(self.kinematically_reachable),
            "surface_accessible": bool(self.surface_accessible),
            "accepted": bool(self.accepted),
            "alpha_deg": None if self.alpha_deg is None else float(self.alpha_deg),
            "beta_deg": None if self.beta_deg is None else float(self.beta_deg),
            "min_surface_angle_deg": (
                None if self.min_surface_angle_deg is None else float(self.min_surface_angle_deg)
            ),
            "momentum_azimuth_deg": float(self.momentum_azimuth_deg),
            "internal_geometry_phi_deg": (
                None if self.internal_geometry_phi_deg is None else float(self.internal_geometry_phi_deg)
            ),
            "azimuth_phi_deg": float(self.momentum_azimuth_deg),
            "rejection_reasons": list(self.rejection_reasons),
            "warnings": list(self.warnings),
        }


def evaluate_candidate_geometry(
    h: float,
    k: float,
    a_ang: float,
    c_ang: float,
    incident_ev: float,
    two_theta_deg: float | None = None,
    grazing_mode: str = "out",
    *,
    preset: str | BeamlinePreset | None = "TPS_41A",
    min_grazing_deg: float | None = None,
) -> GeometryEvaluation:
    """Evaluate exact soft X-ray RIXS scattering kinematics and beamline safety for ``(H, K)``.

    Reuses :func:`mattercu.rixs.scan_design.scan_geometry` (and thereby
    :func:`mattercu.rixs.spectrometer.geometry_for_inplane_q`) for all surface-accessible
    points on a tetragonal (001) crystal.
    """
    if grazing_mode not in ("out", "in"):
        raise ValueError("grazing_mode must be 'out' or 'in'.")
    if not np.isfinite([h, k, a_ang, c_ang, incident_ev]).all() or min(a_ang, c_ang) <= 0.0 or incident_ev <= 1.0:
        raise ValueError("Expected finite H, K, positive a_ang, c_ang, and incident_ev > 1 eV.")

    if preset is None:
        resolved_tt = 150.0 if two_theta_deg is None else float(two_theta_deg)
        resolved_preset = BeamlinePreset(
            name="CUSTOM",
            two_theta_range_deg=(0.0, 180.0),
            default_two_theta_deg=min(max(resolved_tt, 0.0), 180.0),
            min_grazing_deg=10.0 if min_grazing_deg is None else float(min_grazing_deg),
            has_in_vacuum_phi=True,
        )
    else:
        resolved_preset = get_beamline_preset(preset)
        if min_grazing_deg is not None:
            resolved_preset = resolved_preset.with_overrides(min_grazing_deg=float(min_grazing_deg))
        resolved_tt = resolved_preset.default_two_theta_deg if two_theta_deg is None else float(two_theta_deg)

    if not np.isfinite(resolved_tt) or not (0.0 < resolved_tt <= 180.0):
        raise ValueError("two_theta_deg must be finite and in (0, 180].")

    h_f, k_f = float(h), float(k)
    a_f, c_f, e_f = float(a_ang), float(c_ang), float(incident_ev)

    k_inv_ang = e_f / HBAR_C_EV_ANG
    half_2th_rad = np.deg2rad(0.5 * resolved_tt)
    q_total_inv_ang = float(2.0 * k_inv_ang * np.sin(half_2th_rad))
    q_parallel_inv_ang = float(2.0 * np.pi * np.hypot(h_f / a_f, k_f / a_f))
    momentum_azimuth_deg = (
        _normalize_azimuth_deg(float(np.rad2deg(np.arctan2(k_f, h_f)))) if q_parallel_inv_ang > 1e-12 else 0.0
    )

    kinematically_reachable = bool(q_parallel_inv_ang <= q_total_inv_ang + 1e-9)
    rejection_reasons: list[str] = []
    warnings: list[str] = []

    tt_lo, tt_hi = resolved_preset.two_theta_range_deg
    if not (tt_lo - 1e-9 <= resolved_tt <= tt_hi + 1e-9):
        rejection_reasons.append(
            f"two_theta_out_of_range: {resolved_tt:.2f} deg outside {resolved_preset.name} [{tt_lo:.1f}, {tt_hi:.1f}] deg"
        )

    l_rlu: float | None = None
    alpha_deg: float | None = None
    beta_deg: float | None = None
    min_surface_angle_deg: float | None = None
    internal_geometry_phi_deg: float | None = None
    geom_obj: RIXSGeometry | None = None
    surface_accessible = False

    if not kinematically_reachable:
        rejection_reasons.append(
            f"kinematically_unreachable: |q_parallel|={q_parallel_inv_ang:.4f} A^-1 > "
            f"|Q|={q_total_inv_ang:.4f} A^-1 at E={e_f:.2f} eV, 2theta={resolved_tt:.2f} deg"
        )
    else:
        try:
            sg = scan_geometry(
                h_f,
                k_f,
                a_ang=a_f,
                c_ang=c_f,
                energy_ev=e_f,
                two_theta_deg=resolved_tt,
                grazing_exit=(grazing_mode == "out"),
            )
            geom_obj = sg.geometry
            l_rlu = float(sg.abs_l_rlu)
            alpha_deg = float(sg.geometry.theta_deg)
            beta_deg = float(resolved_tt - alpha_deg)
            min_surface_angle_deg = float(min(alpha_deg, beta_deg))
            internal_geometry_phi_deg = 0.0 if abs(float(sg.geometry.phi_deg)) < 1e-12 else float(sg.geometry.phi_deg)
            surface_accessible = True
            if min_surface_angle_deg < resolved_preset.min_grazing_deg - 1e-9:
                rejection_reasons.append(
                    f"grazing_angle_below_min: min(alpha={alpha_deg:.2f}, beta={beta_deg:.2f})="
                    f"{min_surface_angle_deg:.2f} deg < {resolved_preset.min_grazing_deg:.2f} deg"
                )
        except ValueError:
            # Inside the Ewald sphere (|q_parallel| <= |Q|), but delta >= two_theta / 2 puts a ray below the surface.
            ratio = np.clip(q_parallel_inv_ang / max(q_total_inv_ang, 1e-15), -1.0, 1.0)
            delta_deg = float(np.rad2deg(np.arcsin(ratio)))
            grazing_signed = float(0.5 * resolved_tt - delta_deg)
            alpha_deg = float(resolved_tt - grazing_signed) if grazing_mode == "out" else grazing_signed
            beta_deg = float(resolved_tt - alpha_deg)
            min_surface_angle_deg = float(min(alpha_deg, beta_deg))
            q_z = float(np.sqrt(max(q_total_inv_ang**2 - q_parallel_inv_ang**2, 0.0)))
            l_rlu = float(q_z * c_f / (2.0 * np.pi))
            surface_accessible = False
            rejection_reasons.append(
                f"below_surface: required ray is tangent to or below surface "
                f"(min_surface_angle={min_surface_angle_deg:.2f} deg <= 0 deg)"
            )

    # Beamline azimuthal stage warnings
    if q_parallel_inv_ang > 1e-12:
        if not resolved_preset.has_in_vacuum_phi and not _is_standard_mount_azimuth(momentum_azimuth_deg):
            warnings.append(
                f"off_axis_azimuth: phi={momentum_azimuth_deg:.2f} deg on {resolved_preset.name} "
                f"(has_in_vacuum_phi=False); requires pre-mounted azimuthal wedge or confirming sample-holder phi."
            )
        if resolved_preset.has_in_vacuum_phi and resolved_preset.phi_range_deg is not None:
            phi_lo, phi_hi = resolved_preset.phi_range_deg
            if not (phi_lo - 1e-6 <= momentum_azimuth_deg <= phi_hi + 1e-6):
                warnings.append(
                    f"phi_outside_stage_range: phi={momentum_azimuth_deg:.2f} deg outside {resolved_preset.name} "
                    f"phi_range_deg=[{phi_lo:.1f}, {phi_hi:.1f}]; confirm crystal orientation or branch."
                )

    accepted = bool(kinematically_reachable and surface_accessible and not rejection_reasons)
    return GeometryEvaluation(
        h=h_f,
        k=k_f,
        two_theta_deg=resolved_tt,
        incident_ev=e_f,
        grazing_mode=grazing_mode,
        beamline=resolved_preset.name,
        k_inv_ang=k_inv_ang,
        q_total_inv_ang=q_total_inv_ang,
        q_parallel_inv_ang=q_parallel_inv_ang,
        kinematically_reachable=kinematically_reachable,
        surface_accessible=surface_accessible,
        accepted=accepted,
        l_rlu=l_rlu,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        min_surface_angle_deg=min_surface_angle_deg,
        momentum_azimuth_deg=momentum_azimuth_deg,
        internal_geometry_phi_deg=internal_geometry_phi_deg,
        rejection_reasons=tuple(rejection_reasons),
        warnings=tuple(warnings),
        geometry=geom_obj,
    )


@dataclass(frozen=True)
class FastScanItem:
    """One candidate RIXS measurement submitted to the beamline-aware fast scheduler."""

    scan_id: str
    h: float
    k: float
    two_theta_deg: float | None = None
    polarization: str = "pi"
    exposure_min: float = 20.0
    priority: float = 1.0
    info_gain: float | None = None
    required: bool = False
    grazing_mode: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.scan_id, str) or not self.scan_id.strip():
            raise ValueError("scan_id must be a nonempty string.")
        object.__setattr__(self, "scan_id", self.scan_id.strip())
        if not np.isfinite([self.h, self.k, self.exposure_min, self.priority]).all():
            raise ValueError(f"{self.scan_id}: h, k, exposure_min, and priority must be finite.")
        if self.exposure_min <= 0.0:
            raise ValueError(f"{self.scan_id}: exposure_min must be positive.")
        if self.priority < 0.0:
            raise ValueError(f"{self.scan_id}: priority must be nonnegative.")
        if self.info_gain is not None:
            if not np.isfinite(self.info_gain) or self.info_gain < 0.0:
                raise ValueError(f"{self.scan_id}: info_gain must be finite and nonnegative.")
            object.__setattr__(self, "info_gain", float(self.info_gain))
        if self.two_theta_deg is not None:
            tt = float(self.two_theta_deg)
            if not np.isfinite(tt) or not (0.0 < tt <= 180.0):
                raise ValueError(f"{self.scan_id}: two_theta_deg must be finite and in (0, 180].")
            object.__setattr__(self, "two_theta_deg", tt)
        object.__setattr__(self, "polarization", _normalize_polarization(self.polarization))
        if self.grazing_mode is not None and self.grazing_mode not in ("out", "in"):
            raise ValueError(f"{self.scan_id}: grazing_mode must be 'out', 'in', or None.")
        object.__setattr__(self, "required", bool(self.required))

    @property
    def score(self) -> float:
        return float(self.info_gain if self.info_gain is not None else self.priority)


def _coerce_item(
    raw: FastScanItem | Mapping[str, Any],
    default_exposure_min: float = 20.0,
    *,
    fallback_scan_id: str | None = None,
    default_grazing_mode: str | None = None,
) -> FastScanItem:
    if isinstance(raw, FastScanItem):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError("Each candidate must be a FastScanItem or a mapping.")

    def _pick(*keys: str, default: Any = None) -> Any:
        for key in keys:
            if key in raw and raw[key] is not None and str(raw[key]).strip() != "":
                return raw[key]
        return default

    scan_id = _pick("scan_id", default=fallback_scan_id)
    h_val = _pick("H", "h")
    k_val = _pick("K", "k")
    if scan_id is None or h_val is None or k_val is None:
        raise ValueError("Candidate mapping requires 'scan_id' (or fallback), 'H', and 'K'.")

    tt_raw = _pick("two_theta_deg", "two_theta")
    exp_raw = _pick("exposure_min", default=default_exposure_min)
    info_raw = _pick("info_gain")
    prio_raw = _pick("priority", "weight")
    if info_raw is None and prio_raw is None:
        audit_score_raw = _pick("score_mev_per_cost", "separation_mev")
        if audit_score_raw is not None:
            info_val: float | None = float(audit_score_raw)
            prio_val = float(audit_score_raw)
        else:
            info_val = None
            prio_val = 1.0
    else:
        info_val = None if info_raw is None else float(info_raw)
        prio_val = 1.0 if prio_raw is None else float(prio_raw)
    pol_raw = _pick("polarization", "pol", default="pi")
    req_raw = _pick("required", default=False)
    gm_raw = _pick("grazing_mode", default=default_grazing_mode)
    notes_raw = _pick("notes", "label", "rationale", default="")

    return FastScanItem(
        scan_id=str(scan_id),
        h=float(h_val),
        k=float(k_val),
        two_theta_deg=None if tt_raw is None else float(tt_raw),
        polarization=str(pol_raw),
        exposure_min=float(exp_raw),
        priority=prio_val,
        info_gain=info_val,
        required=_parse_bool(req_raw),
        grazing_mode=None if gm_raw is None else str(gm_raw).strip().lower(),
        notes=str(notes_raw).strip(),
    )


@dataclass(frozen=True)
class ScheduledScanStep:
    """One scheduled measurement step with exact kinematics and realistic time breakdown."""

    step: int
    scan_id: str
    h: float
    k: float
    l_rlu: float
    two_theta_deg: float
    polarization: str
    grazing_mode: str
    alpha_deg: float
    beta_deg: float
    min_surface_angle_deg: float
    momentum_azimuth_deg: float
    internal_geometry_phi_deg: float
    exposure_min: float
    theta_align_min: float
    arm_move_min: float
    pol_switch_min: float
    step_total_min: float
    cumulative_min: float
    priority: float
    required: bool
    warnings: tuple[str, ...] = ()
    notes: str = ""

    @property
    def azimuth_phi_deg(self) -> float:
        """Backward-compatible alias for ``momentum_azimuth_deg`` (``atan2(K, H)``)."""
        return self.momentum_azimuth_deg

    def to_row(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "scan_id": self.scan_id,
            "H": round(self.h, 6),
            "K": round(self.k, 6),
            "L": round(self.l_rlu, 6),
            "two_theta_deg": round(self.two_theta_deg, 4),
            "polarization": self.polarization,
            "grazing_mode": self.grazing_mode,
            "alpha_deg": round(self.alpha_deg, 4),
            "beta_deg": round(self.beta_deg, 4),
            "min_surface_angle_deg": round(self.min_surface_angle_deg, 4),
            "momentum_azimuth_deg": round(self.momentum_azimuth_deg, 4),
            "internal_geometry_phi_deg": round(self.internal_geometry_phi_deg, 4),
            "azimuth_phi_deg": round(self.momentum_azimuth_deg, 4),
            "exposure_min": round(self.exposure_min, 3),
            "theta_align_min": round(self.theta_align_min, 3),
            "arm_move_min": round(self.arm_move_min, 3),
            "pol_switch_min": round(self.pol_switch_min, 3),
            "step_total_min": round(self.step_total_min, 3),
            "cumulative_min": round(self.cumulative_min, 3),
            "priority": round(self.priority, 6),
            "required": self.required,
            "warnings": " | ".join(self.warnings),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class RejectedScanItem:
    """One candidate rejected by kinematic reachability, grazing margin, or beamline hardware limits."""

    scan_id: str
    h: float
    k: float
    two_theta_deg: float
    polarization: str
    grazing_mode: str
    exposure_min: float
    priority: float
    required: bool
    l_rlu: float | None
    alpha_deg: float | None
    beta_deg: float | None
    min_surface_angle_deg: float | None
    momentum_azimuth_deg: float
    internal_geometry_phi_deg: float | None
    kinematically_reachable: bool
    rejection_reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def azimuth_phi_deg(self) -> float:
        """Backward-compatible alias for ``momentum_azimuth_deg`` (``atan2(K, H)``)."""
        return self.momentum_azimuth_deg

    @property
    def rejection_reason(self) -> str:
        return "; ".join(self.rejection_reasons)

    def to_row(self) -> dict[str, Any]:
        return {
            "scan_id": self.scan_id,
            "H": round(self.h, 6),
            "K": round(self.k, 6),
            "L": "" if self.l_rlu is None else round(self.l_rlu, 6),
            "two_theta_deg": round(self.two_theta_deg, 4),
            "polarization": self.polarization,
            "grazing_mode": self.grazing_mode,
            "alpha_deg": "" if self.alpha_deg is None else round(self.alpha_deg, 4),
            "beta_deg": "" if self.beta_deg is None else round(self.beta_deg, 4),
            "min_surface_angle_deg": (
                "" if self.min_surface_angle_deg is None else round(self.min_surface_angle_deg, 4)
            ),
            "momentum_azimuth_deg": round(self.momentum_azimuth_deg, 4),
            "internal_geometry_phi_deg": (
                "" if self.internal_geometry_phi_deg is None else round(self.internal_geometry_phi_deg, 4)
            ),
            "azimuth_phi_deg": round(self.momentum_azimuth_deg, 4),
            "kinematically_reachable": self.kinematically_reachable,
            "exposure_min": round(self.exposure_min, 3),
            "priority": round(self.priority, 6),
            "required": self.required,
            "rejection_reason": self.rejection_reason,
            "warnings": " | ".join(self.warnings),
        }


@dataclass(frozen=True)
class DeferredScanItem:
    """One geometrically feasible candidate excluded because adding it would exceed the time budget."""

    scan_id: str
    h: float
    k: float
    l_rlu: float
    two_theta_deg: float
    polarization: str
    exposure_min: float
    priority: float
    marginal_cost_min: float
    reason: str = "budget_exceeded"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scan_id": self.scan_id,
            "H": round(self.h, 6),
            "K": round(self.k, 6),
            "L": round(self.l_rlu, 6),
            "two_theta_deg": round(self.two_theta_deg, 4),
            "polarization": self.polarization,
            "exposure_min": round(self.exposure_min, 3),
            "priority": round(self.priority, 6),
            "marginal_cost_min": round(self.marginal_cost_min, 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TimeBreakdown:
    """Realistic beamtime accounting summary."""

    initial_setup_min: float
    exposure_min: float
    theta_align_min: float
    arm_move_min: float
    pol_switch_min: float
    total_min: float
    total_hours: float
    budget_hours: float
    budget_remaining_min: float
    n_scheduled: int
    n_two_theta_groups: int
    n_arm_moves: int
    n_theta_aligns: int
    n_pol_switches: int
    duty_cycle_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_setup_min": round(self.initial_setup_min, 3),
            "exposure_min": round(self.exposure_min, 3),
            "theta_align_min": round(self.theta_align_min, 3),
            "arm_move_min": round(self.arm_move_min, 3),
            "pol_switch_min": round(self.pol_switch_min, 3),
            "total_min": round(self.total_min, 3),
            "total_hours": round(self.total_hours, 4),
            "budget_hours": round(self.budget_hours, 4),
            "budget_remaining_min": round(self.budget_remaining_min, 3),
            "n_scheduled": int(self.n_scheduled),
            "n_two_theta_groups": int(self.n_two_theta_groups),
            "n_arm_moves": int(self.n_arm_moves),
            "n_theta_aligns": int(self.n_theta_aligns),
            "n_pol_switches": int(self.n_pol_switches),
            "duty_cycle_fraction": round(self.duty_cycle_fraction, 4),
        }


@dataclass(frozen=True)
class BaselineComparison:
    """Honest decomposition of scheduling-order savings vs. scope-reduction time freed.

    - ``reordering_hours_saved`` (and ``hours_saved``) strictly compare the **exact same
      scheduled subset** in original input order vs. batched order (always ``0.0`` when
      ``len(scheduled) <= 1`` or when batching saves no overhead).
    - ``scope_reduction_hours_freed`` separately reports time difference vs. the full
      baseline only when at least one scan is scheduled (``0.0`` when
      ``no_scans_scheduled`` is True).
    """

    baseline_mode: str
    baseline_description: str
    baseline_scan_count: int
    baseline_arm_moves: int
    baseline_total_min: float
    baseline_total_hours: float
    scheduled_total_min: float
    scheduled_total_hours: float
    no_scans_scheduled: bool
    reordering_minutes_saved: float
    reordering_hours_saved: float
    scope_reduction_minutes_freed: float
    scope_reduction_hours_freed: float
    minutes_saved: float
    hours_saved: float
    realignments_avoided: int
    theta_realignments_avoided: int
    arm_recalibrations_avoided: int
    pol_switches_avoided: int
    unbatched_selected_arm_moves: int
    unbatched_selected_total_min: float

    @property
    def baseline_hours(self) -> float:
        return self.baseline_total_hours

    @property
    def scheduled_in_original_order_min(self) -> float:
        return self.unbatched_selected_total_min

    @property
    def scheduled_in_original_order_hours(self) -> float:
        return self.unbatched_selected_total_min / 60.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_mode": self.baseline_mode,
            "baseline_description": self.baseline_description,
            "baseline_scan_count": int(self.baseline_scan_count),
            "baseline_arm_moves": int(self.baseline_arm_moves),
            "baseline_total_min": round(self.baseline_total_min, 3),
            "baseline_total_hours": round(self.baseline_total_hours, 4),
            "baseline_hours": round(self.baseline_hours, 4),
            "scheduled_total_min": round(self.scheduled_total_min, 3),
            "scheduled_total_hours": round(self.scheduled_total_hours, 4),
            "scheduled_in_original_order_min": round(self.scheduled_in_original_order_min, 3),
            "scheduled_in_original_order_hours": round(self.scheduled_in_original_order_hours, 4),
            "no_scans_scheduled": bool(self.no_scans_scheduled),
            "reordering_minutes_saved": round(self.reordering_minutes_saved, 3),
            "reordering_hours_saved": round(self.reordering_hours_saved, 4),
            "scope_reduction_minutes_freed": round(self.scope_reduction_minutes_freed, 3),
            "scope_reduction_hours_freed": round(self.scope_reduction_hours_freed, 4),
            "minutes_saved": round(self.minutes_saved, 3),
            "hours_saved": round(self.hours_saved, 4),
            "realignments_avoided": int(self.realignments_avoided),
            "theta_realignments_avoided": int(self.theta_realignments_avoided),
            "arm_recalibrations_avoided": int(self.arm_recalibrations_avoided),
            "pol_switches_avoided": int(self.pol_switches_avoided),
            "unbatched_selected_arm_moves": int(self.unbatched_selected_arm_moves),
            "unbatched_selected_total_min": round(self.unbatched_selected_total_min, 3),
        }


@dataclass(frozen=True)
class FastScheduleResult:
    """Complete output of :func:`build_fast_schedule`."""

    beamline: BeamlinePreset
    a_ang: float
    c_ang: float
    incident_ev: float
    scheduled: tuple[ScheduledScanStep, ...]
    rejected: tuple[RejectedScanItem, ...]
    deferred: tuple[DeferredScanItem, ...]
    time_breakdown: TimeBreakdown
    baseline_comparison: BaselineComparison
    warnings: tuple[str, ...]
    two_theta_sequence: tuple[float, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "format": "mattercu.fast_plan.v1",
            "beamline": self.beamline.to_dict(),
            "crystal": {
                "a_ang": float(self.a_ang),
                "c_ang": float(self.c_ang),
                "incident_ev": float(self.incident_ev),
            },
            "counts": {
                "scheduled": len(self.scheduled),
                "rejected": len(self.rejected),
                "deferred": len(self.deferred),
            },
            "two_theta_sequence": [round(v, 4) for v in self.two_theta_sequence],
            "time_breakdown": self.time_breakdown.to_dict(),
            "baseline_comparison": self.baseline_comparison.to_dict(),
            "warnings": list(self.warnings),
            "deferred": [d.to_dict() for d in self.deferred],
        }


@dataclass(frozen=True)
class _FeasibleCandidate:
    input_index: int
    item: FastScanItem
    geom: GeometryEvaluation


def _motor_position_key(geom: GeometryEvaluation) -> tuple[float, str, float, float, float]:
    """Physical motor-angle position key distinguishing grazing branch and actual (2theta, alpha, beta, phi)."""
    return (
        round(float(geom.two_theta_deg), 3),
        str(geom.grazing_mode),
        round(float(geom.alpha_deg), 3),  # type: ignore[arg-type]
        round(float(geom.beta_deg), 3),  # type: ignore[arg-type]
        round(float(geom.momentum_azimuth_deg), 3),
    )


def _order_batched(
    entries: Sequence[_FeasibleCandidate],
    *,
    two_theta_order: str = "descending",
    preset: BeamlinePreset | None = None,
) -> list[_FeasibleCandidate]:
    """Order feasible scans with strict spectrometer-arm batching and optimal monotonic block sweeps.

    1. Group by ``two_theta_deg`` ordered monotonically (zero spectrometer arm ping-pong).
    2. Within each ``two_theta_deg`` group, keep each polarization contiguous and monotonic in
       ``(momentum_azimuth_deg, alpha_deg, grazing_mode)`` (either ascending or descending).
    3. Use exact dynamic programming over polarization block order and sweep direction
       (ascending vs. descending) so switching polarization at the same physical motor angles
       keeps the sample stationary and cross-``2theta`` transitions avoid redundant polarization
       switches. Ties prefer canonical polarization order (``pi, sigma, CL, CR``) and ascending
       motor sweeps.
    """
    if not entries:
        return []
    align_cost_min = 15.0 if preset is None else float(preset.per_theta_align_min)
    pol_cost_min = 5.0 if preset is None else float(preset.pol_switch_min)

    groups: dict[float, list[_FeasibleCandidate]] = {}
    for entry in entries:
        key = round(entry.geom.two_theta_deg, 4)
        groups.setdefault(key, []).append(entry)

    reverse_tt = two_theta_order == "descending"
    ordered_keys = sorted(groups.keys(), reverse=reverse_tt)

    # Outer DP state: end_pol -> (score_tuple, chosen_entries_list)
    dp_prev: dict[str, tuple[tuple[Any, ...], list[_FeasibleCandidate]]] | None = None

    for tt_key in ordered_keys:
        grp = groups[tt_key]
        pol_buckets: dict[str, list[_FeasibleCandidate]] = {}
        for entry in grp:
            pol_buckets.setdefault(entry.item.polarization, []).append(entry)

        pol_orientations: dict[
            str,
            list[tuple[int, list[_FeasibleCandidate], tuple[float, str, float, float, float], tuple[float, str, float, float, float]]],
        ] = {}
        for pol, bucket in pol_buckets.items():
            asc_bucket = sorted(
                bucket,
                key=lambda e: (
                    round(e.geom.momentum_azimuth_deg, 6),
                    float(e.geom.alpha_deg),  # type: ignore[arg-type]
                    str(e.geom.grazing_mode),
                    e.item.scan_id,
                ),
            )
            pos_first = _motor_position_key(asc_bucket[0].geom)
            pos_last = _motor_position_key(asc_bucket[-1].geom)
            opts = [(0, asc_bucket, pos_first, pos_last)]
            if pos_first != pos_last:
                desc_bucket = list(reversed(asc_bucket))
                opts.append((1, desc_bucket, pos_last, pos_first))
            pol_orientations[pol] = opts

        pols_sorted = sorted(pol_buckets.keys(), key=lambda p: (_POLARIZATION_ORDER.get(p, 99), p))

        # Best internal realization per (start_pol, end_pol) within this two_theta group.
        # Tuple: (align_min, align_cnt, perm_pol_order, sum_dirs, dir_tuple, flat_entries)
        best_group_plan: dict[
            tuple[str, str],
            tuple[float, int, tuple[int, ...], int, tuple[int, ...], list[_FeasibleCandidate]],
        ] = {}

        for perm in permutations(pols_sorted):
            perm_pol_order = tuple(_POLARIZATION_ORDER.get(p, 99) for p in perm)
            # Inner DP over block orientations for this polarization permutation.
            # State: dir_code -> (align_min, align_cnt, sum_dirs, dir_tuple, end_pos, block_seqs)
            inner: dict[
                int,
                tuple[float, int, int, tuple[int, ...], tuple[float, str, float, float, float], list[list[_FeasibleCandidate]]],
            ] = {}
            for d0, seq0, _, end0 in pol_orientations[perm[0]]:
                inner[d0] = (0.0, 0, d0, (d0,), end0, [seq0])

            for pol_cur in perm[1:]:
                next_inner: dict[
                    int,
                    tuple[float, int, int, tuple[int, ...], tuple[float, str, float, float, float], list[list[_FeasibleCandidate]]],
                ] = {}
                for d_cur, seq_cur, start_cur, end_cur in pol_orientations[pol_cur]:
                    best_state: tuple[
                        float, int, int, tuple[int, ...], tuple[float, str, float, float, float], list[list[_FeasibleCandidate]]
                    ] | None = None
                    for prev_min, prev_cnt, prev_sum_d, prev_dirs, prev_end, prev_seqs in inner.values():
                        same_pos = prev_end == start_cur
                        cand_state = (
                            prev_min + (0.0 if same_pos else align_cost_min),
                            prev_cnt + (0 if same_pos else 1),
                            prev_sum_d + d_cur,
                            prev_dirs + (d_cur,),
                            end_cur,
                            [*prev_seqs, seq_cur],
                        )
                        if best_state is None or cand_state[:4] < best_state[:4]:
                            best_state = cand_state
                    assert best_state is not None
                    next_inner[d_cur] = best_state
                inner = next_inner

            best_for_perm = min(inner.values(), key=lambda st: st[:4])
            flat_entries = [e for seq in best_for_perm[5] for e in seq]
            candidate_plan = (
                best_for_perm[0],
                best_for_perm[1],
                perm_pol_order,
                best_for_perm[2],
                best_for_perm[3],
                flat_entries,
            )
            pair_key = (perm[0], perm[-1])
            existing = best_group_plan.get(pair_key)
            if existing is None or candidate_plan[:5] < existing[:5]:
                best_group_plan[pair_key] = candidate_plan

        dp_next: dict[str, tuple[tuple[Any, ...], list[_FeasibleCandidate]]] = {}
        if dp_prev is None:
            for (_, end_pol), plan in best_group_plan.items():
                score = (plan[0], plan[1], (plan[2],), plan[3], (plan[4],))
                existing_end = dp_next.get(end_pol)
                if existing_end is None or score < existing_end[0]:
                    dp_next[end_pol] = (score, plan[5])
        else:
            for prev_end_pol, (prev_score, prev_entries) in dp_prev.items():
                for (start_pol, end_pol), plan in best_group_plan.items():
                    switched = start_pol != prev_end_pol
                    score = (
                        prev_score[0] + (pol_cost_min if switched else 0.0) + plan[0],
                        prev_score[1] + (1 if switched else 0) + plan[1],
                        prev_score[2] + (plan[2],),
                        prev_score[3] + plan[3],
                        prev_score[4] + (plan[4],),
                    )
                    existing_end = dp_next.get(end_pol)
                    if existing_end is None or score < existing_end[0]:
                        dp_next[end_pol] = (score, [*prev_entries, *plan[5]])
        dp_prev = dp_next

    assert dp_prev is not None
    _, best_ordered = min(dp_prev.values(), key=lambda item: item[0])
    return best_ordered


def _evaluate_sequence_cost(
    ordered: Sequence[_FeasibleCandidate],
    preset: BeamlinePreset,
    *,
    initial_setup_min: float = 0.0,
) -> tuple[list[ScheduledScanStep], dict[str, Any]]:
    """Compute exact step-by-step and aggregate beamtime cost for an ordered scan sequence."""
    if not ordered:
        return [], {
            "initial_setup_min": 0.0,
            "exposure_min": 0.0,
            "theta_align_min": 0.0,
            "arm_move_min": 0.0,
            "pol_switch_min": 0.0,
            "total_min": 0.0,
            "n_arm_moves": 0,
            "n_theta_aligns": 0,
            "n_pol_switches": 0,
            "n_two_theta_groups": 0,
            "two_theta_sequence": (),
        }

    steps: list[ScheduledScanStep] = []
    cum = float(initial_setup_min)
    total_exp = 0.0
    total_align = 0.0
    total_arm = 0.0
    total_pol = 0.0
    n_arm_moves = 0
    n_theta_aligns = 0
    n_pol_switches = 0
    prev_tt: float | None = None
    prev_pol: str | None = None
    prev_pos: tuple[float, str, float, float, float] | None = None
    tt_seq: list[float] = []

    for idx, entry in enumerate(ordered, start=1):
        tt_round = round(entry.geom.two_theta_deg, 4)
        pos_key = _motor_position_key(entry.geom)
        pol = entry.item.polarization

        arm_min = 0.0
        arm_moved = False
        if prev_tt is None:
            tt_seq.append(float(entry.geom.two_theta_deg))
        elif tt_round != prev_tt:
            arm_min = float(preset.arm_move_and_recal_min)
            n_arm_moves += 1
            arm_moved = True
            tt_seq.append(float(entry.geom.two_theta_deg))

        pol_min = 0.0
        if prev_pol is not None and pol != prev_pol:
            pol_min = float(preset.pol_switch_min)
            n_pol_switches += 1

        align_min = 0.0
        if prev_pos is None or pos_key != prev_pos or arm_moved:
            align_min = float(preset.per_theta_align_min)
            n_theta_aligns += 1

        exp_min = float(entry.item.exposure_min)
        step_total = exp_min + align_min + arm_min + pol_min
        cum += step_total

        total_exp += exp_min
        total_align += align_min
        total_arm += arm_min
        total_pol += pol_min

        steps.append(
            ScheduledScanStep(
                step=idx,
                scan_id=entry.item.scan_id,
                h=entry.geom.h,
                k=entry.geom.k,
                l_rlu=float(entry.geom.l_rlu),  # type: ignore[arg-type]
                two_theta_deg=entry.geom.two_theta_deg,
                polarization=pol,
                grazing_mode=entry.geom.grazing_mode,
                alpha_deg=float(entry.geom.alpha_deg),  # type: ignore[arg-type]
                beta_deg=float(entry.geom.beta_deg),  # type: ignore[arg-type]
                min_surface_angle_deg=float(entry.geom.min_surface_angle_deg),  # type: ignore[arg-type]
                momentum_azimuth_deg=entry.geom.momentum_azimuth_deg,
                internal_geometry_phi_deg=float(entry.geom.internal_geometry_phi_deg),  # type: ignore[arg-type]
                exposure_min=exp_min,
                theta_align_min=align_min,
                arm_move_min=arm_min,
                pol_switch_min=pol_min,
                step_total_min=step_total,
                cumulative_min=cum,
                priority=entry.item.score,
                required=entry.item.required,
                warnings=entry.geom.warnings,
                notes=entry.item.notes,
            )
        )
        prev_tt = tt_round
        prev_pol = pol
        prev_pos = pos_key

    unique_tt_count = len({round(e.geom.two_theta_deg, 4) for e in ordered})
    return steps, {
        "initial_setup_min": float(initial_setup_min),
        "exposure_min": total_exp,
        "theta_align_min": total_align,
        "arm_move_min": total_arm,
        "pol_switch_min": total_pol,
        "total_min": cum,
        "n_arm_moves": n_arm_moves,
        "n_theta_aligns": n_theta_aligns,
        "n_pol_switches": n_pol_switches,
        "n_two_theta_groups": unique_tt_count,
        "two_theta_sequence": tuple(tt_seq),
    }


def build_fast_schedule(
    candidates: Sequence[FastScanItem | Mapping[str, Any]],
    *,
    a_ang: float,
    c_ang: float,
    incident_ev: float,
    preset: str | BeamlinePreset = "TPS_41A",
    budget_hours: float,
    grazing_mode: str | None = None,
    initial_setup_min: float = 0.0,
    baseline_uniform_count: int | None = None,
    two_theta_order: str = "descending",
    min_grazing_deg: float | None = None,
    preset_overrides: Mapping[str, Any] | None = None,
    allow_rejected_required: bool = False,
) -> FastScheduleResult:
    """Filter candidate scans by exact beamline safety and build a strictly arm-batched schedule.

    - Enforces exact coplanar kinematics, beamline ``two_theta_range_deg``, and ``min_grazing_deg``.
    - Honors ``required=True`` scans first (raising ``ValueError`` if required scans exceed
      ``budget_hours`` or are rejected unless ``allow_rejected_required=True``).
    - Greedily adds optional candidates by marginal information gain per minute of exact
      batched schedule time, strictly respecting ``budget_hours``.
    - Orders all selected scans by monotonic ``two_theta_deg`` (zero spectrometer arm ping-pong)
      and monotonic ``(polarization, azimuth_phi_deg, alpha_deg)`` within each arm position.
    - Reports realistic time accounting and an honest comparison against an unoptimized baseline.
    """
    if two_theta_order not in ("descending", "ascending"):
        raise ValueError("two_theta_order must be 'descending' or 'ascending'.")
    if not np.isfinite(budget_hours) or budget_hours <= 0.0:
        raise ValueError("budget_hours must be finite and positive.")
    if not np.isfinite(initial_setup_min) or initial_setup_min < 0.0:
        raise ValueError("initial_setup_min must be finite and nonnegative.")
    if baseline_uniform_count is not None:
        if not isinstance(baseline_uniform_count, (int, np.integer)) or isinstance(baseline_uniform_count, bool):
            raise ValueError("baseline_uniform_count must be a nonnegative integer.")
        if baseline_uniform_count < 0:
            raise ValueError("baseline_uniform_count must be nonnegative.")
    if grazing_mode is not None and grazing_mode not in ("out", "in"):
        raise ValueError("grazing_mode must be 'out', 'in', or None.")

    overrides = dict(preset_overrides or {})
    if min_grazing_deg is not None:
        overrides["min_grazing_deg"] = float(min_grazing_deg)
    resolved_preset = get_beamline_preset(preset, **overrides)
    budget_min = float(budget_hours) * 60.0

    explicit_ids: set[str] = set()
    for raw in candidates:
        if isinstance(raw, FastScanItem):
            explicit_ids.add(raw.scan_id)
        elif isinstance(raw, Mapping):
            raw_id = raw.get("scan_id")
            if raw_id is not None and str(raw_id).strip() != "":
                explicit_ids.add(str(raw_id).strip())
    auto_counter = 1
    items: list[FastScanItem] = []
    for raw in candidates:
        fallback_id: str | None = None
        if isinstance(raw, Mapping):
            raw_id = raw.get("scan_id")
            if raw_id is None or str(raw_id).strip() == "":
                while f"cand_{auto_counter:02d}" in explicit_ids:
                    auto_counter += 1
                fallback_id = f"cand_{auto_counter:02d}"
                explicit_ids.add(fallback_id)
                auto_counter += 1
        items.append(_coerce_item(raw, fallback_scan_id=fallback_id))

    seen_ids: set[str] = set()
    for item in items:
        if item.scan_id in seen_ids:
            raise ValueError(f"Duplicate scan_id '{item.scan_id}'. Every candidate needs a unique ID.")
        seen_ids.add(item.scan_id)

    feasible: list[_FeasibleCandidate] = []
    rejected: list[RejectedScanItem] = []

    for idx, item in enumerate(items):
        eff_gm = item.grazing_mode if item.grazing_mode is not None else (grazing_mode or "out")
        eff_tt = resolved_preset.default_two_theta_deg if item.two_theta_deg is None else item.two_theta_deg
        ev = evaluate_candidate_geometry(
            item.h,
            item.k,
            a_ang=a_ang,
            c_ang=c_ang,
            incident_ev=incident_ev,
            two_theta_deg=eff_tt,
            grazing_mode=eff_gm,
            preset=resolved_preset,
        )
        if not ev.accepted:
            rejected.append(
                RejectedScanItem(
                    scan_id=item.scan_id,
                    h=ev.h,
                    k=ev.k,
                    two_theta_deg=ev.two_theta_deg,
                    polarization=item.polarization,
                    grazing_mode=ev.grazing_mode,
                    exposure_min=item.exposure_min,
                    priority=item.score,
                    required=item.required,
                    l_rlu=ev.l_rlu,
                    alpha_deg=ev.alpha_deg,
                    beta_deg=ev.beta_deg,
                    min_surface_angle_deg=ev.min_surface_angle_deg,
                    momentum_azimuth_deg=ev.momentum_azimuth_deg,
                    internal_geometry_phi_deg=ev.internal_geometry_phi_deg,
                    kinematically_reachable=ev.kinematically_reachable,
                    rejection_reasons=ev.rejection_reasons,
                    warnings=ev.warnings,
                )
            )
            if item.required and not allow_rejected_required:
                raise ValueError(
                    f"Required scan '{item.scan_id}' failed geometry/safety checks: {ev.rejection_reason}"
                )
            continue
        feasible.append(_FeasibleCandidate(input_index=idx, item=item, geom=ev))

    selected: list[_FeasibleCandidate] = [c for c in feasible if c.item.required]
    pool: list[_FeasibleCandidate] = [c for c in feasible if not c.item.required]

    if selected:
        req_ordered = _order_batched(selected, two_theta_order=two_theta_order, preset=resolved_preset)
        _, req_stats = _evaluate_sequence_cost(req_ordered, resolved_preset, initial_setup_min=initial_setup_min)
        if req_stats["total_min"] > budget_min + 1e-9:
            raise ValueError(
                f"Insufficient budget for required scans: need {req_stats['total_min']:.1f} min "
                f"({req_stats['total_min'] / 60.0:.2f} h), budget is {budget_min:.1f} min ({budget_hours:.2f} h)."
            )
        curr_cost = float(req_stats["total_min"])
    else:
        curr_cost = 0.0

    # Greedy selection by marginal score per exact batched minute added.
    while pool:
        best_idx: int | None = None
        best_key: tuple[float, float, float, str] | None = None
        best_cost = curr_cost

        for pos, cand in enumerate(pool):
            trial_ordered = _order_batched([*selected, cand], two_theta_order=two_theta_order, preset=resolved_preset)
            _, trial_stats = _evaluate_sequence_cost(
                trial_ordered, resolved_preset, initial_setup_min=initial_setup_min
            )
            trial_cost = float(trial_stats["total_min"])
            if trial_cost > budget_min + 1e-9:
                continue
            marginal = (trial_cost - initial_setup_min) if not selected else (trial_cost - curr_cost)
            marginal = max(marginal, 1e-9)
            ratio = cand.item.score / marginal
            key = (ratio, cand.item.score, -marginal, cand.item.scan_id)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = pos
                best_cost = trial_cost

        if best_idx is None:
            break
        selected.append(pool.pop(best_idx))
        curr_cost = best_cost

    ordered_final = _order_batched(selected, two_theta_order=two_theta_order, preset=resolved_preset)
    steps, stats = _evaluate_sequence_cost(ordered_final, resolved_preset, initial_setup_min=initial_setup_min)

    deferred: list[DeferredScanItem] = []
    for cand in sorted(pool, key=lambda c: (-c.item.score, c.item.scan_id)):
        trial_ordered = _order_batched([*selected, cand], two_theta_order=two_theta_order, preset=resolved_preset)
        _, trial_stats = _evaluate_sequence_cost(
            trial_ordered, resolved_preset, initial_setup_min=initial_setup_min
        )
        marginal = float(trial_stats["total_min"]) - float(stats["total_min"])
        deferred.append(
            DeferredScanItem(
                scan_id=cand.item.scan_id,
                h=cand.geom.h,
                k=cand.geom.k,
                l_rlu=float(cand.geom.l_rlu),  # type: ignore[arg-type]
                two_theta_deg=cand.geom.two_theta_deg,
                polarization=cand.item.polarization,
                exposure_min=cand.item.exposure_min,
                priority=cand.item.score,
                marginal_cost_min=max(marginal, 0.0),
                reason="budget_exceeded",
            )
        )

    total_min = float(stats["total_min"])
    exposure_min = float(stats["exposure_min"])
    time_breakdown = TimeBreakdown(
        initial_setup_min=float(stats["initial_setup_min"]),
        exposure_min=exposure_min,
        theta_align_min=float(stats["theta_align_min"]),
        arm_move_min=float(stats["arm_move_min"]),
        pol_switch_min=float(stats["pol_switch_min"]),
        total_min=total_min,
        total_hours=total_min / 60.0,
        budget_hours=float(budget_hours),
        budget_remaining_min=max(0.0, budget_min - total_min),
        n_scheduled=len(steps),
        n_two_theta_groups=int(stats["n_two_theta_groups"]),
        n_arm_moves=int(stats["n_arm_moves"]),
        n_theta_aligns=int(stats["n_theta_aligns"]),
        n_pol_switches=int(stats["n_pol_switches"]),
        duty_cycle_fraction=(exposure_min / total_min) if total_min > 0.0 else 0.0,
    )

    # Honest baseline & scheduling-efficiency decomposition:
    # 1. Reordering savings strictly compare the EXACT SAME scheduled subset in input vs. batched order.
    # 2. Scope reduction time freed vs. the full baseline is reported separately and is 0.0 if nothing is scheduled.
    no_scans_scheduled = len(steps) == 0
    unbatched_selected = sorted(selected, key=lambda c: c.input_index)
    _, unbatched_sel_stats = _evaluate_sequence_cost(
        unbatched_selected, resolved_preset, initial_setup_min=initial_setup_min
    )
    unbatched_sel_total_min = float(unbatched_sel_stats["total_min"])

    if len(steps) <= 1:
        reordering_min_saved = 0.0
        theta_avoided = 0
        arm_avoided = 0
        pol_avoided = 0
    else:
        reordering_min_saved = max(0.0, unbatched_sel_total_min - total_min)
        theta_avoided = max(0, int(unbatched_sel_stats["n_theta_aligns"]) - int(stats["n_theta_aligns"]))
        arm_avoided = max(0, int(unbatched_sel_stats["n_arm_moves"]) - int(stats["n_arm_moves"]))
        pol_avoided = max(0, int(unbatched_sel_stats["n_pol_switches"]) - int(stats["n_pol_switches"]))
    reordering_hours_saved = reordering_min_saved / 60.0

    if baseline_uniform_count is not None:
        n_base = int(baseline_uniform_count)
        if steps:
            mean_exp = float(np.mean([s.exposure_min for s in steps]))
        elif feasible:
            mean_exp = float(np.mean([c.item.exposure_min for c in feasible]))
        else:
            mean_exp = 20.0
        base_arm_moves = 0
        if n_base == 0:
            base_total_min = 0.0
        else:
            # Uniform single-2theta, fixed-polarization baseline: 0 spectrometer arm moves, 0 pol switches.
            base_total_min = (
                float(initial_setup_min)
                + n_base * mean_exp
                + n_base * float(resolved_preset.per_theta_align_min)
            )
        base_desc = (
            f"Uniform single-2theta ({resolved_preset.default_two_theta_deg:.1f} deg, fixed polarization) "
            f"baseline of {n_base} scan(s) with 0 spectrometer arm moves"
        )
        scope_reduction_min_freed = 0.0 if no_scans_scheduled else max(0.0, base_total_min - total_min)
        baseline_mode = "uniform_count"
        baseline_scan_count = n_base
    else:
        unbatched_all = sorted(feasible, key=lambda c: c.input_index)
        _, unbatched_all_stats = _evaluate_sequence_cost(
            unbatched_all, resolved_preset, initial_setup_min=initial_setup_min
        )
        base_total_min = float(unbatched_all_stats["total_min"])
        base_arm_moves = int(unbatched_all_stats["n_arm_moves"])
        base_desc = (
            f"All {len(unbatched_all)} feasible candidate(s) executed in original unbatched input order "
            f"({base_arm_moves} spectrometer arm move(s))"
        )
        if no_scans_scheduled or not deferred:
            scope_reduction_min_freed = 0.0
        else:
            scope_reduction_min_freed = max(0.0, base_total_min - unbatched_sel_total_min)
        baseline_mode = "unbatched_candidates"
        baseline_scan_count = len(unbatched_all)

    scope_reduction_hours_freed = scope_reduction_min_freed / 60.0

    baseline_comp = BaselineComparison(
        baseline_mode=baseline_mode,
        baseline_description=base_desc,
        baseline_scan_count=baseline_scan_count,
        baseline_arm_moves=base_arm_moves,
        baseline_total_min=base_total_min,
        baseline_total_hours=base_total_min / 60.0,
        scheduled_total_min=total_min,
        scheduled_total_hours=total_min / 60.0,
        no_scans_scheduled=no_scans_scheduled,
        reordering_minutes_saved=reordering_min_saved,
        reordering_hours_saved=reordering_hours_saved,
        scope_reduction_minutes_freed=scope_reduction_min_freed,
        scope_reduction_hours_freed=scope_reduction_hours_freed,
        minutes_saved=reordering_min_saved,
        hours_saved=reordering_hours_saved,
        realignments_avoided=theta_avoided + arm_avoided,
        theta_realignments_avoided=theta_avoided,
        arm_recalibrations_avoided=arm_avoided,
        pol_switches_avoided=pol_avoided,
        unbatched_selected_arm_moves=int(unbatched_sel_stats["n_arm_moves"]),
        unbatched_selected_total_min=unbatched_sel_total_min,
    )

    # Aggregate schedule-level warnings (including multi-azimuth warning on mounts without in-vacuum phi)
    all_warnings: list[str] = []
    for step in steps:
        for w in step.warnings:
            msg = f"{step.scan_id}: {w}"
            if msg not in all_warnings:
                all_warnings.append(msg)

    if not resolved_preset.has_in_vacuum_phi:
        phi_planes = sorted(
            {
                _azimuth_plane_deg(step.azimuth_phi_deg)
                for step in steps
                if np.hypot(step.h, step.k) > 1e-9
            }
        )
        if len(phi_planes) > 1:
            plane_str = ", ".join(f"{p:.2f}" for p in phi_planes)
            all_warnings.append(
                f"multiple_azimuths_without_in_vacuum_phi: {resolved_preset.name} has has_in_vacuum_phi=False, "
                f"but scheduled scans span distinct azimuth planes [{plane_str}] deg; "
                f"requires pre-mounted multi-wedge holder, sample remounting, or confirming sample-holder phi."
            )

    return FastScheduleResult(
        beamline=resolved_preset,
        a_ang=float(a_ang),
        c_ang=float(c_ang),
        incident_ev=float(incident_ev),
        scheduled=tuple(steps),
        rejected=tuple(rejected),
        deferred=tuple(deferred),
        time_breakdown=time_breakdown,
        baseline_comparison=baseline_comp,
        warnings=tuple(all_warnings),
        two_theta_sequence=tuple(stats["two_theta_sequence"]),
    )


def load_fast_scan_candidates(
    path: str | Path,
    *,
    default_exposure_min: float = 20.0,
    default_grazing_mode: str | None = "out",
    extra_required: Sequence[str] = (),
) -> list[FastScanItem]:
    """Load candidate RIXS measurements from a CSV file (including ``audit`` ``recommendations.csv``).

    Required columns: ``H`` (or ``h``) and ``K`` (or ``k``).
    Optional columns: ``scan_id`` (auto-generated as ``cand_01, cand_02, ...`` when omitted),
    ``two_theta_deg``, ``polarization`` (defaults to ``'pi'``), ``exposure_min`` (defaults to
    ``default_exposure_min``), ``grazing_mode`` (defaults to ``default_grazing_mode``),
    ``priority``, ``info_gain``, ``weight``, ``score_mev_per_cost``, ``separation_mev``,
    ``required``, ``notes`` / ``rationale``.
    """
    csv_path = Path(path)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.lstrip().startswith("#"))
        names = reader.fieldnames or []
        if not names or len(names) != len(set(names)):
            raise ValueError("Candidate CSV must have unique nonempty column headers.")
        name_set = set(names)
        if not ({"H", "h"} & name_set) or not ({"K", "k"} & name_set):
            raise ValueError("Candidate CSV must include columns 'H' (or 'h') and 'K' (or 'k').")
        rows = list(reader)
    if not rows or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError("Candidate CSV must contain nonempty, well-formed rows.")

    req_set = set(extra_required)
    explicit_ids = {
        str(row.get("scan_id", "")).strip()
        for row in rows
        if row.get("scan_id") is not None and str(row.get("scan_id", "")).strip() != ""
    }
    auto_counter = 1
    items: list[FastScanItem] = []
    for row in rows:
        raw_id = row.get("scan_id")
        if raw_id is not None and str(raw_id).strip() != "":
            fallback_id: str | None = None
        else:
            while f"cand_{auto_counter:02d}" in explicit_ids:
                auto_counter += 1
            fallback_id = f"cand_{auto_counter:02d}"
            explicit_ids.add(fallback_id)
            auto_counter += 1
        item = _coerce_item(
            row,
            default_exposure_min=default_exposure_min,
            fallback_scan_id=fallback_id,
            default_grazing_mode=default_grazing_mode,
        )
        if item.scan_id in req_set and not item.required:
            item = replace(item, required=True)
        items.append(item)

    known_ids = {item.scan_id for item in items}
    missing = req_set - known_ids
    if missing:
        raise ValueError(f"Unknown required scan IDs: {', '.join(sorted(missing))}.")
    return items


_SCHEDULE_FIELDS = [
    "step",
    "scan_id",
    "H",
    "K",
    "L",
    "two_theta_deg",
    "polarization",
    "grazing_mode",
    "alpha_deg",
    "beta_deg",
    "min_surface_angle_deg",
    "momentum_azimuth_deg",
    "internal_geometry_phi_deg",
    "azimuth_phi_deg",
    "exposure_min",
    "theta_align_min",
    "arm_move_min",
    "pol_switch_min",
    "step_total_min",
    "cumulative_min",
    "priority",
    "required",
    "warnings",
    "notes",
]

_REJECTED_FIELDS = [
    "scan_id",
    "H",
    "K",
    "L",
    "two_theta_deg",
    "polarization",
    "grazing_mode",
    "alpha_deg",
    "beta_deg",
    "min_surface_angle_deg",
    "momentum_azimuth_deg",
    "internal_geometry_phi_deg",
    "azimuth_phi_deg",
    "kinematically_reachable",
    "exposure_min",
    "priority",
    "required",
    "rejection_reason",
    "warnings",
]


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def add_fast_plan_parser(actions: Any) -> Any:
    """Register the ``fast-plan`` subcommand on an argparse subparsers object."""
    p = actions.add_parser(
        "fast-plan",
        help="Build a beamline-aware, strictly arm-batched RIXS scan schedule under a realistic time budget.",
    )
    p.add_argument("input", type=Path, help="Candidate scan CSV (scan_id, H, K, optional two_theta_deg, polarization, ...)")
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    p.add_argument(
        "--beamline",
        default="TPS_41A",
        help="Beamline hardware preset (TPS_41A, DIAMOND_I21, ESRF_ID32)",
    )
    p.add_argument("--a-ang", type=float, default=3.86, help="In-plane tetragonal lattice parameter a (Angstrom)")
    p.add_argument("--c-ang", type=float, default=3.27, help="Out-of-plane lattice parameter c (Angstrom)")
    p.add_argument(
        "--incident-ev",
        "--energy-ev",
        dest="incident_ev",
        type=float,
        default=847.5,
        help="Incident photon energy in eV",
    )
    p.add_argument("--budget-hours", type=float, required=True, help="Total beamtime budget in hours")
    p.add_argument("--grazing-mode", choices=("out", "in"), default="out", help="Default grazing branch")
    p.add_argument(
        "--default-exposure-min",
        type=float,
        default=20.0,
        help="Fallback exposure time in minutes when CSV omits exposure_min",
    )
    p.add_argument(
        "--initial-setup-min",
        type=float,
        default=0.0,
        help="Initial XAS + carbon-tape setup overhead in minutes",
    )
    p.add_argument(
        "--baseline-uniform-count",
        type=int,
        default=None,
        help="Optional uniform single-2theta grid point count (0 arm moves) for scope-reduction comparison",
    )
    p.add_argument(
        "--two-theta-order",
        choices=("descending", "ascending"),
        default="descending",
        help="Monotonic spectrometer arm sweep direction",
    )
    p.add_argument("--required", nargs="*", default=[], help="Additional scan IDs to mark as required")
    p.add_argument("--allow-rejected-required", action="store_true", help="Do not error if a required scan is unsafe")
    # Per-field beamline preset overrides
    p.add_argument("--min-grazing-deg", type=float, default=None, help="Override preset minimum grazing angle (deg)")
    p.add_argument("--two-theta-min", type=float, default=None, help="Override preset minimum 2theta (deg)")
    p.add_argument("--two-theta-max", type=float, default=None, help="Override preset maximum 2theta (deg)")
    p.add_argument("--default-two-theta-deg", type=float, default=None, help="Override preset default 2theta (deg)")
    p.add_argument("--resolution-mev", type=float, default=None, help="Override preset resolution FWHM (meV)")
    p.add_argument("--arm-move-min", type=float, default=None, help="Override preset arm_move_and_recal_min")
    p.add_argument("--per-theta-align-min", type=float, default=None, help="Override preset per_theta_align_min")
    p.add_argument("--pol-switch-min", type=float, default=None, help="Override preset pol_switch_min")
    phi_group = p.add_mutually_exclusive_group()
    phi_group.add_argument("--has-in-vacuum-phi", dest="has_in_vacuum_phi", action="store_true", default=None)
    phi_group.add_argument("--no-in-vacuum-phi", dest="has_in_vacuum_phi", action="store_false", default=None)
    p.add_argument("--data-category", choices=VALID_DATA_CATEGORIES, default="unverified_prediction")
    return p


def run_fast_plan(args: Any) -> int:
    """Execute the ``fast-plan`` CLI command and write ``schedule.csv``, ``rejected.csv``, and ``schedule_summary.json``."""
    base_preset = get_beamline_preset(args.beamline)
    overrides: dict[str, Any] = {}
    if getattr(args, "two_theta_min", None) is not None or getattr(args, "two_theta_max", None) is not None:
        lo = base_preset.two_theta_range_deg[0] if args.two_theta_min is None else float(args.two_theta_min)
        hi = base_preset.two_theta_range_deg[1] if args.two_theta_max is None else float(args.two_theta_max)
        overrides["two_theta_range_deg"] = (lo, hi)
    for arg_name, field_name in (
        ("default_two_theta_deg", "default_two_theta_deg"),
        ("min_grazing_deg", "min_grazing_deg"),
        ("resolution_mev", "resolution_mev"),
        ("arm_move_min", "arm_move_and_recal_min"),
        ("per_theta_align_min", "per_theta_align_min"),
        ("pol_switch_min", "pol_switch_min"),
        ("has_in_vacuum_phi", "has_in_vacuum_phi"),
    ):
        val = getattr(args, arg_name, None)
        if val is not None:
            overrides[field_name] = val

    candidates = load_fast_scan_candidates(
        args.input,
        default_exposure_min=float(getattr(args, "default_exposure_min", 20.0)),
        default_grazing_mode=getattr(args, "grazing_mode", "out"),
        extra_required=getattr(args, "required", ()),
    )
    result = build_fast_schedule(
        candidates,
        a_ang=float(args.a_ang),
        c_ang=float(args.c_ang),
        incident_ev=float(args.incident_ev),
        preset=base_preset,
        budget_hours=float(args.budget_hours),
        grazing_mode=getattr(args, "grazing_mode", "out"),
        initial_setup_min=float(getattr(args, "initial_setup_min", 0.0)),
        baseline_uniform_count=getattr(args, "baseline_uniform_count", None),
        two_theta_order=getattr(args, "two_theta_order", "descending"),
        preset_overrides=overrides,
        allow_rejected_required=bool(getattr(args, "allow_rejected_required", False)),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / name for name in ("schedule.csv", "rejected.csv", "schedule_summary.json")]
    if any(p.exists() for p in targets):
        raise ValueError("Choose a fresh output directory to preserve earlier results.")

    _write_csv(out_dir / "schedule.csv", _SCHEDULE_FIELDS, [step.to_row() for step in result.scheduled])
    _write_csv(out_dir / "rejected.csv", _REJECTED_FIELDS, [rej.to_row() for rej in result.rejected])

    summary = result.to_summary_dict()
    summary["data_category"] = getattr(args, "data_category", "unverified_prediction")
    summary["input_name"] = Path(args.input).name
    summary["input_sha256"] = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()

    with (out_dir / "schedule_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, allow_nan=False, indent=2)

    compact = {
        "beamline": result.beamline.name,
        "scheduled": len(result.scheduled),
        "rejected": len(result.rejected),
        "deferred": len(result.deferred),
        "total_hours": round(result.time_breakdown.total_hours, 4),
        "budget_hours": round(result.time_breakdown.budget_hours, 4),
        "n_arm_moves": result.time_breakdown.n_arm_moves,
        "hours_saved": round(result.baseline_comparison.hours_saved, 4),
        "reordering_hours_saved": round(result.baseline_comparison.reordering_hours_saved, 4),
        "scope_reduction_hours_freed": round(result.baseline_comparison.scope_reduction_hours_freed, 4),
        "no_scans_scheduled": result.baseline_comparison.no_scans_scheduled,
        "realignments_avoided": result.baseline_comparison.realignments_avoided,
        "warnings": len(result.warnings),
    }
    print(json.dumps(compact, ensure_ascii=False))
    return 0
