"""Data structures, column aliases, and spin-wave dispersion helpers for RIXS audits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import re
from typing import Any

import numpy as np

from mattercu.inference.magnon_fit import MagnonScan
from mattercu.spectroscopy.square_magnon import square_magnons
from ._scan_io import json_safe as _json_safe  # noqa: F401


VALID_AUDIT_MODELS = ("j1j2", "j1j2jperp")
VALID_VERDICTS = (
    "ROBUST",
    "SENSITIVE_TO_ASSUMPTIONS",
    "DEGENERATE_OR_UNIDENTIFIABLE",
    "MODEL_MISMATCH",
)

# Column aliasing tables (normalized lowercase keys).
_SCAN_ID_ALIASES = ("scan_id", "id", "spectrum", "spectrum_id", "name", "scan", "label")
_LOSS_MEV_ALIASES = (
    "loss_mev",
    "energy_loss_mev",
    "eloss_mev",
    "energy_mev",
    "omega_mev",
    "omega_loss_mev",
    "energy_loss_(mev)",
    "energy_loss_[mev]",
    "eloss_(mev)",
    "eloss_[mev]",
)
_LOSS_EV_ALIASES = (
    "loss_ev",
    "energy_loss_ev",
    "eloss_ev",
    "energy_ev",
    "omega_ev",
    "omega_loss_ev",
    "energy_loss_(ev)",
    "energy_loss_[ev]",
    "eloss_(ev)",
    "eloss_[ev]",
)
_INTENSITY_ALIASES = (
    "intensity",
    "intensity_au",
    "counts",
    "y",
    "signal",
    "i",
    "rixs_intensity",
    "counts_per_s",
    "cps",
)
_SIGMA_ALIASES = (
    "sigma",
    "err",
    "error",
    "intensity_err",
    "counts_err",
    "y_err",
    "yerr",
    "dy",
    "uncertainty",
    "sigma_intensity",
    "std",
)
_H_ALIASES = ("h", "h_rlu", "qh", "q_h", "h_fig2c_rlu", "h_fig3e_rlu", "h_pole_rlu")
_K_ALIASES = ("k", "k_rlu", "qk", "q_k")
_L_ALIASES = ("l", "l_rlu", "ql", "q_l", "abs_l", "abs_l_rlu")
_DIR_ALIASES = ("direction", "dir", "cut", "line", "path")
_TEMP_ALIASES = ("temperature_k", "temp_k", "t_k", "temperature", "temp")
_RES_MEV_ALIASES = ("resolution_mev", "resolution_fwhm_mev", "fwhm_mev", "res_mev")
_RES_EV_ALIASES = ("resolution_ev", "resolution_fwhm_ev", "fwhm_ev", "res_ev")
_INCIDENT_ALIASES = ("incident_ev", "omega_in_ev", "e_in_ev", "ein_ev", "photon_energy_ev")
_TWOTHETA_ALIASES = ("two_theta_deg", "twotheta_deg", "tth_deg", "2theta_deg", "two_theta", "2theta")
_ALPHA_ALIASES = ("alpha_deg", "theta_deg", "th_deg", "incidence_deg", "alpha")
_POL_ALIASES = ("polarization", "pol", "pol_in")


def _norm_header(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _match_column(
    norm_to_orig: dict[str, str],
    aliases: Sequence[str],
    pattern: str | None = None,
    exclude: set[str] | None = None,
) -> str | None:
    skip = exclude or set()
    for alias in aliases:
        if alias in norm_to_orig and norm_to_orig[alias] not in skip:
            return norm_to_orig[alias]
    if pattern is not None:
        rx = re.compile(pattern)
        for norm_key, orig in norm_to_orig.items():
            if orig not in skip and rx.match(norm_key):
                return orig
    return None


def _safe_float(val: Any) -> float:
    try:
        return float(str(val).strip())
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedSpectrum:
    """One loaded, hygiene-checked 1D magnetic RIXS spectrum."""

    scan_id: str
    scan: MagnonScan
    h: float
    k: float
    l_rlu: float
    two_theta_deg: float | None = None
    alpha_deg: float | None = None
    incident_ev: float | None = None
    polarization: str = "pi"
    source_energy_unit: str = "mev"


@dataclass(frozen=True)
class DuplicateGroup:
    """Group of distinct scan IDs with identical or near-identical traces."""

    scan_ids: list[str]
    q_list: list[list[float]]
    conflicting_q: bool
    max_abs_diff_x: float
    max_abs_diff_y: float
    dropped_ids: list[str]
    reason: str


@dataclass(frozen=True)
class HygieneReport:
    """Summary of automatic data hygiene checks performed during loading."""

    raw_scan_count: int
    clean_scan_count: int
    has_uncertainties: bool
    has_explicit_l: bool
    inferred_subtracted: bool
    energy_unit_converted_from_ev: bool
    duplicate_groups: list[DuplicateGroup] = field(default_factory=list)
    dropped_duplicate_ids: list[str] = field(default_factory=list)
    dropped_invalid_ids: list[str] = field(default_factory=list)
    unsorted_grid_ids: list[str] = field(default_factory=list)
    nonfinite_removed_rows: int = 0
    extreme_negative_ids: list[str] = field(default_factory=list)
    inconsistent_step_ids: list[str] = field(default_factory=list)
    goldstone_excluded_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class AuditDataset:
    """Loaded RIXS dataset ready for physics conclusion auditing."""

    spectra: list[LoadedSpectrum]
    all_spectra: list[LoadedSpectrum]
    hygiene: HygieneReport
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelFitSummary:
    """Structured result of one nonlinear DHO-dispersion fit."""

    name: str
    model: str
    params: dict[str, float]
    stderr: dict[str, float | None]
    rss: float
    dof: int
    reduced_chi2: float | None
    rms_residual: float
    normalized_l2: float
    omega0_mev: list[float]
    gamma_mev: list[float]
    converged: bool
    nfev: int
    issues: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ProfilePoint:
    """One fixed-parameter point on the 1D profile RSS / chi2 curve."""

    scan_param: str
    scan_value_mev: float
    j1_mev: float
    j2_mev: float
    jperp_mev: float | None
    delta_mev: float | None
    gamma_mev: float
    rss: float
    delta_rss: float
    rel_rss_increase: float
    delta_chi2: float | None
    within_equivalence_band: bool
    converged: bool


@dataclass(frozen=True)
class AssumptionFitRow:
    """One row in the assumption sensitivity stress-test matrix."""

    assumption: str
    status: str
    damping: str
    background_order: int
    energy_shift_mev: float
    n_scans: int
    j1_mev: float | None
    j2_mev: float | None
    jperp_mev: float | None
    delta_mev: float | None
    gamma_mev: float | None
    rss: float | None
    dof: int | None
    reduced_chi2: float | None
    rms_residual: float | None
    normalized_l2: float | None
    note: str = ""


@dataclass(frozen=True)
class HoldoutFoldResult:
    """Validation metrics for one contiguous momentum holdout block."""

    fold: int
    held_out_ids: list[str]
    n_train: int
    n_holdout: int
    pole_mae_mev: float | None
    normalized_l2: float | None
    train_params: dict[str, float]
    converged: bool
    train_ids: list[str] = field(default_factory=list)
    valid_holdout_count: int = 0
    worst_scan_id: str | None = None
    worst_scan_error_mev: float | None = None


@dataclass(frozen=True)
class HoldoutReport:
    """Aggregated grouped momentum holdout validation metrics."""

    n_folds: int
    n_evaluated_scans: int
    mean_pole_mae_mev: float | None
    max_pole_mae_mev: float | None
    mean_normalized_l2: float | None
    folds: list[HoldoutFoldResult] = field(default_factory=list)
    skipped_reason: str | None = None


@dataclass(frozen=True)
class DiscriminatingPoint:
    """Reachable candidate RIXS measurement ranked by competing-model separation."""

    rank: int
    h: float
    k: float
    l_rlu: float
    two_theta_deg: float
    alpha_deg: float
    grazing_out_deg: float
    grazing_in_deg: float
    phi_deg: float
    pred_a_mev: float
    pred_b_mev: float
    separation_mev: float
    cost: float
    score_mev_per_cost: float
    label_a: str
    label_b: str
    rationale: str


@dataclass
class AuditResult:
    """Complete output of the RIXS Physics Conclusion Audit Engine."""

    model: str
    verdict: str
    summary_text: str
    zc: float
    subtracted: bool
    has_uncertainties: bool
    primary_parameter: str
    sign_flip_detected: bool
    assumption_sensitive: bool
    null_model_supported: bool
    degeneracy_detected: bool
    model_mismatch_detected: bool
    parameter_span: dict[str, dict[str, Any]]
    hygiene: HygieneReport
    baseline_fit: ModelFitSummary
    competing_fits: dict[str, ModelFitSummary]
    multistart_fits: list[ModelFitSummary]
    distinct_basins: list[ModelFitSummary]
    profile_param: str
    profile: list[ProfilePoint]
    profile_band_mev: tuple[float | None, float | None]
    profile_band_width_mev: float | None
    assumptions: list[AssumptionFitRow]
    holdout: HoldoutReport
    recommendations: list[DiscriminatingPoint]
    scan_observations: list[dict[str, Any]]
    comparison_models: dict[str, Any]
    kinematics: dict[str, Any]
    runtime_s: float
    profile_band_kind: str = "delta_chi2_equivalence_band"
    profile_band_description: str = ""
    verdict_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


# ---------------------------------------------------------------------------
# Physical dispersion models
# ---------------------------------------------------------------------------


def dispersion_j1j2(
    q_hk: np.ndarray | Sequence[Sequence[float]],
    j1_mev: float,
    j2_mev: float = 0.0,
    *,
    zc: float = 1.18,
) -> np.ndarray:
    """2D square-lattice S=1/2 J1-J2 spin-wave dispersion (meV)."""
    q = np.asarray(q_hk, dtype=float)
    if q.ndim == 1:
        q = q[None, :]
    return square_magnons(q[:, :2], float(j1_mev), float(j2_mev), zc=float(zc)).omega0_mev


def dispersion_j1j2jperp(
    q_hkl: np.ndarray | Sequence[Sequence[float]],
    j1_mev: float,
    j2_mev: float = 0.0,
    jperp_mev: float = 0.0,
    delta_mev: float = 0.0,
    *,
    zc: float = 1.18,
) -> np.ndarray:
    """3D layered tetragonal S=1/2 J1-J2-J_perp spin-wave dispersion with gap Delta (meV).

    For AFM interlayer exchange J_perp >= 0 (2 out-of-plane NN bonds, S=1/2):
        A(q) = Zc * [J1 - J2 * (1 - cos(2pi H) cos(2pi K)) + 0.5 * J_perp]
        B(q) = Zc * [J1 * (cos(2pi H) + cos(2pi K)) / 2 + 0.5 * J_perp * cos(2pi L)]
        omega_0(q) = sqrt(4 * (A(q)^2 - B(q)^2) + Delta^2)
    At H=K=0, L=0.5, Delta=0: omega_0 = Zc * sqrt(8 * J1 * J_perp).
    At J_perp=0, Delta=0: reduces identically to dispersion_j1j2.
    """
    q = np.asarray(q_hkl, dtype=float)
    if q.ndim == 1:
        q = q[None, :]
    if q.shape[1] < 3:
        q = np.column_stack([q[:, :2], np.zeros(len(q), dtype=float)])
    j1 = float(j1_mev)
    j2 = float(j2_mev)
    jp = float(jperp_mev)
    delta = float(delta_mev)
    if not np.isfinite([j1, j2, jp, delta, zc]).all() or j1 <= 0 or j1 <= 2.0 * j2 or jp < 0 or delta < 0 or zc <= 0:
        raise ValueError("Require finite J1 > 0, J1 > 2*J2, J_perp >= 0, Delta >= 0, Zc > 0.")
    cx = np.cos(2.0 * np.pi * q[:, 0])
    cy = np.cos(2.0 * np.pi * q[:, 1])
    cz = np.cos(2.0 * np.pi * q[:, 2])
    v1 = 0.5 * (cx + cy)
    v2 = cx * cy
    a = zc * (j1 - j2 * (1.0 - v2) + 0.5 * jp)
    b = zc * (j1 * v1 + 0.5 * jp * cz)
    w2_3d = 4.0 * np.maximum((a - b) * (a + b), 0.0)
    return np.sqrt(w2_3d + delta * delta)


def _is_2d_goldstone(h: float, k: float, tol: float = 1e-4) -> bool:
    hm = abs((h + 0.5) % 1.0 - 0.5)
    km = abs((k + 0.5) % 1.0 - 0.5)
    at_gamma = hm < tol and km < tol
    at_afm = abs(abs(h % 1.0) - 0.5) < tol and abs(abs(k % 1.0) - 0.5) < tol
    return at_gamma or at_afm


def _is_3d_goldstone(h: float, k: float, l_rlu: float, *, zc: float = 1.18) -> bool:
    """Return True iff (H, K, L) is an exact 3D Goldstone node (omega_0 < 1e-3 meV at J_perp > 0, Delta = 0).

    In layered 3D AFM spin-wave theory (J_perp > 0), (0, 0, 0) and (0.5, 0.5, 0.5)
    (mod integer r.l.u.) are gapless Goldstone modes, whereas (0.5, 0.5, 0) and
    (0, 0, 0.5) sit at the full interlayer optical gap Zc * sqrt(8 * J1 * J_perp)
    and must NEVER be excluded.
    """
    w_jp = float(
        dispersion_j1j2jperp(
            np.array([[float(h), float(k), float(l_rlu)]], dtype=float),
            70.0,
            0.0,
            jperp_mev=5.0,
            delta_mev=0.0,
            zc=float(zc),
        )[0]
    )
    return w_jp < 1e-3


