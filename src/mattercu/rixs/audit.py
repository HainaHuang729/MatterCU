"""RIXS Physics Conclusion Audit Engine (`mattercu rixs-scan audit`).

Answers whether low-energy magnetic RIXS data genuinely supports inferred
spin-Hamiltonian parameters (e.g. non-zero J2 in 2D J1-J2, or 3D interlayer
coupling J_perp vs effective spin gap Delta), detects data hygiene defects
(such as duplicated spectra across distinct scan IDs), stress-tests conclusions
across alternative fitting assumptions, runs grouped momentum holdout
validation, and recommends minimal reachable beamline measurements that break
competing-model degeneracies while strictly respecting grazing-angle limits.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
import csv
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.sparse import lil_matrix
from scipy.special import voigt_profile

from mattercu.constants import KB_MEV_PER_K
from mattercu.inference.magnon_fit import MagnonScan
from mattercu.rixs.reference_series import trace_hash
from mattercu.rixs.scan_design import scan_geometry
from mattercu.rixs.secno_closure import _FWHM, _resolution_convolution, _thermal_response
from mattercu.spectroscopy.square_magnon import square_magnons

__all__ = [
    "AuditDataset",
    "AuditResult",
    "AssumptionFitRow",
    "DiscriminatingPoint",
    "DuplicateGroup",
    "HoldoutFoldResult",
    "HoldoutReport",
    "HygieneReport",
    "LoadedSpectrum",
    "ModelFitSummary",
    "ProfilePoint",
    "audit_magnon_dataset",
    "dispersion_j1j2",
    "dispersion_j1j2jperp",
    "load_audit_spectra",
    "recommend_discriminating_points",
]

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


def _json_safe(obj: Any) -> Any:
    """Recursively sanitize numpy scalars/arrays and non-finite floats for strict JSON."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return _json_safe(asdict(obj))
    return obj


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


# ---------------------------------------------------------------------------
# Flexible CSV / TSV / brixs-compatible loader & automatic hygiene checks
# ---------------------------------------------------------------------------


def _detect_delimiter(header_line: str) -> str:
    n_tab = header_line.count("\t")
    n_comma = header_line.count(",")
    n_semi = header_line.count(";")
    if n_tab > 0 and n_tab >= n_comma:
        return "\t"
    if n_semi > 0 and n_comma == 0:
        return ";"
    return ","


def _infer_subtracted(spectra: Sequence[LoadedSpectrum]) -> bool:
    """Heuristically distinguish background/elastic-subtracted vs raw RIXS spectra."""
    if not spectra:
        return True
    zero_peak_votes = 0
    floor_ratios = []
    for sp in spectra:
        x = sp.scan.loss_mev
        y = sp.scan.intensity
        res = max(sp.scan.resolution_fwhm_mev, 10.0)
        ymax = float(np.max(y))
        if ymax <= 0:
            continue
        p10 = float(np.percentile(y, 10))
        floor_ratios.append(p10 / ymax)
        near_zero = np.abs(x) <= 0.35 * res
        dip_zone = (x >= 0.40 * res) & (x <= 1.05 * res)
        if np.any(near_zero):
            y0 = float(np.max(y[near_zero]))
            if np.any(dip_zone) and y0 > 0.35 * ymax and y0 > 1.25 * float(np.min(y[dip_zone])):
                zero_peak_votes += 1
            elif x[0] >= -5.0 and y[0] > 0.75 * ymax:
                zero_peak_votes += 1
    frac_zero_peak = zero_peak_votes / max(len(spectra), 1)
    med_floor = float(np.median(floor_ratios)) if floor_ratios else 0.0
    return not (frac_zero_peak >= 0.40 or med_floor > 0.12)


def _parse_numeric_row(line: str) -> list[float] | None:
    """Parse a headerless 2- or 3-column numeric data row (whitespace or delimited)."""
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if "\t" in s:
        raw_toks = [t.strip() for t in s.split("\t")]
    elif "," in s:
        raw_toks = [t.strip() for t in s.split(",")]
    elif ";" in s:
        raw_toks = [t.strip() for t in s.split(";")]
    else:
        raw_toks = s.split()
    while raw_toks and raw_toks[-1] == "":
        raw_toks.pop()
    if len(raw_toks) not in (2, 3):
        return None
    vals: list[float] = []
    for tok in raw_toks:
        try:
            vals.append(float(tok))
        except ValueError:
            return None
    return vals


def _parse_value_with_unit(raw: str) -> tuple[float, str]:
    """Extract leading float and lowercase unit suffix from a comment metadata value."""
    m = re.match(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\s*(.*?))?\s*$", raw)
    if not m:
        return float("nan"), ""
    return float(m.group(1)), (m.group(2) or "").strip().lower()


def _parse_comment_metadata(comment_lines: Sequence[str]) -> dict[str, str]:
    """Parse `# key: val` and `# key = val` metadata lines (e.g., native brixs Spectrum.save())."""
    meta: dict[str, str] = {}
    rx = re.compile(r"^([A-Za-z0-9_.\-\(\)\[\]]+(?:\s+[A-Za-z0-9_.\-\(\)\[\]]+){0,2})\s*[:=]\s*(.+?)\s*$")
    for ln in comment_lines:
        body = ln.lstrip()[1:].strip()
        if not body:
            continue
        m = rx.match(body)
        if not m:
            continue
        key_raw, val_raw = m.group(1).strip(), m.group(2).strip()
        nk = _norm_header(key_raw)
        if nk in ("http", "https") or val_raw.startswith("//"):
            continue
        meta[nk] = val_raw
    return meta


def _finalize_loaded_spectra(
    path: Path,
    all_spectra: list[LoadedSpectrum],
    *,
    raw_scan_count: int,
    sigma_present_count: int,
    has_explicit_l: bool,
    energy_unit_converted_from_ev: bool,
    dropped_invalid_ids: list[str],
    unsorted_grid_ids: list[str],
    extreme_negative_ids: list[str],
    inconsistent_step_ids: list[str],
    nonfinite_removed_rows: int,
    warnings: list[str],
    deduplicate: bool,
    near_dup_rtol: float,
    near_dup_x_atol: float,
    default_incident_ev: float | None,
    default_two_theta_deg: float | None,
    metadata_extra: dict[str, Any],
) -> AuditDataset:
    """Shared hygiene finalization and scale-invariant duplicate detection for all loader formats."""
    if not all_spectra:
        raise ValueError(f"No valid spectra survived hygiene filtering in {path}.")

    has_uncertainties = sigma_present_count == len(all_spectra) and sigma_present_count > 0
    if 0 < sigma_present_count < len(all_spectra):
        warnings.append(
            "Uncertainty column was only partially populated; falling back to unweighted RSS "
            "(no statistical p-values or reduced chi2 will be reported)."
        )
        all_spectra = [
            LoadedSpectrum(
                scan_id=sp.scan_id,
                scan=MagnonScan(
                    sp.scan.q_rlu,
                    sp.scan.loss_mev,
                    sp.scan.intensity,
                    sp.scan.resolution_fwhm_mev,
                    sp.scan.temperature_k,
                    sigma=None,
                ),
                h=sp.h,
                k=sp.k,
                l_rlu=sp.l_rlu,
                two_theta_deg=sp.two_theta_deg,
                alpha_deg=sp.alpha_deg,
                incident_ev=sp.incident_ev,
                polarization=sp.polarization,
                source_energy_unit=sp.source_energy_unit,
            )
            for sp in all_spectra
        ]

    if nonfinite_removed_rows > 0:
        warnings.append(f"Removed {nonfinite_removed_rows} rows containing NaN/Inf or non-positive sigma.")
    if unsorted_grid_ids:
        warnings.append(
            f"Unsorted or non-monotonic energy grids auto-sorted in {len(unsorted_grid_ids)} scan(s): "
            f"{', '.join(unsorted_grid_ids)}."
        )
    if inconsistent_step_ids:
        warnings.append(
            f"Inconsistent energy step sizes (>3x or <0.25x median step) in {len(inconsistent_step_ids)} scan(s): "
            f"{', '.join(inconsistent_step_ids)}."
        )
    if extreme_negative_ids:
        warnings.append(
            f"Extreme negative intensities (< -15% of peak) in {len(extreme_negative_ids)} scan(s): "
            f"{', '.join(extreme_negative_ids)}."
        )

    # Scale-invariant exact and near-exact duplicate detection across distinct scan IDs.
    n_all = len(all_spectra)
    hashes = [trace_hash(sp.scan.loss_mev, sp.scan.intensity) for sp in all_spectra]
    parent = list(range(n_all))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    pair_diffs: dict[tuple[int, int], tuple[float, float]] = {}
    for i in range(n_all):
        xi, yi = all_spectra[i].scan.loss_mev, all_spectra[i].scan.intensity
        yi_scale = max(float(np.max(np.abs(yi))), 1e-30)
        for j in range(i + 1, n_all):
            xj, yj = all_spectra[j].scan.loss_mev, all_spectra[j].scan.intensity
            if hashes[i] == hashes[j]:
                union(i, j)
                pair_diffs[(i, j)] = (0.0, 0.0)
            elif xi.shape == xj.shape:
                dx_max = float(np.max(np.abs(xi - xj)))
                dy_max = float(np.max(np.abs(yi - yj)))
                yj_scale = max(float(np.max(np.abs(yj))), 1e-30)
                scale = max(yi_scale, yj_scale)
                if dx_max <= near_dup_x_atol and dy_max <= near_dup_rtol * scale:
                    union(i, j)
                    pair_diffs[(i, j)] = (dx_max, dy_max)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_all):
        comp_map[find(idx)].append(idx)

    duplicate_groups: list[DuplicateGroup] = []
    dropped_duplicate_ids: list[str] = []
    dropped_set: set[str] = set()

    for idxs in comp_map.values():
        if len(idxs) < 2:
            continue
        ids = [all_spectra[i].scan_id for i in idxs]
        qs = [[all_spectra[i].h, all_spectra[i].k, all_spectra[i].l_rlu] for i in idxs]
        q_arr = np.asarray(qs, dtype=float)
        conflicting_q = bool(np.max(np.ptp(q_arr, axis=0)) > 1e-4)
        dx_m = 0.0
        dy_m = 0.0
        for a_pos in range(len(idxs)):
            for b_pos in range(a_pos + 1, len(idxs)):
                key = (idxs[a_pos], idxs[b_pos])
                if key in pair_diffs:
                    dx_m = max(dx_m, pair_diffs[key][0])
                    dy_m = max(dy_m, pair_diffs[key][1])
        if conflicting_q:
            to_drop = list(ids) if deduplicate else []
            reason = "duplicate_trace_conflicting_momentum"
            action_note = (
                f"quarantined all {len(ids)} scans ({', '.join(ids)})"
                if deduplicate
                else f"flagged all {len(ids)} scans (kept due to deduplicate=False)"
            )
        else:
            to_drop = list(ids[1:]) if deduplicate else []
            reason = "duplicate_trace_same_momentum"
            action_note = (
                f"kept {ids[0]}, dropped {', '.join(ids[1:])}"
                if deduplicate
                else f"flagged duplicates ({', '.join(ids)})"
            )
        duplicate_groups.append(
            DuplicateGroup(
                scan_ids=ids,
                q_list=qs,
                conflicting_q=conflicting_q,
                max_abs_diff_x=dx_m,
                max_abs_diff_y=dy_m,
                dropped_ids=to_drop,
                reason=reason,
            )
        )
        for d_id in to_drop:
            dropped_duplicate_ids.append(d_id)
            dropped_set.add(d_id)
        warnings.append(
            f"Duplicate spectra detected across distinct scan IDs ({', '.join(ids)}; "
            f"max|ΔE|={dx_m:.2e} meV, max|ΔI|={dy_m:.2e}): {action_note}."
        )

    clean_spectra = [sp for sp in all_spectra if sp.scan_id not in dropped_set]
    if not clean_spectra:
        raise ValueError("All spectra were excluded by hygiene/deduplication checks.")

    inferred_subtracted = _infer_subtracted(clean_spectra)

    hygiene = HygieneReport(
        raw_scan_count=raw_scan_count,
        clean_scan_count=len(clean_spectra),
        has_uncertainties=has_uncertainties,
        has_explicit_l=has_explicit_l,
        inferred_subtracted=inferred_subtracted,
        energy_unit_converted_from_ev=energy_unit_converted_from_ev,
        duplicate_groups=duplicate_groups,
        dropped_duplicate_ids=dropped_duplicate_ids,
        dropped_invalid_ids=dropped_invalid_ids,
        unsorted_grid_ids=unsorted_grid_ids,
        nonfinite_removed_rows=nonfinite_removed_rows,
        extreme_negative_ids=extreme_negative_ids,
        inconsistent_step_ids=inconsistent_step_ids,
        goldstone_excluded_ids=[],
        warnings=warnings,
    )

    tth_vals = [sp.two_theta_deg for sp in clean_spectra if sp.two_theta_deg is not None]
    inc_vals = [sp.incident_ev for sp in clean_spectra if sp.incident_ev is not None]
    metadata = {
        "source_path": str(path),
        **metadata_extra,
        "temperature_k": float(np.median([sp.scan.temperature_k for sp in clean_spectra])),
        "resolution_mev": float(np.median([sp.scan.resolution_fwhm_mev for sp in clean_spectra])),
        "incident_ev": float(np.median(inc_vals)) if inc_vals else default_incident_ev,
        "two_theta_deg": float(np.median(tth_vals)) if tth_vals else default_two_theta_deg,
        "polarization": clean_spectra[0].polarization,
    }
    return AuditDataset(
        spectra=clean_spectra,
        all_spectra=all_spectra,
        hygiene=hygiene,
        metadata=metadata,
    )


def _load_headerless_brixs_spectra(
    path: Path,
    raw_lines: Sequence[str],
    *,
    deduplicate: bool,
    near_dup_rtol: float,
    near_dup_x_atol: float,
    default_temperature_k: float,
    default_resolution_mev: float,
    default_incident_ev: float | None,
    default_two_theta_deg: float | None,
    default_polarization: str,
    default_l_rlu: float,
    default_h_rlu: float = 0.0,
    default_k_rlu: float = 0.0,
) -> AuditDataset:
    """Load native headerless 2- or 3-column `#`-commented brixs Spectrum.save() files."""
    blocks: list[tuple[list[str], list[list[float]]]] = []
    cur_comments: list[str] = []
    cur_rows: list[list[float]] = []
    nonfinite_removed_rows = 0

    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if cur_rows:
                blocks.append((cur_comments, cur_rows))
                cur_comments = []
                cur_rows = []
            cur_comments.append(ln)
            continue
        parsed = _parse_numeric_row(ln)
        if parsed is None:
            nonfinite_removed_rows += 1
            continue
        cur_rows.append(parsed)
    if cur_rows:
        blocks.append((cur_comments, cur_rows))

    if not blocks:
        raise ValueError(f"No valid numeric spectrum rows found in {path}.")

    warnings: list[str] = []
    dropped_invalid_ids: list[str] = []
    unsorted_grid_ids: list[str] = []
    extreme_negative_ids: list[str] = []
    inconsistent_step_ids: list[str] = []
    all_spectra: list[LoadedSpectrum] = []
    sigma_present_count = 0
    any_ev_converted = False
    any_explicit_l = False
    used_sids: set[str] = set()

    def _pick_meta(meta: dict[str, str], keys: Sequence[str]) -> tuple[str | None, str | None]:
        for k in keys:
            if k in meta:
                return k, meta[k]
        return None, None

    for b_idx, (c_lines, num_rows) in enumerate(blocks):
        meta = _parse_comment_metadata(c_lines)
        _, sid_raw = _pick_meta(meta, ("scan_id", "id", "spectrum", "spectrum_id", "name", "label", "title"))
        base_sid = sid_raw.strip() if sid_raw else (path.stem if len(blocks) == 1 else f"{path.stem}_{b_idx + 1}")
        sid = base_sid
        suffix = 2
        while sid in used_sids:
            sid = f"{base_sid}_{suffix}"
            suffix += 1
        used_sids.add(sid)

        # Units (meV vs eV)
        _, unit_raw = _pick_meta(meta, ("units", "unit", "x_units", "x_unit", "energy_units", "energy_unit"))
        unit_str = (unit_raw or "").strip().lower()
        explicit_ev = bool(unit_str and "ev" in unit_str and "mev" not in unit_str)
        explicit_mev = bool(unit_str and "mev" in unit_str)

        raw_x = [r[0] for r in num_rows if math.isfinite(r[0])]
        inferred_ev = False
        if not explicit_ev and not explicit_mev and raw_x:
            max_abs_x = max(abs(v) for v in raw_x)
            if 0.0 < max_abs_x <= 5.0:
                inferred_ev = True
        is_ev = explicit_ev or inferred_ev
        energy_scale = 1000.0 if is_ev else 1.0
        if is_ev:
            any_ev_converted = True
            if explicit_ev:
                warnings.append(f"{sid}: converted headerless brixs energy axis from eV to meV (units='{unit_raw}').")
            else:
                warnings.append(f"{sid}: auto-converted headerless brixs energy axis from eV to meV (×1000).")

        # Momentum H, K, L
        _, h_raw = _pick_meta(meta, (*_H_ALIASES, "qh_rlu"))
        _, k_raw = _pick_meta(meta, (*_K_ALIASES, "qk_rlu"))
        _, l_raw = _pick_meta(meta, (*_L_ALIASES, "ql_rlu"))
        _, dir_raw = _pick_meta(meta, _DIR_ALIASES)

        h_val = _parse_value_with_unit(h_raw)[0] if h_raw is not None else float(default_h_rlu)
        if k_raw is not None:
            k_val = _parse_value_with_unit(k_raw)[0]
        elif dir_raw is not None:
            d_str = dir_raw.strip().lower().replace(" ", "")
            if d_str in ("h0", "(h,0)", "h,0", "100", "x"):
                k_val = 0.0
            elif d_str in ("hh", "(h,h)", "h,h", "110", "m"):
                k_val = h_val
            elif d_str in ("0k", "(0,k)", "0,k", "0h", "(0,h)"):
                k_val = h_val
                h_val = 0.0
            else:
                k_val = float(default_k_rlu)
        else:
            k_val = float(default_k_rlu)

        if l_raw is not None:
            l_val = _parse_value_with_unit(l_raw)[0]
            any_explicit_l = True
        else:
            l_val = float(default_l_rlu)

        if not np.isfinite([h_val, k_val, l_val]).all():
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: non-finite momentum coordinates (H, K, L) in comment metadata; scan excluded.")
            continue

        # Temperature
        _, t_raw = _pick_meta(meta, ("t", *_TEMP_ALIASES))
        temp_k = _parse_value_with_unit(t_raw)[0] if t_raw is not None else float(default_temperature_k)
        if not (math.isfinite(temp_k) and temp_k >= 0):
            temp_k = float(default_temperature_k)

        # Resolution
        res_key, res_raw = _pick_meta(
            meta,
            (*_RES_MEV_ALIASES, *_RES_EV_ALIASES, "resolution", "res", "fwhm", "resolution_fwhm"),
        )
        if res_raw is not None:
            res_num, res_unit = _parse_value_with_unit(res_raw)
            if math.isfinite(res_num) and res_num > 0:
                if (res_key in _RES_EV_ALIASES) or (res_unit and "ev" in res_unit and "mev" not in res_unit):
                    res_mev = res_num * 1000.0
                elif (res_key in _RES_MEV_ALIASES) or (res_unit and "mev" in res_unit):
                    res_mev = res_num
                elif is_ev and res_num < 2.0:
                    res_mev = res_num * 1000.0
                else:
                    res_mev = res_num
            else:
                res_mev = float(default_resolution_mev)
        else:
            res_mev = float(default_resolution_mev)

        # Optional beamline metadata
        _, inc_raw = _pick_meta(meta, (*_INCIDENT_ALIASES, "e_in", "ein", "energy", "photon_energy", "omega_in"))
        inc_ev = _parse_value_with_unit(inc_raw)[0] if inc_raw is not None else default_incident_ev
        if inc_ev is not None and not (math.isfinite(inc_ev) and inc_ev > 1.0):
            inc_ev = default_incident_ev

        _, tth_raw = _pick_meta(meta, (*_TWOTHETA_ALIASES, "tth"))
        tth_deg = _parse_value_with_unit(tth_raw)[0] if tth_raw is not None else default_two_theta_deg
        if tth_deg is not None and not (math.isfinite(tth_deg) and 0 < tth_deg <= 180):
            tth_deg = default_two_theta_deg

        _, alpha_raw = _pick_meta(meta, (*_ALPHA_ALIASES, "theta", "th"))
        alpha_deg = _parse_value_with_unit(alpha_raw)[0] if alpha_raw is not None else None
        if alpha_deg is not None and not math.isfinite(alpha_deg):
            alpha_deg = None

        _, pol_raw = _pick_meta(meta, _POL_ALIASES)
        pol = pol_raw.strip() if pol_raw and pol_raw.strip() else default_polarization

        xs: list[float] = []
        ys: list[float] = []
        ss: list[float] = []
        has_3col = all(len(r) == 3 for r in num_rows)
        for r in num_rows:
            xv = r[0] * energy_scale
            yv = r[1]
            if not (math.isfinite(xv) and math.isfinite(yv)):
                nonfinite_removed_rows += 1
                continue
            if has_3col:
                sv = r[2]
                if not (math.isfinite(sv) and sv > 0):
                    nonfinite_removed_rows += 1
                    continue
                ss.append(sv)
            xs.append(xv)
            ys.append(yv)

        if len(xs) < 6:
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: fewer than 6 finite energy bins ({len(xs)}); scan excluded.")
            continue

        x_arr = np.asarray(xs, dtype=float)
        y_arr = np.asarray(ys, dtype=float)
        s_arr = np.asarray(ss, dtype=float) if (has_3col and len(ss) == len(xs)) else None

        if np.any(np.diff(x_arr) <= 0):
            unsorted_grid_ids.append(sid)
            order = np.argsort(x_arr, kind="mergesort")
            x_arr = x_arr[order]
            y_arr = y_arr[order]
            if s_arr is not None:
                s_arr = s_arr[order]
            if np.any(np.diff(x_arr) == 0):
                ux, inv = np.unique(x_arr, return_inverse=True)
                counts = np.bincount(inv)
                y_arr = np.bincount(inv, weights=y_arr) / counts
                if s_arr is not None:
                    s_arr = np.sqrt(np.bincount(inv, weights=s_arr**2)) / counts
                x_arr = ux
            if len(x_arr) < 6:
                dropped_invalid_ids.append(sid)
                warnings.append(f"{sid}: too few unique energy bins after sorting; scan excluded.")
                continue

        dx = np.diff(x_arr)
        med_dx = float(np.median(dx))
        if med_dx > 0 and (float(np.max(dx)) / med_dx > 3.0 or float(np.min(dx)) / med_dx < 0.25):
            inconsistent_step_ids.append(sid)

        ymax = float(np.max(y_arr))
        ymin = float(np.min(y_arr))
        if ymax <= 0 or ymin < -0.15 * ymax:
            extreme_negative_ids.append(sid)

        if s_arr is not None:
            sigma_present_count += 1

        scan = MagnonScan(
            q_rlu=(float(h_val), float(k_val), float(l_val)),
            loss_mev=x_arr,
            intensity=y_arr,
            resolution_fwhm_mev=float(res_mev),
            temperature_k=float(temp_k),
            sigma=s_arr,
        )
        all_spectra.append(
            LoadedSpectrum(
                scan_id=sid,
                scan=scan,
                h=float(h_val),
                k=float(k_val),
                l_rlu=float(l_val),
                two_theta_deg=None if tth_deg is None else float(tth_deg),
                alpha_deg=None if alpha_deg is None else float(alpha_deg),
                incident_ev=None if inc_ev is None else float(inc_ev),
                polarization=pol,
                source_energy_unit="ev" if is_ev else "mev",
            )
        )

    return _finalize_loaded_spectra(
        path,
        all_spectra,
        raw_scan_count=len(blocks),
        sigma_present_count=sigma_present_count,
        has_explicit_l=any_explicit_l,
        energy_unit_converted_from_ev=any_ev_converted,
        dropped_invalid_ids=dropped_invalid_ids,
        unsorted_grid_ids=unsorted_grid_ids,
        extreme_negative_ids=extreme_negative_ids,
        inconsistent_step_ids=inconsistent_step_ids,
        nonfinite_removed_rows=nonfinite_removed_rows,
        warnings=warnings,
        deduplicate=deduplicate,
        near_dup_rtol=near_dup_rtol,
        near_dup_x_atol=near_dup_x_atol,
        default_incident_ev=default_incident_ev,
        default_two_theta_deg=default_two_theta_deg,
        metadata_extra={
            "format": "brixs_headerless",
            "delimiter": "whitespace_or_delimited",
            "column_mapping": {"loss": "col_0", "intensity": "col_1"},
        },
    )


def load_audit_spectra(
    source: str | Path,
    *,
    deduplicate: bool = True,
    near_dup_rtol: float = 1e-4,
    near_dup_x_atol: float = 1e-3,
    default_temperature_k: float = 30.0,
    default_resolution_mev: float = 67.0,
    default_incident_ev: float | None = None,
    default_two_theta_deg: float | None = None,
    default_polarization: str = "pi",
    default_l_rlu: float = 0.0,
    default_h_rlu: float = 0.0,
    default_k_rlu: float = 0.0,
) -> AuditDataset:
    """Load calibrated 1D magnetic RIXS spectra from MatterCU, benchmark, or brixs CSV/TSV/text files.

    Supports flexible column aliasing, native headerless 2-column `#`-commented
    `brixs` `Spectrum.save()` files, automatic eV -> meV conversion,
    scale-invariant exact/near-exact duplicate trace detection across scan IDs,
    full-condition grouping when `scan_id` is absent, and data hygiene
    diagnostics without fabricating missing uncertainties.
    """
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"RIXS spectra file not found: {path}")

    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    data_lines = [ln for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#")]
    if len(data_lines) < 2:
        raise ValueError(f"No data rows found in {path}.")

    # Native headerless 2-column (or 3-column) `#`-commented brixs Spectrum.save() format:
    # if the first non-comment row parses cleanly as 2 or 3 numbers, never mistake it for a header.
    first_numeric = _parse_numeric_row(data_lines[0])
    if first_numeric is not None:
        return _load_headerless_brixs_spectra(
            path,
            raw_lines,
            deduplicate=deduplicate,
            near_dup_rtol=near_dup_rtol,
            near_dup_x_atol=near_dup_x_atol,
            default_temperature_k=default_temperature_k,
            default_resolution_mev=default_resolution_mev,
            default_incident_ev=default_incident_ev,
            default_two_theta_deg=default_two_theta_deg,
            default_polarization=default_polarization,
            default_l_rlu=default_l_rlu,
            default_h_rlu=default_h_rlu,
            default_k_rlu=default_k_rlu,
        )

    delimiter = _detect_delimiter(data_lines[0])
    reader = csv.DictReader(data_lines, delimiter=delimiter)
    fieldnames = [f for f in (reader.fieldnames or []) if f is not None]
    if not fieldnames:
        raise ValueError(f"Missing header row in {path}.")

    norm_to_orig: dict[str, str] = {}
    for col in fieldnames:
        nk = _norm_header(col)
        if nk not in norm_to_orig:
            norm_to_orig[nk] = col

    used: set[str] = set()
    scan_id_col = _match_column(norm_to_orig, _SCAN_ID_ALIASES, exclude=used)
    if scan_id_col:
        used.add(scan_id_col)

    loss_mev_col = _match_column(norm_to_orig, _LOSS_MEV_ALIASES, exclude=used)
    loss_ev_col = None
    if loss_mev_col:
        used.add(loss_mev_col)
    else:
        loss_ev_col = _match_column(norm_to_orig, _LOSS_EV_ALIASES, exclude=used)
        if loss_ev_col:
            used.add(loss_ev_col)
    if not loss_mev_col and not loss_ev_col:
        raise ValueError(
            f"Could not find energy-loss column in {fieldnames}. "
            "Expected e.g. loss_mev, energy_loss_mev, eloss_mev, loss_ev, or energy_loss_ev."
        )

    intensity_col = _match_column(norm_to_orig, _INTENSITY_ALIASES, exclude=used)
    if not intensity_col:
        raise ValueError(
            f"Could not find intensity column in {fieldnames}. "
            "Expected e.g. intensity, intensity_au, counts, or y."
        )
    used.add(intensity_col)

    sigma_col = _match_column(norm_to_orig, _SIGMA_ALIASES, exclude=used)
    if sigma_col:
        used.add(sigma_col)

    h_col = _match_column(norm_to_orig, _H_ALIASES, pattern=r"^h_.+_rlu$", exclude=used)
    if h_col:
        used.add(h_col)
    k_col = _match_column(norm_to_orig, _K_ALIASES, pattern=r"^k_.+_rlu$", exclude=used)
    if k_col:
        used.add(k_col)
    l_col = _match_column(norm_to_orig, _L_ALIASES, pattern=r"^l_.+_rlu$", exclude=used)
    if l_col:
        used.add(l_col)
    dir_col = _match_column(norm_to_orig, _DIR_ALIASES, exclude=used)
    if dir_col:
        used.add(dir_col)

    if not h_col:
        raise ValueError(
            f"Could not find momentum H column in {fieldnames}. Expected H, h_rlu, or h_*_rlu."
        )
    if not k_col and not dir_col:
        raise ValueError(
            f"Could not find momentum K or direction column in {fieldnames}. "
            "Provide K (e.g. K, k_rlu) or direction (e.g. h0 / hh)."
        )

    temp_col = _match_column(norm_to_orig, _TEMP_ALIASES, exclude=used)
    if temp_col:
        used.add(temp_col)
    res_mev_col = _match_column(norm_to_orig, _RES_MEV_ALIASES, exclude=used)
    res_ev_col = None
    if res_mev_col:
        used.add(res_mev_col)
    else:
        res_ev_col = _match_column(norm_to_orig, _RES_EV_ALIASES, exclude=used)
        if res_ev_col:
            used.add(res_ev_col)
    inc_col = _match_column(norm_to_orig, _INCIDENT_ALIASES, exclude=used)
    if inc_col:
        used.add(inc_col)
    tth_col = _match_column(norm_to_orig, _TWOTHETA_ALIASES, exclude=used)
    if tth_col:
        used.add(tth_col)
    alpha_col = _match_column(norm_to_orig, _ALPHA_ALIASES, exclude=used)
    if alpha_col:
        used.add(alpha_col)
    pol_col = _match_column(norm_to_orig, _POL_ALIASES, exclude=used)
    if pol_col:
        used.add(pol_col)

    energy_scale = 1000.0 if loss_ev_col is not None else 1.0
    loss_col = loss_ev_col if loss_ev_col is not None else loss_mev_col
    assert loss_col is not None

    def _round_or_raw(raw_str: str, ndigits: int) -> Any:
        v = _safe_float(raw_str)
        return round(v, ndigits) if math.isfinite(v) else raw_str

    # Group rows by explicit scan_id, or by full distinguishing experimental condition tuple.
    grouped_rows: dict[Any, list[dict[str, str]]] = {}
    key_to_sid: dict[Any, str] = {}
    used_sids: set[str] = set()

    for row in reader:
        if row is None or None in row:
            continue
        if scan_id_col:
            sid_val = (row.get(scan_id_col) or "").strip()
            if not sid_val:
                continue
            gkey: Any = sid_val
            if gkey not in key_to_sid:
                key_to_sid[gkey] = sid_val
                used_sids.add(sid_val)
        else:
            d_raw = (row.get(dir_col) or "").strip().lower() if dir_col else ""
            h_raw = (row.get(h_col) or "").strip()
            k_raw = (row.get(k_col) or "").strip() if k_col else ""
            l_raw = (row.get(l_col) or "").strip() if l_col else ""
            tth_raw = (row.get(tth_col) or "").strip() if tth_col else ""
            inc_raw = (row.get(inc_col) or "").strip() if inc_col else ""
            pol_raw = (row.get(pol_col) or "").strip().lower() if pol_col else ""
            temp_raw = (row.get(temp_col) or "").strip() if temp_col else ""
            alpha_raw = (row.get(alpha_col) or "").strip() if alpha_col else ""

            h_k = _round_or_raw(h_raw, 5)
            if k_col:
                k_k = _round_or_raw(k_raw, 5)
            else:
                k_k = ""
            l_k = _round_or_raw(l_raw, 5) if l_col else ""
            tth_k = _round_or_raw(tth_raw, 4) if tth_col else ""
            inc_k = _round_or_raw(inc_raw, 4) if inc_col else ""
            temp_k_key = _round_or_raw(temp_raw, 3) if temp_col else ""
            alpha_k = _round_or_raw(alpha_raw, 4) if alpha_col else ""

            gkey = (d_raw, h_k, k_k, l_k, tth_k, inc_k, pol_raw, temp_k_key, alpha_k)
            if gkey not in key_to_sid:
                if dir_col:
                    base_sid = f"{d_raw}_{h_raw}"
                    if k_col and k_raw:
                        base_sid += f"_K{k_raw}"
                else:
                    base_sid = f"q_{h_raw}_{k_raw if k_col else '0'}"
                if l_col and l_raw:
                    base_sid += f"_L{l_raw}" if dir_col else f"_{l_raw}"
                if tth_col and tth_raw:
                    base_sid += f"_2th{tth_raw}"
                if inc_col and inc_raw:
                    base_sid += f"_E{inc_raw}"
                if pol_col and pol_raw:
                    base_sid += f"_{pol_raw}"
                if temp_col and temp_raw:
                    base_sid += f"_T{temp_raw}"
                if alpha_col and alpha_raw:
                    base_sid += f"_a{alpha_raw}"
                if not base_sid.strip("_"):
                    continue
                cand_sid = base_sid
                suf = 2
                while cand_sid in used_sids:
                    cand_sid = f"{base_sid}_{suf}"
                    suf += 1
                key_to_sid[gkey] = cand_sid
                used_sids.add(cand_sid)
        grouped_rows.setdefault(gkey, []).append(row)

    grouped: dict[str, list[dict[str, str]]] = {
        key_to_sid[k]: v for k, v in grouped_rows.items()
    }

    if not grouped:
        raise ValueError(f"No valid scan groups found in {path}.")

    warnings: list[str] = []
    if loss_ev_col is not None:
        warnings.append(f"Auto-converted energy loss column '{loss_ev_col}' from eV to meV (×1000).")

    dropped_invalid_ids: list[str] = []
    unsorted_grid_ids: list[str] = []
    extreme_negative_ids: list[str] = []
    inconsistent_step_ids: list[str] = []
    nonfinite_removed_rows = 0

    all_spectra: list[LoadedSpectrum] = []
    sigma_present_count = 0

    for sid, rows in grouped.items():
        first = rows[0]
        h_val = _safe_float(first.get(h_col))
        if k_col:
            k_val = _safe_float(first.get(k_col))
        else:
            d_str = (first.get(dir_col) or "").strip().lower().replace(" ", "")
            if d_str in ("h0", "(h,0)", "h,0", "100", "x"):
                k_val = 0.0
            elif d_str in ("hh", "(h,h)", "h,h", "110", "m"):
                k_val = h_val
            elif d_str in ("0k", "(0,k)", "0,k", "0h", "(0,h)"):
                k_val = h_val
                h_val = 0.0
            else:
                dropped_invalid_ids.append(sid)
                warnings.append(f"{sid}: unrecognized direction '{first.get(dir_col)}'; scan excluded.")
                continue

        l_val = _safe_float(first.get(l_col)) if l_col else float(default_l_rlu)
        if not np.isfinite([h_val, k_val, l_val]).all():
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: non-finite momentum coordinates (H, K, L); scan excluded.")
            continue

        xs: list[float] = []
        ys: list[float] = []
        ss: list[float] = []
        scan_has_sigma = sigma_col is not None
        for r in rows:
            xv = _safe_float(r.get(loss_col)) * energy_scale
            yv = _safe_float(r.get(intensity_col))
            if not (math.isfinite(xv) and math.isfinite(yv)):
                nonfinite_removed_rows += 1
                continue
            if scan_has_sigma and sigma_col is not None:
                sv_raw = (r.get(sigma_col) or "").strip()
                if not sv_raw:
                    scan_has_sigma = False
                else:
                    sv = _safe_float(sv_raw)
                    if not (math.isfinite(sv) and sv > 0):
                        nonfinite_removed_rows += 1
                        continue
                    ss.append(sv)
            xs.append(xv)
            ys.append(yv)

        if len(xs) < 6:
            dropped_invalid_ids.append(sid)
            warnings.append(f"{sid}: fewer than 6 finite energy bins ({len(xs)}); scan excluded.")
            continue

        x_arr = np.asarray(xs, dtype=float)
        y_arr = np.asarray(ys, dtype=float)
        s_arr = np.asarray(ss, dtype=float) if (scan_has_sigma and len(ss) == len(xs)) else None

        if np.any(np.diff(x_arr) <= 0):
            unsorted_grid_ids.append(sid)
            order = np.argsort(x_arr, kind="mergesort")
            x_arr = x_arr[order]
            y_arr = y_arr[order]
            if s_arr is not None:
                s_arr = s_arr[order]
            # Merge any duplicate energy bins cleanly.
            if np.any(np.diff(x_arr) == 0):
                ux, inv = np.unique(x_arr, return_inverse=True)
                counts = np.bincount(inv)
                y_arr = np.bincount(inv, weights=y_arr) / counts
                if s_arr is not None:
                    s_arr = np.sqrt(np.bincount(inv, weights=s_arr**2)) / counts
                x_arr = ux
            if len(x_arr) < 6:
                dropped_invalid_ids.append(sid)
                warnings.append(f"{sid}: too few unique energy bins after sorting; scan excluded.")
                continue

        dx = np.diff(x_arr)
        med_dx = float(np.median(dx))
        if med_dx > 0 and (float(np.max(dx)) / med_dx > 3.0 or float(np.min(dx)) / med_dx < 0.25):
            inconsistent_step_ids.append(sid)

        ymax = float(np.max(y_arr))
        ymin = float(np.min(y_arr))
        if ymax <= 0 or ymin < -0.15 * ymax:
            extreme_negative_ids.append(sid)

        temp_k = _safe_float(first.get(temp_col)) if temp_col else float(default_temperature_k)
        if not (math.isfinite(temp_k) and temp_k >= 0):
            temp_k = float(default_temperature_k)
        if res_mev_col:
            res_mev = _safe_float(first.get(res_mev_col))
        elif res_ev_col:
            res_mev = _safe_float(first.get(res_ev_col)) * 1000.0
        else:
            res_mev = float(default_resolution_mev)
        if not (math.isfinite(res_mev) and res_mev > 0):
            res_mev = float(default_resolution_mev)

        inc_ev = _safe_float(first.get(inc_col)) if inc_col else default_incident_ev
        if inc_ev is not None and not (math.isfinite(inc_ev) and inc_ev > 1.0):
            inc_ev = default_incident_ev
        tth_deg = _safe_float(first.get(tth_col)) if tth_col else default_two_theta_deg
        if tth_deg is not None and not (math.isfinite(tth_deg) and 0 < tth_deg <= 180):
            tth_deg = default_two_theta_deg
        alpha_deg = _safe_float(first.get(alpha_col)) if alpha_col else None
        if alpha_deg is not None and not math.isfinite(alpha_deg):
            alpha_deg = None
        pol = (first.get(pol_col) or "").strip() if pol_col else default_polarization
        if not pol:
            pol = default_polarization

        if s_arr is not None:
            sigma_present_count += 1

        scan = MagnonScan(
            q_rlu=(float(h_val), float(k_val), float(l_val)),
            loss_mev=x_arr,
            intensity=y_arr,
            resolution_fwhm_mev=float(res_mev),
            temperature_k=float(temp_k),
            sigma=s_arr,
        )
        all_spectra.append(
            LoadedSpectrum(
                scan_id=sid,
                scan=scan,
                h=float(h_val),
                k=float(k_val),
                l_rlu=float(l_val),
                two_theta_deg=None if tth_deg is None else float(tth_deg),
                alpha_deg=None if alpha_deg is None else float(alpha_deg),
                incident_ev=None if inc_ev is None else float(inc_ev),
                polarization=pol,
                source_energy_unit="ev" if loss_ev_col is not None else "mev",
            )
        )

    return _finalize_loaded_spectra(
        path,
        all_spectra,
        raw_scan_count=len(grouped),
        sigma_present_count=sigma_present_count,
        has_explicit_l=bool(l_col is not None),
        energy_unit_converted_from_ev=loss_ev_col is not None,
        dropped_invalid_ids=dropped_invalid_ids,
        unsorted_grid_ids=unsorted_grid_ids,
        extreme_negative_ids=extreme_negative_ids,
        inconsistent_step_ids=inconsistent_step_ids,
        nonfinite_removed_rows=nonfinite_removed_rows,
        warnings=warnings,
        deduplicate=deduplicate,
        near_dup_rtol=near_dup_rtol,
        near_dup_x_atol=near_dup_x_atol,
        default_incident_ev=default_incident_ev,
        default_two_theta_deg=default_two_theta_deg,
        metadata_extra={
            "delimiter": "\\t" if delimiter == "\t" else delimiter,
            "column_mapping": {
                "scan_id": scan_id_col,
                "loss": loss_col,
                "intensity": intensity_col,
                "sigma": sigma_col,
                "H": h_col,
                "K": k_col,
                "L": l_col,
                "direction": dir_col,
                "temperature_k": temp_col,
                "resolution": res_mev_col or res_ev_col,
                "incident_ev": inc_col,
                "two_theta_deg": tth_col,
                "alpha_deg": alpha_col,
                "polarization": pol_col,
            },
        },
    )


# ---------------------------------------------------------------------------
# Fast exact-equivalent DHO spectrum profiler & nonlinear solver
# ---------------------------------------------------------------------------


class _ScanWorkspace:
    """Precomputed scan-local workspace for exact DHO convolution + linear profiling."""

    def __init__(
        self,
        scan: MagnonScan,
        *,
        background_order: int,
        elastic_hwhm_mev: float | None,
        energy_shift_mev: float = 0.0,
    ) -> None:
        self.x = np.asarray(scan.loss_mev, dtype=float) + float(energy_shift_mev)
        self.y = np.asarray(scan.intensity, dtype=float)
        self.has_sigma = scan.sigma is not None
        self.sigma = np.broadcast_to(1.0 if scan.sigma is None else scan.sigma, self.y.shape).astype(float)
        self.target = self.y / self.sigma
        self.width = float(scan.resolution_fwhm_mev) / _FWHM
        self.kbt = KB_MEV_PER_K * float(scan.temperature_k)
        self.background_order = int(background_order)
        self.elastic_hwhm_mev = elastic_hwhm_mev

        self.elastic_col: np.ndarray | None = None
        if elastic_hwhm_mev is not None and self.width > 0:
            ec = voigt_profile(self.x, self.width, float(elastic_hwhm_mev)) / self.sigma
            en = float(np.linalg.norm(ec))
            if en > 0:
                self.elastic_col = ec / en

        self.bg_cols: np.ndarray | None = None
        if background_order >= 0:
            span = float(np.ptp(self.x)) or 1.0
            v = np.vander((self.x - float(np.mean(self.x))) / span, background_order + 1, increasing=True)
            bw = v / self.sigma[:, None]
            norms = np.linalg.norm(bw, axis=0)
            norms[norms == 0] = 1.0
            self.bg_cols = bw / norms

        self.n_local = 1 + int(self.elastic_col is not None) + (background_order + 1 if background_order >= 0 else 0)
        self._cache: dict[tuple[float, float], np.ndarray] = {}

    def convolved_dho(self, omega0: float, gamma: float) -> np.ndarray:
        w0 = float(omega0)
        g = float(gamma)
        key = (w0, g)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        def intrinsic(w: np.ndarray) -> np.ndarray:
            return _thermal_response(w, w0, g, 1.0, self.kbt, True)

        conv = _resolution_convolution(self.x, intrinsic, self.width, w0, g) if self.width > 0 else intrinsic(self.x)
        if len(self._cache) > 256:
            self._cache.clear()
        self._cache[key] = conv
        return conv

    def weighted_residual(self, omega0: float, gamma: float) -> np.ndarray:
        """Return (y - y_hat) / sigma with nonnegative peak amplitude(s) profiled out."""
        m = self.convolved_dho(omega0, gamma)
        mw = m / self.sigma
        mn = float(np.linalg.norm(mw))
        if mn <= 0 or not math.isfinite(mn):
            return self.target.copy()
        mw_u = mw / mn

        # Fast closed-form path for subtracted spectra (pure magnetic peak).
        if self.elastic_col is None and self.bg_cols is None:
            amp = max(0.0, float(np.dot(mw_u, self.target)))
            return self.target - amp * mw_u

        # Small active-set NNLS over 1 or 2 constrained peak columns + unconstrained polynomial bg.
        cols = [mw_u]
        if self.elastic_col is not None:
            cols.append(self.elastic_col)
        n_nonneg = len(cols)
        if self.bg_cols is not None:
            cols.append(self.bg_cols)
        design = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(design, self.target, rcond=None)
        if np.all(coef[:n_nonneg] >= 0.0):
            return self.target - design @ coef

        # Exhaustive active-set check on the 1 or 2 nonnegative columns (exact BVLS solution).
        best_res = None
        best_rss = float("inf")
        n_bg = design.shape[1] - n_nonneg
        bg_indices = list(range(n_nonneg, n_nonneg + n_bg))
        for mask in range(1 << n_nonneg):
            active_nn = [i for i in range(n_nonneg) if (mask >> i) & 1]
            idx = active_nn + bg_indices
            if not idx:
                res = self.target
                rss = float(np.dot(res, res))
            else:
                sub = design[:, idx]
                c_sub, *_ = np.linalg.lstsq(sub, self.target, rcond=None)
                if np.any(c_sub[: len(active_nn)] < -1e-12):
                    continue
                c_sub[: len(active_nn)] = np.maximum(c_sub[: len(active_nn)], 0.0)
                res = self.target - sub @ c_sub
                rss = float(np.dot(res, res))
            if rss < best_rss:
                best_rss = rss
                best_res = res
        return best_res if best_res is not None else self.target.copy()


def _estimate_initial_j1(
    spectra: Sequence[LoadedSpectrum],
    *,
    zc: float,
    subtracted: bool,
) -> float:
    """Fast scale-invariant initial J1 estimate from rough magnetic peak maxima."""
    ratios = []
    q_hk = np.array([[sp.h, sp.k] for sp in spectra], dtype=float)
    w_unit = dispersion_j1j2(q_hk, 1.0, 0.0, zc=zc)
    for sp, wu in zip(spectra, w_unit):
        x = sp.scan.loss_mev
        y = sp.scan.intensity
        lo = 10.0 if subtracted else max(25.0, 0.65 * sp.scan.resolution_fwhm_mev)
        mask = x >= lo
        if not np.any(mask):
            mask = x > 0
        if not np.any(mask):
            continue
        e_pk = float(x[mask][int(np.argmax(y[mask]))])
        if wu > 0.25 and e_pk > 10.0:
            ratios.append(e_pk / float(wu))
    if not ratios:
        return 60.0
    return float(np.clip(np.median(ratios), 8.0, 260.0))


def _estimate_initial_gap(
    spectra: Sequence[LoadedSpectrum],
    *,
    j1_est: float,
    zc: float,
    subtracted: bool,
) -> float:
    """Estimate rough low-q energy excess for initializing Delta / J_perp."""
    q_hk = np.array([[sp.h, sp.k] for sp in spectra], dtype=float)
    w_2d = dispersion_j1j2(q_hk, j1_est, 0.0, zc=zc)
    excess_sq = []
    for sp, w2 in zip(spectra, w_2d):
        if math.hypot(sp.h, sp.k) > 0.18:
            continue
        x = sp.scan.loss_mev
        y = sp.scan.intensity
        lo = 10.0 if subtracted else max(25.0, 0.65 * sp.scan.resolution_fwhm_mev)
        mask = x >= lo
        if not np.any(mask):
            continue
        e_pk = float(x[mask][int(np.argmax(y[mask]))])
        if e_pk > w2:
            excess_sq.append(max(0.0, e_pk * e_pk - float(w2) * float(w2)))
    if not excess_sq:
        return 25.0
    return float(np.clip(math.sqrt(float(np.median(excess_sq))), 8.0, 120.0))


def _local_param_stderr(
    opt: Any,
    param_names: Sequence[str],
    transform_fn: Callable[[np.ndarray], np.ndarray],
    *,
    dof: int,
    has_uncertainties: bool,
    scale: float,
) -> dict[str, float | None]:
    """Compute local 1-sigma uncertainties via SVD delta method; None if ill-conditioned."""
    jac = opt.jac
    if hasattr(jac, "toarray"):
        jac = jac.toarray()
    jac = np.asarray(jac, dtype=float)
    if jac.ndim != 2 or jac.shape[1] == 0 or not np.isfinite(jac).all():
        return {name: None for name in param_names}
    col_scale = np.linalg.norm(jac, axis=0)
    col_scale[col_scale == 0] = 1.0
    try:
        _, svals, vt = np.linalg.svd(jac / col_scale, full_matrices=False)
    except np.linalg.LinAlgError:
        return {name: None for name in param_names}
    if svals.size == 0 or svals[0] <= 0 or svals[-1] <= 1e-7 * svals[0]:
        return {name: None for name in param_names}
    inv = (vt.T / svals) / col_scale[:, None]
    # opt residuals were divided by `scale`; restore raw / weighted variance scale.
    inv = inv / scale
    if not has_uncertainties and dof > 0:
        inv = inv * math.sqrt(max(2.0 * float(opt.cost) * scale * scale / dof, 0.0))

    x0 = np.asarray(opt.x, dtype=float)
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(x0), 1.0)
    f0 = transform_fn(x0)
    deriv = np.zeros((len(f0), len(x0)), dtype=float)
    for j in range(len(x0)):
        d = np.zeros_like(x0)
        d[j] = steps[j]
        try:
            fp = transform_fn(x0 + d)
            fm = transform_fn(x0 - d)
            deriv[:, j] = (fp - fm) / (2.0 * steps[j])
        except ValueError:
            deriv[:, j] = (transform_fn(x0 + d) - f0) / steps[j]
    cov = (deriv @ inv) @ (deriv @ inv).T
    diag = np.diag(cov)
    out: dict[str, float | None] = {}
    for name, var in zip(param_names, diag):
        out[name] = float(math.sqrt(var)) if (math.isfinite(var) and var >= 0) else None
    return out


def _fit_joint_model(
    spectra: Sequence[LoadedSpectrum],
    *,
    fit_name: str,
    model_kind: str,
    initial_params: dict[str, float],
    zc: float = 1.18,
    damping: str = "constant",
    background_order: int = -1,
    elastic_hwhm_mev: float | None = None,
    energy_shift_mev: float = 0.0,
    fixed_j2_mev: float | None = None,
    fixed_jperp_mev: float | None = None,
    gamma_bounds: tuple[float, float] = (2.0, 280.0),
    max_nfev: int = 120,
    ftol: float = 1e-6,
    xtol: float = 1e-6,
) -> ModelFitSummary:
    """Fast joint DHO-dispersion fitter supporting 2D J1-J2, 3D J1-J2-J_perp-Delta, and sparse per-q damping."""
    n = len(spectra)
    workspaces = [
        _ScanWorkspace(
            sp.scan,
            background_order=background_order,
            elastic_hwhm_mev=elastic_hwhm_mev,
            energy_shift_mev=energy_shift_mev,
        )
        for sp in spectra
    ]
    has_uncertainties = all(ws.has_sigma for ws in workspaces)
    q_hkl = np.array([[sp.h, sp.k, sp.l_rlu] for sp in spectra], dtype=float)

    unique_q: dict[tuple[float, float, float], int] = {}
    q_groups = np.array(
        [unique_q.setdefault((round(sp.h, 6), round(sp.k, 6), round(sp.l_rlu, 6)), len(unique_q)) for sp in spectra],
        dtype=int,
    )
    n_groups = len(unique_q)

    g_init = float(np.clip(initial_params.get("gamma_mev", 60.0), gamma_bounds[0] + 0.5, gamma_bounds[1] - 0.5))
    j1_init = float(np.clip(initial_params.get("j1_mev", 60.0), 3.0, 450.0))
    j2_init = float(initial_params.get("j2_mev", 0.0))
    ratio_init = float(np.clip(j2_init / max(j1_init, 1.0), -0.85, 0.44))
    jp_init = float(np.clip(initial_params.get("jperp_mev", 4.0), 0.0, 120.0))
    delta_init = float(np.clip(initial_params.get("delta_mev", 20.0), 0.0, 250.0))

    # Build dispersion coordinate mapping and physical parameter transform.
    if model_kind == "j1j2":
        disp_names = ["j1_mev", "j2_mev"]
        x0_disp = [j1_init, ratio_init]
        lo_disp = [1.0, -0.95]
        hi_disp = [500.0, 0.47]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2(q_hkl[:, :2], pd[0], pd[0] * pd[1], zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {"j1_mev": float(pd[0]), "j2_mev": float(pd[0] * pd[1])}

    elif model_kind == "j1j2_null":
        disp_names = ["j1_mev"]
        x0_disp = [j1_init]
        lo_disp = [1.0]
        hi_disp = [500.0]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2(q_hkl[:, :2], pd[0], 0.0, zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {"j1_mev": float(pd[0]), "j2_mev": 0.0}

    elif model_kind == "j1j2_fixed_j2":
        assert fixed_j2_mev is not None
        fj2 = float(fixed_j2_mev)
        j1_lo = max(2.0, 2.0 * fj2 + 2.0)
        disp_names = ["j1_mev"]
        x0_disp = [max(j1_lo + 1.0, j1_init)]
        lo_disp = [j1_lo]
        hi_disp = [500.0]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2(q_hkl[:, :2], pd[0], fj2, zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {"j1_mev": float(pd[0]), "j2_mev": fj2}

    elif model_kind == "j1j2jperp_mixed":
        disp_names = ["j1_mev", "j2_mev", "jperp_mev", "delta_mev"]
        x0_disp = [j1_init, ratio_init, jp_init, delta_init]
        lo_disp = [1.0, -0.95, 0.0, 0.0]
        hi_disp = [500.0, 0.47, 150.0, 300.0]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2jperp(q_hkl, pd[0], pd[0] * pd[1], pd[2], pd[3], zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {
                "j1_mev": float(pd[0]),
                "j2_mev": float(pd[0] * pd[1]),
                "jperp_mev": float(pd[2]),
                "delta_mev": float(pd[3]),
            }

    elif model_kind == "j1j2jperp_pure_jperp":
        disp_names = ["j1_mev", "j2_mev", "jperp_mev"]
        x0_disp = [j1_init, ratio_init, max(jp_init, 0.5)]
        lo_disp = [1.0, -0.95, 0.0]
        hi_disp = [500.0, 0.47, 150.0]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2jperp(q_hkl, pd[0], pd[0] * pd[1], pd[2], 0.0, zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {
                "j1_mev": float(pd[0]),
                "j2_mev": float(pd[0] * pd[1]),
                "jperp_mev": float(pd[2]),
                "delta_mev": 0.0,
            }

    elif model_kind == "j1j2jperp_pure_delta":
        disp_names = ["j1_mev", "j2_mev", "delta_mev"]
        x0_disp = [j1_init, ratio_init, max(delta_init, 1.0)]
        lo_disp = [1.0, -0.95, 0.0]
        hi_disp = [500.0, 0.47, 300.0]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2jperp(q_hkl, pd[0], pd[0] * pd[1], 0.0, pd[2], zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {
                "j1_mev": float(pd[0]),
                "j2_mev": float(pd[0] * pd[1]),
                "jperp_mev": 0.0,
                "delta_mev": float(pd[2]),
            }

    elif model_kind == "j1j2jperp_fixed_jperp":
        assert fixed_jperp_mev is not None
        fjp = max(0.0, float(fixed_jperp_mev))
        disp_names = ["j1_mev", "j2_mev", "delta_mev"]
        x0_disp = [j1_init, ratio_init, delta_init]
        lo_disp = [1.0, -0.95, 0.0]
        hi_disp = [500.0, 0.47, 300.0]

        def disp_eval(pd: np.ndarray) -> np.ndarray:
            return dispersion_j1j2jperp(q_hkl, pd[0], pd[0] * pd[1], fjp, pd[2], zc=zc)

        def disp_phys(pd: np.ndarray) -> dict[str, float]:
            return {
                "j1_mev": float(pd[0]),
                "j2_mev": float(pd[0] * pd[1]),
                "jperp_mev": fjp,
                "delta_mev": float(pd[2]),
            }
    else:
        raise ValueError(f"Unknown internal model_kind '{model_kind}'.")

    n_disp = len(x0_disp)
    if damping == "constant":
        x0_g = [g_init]
        lo_g = [gamma_bounds[0]]
        hi_g = [gamma_bounds[1]]
        n_g = 1
    elif damping == "per_q":
        x0_g = [g_init] * n_groups
        lo_g = [gamma_bounds[0]] * n_groups
        hi_g = [gamma_bounds[1]] * n_groups
        n_g = n_groups
    else:
        raise ValueError(f"Unsupported damping mode '{damping}'.")

    x0 = np.asarray(x0_disp + x0_g, dtype=float)
    lo = np.asarray(lo_disp + lo_g, dtype=float)
    hi = np.asarray(hi_disp + hi_g, dtype=float)
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)

    lengths = [len(ws.x) for ws in workspaces]
    offsets = np.cumsum([0] + lengths)
    total_bins = int(offsets[-1])
    n_local_total = sum(ws.n_local for ws in workspaces)
    dof = max(1, total_bins - n_local_total - len(x0))

    scale = 1.0 if has_uncertainties else (max(float(np.max(np.abs(ws.y))) for ws in workspaces) or 1.0)
    y_norm = math.sqrt(sum(float(np.dot(ws.y, ws.y)) for ws in workspaces)) or 1.0

    # Exploit block-diagonal sparsity when damping is per_q (10-15x faster Jacobians!).
    jac_sparsity = None
    if damping == "per_q":
        sp_mat = lil_matrix((total_bins, len(x0)), dtype=int)
        for c in range(n_disp):
            sp_mat[:, c] = 1
        for i, grp in enumerate(q_groups):
            sp_mat[offsets[i] : offsets[i + 1], n_disp + int(grp)] = 1
        jac_sparsity = sp_mat

    def eval_residuals(p: np.ndarray) -> np.ndarray:
        w0s = disp_eval(p[:n_disp])
        w0s = np.maximum(w0s, 1.0)
        gs = np.full(n, p[n_disp], dtype=float) if n_g == 1 else p[n_disp:][q_groups]
        parts = [ws.weighted_residual(float(w0), float(g)) for ws, w0, g in zip(workspaces, w0s, gs)]
        return np.concatenate(parts) / scale

    opt = least_squares(
        eval_residuals,
        x0,
        bounds=(lo, hi),
        x_scale="jac",
        jac="2-point",
        jac_sparsity=jac_sparsity,
        ftol=ftol,
        xtol=xtol,
        gtol=ftol,
        max_nfev=max_nfev,
    )

    p_best = opt.x
    phys = disp_phys(p_best[:n_disp])
    w0_best = disp_eval(p_best[:n_disp])
    g_best = np.full(n, float(p_best[n_disp])) if n_g == 1 else p_best[n_disp:][q_groups]
    phys["gamma_mev"] = float(np.median(g_best))

    weighted_res = opt.fun * scale
    rss = float(np.dot(weighted_res, weighted_res))
    raw_res_parts = [
        ws.weighted_residual(float(w0), float(g)) * ws.sigma
        for ws, w0, g in zip(workspaces, np.maximum(w0_best, 1.0), g_best)
    ]
    raw_res = np.concatenate(raw_res_parts)
    rms_res = float(math.sqrt(float(np.mean(raw_res**2))))
    norm_l2 = float(np.linalg.norm(raw_res) / y_norm)

    issues: list[str] = []
    if not opt.success:
        issues.append(f"NON_CONVERGED: {opt.message}")
    if np.any(opt.active_mask[:n_disp]):
        issues.append("dispersion_parameter_on_bound")

    # Compute local uncertainties for dispersion parameters (+ shared gamma when constant).
    se_names = list(disp_names) + (["gamma_mev"] if n_g == 1 else [])

    def _se_transform(p_vec: np.ndarray) -> np.ndarray:
        d_map = disp_phys(p_vec[:n_disp])
        vals = [d_map[k] for k in disp_names]
        if n_g == 1:
            vals.append(float(p_vec[n_disp]))
        return np.asarray(vals, dtype=float)

    stderr = _local_param_stderr(
        opt,
        se_names,
        _se_transform,
        dof=dof,
        has_uncertainties=has_uncertainties,
        scale=scale,
    )
    if (not stderr) or any(v is None or not math.isfinite(v) for v in stderr.values()):
        issues.append("ILL_CONDITIONED_COVARIANCE")

    return ModelFitSummary(
        name=fit_name,
        model="j1j2" if model_kind.startswith("j1j2") and "jperp" not in model_kind else "j1j2jperp",
        params=phys,
        stderr=stderr,
        rss=rss,
        dof=dof,
        reduced_chi2=(rss / dof) if has_uncertainties else None,
        rms_residual=rms_res,
        normalized_l2=norm_l2,
        omega0_mev=[float(v) for v in w0_best],
        gamma_mev=[float(v) for v in g_best],
        converged=bool(opt.success),
        nfev=int(opt.nfev),
        issues=issues,
    )


def _estimate_single_spectrum_init(
    sp: LoadedSpectrum,
    *,
    subtracted: bool,
) -> tuple[float, float]:
    """Scan-local heuristic initial guess (omega0, gamma) using ONLY this single spectrum."""
    x = sp.scan.loss_mev
    y = sp.scan.intensity
    res = max(float(sp.scan.resolution_fwhm_mev), 10.0)
    lo = 10.0 if subtracted else max(25.0, 0.65 * res)
    mask = x >= lo
    if not np.any(mask):
        mask = x > 0
    if not np.any(mask):
        return 95.0, 50.0
    xm = x[mask]
    ym = y[mask]
    pk_idx = int(np.argmax(ym))
    w_init = float(np.clip(float(xm[pk_idx]), 12.0, 340.0))
    # Estimate rough intrinsic width from FWHM above half-maximum minus instrument FWHM.
    y_max = float(ym[pk_idx])
    y_min = float(np.min(ym))
    half = y_min + 0.5 * (y_max - y_min)
    above = xm[ym >= half]
    if len(above) >= 2:
        obs_fwhm = float(above[-1] - above[0])
        g_est = 0.5 * math.sqrt(max(obs_fwhm**2 - res**2, 100.0))
        g_init = float(np.clip(g_est, 12.0, 160.0))
    else:
        g_init = 50.0
    return w_init, g_init


def _extract_individual_poles(
    spectra: Sequence[LoadedSpectrum],
    *,
    background_order: int,
    elastic_hwhm_mev: float | None,
    subtracted: bool = True,
    initial_omega: Sequence[float] | None = None,
    initial_gamma: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit each spectrum independently to extract (omega0_i, gamma_i, omega0_se_i, converged_i)."""
    poles = np.zeros(len(spectra), dtype=float)
    gammas = np.zeros(len(spectra), dtype=float)
    pole_ses = np.full(len(spectra), np.nan, dtype=float)
    converged_mask = np.zeros(len(spectra), dtype=bool)

    for i, sp in enumerate(spectra):
        ws = _ScanWorkspace(
            sp.scan,
            background_order=background_order,
            elastic_hwhm_mev=elastic_hwhm_mev,
        )
        scale = 1.0 if ws.has_sigma else (float(np.max(np.abs(ws.y))) or 1.0)
        w_loc, g_loc = _estimate_single_spectrum_init(sp, subtracted=subtracted)
        w_init = float(initial_omega[i]) if initial_omega is not None else w_loc
        w_init = float(np.clip(w_init, 10.0, 340.0))
        g_init = float(initial_gamma) if initial_gamma is not None else g_loc
        g_init = float(np.clip(g_init, 5.0, 240.0))

        def r_one(p: np.ndarray) -> np.ndarray:
            return ws.weighted_residual(float(p[0]), float(p[1])) / scale

        opt = least_squares(
            r_one,
            [w_init, g_init],
            bounds=([5.0, 2.0], [450.0, 280.0]),
            x_scale="jac",
            jac="2-point",
            ftol=1e-5,
            xtol=1e-5,
            max_nfev=60,
        )
        poles[i] = float(opt.x[0])
        gammas[i] = float(opt.x[1])
        converged_mask[i] = bool(opt.success and math.isfinite(poles[i]))
        dof_i = max(1, len(ws.x) - ws.n_local - 2)
        se_map = _local_param_stderr(
            opt,
            ["omega0_mev", "gamma_mev"],
            lambda v: np.asarray(v, dtype=float),
            dof=dof_i,
            has_uncertainties=ws.has_sigma,
            scale=scale,
        )
        if se_map["omega0_mev"] is not None:
            pole_ses[i] = float(se_map["omega0_mev"])
    return poles, gammas, pole_ses, converged_mask


def _fit_two_step_dispersion(
    spectra: Sequence[LoadedSpectrum],
    poles: np.ndarray,
    pole_ses: np.ndarray,
    *,
    model: str,
    zc: float,
    initial_params: dict[str, float],
    background_order: int,
    elastic_hwhm_mev: float | None,
) -> AssumptionFitRow:
    """Traditional 2-step fit: fit dispersion curve directly to extracted per-q poles."""
    q_hkl = np.array([[sp.h, sp.k, sp.l_rlu] for sp in spectra], dtype=float)
    valid_se = np.isfinite(pole_ses) & (pole_ses > 0.5) & (pole_ses < 150.0)
    weights = 1.0 / np.where(valid_se, pole_ses, np.nanmedian(pole_ses[valid_se]) if np.any(valid_se) else 5.0)
    weights = weights / (float(np.mean(weights)) or 1.0)

    j1_0 = float(np.clip(initial_params.get("j1_mev", 60.0), 3.0, 400.0))
    ratio_0 = float(np.clip(initial_params.get("j2_mev", 0.0) / max(j1_0, 1.0), -0.85, 0.44))

    if model == "j1j2":
        def res2(p: np.ndarray) -> np.ndarray:
            return (dispersion_j1j2(q_hkl[:, :2], p[0], p[0] * p[1], zc=zc) - poles) * weights

        opt = least_squares(res2, [j1_0, ratio_0], bounds=([1.0, -0.95], [500.0, 0.47]), x_scale="jac")
        j1_fit = float(opt.x[0])
        j2_fit = float(opt.x[0] * opt.x[1])
        jp_fit = None
        delta_fit = None
        pred_w0 = dispersion_j1j2(q_hkl[:, :2], j1_fit, j2_fit, zc=zc)
    else:
        jp_0 = float(np.clip(initial_params.get("jperp_mev", 4.0), 0.0, 120.0))
        d_0 = float(np.clip(initial_params.get("delta_mev", 20.0), 0.0, 250.0))

        def res3(p: np.ndarray) -> np.ndarray:
            return (dispersion_j1j2jperp(q_hkl, p[0], p[0] * p[1], p[2], p[3], zc=zc) - poles) * weights

        opt = least_squares(
            res3,
            [j1_0, ratio_0, jp_0, d_0],
            bounds=([1.0, -0.95, 0.0, 0.0], [500.0, 0.47, 150.0, 300.0]),
            x_scale="jac",
        )
        j1_fit = float(opt.x[0])
        j2_fit = float(opt.x[0] * opt.x[1])
        jp_fit = float(opt.x[2])
        delta_fit = float(opt.x[3])
        pred_w0 = dispersion_j1j2jperp(q_hkl, j1_fit, j2_fit, jp_fit, delta_fit, zc=zc)

    # Evaluate implied spectral RSS at the 2-step dispersion poles (using baseline gamma).
    g_nom = float(initial_params.get("gamma_mev", 60.0))
    workspaces = [
        _ScanWorkspace(sp.scan, background_order=background_order, elastic_hwhm_mev=elastic_hwhm_mev)
        for sp in spectra
    ]
    has_sig = all(ws.has_sigma for ws in workspaces)
    w_res = np.concatenate([ws.weighted_residual(float(max(w0, 1.0)), g_nom) for ws, w0 in zip(workspaces, pred_w0)])
    raw_res = np.concatenate(
        [ws.weighted_residual(float(max(w0, 1.0)), g_nom) * ws.sigma for ws, w0 in zip(workspaces, pred_w0)]
    )
    y_norm = math.sqrt(sum(float(np.dot(ws.y, ws.y)) for ws in workspaces)) or 1.0
    rss = float(np.dot(w_res, w_res))
    dof = max(1, sum(len(ws.x) - ws.n_local for ws in workspaces) - (2 if model == "j1j2" else 4))
    pole_rmse = float(math.sqrt(float(np.mean((pred_w0 - poles) ** 2))))

    return AssumptionFitRow(
        assumption="two_step_pole_dispersion",
        status="ok" if opt.success else "nonconverged",
        damping="per_q_step1",
        background_order=background_order,
        energy_shift_mev=0.0,
        n_scans=len(spectra),
        j1_mev=j1_fit,
        j2_mev=j2_fit,
        jperp_mev=jp_fit,
        delta_mev=delta_fit,
        gamma_mev=g_nom,
        rss=rss,
        dof=dof,
        reduced_chi2=(rss / dof) if has_sig else None,
        rms_residual=float(math.sqrt(float(np.mean(raw_res**2)))),
        normalized_l2=float(np.linalg.norm(raw_res) / y_norm),
        note=f"2-step pole fit RMSE={pole_rmse:.2f} meV",
    )


# ---------------------------------------------------------------------------
# Equivalence band & basin clustering helpers
# ---------------------------------------------------------------------------


def _effective_resolution_elements(spectra: Sequence[LoadedSpectrum]) -> float:
    """Count approximate resolution-independent energy elements across spectra."""
    total = 0.0
    for sp in spectra:
        span = float(np.ptp(sp.scan.loss_mev))
        fwhm = max(float(sp.scan.resolution_fwhm_mev), 5.0)
        total += max(2.0, span / fwhm)
    return max(total, 6.0)


def _equivalence_threshold(
    best_rss: float,
    dof: int,
    *,
    has_uncertainties: bool,
    n_res_elements: float,
    delta_chi2_limit: float = 4.0,
) -> tuple[float, str]:
    """Return max RSS increase considered near-equivalent to the best fit (delta_rss_max, description)."""
    if has_uncertainties:
        disp_scale = max(1.0, best_rss / max(dof, 1))
        return delta_chi2_limit * disp_scale, f"Δχ² <= {delta_chi2_limit:.1f} (dispersion-adjusted)"
    rel_tol = max(0.03, 4.0 / max(n_res_elements, 10.0))
    return best_rss * rel_tol, f"ΔRSS/RSS <= {rel_tol * 100:.1f}% (resolution-aware unweighted sensitivity)"


def _cluster_distinct_basins(
    fits: Sequence[ModelFitSummary],
    *,
    model: str,
) -> list[ModelFitSummary]:
    """Deduplicate multi-start fits into distinct parameter basins sorted by RSS."""
    ordered = sorted([f for f in fits if f.converged], key=lambda f: f.rss)
    basins: list[ModelFitSummary] = []
    for cand in ordered:
        is_new = True
        for b in basins:
            if model == "j1j2":
                if (
                    abs(cand.params["j1_mev"] - b.params["j1_mev"]) < 3.5
                    and abs(cand.params["j2_mev"] - b.params["j2_mev"]) < 2.5
                ):
                    is_new = False
                    break
            else:
                if (
                    abs(cand.params["j1_mev"] - b.params["j1_mev"]) < 4.0
                    and abs(cand.params["j2_mev"] - b.params["j2_mev"]) < 3.0
                    and abs(cand.params.get("jperp_mev", 0.0) - b.params.get("jperp_mev", 0.0)) < 2.0
                    and abs(cand.params.get("delta_mev", 0.0) - b.params.get("delta_mev", 0.0)) < 6.0
                ):
                    is_new = False
                    break
        if is_new:
            basins.append(cand)
    return basins


# ---------------------------------------------------------------------------
# Grouped momentum holdout validation
# ---------------------------------------------------------------------------


def _run_grouped_holdout(
    spectra: Sequence[LoadedSpectrum],
    *,
    model: str,
    zc: float,
    subtracted: bool,
    background_order: int,
    elastic_hwhm_mev: float | None,
    _scan_local_poles: tuple[np.ndarray, np.ndarray] | None = None,
) -> HoldoutReport:
    """Group by physical momentum (H, K, L), partition unique groups into contiguous folds, and refit leak-free.

    Every fold's training fit and every held-out single-spectrum pole extraction
    are initialized strictly from fold-local / scan-local heuristics (never from
    full-dataset baseline fits), and identical physical momenta never appear in
    both training and validation.
    """
    min_train = 2 if model == "j1j2" else 3

    # Group scans strictly by physical momentum (round(H, 4), round(K, 4), round(L, 4)).
    q_to_indices: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    for i, sp in enumerate(spectra):
        q_key = (round(float(sp.h), 4), round(float(sp.k), 4), round(float(sp.l_rlu), 4))
        q_to_indices[q_key].append(i)

    def _group_sort_key(q_key: tuple[float, float, float]) -> tuple[int, float, float]:
        h_v, k_v, l_v = q_key
        az = int(round(math.degrees(math.atan2(k_v, h_v)) / 10.0))
        qpar = math.hypot(h_v, k_v)
        return (az, qpar, l_v)

    ordered_groups = sorted(q_to_indices.keys(), key=_group_sort_key)
    n_unique = len(ordered_groups)
    if n_unique < min_train + 1:
        return HoldoutReport(
            n_folds=0,
            n_evaluated_scans=0,
            mean_pole_mae_mev=None,
            max_pole_mae_mev=None,
            mean_normalized_l2=None,
            folds=[],
            skipped_reason=(
                f"Need at least {min_train + 1} unique physical momenta for grouped holdout "
                f"validation (got {n_unique})."
            ),
        )

    if n_unique >= 6:
        n_folds = 3
    elif n_unique - math.ceil(n_unique / 2) >= min_train:
        n_folds = 2
    else:
        n_folds = n_unique

    group_blocks: list[list[tuple[float, float, float]]] = [
        [ordered_groups[int(idx)] for idx in blk]
        for blk in np.array_split(np.arange(n_unique), n_folds)
        if len(blk) > 0
    ]

    model_kind = "j1j2" if model == "j1j2" else "j1j2jperp_mixed"
    folds: list[HoldoutFoldResult] = []
    all_abs_err: list[float] = []
    all_l2: list[float] = []

    for fold_idx, test_groups in enumerate(group_blocks, 1):
        test_q_set = set(test_groups)
        train_groups = [g for g in ordered_groups if g not in test_q_set]
        if len(train_groups) < min_train:
            continue
        assert test_q_set.isdisjoint(train_groups), "Physical momentum overlap between train and validation!"

        test_idx = [i for grp in test_groups for i in q_to_indices[grp]]
        train_idx = [i for grp in train_groups for i in q_to_indices[grp]]
        train_spectra = [spectra[i] for i in train_idx]
        test_spectra = [spectra[i] for i in test_idx]

        # Strictly fold-local initial guess (NO leakage from full-dataset baseline_fit!).
        j1_fold = _estimate_initial_j1(train_spectra, zc=zc, subtracted=subtracted)
        if model == "j1j2":
            fold_init = {"j1_mev": j1_fold, "j2_mev": 0.0, "gamma_mev": 55.0}
        else:
            gap_fold = _estimate_initial_gap(train_spectra, j1_est=j1_fold, zc=zc, subtracted=subtracted)
            jp_fold = float(np.clip((gap_fold / max(zc, 0.5)) ** 2 / max(8.0 * j1_fold, 1.0), 0.5, 40.0))
            fold_init = {
                "j1_mev": j1_fold,
                "j2_mev": 0.0,
                "jperp_mev": jp_fold,
                "delta_mev": 0.5 * gap_fold,
                "gamma_mev": 55.0,
            }

        tr_fit = _fit_joint_model(
            train_spectra,
            fit_name=f"holdout_fold_{fold_idx}",
            model_kind=model_kind,
            initial_params=fold_init,
            zc=zc,
            damping="constant",
            background_order=background_order,
            elastic_hwhm_mev=elastic_hwhm_mev,
            max_nfev=80,
            ftol=1e-5,
            xtol=1e-5,
        )

        # Extract held-out single-spectrum poles strictly from scan-local heuristics!
        if _scan_local_poles is not None:
            all_poles_loc, all_conv_loc = _scan_local_poles
            ho_poles = np.asarray([all_poles_loc[i] for i in test_idx], dtype=float)
            ho_conv = np.asarray([all_conv_loc[i] for i in test_idx], dtype=bool)
        else:
            ho_poles, _ho_gammas, _ho_ses, ho_conv = _extract_individual_poles(
                test_spectra,
                background_order=background_order,
                elastic_hwhm_mev=elastic_hwhm_mev,
                subtracted=subtracted,
                initial_omega=None,
                initial_gamma=None,
            )

        q_test = np.array([[sp.h, sp.k, sp.l_rlu] for sp in test_spectra], dtype=float)
        if model == "j1j2":
            pred_w0 = dispersion_j1j2(q_test[:, :2], tr_fit.params["j1_mev"], tr_fit.params["j2_mev"], zc=zc)
        else:
            pred_w0 = dispersion_j1j2jperp(
                q_test,
                tr_fit.params["j1_mev"],
                tr_fit.params["j2_mev"],
                tr_fit.params.get("jperp_mev", 0.0),
                tr_fit.params.get("delta_mev", 0.0),
                zc=zc,
            )

        valid_pairs = [
            (sp.scan_id, abs(float(pw) - float(op)))
            for sp, pw, op, ok in zip(test_spectra, pred_w0, ho_poles, ho_conv)
            if ok and math.isfinite(float(pw)) and math.isfinite(float(op))
        ]
        valid_count = len(valid_pairs)
        if valid_pairs:
            fold_mae: float | None = float(np.mean([err for _, err in valid_pairs]))
            worst_scan_id, worst_err = max(valid_pairs, key=lambda pair: pair[1])
            worst_scan_error_mev: float | None = float(worst_err)
            all_abs_err.extend(err for _, err in valid_pairs)
        else:
            fold_mae = None
            worst_scan_id = None
            worst_scan_error_mev = None

        g_tr = float(tr_fit.params["gamma_mev"])
        raw_res_list = []
        y_list = []
        for sp, pw in zip(test_spectra, pred_w0):
            ws = _ScanWorkspace(sp.scan, background_order=background_order, elastic_hwhm_mev=elastic_hwhm_mev)
            raw_res_list.append(ws.weighted_residual(float(max(pw, 1.0)), g_tr) * ws.sigma)
            y_list.append(ws.y)
        raw_cat = np.concatenate(raw_res_list)
        y_cat = np.concatenate(y_list)
        fold_l2 = float(np.linalg.norm(raw_cat) / (float(np.linalg.norm(y_cat)) or 1.0))
        all_l2.append(fold_l2)

        folds.append(
            HoldoutFoldResult(
                fold=fold_idx,
                held_out_ids=[sp.scan_id for sp in test_spectra],
                n_train=len(train_idx),
                n_holdout=len(test_idx),
                pole_mae_mev=fold_mae,
                normalized_l2=fold_l2,
                train_params=tr_fit.params,
                converged=tr_fit.converged,
                train_ids=[sp.scan_id for sp in train_spectra],
                valid_holdout_count=valid_count,
                worst_scan_id=worst_scan_id,
                worst_scan_error_mev=worst_scan_error_mev,
            )
        )

    if not folds:
        return HoldoutReport(
            n_folds=0,
            n_evaluated_scans=0,
            mean_pole_mae_mev=None,
            max_pole_mae_mev=None,
            mean_normalized_l2=None,
            folds=[],
            skipped_reason="Insufficient distinct momentum blocks for holdout validation.",
        )

    valid_fold_maes = [f.pole_mae_mev for f in folds if f.pole_mae_mev is not None]
    return HoldoutReport(
        n_folds=len(folds),
        n_evaluated_scans=len(all_abs_err),
        mean_pole_mae_mev=float(np.mean(all_abs_err)) if all_abs_err else None,
        max_pole_mae_mev=float(max(valid_fold_maes)) if valid_fold_maes else None,
        mean_normalized_l2=float(np.mean(all_l2)),
        folds=folds,
        skipped_reason=None,
    )


# ---------------------------------------------------------------------------
# Beamline-kinematics next-measurement recommendation
# ---------------------------------------------------------------------------


def recommend_discriminating_points(
    model_a: Callable[[np.ndarray], np.ndarray],
    model_b: Callable[[np.ndarray], np.ndarray],
    *,
    label_a: str = "model_a",
    label_b: str = "model_b",
    incident_ev: float = 847.5,
    a_ang: float = 3.86,
    c_ang: float = 3.27,
    min_grazing_deg: float = 10.0,
    two_theta_range: tuple[float, float] = (17.0, 163.0),
    current_two_theta_deg: float | None = None,
    measured_q_hkl: Sequence[tuple[float, float, float]] = (),
    grazing_exit: bool = True,
    two_theta_change_cost: float = 0.25,
    top_k: int = 8,
    min_q_spacing: float = 0.025,
) -> list[DiscriminatingPoint]:
    """Search reachable (H, K, L, 2theta, alpha) points and rank by |ΔE_0(q)| / cost.

    Strictly enforces real soft X-ray RIXS Ewald-sphere kinematics at `incident_ev`
    and rejects every geometry whose incidence or exit grazing angle falls below
    `min_grazing_deg`.
    """
    tth_lo, tth_hi = float(two_theta_range[0]), float(two_theta_range[1])
    if not (math.isfinite(tth_lo) and math.isfinite(tth_hi) and 0.0 < tth_lo <= tth_hi <= 180.0):
        raise ValueError("two_theta_range must contain finite bounds satisfying 0 < lo <= hi <= 180.")
    if not (math.isfinite(min_grazing_deg) and 0.0 <= float(min_grazing_deg) < 90.0):
        raise ValueError("min_grazing_deg must be finite and in [0, 90).")
    if not (
        math.isfinite(incident_ev)
        and math.isfinite(a_ang)
        and math.isfinite(c_ang)
        and float(incident_ev) > 0.0
        and float(a_ang) > 0.0
        and float(c_ang) > 0.0
    ):
        raise ValueError("incident_ev, a_ang, and c_ang must be finite and positive.")
    if current_two_theta_deg is not None and not (
        math.isfinite(current_two_theta_deg) and 0.0 < float(current_two_theta_deg) <= 180.0
    ):
        raise ValueError("current_two_theta_deg must be finite and in (0, 180].")
    if int(top_k) < 0:
        raise ValueError("top_k must be a nonnegative integer.")
    if int(top_k) == 0:
        return []

    # Detect whether competing models depend on out-of-plane L.
    probe = np.array([[0.08, 0.0, 0.15], [0.08, 0.0, 0.45]], dtype=float)
    diff_l = abs(float(model_a(probe)[0] - model_a(probe)[1])) + abs(float(model_b(probe)[0] - model_b(probe)[1]))
    l_sensitive = diff_l > 1e-4

    # Construct candidate (H, K) high-symmetry grid (avoiding specular/Goldstone (0, 0)).
    h0_vals = [0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.24, 0.28, 0.32, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50]
    hh_vals = [0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.32, 0.35]
    hk_grid = [(h, 0.0) for h in h0_vals] + [(h, h) for h in hh_vals]

    tth_start = math.ceil(tth_lo / 5.0) * 5.0
    tth_end = math.floor(tth_hi / 5.0) * 5.0
    tth_set = {float(t) for t in np.arange(tth_start, tth_end + 0.1, 5.0) if tth_lo <= t <= tth_hi}
    tth_set.add(tth_lo)
    tth_set.add(tth_hi)
    if current_two_theta_deg is not None and tth_lo <= current_two_theta_deg <= tth_hi:
        tth_set.add(float(current_two_theta_deg))
    tth_grid = sorted(tth_set)

    measured_arr = (
        np.asarray(measured_q_hkl, dtype=float)
        if len(measured_q_hkl) > 0
        else np.zeros((0, 3), dtype=float)
    )

    feasible_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    for h, k in hk_grid:
        if _is_2d_goldstone(h, k):
            continue
        for tt in tth_grid:
            try:
                sg = scan_geometry(
                    h,
                    k,
                    a_ang=a_ang,
                    c_ang=c_ang,
                    energy_ev=incident_ev,
                    two_theta_deg=tt,
                    grazing_exit=grazing_exit,
                )
            except ValueError:
                continue

            alpha_deg = float(sg.geometry.theta_deg)
            exit_deg = float(tt - alpha_deg)
            grazing_in_deg = min(alpha_deg, 180.0 - alpha_deg)
            grazing_out_surface = min(exit_deg, 180.0 - exit_deg)
            # Strict beamline grazing-angle safety guard on BOTH incoming and outgoing beams.
            if (
                sg.grazing_deg < min_grazing_deg - 1e-9
                or grazing_in_deg < min_grazing_deg - 1e-9
                or exit_deg < min_grazing_deg - 1e-9
                or grazing_out_surface < min_grazing_deg - 1e-9
            ):
                continue

            l_rlu = float(sg.abs_l_rlu)
            if len(measured_arr) > 0:
                dhk = np.hypot(measured_arr[:, 0] - h, measured_arr[:, 1] - k)
                if l_sensitive:
                    dl = np.abs(measured_arr[:, 2] - l_rlu)
                    if np.any((dhk < min_q_spacing - 1e-6) & (dl < 0.04 - 1e-6)):
                        continue
                else:
                    if np.any(dhk < min_q_spacing - 1e-6):
                        continue

            feasible_rows.append(
                (h, k, l_rlu, tt, alpha_deg, exit_deg, grazing_in_deg, float(sg.geometry.phi_deg))
            )

    if not feasible_rows:
        return []

    q_cand = np.array([[r[0], r[1], r[2]] for r in feasible_rows], dtype=float)
    pred_a = np.asarray(model_a(q_cand), dtype=float)
    pred_b = np.asarray(model_b(q_cand), dtype=float)
    seps = np.abs(pred_a - pred_b)

    scored = []
    for row, ea, eb, sep in zip(feasible_rows, pred_a, pred_b, seps):
        h, k, l_rlu, tt, alpha_deg, exit_deg, grazing_in_deg, phi_deg = row
        if not (math.isfinite(ea) and math.isfinite(eb) and math.isfinite(sep)):
            continue
        cost = 1.0
        if current_two_theta_deg is not None and abs(tt - current_two_theta_deg) > 1.0:
            cost += float(two_theta_change_cost)
        eff_graz = min(grazing_in_deg, min(exit_deg, 180.0 - exit_deg))
        if eff_graz < 15.0:
            cost += 0.15 * (15.0 - eff_graz) / 5.0
        score = float(sep / cost)
        scored.append((score, sep, cost, ea, eb, row))

    scored.sort(key=lambda item: (-item[0], -item[1]))

    selected: list[DiscriminatingPoint] = []
    for score, sep, cost, ea, eb, row in scored:
        h, k, l_rlu, tt, alpha_deg, exit_deg, grazing_in_deg, phi_deg = row
        # Keep top recommendations diverse in momentum / scattering angle.
        too_close = False
        for prev in selected:
            dhk = math.hypot(prev.h - h, prev.k - k)
            if l_sensitive:
                if dhk < 0.03 and abs(prev.two_theta_deg - tt) < 10.0:
                    too_close = True
                    break
            else:
                if dhk < 0.03:
                    too_close = True
                    break
        if too_close:
            continue

        if l_sensitive:
            rationale = (
                f"Shifts L to {l_rlu:.2f} r.l.u. at 2θ={tt:.0f}° (α={alpha_deg:.1f}°, exit={exit_deg:.1f}°), "
                f"separating {label_a} ({ea:.1f} meV) vs {label_b} ({eb:.1f} meV) by {sep:.1f} meV."
            )
        else:
            rationale = (
                f"High-leverage in-plane q=({h:.2f},{k:.2f}) at 2θ={tt:.0f}° (α={alpha_deg:.1f}°, exit={exit_deg:.1f}°), "
                f"separating {label_a} ({ea:.1f} meV) vs {label_b} ({eb:.1f} meV) by {sep:.1f} meV."
            )

        selected.append(
            DiscriminatingPoint(
                rank=len(selected) + 1,
                h=float(h),
                k=float(k),
                l_rlu=float(l_rlu),
                two_theta_deg=float(tt),
                alpha_deg=float(alpha_deg),
                grazing_out_deg=float(exit_deg),
                grazing_in_deg=float(grazing_in_deg),
                phi_deg=float(phi_deg),
                pred_a_mev=float(ea),
                pred_b_mev=float(eb),
                separation_mev=float(sep),
                cost=float(cost),
                score_mev_per_cost=float(score),
                label_a=label_a,
                label_b=label_b,
                rationale=rationale,
            )
        )
        if len(selected) >= top_k:
            break

    return selected


# ---------------------------------------------------------------------------
# Main Physics Conclusion Audit Engine
# ---------------------------------------------------------------------------


def _fit_to_assumption_row(
    fit: ModelFitSummary,
    *,
    assumption: str,
    damping: str,
    background_order: int,
    energy_shift_mev: float,
    n_scans: int,
    note: str = "",
) -> AssumptionFitRow:
    return AssumptionFitRow(
        assumption=assumption,
        status="ok" if fit.converged else "nonconverged",
        damping=damping,
        background_order=background_order,
        energy_shift_mev=energy_shift_mev,
        n_scans=n_scans,
        j1_mev=fit.params.get("j1_mev"),
        j2_mev=fit.params.get("j2_mev"),
        jperp_mev=fit.params.get("jperp_mev"),
        delta_mev=fit.params.get("delta_mev"),
        gamma_mev=fit.params.get("gamma_mev"),
        rss=fit.rss,
        dof=fit.dof,
        reduced_chi2=fit.reduced_chi2,
        rms_residual=fit.rms_residual,
        normalized_l2=fit.normalized_l2,
        note=note,
    )


def _dedup_sorted_grid(values: Sequence[float], tol: float = 1e-9) -> list[float]:
    """Return sorted grid values deduplicated only within floating-point equality tolerance."""
    out: list[float] = []
    for v in sorted(float(x) for x in values):
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


def _refine_profile_band_brentq(
    solved: dict[float, ModelFitSummary],
    solve_at: Callable[[float, dict[str, float]], ModelFitSummary],
    *,
    prof_min_rss: float,
    delta_rss_tol: float,
    best_val: float,
    lower_is_physical_bound: bool = False,
    maxiter: int = 12,
) -> tuple[tuple[float | None, float | None], float | None, bool, list[float]]:
    """Refine profile equivalence-band crossings via scipy.optimize.brentq on both sides of the optimum.

    Guarantees `lo <= best_val <= hi` whenever the band is defined, and returns
    `((lo, hi), width, hits_edge, refined_boundary_vals)`.
    """
    conv_items = sorted(((v, f) for v, f in solved.items() if f.converged), key=lambda kv: kv[0])
    if not conv_items:
        return (None, None), None, False, []

    target_rss = prof_min_rss + delta_rss_tol
    inside_idx = [i for i, (_, f) in enumerate(conv_items) if (f.rss - prof_min_rss) <= delta_rss_tol + 1e-12]
    if not inside_idx:
        # Fallback to global minimum converged point.
        i_min = int(np.argmin([f.rss for _, f in conv_items]))
        inside_idx = [i_min]

    i_lo, i_hi = inside_idx[0], inside_idx[-1]
    lo = float(conv_items[i_lo][0])
    hi = float(conv_items[i_hi][0])
    hits_lo = i_lo == 0 and not lower_is_physical_bound
    hits_hi = i_hi == len(conv_items) - 1
    refined_vals: list[float] = []

    def _eval_cached(x: float) -> ModelFitSummary:
        for k, f_k in solved.items():
            if abs(k - x) <= 1e-12:
                return f_k
        # Warm-start from nearest already-solved profile point.
        near_k = min(solved.keys(), key=lambda k: abs(k - x))
        f_new = solve_at(float(x), dict(solved[near_k].params))
        solved[float(x)] = f_new
        return f_new

    def _find_crossing(x_out: float, f_out: ModelFitSummary, x_in: float, f_in: ModelFitSummary) -> float:
        g_out = float(f_out.rss - target_rss)
        g_in = float(f_in.rss - target_rss)
        if g_in >= 0.0:
            return float(x_in)
        if g_out <= 0.0:
            return float(x_out)
        bracket = {"out": (float(x_out), g_out), "in": (float(x_in), g_in)}

        def g_fn(x: float) -> float:
            if abs(x - x_out) <= 1e-12:
                return g_out
            if abs(x - x_in) <= 1e-12:
                return g_in
            f_x = _eval_cached(x)
            gx = float(f_x.rss - target_rss)
            if gx > 0.0:
                if abs(x - bracket["in"][0]) < abs(bracket["out"][0] - bracket["in"][0]):
                    bracket["out"] = (float(x), gx)
            else:
                if abs(x - bracket["out"][0]) < abs(bracket["in"][0] - bracket["out"][0]):
                    bracket["in"] = (float(x), gx)
            return gx

        xa, xb = (x_out, x_in) if x_out < x_in else (x_in, x_out)
        xtol = max(2e-3, 1e-3 * abs(xb - xa))
        try:
            root = float(brentq(g_fn, xa, xb, xtol=xtol, rtol=5e-4, maxiter=maxiter))
        except (RuntimeError, ValueError):
            xo, go = bracket["out"]
            xi, gi = bracket["in"]
            denom = go - gi
            frac = float(np.clip(-gi / denom, 0.0, 1.0)) if denom > 1e-15 else 0.5
            root = float(xi + frac * (xo - xi))
        _eval_cached(root)
        return root

    if i_lo > 0:
        x_out, f_out = conv_items[i_lo - 1]
        x_in, f_in = conv_items[i_lo]
        lo = _find_crossing(x_out, f_out, x_in, f_in)
        refined_vals.append(lo)

    if i_hi < len(conv_items) - 1:
        x_in, f_in = conv_items[i_hi]
        x_out, f_out = conv_items[i_hi + 1]
        hi = _find_crossing(x_out, f_out, x_in, f_in)
        refined_vals.append(hi)

    # Guarantee the equivalence band always contains its own optimum (lo <= best_val <= hi).
    lo = min(lo, float(best_val))
    hi = max(hi, float(best_val))
    return (float(lo), float(hi)), float(hi - lo), bool(hits_lo or hits_hi), refined_vals


def audit_magnon_dataset(
    dataset: AuditDataset | str | Path,
    *,
    model: str = "j1j2",
    zc: float = 1.18,
    subtracted: bool | None = None,
    incident_ev: float | None = None,
    two_theta_deg: float | None = None,
    a_ang: float = 3.86,
    c_ang: float = 3.27,
    min_grazing_deg: float = 10.0,
    two_theta_range: tuple[float, float] | None = None,
    grazing_exit: bool = True,
    profile_points: int = 15,
    top_k: int = 8,
    deduplicate: bool = True,
    default_temperature_k: float = 30.0,
    default_resolution_mev: float = 67.0,
    default_polarization: str = "pi",
    max_reduced_chi2: float = 3.5,
    max_normalized_l2: float | None = None,
) -> AuditResult:
    """Run the full RIXS Physics Conclusion Audit on a loaded dataset or CSV/TSV file."""
    t_start = time.perf_counter()
    if model not in VALID_AUDIT_MODELS:
        raise ValueError(f"Unsupported model '{model}'. Choose from {VALID_AUDIT_MODELS}.")
    if not (math.isfinite(zc) and zc > 0):
        raise ValueError("zc must be finite and positive.")
    if not (math.isfinite(a_ang) and a_ang > 0):
        raise ValueError("a_ang must be finite and positive.")
    if not (math.isfinite(c_ang) and c_ang > 0):
        raise ValueError("c_ang must be finite and positive.")
    if not (math.isfinite(min_grazing_deg) and 0.0 <= float(min_grazing_deg) < 90.0):
        raise ValueError("min_grazing_deg must be finite and in [0, 90).")
    if incident_ev is not None and not (math.isfinite(incident_ev) and float(incident_ev) > 0.0):
        raise ValueError("incident_ev must be finite and positive.")
    if two_theta_deg is not None and not (math.isfinite(two_theta_deg) and 0.0 < float(two_theta_deg) <= 180.0):
        raise ValueError("two_theta_deg must be finite and in (0, 180].")
    if not (math.isfinite(default_temperature_k) and float(default_temperature_k) >= 0.0):
        raise ValueError("default_temperature_k must be finite and nonnegative.")
    if not (math.isfinite(default_resolution_mev) and float(default_resolution_mev) > 0.0):
        raise ValueError("default_resolution_mev must be finite and positive.")
    if int(top_k) < 0:
        raise ValueError("top_k must be a nonnegative integer.")
    if int(profile_points) < 3:
        raise ValueError("profile_points must be at least 3.")
    if not (math.isfinite(max_reduced_chi2) and float(max_reduced_chi2) > 0.0):
        raise ValueError("max_reduced_chi2 must be finite and positive.")
    if max_normalized_l2 is not None and not (math.isfinite(max_normalized_l2) and float(max_normalized_l2) > 0.0):
        raise ValueError("max_normalized_l2 must be finite and positive.")

    if not isinstance(dataset, AuditDataset):
        dataset = load_audit_spectra(
            dataset,
            deduplicate=deduplicate,
            default_temperature_k=default_temperature_k,
            default_resolution_mev=default_resolution_mev,
            default_incident_ev=incident_ev,
            default_two_theta_deg=two_theta_deg,
            default_polarization=default_polarization,
        )

    eff_incident_ev = float(
        incident_ev if incident_ev is not None else (dataset.metadata.get("incident_ev") or 847.5)
    )
    eff_two_theta = float(
        two_theta_deg if two_theta_deg is not None else (dataset.metadata.get("two_theta_deg") or 150.0)
    )
    if not (math.isfinite(eff_incident_ev) and eff_incident_ev > 0.0):
        raise ValueError("incident_ev must be finite and positive.")
    if not (math.isfinite(eff_two_theta) and 0.0 < eff_two_theta <= 180.0):
        raise ValueError("two_theta_deg must be finite and in (0, 180].")

    if two_theta_range is None:
        tth_hi_cap = min(163.0, eff_two_theta)
        eff_two_theta_range = (min(17.0, tth_hi_cap), tth_hi_cap)
    else:
        tth_lo, tth_hi = float(two_theta_range[0]), float(two_theta_range[1])
        if not (math.isfinite(tth_lo) and math.isfinite(tth_hi) and 0.0 < tth_lo <= tth_hi <= 180.0):
            raise ValueError("two_theta_range must contain finite bounds satisfying 0 < lo <= hi <= 180.")
        eff_two_theta_range = (tth_lo, tth_hi)

    eff_polarization = str(dataset.metadata.get("polarization") or default_polarization or "pi").strip() or "pi"
    eff_subtracted = dataset.hygiene.inferred_subtracted if subtracted is None else bool(subtracted)
    base_bg = -1 if eff_subtracted else 1
    base_elastic = None if eff_subtracted else 0.0

    hygiene_warnings = list(dataset.hygiene.warnings)
    working_spectra: list[LoadedSpectrum] = list(dataset.spectra)

    # Step A (B9): For 3D j1j2jperp without explicit L column, compute physical coupled L FIRST
    # before any Goldstone filtering so nonzero kinematic L is never mistaken for L=0.
    if model == "j1j2jperp" and not dataset.hygiene.has_explicit_l:
        updated: list[LoadedSpectrum] = []
        for sp in working_spectra:
            tt_sp = sp.two_theta_deg if sp.two_theta_deg is not None else eff_two_theta
            e_sp = sp.incident_ev if sp.incident_ev is not None else eff_incident_ev
            try:
                sg = scan_geometry(
                    sp.h,
                    sp.k,
                    a_ang=a_ang,
                    c_ang=c_ang,
                    energy_ev=e_sp,
                    two_theta_deg=tt_sp,
                    grazing_exit=grazing_exit,
                )
                l_calc = float(sg.abs_l_rlu)
            except ValueError:
                l_calc = sp.l_rlu
            updated.append(
                LoadedSpectrum(
                    scan_id=sp.scan_id,
                    scan=MagnonScan(
                        (sp.h, sp.k, l_calc),
                        sp.scan.loss_mev,
                        sp.scan.intensity,
                        sp.scan.resolution_fwhm_mev,
                        sp.scan.temperature_k,
                        sigma=sp.scan.sigma,
                    ),
                    h=sp.h,
                    k=sp.k,
                    l_rlu=l_calc,
                    two_theta_deg=tt_sp,
                    alpha_deg=sp.alpha_deg,
                    incident_ev=e_sp,
                    polarization=sp.polarization,
                    source_energy_unit=sp.source_energy_unit,
                )
            )
        working_spectra = updated
        hygiene_warnings.append(
            f"No explicit L column found; inferred coupled L from elastic kinematics "
            f"(E={eff_incident_ev:.1f} eV, 2θ={eff_two_theta:.1f}°, a={a_ang:.2f} Å, c={c_ang:.2f} Å)."
        )

    # Step B (B9): Filter out only true Goldstone points where ω_0 = 0 in the active model.
    # For 3D j1j2jperp, evaluate the actual 3D dispersion so (0.5, 0.5, 0) (ω_0 ≈ 62.4 meV) is NEVER excluded!
    goldstone_ids: list[str] = []
    spectra: list[LoadedSpectrum] = []
    for sp in working_spectra:
        if model == "j1j2" and _is_2d_goldstone(sp.h, sp.k):
            goldstone_ids.append(sp.scan_id)
            continue
        if model == "j1j2jperp" and _is_3d_goldstone(sp.h, sp.k, sp.l_rlu, zc=zc):
            goldstone_ids.append(sp.scan_id)
            continue
        spectra.append(sp)

    if goldstone_ids:
        hygiene_warnings.append(
            f"Excluded {len(goldstone_ids)} Goldstone momentum point(s) ({', '.join(goldstone_ids)}) "
            "where ω_0 = 0."
        )

    min_scans_needed = 2 if model == "j1j2" else 3
    if len(spectra) < min_scans_needed:
        raise ValueError(f"Model '{model}' requires at least {min_scans_needed} valid spectra (got {len(spectra)}).")

    hygiene = HygieneReport(
        raw_scan_count=dataset.hygiene.raw_scan_count,
        clean_scan_count=len(spectra),
        has_uncertainties=dataset.hygiene.has_uncertainties,
        has_explicit_l=dataset.hygiene.has_explicit_l,
        inferred_subtracted=eff_subtracted,
        energy_unit_converted_from_ev=dataset.hygiene.energy_unit_converted_from_ev,
        duplicate_groups=dataset.hygiene.duplicate_groups,
        dropped_duplicate_ids=dataset.hygiene.dropped_duplicate_ids,
        dropped_invalid_ids=dataset.hygiene.dropped_invalid_ids,
        unsorted_grid_ids=dataset.hygiene.unsorted_grid_ids,
        nonfinite_removed_rows=dataset.hygiene.nonfinite_removed_rows,
        extreme_negative_ids=dataset.hygiene.extreme_negative_ids,
        inconsistent_step_ids=dataset.hygiene.inconsistent_step_ids,
        goldstone_excluded_ids=goldstone_ids,
        warnings=hygiene_warnings,
    )

    has_uncertainties = hygiene.has_uncertainties
    n_res_elements = _effective_resolution_elements(spectra)
    j1_est = _estimate_initial_j1(spectra, zc=zc, subtracted=eff_subtracted)

    # ------------------------------------------------------------------
    # 1. Multi-start search + competing hypotheses
    # ------------------------------------------------------------------
    multistart_fits: list[ModelFitSummary] = []
    competing_fits: dict[str, ModelFitSummary] = {}

    if model == "j1j2":
        seeds = [
            ("seed_neg_j2", {"j1_mev": 0.88 * j1_est, "j2_mev": -0.22 * j1_est, "gamma_mev": 55.0}),
            ("seed_zero_j2", {"j1_mev": j1_est, "j2_mev": 0.0, "gamma_mev": 60.0}),
            ("seed_pos_j2", {"j1_mev": 1.15 * j1_est, "j2_mev": 0.22 * j1_est, "gamma_mev": 65.0}),
        ]
        for s_name, init_p in seeds:
            multistart_fits.append(
                _fit_joint_model(
                    spectra,
                    fit_name=s_name,
                    model_kind="j1j2",
                    initial_params=init_p,
                    zc=zc,
                    damping="constant",
                    background_order=base_bg,
                    elastic_hwhm_mev=base_elastic,
                )
            )
        baseline_fit = min(multistart_fits, key=lambda f: f.rss)
        null_fit = _fit_joint_model(
            spectra,
            fit_name="null_j2_zero",
            model_kind="j1j2_null",
            initial_params={"j1_mev": baseline_fit.params["j1_mev"], "gamma_mev": baseline_fit.params["gamma_mev"]},
            zc=zc,
            damping="constant",
            background_order=base_bg,
            elastic_hwhm_mev=base_elastic,
        )
        competing_fits["free_j1j2"] = baseline_fit
        competing_fits["null_j2_zero"] = null_fit
        primary_param = "j2_mev"
        profile_param = "j2_mev"
    else:
        gap_est = _estimate_initial_gap(spectra, j1_est=j1_est, zc=zc, subtracted=eff_subtracted)
        jp_est = float(np.clip((gap_est / max(zc, 0.5)) ** 2 / max(8.0 * j1_est, 1.0), 0.5, 40.0))

        pure_jperp_fit = _fit_joint_model(
            spectra,
            fit_name="pure_jperp_delta_zero",
            model_kind="j1j2jperp_pure_jperp",
            initial_params={"j1_mev": j1_est, "j2_mev": 0.0, "jperp_mev": jp_est, "gamma_mev": 55.0},
            zc=zc,
            damping="constant",
            background_order=base_bg,
            elastic_hwhm_mev=base_elastic,
        )
        pure_delta_fit = _fit_joint_model(
            spectra,
            fit_name="pure_delta_jperp_zero",
            model_kind="j1j2jperp_pure_delta",
            initial_params={"j1_mev": j1_est, "j2_mev": 0.0, "delta_mev": gap_est, "gamma_mev": 55.0},
            zc=zc,
            damping="constant",
            background_order=base_bg,
            elastic_hwhm_mev=base_elastic,
        )
        mixed_seeds = [
            (
                "seed_pure_jperp",
                {
                    "j1_mev": pure_jperp_fit.params["j1_mev"],
                    "j2_mev": pure_jperp_fit.params["j2_mev"],
                    "jperp_mev": max(pure_jperp_fit.params["jperp_mev"], 0.5),
                    "delta_mev": 2.0,
                    "gamma_mev": pure_jperp_fit.params["gamma_mev"],
                },
            ),
            (
                "seed_pure_delta",
                {
                    "j1_mev": pure_delta_fit.params["j1_mev"],
                    "j2_mev": pure_delta_fit.params["j2_mev"],
                    "jperp_mev": 0.2,
                    "delta_mev": max(pure_delta_fit.params["delta_mev"], 5.0),
                    "gamma_mev": pure_delta_fit.params["gamma_mev"],
                },
            ),
            (
                "seed_mixed",
                {
                    "j1_mev": 0.5 * (pure_jperp_fit.params["j1_mev"] + pure_delta_fit.params["j1_mev"]),
                    "j2_mev": 0.5 * (pure_jperp_fit.params["j2_mev"] + pure_delta_fit.params["j2_mev"]),
                    "jperp_mev": max(0.5 * pure_jperp_fit.params["jperp_mev"], 0.5),
                    "delta_mev": max(0.7 * pure_delta_fit.params["delta_mev"], 5.0),
                    "gamma_mev": 0.5 * (pure_jperp_fit.params["gamma_mev"] + pure_delta_fit.params["gamma_mev"]),
                },
            ),
        ]
        for s_name, init_p in mixed_seeds:
            multistart_fits.append(
                _fit_joint_model(
                    spectra,
                    fit_name=s_name,
                    model_kind="j1j2jperp_mixed",
                    initial_params=init_p,
                    zc=zc,
                    damping="constant",
                    background_order=base_bg,
                    elastic_hwhm_mev=base_elastic,
                )
            )
        mixed_best = min(multistart_fits, key=lambda f: f.rss)
        best_boundary = min((pure_jperp_fit, pure_delta_fit), key=lambda f: f.rss)
        # Parsimony on physical boundaries (Delta=0 or J_perp=0): if a nested boundary
        # model achieves the exact same RSS (within 1e-3), prefer it over an over-parameterized
        # mixed fit whose boundary parameter (e.g., Delta -> 0 where d(omega0)/d(Delta) = 0)
        # creates a structurally singular Jacobian column.
        baseline_fit = best_boundary if best_boundary.rss <= mixed_best.rss + 1e-3 else mixed_best
        competing_fits["mixed_jperp_delta"] = mixed_best
        competing_fits["pure_jperp"] = pure_jperp_fit
        competing_fits["pure_delta"] = pure_delta_fit
        primary_param = "jperp_mev"
        profile_param = "jperp_mev"

    best_rss = baseline_fit.rss
    delta_rss_tol, _tol_desc = _equivalence_threshold(
        best_rss,
        baseline_fit.dof,
        has_uncertainties=has_uncertainties,
        n_res_elements=n_res_elements,
    )
    distinct_basins = _cluster_distinct_basins(multistart_fits, model=model)
    equivalent_basins = [b for b in distinct_basins if (b.rss - best_rss) <= delta_rss_tol]

    # ------------------------------------------------------------------
    # 2. 1D profile-likelihood / sensitivity curve with exact optimum & brentq crossings
    # ------------------------------------------------------------------
    profile: list[ProfilePoint] = []
    profile_fits: list[ModelFitSummary] = []
    n_prof = max(7, int(profile_points))
    profile_band_kind = "delta_chi2_equivalence_band" if has_uncertainties else "sensitivity_equivalence_band"

    if model == "j1j2":
        b_j1 = baseline_fit.params["j1_mev"]
        b_j2 = float(baseline_fit.params["j2_mev"])
        lo_j2 = min(-0.35 * max(b_j1, 40.0), b_j2 - 14.0, -20.0)
        hi_j2 = max(0.32 * max(b_j1, 40.0), b_j2 + 14.0, 15.0)
        # ALWAYS insert exact null (0.0) and exact baseline optimum (b_j2) with no coarse skip.
        grid = _dedup_sorted_grid([*np.linspace(lo_j2, hi_j2, n_prof), 0.0, b_j2], tol=1e-9)
        idx_center = int(np.argmin([abs(v - b_j2) for v in grid]))

        def _solve_prof_j2_val(val: float, prev_params: dict[str, float]) -> ModelFitSummary:
            f = _fit_joint_model(
                spectra,
                fit_name=f"profile_j2_{val:.4f}",
                model_kind="j1j2_fixed_j2",
                initial_params=prev_params,
                zc=zc,
                damping="constant",
                background_order=base_bg,
                elastic_hwhm_mev=base_elastic,
                fixed_j2_mev=float(val),
                max_nfev=70,
                ftol=1e-6 if abs(val - b_j2) <= 1e-9 else 1e-5,
                xtol=1e-6 if abs(val - b_j2) <= 1e-9 else 1e-5,
            )
            # Never allow profile RSS at exact optimum or null to be worse than baseline / null fit.
            if abs(val - b_j2) <= 1e-9 and f.rss > baseline_fit.rss:
                return ModelFitSummary(
                    name=f.name,
                    model=f.model,
                    params=dict(baseline_fit.params),
                    stderr=dict(baseline_fit.stderr),
                    rss=baseline_fit.rss,
                    dof=f.dof,
                    reduced_chi2=(baseline_fit.rss / f.dof) if has_uncertainties else None,
                    rms_residual=baseline_fit.rms_residual,
                    normalized_l2=baseline_fit.normalized_l2,
                    omega0_mev=list(baseline_fit.omega0_mev),
                    gamma_mev=list(baseline_fit.gamma_mev),
                    converged=baseline_fit.converged,
                    nfev=f.nfev,
                    issues=list(baseline_fit.issues),
                )
            if abs(val) <= 1e-9 and f.rss > competing_fits["null_j2_zero"].rss:
                nf = competing_fits["null_j2_zero"]
                return ModelFitSummary(
                    name=f.name,
                    model=f.model,
                    params=dict(nf.params),
                    stderr=dict(nf.stderr),
                    rss=nf.rss,
                    dof=f.dof,
                    reduced_chi2=(nf.rss / f.dof) if has_uncertainties else None,
                    rms_residual=nf.rms_residual,
                    normalized_l2=nf.normalized_l2,
                    omega0_mev=list(nf.omega0_mev),
                    gamma_mev=list(nf.gamma_mev),
                    converged=nf.converged,
                    nfev=f.nfev,
                    issues=list(nf.issues),
                )
            return f

        solved_j2: dict[float, ModelFitSummary] = {}
        cur = dict(baseline_fit.params)
        for idx in range(idx_center, len(grid)):
            val = float(grid[idx])
            f = _solve_prof_j2_val(val, cur)
            solved_j2[val] = f
            cur = dict(f.params)
        cur = dict(solved_j2[float(grid[idx_center])].params)
        for idx in range(idx_center - 1, -1, -1):
            val = float(grid[idx])
            f = _solve_prof_j2_val(val, cur)
            solved_j2[val] = f
            cur = dict(f.params)

        prof_min_rss = min(best_rss, *(f.rss for f in solved_j2.values()))
        profile_band, profile_width, profile_hits_edge, refined_vals = _refine_profile_band_brentq(
            solved_j2,
            _solve_prof_j2_val,
            prof_min_rss=prof_min_rss,
            delta_rss_tol=delta_rss_tol,
            best_val=b_j2,
            lower_is_physical_bound=False,
            maxiter=12,
        )
        prof_min_rss = min(prof_min_rss, *(f.rss for f in solved_j2.values()))
        display_vals = _dedup_sorted_grid([*grid, *refined_vals], tol=1e-5)

        for val in display_vals:
            near_k = min(solved_j2.keys(), key=lambda k: abs(k - val))
            f = solved_j2[near_k]
            profile_fits.append(f)
            d_rss = max(0.0, f.rss - prof_min_rss)
            rel_inc = d_rss / max(prof_min_rss, 1e-15)
            d_chi2 = d_rss if has_uncertainties else None
            in_band = bool(
                d_rss <= delta_rss_tol * (1.0 + 1e-3)
                or (
                    profile_band[0] is not None
                    and profile_band[1] is not None
                    and (profile_band[0] - 1e-5 <= val <= profile_band[1] + 1e-5)
                )
            )
            profile.append(
                ProfilePoint(
                    scan_param="j2_mev",
                    scan_value_mev=float(val),
                    j1_mev=f.params["j1_mev"],
                    j2_mev=float(val),
                    jperp_mev=None,
                    delta_mev=None,
                    gamma_mev=f.params["gamma_mev"],
                    rss=f.rss,
                    delta_rss=d_rss,
                    rel_rss_increase=rel_inc,
                    delta_chi2=d_chi2,
                    within_equivalence_band=in_band,
                    converged=f.converged,
                )
            )
    else:
        jp_pure = float(competing_fits["pure_jperp"].params["jperp_mev"])
        jp_best = float(baseline_fit.params.get("jperp_mev", 0.0))
        hi_jp = max(1.4 * jp_pure, 1.4 * jp_best, 10.0)
        # ALWAYS insert exact null (0.0), baseline optimum (jp_best), and pure_jperp (jp_pure).
        grid = _dedup_sorted_grid(
            [*np.linspace(0.0, hi_jp, max(7, min(n_prof, 13))), 0.0, jp_best, jp_pure],
            tol=1e-9,
        )
        idx_center = int(np.argmin([abs(v - jp_best) for v in grid]))

        def _solve_prof_jp_val(val: float, prev_params: dict[str, float]) -> ModelFitSummary:
            v_clamped = max(0.0, float(val))
            f = _fit_joint_model(
                spectra,
                fit_name=f"profile_jperp_{v_clamped:.4f}",
                model_kind="j1j2jperp_fixed_jperp",
                initial_params=prev_params,
                zc=zc,
                damping="constant",
                background_order=base_bg,
                elastic_hwhm_mev=base_elastic,
                fixed_jperp_mev=v_clamped,
                max_nfev=70,
                ftol=1e-6 if abs(v_clamped - jp_best) <= 1e-9 else 1e-5,
                xtol=1e-6 if abs(v_clamped - jp_best) <= 1e-9 else 1e-5,
            )
            # Never allow profile RSS at exact optimum, 0.0, or jp_pure to be worse than known optimum.
            refs: list[ModelFitSummary] = []
            if abs(v_clamped - jp_best) <= 1e-9:
                refs.append(baseline_fit)
            if abs(v_clamped) <= 1e-9:
                refs.append(competing_fits["pure_delta"])
            if abs(v_clamped - jp_pure) <= 1e-9:
                refs.append(competing_fits["pure_jperp"])
            if refs:
                best_ref = min(refs, key=lambda r: r.rss)
                if f.rss > best_ref.rss:
                    return ModelFitSummary(
                        name=f.name,
                        model=f.model,
                        params=dict(best_ref.params),
                        stderr=dict(best_ref.stderr),
                        rss=best_ref.rss,
                        dof=f.dof,
                        reduced_chi2=(best_ref.rss / f.dof) if has_uncertainties else None,
                        rms_residual=best_ref.rms_residual,
                        normalized_l2=best_ref.normalized_l2,
                        omega0_mev=list(best_ref.omega0_mev),
                        gamma_mev=list(best_ref.gamma_mev),
                        converged=best_ref.converged,
                        nfev=f.nfev,
                        issues=list(best_ref.issues),
                    )
            return f

        solved_jp: dict[float, ModelFitSummary] = {}
        cur = dict(baseline_fit.params)
        for idx in range(idx_center, len(grid)):
            val = float(grid[idx])
            f = _solve_prof_jp_val(val, cur)
            solved_jp[val] = f
            cur = dict(f.params)
        cur = dict(solved_jp[float(grid[idx_center])].params)
        for idx in range(idx_center - 1, -1, -1):
            val = float(grid[idx])
            f = _solve_prof_jp_val(val, cur)
            solved_jp[val] = f
            cur = dict(f.params)

        prof_min_rss = min(best_rss, *(f.rss for f in solved_jp.values()))
        profile_band, profile_width, profile_hits_edge, refined_vals = _refine_profile_band_brentq(
            solved_jp,
            _solve_prof_jp_val,
            prof_min_rss=prof_min_rss,
            delta_rss_tol=delta_rss_tol,
            best_val=jp_best,
            lower_is_physical_bound=True,
            maxiter=12,
        )
        prof_min_rss = min(prof_min_rss, *(f.rss for f in solved_jp.values()))
        display_vals = _dedup_sorted_grid([*grid, *refined_vals], tol=1e-5)

        for val in display_vals:
            near_k = min(solved_jp.keys(), key=lambda k: abs(k - val))
            f = solved_jp[near_k]
            profile_fits.append(f)
            d_rss = max(0.0, f.rss - prof_min_rss)
            rel_inc = d_rss / max(prof_min_rss, 1e-15)
            d_chi2 = d_rss if has_uncertainties else None
            in_band = bool(
                d_rss <= delta_rss_tol * (1.0 + 1e-3)
                or (
                    profile_band[0] is not None
                    and profile_band[1] is not None
                    and (profile_band[0] - 1e-5 <= val <= profile_band[1] + 1e-5)
                )
            )
            profile.append(
                ProfilePoint(
                    scan_param="jperp_mev",
                    scan_value_mev=float(val),
                    j1_mev=f.params["j1_mev"],
                    j2_mev=f.params["j2_mev"],
                    jperp_mev=float(val),
                    delta_mev=f.params["delta_mev"],
                    gamma_mev=f.params["gamma_mev"],
                    rss=f.rss,
                    delta_rss=d_rss,
                    rel_rss_increase=rel_inc,
                    delta_chi2=d_chi2,
                    within_equivalence_band=in_band,
                    converged=f.converged,
                )
            )

    # ------------------------------------------------------------------
    # 3. Assumption Sensitivity Stress-Test Matrix
    # ------------------------------------------------------------------
    assumptions: list[AssumptionFitRow] = []
    joint_kind = "j1j2" if model == "j1j2" else "j1j2jperp_mixed"

    # (1) Baseline joint fit (shared damping)
    assumptions.append(
        _fit_to_assumption_row(
            baseline_fit,
            assumption="baseline_joint_constant_damping",
            damping="constant",
            background_order=base_bg,
            energy_shift_mev=0.0,
            n_scans=len(spectra),
            note="Baseline joint DHO fit with shared damping",
        )
    )

    # (2) Per-q independent damping joint fit
    perq_fit = _fit_joint_model(
        spectra,
        fit_name="per_q_independent_damping",
        model_kind=joint_kind,
        initial_params=baseline_fit.params,
        zc=zc,
        damping="per_q",
        background_order=base_bg,
        elastic_hwhm_mev=base_elastic,
        max_nfev=90,
        ftol=1e-5,
        xtol=1e-5,
    )
    assumptions.append(
        _fit_to_assumption_row(
            perq_fit,
            assumption="per_q_independent_damping",
            damping="per_q",
            background_order=base_bg,
            energy_shift_mev=0.0,
            n_scans=len(spectra),
            note="Joint fit allowing independent DHO damping per unique q",
        )
    )

    # (3) High-q subset only (|q_parallel| >= 0.20 r.l.u.)
    hi_spectra = [sp for sp in spectra if math.hypot(sp.h, sp.k) >= 0.20 - 1e-9]
    uniq_hi = {(round(sp.h, 5), round(sp.k, 5), round(sp.l_rlu, 5)) for sp in hi_spectra}
    if len(uniq_hi) >= min_scans_needed:
        hi_fit = _fit_joint_model(
            hi_spectra,
            fit_name="high_q_subset",
            model_kind=joint_kind,
            initial_params=baseline_fit.params,
            zc=zc,
            damping="constant",
            background_order=base_bg,
            elastic_hwhm_mev=base_elastic,
            max_nfev=80,
            ftol=1e-5,
            xtol=1e-5,
        )
        assumptions.append(
            _fit_to_assumption_row(
                hi_fit,
                assumption="high_q_subset_ge_0p20",
                damping="constant",
                background_order=base_bg,
                energy_shift_mev=0.0,
                n_scans=len(hi_spectra),
                note=f"Restricted to |q_parallel| >= 0.20 r.l.u. ({len(hi_spectra)} scans)",
            )
        )
    else:
        assumptions.append(
            AssumptionFitRow(
                assumption="high_q_subset_ge_0p20",
                status="skipped_insufficient_points",
                damping="constant",
                background_order=base_bg,
                energy_shift_mev=0.0,
                n_scans=len(hi_spectra),
                j1_mev=None,
                j2_mev=None,
                jperp_mev=None,
                delta_mev=None,
                gamma_mev=None,
                rss=None,
                dof=None,
                reduced_chi2=None,
                rms_residual=None,
                normalized_l2=None,
                note=f"Only {len(uniq_hi)} unique high-q point(s) available (need >= {min_scans_needed})",
            )
        )

    # (4) Traditional 2-step fit (extract individual pole per spectrum independently -> fit dispersion)
    obs_poles, obs_gammas, obs_pole_ses, _obs_conv = _extract_individual_poles(
        spectra,
        background_order=base_bg,
        elastic_hwhm_mev=base_elastic,
        subtracted=eff_subtracted,
        initial_omega=None,
        initial_gamma=None,
    )
    assumptions.append(
        _fit_two_step_dispersion(
            spectra,
            obs_poles,
            obs_pole_ses,
            model=model,
            zc=zc,
            initial_params=baseline_fit.params,
            background_order=base_bg,
            elastic_hwhm_mev=base_elastic,
        )
    )

    # (5a) Energy-zero shift perturbations (+2.0 meV and -2.0 meV)
    for shift_mev, tag in ((2.0, "energy_zero_shift_plus_2mev"), (-2.0, "energy_zero_shift_minus_2mev")):
        sh_fit = _fit_joint_model(
            spectra,
            fit_name=tag,
            model_kind=joint_kind,
            initial_params=baseline_fit.params,
            zc=zc,
            damping="constant",
            background_order=base_bg,
            elastic_hwhm_mev=base_elastic,
            energy_shift_mev=shift_mev,
            max_nfev=70,
            ftol=1e-5,
            xtol=1e-5,
        )
        assumptions.append(
            _fit_to_assumption_row(
                sh_fit,
                assumption=tag,
                damping="constant",
                background_order=base_bg,
                energy_shift_mev=shift_mev,
                n_scans=len(spectra),
                note=f"Calibrated energy-loss axis shifted by {shift_mev:+.1f} meV",
            )
        )

    # (5b) Background order variation
    bg_variants = [(0, "background_order_0"), (1, "background_order_1")] if eff_subtracted else [(0, "background_order_0")]
    for bg_ord, tag in bg_variants:
        bg_fit = _fit_joint_model(
            spectra,
            fit_name=tag,
            model_kind=joint_kind,
            initial_params=baseline_fit.params,
            zc=zc,
            damping="constant",
            background_order=bg_ord,
            elastic_hwhm_mev=base_elastic,
            max_nfev=70,
            ftol=1e-5,
            xtol=1e-5,
        )
        assumptions.append(
            _fit_to_assumption_row(
                bg_fit,
                assumption=tag,
                damping="constant",
                background_order=bg_ord,
                energy_shift_mev=0.0,
                n_scans=len(spectra),
                note=f"Polynomial background order={bg_ord} (baseline={base_bg})",
            )
        )

    # Summarize parameter spans & sign flips across valid assumption rows.
    valid_rows = [r for r in assumptions if r.status == "ok"]
    param_keys = ("j1_mev", "j2_mev") if model == "j1j2" else ("j1_mev", "j2_mev", "jperp_mev", "delta_mev")
    parameter_span: dict[str, dict[str, Any]] = {}
    for pk in param_keys:
        vals = [(r.assumption, getattr(r, pk)) for r in valid_rows if getattr(r, pk) is not None]
        if not vals:
            continue
        min_a, min_v = min(vals, key=lambda t: t[1])
        max_a, max_v = max(vals, key=lambda t: t[1])
        parameter_span[pk] = {
            "baseline": float(baseline_fit.params.get(pk, 0.0)),
            "min": float(min_v),
            "max": float(max_v),
            "span": float(max_v - min_v),
            "min_assumption": min_a,
            "max_assumption": max_a,
        }

    j2_span_info = parameter_span.get("j2_mev", {"min": 0.0, "max": 0.0, "span": 0.0})
    # Meaningful sign flip requires crossing zero by at least 1.0 meV on both sides
    # (prevents tiny +/-0.3 meV noise around true J2=0 from triggering false alarms).
    sign_flip_detected = bool(j2_span_info["min"] < -1.0 and j2_span_info["max"] > 1.0)
    if model == "j1j2":
        j1_base = max(abs(baseline_fit.params["j1_mev"]), 20.0)
        assumption_sensitive = bool(
            sign_flip_detected
            or j2_span_info["span"] > max(8.0, 0.15 * j1_base)
            or parameter_span.get("j1_mev", {}).get("span", 0.0) > max(15.0, 0.25 * j1_base)
        )
    else:
        jp_span = parameter_span.get("jperp_mev", {"span": 0.0})["span"]
        dl_span = parameter_span.get("delta_mev", {"span": 0.0})["span"]
        assumption_sensitive = bool(
            sign_flip_detected
            or jp_span > max(5.0, 0.5 * max(baseline_fit.params.get("jperp_mev", 0.0), 5.0))
            or dl_span > max(15.0, 0.35 * max(baseline_fit.params.get("delta_mev", 0.0), 20.0))
        )

    # ------------------------------------------------------------------
    # 4. Strict Physical-Q Grouped Momentum Holdout Validation (leak-free)
    # ------------------------------------------------------------------
    holdout = _run_grouped_holdout(
        spectra,
        model=model,
        zc=zc,
        subtracted=eff_subtracted,
        background_order=base_bg,
        elastic_hwhm_mev=base_elastic,
        _scan_local_poles=(obs_poles, _obs_conv),
    )

    # ------------------------------------------------------------------
    # 5. Select Top-2 Competing Explanations & Recommend Next Measurements
    # ------------------------------------------------------------------
    if model == "j1j2":
        null_fit = competing_fits["null_j2_zero"]
        null_model_supported = bool((null_fit.rss - best_rss) <= delta_rss_tol)

        # Pick highest-contrast plausible competing pair for next-measurement design.
        equiv_prof = [f for f, pt in zip(profile_fits, profile) if pt.within_equivalence_band and f.converged]
        if len(equivalent_basins) >= 2:
            comp_a, comp_b = equivalent_basins[0], equivalent_basins[1]
            label_a = f"basin_1 (J1={comp_a.params['j1_mev']:.1f}, J2={comp_a.params['j2_mev']:.1f})"
            label_b = f"basin_2 (J1={comp_b.params['j1_mev']:.1f}, J2={comp_b.params['j2_mev']:.1f})"
        elif not null_model_supported:
            comp_a, comp_b = baseline_fit, null_fit
            label_a = f"free_J1J2 (J1={comp_a.params['j1_mev']:.1f}, J2={comp_a.params['j2_mev']:.1f})"
            label_b = f"null_J2=0 (J1={comp_b.params['j1_mev']:.1f}, J2=0.0)"
        elif len(equiv_prof) >= 2:
            comp_a = min(equiv_prof, key=lambda f: f.params["j2_mev"])
            comp_b = max(equiv_prof, key=lambda f: f.params["j2_mev"])
            label_a = f"low_J2_band (J1={comp_a.params['j1_mev']:.1f}, J2={comp_a.params['j2_mev']:.1f})"
            label_b = f"high_J2_band (J1={comp_b.params['j1_mev']:.1f}, J2={comp_b.params['j2_mev']:.1f})"
        else:
            comp_a, comp_b = baseline_fit, null_fit
            label_a = f"free_J1J2 (J1={comp_a.params['j1_mev']:.1f}, J2={comp_a.params['j2_mev']:.1f})"
            label_b = f"null_J2=0 (J1={comp_b.params['j1_mev']:.1f}, J2=0.0)"

        def _pred_a(q_arr: np.ndarray) -> np.ndarray:
            return dispersion_j1j2(q_arr[:, :2], comp_a.params["j1_mev"], comp_a.params["j2_mev"], zc=zc)

        def _pred_b(q_arr: np.ndarray) -> np.ndarray:
            return dispersion_j1j2(q_arr[:, :2], comp_b.params["j1_mev"], comp_b.params["j2_mev"], zc=zc)

    else:
        pure_jp = competing_fits["pure_jperp"]
        pure_dl = competing_fits["pure_delta"]
        pure_jp_equiv = bool((pure_jp.rss - best_rss) <= delta_rss_tol)
        pure_dl_equiv = bool((pure_dl.rss - best_rss) <= delta_rss_tol)
        null_model_supported = pure_dl_equiv  # J_perp = 0 (pure gap Delta) is the 2D null hypothesis

        comp_a, comp_b = pure_jp, pure_dl
        label_a = f"pure_Jperp (Jperp={comp_a.params['jperp_mev']:.1f}, Δ=0)"
        label_b = f"pure_Delta (Jperp=0, Δ={comp_b.params['delta_mev']:.1f})"

        def _pred_a(q_arr: np.ndarray) -> np.ndarray:
            return dispersion_j1j2jperp(
                q_arr,
                comp_a.params["j1_mev"],
                comp_a.params["j2_mev"],
                comp_a.params.get("jperp_mev", 0.0),
                comp_a.params.get("delta_mev", 0.0),
                zc=zc,
            )

        def _pred_b(q_arr: np.ndarray) -> np.ndarray:
            return dispersion_j1j2jperp(
                q_arr,
                comp_b.params["j1_mev"],
                comp_b.params["j2_mev"],
                comp_b.params.get("jperp_mev", 0.0),
                comp_b.params.get("delta_mev", 0.0),
                zc=zc,
            )

    measured_q = [(sp.h, sp.k, sp.l_rlu) for sp in spectra]
    recommendations = recommend_discriminating_points(
        _pred_a,
        _pred_b,
        label_a=label_a,
        label_b=label_b,
        incident_ev=eff_incident_ev,
        a_ang=a_ang,
        c_ang=c_ang,
        min_grazing_deg=min_grazing_deg,
        two_theta_range=eff_two_theta_range,
        current_two_theta_deg=eff_two_theta,
        measured_q_hkl=measured_q,
        grazing_exit=grazing_exit,
        top_k=top_k,
    )

    # ------------------------------------------------------------------
    # 6. Strict Verdict Determination Gates (B8)
    # ------------------------------------------------------------------
    eff_max_l2 = float(max_normalized_l2) if max_normalized_l2 is not None else (0.30 if has_uncertainties else 0.35)
    verdict_flags: list[str] = []

    non_converged = not baseline_fit.converged
    if non_converged:
        verdict_flags.append("NON_CONVERGED")

    ill_conditioned_cov = (not baseline_fit.stderr) or any(
        v is None or not math.isfinite(v) for v in baseline_fit.stderr.values()
    )
    if ill_conditioned_cov:
        verdict_flags.append("ILL_CONDITIONED_COVARIANCE")

    high_chi2 = bool(
        has_uncertainties
        and baseline_fit.reduced_chi2 is not None
        and baseline_fit.reduced_chi2 > float(max_reduced_chi2)
    )
    if high_chi2:
        verdict_flags.append("HIGH_REDUCED_CHI2")

    high_l2 = bool(baseline_fit.normalized_l2 > eff_max_l2)
    if high_l2:
        verdict_flags.append("HIGH_NORMALIZED_L2")

    mean_obs_pole = float(np.mean(obs_poles)) if len(obs_poles) > 0 else 100.0
    poor_extrapolation = bool(
        holdout.mean_pole_mae_mev is not None
        and holdout.mean_pole_mae_mev > 20.0
        and (
            (holdout.mean_pole_mae_mev / max(mean_obs_pole, 20.0)) > 0.25
            or (holdout.mean_normalized_l2 is not None and holdout.mean_normalized_l2 > eff_max_l2)
        )
    )
    if poor_extrapolation:
        verdict_flags.append("POOR_EXTRAPOLATION")

    if has_uncertainties:
        model_mismatch_detected = bool(non_converged or high_chi2 or high_l2)
    else:
        model_mismatch_detected = bool(non_converged or high_l2)

    max_rec_sep = recommendations[0].separation_mev if recommendations else 0.0
    if model == "j1j2":
        j1_ref = max(abs(baseline_fit.params["j1_mev"]), 40.0)
        wide_profile = bool(
            (profile_width is not None and profile_width >= max(14.0, 0.18 * j1_ref)) or profile_hits_edge
        )
        nonzero_but_null_ok = bool(null_model_supported and abs(baseline_fit.params["j2_mev"]) >= 5.0)
        degeneracy_detected = bool(
            ill_conditioned_cov or len(equivalent_basins) >= 2 or wide_profile or nonzero_but_null_ok
        )
    else:
        pure_jp = competing_fits["pure_jperp"]
        pure_dl = competing_fits["pure_delta"]
        both_pure_equiv = bool(
            (pure_jp.rss - best_rss) <= delta_rss_tol and (pure_dl.rss - best_rss) <= delta_rss_tol
        )
        jp_pure_val = pure_jp.params["jperp_mev"]
        wide_jp_profile = bool(
            profile_width is not None and jp_pure_val > 1.0 and profile_width >= 0.70 * jp_pure_val
        )
        degeneracy_detected = bool(
            ill_conditioned_cov
            or len(equivalent_basins) >= 2
            or (both_pure_equiv and (max_rec_sep >= 4.0 or jp_pure_val >= 1.5))
            or (wide_jp_profile and max_rec_sep >= 4.0)
        )

    if model_mismatch_detected:
        verdict = "MODEL_MISMATCH"
    elif degeneracy_detected:
        verdict = "DEGENERATE_OR_UNIDENTIFIABLE"
    elif sign_flip_detected or assumption_sensitive:
        verdict = "SENSITIVE_TO_ASSUMPTIONS"
    elif poor_extrapolation:
        # Never return ROBUST blindly when grouped holdout extrapolation severely fails.
        model_mismatch_detected = True
        verdict = "MODEL_MISMATCH"
    else:
        verdict = "ROBUST"

    # Compose concise human-readable physics conclusion summary.
    summary_parts: list[str] = [f"Verdict: {verdict} ({model}, Zc={zc:.2f}, {len(spectra)} clean scans)."]
    if verdict_flags:
        summary_parts.append(f"Diagnostic flags: {', '.join(verdict_flags)}.")
    if hygiene.dropped_duplicate_ids:
        summary_parts.append(
            f"Data hygiene quarantined {len(hygiene.dropped_duplicate_ids)} duplicate scan(s): "
            f"{', '.join(hygiene.dropped_duplicate_ids)}."
        )
    if model == "j1j2":
        j1v, j2v = baseline_fit.params["j1_mev"], baseline_fit.params["j2_mev"]
        summary_parts.append(f"Baseline joint fit: J1={j1v:.2f} meV, J2={j2v:.2f} meV.")
        band_phrase = "Δχ² equivalence band" if has_uncertainties else "unweighted sensitivity equivalence band"
        if null_model_supported:
            summary_parts.append(f"Null hypothesis J2=0 sits inside the {band_phrase}.")
        else:
            summary_parts.append(f"Null hypothesis J2=0 is rejected relative to the free J1-J2 fit ({band_phrase}).")
        if sign_flip_detected:
            summary_parts.append(
                f"SIGN FLIP across assumptions: J2 ranges from {j2_span_info['min']:.2f} meV "
                f"({j2_span_info['min_assumption']}) to {j2_span_info['max']:.2f} meV "
                f"({j2_span_info['max_assumption']})."
            )
    else:
        pjp = competing_fits["pure_jperp"].params
        pdl = competing_fits["pure_delta"].params
        summary_parts.append(
            f"Pure-J_perp fit gives J_perp={pjp['jperp_mev']:.2f} meV (Δ=0); "
            f"pure-gap fit gives Δ={pdl['delta_mev']:.1f} meV (J_perp=0)."
        )
        if degeneracy_detected:
            summary_parts.append(
                "Current momentum/2θ coverage cannot separate 3D interlayer J_perp from an L-independent gap Δ."
            )
    if recommendations:
        top = recommendations[0]
        summary_parts.append(
            f"Top next measurement: (H,K,L)=({top.h:.2f},{top.k:.2f},{top.l_rlu:.2f}) at "
            f"2θ={top.two_theta_deg:.0f}°, α={top.alpha_deg:.1f}°, exit={top.grazing_out_deg:.1f}° "
            f"(model separation {top.separation_mev:.1f} meV)."
        )

    scan_observations = [
        {
            "scan_id": sp.scan_id,
            "H": sp.h,
            "K": sp.k,
            "L": sp.l_rlu,
            "obs_pole_mev": float(obs_poles[i]),
            "obs_pole_se_mev": float(obs_pole_ses[i]) if math.isfinite(obs_pole_ses[i]) else None,
            "obs_gamma_mev": float(obs_gammas[i]),
            "baseline_omega0_mev": float(baseline_fit.omega0_mev[i]),
            "comp_a_mev": float(_pred_a(np.array([[sp.h, sp.k, sp.l_rlu]]))[0]),
            "comp_b_mev": float(_pred_b(np.array([[sp.h, sp.k, sp.l_rlu]]))[0]),
        }
        for i, sp in enumerate(spectra)
    ]

    comparison_models = {
        "label_a": label_a,
        "params_a": comp_a.params,
        "label_b": label_b,
        "params_b": comp_b.params,
    }
    kinematics = {
        "incident_ev": eff_incident_ev,
        "two_theta_deg": eff_two_theta,
        "a_ang": float(a_ang),
        "c_ang": float(c_ang),
        "min_grazing_deg": float(min_grazing_deg),
        "two_theta_range": [float(eff_two_theta_range[0]), float(eff_two_theta_range[1])],
        "grazing_exit": bool(grazing_exit),
        "polarization": eff_polarization,
    }

    return AuditResult(
        model=model,
        verdict=verdict,
        summary_text=" ".join(summary_parts),
        zc=float(zc),
        subtracted=eff_subtracted,
        has_uncertainties=has_uncertainties,
        primary_parameter=primary_param,
        sign_flip_detected=sign_flip_detected,
        assumption_sensitive=assumption_sensitive,
        null_model_supported=null_model_supported,
        degeneracy_detected=degeneracy_detected,
        model_mismatch_detected=model_mismatch_detected,
        parameter_span=parameter_span,
        hygiene=hygiene,
        baseline_fit=baseline_fit,
        competing_fits=competing_fits,
        multistart_fits=multistart_fits,
        distinct_basins=distinct_basins,
        profile_param=profile_param,
        profile=profile,
        profile_band_mev=profile_band,
        profile_band_width_mev=profile_width,
        assumptions=assumptions,
        holdout=holdout,
        recommendations=recommendations,
        scan_observations=scan_observations,
        comparison_models=comparison_models,
        kinematics=kinematics,
        runtime_s=float(time.perf_counter() - t_start),
        profile_band_kind=profile_band_kind,
        profile_band_description=_tol_desc,
        verdict_flags=verdict_flags,
    )
