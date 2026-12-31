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
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq

from mattercu.inference.magnon_fit import MagnonScan
from .scan_design import scan_geometry
from ._io import json_safe as _json_safe
from .audit_fit import (
    _ScanWorkspace,
    _estimate_heuristic_initial_params,
    _estimate_initial_gap,
    _estimate_initial_j1,
    _extract_individual_poles,
    _fit_joint_model,
    _fit_two_step_dispersion,
)
from .audit_io import load_audit_spectra
from .audit_models import (
    AssumptionFitRow,
    AuditDataset,
    AuditResult,
    DiscriminatingPoint,
    DuplicateGroup,
    HoldoutFoldResult,
    HoldoutReport,
    HygieneReport,
    LoadedSpectrum,
    ModelFitSummary,
    ProfilePoint,
    VALID_AUDIT_MODELS,
    VALID_VERDICTS,
    _is_2d_goldstone,
    _is_3d_goldstone,
    dispersion_j1j2,
    dispersion_j1j2jperp,
)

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
    "VALID_AUDIT_MODELS",
    "VALID_VERDICTS",
    "_json_safe",
    "audit_magnon_dataset",
    "dispersion_j1j2",
    "dispersion_j1j2jperp",
    "load_audit_spectra",
    "recommend_discriminating_points",
]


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
    use_heuristic_init: bool = False,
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
        if use_heuristic_init:
            seeds.append(
                (
                    "seed_heuristic",
                    _estimate_heuristic_initial_params(spectra, zc=zc, subtracted=eff_subtracted),
                )
            )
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
        if use_heuristic_init:
            h_init = _estimate_heuristic_initial_params(spectra, zc=zc, subtracted=eff_subtracted)
            mixed_seeds.append(
                (
                    "seed_heuristic",
                    {
                        **h_init,
                        "jperp_mev": max(0.5 * pure_jperp_fit.params["jperp_mev"], 0.5),
                        "delta_mev": max(0.7 * pure_delta_fit.params["delta_mev"], 5.0),
                    },
                )
            )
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
