# ruff: noqa: E402
"""Reproducible Track A2 benchmark: Powder XRD explicit feature selection, phase pre-screening,
and profile inversion initialization on strictly held-out structure families.

Usage:
    .venv/bin/python benchmarks/heuristic_a2_xrd_init.py

Outputs:
    benchmarks/results/heuristic_a2_xrd_init_summary.json
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS for deterministic, contention-free wall-time comparisons.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from mattercu.diffraction import (
    PowderStructure,
    fit_bragg_brentano,
    fit_phase_mixture,
)
from mattercu.diffraction.bragg_brentano import _design as _bb_design
from mattercu.diffraction.heuristic_init import (
    XRD_HOLDOUT_FAMILIES,
    XRD_PRESCREEN_FEATURE_NAMES,
    XRD_PROFILE_FEATURE_NAMES,
    XRD_PROFILE_TARGETS,
    XRD_STRUCTURE_FAMILIES,
    XRD_TRAIN_FAMILIES,
    default_xrd_heuristic_models,
    estimate_xrd_initial_params,
    extract_xrd_profile_features,
    generate_synthetic_xrd_pattern,
    prescreen_phase_candidates,
    train_xrd_heuristic_models,
)
from mattercu.diffraction.profile import PowderPattern
from mattercu.diffraction.structure import _require_gemmi
from mattercu.inference.heuristic_selector import (
    assert_group_disjoint,
    min_normalized_feature_distance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STRUCTURES_DIR = REPO_ROOT / "data" / "structures"
OUTPUT_PATH = REPO_ROOT / "benchmarks" / "results" / "heuristic_a2_xrd_init_summary.json"


def _true_mass_fractions(
    sub_cells: dict[str, PowderStructure], scales: dict[str, float]
) -> dict[str, float]:
    gemmi = _require_gemmi()
    zmv = {}
    for name, cell in sub_cells.items():
        mass = float(cell.occupancies @ [gemmi.Element(s).weight for s in cell.species])
        vol = float(abs(np.linalg.det(cell.lattice)))
        zmv[name] = float(scales[name]) * mass * vol
    tot = sum(zmv.values())
    if tot <= 0:
        return {name: 0.0 for name in sub_cells}
    return {name: val / tot for name, val in zmv.items()}


def _safe_mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def _safe_median(vals: list[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def _summarize_fit_records(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    rows = [r[mode] for r in records]
    conv = [r for r in rows if r["converged"]]
    wall = [r["wall_ms"] for r in rows]
    rwp = [r["rwp_percent"] for r in conv]
    z_err = [r["zero_err_deg"] for r in conv]
    w_err = [r["fwhm_err_deg"] for r in conv]
    d_err = [r["disp_err_deg"] for r in conv if r.get("disp_err_deg") is not None]
    mf_err = [r["mass_fraction_mae"] for r in conv if r.get("mass_fraction_mae") is not None]
    return {
        "n_cases": len(rows),
        "n_converged": len(conv),
        "convergence_rate": float(len(conv) / max(len(rows), 1)),
        "mean_rwp_percent": _safe_mean(rwp),
        "median_rwp_percent": _safe_median(rwp),
        "zero_deg_mae": _safe_mean(z_err),
        "displacement_deg_mae": _safe_mean(d_err),
        "fwhm_deg_mae": _safe_mean(w_err),
        "mass_fraction_mae": _safe_mean(mf_err),
        "mean_wall_ms": _safe_mean(wall),
        "median_wall_ms": _safe_median(wall),
    }


def _evaluate_fit_vs_baseline(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    both_conv = [r for r in records if r["baseline"]["converged"] and r[mode]["converged"]]
    rwp_le = sum(
        1
        for r in both_conv
        if r[mode]["rwp_percent"] <= r["baseline"]["rwp_percent"] + 1e-4
    )
    rwp_deltas = [
        r["baseline"]["rwp_percent"] - r[mode]["rwp_percent"] for r in both_conv
    ]
    # Local-minimum escape: baseline failed to converge OR heuristic achieved >= 0.25 pp lower Rwp
    # OR escaped a severe angular trap (baseline shift error > 0.10 deg while mode < 0.08 deg).
    escapes = 0
    for r in records:
        b = r["baseline"]
        m = r[mode]
        if not m["converged"]:
            continue
        if not b["converged"]:
            escapes += 1
        elif (b["rwp_percent"] - m["rwp_percent"]) >= 0.25:
            escapes += 1
        elif b["zero_err_deg"] > 0.10 and m["zero_err_deg"] < 0.08:
            escapes += 1
    base_ms = float(np.mean([r["baseline"]["wall_ms"] for r in records]))
    mode_ms = float(np.mean([r[mode]["wall_ms"] for r in records]))
    return {
        "jointly_converged_cases": len(both_conv),
        "jointly_converged_mean_rwp_baseline": _safe_mean(
            [r["baseline"]["rwp_percent"] for r in both_conv]
        ),
        "jointly_converged_mean_rwp_mode": _safe_mean(
            [r[mode]["rwp_percent"] for r in both_conv]
        ),
        "rwp_strictly_le_baseline_rate": float(rwp_le / max(len(both_conv), 1)),
        "mean_rwp_improvement_pp": _safe_mean(rwp_deltas),
        "max_rwp_improvement_pp": float(max(rwp_deltas)) if rwp_deltas else 0.0,
        "local_minimum_escape_count": int(escapes),
        "local_minimum_escape_rate": float(escapes / max(len(records), 1)),
        "speedup_vs_baseline": float(base_ms / max(mode_ms, 1e-6)),
    }


def run_benchmark() -> dict[str, Any]:
    t_global = time.perf_counter()

    # 1. Load all 11 checked-in CIFs and enforce strict structure-family holdout split.
    all_cells = {
        p.stem: PowderStructure.from_cif(p) for p in sorted(STRUCTURES_DIR.glob("*.cif"))
    }
    if set(all_cells) != set(XRD_STRUCTURE_FAMILIES):
        raise RuntimeError(
            f"CIF mismatch: found {sorted(all_cells)}, expected {sorted(XRD_STRUCTURE_FAMILIES)}"
        )

    train_cells = {
        k: v for k, v in all_cells.items() if XRD_STRUCTURE_FAMILIES[k] in XRD_TRAIN_FAMILIES
    }
    holdout_cells = {
        k: v for k, v in all_cells.items() if XRD_STRUCTURE_FAMILIES[k] in XRD_HOLDOUT_FAMILIES
    }
    assert_group_disjoint(
        [XRD_STRUCTURE_FAMILIES[k] for k in train_cells],
        [XRD_STRUCTURE_FAMILIES[k] for k in holdout_cells],
        label="structure_families",
    )
    assert_group_disjoint(list(train_cells), list(holdout_cells), label="cif_structures")

    # 2. Train fresh models strictly on Training Families to verify reproducibility & CV traces.
    t_tr0 = time.perf_counter()
    trained = train_xrd_heuristic_models(
        train_cells,
        XRD_STRUCTURE_FAMILIES,
        holdout_families=XRD_HOLDOUT_FAMILIES,
        samples_per_family=28,
        max_features=6,
        seed=20260401,
    )
    train_s = time.perf_counter() - t_tr0

    # Verify default frozen models agree with fresh training on Training Families.
    frozen = default_xrd_heuristic_models()
    for target in XRD_PROFILE_TARGETS:
        assert trained.profile_models[target].feature_names == frozen.profile_models[target].feature_names
    assert trained.prescreen_model.feature_names == frozen.prescreen_model.feature_names

    # Build a diverse reference matrix from training families to check OOD distance to holdout.
    rng_dist = np.random.default_rng(101)
    x_grid = np.linspace(15.0, 75.0, 2401)  # step 0.025 deg, 15-75 deg lab window
    train_feat_rows = []
    for k_i, (name, cell) in enumerate(train_cells.items()):
        bb_t = k_i % 2 == 1
        pat, _ = generate_synthetic_xrd_pattern(
            {name: cell},
            x_grid,
            zero_deg=float(rng_dist.uniform(-0.22, 0.22)) if bb_t else float(rng_dist.uniform(-0.38, 0.38)),
            displacement_deg=float(rng_dist.uniform(-0.22, 0.22)) if bb_t else 0.0,
            fwhm_deg=float(rng_dist.uniform(0.055, 0.45)),
            slope_deg=float(rng_dist.uniform(0.02, 0.35)) if bb_t else 0.0,
            lorentz_fraction=float(rng_dist.uniform(0.10, 0.90)),
            skew=float(rng_dist.uniform(-0.14, 0.14)) if bb_t else 0.0,
            noise_scale=0.6,
            rng=rng_dist,
        )
        f = extract_xrd_profile_features(pat, candidates={name: cell})
        train_feat_rows.append([f[k] for k in XRD_PROFILE_FEATURE_NAMES])
    x_train_ref = np.asarray(train_feat_rows, dtype=np.float64)

    # 3. Held-out Suite A: 11-CIF Phase Pre-Screening & Shortlist Speedup vs Exhaustive Fitting.
    rng_pre = np.random.default_rng(20260501)
    prescreen_combos: list[tuple[str, ...]] = [
        ("EuAl4",),
        ("La3Ni2O7",),
        ("La3Ni2O7_I4mmm_prim",),
        ("La4Ni3O10",),
        ("La3Ni2O7", "EuAl4"),
        ("La4Ni3O10", "EuAl4"),
        ("La3Ni2O7", "La4Ni3O10"),
        ("La3Ni2O7_I4mmm_prim", "EuAl4"),
    ]
    pre_rec2, pre_rec3, pre_rec4, pre_ms_list = [], [], [], []
    exhaustive_ms_list, shortlisted_ms_list = [], []
    prescreen_cases_out: list[dict[str, Any]] = []
    holdout_feat_rows: list[list[float]] = []

    # Warm reflection cache once for realistic library-screening timing.
    _warm_pat, _ = generate_synthetic_xrd_pattern({"EuAl4": holdout_cells["EuAl4"]}, x_grid)
    prescreen_phase_candidates(_warm_pat, all_cells, top_k=4, models=frozen)

    for idx in range(16):
        names = prescreen_combos[idx % len(prescreen_combos)]
        sub = {n: holdout_cells[n] for n in names}
        bb_like = idx % 2 == 1
        z0 = float(rng_pre.uniform(-0.22, 0.22)) if bb_like else float(rng_pre.uniform(-0.40, 0.40))
        d0 = float(rng_pre.uniform(-0.22, 0.22)) if bb_like else 0.0
        w0 = float(rng_pre.uniform(0.048, 0.48))
        sl = float(rng_pre.uniform(0.02, 0.35)) if bb_like else 0.0
        sk = float(rng_pre.uniform(-0.15, 0.15)) if bb_like else 0.0
        et = float(rng_pre.uniform(0.05, 0.95))
        heights = [float(rng_pre.uniform(160.0, 380.0)) for _ in names]
        if len(heights) == 2:
            heights[1] = heights[0] * float(rng_pre.uniform(0.28, 0.85))
        pat, _ = generate_synthetic_xrd_pattern(
            sub,
            x_grid,
            zero_deg=z0,
            displacement_deg=d0,
            fwhm_deg=w0,
            slope_deg=sl,
            lorentz_fraction=et,
            skew=sk,
            phase_peak_heights=heights,
            bg_level=float(rng_pre.uniform(60.0, 140.0)),
            bg_linear=float(rng_pre.uniform(-25.0, 35.0)),
            bg_inv_x=float(rng_pre.uniform(100.0, 400.0)),
            noise_scale=0.6,
            rng=rng_pre,
        )
        hf = extract_xrd_profile_features(pat, candidates=sub)
        holdout_feat_rows.append([hf[k] for k in XRD_PROFILE_FEATURE_NAMES])

        pre = prescreen_phase_candidates(pat, all_cells, top_k=4, models=frozen)
        pre_ms_list.append(pre.elapsed_ms)
        true_set = set(names)
        r2 = len(true_set & {it.name for it in pre.ranked[:2]}) / len(true_set)
        r3 = len(true_set & {it.name for it in pre.ranked[:3]}) / len(true_set)
        r4 = len(true_set & set(pre.shortlist)) / len(true_set)
        pre_rec2.append(r2)
        pre_rec3.append(r3)
        pre_rec4.append(r4)

        case_info: dict[str, Any] = {
            "case_id": idx,
            "true_phases": list(names),
            "true_families": sorted({XRD_STRUCTURE_FAMILIES[n] for n in names}),
            "shortlist_top4": list(pre.shortlist),
            "top3_recall": r3,
            "top4_recall": r4,
            "prescreen_ms": round(pre.elapsed_ms, 3),
        }

        # Measure real wall-time speedup: prescreen(top-4) + fit vs exhaustive 11-CIF fit on 2 cases.
        if idx in (0, 4):
            t_ex0 = time.perf_counter()
            fit_phase_mixture(all_cells, pat, lorentz_fraction=et, init_mode="baseline")
            ex_ms = (time.perf_counter() - t_ex0) * 1000.0
            t_sh0 = time.perf_counter()
            pre_live = prescreen_phase_candidates(pat, all_cells, top_k=4, models=frozen)
            short_lib = {k: all_cells[k] for k in pre_live.shortlist}
            fit_phase_mixture(short_lib, pat, lorentz_fraction=et, init_mode="heuristic")
            sh_ms = (time.perf_counter() - t_sh0) * 1000.0
            exhaustive_ms_list.append(ex_ms)
            shortlisted_ms_list.append(sh_ms)
            case_info["exhaustive_11cif_fit_ms"] = round(ex_ms, 2)
            case_info["prescreen_plus_top4_fit_ms"] = round(sh_ms, 2)
        prescreen_cases_out.append(case_info)

    min_ood_dist = min_normalized_feature_distance(
        x_train_ref, np.asarray(holdout_feat_rows, dtype=np.float64)
    )

    # 4. Held-out Suite B: Paired fit_phase_mixture comparison (baseline vs heuristic vs safe).
    rng_pm = np.random.default_rng(20260502)
    pm_combos = [
        ("EuAl4",),
        ("La3Ni2O7",),
        ("La4Ni3O10",),
        ("La3Ni2O7", "EuAl4"),
        ("La4Ni3O10", "EuAl4"),
        ("La3Ni2O7", "La4Ni3O10"),
    ]
    pm_records: list[dict[str, Any]] = []
    init_profile_errs: dict[str, list[float]] = {
        k: []
        for k in (
            "zero_deg",
            "displacement_deg",
            "effective_zero_deg",
            "fwhm_deg",
            "slope_deg",
            "lorentz_fraction",
            "skew",
            "elapsed_ms",
        )
    }

    for idx in range(6):
        names = pm_combos[idx % len(pm_combos)]
        sub = {n: holdout_cells[n] for n in names}
        sgn = 1.0 if idx % 2 == 0 else -1.0
        z0 = float(sgn * rng_pm.uniform(0.24, 0.42))
        w0 = float(rng_pm.uniform(0.052, 0.075)) if idx < 3 else float(rng_pm.uniform(0.38, 0.54))
        eta = float(rng_pm.uniform(0.05, 0.95))
        heights = [float(rng_pm.uniform(160.0, 380.0)) for _ in names]
        if len(heights) == 2:
            heights[1] = heights[0] * float(rng_pm.uniform(0.35, 0.85))
        pat, scales = generate_synthetic_xrd_pattern(
            sub,
            x_grid,
            zero_deg=z0,
            displacement_deg=0.0,
            fwhm_deg=w0,
            slope_deg=0.0,
            lorentz_fraction=eta,
            skew=0.0,
            phase_peak_heights=heights,
            bg_level=float(rng_pm.uniform(80.0, 140.0)),
            bg_linear=float(rng_pm.uniform(-25.0, 30.0)),
            bg_quad=float(rng_pm.uniform(-15.0, 15.0)),
            bg_inv_x=0.0,
            noise_scale=0.5,
            rng=rng_pm,
        )
        true_mf = _true_mass_fractions(sub, scales)

        est = estimate_xrd_initial_params(pat, candidates=sub, models=frozen)
        init_profile_errs["zero_deg"].append(abs(est.zero_deg - z0))
        init_profile_errs["displacement_deg"].append(abs(est.displacement_deg - 0.0))
        init_profile_errs["effective_zero_deg"].append(abs(est.effective_zero_deg - z0))
        init_profile_errs["fwhm_deg"].append(abs(est.fwhm_deg - w0))
        init_profile_errs["slope_deg"].append(abs(est.slope_deg - 0.0))
        init_profile_errs["lorentz_fraction"].append(abs(est.lorentz_fraction - eta))
        init_profile_errs["skew"].append(abs(est.skew - 0.0))
        init_profile_errs["elapsed_ms"].append(est.elapsed_ms)

        rec: dict[str, Any] = {
            "case_id": idx,
            "phases": list(names),
            "true_zero_deg": round(z0, 4),
            "true_fwhm_deg": round(w0, 4),
            "true_lorentz_fraction": round(eta, 4),
        }
        for mode in ("baseline", "heuristic", "safe_heuristic"):
            t0 = time.perf_counter()
            try:
                fit = fit_phase_mixture(sub, pat, lorentz_fraction=eta, init_mode=mode)
                dt = (time.perf_counter() - t0) * 1000.0
                mf_err = None
                if len(names) > 1:
                    est_mfs = [
                        p.conditional_mass_fraction
                        for p in fit.phases
                        if p.conditional_mass_fraction is not None
                    ]
                    if len(est_mfs) == len(names):
                        mf_err = float(
                            np.mean([abs(e - true_mf[n]) for e, n in zip(est_mfs, names)])
                        )
                rec[mode] = {
                    "converged": True,
                    "rwp_percent": float(fit.rwp_percent),
                    "zero_err_deg": float(abs(fit.zero_deg - z0)),
                    "fwhm_err_deg": float(abs(fit.fwhm_deg - w0)),
                    "mass_fraction_mae": mf_err,
                    "wall_ms": float(dt),
                }
            except RuntimeError as exc:
                dt = (time.perf_counter() - t0) * 1000.0
                rec[mode] = {
                    "converged": False,
                    "error": str(exc),
                    "wall_ms": float(dt),
                }
        pm_records.append(rec)

    # 5. Held-out Suite C: Paired fit_bragg_brentano comparison (baseline vs heuristic vs safe).
    rng_bb = np.random.default_rng(2026)
    bb_combos = [
        ("EuAl4",),
        ("La3Ni2O7",),
        ("La4Ni3O10",),
        ("La3Ni2O7", "EuAl4"),
        ("EuAl4",),
        ("La3Ni2O7", "EuAl4"),
    ]
    bb_records: list[dict[str, Any]] = []
    cos_mid = float(np.cos(np.deg2rad(0.25 * (x_grid[0] + x_grid[-1]))))

    for idx in range(6):
        names = bb_combos[idx]
        sub = {n: holdout_cells[n] for n in names}
        curves = _bb_design(sub, x_grid, [1.5406], 0.0)
        n_p = len(names)
        sgn = 1.0 if idx % 2 == 0 else -1.0
        z0 = float(sgn * rng_bb.uniform(0.16, 0.23))
        d0 = float(sgn * rng_bb.uniform(0.16, 0.25))
        narrow = idx < 4
        fl = float(rng_bb.uniform(0.052, 0.075)) if narrow else float(rng_bb.uniform(0.26, 0.39))
        sl = float(rng_bb.uniform(0.018, 0.065)) if narrow else float(rng_bb.uniform(0.24, 0.42))
        sk = float(rng_bb.choice([-1.0, 1.0]) * rng_bb.uniform(0.08, 0.16))
        et = float(rng_bb.uniform(0.05, 0.22)) if narrow else float(rng_bb.uniform(0.75, 0.95))
        p_true = np.array(
            [z0, d0, sl, 0.01, sk, 0.02, 0.5]
            + [fl] * n_p
            + [et] * n_p
            + [0.3] * n_p
            + [0.0] * n_p,
            dtype=np.float64,
        )
        profs = curves(p_true)
        scales_vec = np.array(
            [
                float(rng_bb.uniform(160.0, 390.0)) / max(float(np.max(profs[:, j])), 1e-12)
                for j in range(n_p)
            ]
        )
        scales_map = {n: float(scales_vec[j]) for j, n in enumerate(names)}
        true_mf = _true_mass_fractions(sub, scales_map)

        u = 2.0 * (x_grid - x_grid[0]) / float(np.ptp(x_grid)) - 1.0
        bg = 100.0 + 30.0 * u + 400.0 / x_grid
        y_clean = bg + profs @ scales_vec
        sigma = np.sqrt(np.maximum(y_clean, 1.0))
        obs = PowderPattern(x_grid, y_clean + rng_bb.normal(0.0, sigma), sigma, data_category="synthetic")

        est = estimate_xrd_initial_params(obs, candidates=sub, models=frozen)
        init_profile_errs["zero_deg"].append(abs(est.zero_deg - z0))
        init_profile_errs["displacement_deg"].append(abs(est.displacement_deg - d0))
        init_profile_errs["effective_zero_deg"].append(abs(est.effective_zero_deg - (z0 + cos_mid * d0)))
        init_profile_errs["fwhm_deg"].append(abs(est.fwhm_deg - fl))
        init_profile_errs["slope_deg"].append(abs(est.slope_deg - sl))
        init_profile_errs["lorentz_fraction"].append(abs(est.lorentz_fraction - et))
        init_profile_errs["skew"].append(abs(est.skew - sk))
        init_profile_errs["elapsed_ms"].append(est.elapsed_ms)

        rec = {
            "case_id": idx,
            "phases": list(names),
            "true_zero_deg": round(z0, 4),
            "true_displacement_deg": round(d0, 4),
            "true_floor_deg": round(fl, 4),
            "true_slope_deg": round(sl, 4),
            "true_skew": round(sk, 4),
            "true_lorentz_fraction": round(et, 4),
        }
        for mode in ("baseline", "heuristic", "safe_heuristic"):
            t0 = time.perf_counter()
            try:
                fit = fit_bragg_brentano(sub, obs, init_mode=mode)
                dt = (time.perf_counter() - t0) * 1000.0
                d_fit = float(fit.profile_parameters["displacement_deg"])
                mf_err = None
                if n_p > 1:
                    est_mfs = [
                        p.conditional_mass_fraction
                        for p in fit.phases
                        if p.conditional_mass_fraction is not None
                    ]
                    if len(est_mfs) == n_p:
                        mf_err = float(
                            np.mean([abs(e - true_mf[n]) for e, n in zip(est_mfs, names)])
                        )
                rec[mode] = {
                    "converged": True,
                    "rwp_percent": float(fit.rwp_percent),
                    "zero_err_deg": float(abs(fit.zero_deg - z0)),
                    "disp_err_deg": float(abs(d_fit - d0)),
                    "fwhm_err_deg": float(abs(fit.fwhm_deg - fl)),
                    "mass_fraction_mae": mf_err,
                    "wall_ms": float(dt),
                }
            except RuntimeError as exc:
                dt = (time.perf_counter() - t0) * 1000.0
                rec[mode] = {
                    "converged": False,
                    "error": str(exc),
                    "wall_ms": float(dt),
                }
        bb_records.append(rec)

    total_s = time.perf_counter() - t_global

    summary: dict[str, Any] = {
        "benchmark_id": "heuristic_a2_xrd_init",
        "data_category": "synthetic",
        "heuristic_model_data_category": "unverified_prediction",
        "total_runtime_s": round(total_s, 3),
        "training_runtime_s": round(train_s, 3),
        "anti_leakage_audit": {
            "all_cifs": sorted(all_cells),
            "train_families": list(XRD_TRAIN_FAMILIES),
            "train_structures": sorted(train_cells),
            "holdout_families": list(XRD_HOLDOUT_FAMILIES),
            "holdout_structures": sorted(holdout_cells),
            "group_disjoint_verified": True,
            "min_normalized_feature_distance_train_to_holdout": round(min_ood_dist, 4),
        },
        "feature_selection": {
            "profile_candidate_pool_size": len(XRD_PROFILE_FEATURE_NAMES),
            "profile_candidate_features": list(XRD_PROFILE_FEATURE_NAMES),
            "prescreen_candidate_pool_size": len(XRD_PRESCREEN_FEATURE_NAMES),
            "prescreen_candidate_features": list(XRD_PRESCREEN_FEATURE_NAMES),
            "pruning_rule": "1se",
            "max_features_cap": 6,
            "profile_targets": {
                target: {
                    "selected_features": list(scr.selected_features),
                    "n_selected": len(scr.selected_features),
                    "null_cv_rmse": round(float(scr.cv_trace[0]["cv_rmse"]), 5),
                    "pruned_cv_rmse": round(float(scr.cv_rmse), 5),
                    "pruned_cv_se": round(float(scr.cv_rmse_se), 5),
                    "best_alpha": float(scr.best_alpha),
                }
                for target, scr in trained.profile_screenings.items()
            },
            "phase_prescreener": {
                "selected_features": list(trained.prescreen_screening.selected_features),
                "n_selected": len(trained.prescreen_screening.selected_features),
                "null_cv_rmse": round(float(trained.prescreen_screening.cv_trace[0]["cv_rmse"]), 5),
                "pruned_cv_rmse": round(float(trained.prescreen_screening.cv_rmse), 5),
                "pruned_cv_se": round(float(trained.prescreen_screening.cv_rmse_se), 5),
                "best_alpha": float(trained.prescreen_screening.best_alpha),
                "decision_tree_rules": list(trained.prescreen_tree.export_rules()),
            },
        },
        "standalone_profile_initializer_holdout": {
            "n_cases": len(init_profile_errs["elapsed_ms"]),
            "mae": {
                k: round(float(np.mean(v)), 5)
                for k, v in init_profile_errs.items()
                if k != "elapsed_ms"
            },
            "median_elapsed_ms": round(float(np.median(init_profile_errs["elapsed_ms"])), 3),
            "mean_elapsed_ms": round(float(np.mean(init_profile_errs["elapsed_ms"])), 3),
        },
        "phase_prescreening_holdout_11cif": {
            "n_cases": len(prescreen_cases_out),
            "library_size": len(all_cells),
            "shortlist_k": 4,
            "top_2_recall": round(float(np.mean(pre_rec2)), 4),
            "top_3_recall": round(float(np.mean(pre_rec3)), 4),
            "top_4_recall": round(float(np.mean(pre_rec4)), 4),
            "mean_prescreen_ms": round(float(np.mean(pre_ms_list)), 3),
            "median_prescreen_ms": round(float(np.median(pre_ms_list)), 3),
            "mean_exhaustive_11cif_fit_ms": round(float(np.mean(exhaustive_ms_list)), 2),
            "mean_prescreen_plus_top4_fit_ms": round(float(np.mean(shortlisted_ms_list)), 2),
            "end_to_end_speedup_vs_exhaustive": round(
                float(np.mean(exhaustive_ms_list) / max(float(np.mean(shortlisted_ms_list)), 1e-6)),
                3,
            ),
            "cases": prescreen_cases_out,
        },
        "phase_mixture_paired_holdout": {
            "baseline": _summarize_fit_records(pm_records, "baseline"),
            "heuristic": _summarize_fit_records(pm_records, "heuristic"),
            "safe_heuristic": _summarize_fit_records(pm_records, "safe_heuristic"),
            "heuristic_vs_baseline": _evaluate_fit_vs_baseline(pm_records, "heuristic"),
            "safe_heuristic_vs_baseline": _evaluate_fit_vs_baseline(pm_records, "safe_heuristic"),
            "cases": pm_records,
        },
        "bragg_brentano_paired_holdout": {
            "baseline": _summarize_fit_records(bb_records, "baseline"),
            "heuristic": _summarize_fit_records(bb_records, "heuristic"),
            "safe_heuristic": _summarize_fit_records(bb_records, "safe_heuristic"),
            "heuristic_vs_baseline": _evaluate_fit_vs_baseline(bb_records, "heuristic"),
            "safe_heuristic_vs_baseline": _evaluate_fit_vs_baseline(bb_records, "safe_heuristic"),
            "cases": bb_records,
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_benchmark()
    print(f"Wrote {OUTPUT_PATH} in {summary['total_runtime_s']:.2f}s")
    pre = summary["phase_prescreening_holdout_11cif"]
    print(
        f"Prescreen (11 CIFs, holdout): top3={pre['top_3_recall']:.3f} "
        f"top4={pre['top_4_recall']:.3f} median={pre['median_prescreen_ms']:.2f}ms "
        f"speedup={pre['end_to_end_speedup_vs_exhaustive']:.2f}x"
    )
    init = summary["standalone_profile_initializer_holdout"]
    print(
        f"Initializer (holdout): median={init['median_elapsed_ms']:.2f}ms "
        f"eff_zero_mae={init['mae']['effective_zero_deg']:.4f} "
        f"fwhm_mae={init['mae']['fwhm_deg']:.4f}"
    )
    for label, key in (
        ("PhaseMixture", "phase_mixture_paired_holdout"),
        ("BraggBrentano", "bragg_brentano_paired_holdout"),
    ):
        blk = summary[key]
        b, h, s = blk["baseline"], blk["heuristic"], blk["safe_heuristic"]
        sh = blk["safe_heuristic_vs_baseline"]
        print(
            f"{label:14s}: conv base={b['convergence_rate']:.2f} heur={h['convergence_rate']:.2f} "
            f"safe={s['convergence_rate']:.2f} | "
            f"escapes={sh['local_minimum_escape_count']}/{b['n_cases']} | "
            f"rwp<=base={sh['rwp_strictly_le_baseline_rate']:.2f} | "
            f"ms base={b['mean_wall_ms']:.0f} heur={h['mean_wall_ms']:.0f} safe={s['mean_wall_ms']:.0f}"
        )


if __name__ == "__main__":
    main()
