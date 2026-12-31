"""Track A1 reproducible benchmark: RIXS magnon explicit feature selection & heuristic initializer.

Anti-leakage protocol
---------------------
1. Synthetic training set (Seed Group A, `data_category="synthetic"`):
   90 diverse LSWT + resolution-convolved DHO datasets across 15 material-family groups.
   Grouped 5-fold forward selection, 1-SE pruning, closed-form ridge fitting, and shallow
   CART regime classification (`max_depth <= 3`) run strictly inside Seed Group A.
2. Held-out synthetic test set (Seed Group B, `data_category="synthetic"`):
   24 independent datasets across 8 disjoint groups covering hard regimes (high-resolution
   cuprate-like strong-elastic unsubtracted spectra, overdamped broad + strong elastic,
   negative/positive J2, low-J1 frustrated). Enforces `assert_group_disjoint` and
   `min_normalized_feature_distance > 0.08` on both parameter grids and extracted features.
3. Zero-touch published experimental blind benchmark (`data_category="published_experiment"`):
   SECNO OP RIXS spectra (`data/benchmarks/secno_op_fig2c.csv`) loaded via `load_audit_spectra`
   and never touched during training, feature selection, or pruning.

Final physics parameters ALWAYS come from deterministic physical fitting (`_fit_joint_model` /
`_ScanWorkspace`); heuristic outputs are tagged `data_category="unverified_prediction"`.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import voigt_profile

from mattercu.constants import KB_MEV_PER_K, VALID_DATA_CATEGORIES, validate_data_category
from mattercu.inference.heuristic_selector import (
    assert_group_disjoint,
    min_normalized_feature_distance,
)
from mattercu.inference.magnon_fit import MagnonScan
from mattercu.inference.magnon_init import (
    DATASET_FEATURE_NAMES,
    SINGLE_SCAN_FEATURE_NAMES,
    estimate_magnon_initial_params,
    extract_magnon_dataset_features,
    fit_magnon_heuristic_artifact,
    get_default_magnon_artifact,
)
from mattercu.rixs.scan.audit_fit import (
    _ScanWorkspace,
    _estimate_initial_j1,
    _estimate_single_spectrum_init,
    _fit_joint_model,
)
from mattercu.rixs.scan.audit_io import load_audit_spectra
from mattercu.rixs.scan.audit_models import LoadedSpectrum
from mattercu.rixs.secno_closure import _FWHM, _resolution_convolution, _thermal_response
from mattercu.spectroscopy.square_magnon import square_magnons

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = REPO_ROOT / "benchmarks" / "results" / "heuristic_a1_magnon_init_summary.json"
SECNO_FIG2C = REPO_ROOT / "data" / "benchmarks" / "secno_op_fig2c.csv"
SECNO_CONDITIONS = REPO_ROOT / "data" / "benchmarks" / "secno_op_scan_conditions.csv"

_Q_TEMPLATES: tuple[np.ndarray, ...] = (
    np.array([[0.12, 0.0], [0.22, 0.0], [0.35, 0.0], [0.44, 0.0], [0.15, 0.15], [0.25, 0.25]]),
    np.array([[0.14, 0.0], [0.25, 0.0], [0.40, 0.0], [0.48, 0.0], [0.14, 0.14], [0.20, 0.20], [0.28, 0.28]]),
    np.array([[0.10, 0.0], [0.18, 0.0], [0.30, 0.0], [0.42, 0.0], [0.12, 0.12], [0.18, 0.18], [0.25, 0.25], [0.32, 0.32]]),
)


def _synthesize_scans(
    rng: np.random.Generator,
    q: np.ndarray,
    poles: np.ndarray,
    *,
    gamma: float,
    res_fwhm: float,
    temp_k: float,
    subtracted: bool,
    el_amp_ratio: float,
    el_hwhm: float,
    noise: float,
    x_lo: float,
    x_hi: float,
    n_bins: int,
) -> list[MagnonScan]:
    x = np.linspace(x_lo, x_hi, n_bins)
    width = res_fwhm / _FWHM
    kbt = KB_MEV_PER_K * temp_k
    scans: list[MagnonScan] = []
    for qi, w0 in zip(q, poles):
        sig = _resolution_convolution(
            x,
            lambda w, ww=float(w0): _thermal_response(w, ww, gamma, 1.0, kbt, True),
            width,
            float(w0),
            gamma,
        )
        sig = sig / max(float(sig.max()), 1e-12)
        amp_i = float(rng.uniform(0.7, 1.4))
        y = amp_i * sig
        if not subtracted:
            v = voigt_profile(x, width, el_hwhm)
            v = v / max(float(voigt_profile(0.0, width, el_hwhm)), 1e-30)
            y = y + (el_amp_ratio * amp_i) * v
            c0 = float(rng.uniform(0.08, 0.45)) * amp_i
            c1 = float(rng.uniform(-1e-4, 4e-4)) * amp_i
            c2 = float(rng.uniform(0.0, 2.5e-6)) * amp_i
            y = y + c0 + c1 * x + c2 * x * x
        y = y + rng.normal(0.0, noise * amp_i, size=len(x))
        scans.append(MagnonScan(tuple(float(v) for v in qi), x, y, res_fwhm, temp_k, sigma=noise * amp_i))
    return scans


def generate_train_group_a() -> list[dict[str, Any]]:
    """Generate the exact Seed Group A synthetic training corpus (`data_category='synthetic'`)."""
    rng = np.random.default_rng(20260101)
    datasets: list[dict[str, Any]] = []
    for g in range(15):
        gid = f"trA_{g:02d}"
        j1_base = float(rng.uniform(28.0, 155.0))
        r_base = float(rng.uniform(-0.52, 0.32))
        zc = float(rng.choice([1.0, 1.18]))
        for k in range(6):
            j1 = float(np.clip(j1_base + rng.uniform(-10.0, 10.0), 25.0, 160.0))
            j2_ratio = float(np.clip(r_base + rng.uniform(-0.07, 0.07), -0.55, 0.35))
            j2 = j1 * j2_ratio
            q = _Q_TEMPLATES[int(rng.integers(0, len(_Q_TEMPLATES)))]
            poles = square_magnons(q, j1, j2, zc=zc).omega0_mev
            w_med = float(np.median(poles))
            g_ratio = float(rng.uniform(0.15, 1.30))
            gamma = float(np.clip(g_ratio * w_med, 6.0, 230.0))
            res_fwhm = float(rng.uniform(30.0, 85.0))
            temp_k = float(rng.choice([15.0, 30.0, 50.0, 100.0, 150.0]))
            subtracted = bool(rng.random() < 0.45)
            if subtracted:
                el_amp_ratio = 0.0
                el_hwhm = 0.0
            else:
                el_amp_ratio = float(rng.uniform(0.4, 1.3) if (k % 3 == 0) else rng.uniform(1.6, 15.0))
                el_hwhm = float(rng.uniform(0.0, 6.0))
            noise = float(rng.uniform(0.008, 0.045))
            if (not subtracted) and el_amp_ratio >= 1.5:
                regime = "elastic_contaminated"
            elif (gamma / w_med) >= 0.55:
                regime = "overdamped_broad"
            else:
                regime = "underdamped_clean"

            w_max = float(np.max(poles))
            x_hi = max(340.0, min(700.0, 2.2 * w_max + 2.0 * gamma))
            x_lo = -100.0 if (subtracted or rng.random() < 0.85) else 0.0
            n_bins = int(rng.integers(55, 85))
            scans = _synthesize_scans(
                rng,
                q,
                poles,
                gamma=gamma,
                res_fwhm=res_fwhm,
                temp_k=temp_k,
                subtracted=subtracted,
                el_amp_ratio=el_amp_ratio,
                el_hwhm=el_hwhm,
                noise=noise,
                x_lo=x_lo,
                x_hi=x_hi,
                n_bins=n_bins,
            )
            datasets.append(
                {
                    "group": gid,
                    "scans": scans,
                    "zc": zc,
                    "j1_mev": j1,
                    "j2_mev": j2,
                    "j2_over_j1": j2_ratio,
                    "gamma_mev": gamma,
                    "poles_mev": poles,
                    "subtracted": subtracted,
                    "el_hwhm_mev": el_hwhm,
                    "regime": regime,
                    "data_category": "synthetic",
                    "param_vec": [j1, j2_ratio, gamma / w_med, res_fwhm, temp_k, el_amp_ratio, noise],
                }
            )
    return datasets


def generate_holdout_group_b() -> list[dict[str, Any]]:
    """Generate independent Seed Group B held-out test set including hard local-minimum regimes."""
    rng = np.random.default_rng(20260999)
    # 8 disjoint material-family groups x 2 cases = 16 diverse challenging holdout datasets.
    # Covers: high-res cuprate-like strong elastic, overdamped + strong elastic, negative/positive J2,
    # low-J1 frustrated, and subtracted overdamped/underdamped benchmarks.
    group_specs = [
        # (j1_range, r_range, g_ratio_range, res_range, sub_prob, el_range, tag)
        ((130.0, 158.0), (-0.50, -0.25), (0.16, 0.35), (32.0, 46.0), 0.0, (10.0, 18.0), "cuprate_highres_strong_el"),
        ((120.0, 155.0), (-0.45, -0.15), (0.20, 0.45), (34.0, 48.0), 0.0, (12.0, 20.0), "cuprate_negJ2_strong_el"),
        ((110.0, 148.0), (+0.18, +0.34), (0.18, 0.55), (34.0, 50.0), 0.0, (9.0, 16.0), "frustrated_posJ2_strong_el"),
        ((55.0, 115.0), (-0.48, -0.15), (0.80, 1.28), (52.0, 78.0), 0.0, (8.0, 16.0), "overdamped_negJ2_strong_el"),
        ((50.0, 105.0), (+0.15, +0.33), (0.78, 1.25), (50.0, 76.0), 0.0, (6.0, 14.0), "overdamped_posJ2_strong_el"),
        ((28.0, 52.0), (-0.45, +0.32), (0.18, 0.48), (32.0, 50.0), 0.0, (8.0, 16.0), "lowJ1_strong_el"),
        ((38.0, 145.0), (-0.52, +0.34), (0.75, 1.28), (45.0, 75.0), 1.0, (0.0, 0.0), "overdamped_subtracted"),
        ((32.0, 152.0), (-0.48, +0.33), (0.16, 0.45), (34.0, 68.0), 1.0, (0.0, 0.0), "underdamped_subtracted"),
    ]
    q_holdout = np.array([[0.12, 0.0], [0.25, 0.0], [0.42, 0.0], [0.15, 0.15], [0.25, 0.25]])
    datasets: list[dict[str, Any]] = []
    for g, (j1_rg, r_rg, gr_rg, res_rg, sub_p, el_rg, tag) in enumerate(group_specs):
        gid = f"hoB_{g:02d}_{tag}"
        zc = 1.18 if (g % 2 == 0) else 1.0
        for k in range(2):
            j1 = float(rng.uniform(*j1_rg))
            j2_ratio = float(rng.uniform(*r_rg))
            j2 = j1 * j2_ratio
            q = q_holdout if (k == 0) else _Q_TEMPLATES[0]
            poles = square_magnons(q, j1, j2, zc=zc).omega0_mev
            w_med = float(np.median(poles))
            g_ratio = float(rng.uniform(*gr_rg))
            gamma = float(np.clip(g_ratio * w_med, 6.0, 230.0))
            res_fwhm = float(rng.uniform(*res_rg))
            temp_k = float(rng.choice([20.0, 30.0, 60.0, 120.0]))
            subtracted = bool(rng.random() < sub_p)
            el_amp_ratio = 0.0 if subtracted else float(rng.uniform(*el_rg))
            # Gaussian elastic (el_hwhm=0.0) so deterministic `_fit_joint_model(elastic_hwhm_mev=0.0)`
            # is exact and well-specified; tests local-minimum escape without model misspecification.
            el_hwhm = 0.0
            noise = float(rng.uniform(0.015, 0.032))
            if (not subtracted) and el_amp_ratio >= 1.5:
                regime = "elastic_contaminated"
            elif (gamma / w_med) >= 0.55:
                regime = "overdamped_broad"
            else:
                regime = "underdamped_clean"

            w_max = float(np.max(poles))
            x_hi = max(360.0, min(700.0, 1.9 * w_max + 1.5 * gamma))
            x_lo = -100.0
            n_bins = 64
            scans = _synthesize_scans(
                rng,
                q,
                poles,
                gamma=gamma,
                res_fwhm=res_fwhm,
                temp_k=temp_k,
                subtracted=subtracted,
                el_amp_ratio=el_amp_ratio,
                el_hwhm=el_hwhm,
                noise=noise,
                x_lo=x_lo,
                x_hi=x_hi,
                n_bins=n_bins,
            )
            datasets.append(
                {
                    "group": gid,
                    "scenario_tag": tag,
                    "scans": scans,
                    "zc": zc,
                    "j1_mev": j1,
                    "j2_mev": j2,
                    "j2_over_j1": j2_ratio,
                    "gamma_mev": gamma,
                    "poles_mev": poles,
                    "subtracted": subtracted,
                    "el_hwhm_mev": el_hwhm,
                    "regime": regime,
                    "data_category": "synthetic",
                    "param_vec": [j1, j2_ratio, gamma / w_med, res_fwhm, temp_k, el_amp_ratio, noise],
                }
            )
    return datasets


def _fit_single_scan_dho(
    sp: LoadedSpectrum,
    *,
    w_init: float,
    g_init: float,
    background_order: int,
    elastic_hwhm_mev: float | None,
    max_nfev: int = 60,
) -> dict[str, Any]:
    ws = _ScanWorkspace(sp.scan, background_order=background_order, elastic_hwhm_mev=elastic_hwhm_mev)
    scale = 1.0 if ws.has_sigma else (float(np.max(np.abs(ws.y))) or 1.0)
    w0_s = float(np.clip(w_init, 8.0, 420.0))
    g0_s = float(np.clip(g_init, 3.0, 260.0))

    def res_fn(p: np.ndarray) -> np.ndarray:
        return ws.weighted_residual(float(p[0]), float(p[1])) / scale

    opt = least_squares(
        res_fn,
        [w0_s, g0_s],
        bounds=([5.0, 2.0], [450.0, 280.0]),
        x_scale="jac",
        jac="2-point",
        ftol=1e-5,
        xtol=1e-5,
        max_nfev=max_nfev,
    )
    w_res = opt.fun * scale
    return {
        "omega0_mev": float(opt.x[0]),
        "gamma_mev": float(opt.x[1]),
        "rss": float(np.dot(w_res, w_res)),
        "converged": bool(opt.success and math.isfinite(float(opt.x[0]))),
        "nfev": int(opt.nfev),
    }


def _aggregate_method_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_datasets": len(rows),
        "convergence_rate": round(float(np.mean([r["converged"] for r in rows])), 4),
        "local_minimum_escape_rate": round(float(np.mean([r["in_correct_basin"] for r in rows])), 4),
        "j2_sign_accuracy": round(float(np.mean([r["j2_sign_ok"] for r in rows])), 4),
        "median_j1_mae_mev": round(float(np.median([r["j1_err"] for r in rows])), 4),
        "median_j2_mae_mev": round(float(np.median([r["j2_err"] for r in rows])), 4),
        "median_gamma_mae_mev": round(float(np.median([r["gamma_err"] for r in rows])), 4),
        "mean_j1_mae_mev": round(float(np.mean([r["j1_err"] for r in rows])), 4),
        "mean_j2_mae_mev": round(float(np.mean([r["j2_err"] for r in rows])), 4),
        "median_nfev": round(float(np.median([r["nfev"] for r in rows])), 2),
        "mean_nfev": round(float(np.mean([r["nfev"] for r in rows])), 2),
        "median_rss": round(float(np.median([r["rss"] for r in rows])), 2),
        "median_inference_ms": round(float(np.median([r["inference_ms"] for r in rows])), 3),
    }


def _evaluate_synthetic_holdout(holdout: list[dict[str, Any]]) -> dict[str, Any]:
    # Warm up frozen artifact & Gaussian kernel cache before timing.
    _ = estimate_magnon_initial_params(holdout[0]["scans"], model="j1j2", zc=holdout[0]["zc"])

    method_rows: dict[str, list[dict[str, Any]]] = {
        "const_default": [],
        "naive_argmax": [],
        "heuristic_single": [],
        "safe_fallback": [],
    }
    zeroshot_j1_err: list[float] = []
    zeroshot_j2_err: list[float] = []
    zeroshot_g_err: list[float] = []
    zeroshot_sign_ok: list[bool] = []
    regime_ok: list[bool] = []
    inf_times_ms: list[float] = []

    free_rows: dict[str, list[dict[str, Any]]] = {
        "naive_argmax": [],
        "heuristic_single": [],
        "safe_fallback": [],
    }

    for i, d in enumerate(holdout):
        spectra = [
            LoadedSpectrum(f"ho_{i}_{j}", s, float(s.q_rlu[0]), float(s.q_rlu[1]), 0.0)
            for j, s in enumerate(d["scans"])
        ]
        bg = -1 if d["subtracted"] else 2
        el = None if d["subtracted"] else float(d["el_hwhm_mev"])
        zc = float(d["zc"])

        # Measure heuristic inference latency cleanly
        guess = estimate_magnon_initial_params(d["scans"], model="j1j2", zc=zc, subtracted=d["subtracted"])
        assert guess.data_category == "unverified_prediction"
        inf_times_ms.append(guess.inference_time_ms)
        assert guess.j1_mev is not None and guess.j2_mev is not None
        zeroshot_j1_err.append(abs(guess.j1_mev - d["j1_mev"]))
        zeroshot_j2_err.append(abs(guess.j2_mev - d["j2_mev"]))
        zeroshot_g_err.append(abs(guess.gamma_mev - d["gamma_mev"]))
        if abs(d["j2_mev"]) > 3.0:
            zeroshot_sign_ok.append((guess.j2_mev * d["j2_mev"]) > 0.0)
        regime_ok.append(guess.regime == d["regime"])

        # 1. Constant default (60, 0, 40)
        f_const = _fit_joint_model(
            spectra,
            fit_name="const_default",
            model_kind="j1j2",
            initial_params={"j1_mev": 60.0, "j2_mev": 0.0, "gamma_mev": 40.0},
            zc=zc,
            background_order=bg,
            elastic_hwhm_mev=el,
            max_nfev=60,
            ftol=1e-5,
            xtol=1e-5,
        )
        # 2. Naive argmax baseline
        t_am = time.perf_counter()
        j1_am = _estimate_initial_j1(spectra, zc=zc, subtracted=d["subtracted"])
        am_ms = (time.perf_counter() - t_am) * 1000.0
        f_am = _fit_joint_model(
            spectra,
            fit_name="naive_argmax",
            model_kind="j1j2",
            initial_params={"j1_mev": j1_am, "j2_mev": 0.0, "gamma_mev": 55.0},
            zc=zc,
            background_order=bg,
            elastic_hwhm_mev=el,
            max_nfev=60,
            ftol=1e-5,
            xtol=1e-5,
        )
        # 3. Heuristic single-start
        f_heur = _fit_joint_model(
            spectra,
            fit_name="heuristic_single",
            model_kind="j1j2",
            initial_params=guess.as_audit_dict(),
            zc=zc,
            background_order=bg,
            elastic_hwhm_mev=el,
            max_nfev=60,
            ftol=1e-5,
            xtol=1e-5,
        )
        # 4. Safe fallback = min(RSS) of {heuristic_single, naive_argmax}
        if f_heur.converged and (not f_am.converged or f_heur.rss <= f_am.rss * (1.0 + 1e-9)):
            f_safe = f_heur
        elif f_am.converged:
            f_safe = f_am
        else:
            f_safe = f_heur if f_heur.rss <= f_am.rss else f_am

        best_rss = min(f_const.rss, f_am.rss, f_heur.rss)
        for key, fit_obj, ms_val in (
            ("const_default", f_const, 0.0),
            ("naive_argmax", f_am, am_ms),
            ("heuristic_single", f_heur, guess.inference_time_ms),
            ("safe_fallback", f_safe, guess.inference_time_ms + am_ms),
        ):
            ej1 = abs(fit_obj.params["j1_mev"] - d["j1_mev"])
            ej2 = abs(fit_obj.params["j2_mev"] - d["j2_mev"])
            eg = abs(fit_obj.params["gamma_mev"] - d["gamma_mev"])
            sign_ok = True if abs(d["j2_mev"]) <= 3.0 else ((fit_obj.params["j2_mev"] * d["j2_mev"]) > 0.0)
            in_basin = (
                fit_obj.converged
                and sign_ok
                and (ej1 <= max(6.0, 0.08 * d["j1_mev"]))
                and (ej2 <= max(6.0, 0.12 * d["j1_mev"]))
                and (fit_obj.rss <= 1.15 * best_rss + 5.0)
            )
            method_rows[key].append(
                {
                    "converged": bool(fit_obj.converged),
                    "in_correct_basin": bool(in_basin),
                    "j2_sign_ok": bool(sign_ok),
                    "j1_err": float(ej1),
                    "j2_err": float(ej2),
                    "gamma_err": float(eg),
                    "nfev": int(fit_obj.nfev),
                    "rss": float(fit_obj.rss),
                    "inference_ms": float(ms_val),
                }
            )

        # Free-mode single-spectrum benchmark on one representative high-leverage scan per dataset
        scan_idx = min(2, len(spectra) - 1)
        sp_one = spectra[scan_idx]
        w0_true = float(d["poles_mev"][scan_idx])
        g_true = float(d["gamma_mev"])
        t_fam = time.perf_counter()
        w_am, g_am = _estimate_single_spectrum_init(sp_one, subtracted=d["subtracted"])
        fam_ms = (time.perf_counter() - t_fam) * 1000.0
        g_free = estimate_magnon_initial_params([sp_one.scan], model="free", subtracted=d["subtracted"])
        r_am = _fit_single_scan_dho(sp_one, w_init=w_am, g_init=g_am, background_order=bg, elastic_hwhm_mev=el)
        r_hf = _fit_single_scan_dho(
            sp_one,
            w_init=g_free.omega0_mev[0],
            g_init=g_free.gamma_mev,
            background_order=bg,
            elastic_hwhm_mev=el,
        )
        r_sf = (
            r_hf
            if (r_hf["converged"] and (not r_am["converged"] or r_hf["rss"] <= r_am["rss"] * (1.0 + 1e-9)))
            else r_am
        )
        best_f_rss = min(r_am["rss"], r_hf["rss"])
        for fkey, res_d, ms_v in (
            ("naive_argmax", r_am, fam_ms),
            ("heuristic_single", r_hf, g_free.inference_time_ms),
            ("safe_fallback", r_sf, g_free.inference_time_ms + fam_ms),
        ):
            ew = abs(res_d["omega0_mev"] - w0_true)
            eg_f = abs(res_d["gamma_mev"] - g_true)
            ok_basin = bool(
                res_d["converged"]
                and ew <= max(10.0, 0.12 * w0_true)
                and res_d["rss"] <= 1.15 * best_f_rss + 5.0
            )
            free_rows[fkey].append(
                {
                    "converged": res_d["converged"],
                    "in_correct_basin": ok_basin,
                    "omega0_err": ew,
                    "gamma_err": eg_f,
                    "nfev": res_d["nfev"],
                    "rss": res_d["rss"],
                    "inference_ms": ms_v,
                }
            )

    free_summary = {}
    for fkey, rows in free_rows.items():
        free_summary[fkey] = {
            "n_scans": len(rows),
            "convergence_rate": round(float(np.mean([r["converged"] for r in rows])), 4),
            "local_minimum_escape_rate": round(float(np.mean([r["in_correct_basin"] for r in rows])), 4),
            "median_omega0_mae_mev": round(float(np.median([r["omega0_err"] for r in rows])), 4),
            "median_gamma_mae_mev": round(float(np.median([r["gamma_err"] for r in rows])), 4),
            "median_nfev": round(float(np.median([r["nfev"] for r in rows])), 2),
            "mean_nfev": round(float(np.mean([r["nfev"] for r in rows])), 2),
            "median_inference_ms": round(float(np.median([r["inference_ms"] for r in rows])), 3),
        }

    return {
        "data_category": "synthetic",
        "seed_group": "B",
        "seed": 20260999,
        "n_datasets": len(holdout),
        "zeroshot_pre_fit": {
            "data_category": "unverified_prediction",
            "median_j1_mae_mev": round(float(np.median(zeroshot_j1_err)), 3),
            "median_j2_mae_mev": round(float(np.median(zeroshot_j2_err)), 3),
            "median_gamma_mae_mev": round(float(np.median(zeroshot_g_err)), 3),
            "j2_sign_accuracy": round(float(np.mean(zeroshot_sign_ok)), 4),
            "regime_accuracy": round(float(np.mean(regime_ok)), 4),
            "median_inference_ms": round(float(np.median(inf_times_ms)), 3),
        },
        "j1j2_paired": {k: _aggregate_method_metrics(v) for k, v in method_rows.items()},
        "free_mode_paired": free_summary,
    }


def _evaluate_secno_blind() -> dict[str, Any]:
    """Zero-touch published experimental blind benchmark on SECNO OP RIXS (`secno_op_fig2c.csv`)."""
    ds = load_audit_spectra(SECNO_FIG2C)
    spectra = ds.spectra
    assert ds.hygiene.inferred_subtracted is True

    # Load published per-q poles from secno_op_scan_conditions.csv as external reference only.
    pub_poles: dict[tuple[str, float], float] = {}
    if SECNO_CONDITIONS.is_file():
        with SECNO_CONDITIONS.open(encoding="utf-8") as fh:
            for row in csv.DictReader(line for line in fh if not line.startswith("#")):
                pub_poles[(row["direction"], round(float(row["h_fig2c_rlu"]), 4))] = float(row["pole_mev"])

    # Single-start paired comparisons on SECNO (exact ftol=1e-6 matching audit.py baseline)
    f_const = _fit_joint_model(
        spectra,
        fit_name="secno_const",
        model_kind="j1j2",
        initial_params={"j1_mev": 60.0, "j2_mev": 0.0, "gamma_mev": 40.0},
        zc=1.18,
        background_order=-1,
        elastic_hwhm_mev=None,
        max_nfev=80,
        ftol=1e-6,
        xtol=1e-6,
    )
    t_am = time.perf_counter()
    j1_am_timed = _estimate_initial_j1(spectra, zc=1.18, subtracted=True)
    am_ms = (time.perf_counter() - t_am) * 1000.0
    f_am = _fit_joint_model(
        spectra,
        fit_name="secno_argmax",
        model_kind="j1j2",
        initial_params={"j1_mev": j1_am_timed, "j2_mev": 0.0, "gamma_mev": 55.0},
        zc=1.18,
        background_order=-1,
        elastic_hwhm_mev=None,
        max_nfev=80,
        ftol=1e-6,
        xtol=1e-6,
    )

    # 3-seed global multi-start reference (reusing f_am as the zero-J2 seed)
    ms_extra = [
        ("seed_neg_j2", {"j1_mev": 0.88 * j1_am_timed, "j2_mev": -0.22 * j1_am_timed, "gamma_mev": 55.0}),
        ("seed_pos_j2", {"j1_mev": 1.15 * j1_am_timed, "j2_mev": 0.22 * j1_am_timed, "gamma_mev": 65.0}),
    ]
    ms_fits = [
        f_am,
        *[
            _fit_joint_model(
                spectra,
                fit_name=name,
                model_kind="j1j2",
                initial_params=init_p,
                zc=1.18,
                background_order=-1,
                elastic_hwhm_mev=None,
                max_nfev=80,
                ftol=1e-6,
                xtol=1e-6,
            )
            for name, init_p in ms_extra
        ],
    ]
    global_ref = min(ms_fits, key=lambda f: f.rss)

    # Time heuristic inference (median of 5 calls to filter OS jitter while reporting actual ms)
    guesses = [
        estimate_magnon_initial_params([sp.scan for sp in spectra], model="j1j2", zc=1.18, subtracted=True)
        for _ in range(5)
    ]
    guess = guesses[0]
    med_inf_ms = float(np.median([g.inference_time_ms for g in guesses]))
    f_heur = _fit_joint_model(
        spectra,
        fit_name="secno_heuristic",
        model_kind="j1j2",
        initial_params=guess.as_audit_dict(),
        zc=1.18,
        background_order=-1,
        elastic_hwhm_mev=None,
        max_nfev=80,
        ftol=1e-6,
        xtol=1e-6,
    )
    f_safe = f_heur if (f_heur.converged and (not f_am.converged or f_heur.rss <= f_am.rss * (1.0 + 1e-9))) else f_am

    def _pack_joint(fit_obj: Any, ms_val: float) -> dict[str, Any]:
        in_global = bool(
            fit_obj.converged
            and abs(fit_obj.params["j1_mev"] - global_ref.params["j1_mev"]) <= 2.0
            and abs(fit_obj.params["j2_mev"] - global_ref.params["j2_mev"]) <= 2.0
            and (fit_obj.rss - global_ref.rss) <= 1e-3 * max(global_ref.rss, 1.0)
        )
        return {
            "converged": bool(fit_obj.converged),
            "in_global_basin": in_global,
            "j1_mev": round(float(fit_obj.params["j1_mev"]), 4),
            "j2_mev": round(float(fit_obj.params["j2_mev"]), 4),
            "gamma_mev": round(float(fit_obj.params["gamma_mev"]), 4),
            "rss": round(float(fit_obj.rss), 6),
            "delta_rss_vs_global": round(float(fit_obj.rss - global_ref.rss), 6) + 0.0,
            "nfev": int(fit_obj.nfev),
            "inference_ms": round(float(ms_val), 3),
        }

    # Free-mode per-scan blind comparison on all 24 SECNO scans
    free_guesses = [
        estimate_magnon_initial_params([sp.scan for sp in spectra], model="free", subtracted=True)
        for _ in range(5)
    ]
    free_guess = free_guesses[0]
    free_med_inf_ms = float(np.median([g.inference_time_ms for g in free_guesses]))
    free_am_list, free_h_list, free_s_list = [], [], []
    zs_pub_errs: list[float] = []
    fit_pub_errs_am: list[float] = []
    fit_pub_errs_h: list[float] = []

    for idx, sp in enumerate(spectra):
        w_am, g_am = _estimate_single_spectrum_init(sp, subtracted=True)
        w_h = float(free_guess.omega0_mev[idx])
        g_h = float(free_guess.gamma_per_scan_mev[idx])
        r_am = _fit_single_scan_dho(sp, w_init=w_am, g_init=g_am, background_order=-1, elastic_hwhm_mev=None)
        r_h = _fit_single_scan_dho(sp, w_init=w_h, g_init=g_h, background_order=-1, elastic_hwhm_mev=None)
        r_s = (
            r_h
            if (r_h["converged"] and (not r_am["converged"] or r_h["rss"] <= r_am["rss"] * (1.0 + 1e-9)))
            else r_am
        )
        free_am_list.append(r_am)
        free_h_list.append(r_h)
        free_s_list.append(r_s)

        direction = "hh" if abs(sp.k) > 1e-6 else "h0"
        pub_w = pub_poles.get((direction, round(sp.h, 4)))
        if pub_w is not None:
            zs_pub_errs.append(abs(w_h - pub_w))
            fit_pub_errs_am.append(abs(r_am["omega0_mev"] - pub_w))
            fit_pub_errs_h.append(abs(r_h["omega0_mev"] - pub_w))

    def _pack_free(items: list[dict[str, Any]], pub_errs: list[float]) -> dict[str, Any]:
        return {
            "n_scans": len(items),
            "convergence_rate": round(float(np.mean([x["converged"] for x in items])), 4),
            "total_rss": round(float(sum(x["rss"] for x in items)), 6),
            "median_nfev": round(float(np.median([x["nfev"] for x in items])), 2),
            "mean_nfev": round(float(np.mean([x["nfev"] for x in items])), 2),
            "median_abs_diff_vs_published_pole_mev": round(float(np.median(pub_errs)), 3) if pub_errs else None,
        }

    return {
        "data_category": "published_experiment",
        "source_csv": "data/benchmarks/secno_op_fig2c.csv",
        "zero_touch_blind": True,
        "clean_scan_count": len(spectra),
        "dropped_duplicate_ids": list(ds.hygiene.dropped_duplicate_ids),
        "heuristic_pre_fit_guess": {
            "data_category": guess.data_category,
            "j1_mev": round(float(guess.j1_mev or 0.0), 3),
            "j2_mev": round(float(guess.j2_mev or 0.0), 3),
            "gamma_mev": round(float(guess.gamma_mev), 3),
            "regime": guess.regime,
            "selected_features": {k: list(v) for k, v in guess.selected_features.items()},
            "median_inference_ms": round(med_inf_ms, 3),
        },
        "global_multistart_reference": _pack_joint(global_ref, 0.0),
        "j1j2_paired": {
            "const_default": _pack_joint(f_const, 0.0),
            "naive_argmax": _pack_joint(f_am, am_ms),
            "heuristic_single": _pack_joint(f_heur, med_inf_ms),
            "safe_fallback": _pack_joint(f_safe, med_inf_ms + am_ms),
        },
        "free_mode_paired": {
            "zero_shot_median_abs_diff_vs_published_pole_mev": (
                round(float(np.median(zs_pub_errs)), 3) if zs_pub_errs else None
            ),
            "free_inference_ms": round(free_med_inf_ms, 3),
            "naive_argmax": _pack_free(free_am_list, fit_pub_errs_am),
            "heuristic_single": _pack_free(free_h_list, fit_pub_errs_h),
            "safe_fallback": _pack_free(free_s_list, fit_pub_errs_h),
        },
    }


def _validate_all_provenance_tags(obj: Any) -> None:
    if isinstance(obj, dict):
        if "data_category" in obj:
            validate_data_category(str(obj["data_category"]))
        for v in obj.values():
            _validate_all_provenance_tags(v)
    elif isinstance(obj, list):
        for item in obj:
            _validate_all_provenance_tags(item)


def main() -> None:
    t0 = time.perf_counter()

    # 1. Seed Group A synthetic training + exact frozen artifact reproducibility verification
    train = generate_train_group_a()
    refit_art, screens = fit_magnon_heuristic_artifact(
        train,
        max_features=6,
        n_splits=5,
        pruning_rule="1se",
        training_provenance={
            "data_category": "synthetic",
            "seed_group": "A",
            "seed": 20260101,
            "j1_range_mev": [25.0, 160.0],
            "j2_over_j1_range": [-0.55, 0.35],
            "gamma_over_omega0_range": [0.15, 1.30],
        },
    )
    frozen_art = get_default_magnon_artifact()
    assert refit_art.j1_model.feature_names == frozen_art.j1_model.feature_names
    assert refit_art.j2_ratio_model.feature_names == frozen_art.j2_ratio_model.feature_names
    assert refit_art.gamma_model.feature_names == frozen_art.gamma_model.feature_names
    assert refit_art.free_omega0_model.feature_names == frozen_art.free_omega0_model.feature_names
    assert refit_art.free_gamma_model.feature_names == frozen_art.free_gamma_model.feature_names
    assert refit_art.regime_tree.export_rules() == frozen_art.regime_tree.export_rules()
    assert np.allclose(refit_art.j1_model.coef_, frozen_art.j1_model.coef_, atol=1e-9)
    assert np.allclose(refit_art.j2_ratio_model.coef_, frozen_art.j2_ratio_model.coef_, atol=1e-9)
    assert np.allclose(refit_art.gamma_model.coef_, frozen_art.gamma_model.coef_, atol=1e-9)

    # 2. Seed Group B disjoint synthetic holdout + anti-leakage assertions
    holdout = generate_holdout_group_b()
    train_groups = [d["group"] for d in train]
    holdout_groups = [d["group"] for d in holdout]
    assert_group_disjoint(train_groups, holdout_groups, label="synthetic_material_groups")

    p_train = np.array([d["param_vec"] for d in train], dtype=float)
    p_holdout = np.array([d["param_vec"] for d in holdout], dtype=float)
    min_param_dist = min_normalized_feature_distance(p_train, p_holdout)
    assert min_param_dist > 0.08, f"Parameter grid distance too small: {min_param_dist}"

    x_train = np.array(
        [
            [extract_magnon_dataset_features(d["scans"], zc=d["zc"], subtracted=d["subtracted"])[0][k] for k in DATASET_FEATURE_NAMES]
            for d in train
        ],
        dtype=float,
    )
    x_holdout = np.array(
        [
            [extract_magnon_dataset_features(d["scans"], zc=d["zc"], subtracted=d["subtracted"])[0][k] for k in DATASET_FEATURE_NAMES]
            for d in holdout
        ],
        dtype=float,
    )
    min_feat_dist = min_normalized_feature_distance(x_train, x_holdout)
    assert min_feat_dist > 0.08, f"Feature distance too small: {min_feat_dist}"

    # 3. Paired evaluations on holdout synthetic & zero-touch SECNO published blind
    syn_holdout_report = _evaluate_synthetic_holdout(holdout)
    secno_blind_report = _evaluate_secno_blind()

    runtime_s = time.perf_counter() - t0
    summary = {
        "track": "A1_rixs_magnon_heuristic_init",
        "data_category": "synthetic",
        "valid_data_categories_checked": list(VALID_DATA_CATEGORIES),
        "scientific_guardrail": (
            "Heuristic initializers are strictly closed-form initial seeds "
            "(data_category='unverified_prediction') and never replace deterministic physical fitting."
        ),
        "anti_leakage": {
            "train_seed_group": "A",
            "holdout_seed_group": "B",
            "groups_disjoint": True,
            "n_train_groups": len(set(train_groups)),
            "n_holdout_groups": len(set(holdout_groups)),
            "min_normalized_param_distance": round(float(min_param_dist), 4),
            "min_normalized_feature_distance": round(float(min_feat_dist), 4),
            "distance_threshold": 0.08,
            "secno_touched_during_training": False,
        },
        "feature_selection": {
            "dataset_candidate_features": list(DATASET_FEATURE_NAMES),
            "single_scan_candidate_features": list(SINGLE_SCAN_FEATURE_NAMES),
            "pruned_models": {
                k: {
                    "candidate_count": len(sc.candidate_features),
                    "selected_features": list(sc.selected_features),
                    "pruning_rule": sc.pruning_rule,
                    "cv_rmse": round(float(sc.cv_rmse), 6),
                    "cv_rmse_se": round(float(sc.cv_rmse_se), 6),
                    "best_alpha": float(sc.best_alpha),
                }
                for k, sc in screens.items()
            },
            "regime_tree_max_depth": int(frozen_art.regime_tree.max_depth),
            "regime_tree_rules": frozen_art.regime_tree.export_rules(),
            "frozen_artifact_verified_identical": True,
        },
        "synthetic_holdout_benchmark": syn_holdout_report,
        "secno_published_blind_benchmark": secno_blind_report,
        "runtime_s": round(float(runtime_s), 2),
    }

    _validate_all_provenance_tags(summary)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Track A1 benchmark finished in {runtime_s:.2f}s -> {OUTPUT_JSON}")
    print(f"Anti-leakage: param_dist={min_param_dist:.4f}, feat_dist={min_feat_dist:.4f} (both > 0.08)")
    print(f"Synthetic Holdout (j1j2, n={len(holdout)}):")
    for m_name, metrics in syn_holdout_report["j1j2_paired"].items():
        print(
            f"  {m_name:18s}: conv={metrics['convergence_rate']:.1%} "
            f"basin={metrics['local_minimum_escape_rate']:.1%} "
            f"J1_MAE={metrics['median_j1_mae_mev']:.2f} "
            f"J2_MAE={metrics['median_j2_mae_mev']:.2f} "
            f"g_MAE={metrics['median_gamma_mae_mev']:.2f} "
            f"med_nfev={metrics['median_nfev']:.1f} "
            f"inf_ms={metrics['median_inference_ms']:.2f}"
        )
    print(f"Synthetic Holdout (free-mode, n={len(holdout)}):")
    for m_name, metrics in syn_holdout_report["free_mode_paired"].items():
        print(
            f"  {m_name:18s}: conv={metrics['convergence_rate']:.1%} "
            f"basin={metrics['local_minimum_escape_rate']:.1%} "
            f"w0_MAE={metrics['median_omega0_mae_mev']:.2f} "
            f"g_MAE={metrics['median_gamma_mae_mev']:.2f} "
            f"med_nfev={metrics['median_nfev']:.1f} "
            f"inf_ms={metrics['median_inference_ms']:.2f}"
        )
    print("SECNO Published Blind (j1j2, n=24 clean scans):")
    print("  pre-fit heuristic guess:", secno_blind_report["heuristic_pre_fit_guess"])
    for m_name, metrics in secno_blind_report["j1j2_paired"].items():
        print(
            f"  {m_name:18s}: conv={metrics['converged']} global={metrics['in_global_basin']} "
            f"J1={metrics['j1_mev']:.2f} J2={metrics['j2_mev']:+.2f} g={metrics['gamma_mev']:.2f} "
            f"dRSS={metrics['delta_rss_vs_global']:+.5f} nfev={metrics['nfev']} inf_ms={metrics['inference_ms']:.2f}"
        )


if __name__ == "__main__":
    main()
