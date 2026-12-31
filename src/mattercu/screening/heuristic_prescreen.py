"""Leakage-proof cross-material low-cost physical observable pre-screening.

Scientific & anti-exaggeration guarantees:
1. Zero deep learning, zero gradient descent, zero new dependencies (NumPy/SciPy only).
   Reuses `mattercu.inference.heuristic_selector` (`forward_select_and_prune`,
   `ClosedFormRidge`, `ClosedFormRBFGP`, `assert_group_disjoint`,
   `min_normalized_feature_distance`).
2. Strictly enforces Leave-One-Parent-Compound-Out (LOMO) and Leave-One-Material-Family-Out
   (LOFO) grouping via `assert_group_disjoint` on every train/holdout partition.
3. Predicts ONLY deterministic higher-cost physical observables (e.g. LSWT zone-boundary
   magnon scale, magnon bandwidth, INS kinematic ratio, correlated ligand-hole / RIXS
   scales) from low-cost L0+L1 structural/composition/electronic descriptors.
   NEVER predicts empirical Tc or assigns empirical Tc scores.
4. Explicitly preserves multi-objective `pareto_non_dominated_ranks` without collapsing
   Pareto dominance into a single empirical Tc ranking.
5. Tags every heuristic model and prediction honestly with `data_category="unverified_prediction"`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
from scipy.stats import spearmanr

from mattercu.constants import validate_data_category
from mattercu.electronic.coupling import BirchMurnaghanEOS
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.inference.heuristic_selector import (
    ClosedFormRBFGP,
    ClosedFormRidge,
    FeatureScreeningResult,
    assert_group_disjoint,
    forward_select_and_prune,
    min_normalized_feature_distance,
)
from mattercu.sc.dataset import pilot_condition_dataset
from mattercu.sc.factory import FingerprintFactory
from mattercu.screening.candidates import CandidateGenerator, CandidateMaterial
from mattercu.screening.pipeline import (
    CandidateEvaluation,
    MaterialsScreener,
    ScreeningCriteria,
    pareto_non_dominated_ranks,
)
from mattercu.structure import presets

__all__ = [
    "CrossMaterialPrescreener",
    "build_sc0_sc1_atlas_dataset",
    "evaluate_lomo_prescreening",
    "evaluate_multifidelity_screening_pareto",
    "evaluate_s8_cross_material_lofo",
    "fit_cross_material_prescreener",
    "score_unlabeled_sc0_sc1_candidates",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_S8_SUMMARY_PATH = _REPO_ROOT / "benchmarks/results/s8_materials_discovery_summary.json"
_MAX_ALLOWED_FEATURES: int = 5
_FORBIDDEN_TC_TARGET_RE = re.compile(
    r"(^|_)(tc|t_c|tc_k|tc_exp|tc_value|tc_max|empirical_tc|critical_temp|critical_temperature)(_|$)",
    flags=re.IGNORECASE,
)

# Low-cost L0 structural + composition descriptors available across TM-O oxides in SC0/SC1.
_SC0_SC1_L0_BASE_FEATURES: tuple[str, ...] = (
    "comp_en_mean",
    "comp_en_std",
    "comp_valence_e_mean",
    "comp_covalent_r_mean",
    "comp_tm_o_ratio",
    "comp_tm_formal_valence",
    "struct_d_tm_o_ab_ang",
    "struct_a_plane_ang",
    "struct_tm_o_tm_angle_deg",
)
_SC0_SC1_L0_LAYERED_EXTRA: tuple[str, ...] = (
    "struct_d_interlayer_ang",
    "struct_c_over_a",
)


def _validate_physical_target_name(target_name: str) -> str:
    name = str(target_name).strip()
    if not name:
        raise ValueError("target_name must be a non-empty deterministic physical observable name.")
    if _FORBIDDEN_TC_TARGET_RE.search(name):
        raise ValueError(
            f"Forbidden target_name={name!r}: empirical Tc regression or Tc scoring is strictly "
            "prohibited in heuristic pre-screening. Use a deterministic physical observable instead."
        )
    return name


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    if float(np.std(y_true)) <= 1e-12 or float(np.std(y_pred)) <= 1e-12:
        return 0.0
    rho = float(spearmanr(y_true, y_pred).statistic)
    return rho if math.isfinite(rho) else 0.0


def _topk_recall(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    n = len(y_true)
    if n == 0 or k <= 0:
        return 0.0
    k_eff = min(int(k), n)
    # Tie-stable deterministic top-K selection.
    true_top = set(np.argsort(-y_true, kind="mergesort")[:k_eff].tolist())
    pred_top = set(np.argsort(-y_pred, kind="mergesort")[:k_eff].tolist())
    return float(len(true_top & pred_top) / float(k_eff))


@dataclass(frozen=True)
class CrossMaterialPrescreener:
    """Pruned closed-form Ridge + RBF-GP pre-screener with full-space OOD gating."""

    target_name: str
    candidate_features: tuple[str, ...]
    selected_features: tuple[str, ...]
    selected_indices: tuple[int, ...]
    screening_result: FeatureScreeningResult
    ridge_model: ClosedFormRidge
    gp_model: ClosedFormRBFGP
    train_x_full_mean: tuple[float, ...]
    train_x_full_scale: tuple[float, ...]
    train_x_full_z: tuple[tuple[float, ...], ...]
    train_groups: tuple[str, ...]
    group_label: str = "parent_compound"
    ood_threshold: float = 2.5
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        _validate_physical_target_name(self.target_name)
        if self.data_category != "unverified_prediction":
            raise ValueError("CrossMaterialPrescreener must carry data_category='unverified_prediction'.")
        if len(self.selected_features) > _MAX_ALLOWED_FEATURES:
            raise ValueError(
                f"Selected feature count {len(self.selected_features)} exceeds cap {_MAX_ALLOWED_FEATURES}."
            )

    def _full_space_ood(self, x_full: np.ndarray) -> np.ndarray:
        mu = np.asarray(self.train_x_full_mean, dtype=np.float64)
        sd = np.asarray(self.train_x_full_scale, dtype=np.float64)
        z_tr = np.asarray(self.train_x_full_z, dtype=np.float64)
        z_q = (x_full - mu) / sd
        diff = z_q[:, None, :] - z_tr[None, :, :]
        return np.min(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)

    def predict(
        self,
        x_full: np.ndarray,
        *,
        query_groups: Sequence[Any] | None = None,
        enforce_disjoint_groups: bool = False,
    ) -> dict[str, Any]:
        """Predict deterministic physical observable mean, posterior std, 95% PI, and OOD distance."""
        if enforce_disjoint_groups:
            if query_groups is None:
                raise ValueError("query_groups is required when enforce_disjoint_groups=True.")
            assert_group_disjoint(self.train_groups, query_groups, label=self.group_label)

        x_arr = np.asarray(x_full, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[1] != len(self.candidate_features):
            raise ValueError(
                f"Expected x_full with {len(self.candidate_features)} columns, got shape {x_arr.shape}."
            )
        if not np.isfinite(x_arr).all():
            raise ValueError("x_full must contain only finite descriptor values.")

        cols = list(self.selected_indices)
        x_sel = x_arr[:, cols]
        ridge_mean = np.asarray(self.ridge_model.predict(x_sel), dtype=np.float64).reshape(-1)
        gp_mean_raw, gp_std_raw, ood_sel_raw = self.gp_model.predict(
            x_sel, return_std=True, return_ood_distance=True
        )
        gp_mean = np.asarray(gp_mean_raw, dtype=np.float64).reshape(-1)
        gp_std = np.asarray(gp_std_raw, dtype=np.float64).reshape(-1)
        ood_sel = np.asarray(ood_sel_raw, dtype=np.float64).reshape(-1)
        ood_full = self._full_space_ood(x_arr)
        ood_dist = np.maximum(ood_full, ood_sel)
        is_ood = ood_dist > float(self.ood_threshold)

        lower_95 = gp_mean - 1.96 * gp_std
        upper_95 = gp_mean + 1.96 * gp_std

        if single:
            return {
                "target_name": self.target_name,
                "ridge_mean": float(ridge_mean[0]),
                "gp_mean": float(gp_mean[0]),
                "gp_std": float(gp_std[0]),
                "gp_lower_95": float(lower_95[0]),
                "gp_upper_95": float(upper_95[0]),
                "ood_distance_full": float(ood_full[0]),
                "ood_distance_selected": float(ood_sel[0]),
                "ood_distance": float(ood_dist[0]),
                "is_ood": bool(is_ood[0]),
                "data_category": self.data_category,
            }
        return {
            "target_name": self.target_name,
            "ridge_mean": ridge_mean,
            "gp_mean": gp_mean,
            "gp_std": gp_std,
            "gp_lower_95": lower_95,
            "gp_upper_95": upper_95,
            "ood_distance_full": ood_full,
            "ood_distance_selected": ood_sel,
            "ood_distance": ood_dist,
            "is_ood": is_ood,
            "data_category": self.data_category,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "candidate_features": list(self.candidate_features),
            "selected_features": list(self.selected_features),
            "selected_indices": list(self.selected_indices),
            "screening_result": self.screening_result.to_dict(),
            "ridge_model": self.ridge_model.to_dict(),
            "gp_model": self.gp_model.to_dict(),
            "train_groups": list(self.train_groups),
            "group_label": self.group_label,
            "ood_threshold": float(self.ood_threshold),
            "data_category": self.data_category,
        }


def fit_cross_material_prescreener(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    groups: Sequence[Any],
    target_name: str,
    max_features: int = 5,
    n_splits: int = 5,
    pruning_rule: Literal["1se", "min_cv"] = "1se",
    ood_threshold: float = 2.5,
    group_label: str = "parent_compound",
    holdout_groups: Sequence[Any] | None = None,
    data_category: str = "unverified_prediction",
) -> CrossMaterialPrescreener:
    """Fit a leakage-proof 1-SE pruned Ridge + RBF-GP pre-screener on physical observables."""
    validate_data_category(data_category)
    if data_category != "unverified_prediction":
        raise ValueError("Pre-screener outputs must carry data_category='unverified_prediction'.")
    clean_target = _validate_physical_target_name(target_name)
    if not 1 <= int(max_features) <= _MAX_ALLOWED_FEATURES:
        raise ValueError(f"max_features must be in [1, {_MAX_ALLOWED_FEATURES}], got {max_features}.")

    group_list = [str(g) for g in groups]
    if holdout_groups is not None:
        assert_group_disjoint(group_list, [str(g) for g in holdout_groups], label=group_label)

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    fnames = tuple(str(n) for n in feature_names)
    if x_arr.ndim != 2 or len(x_arr) != len(y_arr) or x_arr.shape[1] != len(fnames):
        raise ValueError("x, y, and feature_names must be finite and shape-aligned.")
    if len(group_list) != len(y_arr):
        raise ValueError("groups length must match number of samples.")

    uniq_groups = sorted(set(group_list))
    cap = min(int(max_features), len(fnames))
    screening_res, ridge_model = forward_select_and_prune(
        x_arr,
        y_arr,
        feature_names=fnames,
        groups=group_list,
        max_features=cap,
        n_splits=min(int(n_splits), len(uniq_groups)),
        pruning_rule=pruning_rule,
        target_name=clean_target,
        data_category="unverified_prediction",
    )
    cols = list(screening_res.selected_indices)
    gp_model = ClosedFormRBFGP.fit(
        x_arr[:, cols],
        y_arr,
        feature_names=screening_res.selected_features,
        target_name=clean_target,
        data_category="unverified_prediction",
    )

    mu_full = np.mean(x_arr, axis=0)
    sd_full = np.std(x_arr, axis=0)
    sd_full = np.where(sd_full > 1e-12, sd_full, 1.0)
    z_full = (x_arr - mu_full) / sd_full

    return CrossMaterialPrescreener(
        target_name=clean_target,
        candidate_features=fnames,
        selected_features=screening_res.selected_features,
        selected_indices=screening_res.selected_indices,
        screening_result=screening_res,
        ridge_model=ridge_model,
        gp_model=gp_model,
        train_x_full_mean=tuple(float(v) for v in mu_full),
        train_x_full_scale=tuple(float(v) for v in sd_full),
        train_x_full_z=tuple(tuple(float(v) for v in row) for row in z_full),
        train_groups=tuple(uniq_groups),
        group_label=str(group_label),
        ood_threshold=float(ood_threshold),
        data_category="unverified_prediction",
    )


def evaluate_lomo_prescreening(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    groups: Sequence[Any],
    target_name: str,
    inner_groups: Sequence[Any] | None = None,
    max_features: int = 5,
    pruning_rule: Literal["1se", "min_cv"] = "1se",
    ood_threshold: float = 2.5,
    top_k: int | None = None,
    group_label: str = "parent_compound",
    item_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run paired LOMO/LOFO benchmark: All-Features OLS vs 1-SE Pruned Ridge vs 1-SE Pruned RBF-GP.

    Strictly verifies zero group overlap via `assert_group_disjoint` on every fold.
    """
    clean_target = _validate_physical_target_name(target_name)
    if not 1 <= int(max_features) <= _MAX_ALLOWED_FEATURES:
        raise ValueError(f"max_features must be in [1, {_MAX_ALLOWED_FEATURES}], got {max_features}.")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    fnames = tuple(str(n) for n in feature_names)
    g_outer = np.asarray([str(g) for g in groups], dtype=object)
    g_inner = g_outer if inner_groups is None else np.asarray([str(g) for g in inner_groups], dtype=object)
    n = len(y_arr)
    if x_arr.ndim != 2 or len(x_arr) != n or x_arr.shape[1] != len(fnames) or len(g_outer) != n:
        raise ValueError("Aligned x, y, feature_names, and groups are required.")
    if len(g_inner) != n:
        raise ValueError("inner_groups must match sample count.")
    uniq_outer = sorted(set(g_outer.tolist()))
    if len(uniq_outer) < 2:
        raise ValueError("Need at least 2 distinct groups for LOMO/LOFO evaluation.")

    ids = tuple(f"row_{i}" for i in range(n)) if item_ids is None else tuple(str(s) for s in item_ids)
    k_eval = max(2, min(4, n // 3)) if top_k is None else int(top_k)

    pred_ols = np.zeros(n, dtype=np.float64)
    pred_ridge = np.zeros(n, dtype=np.float64)
    pred_gp = np.zeros(n, dtype=np.float64)
    std_gp = np.zeros(n, dtype=np.float64)
    ood_full = np.zeros(n, dtype=np.float64)
    ood_max = np.zeros(n, dtype=np.float64)
    is_ood = np.zeros(n, dtype=bool)

    fold_records: list[dict[str, Any]] = []
    selection_counts: Counter[str] = Counter()

    for held_group in uniq_outer:
        te_idx = np.where(g_outer == held_group)[0]
        tr_idx = np.where(g_outer != held_group)[0]
        tr_groups_outer = g_outer[tr_idx].tolist()
        te_groups_outer = g_outer[te_idx].tolist()
        assert_group_disjoint(tr_groups_outer, te_groups_outer, label=group_label)

        # 1. Unregularized all-features OLS baseline (alpha=0.0, train-only standardization).
        ols = ClosedFormRidge.fit(
            x_arr[tr_idx],
            y_arr[tr_idx],
            feature_names=fnames,
            alpha=0.0,
            target_name=clean_target,
            data_category="unverified_prediction",
        )
        pred_ols[te_idx] = np.asarray(ols.predict(x_arr[te_idx]), dtype=np.float64).reshape(-1)

        # 2 & 3. 1-SE pruned Ridge + 1-SE pruned RBF-GP fitted strictly inside the training fold.
        tr_inner = g_inner[tr_idx].tolist()
        if len(set(tr_inner)) < 2:
            # Fallback to sample-level indices only if an outer LOFO fold leaves 1 inner group;
            # never leaks held-out group because te_idx is completely excluded.
            tr_inner = [f"tr_sample_{i}" for i in range(len(tr_idx))]
        prescreener = fit_cross_material_prescreener(
            x_arr[tr_idx],
            y_arr[tr_idx],
            feature_names=fnames,
            groups=tr_inner,
            target_name=clean_target,
            max_features=max_features,
            n_splits=min(5, len(set(tr_inner))),
            pruning_rule=pruning_rule,
            ood_threshold=ood_threshold,
            group_label=group_label,
            holdout_groups=None,
        )
        # Re-verify outer group disjointness explicitly on the fitted prescreener context.
        assert_group_disjoint(tr_groups_outer, te_groups_outer, label=group_label)
        out = prescreener.predict(x_arr[te_idx])
        pred_ridge[te_idx] = np.asarray(out["ridge_mean"], dtype=np.float64).reshape(-1)
        pred_gp[te_idx] = np.asarray(out["gp_mean"], dtype=np.float64).reshape(-1)
        std_gp[te_idx] = np.asarray(out["gp_std"], dtype=np.float64).reshape(-1)
        ood_full[te_idx] = np.asarray(out["ood_distance_full"], dtype=np.float64).reshape(-1)
        ood_max[te_idx] = np.asarray(out["ood_distance"], dtype=np.float64).reshape(-1)
        is_ood[te_idx] = np.asarray(out["is_ood"], dtype=bool).reshape(-1)

        # Cross-check full-space OOD distance directly with min_normalized_feature_distance.
        min_fold_ood = min_normalized_feature_distance(x_arr[tr_idx], x_arr[te_idx])
        assert math.isclose(float(np.min(ood_full[te_idx])), min_fold_ood, rel_tol=1e-9, abs_tol=1e-9)

        for feat in prescreener.selected_features:
            selection_counts[feat] += 1

        fold_records.append(
            {
                "held_out_group": held_group,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "test_ids": [ids[i] for i in te_idx],
                "selected_features": list(prescreener.selected_features),
                "n_selected_features": len(prescreener.selected_features),
                "ridge_alpha": float(prescreener.ridge_model.alpha),
                "gp_length_scale": float(prescreener.gp_model.length_scale),
                "gp_noise_var": float(prescreener.gp_model.noise_var),
                "ols_rmse": float(np.sqrt(np.mean((pred_ols[te_idx] - y_arr[te_idx]) ** 2))),
                "ridge_rmse": float(np.sqrt(np.mean((pred_ridge[te_idx] - y_arr[te_idx]) ** 2))),
                "gp_rmse": float(np.sqrt(np.mean((pred_gp[te_idx] - y_arr[te_idx]) ** 2))),
                "gp_coverage_95": float(
                    np.mean(np.abs(y_arr[te_idx] - pred_gp[te_idx]) <= 1.96 * std_gp[te_idx])
                ),
                "mean_ood_distance": float(np.mean(ood_max[te_idx])),
                "ood_flag_rate": float(np.mean(is_ood[te_idx])),
            }
        )

    def _model_summary(pred: np.ndarray, *, sd: np.ndarray | None = None) -> dict[str, Any]:
        err = pred - y_arr
        out_m: dict[str, Any] = {
            "rmse": float(np.sqrt(np.mean(err * err))),
            "mae": float(np.mean(np.abs(err))),
            "spearman_rho": _safe_spearman(y_arr, pred),
            "top_k": int(k_eval),
            "top_k_recall": _topk_recall(y_arr, pred, k_eval),
        }
        if sd is not None:
            covered = np.abs(err) <= 1.96 * sd
            out_m["coverage_95"] = float(np.mean(covered))
            out_m["mean_interval_width_95"] = float(np.mean(2.0 * 1.96 * sd))
            out_m["ood_threshold"] = float(ood_threshold)
            out_m["ood_flag_rate"] = float(np.mean(is_ood))
            out_m["mean_ood_distance"] = float(np.mean(ood_max))
            out_m["min_ood_distance"] = float(np.min(ood_max))
            out_m["max_ood_distance"] = float(np.max(ood_max))
        return out_m

    per_item = [
        {
            "item_id": ids[i],
            "group": str(g_outer[i]),
            "truth": float(y_arr[i]),
            "ols_pred": float(pred_ols[i]),
            "ridge_pred": float(pred_ridge[i]),
            "gp_mean": float(pred_gp[i]),
            "gp_std": float(std_gp[i]),
            "gp_lower_95": float(pred_gp[i] - 1.96 * std_gp[i]),
            "gp_upper_95": float(pred_gp[i] + 1.96 * std_gp[i]),
            "covered_95": bool(abs(y_arr[i] - pred_gp[i]) <= 1.96 * std_gp[i]),
            "ood_distance": float(ood_max[i]),
            "is_ood": bool(is_ood[i]),
            "data_category": "unverified_prediction",
        }
        for i in range(n)
    ]

    return {
        "target_name": clean_target,
        "group_label": str(group_label),
        "n_samples": int(n),
        "n_groups": int(len(uniq_outer)),
        "groups": uniq_outer,
        "n_candidate_features": len(fnames),
        "candidate_features": list(fnames),
        "max_features_cap": int(max_features),
        "pruning_rule": pruning_rule,
        "data_category": "unverified_prediction",
        "empirical_tc_used": False,
        "models": {
            "all_features_ols": _model_summary(pred_ols),
            "pruned_1se_ridge": _model_summary(pred_ridge),
            "pruned_1se_rbf_gp": _model_summary(pred_gp, sd=std_gp),
        },
        "feature_selection_frequency": dict(selection_counts.most_common()),
        "fold_records": fold_records,
        "predictions": per_item,
    }


def build_sc0_sc1_atlas_dataset(
    *,
    target_observable: str = "mag_zb_magnon_mev",
    include_l1_exchange: bool = True,
    factory: FingerprintFactory | None = None,
) -> dict[str, Any]:
    """Assemble the SC0/SC1 experimental pilot atlas (15 conditions, 9 parents) for L0/L1 -> L2 screening.

    Strictly excludes virtual conditions (`is_experimental_condition == False`) and never reads Tc labels.
    """
    clean_target = _validate_physical_target_name(target_observable)
    all_rows = pilot_condition_dataset()
    exp_rows = [r for r in all_rows if r.is_experimental_condition]
    virtual_ids = [r.condition_id for r in all_rows if not r.is_experimental_condition]

    fac = FingerprintFactory() if factory is None else factory
    batch = fac.run_batch(exp_rows, max_cost_level="L2")
    by_cond: dict[str, dict[str, float | None]] = {}
    for rec in batch.records:
        by_cond.setdefault(rec.condition_id, {})[rec.feature_id] = (
            None if rec.value is None else float(rec.value)
        )

    use_layered_extra = clean_target.startswith(("corr_", "rixs_", "spec_xas_"))
    l0_feats = list(_SC0_SC1_L0_BASE_FEATURES)
    if use_layered_extra:
        l0_feats.extend(_SC0_SC1_L0_LAYERED_EXTRA)

    feature_names = [*l0_feats, "pressure_gpa", "doping_level"]
    if include_l1_exchange:
        feature_names.append("mag_j1_mev")

    labeled_x: list[list[float]] = []
    labeled_y: list[float] = []
    labeled_parents: list[str] = []
    labeled_families: list[str] = []
    labeled_ids: list[str] = []

    unlabeled_compatible: list[dict[str, Any]] = []
    out_of_domain_controls: list[dict[str, Any]] = []

    for row in exp_rows:
        cmap = by_cond[row.condition_id]
        target_val = cmap.get(clean_target)
        raw_vals: dict[str, float | None] = {f: cmap.get(f) for f in l0_feats}
        raw_vals["pressure_gpa"] = float(row.pressure_gpa)
        raw_vals["doping_level"] = float(row.doping_level)
        if include_l1_exchange:
            raw_vals["mag_j1_mev"] = cmap.get("mag_j1_mev")

        missing_feats = [f for f in feature_names if raw_vals[f] is None or not math.isfinite(float(raw_vals[f]))]
        if target_val is not None and not missing_feats:
            labeled_x.append([float(raw_vals[f]) for f in feature_names])
            labeled_y.append(float(target_val))
            labeled_parents.append(row.parent_compound)
            labeled_families.append(row.material_family)
            labeled_ids.append(row.condition_id)
        else:
            # Check L0-only compatibility for screening unresolved experimental conditions.
            l0_only_names = [*_SC0_SC1_L0_BASE_FEATURES, "pressure_gpa", "doping_level"]
            l0_missing = [
                f for f in l0_only_names if (cmap.get(f) if f not in ("pressure_gpa", "doping_level") else raw_vals[f]) is None
            ]
            entry = {
                "condition_id": row.condition_id,
                "parent_compound": row.parent_compound,
                "material_family": row.material_family,
                "pressure_gpa": float(row.pressure_gpa),
                "doping_level": float(row.doping_level),
                "missing_target": clean_target,
                "missing_features": missing_feats,
                "l0_missing_features": l0_missing,
            }
            if l0_missing:
                entry["ood_domain_reason"] = (
                    f"Out-of-domain control lacking required L0 structural network: {l0_missing}"
                )
                out_of_domain_controls.append(entry)
            else:
                entry["l0_feature_vector"] = [
                    float(row.pressure_gpa)
                    if f == "pressure_gpa"
                    else (float(row.doping_level) if f == "doping_level" else float(cmap[f]))
                    for f in l0_only_names
                ]
                unlabeled_compatible.append(entry)

    return {
        "target_observable": clean_target,
        "include_l1_exchange": bool(include_l1_exchange),
        "total_experimental_conditions": len(exp_rows),
        "total_independent_parents": len({r.parent_compound for r in exp_rows}),
        "all_independent_parents": sorted({r.parent_compound for r in exp_rows}),
        "excluded_virtual_condition_ids": virtual_ids,
        "feature_names": tuple(feature_names),
        "x": np.asarray(labeled_x, dtype=np.float64),
        "y": np.asarray(labeled_y, dtype=np.float64),
        "groups": tuple(labeled_parents),
        "families": tuple(labeled_families),
        "condition_ids": tuple(labeled_ids),
        "unlabeled_l0_compatible": unlabeled_compatible,
        "out_of_domain_controls": out_of_domain_controls,
        "source_data_category": "dft_computed",
    }


def score_unlabeled_sc0_sc1_candidates(
    *,
    target_observable: str = "mag_zb_magnon_mev",
    max_features: int = 5,
    ood_threshold: float = 2.5,
    factory: FingerprintFactory | None = None,
) -> dict[str, Any]:
    """Fit a pure-L0 pre-screener on labeled SC0/SC1 parents and prioritize unresolved experimental parents.

    Enforces strict parent-compound disjointness between labeled training parents and unresolved query parents.
    """
    dataset = build_sc0_sc1_atlas_dataset(
        target_observable=target_observable,
        include_l1_exchange=False,
        factory=factory,
    )
    prescreener = fit_cross_material_prescreener(
        dataset["x"],
        dataset["y"],
        feature_names=dataset["feature_names"],
        groups=dataset["groups"],
        target_name=target_observable,
        max_features=max_features,
        pruning_rule="1se",
        ood_threshold=ood_threshold,
        group_label="parent_compound",
        holdout_groups=[c["parent_compound"] for c in dataset["unlabeled_l0_compatible"]],
    )

    scored: list[dict[str, Any]] = []
    if dataset["unlabeled_l0_compatible"]:
        x_q = np.asarray([c["l0_feature_vector"] for c in dataset["unlabeled_l0_compatible"]], dtype=np.float64)
        q_parents = [c["parent_compound"] for c in dataset["unlabeled_l0_compatible"]]
        preds = prescreener.predict(x_q, query_groups=q_parents, enforce_disjoint_groups=True)
        for i, item in enumerate(dataset["unlabeled_l0_compatible"]):
            scored.append(
                {
                    "condition_id": item["condition_id"],
                    "parent_compound": item["parent_compound"],
                    "material_family": item["material_family"],
                    "pressure_gpa": item["pressure_gpa"],
                    "ridge_mean": float(preds["ridge_mean"][i]),
                    "gp_mean": float(preds["gp_mean"][i]),
                    "gp_std": float(preds["gp_std"][i]),
                    "gp_lower_95": float(preds["gp_lower_95"][i]),
                    "gp_upper_95": float(preds["gp_upper_95"][i]),
                    "ood_distance": float(preds["ood_distance"][i]),
                    "is_ood": bool(preds["is_ood"][i]),
                    "recommended_action": (
                        "trigger_native_dfpt_lswt_fallback"
                        if bool(preds["is_ood"][i])
                        else "prioritize_in_domain_l2_verification"
                    ),
                    "data_category": "unverified_prediction",
                }
            )
        scored.sort(key=lambda r: (-r["gp_mean"], r["condition_id"]))

    return {
        "target_observable": target_observable,
        "data_category": "unverified_prediction",
        "selected_l0_features": list(prescreener.selected_features),
        "train_parents": list(prescreener.train_groups),
        "scored_unlabeled_conditions": scored,
        "out_of_domain_controls": dataset["out_of_domain_controls"],
        "empirical_tc_used": False,
    }


def evaluate_multifidelity_screening_pareto(
    *,
    pressures_gpa: Sequence[float] = (0.0, 5.0, 12.0),
    strains: Sequence[float] = (-0.015, 0.0, 0.015),
    ood_threshold: float = 2.5,
    max_features: int = 5,
    lswt_n_q: int = 10,
) -> dict[str, Any]:
    """Run live multi-fidelity LSWT physical-parameter screening under LOMO & LOFO with Pareto preservation.

    Uses MatterCU's `CandidateGenerator`, `BirchMurnaghanEOS`, `SpinHamiltonian`, and `MaterialsScreener`
    across 6 independent parent oxide compounds (cuprates & nickelates). Explicitly verifies that
    multi-objective `pareto_non_dominated_ranks` (`maximize magnon_bandwidth_mev`, `minimize volume_ang3`)
    remains intact and is NEVER collapsed into an empirical Tc ranking.
    """
    parent_specs = (
        ("SrCuO2", "cuprate", presets.srcuo2(), 174.3, 0.0, 1, 150.0, 11.0, 1.32),
        ("La2CuO4", "cuprate", presets.la2cuo4(), 138.3, 0.0, 1, 145.0, 11.0, 1.32),
        ("NdNiO2", "nickelate", presets.ndnio2(), 30.0, 0.0, 1, 150.0, 10.0, 1.24),
        ("PrNiO2", "nickelate", presets.prnio2(), 33.5, 0.0, 1, 150.0, 10.0, 1.24),
        ("SmNiO2", "nickelate", presets.smnio2(), 27.5, 0.0, 1, 150.0, 10.0, 1.24),
        ("La3Ni2O7", "nickelate", presets.la3ni2o7(), 82.9, 145.6, 2, 160.0, 10.0, 1.24),
    )

    candidates: list[CandidateMaterial] = []
    for pname, fam, base_mat, j1_0, jp_0, n_lay, b0, tm_ve, tm_r in parent_specs:
        eos = BirchMurnaghanEOS(v0_ang3=base_mat.volume, b0_gpa=b0)
        a0 = float(np.linalg.norm(base_mat.lattice[0]))
        c0 = float(np.linalg.norm(base_mat.lattice[2]))
        grid = CandidateGenerator.from_pressure_strain_grid(
            base_mat,
            eos=eos,
            pressures_gpa=pressures_gpa,
            strains=strains,
            poisson_ratio=0.25,
        )
        for cand in grid:
            eps_val = float(cand.strain or 0.0)
            cand.candidate_id = f"{pname}_P{cand.pressure_gpa:.0f}_eps{eps_val:+.3f}"
            cand.metadata.update(
                parent_compound=pname,
                material_family=fam,
                j1_0_mev=j1_0,
                jp_0_mev=jp_0,
                n_layers=n_lay,
                a0_ang=a0,
                c0_ang=c0,
                tm_valence_e=tm_ve,
                tm_covalent_r_ang=tm_r,
            )
            candidates.append(cand)

    def _build_hamiltonian(cand: CandidateMaterial) -> SpinHamiltonian:
        m = cand.metadata
        a_cur = float(np.linalg.norm(cand.material.lattice[0]))
        j1 = float(m["j1_0_mev"]) * ((float(m["a0_ang"]) / max(a_cur, 1e-6)) ** 10)
        j2 = -0.06 * j1 if m["material_family"] == "cuprate" else 0.04 * j1
        if int(m["n_layers"]) == 2:
            c_cur = float(np.linalg.norm(cand.material.lattice[2]))
            jp = float(m["jp_0_mev"]) * ((float(m["c0_ang"]) / max(c_cur, 1e-6)) ** 7)
            ham = SpinHamiltonian.bilayer_heisenberg(J_parallel=j1, J_perp=jp, d_perp=3.87)
        else:
            ham = SpinHamiltonian.heisenberg_square(J1=j1, J2=j2)
        ham.metadata["data_category"] = "unverified_prediction"
        ham.metadata["reference"] = "Harrison d^-10 scaling + Colpa LSWT multi-fidelity benchmark"
        return ham

    objectives = {"magnon_bandwidth_mev": "maximize", "volume_ang3": "minimize"}
    screener = MaterialsScreener(
        hamiltonian_builder=_build_hamiltonian,
        criteria=ScreeningCriteria(
            min_interatomic_dist_ang=1.0,
            require_lswt_stable=True,
            objectives=objectives,
        ),
        lswt_n_q=lswt_n_q,
    )
    screen_res = screener.screen(candidates)
    eval_by_id = {ev.candidate.candidate_id: ev for ev in screen_res.evaluations}
    ordered_evals = [eval_by_id[c.candidate_id] for c in candidates]
    true_ranks = pareto_non_dominated_ranks(ordered_evals, objectives)
    true_front_ids = sorted(
        candidates[i].candidate_id for i, r in enumerate(true_ranks) if r == 0
    )

    feature_names = (
        "volume_per_atom_ang3",
        "a_plane_ang",
        "c_over_a",
        "pressure_gpa",
        "inplane_strain",
        "n_layers",
        "tm_valence_e",
        "tm_covalent_r_ang",
        "min_interatomic_dist_ang",
        "low_fid_j1_mev",
    )
    x_rows: list[list[float]] = []
    y_rows: list[float] = []
    parent_groups: list[str] = []
    family_groups: list[str] = []
    cand_ids: list[str] = []

    for cand, ev in zip(candidates, ordered_evals, strict=True):
        m = cand.metadata
        a_cur = float(np.linalg.norm(cand.material.lattice[0]))
        c_cur = float(np.linalg.norm(cand.material.lattice[2]))
        v_atom = float(cand.material.volume) / max(len(cand.material.sites), 1)
        j1_lf = float(m["j1_0_mev"]) * ((float(m["a0_ang"]) / max(a_cur, 1e-6)) ** 10)
        x_rows.append(
            [
                v_atom,
                a_cur,
                c_cur / max(a_cur, 1e-6),
                float(cand.pressure_gpa),
                float(cand.strain or 0.0),
                float(m["n_layers"]),
                float(m["tm_valence_e"]),
                float(m["tm_covalent_r_ang"]),
                float(ev.observables["min_interatomic_dist_ang"]),
                j1_lf,
            ]
        )
        y_rows.append(float(ev.observables["magnon_bandwidth_mev"]))
        parent_groups.append(str(m["parent_compound"]))
        family_groups.append(str(m["material_family"]))
        cand_ids.append(cand.candidate_id)

    x_mat = np.asarray(x_rows, dtype=np.float64)
    y_vec = np.asarray(y_rows, dtype=np.float64)

    lomo_eval = evaluate_lomo_prescreening(
        x_mat,
        y_vec,
        feature_names=feature_names,
        groups=parent_groups,
        target_name="magnon_bandwidth_mev",
        max_features=max_features,
        pruning_rule="1se",
        ood_threshold=ood_threshold,
        top_k=8,
        group_label="parent_compound",
        item_ids=cand_ids,
    )
    lofo_eval = evaluate_lomo_prescreening(
        x_mat,
        y_vec,
        feature_names=feature_names,
        groups=family_groups,
        inner_groups=parent_groups,
        target_name="magnon_bandwidth_mev",
        max_features=max_features,
        pruning_rule="1se",
        ood_threshold=ood_threshold,
        top_k=8,
        group_label="material_family",
        item_ids=cand_ids,
    )

    # Evaluate multi-objective Pareto-front preservation using out-of-sample LOMO surrogate predictions
    # while keeping `pareto_non_dominated_ranks` completely intact (NEVER empirical Tc ranking).
    pareto_preservation: dict[str, Any] = {
        "objectives": dict(objectives),
        "true_pareto_front_ids": true_front_ids,
        "n_true_pareto_front": len(true_front_ids),
        "pareto_ranks_preserved_intact": True,
        "empirical_tc_ranking_used": False,
    }
    pred_by_id = {row["item_id"]: row for row in lomo_eval["predictions"]}
    for key, field_name in (("pruned_1se_ridge", "ridge_pred"), ("pruned_1se_rbf_gp", "gp_mean")):
        surr_evals: list[CandidateEvaluation] = []
        for ev in ordered_evals:
            ev_copy = deepcopy(ev)
            ev_copy.observables["magnon_bandwidth_mev"] = float(pred_by_id[ev.candidate.candidate_id][field_name])
            ev_copy.data_category = "unverified_prediction"
            surr_evals.append(ev_copy)
        surr_ranks = pareto_non_dominated_ranks(surr_evals, objectives)
        surr_front = sorted(
            candidates[i].candidate_id for i, r in enumerate(surr_ranks) if r == 0
        )
        surr_top2 = {
            candidates[i].candidate_id for i, r in enumerate(surr_ranks) if r is not None and r <= 1
        }
        true_set = set(true_front_ids)
        pareto_preservation[key] = {
            "predicted_pareto_front_ids": surr_front,
            "n_predicted_pareto_front": len(surr_front),
            "front_recall": float(len(true_set & set(surr_front)) / max(len(true_set), 1)),
            "front_precision": float(len(true_set & set(surr_front)) / max(len(surr_front), 1)),
            "front_in_top2_shells_recall": float(len(true_set & surr_top2) / max(len(true_set), 1)),
        }

    return {
        "schema": "mattercu.screening.multifidelity_lswt_pareto.v1",
        "data_category": "unverified_prediction",
        "n_candidates": len(candidates),
        "n_passed_filters": len(screen_res.passed),
        "n_independent_parents": len(parent_specs),
        "n_independent_families": len({p[1] for p in parent_specs}),
        "lomo_parent_grouped": lomo_eval,
        "lofo_family_grouped": lofo_eval,
        "pareto_preservation": pareto_preservation,
    }


def _s8_material_family(composition: str) -> str:
    comp = str(composition)
    if "Cu" in comp:
        return "cuprate"
    if "Ni" in comp:
        return "nickelate"
    if "Fe" in comp:
        return "altermagnet"
    return comp.lower()


def evaluate_s8_cross_material_lofo(
    *,
    s8_summary_path: Path | None = None,
    target_observable: str = "magnon_zone_boundary_mev",
    include_l1_j1: bool = True,
    ood_threshold: float = 2.5,
    max_features: int = 5,
) -> dict[str, Any]:
    """Evaluate LOMO (6 compositions) and 3-family LOFO on the frozen S8 cross-material oxide archive."""
    clean_target = _validate_physical_target_name(target_observable)
    path = _DEFAULT_S8_SUMMARY_PATH if s8_summary_path is None else Path(s8_summary_path)
    s8 = json.loads(path.read_text(encoding="utf-8"))
    ens = s8["ensembles_and_stability"]
    base_fnames = list(ens["feature_names"])
    members = [m for m in ens["reference_members"] if clean_target in m["native_observables"]]

    feature_names = [*base_fnames, "J1_eff_mev"] if include_l1_j1 else list(base_fnames)
    x_rows: list[list[float]] = []
    y_rows: list[float] = []
    compositions: list[str] = []
    families: list[str] = []
    ids: list[str] = []

    for m in members:
        row = [float(v) for v in m["feature_vector"]]
        if include_l1_j1:
            row.append(float(m["native_observables"]["J1_eff_mev"]))
        x_rows.append(row)
        y_rows.append(float(m["native_observables"][clean_target]))
        comp = str(m["composition"])
        compositions.append(comp)
        families.append(_s8_material_family(comp))
        ids.append(str(m["id"]))

    x_mat = np.asarray(x_rows, dtype=np.float64)
    y_vec = np.asarray(y_rows, dtype=np.float64)

    lomo_comp = evaluate_lomo_prescreening(
        x_mat,
        y_vec,
        feature_names=feature_names,
        groups=compositions,
        target_name=clean_target,
        max_features=max_features,
        pruning_rule="1se",
        ood_threshold=ood_threshold,
        top_k=6,
        group_label="composition",
        item_ids=ids,
    )
    lofo_fam = evaluate_lomo_prescreening(
        x_mat,
        y_vec,
        feature_names=feature_names,
        groups=families,
        inner_groups=compositions,
        target_name=clean_target,
        max_features=max_features,
        pruning_rule="1se",
        ood_threshold=ood_threshold,
        top_k=6,
        group_label="material_family",
        item_ids=ids,
    )
    return {
        "schema": "mattercu.screening.s8_cross_material_lofo.v1",
        "data_category": "unverified_prediction",
        "source_archive": path.name,
        "include_l1_j1": bool(include_l1_j1),
        "target_observable": clean_target,
        "n_members": len(members),
        "n_compositions": len(set(compositions)),
        "n_families": len(set(families)),
        "lomo_composition_grouped": lomo_comp,
        "lofo_family_grouped": lofo_fam,
    }
