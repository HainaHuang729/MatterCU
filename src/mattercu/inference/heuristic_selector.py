"""Zero-dependency heuristic learning core: grouped forward feature selection, 1-SE pruning,
closed-form ridge / RBF-GP models, and shallow explicit CART decision trees.

All learners in this module avoid deep learning and gradient-based black-box training.
Every fitted model serializes to an explicit, human-inspectable JSON representation and
carries a validated MatterCU scientific provenance tag.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

import numpy as np

from mattercu.constants import validate_data_category

__all__ = [
    "ClosedFormRBFGP",
    "ClosedFormRidge",
    "ExplicitDecisionTree",
    "FeatureScreeningResult",
    "assert_group_disjoint",
    "forward_select_and_prune",
    "grouped_kfold_indices",
    "min_normalized_feature_distance",
]

_DEFAULT_ALPHA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def assert_group_disjoint(
    train_groups: Sequence[Any],
    holdout_groups: Sequence[Any],
    *,
    label: str = "groups",
) -> None:
    """Raise ValueError if train and holdout share any group identifier."""
    overlap = set(train_groups) & set(holdout_groups)
    if overlap:
        sample = sorted(str(x) for x in overlap)[:5]
        raise ValueError(f"Leakage detected: overlapping {label} between train and holdout: {sample}")


def min_normalized_feature_distance(x_train: np.ndarray, x_holdout: np.ndarray) -> float:
    """Return minimum Euclidean distance between holdout and train rows after train-only z-scoring."""
    xt = np.asarray(x_train, dtype=np.float64)
    xh = np.asarray(x_holdout, dtype=np.float64)
    if xt.ndim != 2 or xh.ndim != 2 or xt.shape[1] != xh.shape[1]:
        raise ValueError("x_train and x_holdout must be 2D arrays with matching column count.")
    if len(xt) == 0 or len(xh) == 0:
        raise ValueError("x_train and x_holdout must be non-empty.")
    mu = np.mean(xt, axis=0)
    sd = np.std(xt, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    zt = (xt - mu) / sd
    zh = (xh - mu) / sd
    diff = zh[:, None, :] - zt[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    return float(np.min(dists))


def grouped_kfold_indices(
    groups: Sequence[Any],
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic grouped K-fold indices (degenerates to Leave-One-Group-Out if groups <= n_splits)."""
    n = len(groups)
    if n < 2:
        raise ValueError("Need at least 2 samples for grouped cross-validation.")
    group_arr = np.asarray([str(g) for g in groups], dtype=object)
    unique_groups = sorted(set(group_arr.tolist()))
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct groups for grouped cross-validation.")
    k = min(max(2, int(n_splits)), len(unique_groups))

    # Deterministic balanced round-robin assignment sorted by (-group_size, group_name)
    counts = {g: int(np.sum(group_arr == g)) for g in unique_groups}
    ordered = sorted(unique_groups, key=lambda g: (-counts[g], g))
    fold_groups: list[set[str]] = [set() for _ in range(k)]
    fold_sizes = [0] * k
    for g in ordered:
        best_f = int(np.argmin(fold_sizes))
        fold_groups[best_f].add(g)
        fold_sizes[best_f] += counts[g]

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(n, dtype=np.intp)
    for fg in fold_groups:
        val_mask = np.isin(group_arr, list(fg))
        val_idx = all_idx[val_mask]
        tr_idx = all_idx[~val_mask]
        if len(tr_idx) == 0 or len(val_idx) == 0:
            continue
        splits.append((tr_idx, val_idx))
    if len(splits) < 2:
        raise ValueError("Could not form at least 2 non-empty grouped folds.")
    return splits


@dataclass(frozen=True)
class ClosedFormRidge:
    """Standardized L2-regularized linear model fitted in exact closed form."""

    feature_names: tuple[str, ...]
    mean_: tuple[float, ...]
    scale_: tuple[float, ...]
    coef_: tuple[float, ...]
    intercept_: float
    alpha: float
    target_name: str = "target"
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        p = len(self.feature_names)
        if not (len(self.mean_) == len(self.scale_) == len(self.coef_) == p):
            raise ValueError("Feature names, mean_, scale_, and coef_ must have identical length.")
        if not math.isfinite(self.intercept_) or not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError("intercept_ must be finite and alpha must be finite and nonnegative.")

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str],
        alpha: float = 1.0,
        target_name: str = "target",
        data_category: str = "unverified_prediction",
    ) -> ClosedFormRidge:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if x_arr.ndim != 2 or len(x_arr) != len(y_arr):
            raise ValueError("x must be 2D and match length of y.")
        if x_arr.shape[1] != len(feature_names):
            raise ValueError("Number of columns in x must match feature_names.")
        if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
            raise ValueError("x and y must contain only finite values.")
        if alpha < 0.0 or not math.isfinite(alpha):
            raise ValueError("alpha must be finite and nonnegative.")

        mu = np.mean(x_arr, axis=0)
        sd = np.std(x_arr, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        z = (x_arr - mu) / sd
        y_mean = float(np.mean(y_arr))
        yc = y_arr - y_mean

        p = x_arr.shape[1]
        if p == 0:
            w = np.zeros(0, dtype=np.float64)
        else:
            gram = z.T @ z + float(alpha) * np.eye(p, dtype=np.float64)
            rhs = z.T @ yc
            try:
                w = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                w = np.linalg.lstsq(gram, rhs, rcond=None)[0]

        return cls(
            feature_names=tuple(str(n) for n in feature_names),
            mean_=tuple(float(v) for v in mu),
            scale_=tuple(float(v) for v in sd),
            coef_=tuple(float(v) for v in w),
            intercept_=y_mean,
            alpha=float(alpha),
            target_name=str(target_name),
            data_category=data_category,
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]
        p = len(self.feature_names)
        if x_arr.shape[1] != p:
            raise ValueError(f"Expected {p} features, got {x_arr.shape[1]}.")
        if p == 0:
            out = np.full(len(x_arr), self.intercept_, dtype=np.float64)
        else:
            mu = np.asarray(self.mean_, dtype=np.float64)
            sd = np.asarray(self.scale_, dtype=np.float64)
            w = np.asarray(self.coef_, dtype=np.float64)
            out = self.intercept_ + ((x_arr - mu) / sd) @ w
        return float(out[0]) if single else out

    def predict_mapping(self, features: dict[str, float]) -> float:
        vec = np.array([float(features[k]) for k in self.feature_names], dtype=np.float64)
        return float(self.predict(vec))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ClosedFormRidge:
        return cls(
            feature_names=tuple(payload["feature_names"]),
            mean_=tuple(float(v) for v in payload["mean_"]),
            scale_=tuple(float(v) for v in payload["scale_"]),
            coef_=tuple(float(v) for v in payload["coef_"]),
            intercept_=float(payload["intercept_"]),
            alpha=float(payload["alpha"]),
            target_name=str(payload.get("target_name", "target")),
            data_category=str(payload.get("data_category", "unverified_prediction")),
        )


@dataclass(frozen=True)
class ClosedFormRBFGP:
    """Exact small-sample Gaussian Process with RBF kernel and grid-selected hyperparameters.

    Provides closed-form predictive mean, calibrated posterior standard deviation, and
    standardized nearest-neighbor OOD distance without gradient-based training.
    """

    feature_names: tuple[str, ...]
    mean_: tuple[float, ...]
    scale_: tuple[float, ...]
    y_mean_: float
    y_scale_: float
    length_scale: float
    noise_var: float
    signal_var: float
    x_train_z: tuple[tuple[float, ...], ...]
    alpha_vec: tuple[float, ...]
    l_chol: tuple[tuple[float, ...], ...]
    target_name: str = "target"
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)

    @staticmethod
    def _rbf_kernel(z1: np.ndarray, z2: np.ndarray, length_scale: float, signal_var: float) -> np.ndarray:
        diff = z1[:, None, :] - z2[None, :, :]
        sq = np.sum(diff * diff, axis=2)
        return float(signal_var) * np.exp(-0.5 * sq / max(float(length_scale) ** 2, 1e-12))

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str],
        length_scale_grid: Sequence[float] = (0.75, 1.5, 3.0, 6.0),
        noise_var_grid: Sequence[float] = (1e-2, 5e-2, 2e-1, 5e-1),
        target_name: str = "target",
        data_category: str = "unverified_prediction",
    ) -> ClosedFormRBFGP:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if x_arr.ndim != 2 or len(x_arr) != len(y_arr) or len(x_arr) < 2:
            raise ValueError("Need at least 2 aligned rows to fit ClosedFormRBFGP.")
        if x_arr.shape[1] != len(feature_names):
            raise ValueError("feature_names must match x.shape[1].")
        if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
            raise ValueError("x and y must be finite.")

        mu = np.mean(x_arr, axis=0)
        sd = np.std(x_arr, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        z = (x_arr - mu) / sd

        y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        if y_std <= 1e-12:
            y_std = 1.0
        yc = (y_arr - y_mean) / y_std

        n = len(z)
        eye = np.eye(n, dtype=np.float64)
        best_lml = -np.inf
        best: tuple[float, float, np.ndarray, np.ndarray] | None = None
        signal_var = 1.0

        for ls in length_scale_grid:
            k_base = cls._rbf_kernel(z, z, float(ls), signal_var)
            for nv in noise_var_grid:
                k_mat = k_base + (float(nv) + 1e-6) * eye
                try:
                    l_mat = np.linalg.cholesky(k_mat)
                except np.linalg.LinAlgError:
                    continue
                alpha_v = np.linalg.solve(l_mat.T, np.linalg.solve(l_mat, yc))
                logdet = 2.0 * float(np.sum(np.log(np.diag(l_mat))))
                lml = -0.5 * float(yc @ alpha_v) - 0.5 * logdet - 0.5 * n * math.log(2.0 * math.pi)
                if lml > best_lml:
                    best_lml = lml
                    best = (float(ls), float(nv), alpha_v, l_mat)

        if best is None:
            raise RuntimeError("Failed to Cholesky-factorize GP kernel over hyperparameter grid.")

        ls_best, nv_best, alpha_best, l_best = best
        return cls(
            feature_names=tuple(str(n) for n in feature_names),
            mean_=tuple(float(v) for v in mu),
            scale_=tuple(float(v) for v in sd),
            y_mean_=y_mean,
            y_scale_=y_std,
            length_scale=ls_best,
            noise_var=nv_best,
            signal_var=signal_var,
            x_train_z=tuple(tuple(float(v) for v in row) for row in z),
            alpha_vec=tuple(float(v) for v in alpha_best),
            l_chol=tuple(tuple(float(v) for v in row) for row in l_best),
            target_name=str(target_name),
            data_category=data_category,
        )

    def predict(
        self,
        x: np.ndarray,
        *,
        return_std: bool = False,
        return_ood_distance: bool = False,
    ) -> Any:
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]
        mu = np.asarray(self.mean_, dtype=np.float64)
        sd = np.asarray(self.scale_, dtype=np.float64)
        z_q = (x_arr - mu) / sd
        z_tr = np.asarray(self.x_train_z, dtype=np.float64)
        alpha_v = np.asarray(self.alpha_vec, dtype=np.float64)
        l_mat = np.asarray(self.l_chol, dtype=np.float64)

        k_star = self._rbf_kernel(z_q, z_tr, self.length_scale, self.signal_var)
        mean_pred = self.y_mean_ + self.y_scale_ * (k_star @ alpha_v)

        out_mean: Any = float(mean_pred[0]) if single else mean_pred
        if not return_std and not return_ood_distance:
            return out_mean

        v = np.linalg.solve(l_mat, k_star.T)
        var_z = np.maximum(self.signal_var + self.noise_var - np.sum(v * v, axis=0), 1e-12)
        std_pred = self.y_scale_ * np.sqrt(var_z)
        out_std: Any = float(std_pred[0]) if single else std_pred

        if not return_ood_distance:
            return out_mean, out_std

        diff = z_q[:, None, :] - z_tr[None, :, :]
        nn_dist = np.min(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)
        out_ood: Any = float(nn_dist[0]) if single else nn_dist
        return (out_mean, out_std, out_ood) if return_std else (out_mean, out_ood)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExplicitDecisionTree:
    """Shallow pruned CART tree (max_depth <= 3) with explicit human-readable split rules."""

    feature_names: tuple[str, ...]
    mode: Literal["regression", "classification"]
    max_depth: int
    min_samples_leaf: int
    root: dict[str, Any]
    classes_: tuple[str, ...] = ()
    target_name: str = "target"
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.mode not in ("regression", "classification"):
            raise ValueError(f"Invalid mode {self.mode!r}; expected 'regression' or 'classification'.")
        if not 1 <= int(self.max_depth) <= 3:
            raise ValueError("ExplicitDecisionTree enforces max_depth in [1, 3] for interpretability.")

    @staticmethod
    def _impurity_reg(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        return float(np.var(y))

    @staticmethod
    def _impurity_cls(y_idx: np.ndarray, n_classes: int) -> float:
        if len(y_idx) == 0:
            return 0.0
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        probs = counts / float(len(y_idx))
        return float(1.0 - np.sum(probs * probs))

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: Sequence[Any],
        *,
        feature_names: Sequence[str],
        mode: Literal["regression", "classification"] = "regression",
        max_depth: int = 2,
        min_samples_leaf: int = 3,
        min_impurity_decrease: float = 1e-4,
        target_name: str = "target",
        data_category: str = "unverified_prediction",
    ) -> ExplicitDecisionTree:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != len(feature_names):
            raise ValueError("x must be 2D with columns matching feature_names.")
        if not np.isfinite(x_arr).all():
            raise ValueError("x must be finite.")
        if not 1 <= int(max_depth) <= 3:
            raise ValueError("max_depth must be in [1, 3].")
        min_leaf = max(1, int(min_samples_leaf))
        fnames = tuple(str(n) for n in feature_names)

        if mode == "regression":
            y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
            if len(y_arr) != len(x_arr) or not np.isfinite(y_arr).all():
                raise ValueError("Regression y must be finite and aligned with x.")
            classes: tuple[str, ...] = ()
        else:
            y_str = [str(v) for v in y]
            if len(y_str) != len(x_arr):
                raise ValueError("Classification y must be aligned with x.")
            classes = tuple(sorted(set(y_str)))
            cls_to_i = {c: i for i, c in enumerate(classes)}
            y_arr = np.array([cls_to_i[v] for v in y_str], dtype=np.intp)

        def make_leaf(idx: np.ndarray) -> dict[str, Any]:
            if mode == "regression":
                return {"leaf": True, "value": float(np.mean(y_arr[idx])), "n": int(len(idx))}
            counts = np.bincount(y_arr[idx], minlength=len(classes))
            best_c = int(np.argmax(counts))
            return {
                "leaf": True,
                "value": classes[best_c],
                "n": int(len(idx)),
                "support": {classes[i]: int(counts[i]) for i in range(len(classes)) if counts[i] > 0},
            }

        def build(idx: np.ndarray, depth: int) -> dict[str, Any]:
            n_node = len(idx)
            if depth >= max_depth or n_node < 2 * min_leaf:
                return make_leaf(idx)
            y_sub = y_arr[idx]
            parent_imp = (
                cls._impurity_reg(y_sub)
                if mode == "regression"
                else cls._impurity_cls(y_sub, len(classes))
            )
            if parent_imp <= 1e-12:
                return make_leaf(idx)

            best_gain = float(min_impurity_decrease)
            best_split: tuple[int, float, np.ndarray, np.ndarray] | None = None

            for col in range(x_arr.shape[1]):
                vals = x_arr[idx, col]
                uniq = np.unique(vals)
                if len(uniq) < 2:
                    continue
                thresholds = 0.5 * (uniq[:-1] + uniq[1:])
                # Cap candidate split evaluations deterministically on wide continuous columns
                if len(thresholds) > 32:
                    qs = np.linspace(0.05, 0.95, 32)
                    thresholds = np.unique(np.quantile(vals, qs))
                for thr in thresholds:
                    left_m = vals <= thr
                    n_l = int(np.sum(left_m))
                    n_r = n_node - n_l
                    if n_l < min_leaf or n_r < min_leaf:
                        continue
                    y_l = y_sub[left_m]
                    y_r = y_sub[~left_m]
                    if mode == "regression":
                        imp_l = cls._impurity_reg(y_l)
                        imp_r = cls._impurity_reg(y_r)
                    else:
                        imp_l = cls._impurity_cls(y_l, len(classes))
                        imp_r = cls._impurity_cls(y_r, len(classes))
                    gain = parent_imp - (n_l * imp_l + n_r * imp_r) / float(n_node)
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (col, float(thr), idx[left_m], idx[~left_m])

            if best_split is None:
                return make_leaf(idx)

            col, thr, left_idx, right_idx = best_split
            left_node = build(left_idx, depth + 1)
            right_node = build(right_idx, depth + 1)
            # Collapse trivial sibling leaves that predict identical values
            if left_node.get("leaf") and right_node.get("leaf"):
                if mode == "classification" and left_node["value"] == right_node["value"]:
                    return make_leaf(idx)
            return {
                "leaf": False,
                "feature_index": int(col),
                "feature": fnames[col],
                "threshold": float(thr),
                "n": int(n_node),
                "left": left_node,
                "right": right_node,
            }

        root = build(np.arange(len(x_arr), dtype=np.intp), 0)
        return cls(
            feature_names=fnames,
            mode=mode,
            max_depth=int(max_depth),
            min_samples_leaf=min_leaf,
            root=root,
            classes_=classes,
            target_name=str(target_name),
            data_category=data_category,
        )

    def _predict_row(self, row: np.ndarray) -> Any:
        node = self.root
        while not node["leaf"]:
            if float(row[node["feature_index"]]) <= float(node["threshold"]):
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]

    def predict(self, x: np.ndarray) -> Any:
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            return self._predict_row(x_arr)
        preds = [self._predict_row(row) for row in x_arr]
        return np.array(preds, dtype=np.float64) if self.mode == "regression" else preds

    def export_rules(self) -> list[str]:
        """Render every leaf path as a deterministic, human-readable IF ... THEN ... rule."""
        rules: list[str] = []

        def walk(node: dict[str, Any], conds: list[str]) -> None:
            if node["leaf"]:
                lhs = " AND ".join(conds) if conds else "ALWAYS"
                val = f"{node['value']:.4g}" if isinstance(node["value"], float) else str(node["value"])
                rules.append(f"IF {lhs} THEN {self.target_name} = {val} (n={node['n']})")
                return
            feat = node["feature"]
            thr = float(node["threshold"])
            walk(node["left"], [*conds, f"{feat} <= {thr:.4g}"])
            walk(node["right"], [*conds, f"{feat} > {thr:.4g}"])

        walk(self.root, [])
        return rules

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExplicitDecisionTree:
        return cls(
            feature_names=tuple(payload["feature_names"]),
            mode=payload["mode"],
            max_depth=int(payload["max_depth"]),
            min_samples_leaf=int(payload["min_samples_leaf"]),
            root=dict(payload["root"]),
            classes_=tuple(payload.get("classes_", ())),
            target_name=str(payload.get("target_name", "target")),
            data_category=str(payload.get("data_category", "unverified_prediction")),
        )


@dataclass(frozen=True)
class FeatureScreeningResult:
    """Auditable forward-selection and pruning record paired with the final closed-form model."""

    target_name: str
    candidate_features: tuple[str, ...]
    selected_features: tuple[str, ...]
    selected_indices: tuple[int, ...]
    max_features: int
    pruning_rule: Literal["1se", "min_cv"]
    cv_rmse: float
    cv_rmse_se: float
    best_alpha: float
    cv_trace: tuple[dict[str, Any], ...]
    model_kind: str
    model_payload: dict[str, Any]
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_grouped_ridge_cv(
    x: np.ndarray,
    y: np.ndarray,
    cols: Sequence[int],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    alpha_grid: Sequence[float],
    feature_names: Sequence[str],
) -> tuple[float, float, float]:
    """Return (best_mean_rmse, fold_se_rmse, best_alpha) using train-only standardization per fold."""
    best_rmse = np.inf
    best_se = np.inf
    best_alpha = float(alpha_grid[0])
    sub_names = [feature_names[c] for c in cols]

    for alpha in alpha_grid:
        fold_rmses: list[float] = []
        for tr_idx, val_idx in splits:
            model = ClosedFormRidge.fit(
                x[tr_idx][:, cols],
                y[tr_idx],
                feature_names=sub_names,
                alpha=float(alpha),
            )
            preds = model.predict(x[val_idx][:, cols])
            err = preds - y[val_idx]
            fold_rmses.append(float(np.sqrt(np.mean(err * err))))
        mean_rmse = float(np.mean(fold_rmses))
        se_rmse = float(np.std(fold_rmses, ddof=1) / math.sqrt(len(fold_rmses))) if len(fold_rmses) > 1 else 0.0
        if mean_rmse < best_rmse - 1e-12:
            best_rmse = mean_rmse
            best_se = se_rmse
            best_alpha = float(alpha)
    return best_rmse, best_se, best_alpha


def forward_select_and_prune(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    groups: Sequence[Any],
    max_features: int = 6,
    n_splits: int = 5,
    alpha_grid: Sequence[float] = _DEFAULT_ALPHA_GRID,
    pruning_rule: Literal["1se", "min_cv"] = "1se",
    target_name: str = "target",
    data_category: str = "unverified_prediction",
) -> tuple[FeatureScreeningResult, ClosedFormRidge]:
    """Forward stepwise feature selection with grouped CV and 1-SE pruning.

    Standardization and ridge regularization are fitted strictly inside each training fold.
    Returns both the auditable ``FeatureScreeningResult`` and the refitted ``ClosedFormRidge``.
    """
    validate_data_category(data_category)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    fnames = tuple(str(n) for n in feature_names)
    if x_arr.ndim != 2 or len(x_arr) != len(y_arr) or x_arr.shape[1] != len(fnames):
        raise ValueError("Aligned 2D x, 1D y, and feature_names are required.")
    if len(groups) != len(y_arr):
        raise ValueError("groups length must match sample count.")
    if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
        raise ValueError("x and y must contain only finite values.")
    if pruning_rule not in ("1se", "min_cv"):
        raise ValueError("pruning_rule must be '1se' or 'min_cv'.")

    splits = grouped_kfold_indices(groups, n_splits=n_splits)
    cap = min(max(1, int(max_features)), len(fnames))

    # Step 0 baseline (intercept-only null model)
    null_rmses = [
        float(np.sqrt(np.mean((float(np.mean(y_arr[tr])) - y_arr[va]) ** 2)))
        for tr, va in splits
    ]
    null_rmse = float(np.mean(null_rmses))
    null_se = float(np.std(null_rmses, ddof=1) / math.sqrt(len(null_rmses))) if len(null_rmses) > 1 else 0.0

    selected: list[int] = []
    remaining = list(range(len(fnames)))
    trace: list[dict[str, Any]] = [
        {
            "step": 0,
            "added_feature": None,
            "selected_features": [],
            "cv_rmse": null_rmse,
            "cv_rmse_se": null_se,
            "alpha": float(alpha_grid[0]),
        }
    ]
    history_cols: list[tuple[int, ...]] = [()]

    for step in range(1, cap + 1):
        best_cand: tuple[int, float, float, float] | None = None
        for col in remaining:
            trial = [*selected, col]
            rmse, se, alpha = _eval_grouped_ridge_cv(x_arr, y_arr, trial, splits, alpha_grid, fnames)
            if best_cand is None or rmse < best_cand[1] - 1e-12:
                best_cand = (col, rmse, se, alpha)
        assert best_cand is not None
        col, rmse, se, alpha = best_cand
        selected.append(col)
        remaining.remove(col)
        history_cols.append(tuple(selected))
        trace.append(
            {
                "step": step,
                "added_feature": fnames[col],
                "selected_features": [fnames[i] for i in selected],
                "cv_rmse": rmse,
                "cv_rmse_se": se,
                "alpha": alpha,
            }
        )

    # Pick minimum CV step among non-empty subsets (step >= 1), then prune via 1-SE if requested
    non_empty = trace[1:]
    min_pos = int(np.argmin([row["cv_rmse"] for row in non_empty])) + 1
    min_row = trace[min_pos]
    if pruning_rule == "1se":
        threshold = float(min_row["cv_rmse"]) + float(min_row["cv_rmse_se"])
        chosen_pos = next(
            (i for i in range(1, min_pos + 1) if float(trace[i]["cv_rmse"]) <= threshold + 1e-12),
            min_pos,
        )
    else:
        chosen_pos = min_pos

    chosen_row = trace[chosen_pos]
    chosen_indices = history_cols[chosen_pos]
    chosen_names = tuple(fnames[i] for i in chosen_indices)
    final_model = ClosedFormRidge.fit(
        x_arr[:, chosen_indices],
        y_arr,
        feature_names=chosen_names,
        alpha=float(chosen_row["alpha"]),
        target_name=target_name,
        data_category=data_category,
    )
    result = FeatureScreeningResult(
        target_name=target_name,
        candidate_features=fnames,
        selected_features=chosen_names,
        selected_indices=chosen_indices,
        max_features=cap,
        pruning_rule=pruning_rule,
        cv_rmse=float(chosen_row["cv_rmse"]),
        cv_rmse_se=float(chosen_row["cv_rmse_se"]),
        best_alpha=float(chosen_row["alpha"]),
        cv_trace=tuple(trace),
        model_kind="ridge",
        model_payload=final_model.to_dict(),
        data_category=data_category,
    )
    return result, final_model
