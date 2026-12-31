"""Tests for the zero-dependency heuristic learning core in mattercu.inference.heuristic_selector."""

from __future__ import annotations

import numpy as np
import pytest

from mattercu.inference.heuristic_selector import (
    ClosedFormRBFGP,
    ClosedFormRidge,
    ExplicitDecisionTree,
    assert_group_disjoint,
    forward_select_and_prune,
    grouped_kfold_indices,
    min_normalized_feature_distance,
)


def test_grouped_kfold_disjoint_and_deterministic() -> None:
    groups = ["fam_a", "fam_a", "fam_b", "fam_b", "fam_c", "fam_d", "fam_e", "fam_e"]
    splits_1 = grouped_kfold_indices(groups, n_splits=4)
    splits_2 = grouped_kfold_indices(groups, n_splits=4)
    assert len(splits_1) == 4
    for (tr1, va1), (tr2, va2) in zip(splits_1, splits_2):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(va1, va2)
        assert_group_disjoint([groups[i] for i in tr1], [groups[i] for i in va1])

    with pytest.raises(ValueError, match="Leakage"):
        assert_group_disjoint(["a", "b"], ["b", "c"])


def test_forward_select_and_1se_pruning_recovers_true_sparse_features() -> None:
    rng = np.random.default_rng(7)
    n_groups = 12
    per_group = 6
    n = n_groups * per_group
    groups = [f"g{i // per_group}" for i in range(n)]
    x = rng.normal(size=(n, 10))
    names = [f"f{i}" for i in range(10)]
    y = 3.5 * x[:, 2] - 2.0 * x[:, 7] + 0.15 * rng.normal(size=n)

    screen, model = forward_select_and_prune(
        x,
        y,
        feature_names=names,
        groups=groups,
        max_features=6,
        n_splits=4,
        pruning_rule="1se",
        target_name="y_true",
        data_category="synthetic",
    )
    assert set(screen.selected_features) == {"f2", "f7"}
    assert len(screen.selected_features) == 2
    assert screen.cv_rmse < 0.25
    reloaded = ClosedFormRidge.from_dict(screen.model_payload)
    assert np.allclose(model.predict(x[:, screen.selected_indices]), reloaded.predict(x[:, screen.selected_indices]))


def test_closed_form_rbf_gp_predictive_std_grows_ood() -> None:
    rng = np.random.default_rng(11)
    x_tr = rng.uniform(-1.0, 1.0, size=(24, 2))
    y_tr = np.sin(x_tr[:, 0]) + 0.5 * x_tr[:, 1]
    gp = ClosedFormRBFGP.fit(x_tr, y_tr, feature_names=("a", "b"), data_category="synthetic")
    mu_in, sd_in, d_in = gp.predict(np.array([[0.0, 0.0]]), return_std=True, return_ood_distance=True)
    mu_ood, sd_ood, d_ood = gp.predict(np.array([[6.0, -6.0]]), return_std=True, return_ood_distance=True)
    assert abs(float(mu_in[0])) < 0.2
    assert float(sd_ood[0]) > float(sd_in[0])
    assert float(d_ood[0]) > float(d_in[0])
    assert min_normalized_feature_distance(x_tr, np.array([[6.0, -6.0]])) > 5.0


def test_explicit_decision_tree_regression_and_classification() -> None:
    x = np.array(
        [
            [16.0, 2.0],
            [16.0, 4.0],
            [16.0, 6.0],
            [64.0, 2.0],
            [64.0, 4.0],
            [64.0, 6.0],
            [144.0, 2.0],
            [144.0, 4.0],
            [144.0, 6.0],
        ]
    )
    y_cls = ["rank1", "rank1", "rank1", "woodbury_k8", "woodbury_k8", "woodbury_k8", "woodbury_k16", "woodbury_k16", "woodbury_k16"]
    tree = ExplicitDecisionTree.fit(
        x,
        y_cls,
        feature_names=("n_sites", "beta"),
        mode="classification",
        max_depth=2,
        min_samples_leaf=2,
        target_name="strategy",
        data_category="synthetic",
    )
    assert tree.predict(x) == y_cls
    rules = tree.export_rules()
    assert len(rules) == 3
    assert all("n_sites" in r for r in rules)
    reloaded = ExplicitDecisionTree.from_dict(tree.to_dict())
    assert reloaded.predict(x) == y_cls
