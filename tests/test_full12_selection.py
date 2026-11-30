"""Independent numeric examples for exploratory feature selection measurements."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from instacart_mining.weighting.feature_spaces import FEATURES
from instacart_mining.weighting.selection import (
    centered_ranks,
    group_pca,
    pareto_mask,
    rank_correlation,
    variance_partition,
)
from instacart_mining.weighting.tier2_rules import adaptive_candidates, choose_adaptive


def test_rank_geometry_matches_scipy_with_ties_and_undefined_constants():
    a = np.array([0, 1, 1, 3, 4, 4])
    b = np.array([2, 3, 0, 0, 1, 1])
    assert rank_correlation(centered_ranks(a), centered_ranks(b)) == pytest.approx(
        spearmanr(a, b).statistic
    )
    assert np.isnan(rank_correlation(centered_ranks(a), centered_ranks(np.ones(6))))


def test_pca_separates_coefficients_and_feature_correlations():
    values = pd.DataFrame({"first": [-2.0, -1, 1, 2], "second": [-2.0, -1, 1, 2]})
    ratios, loading = group_pca(values, "fixture")
    assert ratios.iloc[0].explained_variance_ratio == pytest.approx(1)
    first = loading.loc[loading.component.eq(1)]
    np.testing.assert_allclose(np.abs(first.component_coefficient), 1 / np.sqrt(2))
    np.testing.assert_allclose(np.abs(first.correlation_loading), 1)


def test_bss_is_descriptive_and_eta_invariant_to_column_scaling():
    values = pd.DataFrame({"f": [0.0, 2, 4, 6], "constant": [1.0, 1, 1, 1]})
    labels = np.array([0, 0, 1, 1])
    result = variance_partition(values, labels).set_index("feature")
    assert result.loc["f", "BSS"] == 16
    assert result.loc["f", "TSS"] == 20
    assert result.loc["f", "eta_squared"] == 0.8
    assert np.isnan(result.loc["constant", "eta_squared"])
    changed = variance_partition(values * 3, labels).set_index("feature")
    assert changed.loc["f", "eta_squared"] == result.loc["f", "eta_squared"]


def test_pareto_keeps_tradeoffs_and_duplicate_points_without_weighted_score():
    values = pd.DataFrame({"quality": [3, 2, 4, 3], "history": [2, 3, 4, 2]})
    np.testing.assert_array_equal(
        pareto_mask(values, {"quality": "max", "history": "min"}), [True, False, True, True]
    )
    with pytest.raises(ValueError, match="finite"):
        pareto_mask(pd.DataFrame({"quality": [np.nan]}), {"quality": "max"})


def test_adaptive_candidates_are_closed_unique_and_keep_named_controls():
    candidates = adaptive_candidates()
    assert len(candidates) == 20
    assert len({tuple(row["features"]) for row in candidates}) == 20
    for row in candidates:
        assert row["features"] == [f for f in FEATURES if f in row["features"]]
    assert set(candidates[18]["features"]) == set(FEATURES) - {"recent_reorder_rate"}
    assert set(candidates[19]["features"]) == set(FEATURES) - {"reorder_rate"}


def rule_table():
    return pd.DataFrame(
        {
            "run_id": ["compact", "quality", "reference_loss"],
            "k": [2, 2, 2],
            "converged": [True, True, True],
            "status": ["complete"] * 3,
            "scoring_R0.silhouette_mean": [0.201, 0.22, 0.19],
            "scoring_R1.silhouette_mean": [0.23, 0.25, 0.50],
            "history_eta_squared_log1p_n_orders": [0.30, 0.25, 0.10],
            "feature_count": [8, 9, 5],
            "min_cluster_pct_inner_screen": [30.0, 40.0, 45.0],
            "alpha": [0, 1, 0],
        }
    )


def test_adaptive_rule_requires_both_references_before_preferring_simplicity():
    baseline = pd.Series(
        {
            "scoring_R0.silhouette_mean": 0.20,
            "scoring_R1.silhouette_mean": 0.22,
            "history_eta_squared_log1p_n_orders": 0.40,
            "feature_count": 12,
        }
    )
    result = choose_adaptive(rule_table(), baseline, 2)
    assert result["adaptive_run_id"] == "compact"
    assert result["observed_baseline_dominator"]
    assert result["primary_pair_input"] == "adaptive"


def test_adaptive_rule_keeps_full12_as_primary_without_an_observed_dominator():
    baseline = pd.Series(
        {
            "scoring_R0.silhouette_mean": 0.30,
            "scoring_R1.silhouette_mean": 0.35,
            "history_eta_squared_log1p_n_orders": 0.05,
            "feature_count": 12,
        }
    )
    result = choose_adaptive(rule_table(), baseline, 2)
    assert not result["observed_baseline_dominator"]
    assert result["primary_pair_input"] == "Full12_W0"
    table = rule_table()
    table["min_cluster_pct_inner_screen"] = 0
    with pytest.raises(ValueError, match="No eligible"):
        choose_adaptive(table, baseline, 2)
