"""Validate shopping-style features against small histories with known answers."""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.features.customer import (
    CLUSTERING_CANDIDATES,
    PROFILING_ONLY,
    select_clustering_features,
)
from instacart_mining.features.customer_orders import (
    aggregate_order_features,
    validate_prior_orders,
)
from instacart_mining.features.customer_products import (
    mean_adjacent_basket_jaccard,
    summarize_product_partition,
)
from instacart_mining.features.recent_windows import build_recent_windows


def history():
    """Return prior history plus held-out metadata and unsorted product events."""
    orders = pd.DataFrame(
        {
            "order_id": [10, 20, 30, 40, 50, 60, 70],
            "user_id": [101, 101, 101, 202, 202, 202, 101],
            "eval_set": ["prior"] * 6 + ["train"],
            "order_number": [1, 2, 3, 1, 2, 3, 4],
            "order_dow": [0, 0, 1, 6, 6, 6, 2],
            "order_hour_of_day": [8, 10, 10, 23, 23, 0, 15],
            "days_since_prior_order": [np.nan, 0, 10, np.nan, 30, 30, 9],
        }
    )
    orders["days_since_prior_order"] = orders["days_since_prior_order"].astype("float32")
    items = pd.DataFrame(
        {
            "order_id": [30, 10, 50, 20, 60, 10, 40, 20],
            "product_id": [1, 1, 1, 1, 1, 2, 1, 3],
            "reordered": [1, 0, 1, 1, 1, 0, 0, 0],
        }
    )
    prior = validate_prior_orders(orders)
    counts = items.groupby("order_id").agg(
        basket_size=("product_id", "size"), reordered_items=("reordered", "sum")
    )
    return prior.join(counts), items


def test_order_features_match_hand_calculation_and_ignore_held_out_metadata():
    orders, _ = history()
    result = aggregate_order_features(orders, recent_window=5, quantile_interpolation="linear")
    r = result.loc[101]
    assert r["mean_gap"] == 5
    assert r["gap_iqr"] == 5
    assert r["mean_basket"] == pytest.approx(5 / 3)
    assert r["basket_iqr"] == 0.5
    assert r["basket_size_trend"] == -0.5
    assert r["reorder_rate"] == pytest.approx(2 / 3)
    assert r["recent_reorder_rate"] == pytest.approx(2 / 3)
    assert r["n_recent_orders"] == 2
    assert r["daytime_order_share"] == pytest.approx(2 / 3)
    assert r["hour_concentration"] == pytest.approx(2 / 3)
    assert r["weekday_concentration"] == pytest.approx(2 / 3)
    assert r["order_hour_share_08"] == pytest.approx(1 / 3)
    assert r["order_hour_share_09"] == 0
    assert result.loc[202, "gap_iqr"] == 0
    assert result.loc[202, "basket_size_trend"] == 0
    assert result.loc[202, "daytime_order_share"] == 0
    assert result[list(PROFILING_ONLY[:24])].sum(axis=1).eq(1).all()
    assert result[list(PROFILING_ONLY[24:])].sum(axis=1).eq(1).all()


def test_product_history_jaccard_and_distinct_are_id_aligned_and_user_specific():
    orders, items = history()
    distinct, intersections = summarize_product_partition(items, orders)
    assert distinct.to_dict() == {101: 3, 202: 1}
    result = mean_adjacent_basket_jaccard(orders, intersections)
    assert result.loc[101] == pytest.approx(5 / 12)
    assert result.loc[202] == 1
    shuffled = items.sample(frac=1, random_state=42)
    d2, i2 = summarize_product_partition(shuffled, orders)
    pd.testing.assert_series_equal(distinct, d2)
    pd.testing.assert_series_equal(intersections, i2)
    with pytest.raises(ValueError, match="duplicate"):
        summarize_product_partition(pd.concat([items, items.iloc[:1]]), orders)


def test_reappearing_product_is_not_overlap_with_immediately_previous_basket():
    orders, _ = history()
    events = pd.DataFrame({"order_id": [10, 20, 30], "product_id": [1, 2, 1]})
    _, intersections = summarize_product_partition(events, orders.loc[[10, 20, 30]])
    assert intersections.sum() == 0


def test_recent_windows_use_pooled_rates_internal_gaps_and_delete_one():
    orders, _ = history()
    result = build_recent_windows(orders, windows=(1, 3, 5, 10))
    r = result.loc[(101, 5)]
    assert r["recent_reorder_rate"] == pytest.approx(2 / 3)
    assert r["n_recent_orders"] == 2
    assert r["window_items"] == 3
    assert r["span_days_recorded"] == 10
    assert r["delete_one_sensitivity"] == pytest.approx(0.25)
    assert result.loc[(101, 1), "recent_reorder_rate"] == 1
    assert result.loc[(101, 1), "span_days_recorded"] == 0
    assert np.isnan(result.loc[(101, 1), "delete_one_sensitivity"])
    assert result.loc[(202, 3), "has_capped_gap"]
    assert result.loc[(202, 3), "n_capped_gaps"] == 1
    assert result.loc[(202, 1), "n_capped_gaps"] == 0


def test_role_selector_rejects_profile_vectors_and_context():
    assert len(CLUSTERING_CANDIDATES) == 12
    assert len(PROFILING_ONLY) == 31
    table = pd.DataFrame({"mean_gap": [1], "order_hour_share_00": [1], "n_orders": [3]})
    assert select_clustering_features(table, ["mean_gap"]).columns.tolist() == ["mean_gap"]
    for name in ["order_hour_share_00", "n_orders"]:
        with pytest.raises(ValueError, match="candidate"):
            select_clustering_features(table, [name])


def test_invalid_order_gaps_and_empty_baskets_fail_without_imputation():
    orders, _ = history()
    raw = orders.reset_index().assign(eval_set="prior")
    raw.loc[raw["order_number"].eq(2), "days_since_prior_order"] = np.nan
    with pytest.raises(ValueError, match="gap"):
        validate_prior_orders(raw)
    orders.loc[10, "basket_size"] = 0
    with pytest.raises(ValueError, match="basket"):
        aggregate_order_features(orders, recent_window=5, quantile_interpolation="linear")


def test_mathematically_zero_trend_is_exactly_zero():
    sizes = [7, 2, 2, 4, 4, 2, 2, 1, 2, 6, 3, 8, 4, 1]
    orders = pd.DataFrame(
        {
            "user_id": [101] * 14,
            "order_number": range(1, 15),
            "basket_size": sizes,
            "reordered_items": [0] * 14,
            "order_hour_of_day": [9, 10, 11, 12, 13, 14, 15] * 2,
            "order_dow": [0] * 14,
            "days_since_prior_order": [np.nan] + [1.0] * 13,
        }
    )
    # Independent integer OLS numerator is exactly zero on this history.
    assert 14 * sum(t * b for t, b in enumerate(sizes, 1)) == sum(range(1, 15)) * sum(sizes)
    result = aggregate_order_features(orders, 5, "linear").loc[101]
    assert result["basket_size_trend"] == 0


def test_daytime_boundary_is_computed_from_counts_without_roundoff_above_one():
    orders = pd.DataFrame(
        {
            "user_id": [101] * 9,
            "order_number": range(1, 10),
            "basket_size": [1] * 9,
            "reordered_items": [0] * 9,
            "order_hour_of_day": [14, 12, 15, 11, 10, 13, 10, 9, 9],
            "order_dow": [0] * 9,
            "days_since_prior_order": [np.nan] + [1.0] * 8,
        }
    )
    other = pd.DataFrame(
        {
            "user_id": [202] * 24,
            "order_number": range(1, 25),
            "basket_size": [1] * 24,
            "reordered_items": [0] * 24,
            "order_hour_of_day": range(24),
            "order_dow": [0] * 24,
            "days_since_prior_order": [np.nan] + [1.0] * 23,
        }
    )
    orders = pd.concat([orders, other], ignore_index=True)
    assert aggregate_order_features(orders, 5, "linear").loc[101, "daytime_order_share"] == 1
