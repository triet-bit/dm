"""Check cohort denominators and descriptive diagnostics on known rates."""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.style_measurement import (
    describe_style_features,
    summarize_recent_windows,
)
from instacart_mining.features.recent_windows import build_recent_windows
from test_customer_style_features import history


def test_window_summary_separates_structural_equality_and_excludes_validation():
    orders, _ = history()
    windows = build_recent_windows(orders, (1, 5))
    features = pd.DataFrame(
        {"split": ["train", "validation"], "n_orders": [3, 3], "reorder_rate": [2 / 3, 1]},
        index=pd.Index([101, 202], name="user_id"),
    )
    enriched, summary, correlations = summarize_recent_windows(windows, features, long_minimum=2)
    assert enriched.index.get_level_values("user_id").unique().tolist() == [101]
    row = summary.set_index(["cohort", "window"]).loc[("all_train", 1)]
    assert row["n_customers"] == 1
    assert row["full_window_share"] == 1
    assert row["structural_equality_share"] == 0
    assert row["absolute_global_difference_median"] == pytest.approx(1 / 3)
    assert row["delete_one_sensitivity_n"] == 0
    row = summary.set_index(["cohort", "window"]).loc[("all_train", 5)]
    assert row["full_window_share"] == 0
    assert row["structural_equality_share"] == 1
    assert row["equality_share"] == 1
    assert row["delete_one_sensitivity_median"] == pytest.approx(0.25)
    assert correlations["n_customers"].eq(1).all()


def test_distribution_summary_reports_signed_tail_and_transform_without_mutating():
    table = pd.DataFrame({"gap_iqr": [0.0, 1.0, 10.0], "basket_size_trend": [-4.0, 0.0, 2.0]})
    original = table.copy()
    stats, transformed = describe_style_features(table)
    stats = stats.set_index("feature")
    assert stats.loc["gap_iqr", "zero_share"] == pytest.approx(1 / 3)
    assert stats.loc["basket_size_trend", "negative_share"] == pytest.approx(1 / 3)
    assert stats.loc["basket_size_trend", "min"] == -4
    row = transformed.set_index("feature").loc["basket_size_trend"]
    assert row["transformed_min"] == pytest.approx(-np.log1p(4))
    pd.testing.assert_frame_equal(table, original)


def test_distribution_tail_diagnostics_include_zero_iqr_case():
    stats, _ = describe_style_features(
        pd.DataFrame({"basket_iqr": [0.0, 1.0, 1.0, 1.0, 1.0, 10.0]})
    )
    row = stats.iloc[0]
    assert row["tukey_lower_fence"] == 1
    assert row["tukey_upper_fence"] == 1
    assert row["tukey_outlier_share"] == pytest.approx(2 / 6)
    assert np.isfinite(row["excess_kurtosis"])


@pytest.mark.parametrize("defect", ["missing_pair", "duplicate_pair", "unknown_customer"])
def test_window_summary_rejects_incomplete_or_nonunique_customer_grid(defect):
    orders, _ = history()
    windows = build_recent_windows(orders, (3, 5, 10))
    features = pd.DataFrame(
        {"split": ["train", "validation"], "n_orders": [3, 3], "reorder_rate": [2 / 3, 1]},
        index=pd.Index([101, 202], name="user_id"),
    )
    if defect == "missing_pair":
        windows = windows.drop(index=(202, 5))
    elif defect == "duplicate_pair":
        windows = pd.concat([windows, windows.iloc[:1]])
    else:
        windows = windows.rename(index={202: 303}, level="user_id")
    with pytest.raises(ValueError, match="grid"):
        summarize_recent_windows(windows, features)
