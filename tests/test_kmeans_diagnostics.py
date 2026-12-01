"""Verify the cluster profile uses customer IDs and original units."""

import pandas as pd
import pytest

from instacart_mining.evaluation.kmeans_diagnostics import summarize_cluster_profiles


def test_profile_quantiles_use_labels_by_id_and_convert_reorder_rate_to_percent():
    raw = pd.DataFrame(
        {
            "mean_gap": [0, 7, 14, 30],
            "mean_basket": [3, 9, 4, 7],
            "distinct_products": [1, 10, 5, 15],
            "reorder_rate": [0.2, 0.1, 0.4, 0.8],
            "n_orders": [3, 8, 5, 11],
        },
        index=[10, 20, 30, 40],
    )
    labels = pd.Series([0, 1, 0], index=[40, 30, 10])

    profiles = summarize_cluster_profiles(raw, labels, k=2)

    assert profiles.index.tolist() == [(2, 0), (2, 1)]
    assert profiles["n_customers"].tolist() == [2, 1]
    assert profiles.loc[(2, 0), "share_pct"] == pytest.approx(200 / 3)
    assert profiles.loc[(2, 0), "mean_gap_days_q1"] == 7.5
    assert profiles.loc[(2, 0), "mean_gap_days_q3"] == 22.5
    assert profiles.loc[(2, 0), "n_orders_median"] == 7
    assert profiles.loc[(2, 0), "reorder_rate_pct_median"] == 50
    assert profiles.loc[(2, 1), "reorder_rate_pct_median"] == 40
