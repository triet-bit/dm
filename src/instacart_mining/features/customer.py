"""Schema and input selection for shopping-style features."""

import numpy as np
import pandas as pd

CLUSTERING_CANDIDATES = (
    "mean_gap", "gap_iqr", "mean_basket", "basket_iqr", "basket_size_trend",
    "distinct_products", "reorder_rate", "recent_reorder_rate", "basket_jaccard_mean",
    "daytime_order_share", "hour_concentration", "weekday_concentration",
)
PROFILING_ONLY = tuple(f"order_hour_share_{h:02d}" for h in range(24)) + tuple(
    f"order_dow_share_{d}" for d in range(7)
)
CONTEXT = ("n_orders", "n_items", "n_gap_observations", "n_recent_orders")
BASELINE = ("mean_gap", "mean_basket", "distinct_products", "reorder_rate")


def select_clustering_features(table: pd.DataFrame, selected: list[str]) -> pd.DataFrame:
    """Select only declared clustering candidates, rejecting profiling and context."""
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select unique, nonempty candidate names.")
    if set(selected) - set(CLUSTERING_CANDIDATES):
        raise ValueError("Only declared clustering candidate columns can enter the model.")
    return table.loc[:, selected].copy()


def assemble_customer_features(
    order_summary: pd.DataFrame, distinct_products: pd.Series,
    basket_jaccard: pd.Series, splits: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join ID-aligned summaries and split candidate/context from profiling-only."""
    table = order_summary.join(distinct_products.rename("distinct_products")).join(
        basket_jaccard.rename("basket_jaccard_mean")
    )
    if not table.index.is_unique or set(table.index) != set(splits.index):
        raise ValueError("Customer IDs differ from the saved split.")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError("Undefined feature values: no imputation or exclusion is authorized.")
    if not table[list(PROFILING_ONLY)].ge(0).all().all():
        raise ValueError("Negative profiling rates.")
    for names in (PROFILING_ONLY[:24], PROFILING_ONLY[24:]):
        np.testing.assert_allclose(table[list(names)].sum(axis=1), 1, rtol=0, atol=1e-12)
    table = splits.to_frame().join(table).sort_index()
    return (
        table[["split", *CLUSTERING_CANDIDATES, *CONTEXT]],
        table[["split", *PROFILING_ONLY]],
    )
