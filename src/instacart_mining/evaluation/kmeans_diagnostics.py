"""Summarize cluster profiles using prior-history features in their original units."""

import numpy as np
import pandas as pd

K_VALUES = (2, 3)
PROFILE_COLUMNS = {
    "mean_gap": "mean_gap_days",
    "mean_basket": "mean_basket_items",
    "distinct_products": "distinct_products",
    "reorder_rate": "reorder_rate_pct",
    "n_orders": "n_orders",
}
QUANTILE_NAMES = {0.25: "q1", 0.5: "median", 0.75: "q3"}


def summarize_cluster_profiles(
    raw_profiles: pd.DataFrame, labels: pd.Series, k: int
) -> pd.DataFrame:
    """Align customer IDs and return counts and descriptive quantiles for each cluster."""
    if not raw_profiles.index.is_unique or not labels.index.is_unique or labels.empty:
        raise ValueError("Profile and label IDs must be unique and labels must be nonempty.")
    profiles = raw_profiles.loc[labels.index, list(PROFILE_COLUMNS)].rename(columns=PROFILE_COLUMNS)
    if labels.isna().any() or not np.isfinite(profiles.to_numpy()).all():
        raise ValueError("Labeled customers must have complete cluster and profile values.")
    profiles["reorder_rate_pct"] *= 100
    grouped = profiles.groupby(labels.rename("cluster"))
    quantiles = grouped.quantile(list(QUANTILE_NAMES)).unstack()
    quantiles.columns = [f"{name}_{QUANTILE_NAMES[q]}" for name, q in quantiles.columns]
    counts = grouped.size().rename("n_customers")
    return counts.to_frame().assign(k=k, share_pct=100 * counts / len(labels)).join(
        quantiles
    ).set_index("k", append=True).reorder_levels(["k", "cluster"])
