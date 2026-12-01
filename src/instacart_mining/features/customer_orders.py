"""Validate prior orders and aggregate order-level shopping-style features."""

import numpy as np
import pandas as pd

from instacart_mining.features.customer import PROFILING_ONLY
from instacart_mining.features.recent_windows import build_recent_windows


def validate_prior_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Filter prior and enforce IDs, chronological numbering and structural gaps."""
    prior = orders.loc[orders["eval_set"].eq("prior")].drop(columns="eval_set").copy()
    if prior.empty or not prior["order_id"].is_unique:
        raise ValueError("Prior order IDs must be nonempty and unique.")
    for name in ("user_id", "order_id", "order_number"):
        if prior[name].isna().any() or prior[name].le(0).any():
            raise ValueError(f"Invalid {name}.")
    prior = prior.sort_values(["user_id", "order_number"]).set_index("order_id")
    expected = prior.groupby("user_id").cumcount().to_numpy() + 1
    if not np.array_equal(prior["order_number"], expected):
        raise ValueError("Prior order numbers must be consecutive starting at one.")
    gap = prior["days_since_prior_order"]
    if not gap.isna().equals(prior["order_number"].eq(1)):
        raise ValueError("Missing gaps must occur exactly at the first order.")
    if not gap.dropna().between(0, 30).all():
        raise ValueError("Recorded gaps must be between 0 and 30.")
    for name, maximum in (("order_hour_of_day", 23), ("order_dow", 6)):
        if not prior[name].between(0, maximum).all():
            raise ValueError(f"Invalid {name}.")
    return prior


def aggregate_order_features(
    order_features: pd.DataFrame, recent_window: int, quantile_interpolation: str,
) -> pd.DataFrame:
    """Aggregate original-unit features, retaining baseline float32 gap semantics."""
    orders = order_features.sort_values(["user_id", "order_number"])
    if orders["basket_size"].isna().any() or orders["basket_size"].le(0).any():
        raise ValueError("Every prior basket must have positive item counts.")
    if not orders["reordered_items"].between(0, orders["basket_size"]).all():
        raise ValueError("Invalid reordered item counts.")
    g = orders.groupby("user_id", sort=True)
    result = g.agg(
        n_orders=("order_number", "size"), n_items=("basket_size", "sum"),
        n_gap_observations=("days_since_prior_order", "count"),
        mean_gap=("days_since_prior_order", "mean"),
    )
    result["mean_basket"] = result["n_items"] / result["n_orders"]
    for source, target in (("days_since_prior_order", "gap_iqr"), ("basket_size", "basket_iqr")):
        q = g[source].quantile([.25, .75], interpolation=quantile_interpolation).unstack()
        result[target] = q[.75] - q[.25]
    # Integer sufficient statistics preserve exact zero slopes before the final division.
    x = orders["order_number"].astype("int64")
    sum_x = x.groupby(orders["user_id"]).sum()
    sum_x2 = x.pow(2).groupby(orders["user_id"]).sum()
    sum_xy = (x * orders["basket_size"]).groupby(orders["user_id"]).sum()
    n = result["n_orders"]
    result["basket_size_trend"] = (n * sum_xy - sum_x * result["n_items"]) / (
        n * sum_x2 - sum_x.pow(2)
    )
    eligible = orders.loc[orders["order_number"].gt(1)].groupby("user_id")
    result["reorder_rate"] = eligible["reordered_items"].sum() / eligible["basket_size"].sum()
    recent = build_recent_windows(orders, (recent_window,)).droplevel("window")
    result = result.join(recent[["recent_reorder_rate", "n_recent_orders"]])
    hours = pd.crosstab(orders["user_id"], orders["order_hour_of_day"]).reindex(
        index=result.index, columns=range(24), fill_value=0
    ).div(result["n_orders"], axis=0)
    days = pd.crosstab(orders["user_id"], orders["order_dow"]).reindex(
        index=result.index, columns=range(7), fill_value=0
    ).div(result["n_orders"], axis=0)
    daytime = orders["order_hour_of_day"].between(9, 16).groupby(orders["user_id"]).sum()
    result["daytime_order_share"] = daytime / result["n_orders"]
    result["hour_concentration"] = hours.max(axis=1)
    result["weekday_concentration"] = days.max(axis=1)
    hours.columns, days.columns = PROFILING_ONLY[:24], PROFILING_ONLY[24:]
    return result.join(hours).join(days)
