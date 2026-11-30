"""Recompute history-adjusted quantities inside each explicitly supplied prefix."""

from __future__ import annotations

import numpy as np
import pandas as pd

from instacart_mining.features.history_adjusted import H2, diversity_features, timing_features


def adjusted_prefix_views(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    *,
    minimum_history: int = 20,
    windows: tuple[str, ...] = ("5", "10", "20", "full"),
) -> dict[str, pd.DataFrame]:
    """Return adjusted quantities for a common C20 prior-only cohort, without fitting."""
    if "eval_set" not in orders or not orders.eval_set.eq("prior").all():
        raise ValueError("Explicit prior-only order metadata required")
    if orders.order_id.duplicated().any():
        raise ValueError("Duplicate order IDs")
    for _, group in orders.groupby("user_id"):
        if sorted(group.order_number.tolist()) != list(range(1, len(group) + 1)):
            raise ValueError("History must contain consecutive prior orders from first order")
    counts = orders.groupby("user_id").size()
    cohort = counts.index[counts.ge(minimum_history)]
    if cohort.empty:
        raise ValueError("Empty C20 cohort")
    selected = orders.loc[orders.user_id.isin(cohort)].sort_values(["user_id", "order_number"])
    basket_lookup = {oid: set(group.product_id) for oid, group in items.groupby("order_id")}
    views = {}
    for window in windows:
        prefix = (
            selected if window == "full" else selected.loc[selected.order_number.le(int(window))]
        )
        if window != "full" and not prefix.groupby("user_id").size().eq(int(window)).all():
            raise ValueError("Incomplete prefix history")
        scoped = items.loc[items.order_id.isin(prefix.order_id)]
        frame = timing_features(prefix)
        frame["expected_distinct_3_orders"] = diversity_features(scoped, prefix)
        for uid, user_orders in prefix.groupby("user_id"):
            baskets = [basket_lookup.get(oid, set()) for oid in user_orders.order_id]
            if any(not basket for basket in baskets):
                raise ValueError("Missing order basket")
            sizes = pd.Series([len(basket) for basket in baskets], dtype=float)
            gaps = user_orders.loc[user_orders.order_number.gt(1), "days_since_prior_order"]
            if gaps.isna().any():
                raise ValueError("Missing nonstructural gap")
            frame.loc[uid, "mean_gap"] = float(np.float32(gaps.mean()))
            frame.loc[uid, "gap_iqr"] = float(gaps.quantile(0.75) - gaps.quantile(0.25))
            frame.loc[uid, "mean_basket"] = sizes.mean()
            frame.loc[uid, "basket_iqr"] = sizes.quantile(0.75) - sizes.quantile(0.25)
            frame.loc[uid, "basket_jaccard_mean"] = sum(
                len(a & b) / len(a | b) for a, b in zip(baskets[:-1], baskets[1:], strict=True)
            ) / (len(baskets) - 1)
            frame.loc[uid, "daytime_order_share"] = user_orders.order_hour_of_day.between(
                9, 16
            ).mean()
        views[window] = frame.loc[:, list(H2)]
    return views
