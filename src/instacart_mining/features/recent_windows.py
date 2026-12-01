"""Prior-order window rates and deterministic measurement sensitivity."""

import numpy as np
import pandas as pd


def build_recent_windows(
    order_features: pd.DataFrame,
    windows: tuple[int, ...],
) -> pd.DataFrame:
    """Compute pooled rates, internal spans and delete-one sensitivity per user/W."""
    if not windows or len(set(windows)) != len(windows) or min(windows) < 1:
        raise ValueError("Windows must be unique positive integers.")
    orders = order_features.sort_values(["user_id", "order_number"])
    if (orders["basket_size"] <= 0).any():
        raise ValueError("Every basket must contain items.")
    eligible = orders.loc[orders["order_number"].ge(2)].copy()
    eligible["reverse_rank"] = eligible.groupby("user_id").cumcount(ascending=False)
    parts = []
    for window in windows:
        selected = eligible.loc[eligible["reverse_rank"].lt(window)].copy()
        g = selected.groupby("user_id", sort=True)
        result = g.agg(
            n_recent_orders=("order_number", "size"),
            window_items=("basket_size", "sum"),
            window_reordered=("reordered_items", "sum"),
        )
        result["recent_reorder_rate"] = result["window_reordered"] / result["window_items"]
        internal = g.cumcount().gt(0)
        selected["internal_gap"] = selected["days_since_prior_order"].where(internal, 0)
        result["span_days_recorded"] = selected.groupby("user_id")["internal_gap"].sum()
        selected["capped_gap"] = internal & selected["days_since_prior_order"].eq(30)
        result["n_capped_gaps"] = selected.groupby("user_id")["capped_gap"].sum()
        result["has_capped_gap"] = result["n_capped_gaps"].gt(0)
        b_total = g["basket_size"].transform("sum")
        r_total = g["reordered_items"].transform("sum")
        denominator = b_total - selected["basket_size"]
        leave_one = np.divide(
            r_total - selected["reordered_items"],
            denominator,
            out=np.full(len(selected), np.nan),
            where=denominator.to_numpy() > 0,
        )
        selected["delete_one_change"] = np.abs(leave_one - r_total / b_total)
        result["delete_one_sensitivity"] = selected.groupby("user_id")["delete_one_change"].mean()
        result["window"] = window
        parts.append(result.set_index("window", append=True))
    return pd.concat(parts).sort_index()
