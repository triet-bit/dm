"""Build and validate prefix history features for one fixed train cohort."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from instacart_mining.weighting.feature_spaces import FEATURES

PREFIXES = (5, 10, 20)
CONTEXT = ("n_orders", "n_items", "n_gap_observations", "n_recent_orders")
FEATURE_UNITS = {
    "mean_gap": "recorded days",
    "gap_iqr": "recorded days",
    "mean_basket": "products/order",
    "basket_iqr": "products/order",
    "basket_size_trend": "products/order step",
    "distinct_products": "products",
    "reorder_rate": "fraction",
    "recent_reorder_rate": "fraction",
    "basket_jaccard_mean": "fraction",
    "daytime_order_share": "fraction",
    "hour_concentration": "fraction",
    "weekday_concentration": "fraction",
}


def create_inner_split(
    train_ids: pd.Index, seed: int = 42, fit_percent: int = 80
) -> tuple[pd.Index, pd.Index]:
    """Create deterministic inner-fit/screen IDs using sorted IDs and a seeded permutation."""
    if not train_ids.is_unique or train_ids.hasnans:
        raise ValueError("Train IDs must be unique and nonmissing.")
    if not 0 < fit_percent < 100:
        raise ValueError("fit_percent must be between zero and one hundred.")
    ordered = train_ids.sort_values().to_numpy()
    shuffled = np.random.default_rng(seed).permutation(ordered)
    fit_count = len(shuffled) * fit_percent // 100
    fit_ids = pd.Index(shuffled[:fit_count], name="user_id")
    screen_ids = pd.Index(shuffled[fit_count:], name="user_id")
    if fit_ids.intersection(screen_ids).size or len(fit_ids) + len(screen_ids) != len(train_ids):
        raise ValueError("Inner split is not a disjoint partition of official train IDs.")
    return fit_ids, screen_ids


def create_scoring_sample(screen_ids: pd.Index, seed: int = 42, size: int = 5000) -> pd.Index:
    """Select a fixed, ordered scoring sample from inner-screen membership."""
    if not screen_ids.is_unique or len(screen_ids) < size:
        raise ValueError("Inner-screen IDs must be unique and cover the scoring sample.")
    positions = np.random.RandomState(seed).permutation(len(screen_ids))[:size]
    return pd.Index(screen_ids.to_numpy()[positions], name="user_id")


def aggregate_prefix_orders(orders: pd.DataFrame, prefix: int) -> pd.DataFrame:
    """Reaggregate the eleven order-cache features independently at one prefix."""
    if prefix not in PREFIXES:
        raise ValueError("prefix must be one of 5, 10 or 20.")
    data = orders.loc[orders["order_number"].le(prefix)].copy()
    data = data.sort_values(["user_id", "order_number"], kind="mergesort")
    group = data.groupby("user_id", sort=True, observed=True)
    n_orders = group.size().rename("n_orders")
    if not n_orders.eq(prefix).all():
        raise ValueError(f"Every cohort customer must have exactly {prefix} cached orders.")

    output = pd.DataFrame(index=n_orders.index)
    output["n_orders"] = n_orders.astype("int16")
    output["n_items"] = group["basket_size"].sum().astype("int64")
    output["n_gap_observations"] = group["days_since_prior_order"].count().astype("int16")
    if not output["n_gap_observations"].eq(prefix - 1).all():
        raise ValueError("Prefix gap counts must exclude exactly the structural first-order gap.")

    # Preserve the producer's float32 mean-gap calculation, then widen for persisted precision.
    output["mean_gap"] = group["days_since_prior_order"].mean().astype("float32").astype(
        "float64"
    )
    gap_q = group["days_since_prior_order"].quantile(
        [0.25, 0.75], interpolation="linear"
    ).unstack()
    output["gap_iqr"] = (gap_q[0.75] - gap_q[0.25]).astype("float64")
    basket_q = group["basket_size"].quantile([0.25, 0.75], interpolation="linear").unstack()
    output["basket_iqr"] = (basket_q[0.75] - basket_q[0.25]).astype("float64")

    order_number = data["order_number"].astype("int64")
    sum_x = order_number.groupby(data["user_id"], sort=True).sum()
    sum_x2 = order_number.pow(2).groupby(data["user_id"], sort=True).sum()
    sum_xy = (order_number * data["basket_size"].astype("int64")).groupby(
        data["user_id"], sort=True
    ).sum()
    n = output["n_orders"].astype("int64")
    sum_y = output["n_items"]
    output["basket_size_trend"] = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x.pow(2))
    output["mean_basket"] = output["n_items"] / n

    eligible = data.loc[data["order_number"].gt(1)]
    eligible_group = eligible.groupby("user_id", sort=True, observed=True)
    output["reorder_rate"] = eligible_group["reordered_items"].sum() / eligible_group[
        "basket_size"
    ].sum()
    recent = eligible.loc[eligible["order_number"].ge(prefix - 4)]
    recent_group = recent.groupby("user_id", sort=True, observed=True)
    output["recent_reorder_rate"] = recent_group["reordered_items"].sum() / recent_group[
        "basket_size"
    ].sum()
    output["n_recent_orders"] = recent_group.size().astype("int16")
    expected_recent = {5: 4, 10: 5, 20: 5}[prefix]
    if not output["n_recent_orders"].eq(expected_recent).all():
        raise ValueError("Recent eligibility must be 4/5/5 orders at prefixes 5/10/20.")

    previous_basket = group["basket_size"].shift()
    pair_rows = data["order_number"].gt(1)
    union = previous_basket + data["basket_size"] - data["previous_overlap"]
    if union.loc[pair_rows].le(0).any():
        raise ValueError("Adjacent prefix basket unions must be positive.")
    jaccard = data.loc[pair_rows, "previous_overlap"] / union.loc[pair_rows]
    jaccard.index = data.loc[pair_rows, "user_id"]
    output["basket_jaccard_mean"] = jaccard.groupby(level=0, sort=True).mean()
    pair_counts = jaccard.groupby(level=0, sort=True).size()
    if not pair_counts.eq(prefix - 1).all():
        raise ValueError("Jaccard must use every adjacent pair inside each prefix.")

    daytime = data["order_hour_of_day"].between(9, 16).groupby(data["user_id"]).sum()
    output["daytime_order_share"] = daytime / n
    hour_counts = data.groupby(["user_id", "order_hour_of_day"], observed=True).size()
    output["hour_concentration"] = hour_counts.groupby(level=0).max() / n
    weekday_counts = data.groupby(["user_id", "order_dow"], observed=True).size()
    output["weekday_concentration"] = weekday_counts.groupby(level=0).max() / n
    return output


def slow_prefix_row(
    orders: pd.DataFrame, prefix: int, distinct_count: int
) -> dict[str, float]:
    """Independent scalar reference for a single-customer correctness sample."""
    rows = orders.loc[orders["order_number"].le(prefix)].sort_values("order_number")
    if len(rows) != prefix:
        raise ValueError("Scalar reference needs a complete prefix.")
    gap = rows["days_since_prior_order"].to_numpy(dtype="float32")[1:]
    baskets = rows["basket_size"].to_numpy(dtype="int64")
    eligible = rows.loc[rows["order_number"].gt(1)]
    recent = eligible.tail(5)
    overlap = rows["previous_overlap"].to_numpy(dtype="float64")[1:]
    unions = baskets[:-1] + baskets[1:] - overlap
    number = rows["order_number"].to_numpy(dtype="int64")
    centered_x = number - number.mean()
    slope = float(np.dot(centered_x, baskets - baskets.mean()) / np.dot(centered_x, centered_x))
    hourly = rows["order_hour_of_day"].value_counts()
    daily = rows["order_dow"].value_counts()
    return {
        "mean_gap": float(np.mean(gap, dtype="float32")),
        "gap_iqr": float(
            np.quantile(gap, 0.75, method="linear")
            - np.quantile(gap, 0.25, method="linear")
        ),
        "mean_basket": float(baskets.mean()),
        "basket_iqr": float(
            np.quantile(baskets, 0.75, method="linear")
            - np.quantile(baskets, 0.25, method="linear")
        ),
        "basket_size_trend": slope,
        "distinct_products": float(distinct_count),
        "reorder_rate": float(eligible["reordered_items"].sum() / eligible["basket_size"].sum()),
        "recent_reorder_rate": float(recent["reordered_items"].sum() / recent["basket_size"].sum()),
        "basket_jaccard_mean": float(np.mean(overlap / unions)),
        "daytime_order_share": float(rows["order_hour_of_day"].between(9, 16).mean()),
        "hour_concentration": float(hourly.max() / prefix),
        "weekday_concentration": float(daily.max() / prefix),
    }


def summarize_reliability(prefix_table: pd.DataFrame) -> pd.DataFrame:
    """Summarize prefix-5/10 signed and absolute error against prefix-20."""
    rows: list[dict[str, object]] = []
    wide = {
        prefix: prefix_table.loc[prefix_table["prefix_orders"].eq(prefix)].set_index("user_id")
        for prefix in PREFIXES
    }
    for feature in FEATURES:
        reference = wide[20][feature]
        for prefix in PREFIXES:
            current = wide[prefix][feature]
            delta = current - reference
            abs_delta = delta.abs()
            spearman = current.corr(reference, method="spearman")
            row: dict[str, Any] = {
                "feature": feature,
                "unit": FEATURE_UNITS[feature],
                "prefix_orders": prefix,
                "reference_prefix_orders": 20,
                "n": int(current.notna().sum()),
                "spearman": float(spearman) if pd.notna(spearman) else None,
                "spearman_status": "defined" if pd.notna(spearman) else "undefined_constant",
                "median_absolute_difference": float(abs_delta.median()),
                "signed_difference_median": float(delta.median()),
                "signed_difference_q1": float(delta.quantile(0.25)),
                "signed_difference_q3": float(delta.quantile(0.75)),
                "signed_difference_iqr": float(
                    delta.quantile(0.75) - delta.quantile(0.25)
                ),
            }
            for q, label in (
                (0.01, "p01"),
                (0.05, "p05"),
                (0.25, "q1"),
                (0.50, "median"),
                (0.75, "q3"),
                (0.95, "p95"),
                (0.99, "p99"),
            ):
                row[f"signed_difference_{label}"] = float(delta.quantile(q))
                row[f"absolute_difference_{label}"] = float(abs_delta.quantile(q))
            rows.append(row)
    return pd.DataFrame(rows)
