"""History-adjusted order-based diversity and pairwise timing concentration."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

OLD = ("distinct_products", "hour_concentration", "weekday_concentration")
NEW = (
    "expected_distinct_3_orders",
    "hour_pairwise_concentration",
    "weekday_pairwise_concentration",
)
H1 = (
    "mean_gap",
    "gap_iqr",
    "mean_basket",
    "basket_iqr",
    "basket_jaccard_mean",
    "daytime_order_share",
)
H2 = (*H1[:4], NEW[0], H1[4], H1[5], *NEW[1:])


def expected_distinct(counts: np.ndarray, n_orders: int) -> float:
    """Exact expected union size of three uniformly sampled orders, without replacement.

    Each count is the number of distinct orders containing one product, never its
    item quantity. Sum 1 - choose(n-d, 3)/choose(n, 3) over observed products.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if (
        n_orders < 3
        or not np.isfinite(counts).all()
        or (counts < 1).any()
        or (counts > n_orders).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Rarefaction needs n>=3 and integer order-incidence counts in [1,n].")
    absent = n_orders - counts
    numerator = np.where(absent >= 3, absent * (absent - 1) * (absent - 2), 0)
    denominator = float(n_orders * (n_orders - 1) * (n_orders - 2))
    return float(np.sum(1.0 - numerator / denominator))


def pairwise_concentration(counts: np.ndarray) -> float:
    """Probability two distinct observed orders have the same timing category."""
    counts = np.asarray(counts, dtype=np.float64)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
        or counts.sum() < 2
    ):
        raise ValueError("Pairwise concentration needs integer counts and at least two orders.")
    n = float(counts.sum())
    return float(np.sum(counts * (counts - 1)) / (n * (n - 1)))


def timing_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate two pairwise concentrations, rejecting duplicate order records."""
    if orders.order_id.duplicated().any():
        raise ValueError("Each order must occur once.")
    result = pd.DataFrame(index=pd.Index(sorted(orders.user_id.unique()), name="user_id"))
    for source, target, categories in (
        ("order_hour_of_day", NEW[1], range(24)),
        ("order_dow", NEW[2], range(7)),
    ):
        if not orders[source].isin(categories).all():
            raise ValueError("Invalid or missing timing category.")
        counts = orders.groupby(["user_id", source], observed=True).size()
        numerator = (counts * (counts - 1)).groupby(level=0).sum()
        n = counts.groupby(level=0).sum()
        if n.lt(2).any():
            raise ValueError("Every customer needs at least two orders.")
        result[target] = numerator / (n * (n - 1))
    return result


def diversity_features(items: pd.DataFrame, orders: pd.DataFrame) -> pd.Series:
    """Aggregate rarefaction from unique order-product incidences for a bounded partition."""
    if orders.order_id.duplicated().any():
        raise ValueError("Order metadata must be unique.")
    merged = (
        items[["order_id", "product_id"]]
        .drop_duplicates()
        .merge(orders[["order_id", "user_id"]], on="order_id", validate="many_to_one")
    )
    if set(merged.order_id) != set(orders.order_id):
        raise ValueError("Each selected prior order must have item records.")
    n = orders.groupby("user_id").size()
    incidence = merged.groupby(["user_id", "product_id"]).size()
    values = {
        u: expected_distinct(g.to_numpy(), int(n.loc[u])) for u, g in incidence.groupby(level=0)
    }
    return pd.Series(values, name=NEW[0]).rename_axis("user_id")


def brute_force_distinct(items: pd.DataFrame, order_ids: list[int]) -> float:
    """Independent small-history oracle enumerating all three-order combinations."""
    if len(order_ids) < 3 or len(order_ids) > 10:
        raise ValueError("Brute-force oracle is restricted to 3..10 orders.")
    baskets = {o: set(items.loc[items.order_id.eq(o), "product_id"]) for o in order_ids}
    unions = [
        len(set().union(*(baskets[o] for o in subset))) for subset in combinations(order_ids, 3)
    ]
    return float(np.mean(unions))


def transform_adjusted(frame: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    """Apply fixed E3-compatible transforms without learning from evaluation rows."""
    values = frame.loc[:, features].to_numpy(dtype=np.float64, copy=True)
    for i, name in enumerate(features):
        if name in ("mean_basket", "basket_iqr", NEW[0]):
            if (values[:, i] < 0).any():
                raise ValueError("log1p inputs must be nonnegative.")
            values[:, i] = np.log1p(values[:, i])
    if not np.isfinite(values).all():
        raise ValueError("Features must be finite; no implicit imputation is permitted.")
    return values
