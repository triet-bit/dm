"""Product richness and overlap between adjacent prior baskets."""

import numpy as np
import pandas as pd


def summarize_product_partition(
    events: pd.DataFrame,
    prior_orders: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Reduce all events of a customer partition, regardless of CSV chunk order."""
    if not events["order_id"].isin(prior_orders.index).all():
        raise ValueError("Product events contain an order outside prior.")
    if events.duplicated(["order_id", "product_id"]).any():
        raise ValueError("A duplicate order-product pair is not allowed.")
    linked = (
        events[["order_id", "product_id"]]
        .join(prior_orders[["user_id", "order_number"]], on="order_id", validate="many_to_one")
        .sort_values(["user_id", "product_id", "order_number"])
    )
    same_pair = linked["user_id"].eq(linked["user_id"].shift()) & linked["product_id"].eq(
        linked["product_id"].shift()
    )
    distinct = linked.loc[~same_pair].groupby("user_id").size().rename("distinct_products")
    adjacent = same_pair & linked["order_number"].sub(linked["order_number"].shift()).eq(1)
    intersections = linked.loc[adjacent].groupby("order_id").size()
    # Absent overlap on a valid pair is a count of zero, not missing-data imputation.
    intersections = intersections.reindex(prior_orders.index, fill_value=0).rename(
        "previous_overlap"
    )
    return distinct.sort_index(), intersections.sort_index()


def mean_adjacent_basket_jaccard(
    order_features: pd.DataFrame,
    intersections: pd.Series,
) -> pd.Series:
    """Average Jaccard equally over adjacent pairs, excluding the first order."""
    orders = order_features.sort_values(["user_id", "order_number"])
    overlap = intersections.reindex(orders.index)
    previous = orders.groupby("user_id")["basket_size"].shift()
    pair = orders["order_number"].gt(1)
    bound = np.minimum(previous[pair], orders.loc[pair, "basket_size"])
    if overlap[pair].isna().any() or not overlap[pair].between(0, bound).all():
        raise ValueError("Invalid adjacent basket intersections.")
    union = previous[pair] + orders.loc[pair, "basket_size"] - overlap[pair]
    if union.le(0).any():
        raise ValueError("Adjacent basket unions must be positive.")
    scores = overlap[pair] / union
    return scores.groupby(orders.loc[pair, "user_id"]).mean().rename("basket_jaccard_mean")
