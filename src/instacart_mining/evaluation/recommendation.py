"""Prepare reproducible masked baskets and evaluate recommendations."""

import random
from collections.abc import Callable, Iterable
from typing import cast

import pandas as pd

from instacart_mining.models.recommendation import parse_product_ids

CASE_DTYPES = {
    "order_id": "int64",
    "user_id": "int64",
    "basket": "object",
    "target_id": "int64",
    "target_in_catalog": "bool",
}


def prepare_cases(
    baskets: pd.DataFrame,
    catalog_ids: Iterable[int],
    seed: int = 42,
) -> pd.DataFrame:
    """Hide one seeded product per basket with at least two distinct products."""
    catalog = frozenset(int(item) for item in catalog_ids)
    records = []

    ordered = baskets.sort_values("order_id")[["order_id", "user_id", "items"]]
    rows = cast(
        Iterable[tuple[int, int, Iterable[int]]], ordered.itertuples(index=False, name=None)
    )
    for order_id, user_id, basket_items in rows:
        items = sorted(set(basket_items))

        if len(items) < 2:
            continue

        rng = random.Random(f"{seed}:{int(order_id)}")
        target = rng.choice(items)
        basket = frozenset(item for item in items if item != target)

        records.append(
            {
                "order_id": int(order_id),
                "user_id": int(user_id),
                "basket": basket,
                "target_id": target,
                "target_in_catalog": target in catalog,
            }
        )

    return pd.DataFrame(records, columns=list(CASE_DTYPES)).astype(CASE_DTYPES)


def encode_cases(cases: pd.DataFrame) -> pd.DataFrame:
    """Encode masked baskets for CSV serialization."""
    output = cases.copy()
    output["basket_ids"] = output["basket"].map(
        lambda items: "|".join(map(str, sorted(cast(Iterable[int], items))))
    )

    return output.drop(columns="basket")


def decode_cases(cases: pd.DataFrame) -> pd.DataFrame:
    """Decode masked baskets after CSV deserialization."""
    cases = cases.copy()
    cases["basket"] = cases.pop("basket_ids").map(parse_product_ids).astype("object")
    return cases[list(CASE_DTYPES)]


def evaluate_cases(
    cases: pd.DataFrame,
    predict: Callable[[frozenset[int]], Iterable[int]],
    method: str,
    k: int,
) -> tuple[dict[str, str | int | float | None], pd.DataFrame]:
    """Calculate per-basket hits and summary metrics."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")

    records = []

    inputs = cases[["order_id", "basket", "target_id", "target_in_catalog"]]
    rows = cast(
        Iterable[tuple[int, frozenset[int], int, bool]], inputs.itertuples(index=False, name=None)
    )
    for order_id, basket, target_id, target_in_catalog in rows:
        predictions = [int(item) for item in predict(basket)]

        if len(predictions) > k:
            raise ValueError("Số gợi ý vượt quá k")

        if len(predictions) != len(set(predictions)):
            raise ValueError("Danh sách gợi ý có sản phẩm trùng")

        if set(predictions).intersection(basket):
            raise ValueError("Danh sách gợi ý chứa sản phẩm đã có trong giỏ")

        rank = next((rank for rank, item in enumerate(predictions, 1) if item == target_id), None)
        records.append(
            {
                "order_id": order_id,
                "target_id": target_id,
                "target_in_catalog": target_in_catalog,
                "recommendation_ids": "|".join(map(str, predictions)),
                "n_recommendations": len(predictions),
                "hit": rank is not None,
                "target_rank": rank,
            }
        )

    details = pd.DataFrame(
        records,
        columns=[
            "order_id",
            "target_id",
            "target_in_catalog",
            "recommendation_ids",
            "n_recommendations",
            "hit",
            "target_rank",
        ],
    )

    details["target_rank"] = details["target_rank"].astype("Int64")
    n_cases = len(details)
    eligible = details[details["target_in_catalog"].eq(True)]
    n_eligible = len(eligible)

    summary = {
        "method": method,
        "k": k,
        "n_cases": n_cases,
        "n_targets_in_catalog": n_eligible,
        "target_catalog_rate": n_eligible / n_cases if n_cases else None,
        "hit_rate": float(details["hit"].mean()) if n_cases else None,
        "precision_at_k": float(details["hit"].sum()) / (n_cases * k) if n_cases else None,
        "mrr_at_k": (
            float((1 / details["target_rank"]).fillna(0).mean()) if n_cases else None
        ),
        "hit_rate_in_catalog": (
            float(eligible["hit"].mean()) if n_eligible else None
        ),
        "basket_coverage": (
            float(details["n_recommendations"].gt(0).mean())
            if n_cases
            else None
        ),
        "mean_recommendations": (
            float(details["n_recommendations"].mean()) if n_cases else None
        ),
    }

    return summary, details
