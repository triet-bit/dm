"""Compatibility imports for the recommendation package."""

from instacart_mining.models.recommendation import (
    load_eval_baskets,
    load_products,
    load_rules,
    parse_product_ids,
    recommend,
    recommend_popular,
)

__all__ = [
    "load_eval_baskets",
    "load_products",
    "load_rules",
    "parse_product_ids",
    "recommend",
    "recommend_popular",
]
