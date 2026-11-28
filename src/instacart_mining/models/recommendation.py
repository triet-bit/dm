"""Load and apply association rules."""

from collections.abc import Iterable
from itertools import combinations, islice
from pathlib import Path

import pandas as pd


def parse_product_ids(value: str) -> frozenset[int]:
    """Parse pipe-separated product IDs."""
    if not value.strip():
        return frozenset()

    return frozenset(int(item.strip()) for item in value.split("|"))


def load_rules(path: str | Path) -> pd.DataFrame:
    """Load and validate exported association rules."""
    rules = pd.read_csv(
        path,
        dtype={
            "antecedent_ids": "string",
            "consequent_id": "int64",
        },
        keep_default_na=False,
    )

    required = {
        "antecedent_ids",
        "consequent_id",
        "support",
        "confidence",
        "lift",
    }

    missing = required.difference(rules.columns)
    if missing:
        raise ValueError(f"Bảng luật thiếu các cột: {sorted(missing)}")

    rules["antecedents"] = rules["antecedent_ids"].map(parse_product_ids)

    for column in ("support", "confidence", "lift"):
        rules[column] = pd.to_numeric(rules[column], errors="raise")

    if rules[["support", "confidence", "lift"]].isna().any().any():
        raise ValueError("Bảng luật có chỉ số bị thiếu")

    if not rules["support"].between(0, 1).all():
        raise ValueError("Support phải nằm trong khoảng từ 0 đến 1")

    if not rules["confidence"].between(0, 1).all():
        raise ValueError("Confidence phải nằm trong khoảng từ 0 đến 1")

    if not rules["lift"].gt(0).all():
        raise ValueError("Lift phải lớn hơn 0")

    if rules["antecedents"].map(len).eq(0).any():
        raise ValueError("Bảng luật có vế trái rỗng")

    self_rules = [
        consequent in antecedents
        for antecedents, consequent in zip(
            rules["antecedents"], rules["consequent_id"]
        )
    ]

    if any(self_rules):
        raise ValueError("Bảng luật có sản phẩm vế phải nằm trong vế trái")

    return rules


def load_products(path: str | Path) -> pd.DataFrame:
    """Load the product catalog in popularity order."""
    products = pd.read_csv(
        path,
        dtype={"product_id": "int64"},
        keep_default_na=False,
    )

    required = {"product_id", "product_name", "n_orders"}
    missing = required.difference(products.columns)

    if missing:
        raise ValueError(f"Danh mục thiếu các cột: {sorted(missing)}")

    products["n_orders"] = pd.to_numeric(products["n_orders"], errors="raise")

    if products["product_id"].duplicated().any():
        raise ValueError("Danh mục có product_id trùng")

    if not products["n_orders"].ge(0).all():
        raise ValueError("Số đơn của sản phẩm phải không âm")

    return products.sort_values(
        ["n_orders", "product_id"],
        ascending=[False, True],
    ).reset_index(drop=True)


def load_eval_baskets(path: str | Path) -> pd.DataFrame:
    """Load evaluation baskets and validate their sizes."""
    baskets = pd.read_csv(
        path,
        dtype={
            "order_id": "int64",
            "user_id": "int64",
            "product_ids": "string",
            "n_items": "int64",
        },
        keep_default_na=False,
    )

    required = {"order_id", "user_id", "product_ids", "n_items"}
    missing = required.difference(baskets.columns)

    if missing:
        raise ValueError(f"Bảng giỏ hàng thiếu các cột: {sorted(missing)}")

    baskets["items"] = baskets["product_ids"].map(parse_product_ids)
    actual_sizes = baskets["items"].map(len)

    if baskets["order_id"].duplicated().any():
        raise ValueError("Bảng giỏ hàng có order_id trùng")

    if not actual_sizes.eq(baskets["n_items"]).all():
        raise ValueError("n_items không khớp số sản phẩm khác nhau trong giỏ")

    return baskets.sort_values("order_id").reset_index(drop=True)

class RuleRecommender:
    """Index ranked rules for reuse across baskets."""

    def __init__(self, rules: pd.DataFrame, ranking: str = "confidence") -> None:
        """Build an index keyed by complete antecedents."""
        if ranking not in {"confidence", "lift"}:
            raise ValueError("ranking must be confidence or lift")
        secondary = "lift" if ranking == "confidence" else "confidence"
        ranked = rules.assign(
            antecedent_key=rules["antecedents"].map(lambda items: tuple(sorted(items)))
        ).sort_values(
            [ranking, secondary, "support", "consequent_id", "antecedent_key"],
            ascending=[False, False, False, True, True],
        )
        self._index: dict[tuple[int, ...], list[int]] = {}
        self._ranked = list(ranked.itertuples(index=False))
        for rank, row in enumerate(self._ranked):
            self._index.setdefault(row.antecedent_key, []).append(rank)
        self._sizes = sorted({len(key) for key in self._index})

    def recommend(self, basket: Iterable[int], k: int = 5) -> list[dict[str, object]]:
        """Return up to k unique products absent from the basket."""
        if k <= 0:
            raise ValueError("k must be positive")
        seen = set(basket)
        items = sorted(seen)
        ranks = sorted(
            rank
            for size in self._sizes
            for key in combinations(items, size)
            for rank in self._index.get(key, ())
        )
        results = []
        for rank in ranks:
            row = self._ranked[rank]
            product_id = int(row.consequent_id)
            if product_id in seen:
                continue
            seen.add(product_id)
            results.append(
                {
                    "product_id": product_id,
                    "product_name": getattr(row, "consequent_name", None),
                    "antecedent_ids": list(row.antecedent_key),
                    "support": float(row.support),
                    "confidence": float(row.confidence),
                    "lift": float(row.lift),
                }
            )
            if len(results) == k:
                break
        return results


def recommend(
    basket: Iterable[int], rules: pd.DataFrame, k: int = 5, ranking: str = "confidence"
) -> list[dict[str, object]]:
    """Rank matching association rules for one basket."""
    return RuleRecommender(rules, ranking).recommend(basket, k)


def popular_ids(products: pd.DataFrame) -> list[int]:
    """Rank unique products by order count, then by product ID."""
    ranked = products.sort_values(["n_orders", "product_id"], ascending=[False, True])
    return ranked["product_id"].drop_duplicates().tolist()


def popular_from_ranked(basket: Iterable[int], ranked_ids: Iterable[int], k: int) -> list[int]:
    """Take the first k available products from a unique popularity ranking."""
    if k <= 0:
        raise ValueError("k must be positive")
    items = set(basket)
    return list(islice((item for item in ranked_ids if item not in items), k))


def recommend_popular(basket: Iterable[int], products: pd.DataFrame, k: int = 5) -> list[int]:
    """Recommend the most popular products absent from the basket."""
    return popular_from_ranked(basket, popular_ids(products), k)
