"""Khai phá tập phổ biến và luật kết hợp từ ma trận giỏ hàng
(FP-Growth / Apriori)"""

from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

ALGORITHMS = {"fpgrowth": fpgrowth, "apriori": apriori}
TABLE_COLUMNS = [
    "antecedent_ids",
    "antecedent_names",
    "antecedent_len",
    "consequent_id",
    "consequent_name",
    "consequent_aisle",
    "consequent_department",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "n_orders",
]

def mine_itemsets(
        frame: pd.DataFrame,
        min_support: float,
        max_len: int = 3,
        algorithm: str = "fpgrowth"
    ) -> pd.DataFrame:
    """Tìm tập phổ biến"""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm phải là một trong {list(ALGORITHMS)}")

    return ALGORITHMS[algorithm](
        frame, min_support=min_support, use_colnames=True, max_len=max_len
    )

def generate_rules(
        itemsets: pd.DataFrame,
        n_transactions: int,
        min_confidence: float
    ) -> pd.DataFrame:
    """Sinh luật; giữ luật có vế phải 1 sản phẩm và lift > 1"""
    if itemsets.empty:
        return pd.DataFrame()

    rules = association_rules(
        itemsets,
        num_itemsets=n_transactions,
        metric="confidence",
        min_threshold=min_confidence
    )
    keep = (rules["consequents"].apply(len) == 1) & (rules["lift"] > 1)

    return rules[keep].reset_index(drop=True)

def _to_ids(items: frozenset) -> list[int]:
    """frozenset({'2', '13'}) -> [2, 13] (xếp tăng dần)"""
    return sorted(int(item) for item in items)

def rules_to_table(
        rules: pd.DataFrame,
        products: pd.DataFrame,
        n_transactions: int
    ) -> pd.DataFrame:
    """Bảng luật bàn giao: mã, tên, aisle/department và các độ đo"""
    if rules.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS)

    info = products.set_index("product_id")
    antecedents = rules["antecedents"].apply(_to_ids)
    consequent = rules["consequents"].apply(lambda items: _to_ids(items)[0])

    table = pd.DataFrame(
        {
            "antecedent_ids": antecedents.apply(lambda ids: "|".join(map(str, ids))),
            "antecedent_names": antecedents.apply(
                lambda ids: " | ".join(info.loc[ids, "product_name"])
            ),
            "antecedent_len": antecedents.str.len(),
            "consequent_id": consequent,
            "consequent_name": info.loc[consequent, "product_name"].to_numpy(),
            "consequent_aisle": info.loc[consequent, "aisle"].to_numpy(),
            "consequent_department": info.loc[consequent, "department"].to_numpy(),
            "support": rules["support"],
            "confidence": rules["confidence"],
            "lift": rules["lift"],
            "leverage": rules["leverage"],
            "conviction": rules["conviction"],
            "n_orders": (rules["support"] * n_transactions).round().astype(int)
        }
    )

    return table.sort_values(
        ["lift", "confidence", "antecedent_ids", "consequent_id"], 
        ascending=[False, False, True, True]
    ).reset_index(drop=True)