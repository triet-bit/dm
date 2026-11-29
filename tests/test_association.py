"""Tests for src/instacart_mining/models/association.py"""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.features.transactions import build_basket_matrix, to_mlxtend_frame
from instacart_mining.models.association import (
    TABLE_COLUMNS,
    generate_rules,
    mine_itemsets,
    rules_to_table,
)

N_ORDERS = 5

def example_frame() -> pd.DataFrame:
    """5 đơn: 1 = Sữa, 2 = Bánh mì, 3 = Bơ, 4 = Trứng"""
    baskets = {1: [1, 2, 3], 2: [1, 2], 3: [1, 4], 4: [2, 3], 5: [1, 2, 4]}
    lines = pd.DataFrame(
        [(order, product) for order, products in baskets.items() for product in products],
        columns=["order_id", "product_id"]
    )
    product_ids = np.array([1, 2, 3, 4])
    matrix = build_basket_matrix(lines, np.array(list(baskets)), product_ids)

    return to_mlxtend_frame(matrix, product_ids)

def example_products() -> pd.DataFrame:
    """Bảng sản phẩm đã ghép tên aisle/department"""
    return pd.DataFrame(
        {
            "product_id": [1, 2, 3, 4],
            "product_name": ["Milk", "Bread", "Butter", "Eggs"],
            "aisle": ["milk", "bread", "butter", "egg"],
            "department": ["dairy", "bakery", "dairy", "dairy"]
        }
    )

def itemset_support(itemsets: pd.DataFrame) -> set:
    """Tập (itemset, support) để do sánh không phụ thuộc thứ tự dòng"""
    return {
        (frozenset(items), round(support, 6))
        for items, support in zip(itemsets["itemsets"], itemsets["support"])
    }

def test_mine_itemsets_fpgrowth() -> None:
    """min_support 0.4 (≥ 2/5 đơn): 4 tập 1 món và 3 cặp"""
    itemsets = mine_itemsets(example_frame(), min_support=0.4)

    assert itemset_support(itemsets) == {
        (frozenset({"1"}), 0.8),
        (frozenset({"2"}), 0.8),
        (frozenset({"3"}), 0.4),
        (frozenset({"4"}), 0.4),
        (frozenset({"1", "2"}), 0.6),
        (frozenset({"2", "3"}), 0.4),
        (frozenset({"1", "4"}), 0.4),
    }

def test_apriori_matches_fpgrowth() -> None:
    """Hai thuật toán cho cùng tập phổ biến và cùng support"""
    frame = example_frame()

    fpgrowth_res = mine_itemsets(frame, min_support=0.2)
    apriori_res = mine_itemsets(frame, min_support=0.2, algorithm="apriori")

    assert itemset_support(fpgrowth_res) == itemset_support(apriori_res)

def test_mine_itemsets_rejects_unknown_algorithms() -> None:
    """Báo lỗi với tên thuật toán không hợp lệ"""
    with pytest.raises(ValueError):
        mine_itemsets(example_frame(), min_support=0.4, algorithm="xyz")

def test_generate_rules_kees_lift_above_one() -> None:
    """Sữa ↔ Bánh mì có lift 0,9375 nên bị loại; còn 4 luật lift 1,25."""
    itemsets = mine_itemsets(example_frame(), min_support=0.4)
    rules = generate_rules(itemsets, N_ORDERS, 0.5)

    assert len(rules) == 4
    assert (rules["lift"] > 1).all()

    pairs = set(zip(rules["antecedents"], rules["consequents"]))

    assert (frozenset({"1"}), frozenset({"2"})) not in pairs
    assert (frozenset({"2"}), frozenset({"1"})) not in pairs

def test_generate_rules_keeps_single_product_consequent() -> None:
    """Với tập 3 món, luật kiểu A → {B, C} phải bị loại"""
    itemsets = mine_itemsets(example_frame(), min_support=0.2)
    rules = generate_rules(itemsets, N_ORDERS, 0.5)

    assert not rules.empty
    assert (rules["consequents"].apply(len) == 1).all()

def test_generate_rules_handles_empty_itemsets() -> None:
    """Không có tập phổ biến nào thì trả bảng rỗng, không báo lỗi"""
    itemsets = mine_itemsets(example_frame(), min_support=0.9)
    rules = generate_rules(itemsets, N_ORDERS, 0.5)
    assert rules.empty

def test_rules_to_table_format() -> None:
    """Đúng cột bàn giao, đúng tên sản phẩm, xếp theo lift rồi confidence"""
    itemsets = mine_itemsets(example_frame(), min_support=0.4)
    rules = generate_rules(itemsets, N_ORDERS, 0.5)

    table = rules_to_table(rules, example_products(), N_ORDERS)

    assert table.columns.tolist() == [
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
        "n_orders"
    ]
    assert table["antecedent_ids"].tolist() == ["3", "4", "1", "2"]
    first = table.iloc[0]
    assert first["antecedent_names"] == "Butter"
    assert first["consequent_id"] == 2
    assert first["consequent_name"] == "Bread"
    assert first["consequent_department"] == "bakery"
    assert first["confidence"] == pytest.approx(1.0)
    assert (table["n_orders"] == 2).all()

def test_rules_to_table_handles_empty_rules() -> None:
    """Không có luật nào: bảng rỗng nhưng vẫn đủ cột bàn giao"""
    itemsets = mine_itemsets(example_frame(), min_support=0.4)
    rules = generate_rules(itemsets, N_ORDERS, 1.01)
    assert rules.empty

    table = rules_to_table(rules, example_products(), N_ORDERS)
    assert table.empty
    assert table.columns.tolist() == TABLE_COLUMNS