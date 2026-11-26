"""Tests for src/instacart_mining/features/transactions.py"""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.features.transactions import (
    build_basket_matrix,
    product_order_counts,
    sample_orders,
    split_eval_baskets,
    to_mlxtend_frame,
    top_products,
)


def example_lines() -> pd.DataFrame:
    return pd.DataFrame({"order_id": [10, 10, 11, 12], "product_id": [1, 2, 1, 3]})

def test_build_basket_matrix_keep_empty_orders() -> None:
    """Đơn chỉ chứa sản phẩm ngoài top-N vẫn là một dòng trong ma trận"""
    matrix = build_basket_matrix(example_lines(), np.array([10, 11, 12]), np.array([1, 2]))

    assert matrix.shape == (3, 2)
    assert matrix.toarray().tolist() == [[True, True], [True, False], [False, False]]

def test_product_order_counts() -> None:
    """Mỗi sản phẩm được đếm theo số đơn chứa nó"""
    counts = product_order_counts(example_lines())
    assert counts.to_dict() == {1: 2, 2: 1, 3: 1}

def test_top_products_breaks_ties_by_smaller_id() -> None:
    """Sản phẩm 2 và 3 cùng 1 đơn: mã nhỏ hơn được chọn"""
    counts = product_order_counts(example_lines())

    assert top_products(counts, 2).tolist() == [1, 2]
    assert top_products(counts, 10).tolist() == [1, 2, 3]

def test_top_products_rejects_non_positive_n() -> None:
    """n = 0 là đầu vào không hợp lệ"""
    counts = product_order_counts(example_lines())

    with pytest.raises(ValueError):
        top_products(counts, 0)

def test_to_mlxtend_frame_uses_string_columns_and_sparse_bool() -> None:
    """mlxtend cần tên cột dạng chuỗi và kiểu Sparse[bool]"""
    product_ids = np.array([1, 2])
    matrix = build_basket_matrix(example_lines(), np.array([10, 11, 12]), product_ids)
    frame = to_mlxtend_frame(matrix, product_ids)

    assert frame.columns.tolist() == ["1", "2"]
    assert all(isinstance(dtype, pd.SparseDtype) for dtype in frame.dtypes)
    assert frame.sparse.to_dense().to_numpy().tolist() == [
        [True, True], [True, False], [False, False]
    ]

def test_sample_orders_is_reproducible() -> None:
    """Cùng seed cho cùng mẫu; không có đơn bị chọn hai lần"""
    order_ids = np.arange(1, 10)
    first = sample_orders(order_ids, 5)
    second = sample_orders(order_ids, 5)

    assert first.tolist() == second.tolist()
    assert len(set(first.tolist())) == 5

def test_sample_orders_rejects_too_large_n() -> None:
    """Không thể lấy nhiều đơn hơn số đơn hiện tại"""
    with pytest.raises(ValueError):
        sample_orders(np.arange(3), 5)

def test_split_eval_baskets() -> None:
    """Giỏ giữ thứ tự cho vào giỏ; mỗi khách chỉ nằm ở một tập"""
    train_lines = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 3, 3, 3, 4],
            "product_id": [5, 6, 7, 8, 9, 5, 6],
            "add_to_cart_order": [2, 1, 1, 1, 3, 2, 1]
        }
    )
    train_orders = pd.DataFrame({"order_id": [1, 2, 3, 4], "user_id": [100, 200, 300, 400]})

    validation, test = split_eval_baskets(train_lines, train_orders)

    assert len(validation) == 2
    assert len(test) == 2
    assert set(validation["user_id"]).isdisjoint(set(test["user_id"]))

    baskets = pd.concat([validation, test]).set_index("order_id")
    assert baskets.loc[1, "product_ids"] == [6, 5]
    assert baskets.loc[3, "n_items"] == 3