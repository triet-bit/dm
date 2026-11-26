"""Chuẩn bị giỏ hàng cho khai phá luật kết hợp.

Đếm số đơn chứa mỗi sản phẩm, chọn top-N, dựng ma trận có/không dạng thưa
(giữ đủ mọi đơn), lấy mẫu đơn và chia giỏ đánh giá theo khách hàng.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def product_order_counts(lines: pd.DataFrame) -> pd.Series:
    """Đếm số đơn chứa mỗi sản phẩm"""
    return lines["product_id"].value_counts()

def top_products(counts: pd.Series, n: int) -> np.ndarray:
    """Chọn top-N sản phẩm phổ biến"""
    if n <= 0:
        raise ValueError("n phải là số nguyên dương")

    table = counts.rename_axis("product_id").reset_index(name="n_orders")
    table = table.sort_values(["n_orders", "product_id"], ascending=[False, True])
    return table.head(n)["product_id"].to_numpy()

def build_basket_matrix(
        lines: pd.DataFrame, 
        order_ids: np.ndarray, 
        product_ids: np.ndarray
    ) -> sparse.csr_matrix:
    """Ma trận thưa"""
    rows = pd.Index(order_ids).get_indexer(lines["order_id"])
    cols = pd.Index(product_ids).get_indexer(lines["product_id"])
    keep = (rows >= 0) & (cols >= 0)
    data = np.ones(keep.sum(), dtype = bool)

    return sparse.csr_matrix(
        (data, (rows[keep], cols[keep])),
        shape=(len(order_ids), len(product_ids))
    )

def to_mlxtend_frame(matrix: sparse.csr_matrix, product_ids: np.ndarray) -> pd.DataFrame:
    """Chuyển sang định dạng của mlxtend"""
    return pd.DataFrame.sparse.from_spmatrix(matrix, columns=product_ids.astype(str))

def sample_orders(order_ids: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    """Lấy ngẫu nhiên n đơn"""
    if n > len(order_ids):
        raise ValueError("n lớn hơn số đơn hiện có")
    
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(order_ids, size=n, replace=False))

def split_eval_baskets(
        train_lines: pd.DataFrame,
        train_orders: pd.DataFrame,
        seed: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo tập đánh giá"""
    ordered = train_lines.sort_values(["order_id", "add_to_cart_order"])
    baskets = ordered.groupby("order_id")["product_id"].agg(list).reset_index(name="product_ids")
    baskets["n_items"] = baskets["product_ids"].str.len()
    baskets = baskets.merge(train_orders[["order_id", "user_id"]], on="order_id")

    users = np.sort(baskets["user_id"].unique())
    rng = np.random.default_rng(seed)
    val_users = rng.permutation(users)[ : len(users) // 2]
    is_val = baskets["user_id"].isin(val_users)

    return (
        baskets[is_val].reset_index(drop=True),
        baskets[~is_val].reset_index(drop=True)
    )