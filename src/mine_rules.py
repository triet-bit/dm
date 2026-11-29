"""Khai phá luật kết hợp từ đơn prior và xuất bảng luật bàn giao.

Đầu ra trong artifacts/association/<out>/:
  rules.csv            bảng luật (vế trái → 1 sản phẩm gợi ý) và các độ đo
  products_top.csv     top-N sản phẩm + số đơn (ô chọn Streamlit, baseline độ phổ biến)
  eval_validation.csv  giỏ train dùng chọn ngưỡng
  eval_test.csv        giỏ train dùng báo cáo kết quả cuối
  run_config.json      tham số, seed, quy mô dữ liệu, thời gian chạy

Chạy: .venv/bin/python src/mine_rules.py --sample 200000 --out v0
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from instacart_mining.features.transactions import (
    build_basket_matrix,
    product_order_counts,
    sample_orders,
    split_eval_baskets,
    to_mlxtend_frame,
    top_products,
)
from instacart_mining.models.association import generate_rules, mine_itemsets, rules_to_table

ROOT        = Path(__file__).resolve().parent.parent
CONFIG      = tomllib.loads((ROOT / "config" / "project.toml").read_text(encoding="utf-8"))
DATA        = ROOT / CONFIG["paths"]["data_dir"]
ARTIFACTS   = ROOT / CONFIG["paths"]["artifacts_dir"] / "association"
RULES_CFG   = CONFIG["association_rules"]
SEED        = CONFIG["reproducibility"]["random_seed"]

def parse_args() -> argparse.Namespace:
    """Tham số dòng lệnh; mặc định lấy từ config/project.toml"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sample", type=int, default=None, help="số đơn lấy mẫu; bỏ trống = toàn bộ"
    )
    parser.add_argument("--top-n", type=int, default=RULES_CFG["top_n"])
    parser.add_argument("--min-support", type=float, default=RULES_CFG["min_support"])
    parser.add_argument("--min-confidence", type=float, default=RULES_CFG["min_confidence"])
    parser.add_argument("--max-len", type=int, default=RULES_CFG["max_len"])
    parser.add_argument("--algorithm", default="fpgrowth", choices=["fpgrowth", "apriori"])
    parser.add_argument("--out", default="v0", help="tên thư mục con trong artifacts/association")
    
    return parser.parse_args()

def load_products() -> pd.DataFrame:
    """products.csv ghép tên aisle và department"""
    products = pd.read_csv(DATA / CONFIG["data"]["products_file"])
    aisles = pd.read_csv(DATA / CONFIG["data"]["aisles_file"])
    departments = pd.read_csv(DATA / CONFIG["data"]["departments_file"])
    products = products.merge(aisles, on="aisle_id").merge(departments, on="department_id")

    return products[["product_id", "product_name", "aisle", "department"]]

def read_lines(file_name: str, extra: list[str] | None = None) -> pd.DataFrame:
    """Đọc bảng order-product với các cột cần thiết"""
    columns = ["order_id", "product_id", *(extra or [])]
    return pd.read_csv(DATA / file_name, usecols=columns, dtype=dict.fromkeys(columns, "int32"))

def read_orders(file_name: str, columns: list[str]) -> pd.DataFrame:
    """Đọc bảng order_<eval_set>.csv với các cột cần thiết"""
    return pd.read_csv(DATA / file_name, usecols=columns, dtype=dict.fromkeys(columns, "int32"))

def save_baskets(baskets: pd.DataFrame, path: Path) -> None:
    """Ghi giỏ đánh giá; danh sách sản phẩm nối bằng '|'"""
    ids_text = baskets["product_ids"].apply(lambda ids: "|".join(map(str, ids)))
    baskets.assign(product_ids=ids_text).to_csv(path, index=False)

def main() -> None:
    args = parse_args()
    out_dir = ARTIFACTS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    print("Đọc dữ liệu ...")
    start = time.perf_counter()
    products = load_products()
    prior_lines = read_lines(CONFIG["data"]["prior_items_file"])
    prior_orders = read_orders("orders_prior.csv", ["order_id"])["order_id"].to_numpy()
    timings["read_s"] = time.perf_counter() - start

    print("Chuẩn bị giỏ ...")
    start = time.perf_counter()
    counts = product_order_counts(prior_lines)
    top_ids = top_products(counts, args.top_n)
    if args.sample is None:
        order_ids = prior_orders
    else:
        order_ids = sample_orders(prior_orders, args.sample, SEED)
    lines = prior_lines[prior_lines["order_id"].isin(order_ids)]
    matrix = build_basket_matrix(lines, order_ids, top_ids)
    frame = to_mlxtend_frame(matrix, top_ids)
    timings["prepare_s"] = time.perf_counter() - start
    print(f"  ma trận {matrix.shape[0]:,} đơn × {matrix.shape[1]:,} sản phẩm, {matrix.nnz:,} ô")

    print(f"Khai phá ({args.algorithm}) ...")
    start = time.perf_counter()
    itemsets = mine_itemsets(frame, args.min_support, args.max_len, args.algorithm)
    timings["mine_s"] = time.perf_counter() - start

    start = time.perf_counter()
    rules = generate_rules(itemsets, len(order_ids), args.min_confidence)
    table = rules_to_table(rules, products, len(order_ids))
    timings["rules_s"] = time.perf_counter() - start
    print(f"  {len(itemsets):,} tập phổ biến, {len(table):,} luật")

    print("Tạo giỏ đánh giá ...")
    train_lines = read_lines(CONFIG["data"]["train_items_file"], ["add_to_cart_order"])
    train_orders = read_orders("orders_train.csv", ["order_id", "user_id"])
    validation, test = split_eval_baskets(train_lines, train_orders, SEED)

    print(f"Ghi kết quả vào {out_dir.relative_to(ROOT)} ...")
    table.to_csv(out_dir / "rules.csv", index=False)
    # Top-N chọn trên toàn bộ prior, nhưng số đơn đếm trên đúng tập đơn đã khai phá
    # để cùng mẫu số N với rules.csv (n_orders = support × N).
    scope_counts = product_order_counts(lines).reindex(top_ids, fill_value=0)
    top_table = (
        scope_counts.rename("n_orders").rename_axis("product_id").reset_index()
        .merge(products, on="product_id")
    )
    top_table.to_csv(out_dir / "products_top.csv", index=False)
    save_baskets(validation, out_dir / "eval_validation.csv")
    save_baskets(test, out_dir / "eval_test.csv")

    sizes = itemsets["itemsets"].apply(len).value_counts().sort_index()
    run_config = {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "algorithm": args.algorithm,
        "sample_orders": args.sample,
        "n_prior_orders": int(len(prior_orders)),
        "n_transactions": int(len(order_ids)),
        "top_n_selected_on": "all prior orders",
        "products_top_counts_on": "mined orders (n_transactions)",
        "top_n": args.top_n,
        "min_support": args.min_support,
        "min_confidence": args.min_confidence,
        "max_len": args.max_len,
        "seed": SEED,
        "mlxtend_version": version("mlxtend"),
        "prior_lines_in_scope": int(len(lines)),
        "lines_kept_after_top_n": int(matrix.nnz),
        "itemsets_by_size": {int(k): int(v) for k, v in sizes.items()},
        "n_rules": int(len(table)),
        "eval_baskets": {"validation": int(len(validation)), "test": int(len(test))},
        "timings_s": {k: round(v, 2) for k, v in timings.items()}
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(run_config, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()