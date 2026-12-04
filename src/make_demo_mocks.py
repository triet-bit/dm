"""Generate docs/demo/mau mock histories (seed 42) and print frozen-model predictions."""

import json
import random
from pathlib import Path

import pandas as pd

from instacart_mining.demo.service import DemoService

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/demo/mau"
products = pd.read_csv(ROOT / "data/products.csv", usecols=["product_id", "department_id"])
rng = random.Random(42)
produce = products.loc[products.department_id.isin([4, 16, 3, 7, 19, 1])].product_id.tolist()
big_pool = rng.sample(produce, 120)
MILK_SODA_BANANA = [27845, 196, 24852]  # Organic Whole Milk, Soda, Banana


def history(name, n, gaps, dows, hours, baskets):
    orders = []
    for i in range(n):
        orders.append(
            dict(
                order_number=i + 1,
                order_dow=dows(i),
                order_hour_of_day=hours(i),
                days_since_prior_order=None if i == 0 else gaps(i),
                products=baskets(i),
            )
        )
    return {"customer_id": name, "orders": orders}


mocks = {
    "khach_da_dang_cuoi_tuan.json": history(
        "Gia đình đi chợ cuối tuần",
        12,
        lambda i: rng.choice([6, 7, 7, 8]),
        lambda i: rng.choice([0, 6]),
        lambda i: rng.choice([10, 11]),
        lambda i: rng.sample(big_pool, rng.randint(12, 18)),
    ),
    "khach_thoi_quen_sua_chuoi.json": history(
        "Khách mua sữa và chuối định kỳ",
        10,
        lambda i: rng.choice([14, 15]),
        lambda i: 1,
        lambda i: 18,
        lambda i: MILK_SODA_BANANA[: rng.choice([2, 3])],
    ),
    "khach_loi_chi_2_don.json": history(
        "Khách mới chỉ có 2 đơn (lỗi mẫu)",
        2,
        lambda i: 7,
        lambda i: 2,
        lambda i: 9,
        lambda i: [24852, 13176],
    ),
}
r2 = random.Random(42)
mid = r2.sample(products.loc[products.department_id.isin([4, 16])].product_id.tolist(), 20)
mocks["khach_lung_chung.json"] = {
    "customer_id": "Khách lưng chừng",
    "orders": [
        dict(
            order_number=i + 1,
            order_dow=r2.choice([1, 3, 5]),
            order_hour_of_day=r2.choice([9, 14, 19]),
            days_since_prior_order=None if i == 0 else r2.choice([6, 9, 12, 16]),
            products=r2.sample(mid, r2.randint(3, 7)),
        )
        for i in range(15)
    ],
}
s = DemoService()
for fname, payload in mocks.items():
    (OUT / fname).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    try:
        p = s.infer(payload)["point"]
        print(
            fname,
            p["segment"] if "segment" in p else p["cluster_id"],
            round(p["max_posterior"], 3),
            {x: round(p[x], 3) for x in s.features},
        )
    except ValueError as e:
        print(fname, "ERROR", e)
