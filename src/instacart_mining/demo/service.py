"""Read-only demo services over the official frozen inference bundle."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from final_bundle_inference import predict_features, predict_history
from instacart_mining.features.customer_orders import validate_prior_orders
from instacart_mining.features.h2_prefix import adjusted_prefix_views

ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / "artifacts/single/final_stage_v1"
BUNDLE = FINAL / "inference_bundle"


def records(frame: pd.DataFrame) -> list[dict]:
    """Serialize NumPy scalars without leaking NaN into JSON."""
    return json.loads(frame.to_json(orient="records"))


class DemoService:
    """Keep validation-only map coordinates immutable while serving live inference."""

    def __init__(self) -> None:
        self.metadata = json.loads((BUNDLE / "metadata.json").read_text())
        self.features = self.metadata["features"]
        self.validation = pd.read_parquet(
            ROOT / "artifacts/single/plan03a/bound/validation.parquet"
        ).set_index("user_id")
        published = pd.read_parquet(FINAL / "demo_visualization_validation_sample.parquet")
        sample = self.validation.loc[published.customer_id]
        computed = predict_features(BUNDLE, sample)
        np.testing.assert_array_equal(computed.cluster_id, published.cluster_id)
        np.testing.assert_allclose(
            computed[["pca_x", "pca_y"]], published[["pca_x", "pca_y"]], rtol=0, atol=1e-12
        )
        computed["n_orders"] = sample.n_orders
        self.map_points = records(computed.rename_axis("customer_id").reset_index())
        profiles = pd.read_csv(
            ROOT
            / "artifacts/single/plan05/h2_business_validation_v2/validation_final"
            / "customer_profiles.csv"
        )
        self.profiles = profiles.loc[
            profiles.model_id.eq(self.metadata["model_id"]) & profiles.feature.isin(self.features)
        ]
        self.history_dir = ROOT / "artifacts/single/plan04a/history"

    def map_data(self) -> dict:
        """Return fixed validation sample and published segment comparisons."""
        return dict(
            explained_variance=np.load(BUNDLE / "visualization_pca.npz")[
                "explained_variance_ratio"
            ][:2].tolist(),
            points=self.map_points,
            features=self.features,
            names=self.metadata["cluster_names"],
            profiles=records(self.profiles),
            population=dict(
                train=144346, validation=30931, test=30932, sample=len(self.map_points)
            ),
            sample_note="Mẫu validation phân tầng: 1.000 khách mỗi cụm; không đại diện tỷ trọng.",
            projection="PCA fit trên train; GMM predict trong H2 9 chiều.",
        )

    @lru_cache(maxsize=128)
    def customer(self, customer_id: int) -> dict:
        """Infer an authorized validation user; never query research test."""
        if customer_id not in self.validation.index:
            raise ValueError("Không có ID trong validation. Demo không tra cứu research test.")
        frame = self.validation.loc[[customer_id]]
        point = records(predict_features(BUNDLE, frame).rename_axis("customer_id").reset_index())[0]
        point["n_orders"] = int(frame.n_orders.iloc[0])
        trajectory = []
        if point["n_orders"] >= 20:
            for window in ("5", "10", "20", "full"):
                f = pd.read_parquet(
                    self.history_dir / f"h2_prefix_{window}.parquet",
                    filters=[("user_id", "=", customer_id)],
                ).set_index("user_id")
                if f.empty:
                    raise ValueError("Thiếu history view đã xác minh")
                p = records(predict_features(BUNDLE, f))[0]
                trajectory.append(dict(p, window=window))
        return dict(point=point, trajectory=trajectory, source="validation")

    def infer(self, payload: dict) -> dict:
        """Validate raw prior history then extract H2 and run the frozen estimator."""
        history = payload.get("orders")
        if not isinstance(history, list) or not 3 <= len(history) <= 100:
            raise ValueError("Cần từ 3 đến 100 prior orders; không impute lịch sử thiếu.")
        orders, items = [], []
        for i, row in enumerate(history, 1):
            if not isinstance(row, dict):
                raise ValueError("Mỗi order phải là object JSON.")
            products = row.get("products")
            if (
                not isinstance(products, list)
                or not products
                or len(products) > 200
                or any(type(p) is not int or p <= 0 for p in products)
                or len(set(products)) != len(products)
            ):
                raise ValueError("products cần 1–200 product IDs nguyên dương, không trùng.")
            for key, limit in [("order_dow", 6), ("order_hour_of_day", 23)]:
                if type(row.get(key)) is not int or not 0 <= row[key] <= limit:
                    raise ValueError(f"{key} phải là số nguyên trong [0,{limit}].")
            gap = row.get("days_since_prior_order")
            if i == 1 and gap is not None:
                raise ValueError("Gap đơn đầu phải là null.")
            if i > 1 and (
                type(gap) not in (int, float) or not np.isfinite(gap) or not 0 <= gap <= 30
            ):
                raise ValueError("Gap các đơn sau phải hữu hạn trong [0,30].")
            if row.get("order_number", i) != i:
                raise ValueError("Order numbers phải liên tục từ 1.")
            if row.get("eval_set", "prior") != "prior":
                raise ValueError("Chỉ nhận prior orders.")
            orders.append(
                dict(
                    user_id=1,
                    order_id=i,
                    order_number=i,
                    eval_set="prior",
                    order_dow=row["order_dow"],
                    order_hour_of_day=row["order_hour_of_day"],
                    days_since_prior_order=gap,
                )
            )
            items.extend(dict(order_id=i, product_id=p) for p in products)
        o, p = pd.DataFrame(orders), pd.DataFrame(items)
        validate_prior_orders(o)
        result = predict_history(BUNDLE, o, p)
        point = records(result)[0]
        name = str(payload.get("customer_id", "Khách mới"))[:80]
        point["customer_id"] = name
        trajectory = []
        if len(history) >= 20:
            for w, f in adjusted_prefix_views(o, p).items():
                trajectory.append(dict(records(predict_features(BUNDLE, f))[0], window=w))
        return dict(point=point, trajectory=trajectory, source="new_history")

    @lru_cache(maxsize=1)
    def example(self) -> dict:
        """Use one real validation-only history as an editable inference example."""
        packaged = ROOT / "demo_example.json"
        if packaged.exists():
            return json.loads(packaged.read_text())
        uid = int(self.validation.loc[self.validation.n_orders.ge(20)].index[0])
        base = ROOT / "artifacts/single/plan05/h2_business_validation_v2/inputs/scoped_validation"
        orders = pd.read_parquet(base / "orders.parquet", filters=[("user_id", "=", uid)])
        orders = orders.loc[orders.eval_set.eq("prior")].sort_values("order_number")
        items = pd.read_parquet(
            base / "prior_items.parquet", filters=[("order_id", "in", orders.order_id.tolist())]
        )
        baskets = items.groupby("order_id").product_id.apply(list)
        rows = []
        for row in orders.itertuples():
            rows.append(
                dict(
                    order_number=int(row.order_number),
                    order_dow=int(row.order_dow),
                    order_hour_of_day=int(row.order_hour_of_day),
                    days_since_prior_order=(
                        None
                        if pd.isna(row.days_since_prior_order)
                        else float(row.days_since_prior_order)
                    ),
                    products=[int(p) for p in baskets.loc[row.order_id]],
                )
            )
        return dict(customer_id=f"Ví dụ validation {uid}", orders=rows)
