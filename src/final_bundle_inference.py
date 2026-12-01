"""Frozen H2 inference for existing features or explicitly supplied prior order history."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from instacart_mining.features.h2_prefix import adjusted_prefix_views


def predict_features(bundle: Path, frame: pd.DataFrame) -> pd.DataFrame:
    """Validate raw H2, apply saved pipeline/model/PCA; never estimate parameters."""
    metadata = json.loads((bundle / "metadata.json").read_text())
    for name, expected in metadata["checksums"].items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen bundle checksum mismatch")
    saved = joblib.load(bundle / "model.joblib")
    features = metadata["features"]
    if (
        not set(features).issubset(frame)
        or not frame.index.is_unique
        or not np.isfinite(frame[features].to_numpy()).all()
    ):
        raise ValueError("Unique customer IDs and finite ordered H2 values required")
    if (frame[features] < 0).any().any():
        raise ValueError("Negative H2 value")
    for name in features:
        if name.endswith("concentration") or name in ("basket_jaccard_mean", "daytime_order_share"):
            if frame[name].gt(1).any():
                raise ValueError("Probability feature outside [0,1]")
    x = saved["pipeline"].transform(frame)
    labels = saved["model"].predict(x)
    posterior = saved["model"].predict_proba(x)
    pca = np.load(bundle / "visualization_pca.npz")
    coordinates = (x - pca["mean"]) @ pca["components"][:2].T
    result = frame[features].copy()
    result["cluster_id"] = labels
    result["segment"] = pd.Series(labels, index=frame.index).map(
        {int(k): v for k, v in metadata["cluster_names"].items()}
    )
    for j in range(posterior.shape[1]):
        result[f"posterior_{j}"] = posterior[:, j]
    result["max_posterior"] = posterior.max(axis=1)
    result["normalized_entropy"] = -(posterior * np.log(np.maximum(posterior, 1e-300))).sum(
        1
    ) / np.log(2)
    result["pca_x"], result["pca_y"] = coordinates[:, 0], coordinates[:, 1]
    return result


def predict_history(bundle: Path, orders: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Extract all H2 using prior history; >=3 orders required, <5 flagged."""
    if items.duplicated(['order_id', 'product_id']).any():
        raise ValueError('Duplicate product lines within order')
    counts = orders.groupby("user_id").size()
    if counts.lt(3).any():
        raise ValueError("H2 rarefaction requires at least 3 prior orders")
    features = adjusted_prefix_views(orders, items, minimum_history=3, windows=("full",))["full"]
    result = predict_features(bundle, features)
    result["n_orders"] = counts
    result["short_history_warning"] = counts.lt(5)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    frame = pd.read_parquet(a.features).set_index("user_id")
    predict_features(a.bundle, frame).reset_index().to_parquet(a.output, index=False)
