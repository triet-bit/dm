"""Check split reproducibility and guard against leakage into visualization inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from instacart_mining.evaluation.customer_split import split_customer_ids
from instacart_mining.visualization.customer_embeddings import prepare_training_sample
from visualize_customer_embeddings import _load_profiles


def test_customer_splits_are_disjoint_and_order_independent():
    ids = pd.Index(range(100, 121))
    splits = split_customer_ids(ids, seed=42)

    assert splits.index.is_unique
    assert splits.index.tolist() == ids.tolist()
    assert splits.value_counts().to_dict() == {"train": 14, "validation": 3, "test": 4}
    pd.testing.assert_series_equal(splits, split_customer_ids(ids[::-1], seed=42))


def test_embedding_sample_and_scaler_use_training_customers_only():
    features = pd.DataFrame({"gap": [1, 3, 4, 10, 24], "rate": [0.1, 0.3, 1, 0.2, 0.4]})
    splits = pd.Series(["train", "train", "validation", "test", "train"])

    raw, scaled = prepare_training_sample(features, splits, ["gap"], sample_size=2, seed=43)
    held_out_changed = features.copy()
    held_out_changed.loc[[2, 3]] = [1_000, 0.9]
    new_raw, new_scaled = prepare_training_sample(
        held_out_changed, splits, ["gap"], sample_size=2, seed=43
    )

    train = features.loc[[0, 1, 4]].astype(float)
    train["gap"] = np.log1p(train["gap"])
    expected = StandardScaler().fit(train).transform(train.loc[raw.index])
    assert raw.index.is_unique
    assert set(raw.index) <= {0, 1, 4}
    pd.testing.assert_frame_equal(raw, new_raw)
    np.testing.assert_allclose(scaled, expected)
    np.testing.assert_array_equal(scaled, new_scaled)


def test_feature_assembly_uses_only_prior_orders(tmp_path: Path):
    orders = tmp_path / "orders.csv"
    orders.write_text(
        "order_id,user_id,eval_set,order_number,days_since_prior_order\n"
        "1,100,prior,1,\n2,100,prior,2,7\n3,100,train,3,30\n4,100,test,4,1\n"
    )
    items = tmp_path / "order_products__prior.csv"
    history = "order_id,product_id,reordered\n1,10,0\n2,10,1\n2,11,0\n"
    items.write_text(history)

    profiles = _load_profiles(orders, items)

    assert profiles.index.tolist() == [100]
    assert profiles.loc[100].to_dict() == {
        "mean_gap": 7,
        "mean_basket": 1.5,
        "distinct_products": 2,
        "reorder_rate": 0.5,
    }

    items.write_text(history + "3,12,0\n")
    with pytest.raises(ValueError, match="outside the prior set"):
        _load_profiles(orders, items)
