"""Exercise a real chunked export on local CSV fixtures."""

import json

import pandas as pd
import pytest

from instacart_mining.features.customer import BASELINE, CLUSTERING_CANDIDATES, PROFILING_ONLY
from instacart_mining.features.customer_scaling import scale_customer_features
from test_customer_style_features import history


def make_project(root):
    """Write a small project with an independent baseline reference."""
    from export_customer_style_features import run_export

    orders, items = history()
    (root / "data").mkdir()
    (root / "artifacts").mkdir()
    raw_orders = orders.drop(columns=["basket_size", "reordered_items"]).reset_index()
    raw_orders["eval_set"] = "prior"
    raw_orders.to_csv(root / "data/orders.csv", index=False)
    items.to_csv(root / "data/order_products__prior.csv", index=False)
    ids = pd.Index([101, 202], name="user_id")
    splits = pd.Series(["train", "validation"], index=ids, name="split")
    baseline = pd.DataFrame(
        {
            "mean_gap": [5, 30],
            "mean_basket": [5 / 3, 1],
            "distinct_products": [3, 1],
            "reorder_rate": [2 / 3, 1],
        },
        index=ids,
    )
    scaled = scale_customer_features(
        baseline[list(BASELINE)], ids[:1], ["mean_basket", "distinct_products"]
    )
    splits.to_frame().join(scaled).to_csv(
        root / "artifacts/customer_clustering_features_scaled.csv"
    )
    splits.to_csv(root / "artifacts/customer_split.csv")
    config = {
        "paths": {"data_dir": "data", "artifacts_dir": "artifacts"},
        "data": {"orders_file": "orders.csv", "prior_items_file": "order_products__prior.csv"},
        "clustering": {"log1p_features": ["mean_basket", "distinct_products"]},
        "customer_features": {
            "recent_order_window": 5,
            "quantile_interpolation": "linear",
            "item_chunksize": 1,
            "user_partitions": 3,
        },
    }
    return run_export, config


def test_export_is_chunk_invariant_separates_roles_and_validates_cache(tmp_path):
    run_export, config = make_project(tmp_path)
    manifest = run_export(tmp_path, config)
    assert manifest["customers"] == 2
    assert manifest["prior_item_rows"] == 8
    assert manifest["baseline_max_abs_error"] < 1e-12
    output = tmp_path / "artifacts/customer_style_features.csv"
    first = pd.read_csv(output)
    profiles = pd.read_csv(tmp_path / "artifacts/customer_style_profiles.csv")
    assert len(first.columns) == 18  # 2 IDs/split + 12 candidates + 4 context
    assert len(profiles.columns) == 33
    assert not any(c.startswith("order_hour_share") for c in first)
    assert run_export(tmp_path, config)["status"] == "complete"
    config["customer_features"]["item_chunksize"] = 4
    config["customer_features"]["user_partitions"] = 1
    with pytest.raises(ValueError, match="cache"):
        run_export(tmp_path, config)
    run_export(tmp_path, config, force=True)
    pd.testing.assert_frame_equal(first, pd.read_csv(output))
    output.write_text("corrupted")
    with pytest.raises(ValueError, match="cache"):
        run_export(tmp_path, config)
    schema = json.loads((tmp_path / "artifacts/customer_style_features_schema.json").read_text())
    assert len(schema["clustering_candidates"]) == 12
    assert len(schema["profiling_only"]) == 31


def test_export_rejects_duplicate_order_product_without_publishing(tmp_path):
    run_export, config = make_project(tmp_path)
    path = tmp_path / "data/order_products__prior.csv"
    items = pd.read_csv(path)
    pd.concat([items, items.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        run_export(tmp_path, config)
    assert not (tmp_path / "artifacts/customer_style_features_manifest.json").exists()


def test_export_preserves_float32_mean_gap_values_after_csv_round_trip(tmp_path):
    run_export, config = make_project(tmp_path)
    path = tmp_path / "data/orders.csv"
    orders = pd.read_csv(path)
    added = orders.iloc[2].copy()
    added[["order_id", "order_number", "days_since_prior_order"]] = [80, 4, 1]
    pd.concat([orders, added.to_frame().T]).to_csv(path, index=False)
    path = tmp_path / "data/order_products__prior.csv"
    items = pd.read_csv(path)
    pd.concat(
        [items, pd.DataFrame({"order_id": [80], "product_id": [1], "reordered": [1]})]
    ).to_csv(path, index=False)
    baseline = pd.DataFrame(
        {
            "mean_gap": [float(pd.Series([0, 10, 1], dtype="float32").mean()), 30.0],
            "mean_basket": [1.5, 1.0],
            "distinct_products": [3, 1],
            "reorder_rate": [0.75, 1.0],
        },
        index=pd.Index([101, 202], name="user_id"),
    )
    split = pd.read_csv(tmp_path / "artifacts/customer_split.csv", index_col="user_id")
    expected = scale_customer_features(
        baseline, baseline.index[:1], ["mean_basket", "distinct_products"]
    )
    split.join(expected).to_csv(tmp_path / "artifacts/customer_clustering_features_scaled.csv")
    run_export(tmp_path, config)
    stored = pd.read_csv(
        tmp_path / "artifacts/customer_style_features.csv",
        index_col="user_id",
        float_precision="round_trip",
    )
    actual = scale_customer_features(
        stored[list(BASELINE)], baseline.index[:1], ["mean_basket", "distinct_products"]
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_schema_describes_every_output_column_and_candidate_unit(tmp_path):
    run_export, config = make_project(tmp_path)
    run_export(tmp_path, config)
    schema = json.loads((tmp_path / "artifacts/customer_style_features_schema.json").read_text())
    assert set(schema["feature_specs"]) == set(CLUSTERING_CANDIDATES)
    for name in CLUSTERING_CANDIDATES:
        assert schema["feature_specs"][name]["unit"]
        assert schema["feature_specs"][name]["definition"]
    for name in ["user_id", "split", *PROFILING_ONLY]:
        assert schema["roles"][name]
        assert schema["dtypes"][name]


@pytest.mark.parametrize("change", [{"outputs": {}}, {"status": "incomplete"}])
def test_cache_rejects_incomplete_manifest_inventory_or_status(tmp_path, change):
    run_export, config = make_project(tmp_path)
    run_export(tmp_path, config)
    path = tmp_path / "artifacts/customer_style_features_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(change)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cache"):
        run_export(tmp_path, config)
