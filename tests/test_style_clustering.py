"""Verify cached-input experiment semantics on independent small fixtures."""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.style_clustering import (
    additional_runs,
    grid_runs,
    score_partition,
    select_finalists,
)
from instacart_mining.features.customer import CLUSTERING_CANDIDATES
from instacart_mining.models.style_preprocessing import VARIANTS, prepare_style_matrix


def style_fixture():
    rng = np.random.RandomState(42)
    x = pd.DataFrame(
        rng.uniform(0.1, 2, (60, 12)),
        columns=CLUSTERING_CANDIDATES,
        index=pd.Index(range(100, 160), name="user_id"),
    )
    x["basket_size_trend"] -= 1
    x["n_orders"] = np.arange(3, 63)
    x["split"] = ["train"] * 40 + ["validation"] * 15 + ["test"] * 5
    return x


def test_preprocessing_fits_only_train_and_variants_are_exact_subsets():
    x = style_fixture()
    scaled, scaler = prepare_style_matrix(x)
    changed = x.copy()
    changed.loc[changed.split.ne("train"), "mean_basket"] *= 100
    _, other = prepare_style_matrix(changed)
    np.testing.assert_array_equal(scaler.mean_, other.mean_)
    np.testing.assert_allclose(scaled.loc[x.split.eq("train")].mean(), 0, atol=1e-14)
    np.testing.assert_allclose(scaled.loc[x.split.eq("train")].std(ddof=0), 1, atol=1e-14)
    expected = np.log1p(x.loc[x.split.eq("train"), "basket_iqr"]).mean()
    assert scaler.mean_[list(CLUSTERING_CANDIDATES).index("basket_iqr")] == pytest.approx(expected)
    assert [len(v) for v in VARIANTS.values()] == [12, 11, 10]
    assert "daytime_order_share" in VARIANTS["no_concentration"]
    assert "hour_concentration" not in VARIANTS["no_concentration"]
    assert "distinct_products" in VARIANTS["no_concentration"]
    assert "order_hour_share_00" not in scaled


def test_schedule_has_exactly_37_unique_fits_and_frozen_ablation_parameters():
    grid = grid_runs()
    assert len(grid) == 21
    rows = [{**r, "silhouette": 0.2, "converged": True, "status": "complete"} for r in grid]
    rows[3]["silhouette"] = 0.4
    rows[-1]["silhouette"] = 0.5
    chosen = select_finalists(rows)
    rest = additional_runs(chosen)
    assert len(rest) == 16
    assert len({r["id"] for r in grid + rest}) == 37
    for r in rest:
        parent = chosen[r["algorithm"]]
        assert (r["k"], r["covariance_type"]) == (parent["k"], parent["covariance_type"])
    rows[-1]["converged"] = False
    assert select_finalists(rows)["GMM"]["id"] != rows[-1]["id"]


def test_reference_metrics_use_given_distances_and_history_labels_are_nominal():
    from sklearn.metrics import pairwise_distances, silhouette_samples

    x = np.array([[0.0], [0.1], [9.0], [9.2]])
    y = np.array([0, 0, 1, 1])
    d = pairwise_distances(x)
    metric, scores = score_partition(d, y)
    np.testing.assert_allclose(scores, silhouette_samples(x, y))
    assert metric["silhouette"] == pytest.approx(scores.mean())
    metric, scores = score_partition(d, np.zeros(4))
    assert metric["silhouette"] is None
    assert np.isnan(scores).all()


def test_cached_preprocessing_round_trips_and_rejects_corruption(tmp_path):
    import json
    from hashlib import file_digest

    from prepare_style_clustering import prepare_cache

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    table = style_fixture()
    table.to_csv(artifacts / "customer_style_features.csv")
    table[["split"]].to_csv(artifacts / "customer_split.csv")
    with (artifacts / "customer_style_features.csv").open("rb") as h:
        checksum = file_digest(h, "sha256").hexdigest()
    (artifacts / "customer_style_features_manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "customers": len(table),
                "outputs": {"customer_style_features.csv": checksum},
                "signature": {"settings": {"recent_order_window": 5}},
            }
        )
    )
    result = prepare_cache(tmp_path, artifacts, sample_size=8)
    output = artifacts / "style_clustering/prepared"
    full = np.load(output / "full_train.npy")
    for variant, names in VARIANTS.items():
        positions = [VARIANTS["full"].index(n) for n in names]
        np.testing.assert_array_equal(np.load(output / f"{variant}_train.npy"), full[:, positions])
    assert result["split_rows"] == {"train": 40, "validation": 15, "test": 5}
    assert prepare_cache(tmp_path, artifacts, sample_size=8) == result
    (output / "full_train.npy").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="cache"):
        prepare_cache(tmp_path, artifacts, sample_size=8)


def test_real_fits_accept_only_cached_matrices_and_score_common_reference():
    from sklearn.metrics import pairwise_distances

    from instacart_mining.evaluation.style_clustering import fit_style_run, history_eta_squared

    table = style_fixture()
    scaled, _ = prepare_style_matrix(table)
    train = scaled.loc[table.split.eq("train")].to_numpy()
    val = scaled.loc[table.split.eq("validation")].to_numpy()
    positions = np.arange(8)
    references = {
        name: pairwise_distances(val[positions][:, [VARIANTS["full"].index(n) for n in names]])
        for name, names in VARIANTS.items()
    }
    settings = {
        "kmeans": {"n_init": 1, "algorithm": "lloyd", "init": "k-means++"},
        "gmm": {
            "n_init": 1,
            "init_params": "kmeans",
            "max_iter": 30,
            "tol": 0.001,
            "reg_covar": 1e-6,
        },
    }
    for spec in grid_runs((2,)):
        model, row, labels, posterior, scores = fit_style_run(
            spec,
            train,
            val,
            positions,
            references,
            val[positions],
            np.arange(1, 16),
            settings,
        )
        assert sum(row["validation_cluster_counts"]) == 15
        assert len(labels) == 15 and set(scores) == set(VARIANTS)
        metric, expected = score_partition(references["no_distinct"], labels[positions])
        assert row["silhouette_no_distinct"] == metric["silhouette"]
        np.testing.assert_array_equal(scores["no_distinct"], expected)
        assert model.n_features_in_ == 12
    y = np.array([0, 0, 1, 1])
    assert history_eta_squared(np.array([1, 2, 10, 20]), y) == pytest.approx(
        history_eta_squared(np.array([1, 2, 10, 20]), 100 - y)
    )


def test_checkpoint_reuses_model_without_refitting_and_rejects_corrupt_labels(tmp_path):
    from unittest.mock import patch

    from run_style_clustering import load_run_checkpoint, save_run_checkpoint

    directory = tmp_path / "run"
    directory.mkdir()
    signature = {"cache": "fixed", "seed": 42}
    labels = np.array([0, 1, 0])
    row = {"status": "complete", "id": "fixture", "silhouette": None}
    save_run_checkpoint(
        directory,
        signature,
        row,
        {"model": "fixture"},
        labels,
        {},
        {"full": np.array([np.nan, np.nan])},
    )
    with patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError("must not fit")):
        actual = load_run_checkpoint(directory, signature)
    assert actual == row
    (directory / "labels.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache"):
        load_run_checkpoint(directory, signature)
