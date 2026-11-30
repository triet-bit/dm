"""Formula, cache, split and resume regression tests for exploratory Plan01B."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from instacart_mining.features.history_adjusted import (
    H1,
    H2,
    NEW,
    brute_force_distinct,
    diversity_features,
    expected_distinct,
    pairwise_concentration,
    timing_features,
    transform_adjusted,
)
from plan01b_io import make_schedule


@pytest.mark.parametrize(
    "baskets",
    [
        [{1}, {2}, {3}],
        [{1, 2}, {1, 2}, {1, 2}, {1, 2}],
        [{1}, {1, 2}, {3}, {2, 4}, {4, 5}],
    ],
)
def test_rarefaction_matches_enumeration(baskets):
    items = pd.DataFrame(
        [(o, p) for o, basket in enumerate(baskets) for p in basket],
        columns=["order_id", "product_id"],
    )
    orders = pd.DataFrame({"order_id": range(len(baskets)), "user_id": 1})
    actual = diversity_features(items, orders).loc[1]
    assert actual == pytest.approx(brute_force_distinct(items, list(range(len(baskets)))))
    assert 0 <= actual <= items.product_id.nunique()


def test_product_incidence_not_quantity_and_missing_orders():
    items = pd.DataFrame({"order_id": [0, 0, 0, 1, 2], "product_id": [1, 1, 2, 1, 3]})
    orders = pd.DataFrame({"order_id": [0, 1, 2], "user_id": 1})
    assert diversity_features(items, orders).loc[1] == pytest.approx(3)
    with pytest.raises(ValueError):
        diversity_features(items[items.order_id != 2], orders)


@pytest.mark.parametrize("counts,n", [([1], 2), ([4], 3), ([0.5], 3), ([np.nan], 4)])
def test_rarefaction_rejects_undefined_input(counts, n):
    with pytest.raises(ValueError):
        expected_distinct(np.array(counts), n)


def test_pairwise_matches_order_pairs_and_differs_from_max_share():
    categories = [1, 1, 2, 3, 3]
    brute = np.mean([a == b for a, b in combinations(categories, 2)])
    assert pairwise_concentration(np.array([2, 1, 2])) == pytest.approx(brute)
    assert pairwise_concentration(np.array([5])) == 1
    assert pairwise_concentration(np.ones(5)) == 0
    with pytest.raises(ValueError):
        pairwise_concentration(np.array([1]))


def test_timing_preserves_customer_and_checks_duplicates():
    orders = pd.DataFrame(
        {
            "order_id": range(5),
            "user_id": [2] * 3 + [1] * 2,
            "order_hour_of_day": [8, 8, 9, 1, 2],
            "order_dow": [1] * 5,
        }
    )
    out = timing_features(orders)
    assert out.loc[2, NEW[1]] == pytest.approx(1 / 3)
    assert out.loc[1, NEW[1]] == 0
    assert out[NEW[2]].eq(1).all()
    with pytest.raises(ValueError):
        timing_features(pd.concat([orders, orders.iloc[:1]]))


def test_fixed_transform_does_not_change_other_features():
    frame = pd.DataFrame({f: [1.0, 5.0] for f in H2})
    result = transform_adjusted(frame, H2)
    for i, feature in enumerate(H2):
        expected = (
            np.log1p(frame[feature])
            if feature in ("mean_basket", "basket_iqr", NEW[0])
            else frame[feature]
        )
        np.testing.assert_array_equal(result[:, i], expected)


def test_schedule_exact_count_and_reuse_rejects_wrong_seed_or_weights():
    params = dict(init="k-means++", algorithm="lloyd", n_init=10, max_iter=300, tol=0.0001)
    spec = {
        "features": list(H1),
        "algorithm": "KMeans",
        "k": 2,
        "seed": 42,
        "alpha": 0,
        "weights": dict.fromkeys(H1, 1),
        "model_params": params,
    }
    rows = make_schedule([spec])
    assert len(rows) == 14
    assert sum(row["reuse_candidate"] is not None for row in rows) == 1
    assert all(row["reuse_candidate"] is None for row in make_schedule([{**spec, "seed": 43}]))


def test_fixture_runner_scores_and_resumes_without_fit(tmp_path, monkeypatch):
    import joblib
    from sklearn.cluster import KMeans

    import run_plan01b as runner
    from plan01b_io import BASE, OUT, finish, read
    from style_experiment_io import save_json

    destination = tmp_path / OUT
    feature_dir = destination / "features"
    feature_dir.mkdir(parents=True)
    save_json(destination / "experiment_manifest.json", {"fixture": True})
    save_json(feature_dir / "manifest.json", {"status": "complete", "outputs": {}})
    source = tmp_path / BASE / "tier2/prepared/inner"
    source.mkdir(parents=True)
    for role, members in [
        ("fit", range(1, 7)),
        ("evaluation", range(7, 13)),
        ("sample", range(7, 13)),
    ]:
        pd.DataFrame({"user_id": list(members)}).to_csv(source / f"{role}_ids.csv", index=False)
    rng = np.random.default_rng(42)
    np.save(source / "sample.npy", rng.normal(size=(6, 12)))
    finish(source, {})
    frame = pd.DataFrame({f: rng.uniform(0, 3, 12) for f in H2}, index=range(1, 13))
    frame["n_orders"] = [3, 4, 5, 6, 7, 8] * 2
    monkeypatch.setattr(runner, "baseline_rows", lambda *args: [])
    spec = {
        "representation": "H2",
        "features": list(H2),
        "k": 2,
        "seed": 42,
        "scope": "inner",
        "weighting": "W0",
        "reuse_candidate": None,
    }
    with runner.Budget(destination, 120) as guard:
        runner.run_fits(tmp_path, [spec], frame, guard)
    saved = destination / "runs/inner_H2_k2_seed42"
    metrics = read(saved / "metrics.json")
    assert set(["silhouette_native", "silhouette_R0", "silhouette_R1"]) <= set(metrics)
    assert sum(metrics["cluster_counts"]) == 6
    matrices = runner.prepare(tmp_path, "inner", "H2", frame)
    np.testing.assert_array_equal(
        joblib.load(saved / "model.joblib").predict(matrices[1]), np.load(saved / "labels.npy")
    )
    monkeypatch.setattr(KMeans, "fit", lambda *a, **kw: pytest.fail("Resume attempted a fit"))
    with runner.Budget(destination, 120) as guard:
        runner.run_fits(tmp_path, [spec], frame, guard)
    (saved / "labels.npy").write_bytes(b"corruption")
    with pytest.raises(ValueError, match="Corrupt"):
        with runner.Budget(destination, 120) as guard:
            runner.run_fits(tmp_path, [spec], frame, guard)


def test_feature_cache_fixture_one_scan_and_prefixes(tmp_path):
    from plan01b_io import BASE, OUT, build_features, read

    artifacts = tmp_path / "artifacts"
    (tmp_path / "data").mkdir()
    (tmp_path / BASE / "pilot").mkdir(parents=True)
    pd.DataFrame({"user_id": [1, 2, 3], "split": ["train", "validation", "test"]}).to_csv(
        artifacts / "customer_split.csv", index=False
    )
    pd.DataFrame({"user_id": [1, 2, 3], "n_orders": [20, 3, 3]}).to_csv(
        artifacts / "customer_style_features.csv", index=False
    )
    prefix = pd.DataFrame({"user_id": [1] * 3, "prefix_orders": [5, 10, 20]})
    prefix.to_parquet(tmp_path / BASE / "pilot/truncated_history_features.parquet")
    orders, items = [], []
    for user, n in [(1, 20), (2, 3), (3, 3)]:
        for sequence in range(1, n + 1):
            order = user * 100 + sequence
            orders.append((order, user, sequence, sequence % 24, sequence % 7))
            items.extend([(order, 1), (order, sequence + 1)])
    pd.DataFrame(
        orders, columns=["order_id", "user_id", "order_number", "order_hour_of_day", "order_dow"]
    ).to_csv(artifacts / "customer_prior_order_features.csv", index=False)
    pd.DataFrame(items, columns=["order_id", "product_id"]).to_csv(
        tmp_path / "data/order_products__prior.csv", index=False
    )
    build_features(tmp_path, {"sources": {}})
    destination = tmp_path / OUT / "features"
    frame = pd.read_parquet(destination / "customer_features.parquet")
    assert set(frame.index) == {1, 2}
    assert frame.loc[1, NEW[0]] == pytest.approx(4)  # common product + three unique
    prefixes = pd.read_parquet(destination / "truncated_history_features.parquet")
    assert prefixes[NEW[0]].to_numpy() == pytest.approx([4, 4, 4])
    assert read(destination / "brute_force_checks.json")["checks"][0]["user_id"] == 2
    assert build_features(tmp_path, {"sources": {}})["status"] == "complete"


def test_h1_reuse_replays_exact_labels_without_fit(tmp_path, monkeypatch):
    import joblib
    from sklearn.cluster import KMeans

    import run_plan01b as runner
    from plan01b_io import BASE, OUT, finish, read
    from style_experiment_io import save_json

    destination = tmp_path / OUT
    destination.mkdir(parents=True)
    save_json(destination / "experiment_manifest.json", {"fixture": "reuse"})
    source = tmp_path / BASE / "tier2/prepared/inner"
    source.mkdir(parents=True)
    rng = np.random.default_rng(42)
    full = rng.normal(size=(12, 12))
    np.save(source / "sample.npy", full[6:])
    finish(source, {})
    matrices = (full[:6, :6], full[6:, :6], full[6:, :6])
    model = KMeans(n_clusters=2, random_state=42, **runner.PARAMS).fit(matrices[0])
    old_folder = tmp_path / "old_checkpoint"
    old_folder.mkdir()
    joblib.dump(model, old_folder / "model.joblib")
    labels = model.predict(matrices[1])
    before = (old_folder / "model.joblib").read_bytes()
    monkeypatch.setattr(runner, "prepare", lambda *args: matrices)
    monkeypatch.setattr(runner.legacy, "collect_run", lambda *a: ({}, labels, old_folder))
    monkeypatch.setattr(KMeans, "fit", lambda *a, **kw: pytest.fail("H1 must reuse"))
    spec = {
        "representation": "H1",
        "features": list(H1),
        "k": 2,
        "seed": 42,
        "scope": "inner",
        "weighting": "W0",
        "reuse_candidate": {"fixture": True},
    }
    with runner.Budget(destination, 120) as guard:
        runner.run_fits(tmp_path, [spec], pd.DataFrame(), guard)
    assert read(destination / "reuse_H1_k2.json")["new_fits"] == 0
    assert (old_folder / "model.joblib").read_bytes() == before
    assert not (destination / "runs").exists()
