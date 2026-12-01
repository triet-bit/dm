"""Correctness checks for the isolated Full12 weighting pilot components."""

import numpy as np
import pandas as pd
import pytest

from full12_weighting_io import stream_prefix_distinct
from full12_weighting_manifest import (
    canonical_tier1_runs,
    pilot_run_ids,
    tier2_budget_template,
)
from instacart_mining.weighting.feature_spaces import (
    FEATURE_GROUPS,
    FEATURES,
    apply_group_weights,
    fit_inner_scaler,
    group_weights,
)
from instacart_mining.weighting.truncated_history import (
    aggregate_prefix_orders,
    create_inner_split,
    create_scoring_sample,
    slow_prefix_row,
)


def _orders_fixture() -> pd.DataFrame:
    rows = []
    for user_id, offset in ((101, 0), (202, 2)):
        for order_number in range(1, 21):
            basket_size = 2 + (order_number + offset) % 5
            rows.append(
                {
                    "order_id": user_id * 100 + order_number,
                    "user_id": user_id,
                    "order_number": order_number,
                    "order_dow": (order_number + offset) % 7,
                    "order_hour_of_day": (order_number * 3 + offset) % 24,
                    "days_since_prior_order": np.float32(
                        np.nan if order_number == 1 else (order_number - 1) % 31
                    ),
                    "basket_size": basket_size,
                    "reordered_items": (order_number + offset) % (basket_size + 1),
                    "previous_overlap": (
                        0
                        if order_number == 1
                        else min(
                            1,
                            basket_size,
                            2 + (order_number - 1 + offset) % 5,
                        )
                    ),
                }
            )
    return pd.DataFrame(rows)


def _feature_fixture() -> pd.DataFrame:
    rng = np.random.RandomState(15)
    values = pd.DataFrame(rng.uniform(0.1, 20, size=(50, len(FEATURES))), columns=FEATURES)
    values["basket_size_trend"] -= 10
    values.index = pd.Index(np.arange(1000, 1050), name="user_id")
    return values


def test_inner_split_is_sorted_id_seeded_partition_and_sample_is_fixed():
    ids = pd.Index([8, 4, 9, 2, 1, 7, 3, 6, 5, 10], name="user_id")
    fit, screen = create_inner_split(ids, seed=42)
    fit_again, screen_again = create_inner_split(ids[::-1], seed=42)
    assert fit.equals(fit_again)
    assert screen.equals(screen_again)
    assert len(fit) == 8 and len(screen) == 2
    assert not len(fit.intersection(screen))
    sample = create_scoring_sample(screen, seed=42, size=2)
    assert sample.equals(create_scoring_sample(screen, seed=42, size=2))


def test_inner_scaler_ignores_screen_rows_and_e3_uses_signed_log_trend():
    table = _feature_fixture()
    fit_ids = table.index[:30]
    scaled, scaler = fit_inner_scaler(table, fit_ids)
    changed = table.copy()
    changed.loc[table.index[30:], "mean_basket"] *= 50
    changed.loc[table.index[30:], "basket_size_trend"] *= -20
    _, changed_scaler = fit_inner_scaler(changed, fit_ids)
    np.testing.assert_array_equal(scaler.mean_, changed_scaler.mean_)
    np.testing.assert_array_equal(scaler.scale_, changed_scaler.scale_)
    assert scaled.loc[fit_ids, "mean_gap"].mean() == pytest.approx(0, abs=1e-14)


def test_w0_is_identity_and_w4_has_unit_squared_weight_per_active_group():
    table = _feature_fixture()
    selected = FEATURES
    scaled, _ = fit_inner_scaler(table, table.index[:30])
    w0, weights0 = apply_group_weights(scaled, selected, alpha=0, policy="rebalanced")
    pd.testing.assert_frame_equal(w0, scaled.loc[:, selected])
    assert all(value == 1 for value in weights0.values())

    w4_weights = group_weights(selected, alpha=1, policy="rebalanced")
    for names in FEATURE_GROUPS.values():
        assert sum(w4_weights[name] ** 2 for name in names) == pytest.approx(1)
    assert w4_weights["mean_gap"] == pytest.approx(1 / np.sqrt(2))
    assert w4_weights["mean_basket"] == pytest.approx(1 / np.sqrt(3))


def test_frozen_and_rebalanced_weights_are_distinct_after_feature_removal():
    selected = [name for name in FEATURES if name != "basket_iqr"]
    frozen = group_weights(selected, alpha=1, policy="frozen_full12")
    rebalanced = group_weights(selected, alpha=1, policy="rebalanced")
    assert frozen["mean_basket"] == pytest.approx(1 / np.sqrt(3))
    assert rebalanced["mean_basket"] == pytest.approx(1 / np.sqrt(2))


def test_prefix_aggregates_match_independent_scalar_and_recent_eligibility():
    orders = _orders_fixture()
    for prefix, expected_recent in ((5, 4), (10, 5), (20, 5)):
        actual = aggregate_prefix_orders(orders, prefix)
        assert actual["n_recent_orders"].eq(expected_recent).all()
        assert actual["n_gap_observations"].eq(prefix - 1).all()
        for user_id, group in orders.groupby("user_id"):
            expected = slow_prefix_row(
                group, prefix, distinct_count={5: 3, 10: 6, 20: 9}[prefix]
            )
            row = actual.loc[user_id].copy()
            row["distinct_products"] = expected["distinct_products"]
            for name, value in expected.items():
                assert row[name] == pytest.approx(value, abs=1e-12)


def test_prefix_aggregation_rejects_incomplete_history_without_imputation():
    orders = _orders_fixture().loc[lambda frame: frame["order_number"].ne(3)]
    with pytest.raises(ValueError, match="exactly 5"):
        aggregate_prefix_orders(orders, 5)


def test_distinct_reducer_finds_cross_chunk_first_occurrences(tmp_path):
    orders = pd.DataFrame(
        {
            "order_id": [10, 11, 12, 20, 21, 22],
            "user_id": [101, 101, 101, 202, 202, 202],
            "order_number": [1, 2, 3, 1, 2, 3],
        }
    ).set_index("order_id")
    items = pd.DataFrame(
        {
            "order_id": [10, 10, 11, 11, 12, 20, 21, 21, 22],
            "product_id": [1, 2, 1, 3, 4, 5, 5, 6, 7],
        }
    )
    items_path = tmp_path / "prior_items.csv"
    items.to_csv(items_path, index=False)
    counts, stats = stream_prefix_distinct(
        items_path,
        orders,
        pd.Index([101, 202], name="user_id"),
        tmp_path / "work",
        chunksize=2,
        partitions=2,
    )
    assert counts.loc[101].tolist() == [4, 4, 4]
    assert counts.loc[202].tolist() == [3, 3, 3]
    assert stats["chunks_seen"] == 5
    assert stats["matched_prefix20_item_rows"] == len(items)


def test_canonical_tier1_matrix_deduplicates_logo_g3_and_leaves_tier2_pending():
    config = {
        "clustering": {
            "kmeans": {"n_init": 10},
            "gmm": {
                "n_init": 5,
                "max_iter": 300,
                "tol": 0.001,
                "reg_covar": 1e-6,
            },
        }
    }
    runs, dedup = canonical_tier1_runs("scaler", "fit", "screen", "sample", {}, config)
    assert len(runs) == 760
    assert dedup["candidate_schedule_entries_before_dedup"] == 768
    assert dedup["duplicate_candidate_entries_removed"] == 8
    assert len(pilot_run_ids(runs)) == 10
    tier2 = tier2_budget_template()
    assert tier2["tier2_fit_upper_bound"] == 345
    assert tier2["exact_canonical_tier2_run_keys"] == 0
    assert tier2["status"] == "pending_configuration"
