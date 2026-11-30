"""Synthetic temporal joins and paired uncertainty for Plan 05."""
import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.plan05_outcomes import (
    build_future_outcomes,
    summarize_future,
)


def fixture_tables():
    orders = pd.DataFrame([
        (1, 10, 'prior', 1, np.nan, 0, 10),
        (1, 11, 'train', 2, 0, 1, 12),
        (2, 20, 'prior', 1, np.nan, 0, 10),
        (2, 21, 'train', 2, 30, 2, 13),
        (3, 30, 'prior', 1, np.nan, 0, 10),
        (3, 31, 'test', 2, 3, 3, 14),
        (4, 40, 'prior', 1, np.nan, 0, 10),
        (4, 41, 'train', 2, 7, 4, 15),
    ], columns=['user_id', 'order_id', 'eval_set', 'order_number',
                'days_since_prior_order', 'order_dow', 'order_hour_of_day'])
    prior = pd.DataFrame([(10, 100), (20, 101), (30, 100), (40, 101)],
                         columns=['order_id', 'product_id'])
    final = pd.DataFrame([(11, 100, 1), (11, 101, 0), (21, 102, 0)],
                         columns=['order_id', 'product_id', 'reordered'])
    products = pd.DataFrame([(100, 1, 1), (101, 2, 1), (102, 3, 2)],
                            columns=['product_id', 'aisle_id', 'department_id'])
    return orders, prior, final, products


def test_observed_cohort_temporal_join_and_denominators():
    outcomes, audit = build_future_outcomes([1, 2, 3, 4], *fixture_tables())
    assert outcomes.index.tolist() == [1, 2]
    assert outcomes.loc[1, 'next_basket_size'] == 2
    assert outcomes.loc[1, 'next_reorder_rate'] == .5
    assert outcomes.loc[1, 'next_new_product_count'] == 1
    assert outcomes.loc[1, 'next_gap'] == 0
    assert outcomes.loc[2, 'next_gap'] == 30
    assert outcomes.loc[1, 'next_department_share_1'] == 1
    assert outcomes.loc[2, 'next_department_share_1'] == 0
    assert audit['eligible_count'] == 2
    assert audit['unobserved_final_count'] == 1
    assert audit['missing_basket_count'] == 1
    assert len(audit['cohort_hash']) == 64


@pytest.mark.parametrize('fault', ['extra_user', 'duplicate_item', 'reordered',
                                  'chronology', 'product', 'test_basket'])
def test_invalid_sources_fail_closed(fault):
    orders, prior, final, products = fixture_tables()
    if fault == 'extra_user':
        users = [1, 2, 3]
    else:
        users = [1, 2, 3, 4]
    if fault == 'duplicate_item':
        final = pd.concat([final, final.iloc[:1]])
    if fault == 'reordered':
        final.loc[0, 'reordered'] = 0
    if fault == 'chronology':
        orders.loc[1, 'order_number'] = 1
    if fault == 'product':
        products = products.iloc[:2]
    if fault == 'test_basket':
        final.loc[0, 'order_id'] = 31
    with pytest.raises(ValueError):
        build_future_outcomes(users, orders, prior, final, products)


def test_bootstrap_fixed_model_reproducible_and_missing_not_zero():
    outcomes, _ = build_future_outcomes([1, 2, 3, 4], *fixture_tables())
    labels = pd.Series([0, 1, 0, 1], index=[1, 2, 3, 4])
    history = pd.Series([4, 12, 7, 25], index=labels.index)
    result = summarize_future(outcomes, labels, history, bootstrap=30)
    again = summarize_future(outcomes, labels, history, bootstrap=30)
    pd.testing.assert_frame_equal(result['metrics'], again['metrics'])
    counts = result['eligibility'].set_index('cluster')
    assert counts.loc[0, 'eligible_n'] == 1
    assert counts.loc[0, 'total_n'] == 2
    rows = result['by_cluster']
    row = rows[(rows.cluster == 0) & (rows.outcome == 'next_basket_size')].iloc[0]
    assert row['mean'] == 2
    assert row['n'] == 1
    assert row['difference_vs_cohort'] == .5
    assert row['ci_low'] == 0
    assert row['ci_high'] == .5
    conditional = result['conditional']
    assert {'ci_low', 'ci_high', 'bootstrap_valid'}.issubset(conditional.columns)
    pairs = result['pairwise']
    assert 'history_cohort' in pairs.columns
    assert 'ci_low' in pairs.columns and 'ci_high' in pairs.columns
    assert 0 < pairs['bootstrap_valid'].max() <= 30
    assert set(result['conditional']['history_cohort']) >= {'3–5', '6–10', '11–20',
                                                           '21–50', '51–99', 'outside'}


def test_alignment_and_nonfinite_outcomes_rejected():
    outcomes, _ = build_future_outcomes([1, 2, 3, 4], *fixture_tables())
    labels = pd.Series([0, 1], index=[1, 4])
    with pytest.raises(ValueError):
        summarize_future(outcomes, labels, labels)


def test_all_final_baskets_unavailable_returns_empty_cohort():
    orders, prior, final, products = fixture_tables()
    outcomes, audit = build_future_outcomes([1, 2, 3, 4], orders, prior, final.iloc[:0], products)
    assert outcomes.empty
    assert audit['missing_basket_count'] == 3
    labels = pd.Series([0, 1, 0, 1], index=[1, 2, 3, 4])
    result = summarize_future(outcomes, labels, labels + 4, bootstrap=2)
    assert result['eligibility'].eligible_n.sum() == 0
    assert result['metrics'].value.isna().all()


def test_order_row_order_does_not_change_join():
    orders, prior, final, products = fixture_tables()
    expected, _ = build_future_outcomes([1, 2, 3, 4], orders, prior, final, products)
    actual, _ = build_future_outcomes([1, 2, 3, 4], orders.iloc[::-1], prior, final, products)
    pd.testing.assert_frame_equal(actual, expected)


def test_constant_eta_is_undefined_and_pooled_category_share_uses_item_denominator():
    outcomes, _ = build_future_outcomes([1, 2, 3, 4], *fixture_tables())
    outcomes['next_gap'] = 4
    labels = pd.Series([0, 0, 1, 1], index=[1, 2, 3, 4])
    result = summarize_future(outcomes, labels, labels + 4, bootstrap=2)
    eta = result['metrics'].query("outcome == 'next_gap' and statistic == 'eta_squared'")
    assert eta.value.isna().all()
    rows = result['by_cluster']
    row = rows[(rows.cluster == 'all') &
               (rows.outcome == 'next_department_share_1')].iloc[0]
    assert row['mean'] == .5
    assert row['pooled_share'] == 2/3
    assert row['pooled_item_lines'] == 3
    assert row['pooled_denominator'] == 'final basket item lines'
