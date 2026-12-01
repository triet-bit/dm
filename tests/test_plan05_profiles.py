"""Synthetic coverage of fit-free, user-aligned customer profiling."""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.plan05_profiles import profile_customers


def sample():
    raw = pd.DataFrame({
        'history': [3, 6, 3, 6, 101],
        'dynamic': [0., 2., 10., 12., np.nan],
        'hour_code_0': [.1, .2, .3, .4, .5],
        'department_7': [.2, .4, .6, .8, 1.],
    }, index=pd.Index([1, 2, 3, 4, 5], name='user_id'))
    labels = pd.Series([1, 0, 0, 1, 0], index=[4, 1, 2, 3, 5])
    return raw, labels


def test_profiles_align_by_user_and_keep_missing():
    raw, labels = sample()
    result = profile_customers(raw, labels, ['dynamic', 'history'], 'history',
                               ['hour_code_0'], ['department_7'], ['dynamic'])
    row = result['profiles'].query("cluster == 0 and feature == 'dynamic'").iloc[0]
    assert row.n == 3
    assert row.n_valid == 2
    assert row.n_missing == 1
    assert row['mean'] == 1
    assert row['median'] == 1
    assert row.q1 == .5
    assert row.q3 == 1.5
    assert row.lower_boundary_rate == .5
    assert row.feature_role == 'input'
    timing = result['profiles'].query("cluster == 0 and feature == 'hour_code_0'").iloc[0]
    assert timing['mean'] == pytest.approx(.8 / 3)
    assert timing.statistic_weighting == 'per_user'
    assert result['sizes'].n.sum() == len(raw)
    assert 'Cluster 0' in result['cards']
    assert 'VIP' not in result['cards']


def test_conditional_empty_cells_and_common_support():
    raw, labels = sample()
    result = profile_customers(raw, labels, ['dynamic'], 'history')
    conditional = result['conditional']
    assert len(conditional) == 12  # Six cohorts including outside, two clusters.
    outside = conditional.query("cluster == 0 and history_bin == 'outside'").iloc[0]
    assert outside.n == 1
    assert outside.n_missing == 1
    assert conditional.query("history_bin == '11–20'").n.eq(0).all()
    standardized = result['standardized'].set_index('cluster')
    assert standardized.loc[0, 'standardized_mean'] == 1
    assert standardized.loc[1, 'standardized_mean'] == 11
    assert standardized.common_support_bins.eq('3–5|6–10').all()
    assert standardized.common_support_user_share.eq(.8).all()
    assert result['effects'].eta_squared.iloc[0] == pytest.approx(100 / 104)


@pytest.mark.parametrize('failure', ['extra', 'missing', 'duplicate', 'null', 'infinite'])
def test_invalid_identity_or_values_fail(failure):
    raw, labels = sample()
    if failure == 'extra':
        labels.loc[9] = 0
    elif failure == 'missing':
        labels = labels.drop(1)
    elif failure == 'duplicate':
        labels.index = [4, 1, 2, 3, 3]
    elif failure == 'null':
        labels.iloc[0] = np.nan
    else:
        raw.loc[1, 'dynamic'] = np.inf
    with pytest.raises(ValueError):
        profile_customers(raw, labels, ['dynamic'], 'history')


def test_small_cluster_and_constant_effect_undefined():
    raw = pd.DataFrame({'history': [3] * 201, 'x': [1] * 201}, index=range(201))
    labels = pd.Series([0] * 200 + [1], index=raw.index)
    result = profile_customers(raw, labels, ['x'], 'history')
    assert result['sizes'].set_index('cluster').loc[1, 'small_cluster']
    assert np.isnan(result['effects'].eta_squared.iloc[0])


def test_no_common_support_is_undefined_and_missing_history_is_outside():
    raw = pd.DataFrame({'history': [3., np.nan, 10., 10.], 'x': [1., 2., 3., 4.]},
                       index=[1, 2, 3, 4])
    labels = pd.Series([0, 0, 1, 1], index=raw.index)
    result = profile_customers(raw, labels, ['x'], 'history')
    assert result['standardized'].standardized_mean.isna().all()
    assert result['standardized'].common_support_user_share.eq(0).all()
    assert result['conditional'].query("history_bin == 'outside'").n.sum() == 1


def test_share_range_and_duplicate_feature_definitions_rejected():
    raw, labels = sample()
    raw.loc[1, 'hour_code_0'] = 2
    with pytest.raises(ValueError, match='share'):
        profile_customers(raw, labels, ['dynamic'], 'history', ['hour_code_0'])
    with pytest.raises(ValueError, match='disjoint'):
        profile_customers(raw, labels, ['dynamic'], 'history', ['dynamic'])


def test_all_missing_raw_scalar_keeps_undefined_statistics():
    raw, labels = sample()
    raw['dynamic'] = np.nan
    result = profile_customers(raw, labels, ['dynamic'], 'history')
    assert result['profiles'].n_valid.eq(0).all()
    assert result['profiles']['mean'].isna().all()
    assert result['effects'].eta_squared.isna().all()
