"""Synthetic numerical checks for Plan 02 tendency diagnostics."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from instacart_mining.evaluation.plan02_tendency import (
    gap_statistics,
    hopkins,
    null_draws,
    summarize_null,
    vat_ivat,
)


def test_hopkins_excludes_self_ids_and_constant_columns_and_is_order_invariant():
    x = np.array([[0., 7.], [1., 7.], [2., 7.], [4., 7.]])
    ids = np.array([40, 10, 30, 20])
    result = hopkins(x, ids, 42, m=4)
    rng = np.random.default_rng(42)
    rng.choice(4, size=4, replace=False)
    u = rng.uniform(0, 4, size=(4, 1)).ravel()
    expected_u = np.min(abs(u[:, None] - x[:, 0]), axis=1).sum()
    assert result['hopkins'] == pytest.approx(expected_u / (expected_u + 5))
    assert result['dimension'] == 1
    shuffled = hopkins(x[::-1], ids[::-1], 42, m=4)
    assert result['hopkins'] == shuffled['hopkins']
    assert result['sampled_ids'] == shuffled['sampled_ids']


def test_hopkins_zero_denominator_is_undefined_and_large_exponent_is_finite():
    assert hopkins(np.ones((4, 2)), np.arange(4), 1, m=4)['status'] == 'undefined'
    x = np.random.default_rng(1).normal(size=(30, 400)) * 1e8
    result = hopkins(x, np.arange(30), 4, m=10)
    assert result['status'] == 'ok'
    assert 0 <= result['hopkins'] <= 1
    duplicate = hopkins(np.array([[0.], [0.], [1.], [1.]]), np.arange(4), 3, m=4)
    assert duplicate['hopkins'] == 1
    assert duplicate['duplicate_fraction'] == .5


def test_vat_minimax_mst_not_shortest_path_sum_and_ties_by_id():
    x = np.array([[0.], [1.], [4.], [5.]])
    ids = np.array([10, 20, 30, 40])
    order, vat, ivat = vat_ivat(x, ids)
    assert order.tolist() == [0, 1, 2, 3]
    assert_allclose(vat[0], [0, 1, 4, 5])
    assert_allclose(ivat, [[0, 1, 3, 3], [1, 0, 3, 3], [3, 3, 0, 1], [3, 3, 1, 0]])
    reverse_order, reverse_vat, reverse_ivat = vat_ivat(x[::-1], ids[::-1])
    assert ids[::-1][reverse_order].tolist() == ids[order].tolist()
    assert_allclose(reverse_vat, vat)
    assert_allclose(reverse_ivat, ivat)


@pytest.mark.parametrize('kind', ['uniform', 'gaussian'])
def test_null_draws_are_reproducible_independent_and_preserve_rank(kind):
    x = np.array([[0., 0., 3.], [1., 2., 3.], [2., 4., 3.], [3., 6., 3.]])
    fit, evaluation, meta = null_draws(x, 30, 15, kind, 2300)
    fit2, evaluation2, _ = null_draws(x, 30, 15, kind, 2300)
    assert_allclose(fit, fit2)
    assert_allclose(evaluation, evaluation2)
    assert_allclose(fit[:, 1], 2 * fit[:, 0], atol=1e-12)
    assert_allclose(fit[:, 2], 3)
    assert not np.allclose(fit[:15], evaluation)
    assert meta['rank'] == 1
    if kind == 'uniform':
        assert np.min(fit[:, 0]) >= 0
        assert np.max(fit[:, 0]) <= 3


def test_gap_uses_log_inertia_ddof_one_and_selects_smallest_one_se_k():
    real = [{'k': 1, 'inertia': 10.}, {'k': 2, 'inertia': 5.}]
    null = [{'k': k, 'replicate': b, 'inertia': w, 'status': 'ok'}
            for k in (1, 2) for b, w in enumerate((10., 40.))]
    rows = gap_statistics(real, null)
    assert rows[0]['gap'] == pytest.approx(np.log(2))
    assert rows[0]['s_k'] == pytest.approx(np.log(4) / np.sqrt(2) * np.sqrt(1.5))
    assert rows[0]['selected_k'] == 1
    assert rows[0]['selection_status'] == 'one_se'


def test_gap_marks_zero_and_missing_replicates_undefined_and_boundary():
    real = [{'k': 1, 'inertia': 10.}, {'k': 2, 'inertia': 1.}]
    null = [{'k': k, 'replicate': b, 'inertia': 20., 'status': 'ok'}
            for k in (1, 2) for b in (0, 1)]
    assert gap_statistics(real, null)[0]['selection_status'] == 'boundary'
    null[0]['inertia'] = 0
    assert gap_statistics(real, null)[0]['status'] == 'undefined'
    assert gap_statistics(real, null)[0]['selected_k'] is None


def test_null_summary_compares_maxima_and_does_not_hide_invalid_replicates():
    real = [{'k': 2, 'silhouette': .4}, {'k': 3, 'silhouette': .5}]
    null = [{'k': 2, 'replicate': 0, 'silhouette': .6, 'status': 'ok'},
            {'k': 3, 'replicate': 0, 'silhouette': .2, 'status': 'ok'},
            {'k': 2, 'replicate': 1, 'silhouette': .3, 'status': 'ok'}]
    result = summarize_null(real, null, B=2)
    assert result['real_max'] == .5
    assert result['null_median'] == pytest.approx(.45)
    assert result['tail_fraction'] == .5
    assert result['monte_carlo_tail'] == pytest.approx(2 / 3)
    incomplete = summarize_null(real, null, B=3)
    assert incomplete['n_valid'] == 2
    assert incomplete['monte_carlo_tail'] is None
    assert incomplete['status'] == 'incomplete'


def test_tendency_rejects_nonfinite_input_and_duplicate_ids():
    with pytest.raises(ValueError):
        hopkins(np.array([[np.nan], [1.]]), [1, 2], 1, m=2)
    with pytest.raises(ValueError):
        vat_ivat(np.array([[0.], [1.]]), [1, 1])


def test_null_summary_k_one_is_not_an_undefined_silhouette():
    real = [{'k': 2, 'silhouette': .5}]
    null = [{'k': 1, 'replicate': 0, 'silhouette': None, 'status': 'ok'},
            {'k': 2, 'replicate': 0, 'silhouette': .3, 'status': 'ok'}]
    result = summarize_null(real, null, B=1)
    assert result['replicates'][0]['n_undefined'] == 0


def test_hopkins_uses_dimension_exponent_on_hand_checked_two_dimensional_fixture():
    x = np.array([[0., 0.], [1., 0.], [1., 2.], [4., 2.]])
    rng = np.random.default_rng(5)
    rng.choice(4, size=4, replace=False)
    u = rng.uniform([0, 0], [4, 2], size=(4, 2))
    sum_u_squared = np.min(np.sum((u[:, None, :] - x) ** 2, axis=2), axis=1).sum()
    result = hopkins(x, np.arange(4), 5, m=4)
    assert result['hopkins'] == pytest.approx(sum_u_squared / (sum_u_squared + 15))


def test_hopkins_uniform_single_gaussian_and_separated_mixture_smoke():
    rng = np.random.default_rng(10)
    uniform = rng.uniform(-1, 1, size=(1000, 2))
    gaussian = rng.normal(size=(1000, 2))
    mixture = np.vstack([rng.normal(-5, .1, (500, 2)), rng.normal(5, .1, (500, 2))])
    results = [hopkins(x, np.arange(1000), 2000) for x in (uniform, gaussian, mixture)]
    assert all(result['status'] == 'ok' for result in results)
    # Broad fixture checks, not decision thresholds for empirical cluster claims.
    assert .3 < results[0]['hopkins'] < .7
    assert results[1]['hopkins'] > results[0]['hopkins']
    assert results[2]['hopkins'] > results[1]['hopkins']


def test_gap_accepts_complete_status_and_detects_entirely_missing_replicates():
    real = [{'k': 1, 'inertia': 10., 'status': 'complete'}]
    null = [{'k': 1, 'inertia': value, 'replicate': b, 'status': 'complete'}
            for b, value in enumerate((10., 40.))]
    assert gap_statistics(real, null, B=2)[0]['gap'] == pytest.approx(np.log(2))
    missing = gap_statistics(real, null, B=3)[0]
    assert missing['status'] == 'undefined'
    assert missing['selected_k'] is None
    assert missing['B'] == 3
    assert missing['n_observed'] == 2


def test_null_summary_accepts_complete_and_keeps_failed_replicates_visible():
    real = [{'k': 2, 'silhouette': .5, 'status': 'complete'}]
    null = [{'k': 2, 'silhouette': .6, 'replicate': 0, 'status': 'complete'},
            {'k': 2, 'silhouette': .9, 'replicate': 1, 'status': 'failed'}]
    result = summarize_null(real, null, B=2)
    assert result['real_max'] == .5
    assert result['n_valid'] == 1
    assert result['replicates'][1]['status'] == 'invalid'
    assert result['replicates'][1]['n_undefined'] == 1
    assert result['monte_carlo_tail'] is None


def test_gap_empty_null_is_undefined_and_mixed_k_missing_replicate_is_not_dropped():
    real = [{'k': k, 'inertia': 10.} for k in (1, 2)]
    assert all(row['status'] == 'undefined' for row in gap_statistics(real, [], B=20))
    assert all(row['status'] == 'undefined' for row in gap_statistics(real, []))
    null = [{'k': 1, 'inertia': 20., 'replicate': 0},
            {'k': 1, 'inertia': 20., 'replicate': 1},
            {'k': 2, 'inertia': 20., 'replicate': 0}]
    rows = gap_statistics(real, null, B=2)
    assert rows[0]['status'] == 'ok'
    assert rows[1]['status'] == 'undefined'
    assert rows[1]['n_observed'] == 1
    assert rows[0]['selected_k'] is None


def test_gaussian_rank_tolerance_does_not_truncate_positive_covariance():
    x = np.column_stack(([-1., 1., -1., 1.], np.array([-1., -1., 1., 1.]) * 1e-10))
    train, _, meta = null_draws(x, 30, 10, 'G', 2300)
    assert meta['rank'] == 1
    assert train[:, 1].std() > 0
