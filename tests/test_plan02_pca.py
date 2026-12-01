"""Train-only PCA and matched-space model comparison contracts."""

import numpy as np
import pytest
from sklearn.metrics import davies_bouldin_score, silhouette_score

from instacart_mining.evaluation.plan02_pca import (
    compare_partitions,
    fit_kmeans,
    pca_diagnostics,
)


def test_pca_no_reduction_is_explicit_and_evaluation_cannot_change_fit():
    train = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    model, row, loadings = pca_diagnostics(train, train * 100, ['a', 'b'])
    other, _, _ = pca_diagnostics(train, train + 1000, ['a', 'b'])
    assert row['q90'] == 2
    assert row['pca90_status'] == 'skipped'
    assert row['skip_reason'] == 'q90_not_less_than_input_dimension'
    np.testing.assert_allclose(model.mean_, [0, 0])
    np.testing.assert_allclose(model.components_, other.components_)
    assert len(loadings) == 4


def test_q2_uses_full_fitted_pca_and_reports_train_bss():
    train = np.array([[3, 0, 0], [-3, 0, 0], [0, 2, 0], [0, -2, 0]], dtype=float)
    model, row, _ = pca_diagnostics(
        train, train[:2], ['a', 'b', 'c'],
        n_orders=np.array([1, 2, 3, 4]), labels=np.array([0, 1, 0, 1]),
    )
    assert row['q90'] == 2
    assert row['pca90_status'] == 'ready'
    assert row['plotting_components'] == 2
    assert model.n_components_ == 3
    assert model.whiten is False
    assert model.svd_solver == 'full'
    np.testing.assert_allclose(row['bss_by_pc'], [9, 4, 0])
    assert row['bss_labels_split'] == 'train'
    assert row['pc1_log1p_n_orders_correlation'] is not None


def test_kmeans_train_fit_and_failure_are_persisted():
    train = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], dtype=float)
    model, row, labels, predicted = fit_kmeans(train, train + 1, 2)
    other, _, _, _ = fit_kmeans(train, train + 1000, 2)
    assert row['status'] == 'complete'
    np.testing.assert_allclose(model.cluster_centers_, other.cluster_centers_)
    assert len(labels) == len(predicted) == 4
    failed, failure, fit_labels, eval_labels = fit_kmeans(train, train, 5)
    assert failed is fit_labels is eval_labels is None
    assert failure['status'] == 'failed'
    assert failure['error']


def test_comparison_scores_same_labels_in_each_space_and_handles_undefined():
    sample = np.array([[0, 0], [1, 0], [8, 0], [9, 0]], dtype=float)
    labels = np.array([0, 0, 1, 1])
    reference = np.array([[0, 0], [8, 0], [1, 0], [9, 0]], dtype=float)
    row = compare_partitions(sample, labels, {'R0': reference}, np.array([1, 1, 9, 9]))
    assert row['silhouette_native'] == pytest.approx(silhouette_score(sample, labels))
    assert row['silhouette_R0'] == pytest.approx(silhouette_score(reference, labels))
    assert row['davies_bouldin_R0'] == pytest.approx(davies_bouldin_score(reference, labels))
    assert row['history_eta_squared'] == pytest.approx(1)
    undefined = compare_partitions(sample, np.zeros(4), {}, np.ones(4))
    assert undefined['silhouette_native'] is None
    assert undefined['metric_status_native'] == 'undefined'


def test_pca_rejects_misaligned_history_and_labels_without_guessing_split():
    train = np.eye(3)
    with pytest.raises(ValueError, match='train'):
        pca_diagnostics(train, train[:2], ['a', 'b', 'c'], labels=np.array([0, 1]))
