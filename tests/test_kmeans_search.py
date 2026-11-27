"""Verify the K-means search scores a shared validation sample."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_score

from instacart_mining.evaluation.kmeans_search import search_kmeans


def test_kmeans_search_uses_validation_labels_for_sample_score_and_counts():
    train = pd.DataFrame({"x": [-10, -9, -8, 8, 9, 10]})
    validation = pd.DataFrame({"x": [-11, 11, 7, -7, 6, -6, 12, 13]})
    seed = 42
    sample_indices = np.random.RandomState(seed).permutation(len(validation))[:5]
    expected_labels = (validation["x"] > 0).to_numpy()
    expected_score = silhouette_score(
        validation.iloc[sample_indices], expected_labels[sample_indices]
    )

    results = search_kmeans(train, validation, [2, 3], n_init=1, seed=seed, sample_size=5)

    assert [result.k for result in results] == [2, 3]
    assert results[0].silhouette == pytest.approx(expected_score)
    assert sorted(results[0].validation_cluster_counts) == [3, 5]
    assert sum(results[1].validation_cluster_counts) == len(validation)
