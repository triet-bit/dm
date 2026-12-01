"""Evaluate K-means configurations on a shared validation sample."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


@dataclass(frozen=True)
class KMeansResult:
    """Validation metrics and counts ordered by the model's cluster IDs."""

    k: int
    silhouette: float | None
    validation_cluster_counts: list[int]


def search_kmeans(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    k_values: Sequence[int],
    *,
    n_init: int,
    seed: int,
    sample_size: int,
) -> list[KMeansResult]:
    """Fit on train and score each model on the same sampled validation rows."""
    if not 3 <= sample_size <= len(validation):
        raise ValueError("Silhouette sample size must be between 3 and the validation row count.")

    sample_indices = np.random.RandomState(seed).permutation(len(validation))[:sample_size]
    sample = validation.iloc[sample_indices]
    results = []
    for k in k_values:
        model = KMeans(
            n_clusters=k, init="k-means++", n_init=n_init, random_state=seed, algorithm="lloyd"
        )
        model.fit(train)
        validation_labels = model.predict(validation)
        sample_labels = validation_labels[sample_indices]
        score = None
        if 1 < len(np.unique(sample_labels)) < sample_size:
            score = float(silhouette_score(sample, sample_labels, metric="euclidean"))
        counts = np.bincount(validation_labels, minlength=k).tolist()
        results.append(KMeansResult(k=k, silhouette=score, validation_cluster_counts=counts))
    return results
