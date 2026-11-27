"""Check held-out mixture evaluation and probability diagnostics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_samples

from instacart_mining.evaluation.gmm_comparison import (
    choose_gmm,
    fit_gmm,
    partition_metrics,
    posterior_diagnostics,
)


def test_posterior_entropy_has_known_endpoints_and_rejects_invalid_rows():
    result = posterior_diagnostics(np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]))
    np.testing.assert_allclose(result["entropy"], [0, 1, 0])
    np.testing.assert_allclose(result["max_probability"], [1, 0.5, 1])
    with pytest.raises(ValueError, match="probabilities"):
        posterior_diagnostics(np.array([[0.8, 0.8]]))


def test_partition_metrics_preserve_sample_order_and_handle_one_cluster():
    sample = np.array([[0.0], [0.1], [9.0], [9.2]])
    labels = np.array([1, 1, 0, 0])
    metrics, scores = partition_metrics(sample, labels)
    np.testing.assert_allclose(scores, silhouette_samples(sample, labels))
    assert metrics["silhouette"] == pytest.approx(scores.mean())
    assert metrics["negative_silhouette_pct"] == 0
    invalid, scores = partition_metrics(sample, np.zeros(4, dtype=int))
    assert invalid["silhouette"] is None
    assert np.isnan(scores).all()


def test_gmm_fit_uses_only_train_and_scores_exact_shared_sample():
    rng = np.random.RandomState(7)
    train = pd.DataFrame(np.r_[rng.normal(-3, 0.2, (30, 2)), rng.normal(3, 0.2, (30, 2))])
    validation = train.iloc[[2, 32, 5, 35, 8, 38]].copy()
    positions = np.array([5, 0, 3, 2])
    model, row, labels, scores, _ = fit_gmm(
        train, validation, positions, k=2, covariance_type="full", n_init=1, seed=42,
    )
    shifted_model, *_ = fit_gmm(
        train, validation + 100, positions, k=2, covariance_type="full", n_init=1, seed=42,
    )
    np.testing.assert_allclose(model.means_, shifted_model.means_)
    np.testing.assert_allclose(
        scores, silhouette_samples(validation.iloc[positions], labels[positions]),
    )
    assert sum(row["validation_cluster_counts"]) == len(validation)
    assert row["train_bic"] == pytest.approx(model.bic(train))
    assert row["validation_log_likelihood"] == pytest.approx(model.score(validation))
    assert row["converged"]


def test_selection_excludes_nonconverged_and_undefined_candidates():
    rows = [
        {"id": "unconverged", "converged": False, "silhouette": 0.9, "train_bic": 0},
        {"id": "undefined", "converged": True, "silhouette": None, "train_bic": 1},
        {"id": "separation", "converged": True, "silhouette": 0.4, "train_bic": 20},
        {"id": "density", "converged": True, "silhouette": 0.2, "train_bic": 10},
    ]
    assert choose_gmm(rows, "silhouette")["id"] == "separation"
    assert choose_gmm(rows, "train_bic")["id"] == "undefined"
    with pytest.raises(ValueError, match="converged"):
        choose_gmm(rows[:1], "silhouette")
