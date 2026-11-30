"""Check PCA definitions and the one-dimensional partition comparison."""

import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.engagement_diagnostics import (
    fit_pca_tables,
    partition_agreement,
    pc_between_cluster_shares,
    threshold_partition,
)


def test_loadings_are_feature_score_correlations_and_coefficients_reconstruct():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(100, 4)), columns=list("abcd"))
    x["b"] += 2 * x["a"]
    pca, coefficients, loadings, variance = fit_pca_tables(x)
    scores = pca.transform(x)
    direct = np.corrcoef(x.to_numpy().T, scores.T)[:4, 4:]
    np.testing.assert_allclose(loadings, direct, atol=1e-12)
    np.testing.assert_allclose(scores @ coefficients.T + pca.mean_, x, atol=1e-12)
    assert variance["ratio"].sum() == pytest.approx(1)
    assert coefficients.loc[coefficients["PC1"].abs().idxmax(), "PC1"] > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_pca_rejects_nonfinite_input_without_imputation(bad):
    x = pd.DataFrame({"a": [1.0, 2, 3], "b": [3.0, 4, bad]})
    with pytest.raises(ValueError, match="finite"):
        fit_pca_tables(x)


def test_pca_rejects_constant_features():
    with pytest.raises(ValueError, match="vary"):
        fit_pca_tables(pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3]}))


def test_thresholds_are_fit_on_train_only_and_labels_increase_with_score():
    train = np.array([-11.0, -10, -9, 9, 10, 11])
    first, boundaries, centers = threshold_partition(train, np.array([-5.0, 5]), 2, 42, 10)
    second, other_boundaries, _ = threshold_partition(
        train, np.array([-1000.0, 1000]), 2, 42, 10
    )
    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(second, [0, 1])
    np.testing.assert_allclose(boundaries, [0], atol=1e-12)
    np.testing.assert_array_equal(boundaries, other_boundaries)
    np.testing.assert_allclose(centers, [-10, 10])


def test_agreement_ignores_arbitrary_label_codes():
    result = partition_agreement(np.array([0, 0, 1, 1]), np.array([8, 8, 3, 3]))
    assert result["ari"] == pytest.approx(1)
    assert result["matched_agreement"] == pytest.approx(1)
    assert result["disagreements"] == 0


def test_between_cluster_share_uses_weighted_cluster_means():
    scores = np.array([[-2.0, 1], [-2, -1], [2, 1], [2, -1]])
    shares = pc_between_cluster_shares(scores, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(shares, [1, 0])
