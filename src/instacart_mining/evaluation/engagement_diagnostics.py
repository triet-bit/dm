"""Describe PCA structure and compare clustering with a PC1 threshold partition."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix


def fit_pca_tables(
    train: pd.DataFrame,
) -> tuple[PCA, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit full PCA; return coefficients, correlation loadings and explained variance."""
    if len(train) <= train.shape[1] or not np.isfinite(train.to_numpy()).all():
        raise ValueError("PCA needs more rows than features and finite input.")
    std = train.std(ddof=1)
    if std.le(0).any():
        raise ValueError("Every PCA feature must vary.")
    pca = PCA(svd_solver="full").fit(train)
    # Fix otherwise arbitrary signs using the largest absolute coefficient of each PC.
    for component in pca.components_:
        if component[np.abs(component).argmax()] < 0:
            component *= -1
    names = [f"PC{i + 1}" for i in range(train.shape[1])]
    coefficients = pd.DataFrame(pca.components_.T, index=train.columns, columns=names)
    coefficients.index.name = "feature"
    loadings = coefficients.mul(np.sqrt(pca.explained_variance_), axis=1).div(std, axis=0)
    variance = pd.DataFrame({
        "eigenvalue": pca.explained_variance_,
        "ratio": pca.explained_variance_ratio_,
        "cumulative_ratio": pca.explained_variance_ratio_.cumsum(),
    }, index=pd.Index(names, name="component"))
    return pca, coefficients, loadings, variance


def threshold_partition(
    train_scores: np.ndarray, validation_scores: np.ndarray, k: int, seed: int, n_init: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Learn sorted one-dimensional K-means centers and midpoint thresholds on train."""
    model = KMeans(n_clusters=k, random_state=seed, n_init=n_init, algorithm="lloyd").fit(
        np.asarray(train_scores).reshape(-1, 1)
    )
    centers = np.sort(model.cluster_centers_.ravel())
    boundaries = (centers[:-1] + centers[1:]) / 2
    labels = np.searchsorted(boundaries, np.asarray(validation_scores).ravel(), side="right")
    return labels, boundaries, centers


def partition_agreement(reference: np.ndarray, alternative: np.ndarray) -> dict:
    """Return ARI and maximum one-to-one label agreement for the same customers."""
    table = contingency_matrix(reference, alternative)
    rows, columns = linear_sum_assignment(-table)
    matched = int(table[rows, columns].sum())
    return {
        "ari": float(adjusted_rand_score(reference, alternative)),
        "matched_agreement": matched / len(reference),
        "disagreements": len(reference) - matched,
        "contingency": table.tolist(),
    }


def pc_between_cluster_shares(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return each PC's share of weighted between-cluster sum of squares."""
    frame = pd.DataFrame(scores)
    groups = frame.groupby(np.asarray(labels))
    means = groups.mean()
    between = means.sub(frame.mean()).pow(2).mul(groups.size(), axis=0).sum()
    if between.sum() <= 0:
        raise ValueError("Cluster means must differ.")
    return (between / between.sum()).to_numpy()
