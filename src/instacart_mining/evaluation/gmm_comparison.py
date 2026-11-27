"""Evaluate mixtures and hard partitions on the existing held-out customer split."""

import warnings
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
)
from sklearn.mixture import GaussianMixture


def posterior_diagnostics(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """Return each customer's posterior maximum and entropy normalized by log(k)."""
    p = np.asarray(probabilities, dtype=float)
    if (
        p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all()
        or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Expected finite row-normalized probabilities with at least two columns.")
    logs = np.zeros_like(p)
    np.log(p, out=logs, where=p > 0)
    return {
        "max_probability": p.max(axis=1),
        "entropy": -(p * logs).sum(axis=1) / np.log(p.shape[1]),
    }


def partition_metrics(
    sample: pd.DataFrame | np.ndarray, labels: np.ndarray,
) -> tuple[dict[str, float | None], np.ndarray]:
    """Score hard labels in input row order; undefined partitions have null metrics."""
    names = ("silhouette", "davies_bouldin", "calinski_harabasz", "negative_silhouette_pct")
    if not 1 < len(np.unique(labels)) < len(sample):
        return dict.fromkeys(names), np.full(len(sample), np.nan)
    scores = silhouette_samples(sample, labels, metric="euclidean")
    return {
        "silhouette": float(scores.mean()),
        "davies_bouldin": float(davies_bouldin_score(sample, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(sample, labels)),
        "negative_silhouette_pct": float(100 * (scores < 0).mean()),
    }, scores


def choose_gmm(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """Select a converged finite candidate; Silhouette is maximized and BIC minimized."""
    if metric not in ("silhouette", "train_bic"):
        raise ValueError("Selection metric must be silhouette or train_bic.")
    eligible = [
        row for row in rows if row["converged"] and row.get(metric) is not None
        and np.isfinite(row[metric])
    ]
    if not eligible:
        raise ValueError(f"No converged GMM has a defined {metric}.")
    return (max if metric == "silhouette" else min)(eligible, key=lambda row: row[metric])


def fit_gmm(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    positions: np.ndarray,
    *,
    k: int,
    covariance_type: str,
    n_init: int,
    seed: int,
    max_iter: int = 300,
    tol: float = 1e-3,
    reg_covar: float = 1e-6,
) -> tuple[GaussianMixture, dict[str, Any], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Fit train only, then score validation and its explicitly supplied common sample."""
    if list(train.columns) != list(validation.columns):
        raise ValueError("Train and validation feature columns must match in order.")
    if not np.isfinite(train.to_numpy()).all() or not np.isfinite(validation.to_numpy()).all():
        raise ValueError("Feature values must be finite; no implicit missing-value treatment.")
    if len(positions) < 3 or len(np.unique(positions)) != len(positions):
        raise ValueError("The evaluation sample must have at least three distinct positions.")
    model = GaussianMixture(
        n_components=k, covariance_type=covariance_type, n_init=n_init, random_state=seed,
        init_params="kmeans", max_iter=max_iter, tol=tol, reg_covar=reg_covar,
    )
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train)
    fit_seconds = perf_counter() - start
    probabilities = model.predict_proba(validation)
    labels = probabilities.argmax(axis=1)
    metrics, scores = partition_metrics(validation.iloc[positions], labels[positions])
    posterior = posterior_diagnostics(probabilities)
    counts = np.bincount(labels, minlength=k)
    row = {
        "id": f"gmm_{covariance_type}_k{k}", "algorithm": "GMM", "k": k,
        "covariance_type": covariance_type, **metrics,
        "train_bic": float(model.bic(train)), "train_aic": float(model.aic(train)),
        "validation_log_likelihood": float(model.score(validation)),
        "converged": bool(model.converged_), "n_iter": int(model.n_iter_),
        "lower_bound": float(model.lower_bound_), "fit_seconds": fit_seconds,
        "warnings": [str(w.message) for w in caught],
        "validation_cluster_counts": counts.tolist(),
        "min_cluster_pct": float(100 * counts.min() / len(validation)),
        "weights": model.weights_.tolist(),
    }
    for name, values in posterior.items():
        for label, q in (("q1", 0.25), ("median", 0.5), ("q3", 0.75)):
            row[f"{name}_{label}"] = float(np.quantile(values, q))
    return model, row, labels, scores, posterior
