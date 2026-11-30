"""Fixed experiment schedule, model fits and shared-space partition diagnostics."""

import warnings
from itertools import product
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples
from sklearn.mixture import GaussianMixture

from instacart_mining.evaluation.gmm_comparison import posterior_diagnostics
from instacart_mining.models.style_preprocessing import VARIANTS


def _spec(algorithm: str, k: int, covariance: str | None, seed: int, variant: str) -> dict:
    return {
        "id": f"{variant}_{algorithm.lower()}_{covariance or 'none'}_k{k}_s{seed}",
        "algorithm": algorithm,
        "k": k,
        "covariance_type": covariance,
        "seed": seed,
        "variant": variant,
        "features": VARIANTS[variant],
    }


def grid_runs(k_values: tuple[int, ...] = tuple(range(2, 9))) -> list[dict]:
    """Return the seed42 full-feature grid in a deterministic order."""
    return [
        _spec(algorithm, k, cov, 42, "full")
        for algorithm, cov in (("K-means", None), ("GMM", "tied"), ("GMM", "full"))
        for k in k_values
    ]


def select_finalists(rows: list[dict]) -> dict[str, dict]:
    """Maximize finite converged Silhouette, breaking exact ties by k then tied."""
    chosen = {}
    for algorithm in ("K-means", "GMM"):
        eligible = [
            r
            for r in rows
            if r["algorithm"] == algorithm
            and r["variant"] == "full"
            and r["seed"] == 42
            and r.get("status") == "complete"
            and r.get("converged", False)
            and r.get("silhouette") is not None
            and np.isfinite(r["silhouette"])
        ]
        if not eligible:
            raise ValueError(f"No converged finite {algorithm} finalist.")
        chosen[algorithm] = min(
            eligible,
            key=lambda r: (-r["silhouette"], r["k"], r["covariance_type"] == "full", r["id"]),
        )
    return chosen


def additional_runs(chosen: dict[str, dict]) -> list[dict]:
    """Return four full-feature repeats and twelve frozen-parameter ablation fits."""
    result = []
    for algorithm in ("K-means", "GMM"):
        parent = chosen[algorithm]
        for variant, seeds in (
            ("full", (43, 44)),
            ("no_distinct", (42, 43, 44)),
            ("no_concentration", (42, 43, 44)),
        ):
            result.extend(
                _spec(algorithm, parent["k"], parent["covariance_type"], seed, variant)
                for seed in seeds
            )
    return result


def score_partition(distances: np.ndarray, labels: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compute Silhouette in an explicitly supplied fixed reference space."""
    if distances.shape != (len(labels), len(labels)):
        raise ValueError("Reference distances must match sample label order.")
    if not 1 < len(np.unique(labels)) < len(labels):
        return {"silhouette": None, "negative_silhouette_pct": None}, np.full(len(labels), np.nan)
    scores = silhouette_samples(distances, labels, metric="precomputed")
    return {
        "silhouette": float(scores.mean()),
        "negative_silhouette_pct": float(100 * (scores < 0).mean()),
    }, scores


def history_eta_squared(n_orders: np.ndarray, labels: np.ndarray) -> float:
    """Return descriptive between-cluster variance fraction of log1p order counts."""
    values = np.log1p(n_orders)
    mean = values.mean()
    total = np.square(values - mean).sum()
    between = sum(
        np.sum(labels == label) * (values[labels == label].mean() - mean) ** 2
        for label in np.unique(labels)
    )
    return float(between / total) if total > 0 else 0.0


def fit_style_run(
    spec: dict,
    train: np.ndarray,
    validation: np.ndarray,
    positions: np.ndarray,
    distances: dict[str, np.ndarray],
    reference_sample: np.ndarray,
    n_orders: np.ndarray,
    settings: dict,
) -> tuple[Any, dict, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit only cached matrices; retain diagnostics even if convergence is not reached."""
    if train.shape[1] != len(spec["features"]) or validation.shape[1] != train.shape[1]:
        raise ValueError("Cached matrix columns disagree with the run feature schema.")
    if not np.isfinite(train).all() or not np.isfinite(validation).all():
        raise ValueError("Cached matrices must be finite; no implicit missing-value treatment.")
    if spec["algorithm"] == "K-means":
        model = KMeans(n_clusters=spec["k"], random_state=spec["seed"], **settings["kmeans"])
    else:
        model = GaussianMixture(
            n_components=spec["k"],
            random_state=spec["seed"],
            covariance_type=spec["covariance_type"],
            **settings["gmm"],
        )
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train)
    fit_seconds = perf_counter() - start
    labels = model.predict(validation)
    counts = np.bincount(labels, minlength=spec["k"])
    row = {
        **spec,
        "status": "complete",
        "fit_seconds": fit_seconds,
        "converged": bool(getattr(model, "converged_", True)),
        "n_iter": int(model.n_iter_),
        "warnings": [str(w.message) for w in caught],
        "validation_cluster_counts": counts.tolist(),
        "min_cluster_pct": float(100 * counts.min() / len(validation)),
        "history_eta_squared": history_eta_squared(n_orders, labels),
    }
    scores = {}
    for space, distance in distances.items():
        metrics, scores[space] = score_partition(distance, labels[positions])
        for name, value in metrics.items():
            row[name if space == "full" else f"{name}_{space}"] = value
    if row["silhouette"] is not None:
        y = labels[positions]
        row["davies_bouldin"] = float(davies_bouldin_score(reference_sample, y))
        row["calinski_harabasz"] = float(calinski_harabasz_score(reference_sample, y))
    else:
        row.update(davies_bouldin=None, calinski_harabasz=None)
    posterior = {}
    if spec["algorithm"] == "GMM":
        posterior = posterior_diagnostics(model.predict_proba(validation))
        row.update(
            train_bic=float(model.bic(train)),
            train_aic=float(model.aic(train)),
            validation_log_likelihood=float(model.score(validation)),
            lower_bound=float(model.lower_bound_),
            weights=model.weights_.tolist(),
        )
        for name, q in product(posterior, (0.25, 0.5, 0.75)):
            row[f"{name}_{q}"] = float(np.quantile(posterior[name], q))
    row["evaluation_seconds"] = perf_counter() - start - fit_seconds
    return model, row, labels, posterior, scores
