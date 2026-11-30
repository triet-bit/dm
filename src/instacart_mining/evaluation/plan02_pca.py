"""Train-fitted PCA diagnostics and matched-space Plan 02 K-means scores.

Inputs are already transformed, scaled and weighted. No preprocessing is fitted
here. Evaluation arrays must share ordered user IDs across all score spaces.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from instacart_mining.evaluation.style_clustering import history_eta_squared


def _matrix(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) < 1 or not np.isfinite(result).all():
        raise ValueError('Expected a nonempty finite two-dimensional matrix.')
    return result


def _aligned(values: np.ndarray, count: int, name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1 or len(result) != count:
        raise ValueError(f'{name} must align with train rows.')
    return result


def pca_diagnostics(
    train: np.ndarray,
    evaluation: np.ndarray,
    columns: Sequence[str],
    n_orders: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> tuple[PCA, dict, list[dict]]:
    """Fit full PCA once; q90 and 2D views slice this same fitted projection.

    Optional history and P0 labels refer to train rows, never evaluation rows.
    BSS is the sum of n_cluster * (cluster PC mean - overall PC mean)^2.
    """
    train, evaluation = _matrix(train), _matrix(evaluation)
    if train.shape[1] != evaluation.shape[1] or len(columns) != train.shape[1]:
        raise ValueError('Ordered columns and train/evaluation dimensions must agree.')
    if labels is not None:
        labels = _aligned(labels, len(train), 'labels')
    if n_orders is not None:
        n_orders = _aligned(n_orders, len(train), 'n_orders').astype(float)
        if not np.isfinite(n_orders).all() or (n_orders < 0).any():
            raise ValueError('Train n_orders must be finite and nonnegative.')
    model = PCA(svd_solver='full', whiten=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        scores = model.fit_transform(train)
    ratios = model.explained_variance_ratio_
    valid_variance = bool(np.isfinite(ratios).all() and ratios.sum() > 0)
    cumulative = np.cumsum(ratios)
    q90 = int(np.searchsorted(cumulative, .9) + 1) if valid_variance else None
    reduced = q90 is not None and q90 < train.shape[1]
    reason = None if reduced else (
        'q90_not_less_than_input_dimension' if valid_variance else 'zero_total_variance'
    )
    bss = None
    if labels is not None:
        centered = scores.mean(axis=0)
        bss = sum(
            np.sum(labels == label) * (scores[labels == label].mean(axis=0) - centered) ** 2
            for label in np.unique(labels)
        ).tolist()
    correlation = None
    if n_orders is not None:
        history = np.log1p(n_orders)
        if np.std(history) > 0 and np.std(scores[:, 0]) > 0:
            correlation = float(np.corrcoef(scores[:, 0], history)[0, 1])
    row = {
        'status': 'complete', 'fit_split': 'train', 'n_train': len(train),
        'n_evaluation': len(evaluation), 'input_dimensions': train.shape[1],
        'fitted_components': model.n_components_, 'columns': list(columns),
        'svd_solver': 'full', 'whiten': False, 'q90': q90,
        'pca90_status': 'ready' if reduced else 'skipped', 'skip_reason': reason,
        'plotting_components': min(2, model.n_components_),
        'explained_variance': model.explained_variance_.tolist(),
        'explained_variance_ratio': ratios.tolist() if valid_variance else None,
        'cumulative_explained_variance': cumulative.tolist() if valid_variance else None,
        'pc1_log1p_n_orders_correlation': correlation,
        'pc1_history_split': 'train' if n_orders is not None else None,
        'bss_by_pc': bss, 'bss_labels_split': 'train' if labels is not None else None,
        'warnings': [str(item.message) for item in caught],
    }
    loadings = [
        {'pc': pc + 1, 'feature': name, 'loading': float(value)}
        for pc, component in enumerate(model.components_)
        for name, value in zip(columns, component, strict=True)
    ]
    return model, row, loadings


def _counts(labels: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(label): int(count) for label, count in zip(unique, counts, strict=True)}


def fit_kmeans(
    train: np.ndarray, evaluation: np.ndarray, k: int,
) -> tuple[KMeans | None, dict, np.ndarray | None, np.ndarray | None]:
    """Fit locked K-means on train only and retain failures, warnings and timings."""
    params = dict(
        n_clusters=k, init='k-means++', algorithm='lloyd', n_init=10,
        max_iter=300, tol=1e-4, random_state=42,
    )
    row = {'k': k, 'parameters': params, 'status': 'failed', 'error': None, 'warnings': []}
    start = time.perf_counter()
    caught = []
    try:
        train, evaluation = _matrix(train), _matrix(evaluation)
        if train.shape[1] != evaluation.shape[1]:
            raise ValueError('Train/evaluation dimensions must agree.')
        model = KMeans(**params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            train_labels = model.fit_predict(train)
            row['fit_seconds'] = time.perf_counter() - start
            predict_start = time.perf_counter()
            eval_labels = model.predict(evaluation)
        row.update(
            status='complete', inertia=float(model.inertia_), n_iter=int(model.n_iter_),
            dimensions=train.shape[1], train_counts=_counts(train_labels),
            evaluation_counts=_counts(eval_labels),
            predict_seconds=time.perf_counter() - predict_start,
        )
    except (ValueError, FloatingPointError, RuntimeError) as error:
        row['error'] = f'{type(error).__name__}: {error}'
        model, train_labels, eval_labels = None, None, None
    row['warnings'] = [str(item.message) for item in caught]
    row['elapsed_seconds'] = time.perf_counter() - start
    return model, row, train_labels, eval_labels


def compare_partitions(
    evaluation: np.ndarray,
    labels: np.ndarray,
    references: Mapping[str, np.ndarray],
    n_orders: np.ndarray | None,
) -> dict:
    """Score one partition against native and fixed reference matrices on matched rows."""
    evaluation = _matrix(evaluation)
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(evaluation):
        raise ValueError('Labels must align with evaluation rows.')
    row = {'evaluation_counts': _counts(labels), 'dimensions': evaluation.shape[1]}
    for name, values in {'native': evaluation, **references}.items():
        values = _matrix(values)
        if len(values) != len(labels):
            raise ValueError('Reference matrices must share evaluation row IDs and order.')
        row[f'silhouette_{name}'] = None
        row[f'davies_bouldin_{name}'] = None
        row[f'metric_status_{name}'] = 'undefined'
        row[f'metric_error_{name}'] = None
        if not 1 < len(np.unique(labels)) < len(labels):
            row[f'metric_error_{name}'] = 'Requires 2..n_samples-1 observed labels.'
            continue
        try:
            row[f'silhouette_{name}'] = float(silhouette_score(values, labels))
            row[f'davies_bouldin_{name}'] = float(davies_bouldin_score(values, labels))
            row[f'metric_status_{name}'] = 'complete'
        except (ValueError, FloatingPointError) as error:
            row[f'metric_error_{name}'] = str(error)
    row['history_eta_squared'] = None
    if n_orders is not None:
        history = np.asarray(n_orders, dtype=float)
        if (history.shape != labels.shape or not np.isfinite(history).all()
                or (history < 0).any()):
            raise ValueError('History must be finite, nonnegative and align with evaluation rows.')
        row['history_eta_squared'] = history_eta_squared(history, labels)
    return row
