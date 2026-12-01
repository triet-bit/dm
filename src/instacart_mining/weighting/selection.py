"""Descriptive geometry, PCA and Pareto rules for customer feature screening."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA


def centered_ranks(values: np.ndarray) -> np.ndarray:
    """Rank all observations with average ties and center without inferring independence."""
    ranks = rankdata(values, method="average").astype("float64")
    ranks -= ranks.mean()
    return ranks


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Return Spearman correlation of already centered average-rank vectors."""
    denominator = np.sqrt(np.dot(left, left) * np.dot(right, right))
    return float(np.dot(left, right) / denominator) if denominator else np.nan


def group_pca(values: pd.DataFrame, group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit nonwhitened PCA and distinguish component coefficients from correlation loadings."""
    model = PCA(n_components=values.shape[1], whiten=False, svd_solver="full").fit(values)
    scores = model.transform(values)
    variances = []
    loadings = []
    for component, ratio in enumerate(model.explained_variance_ratio_):
        variances.append(
            {
                "group": group,
                "component": component + 1,
                "explained_variance_ratio": ratio,
                "eigenvalue": model.explained_variance_[component],
                "cumulative_variance_ratio": model.explained_variance_ratio_[: component + 1].sum(),
                "n_fit": len(values),
                "singleton_group": values.shape[1] == 1,
            }
        )
        for j, feature in enumerate(values.columns):
            loadings.append(
                {
                    "group": group,
                    "component": component + 1,
                    "feature": feature,
                    "component_coefficient": model.components_[component, j],
                    "correlation_loading": np.corrcoef(values[feature], scores[:, component])[0, 1],
                    "feature_pc_spearman": values[feature].corr(
                        pd.Series(scores[:, component], index=values.index), method="spearman"
                    ),
                }
            )
    return pd.DataFrame(variances), pd.DataFrame(loadings)


def variance_partition(values: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Describe BSS/TSS and BSS shares; no post-clustering significance test is applied."""
    if len(values) != len(labels) or not values.index.is_unique:
        raise ValueError("Values and cluster labels must have identical, unique customer rows.")
    array = values.to_numpy(dtype="float64")
    center = array.mean(axis=0)
    total = np.square(array - center).sum(axis=0)
    between = sum(
        np.sum(labels == cluster) * np.square(array[labels == cluster].mean(axis=0) - center)
        for cluster in np.unique(labels)
    )
    return pd.DataFrame(
        {
            "feature": values.columns,
            "BSS": between,
            "TSS": total,
            "eta_squared": np.divide(
                between, total, out=np.full_like(total, np.nan), where=total > 0
            ),
            "BSS_share": between / between.sum() if between.sum() else np.nan,
        }
    )


def pareto_mask(table: pd.DataFrame, objectives: dict[str, str]) -> np.ndarray:
    """Return exact descriptive nondominance, without weighted sums or statistical margins."""
    signs = np.asarray([1 if direction == "max" else -1 for direction in objectives.values()])
    if any(direction not in {"min", "max"} for direction in objectives.values()):
        raise ValueError("Objective directions must be min/max.")
    values = table.loc[:, list(objectives)].to_numpy(dtype="float64") * signs
    if not np.isfinite(values).all():
        raise ValueError("Pareto objectives must be finite; undefined metrics are not zero.")
    result = np.ones(len(table), dtype=bool)
    for i, point in enumerate(values):
        dominates = np.all(values >= point, axis=1) & np.any(values > point, axis=1)
        result[i] = not dominates.any()
    return result
