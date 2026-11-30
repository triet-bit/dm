"""Leakage-safe transformations and semantic group weights for Full12."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_GROUPS = {
    "G1": ("mean_gap", "gap_iqr"),
    "G2": ("mean_basket", "basket_iqr", "basket_size_trend"),
    "G3": ("distinct_products",),
    "G4": ("reorder_rate", "recent_reorder_rate", "basket_jaccard_mean"),
    "G5": ("daytime_order_share", "hour_concentration", "weekday_concentration"),
}
FEATURES = tuple(name for group in FEATURE_GROUPS.values() for name in group)
LOG_FEATURES = ("mean_basket", "distinct_products", "basket_iqr")
SIGNED_LOG_FEATURES = ("basket_size_trend",)


def transform_raw_features(table: pd.DataFrame) -> pd.DataFrame:
    """Apply the locked E3 transforms without fitting any learned parameters."""
    missing = set(FEATURES) - set(table.columns)
    if missing:
        raise ValueError(f"Missing Full12 columns: {sorted(missing)}")
    values = table.loc[:, FEATURES].astype("float64").copy()
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Full12 features must be finite; no imputation is authorized.")
    if values.loc[:, LOG_FEATURES].lt(0).any().any():
        raise ValueError("E3 log1p inputs must be nonnegative.")
    values.loc[:, LOG_FEATURES] = np.log1p(values.loc[:, LOG_FEATURES])
    trend = values["basket_size_trend"]
    values["basket_size_trend"] = np.sign(trend) * np.log1p(np.abs(trend))
    return values


def fit_inner_scaler(
    table: pd.DataFrame, fit_ids: Sequence[int]
) -> tuple[pd.DataFrame, StandardScaler]:
    """Fit E3 StandardScaler on inner-fit users and transform only the declared rows."""
    if not table.index.is_unique or len(set(fit_ids)) != len(fit_ids):
        raise ValueError("Feature rows and fit IDs must be unique.")
    fit_index = pd.Index(fit_ids)
    if len(fit_index.difference(table.index)):
        raise ValueError("Every inner-fit ID must be present in the feature table.")
    transformed = transform_raw_features(table)
    scaler = StandardScaler().fit(transformed.loc[fit_index].to_numpy(dtype="float64"))
    scaled = pd.DataFrame(
        scaler.transform(transformed.to_numpy(dtype="float64")),
        index=table.index,
        columns=FEATURES,
        dtype="float64",
    )
    return scaled, scaler


def group_weights(
    selected: Sequence[str], alpha: float, policy: str = "rebalanced"
) -> dict[str, float]:
    """Return Full12 frozen or selected-feature rebalanced per-column weights."""
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(FEATURES):
        raise ValueError("Selected features must be a unique, nonempty Full12 subset.")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one.")
    if policy not in {"frozen_full12", "rebalanced"}:
        raise ValueError("policy must be 'frozen_full12' or 'rebalanced'.")

    weights: dict[str, float] = {}
    for members in FEATURE_GROUPS.values():
        active = [name for name in members if name in selected]
        if not active:
            continue
        denominator = len(members) if policy == "frozen_full12" else len(active)
        weight = denominator ** (-alpha / 2)
        weights.update(dict.fromkeys(active, weight))
    return {name: weights[name] for name in selected}


def apply_group_weights(
    scaled: pd.DataFrame,
    selected: Sequence[str],
    alpha: float,
    policy: str = "rebalanced",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Select scaled columns and apply group weights without a second scaling step."""
    if set(scaled.columns) != set(FEATURES):
        raise ValueError("Expected the complete, inner-scaled Full12 matrix.")
    weights = group_weights(selected, alpha, policy)
    result = scaled.loc[:, selected].astype("float64").copy()
    for name, weight in weights.items():
        result[name] *= weight
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Weighted feature matrix must be finite.")
    return result, weights
