"""Train-only descriptive summaries for windows and shopping-style candidates."""

from itertools import combinations

import numpy as np
import pandas as pd

NEW_FEATURES = (
    "gap_iqr",
    "basket_iqr",
    "basket_size_trend",
    "basket_jaccard_mean",
    "daytime_order_share",
    "hour_concentration",
    "weekday_concentration",
)
TRANSFORMS = {"gap_iqr": "log1p", "basket_iqr": "log1p", "basket_size_trend": "signed_log1p"}
QUANTILES = {
    "min": 0.0,
    "p01": 0.01,
    "q1": 0.25,
    "median": 0.5,
    "q3": 0.75,
    "p99": 0.99,
    "max": 1.0,
}


def _describe(values: pd.Series) -> dict[str, float | int]:
    valid = values.dropna()
    result = {"n": len(valid)}
    result.update({name: valid.quantile(q) for name, q in QUANTILES.items()})
    return result


def describe_style_features(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize all supplied columns; compare transforms without changing inputs."""
    if table.empty or not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError("Feature diagnostics require nonempty finite values.")
    rows, transformations = [], []
    for name, values in table.items():
        q1, q3 = values.quantile([0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        rows.append(
            {
                "feature": name,
                **_describe(values),
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "skewness": values.skew(),
                "excess_kurtosis": values.kurt(),
                "tukey_lower_fence": lower,
                "tukey_upper_fence": upper,
                "tukey_outlier_share": (values.lt(lower) | values.gt(upper)).mean(),
                "zero_share": values.eq(0).mean(),
                "one_share": values.eq(1).mean(),
                "negative_share": values.lt(0).mean(),
                "positive_share": values.gt(0).mean(),
            }
        )
        if name in TRANSFORMS:
            if TRANSFORMS[name] == "log1p":
                if values.lt(0).any():
                    raise ValueError("IQR values cannot be negative.")
                changed = np.log1p(values)
            else:
                changed = np.sign(values) * np.log1p(np.abs(values))
            transformations.append(
                {
                    "feature": name,
                    "transform": TRANSFORMS[name],
                    "raw_skewness": values.skew(),
                    "transformed_skewness": changed.skew(),
                    "raw_excess_kurtosis": values.kurt(),
                    "transformed_excess_kurtosis": changed.kurt(),
                    **{f"raw_{k}": v for k, v in _describe(values).items()},
                    **{f"transformed_{k}": v for k, v in _describe(changed).items()},
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(transformations)


def summarize_recent_windows(
    windows: pd.DataFrame,
    features: pd.DataFrame,
    long_minimum: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train window rows, two-cohort summaries and pairwise window correlations."""
    if (
        windows.index.names != ["user_id", "window"]
        or not windows.index.is_unique
        or not features.index.is_unique
        or windows.empty
    ):
        raise ValueError("Expected a unique nonempty customer-by-window grid.")
    users = windows.index.get_level_values("user_id").unique()
    n_windows = windows.index.get_level_values("window").nunique()
    if (
        len(users.difference(features.index))
        or len(features.index.difference(users))
        or not windows.groupby(level="user_id").size().eq(n_windows).all()
    ):
        raise ValueError("The customer-by-window grid must cover every customer at every W.")
    train = features.loc[features["split"].eq("train"), ["n_orders", "reorder_rate"]].copy()
    if train.empty:
        raise ValueError("A nonempty train split is required.")
    train["eligible_orders"] = train["n_orders"] - 1
    data = windows.join(train, on="user_id", how="inner").copy()
    data["absolute_global_difference"] = (data["recent_reorder_rate"] - data["reorder_rate"]).abs()
    w_values = data.index.get_level_values("window")
    data["full_window"] = data["eligible_orders"].ge(w_values)
    data["structural_equality"] = data["eligible_orders"].le(w_values)
    data["equals_global"] = np.isclose(
        data["recent_reorder_rate"],
        data["reorder_rate"],
        rtol=0,
        atol=1e-12,
    )
    if not data.loc[data["structural_equality"], "equals_global"].all():
        raise ValueError("Full-history windows must equal the global eligible-order rate.")
    rows, correlations = [], []
    cohorts = {
        "all_train": data,
        f"eligible_ge_{long_minimum}": data.loc[data["eligible_orders"].ge(long_minimum)],
    }
    for cohort, subset in cohorts.items():
        for window, group in subset.groupby(level="window", sort=True):
            row = {
                "cohort": cohort,
                "window": window,
                "n_customers": len(group),
                "full_window_share": group["full_window"].mean(),
                "structural_equality_share": group["structural_equality"].mean(),
                "equality_share": group["equals_global"].mean(),
                "capped_gap_share": group["has_capped_gap"].mean(),
                "spearman_recent_global": group["recent_reorder_rate"].corr(
                    group["reorder_rate"], method="spearman"
                )
                if len(group) > 1
                else np.nan,
            }
            for name in (
                "n_recent_orders",
                "window_items",
                "span_days_recorded",
                "absolute_global_difference",
                "delete_one_sensitivity",
            ):
                row.update({f"{name}_{k}": v for k, v in _describe(group[name]).items()})
            rows.append(row)
        wide = subset["recent_reorder_rate"].unstack("window")
        for left, right in combinations(wide.columns, 2):
            correlations.append(
                {
                    "cohort": cohort,
                    "window_left": left,
                    "window_right": right,
                    "n_customers": len(wide),
                    "spearman": wide[left].corr(wide[right], method="spearman")
                    if len(wide) > 1
                    else np.nan,
                    "median_absolute_difference": (wide[left] - wide[right]).abs().median(),
                    "equality_share": np.isclose(
                        wide[left], wide[right], rtol=0, atol=1e-12
                    ).mean(),
                }
            )
    return data, pd.DataFrame(rows), pd.DataFrame(correlations)
