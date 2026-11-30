"""Explicit adaptive candidates and conditional five-slot confirmation policy."""

from __future__ import annotations

import pandas as pd

from instacart_mining.weighting.feature_spaces import FEATURES
from instacart_mining.weighting.selection import pareto_mask

OBJECTIVES = {
    "scoring_R0.silhouette_mean": "max",
    "scoring_R1.silhouette_mean": "max",
    "history_eta_squared_log1p_n_orders": "min",
    "feature_count": "min",
    "min_cluster_pct_inner_screen": "max",
}
EPSILON = 1e-12


def adaptive_candidates() -> list[dict]:
    """Return 20 hypothesis-driven feature sets, including four cached matched controls."""
    core = {
        "mean_gap",
        "gap_iqr",
        "mean_basket",
        "basket_iqr",
        "distinct_products",
        "basket_jaccard_mean",
        "daytime_order_share",
    }
    full = set(FEATURES)
    definitions = [
        (
            core,
            "Core7",
            "Two rhythm/two basket features; Jaccard repetition and daytime timing anchor",
        ),
        (core | {"basket_size_trend"}, "Core + trend", "Trend adds information beyond mean/IQR"),
        (core | {"reorder_rate"}, "Core + reorder", "Long-history reorder adds to basket overlap"),
        (core | {"recent_reorder_rate"}, "Core + recent", "Recent reorder adds to basket overlap"),
        (
            core | {"hour_concentration"},
            "Core + hour concentration",
            "Hourly concentration adds to daytime",
        ),
        (
            core | {"weekday_concentration"},
            "Core + day concentration",
            "Day concentration adds to daytime",
        ),
        (
            core | {"reorder_rate", "recent_reorder_rate"},
            "Core + both rates",
            "Joint versus single reorder rates",
        ),
        (
            core | {"hour_concentration", "weekday_concentration"},
            "Core + both concentrations",
            "Joint schedule concentration",
        ),
        (
            core | {"basket_size_trend", "reorder_rate", "recent_reorder_rate"},
            "Full12 minus concentrations",
            "Matched broad-background concentration control",
        ),
        (
            core - {"distinct_products"},
            "Core minus diversity",
            "Cumulative diversity on the compact background",
        ),
        (
            core - {"mean_gap"},
            "Core minus mean gap",
            "Mean frequency versus irregularity on a fixed background",
        ),
        (core - {"gap_iqr"}, "Core minus gap IQR", "Irregularity beyond mean frequency"),
        (core - {"basket_iqr"}, "Core minus basket IQR", "Basket variability beyond mean size"),
        (
            full - {"reorder_rate", "recent_reorder_rate"},
            "Full minus both rates",
            "Remove duplicate rates while retaining Jaccard",
        ),
        (
            full - {"reorder_rate", "recent_reorder_rate", "mean_gap"},
            "Full minus rates and mean gap",
            "Combined frequency/rate history association",
        ),
        (
            full - {"recent_reorder_rate", "basket_size_trend"},
            "Full minus recent and trend",
            "Joint horizon-sensitive features on the broad background",
        ),
        (
            full - {"recent_reorder_rate", "hour_concentration", "weekday_concentration"},
            "Full minus recent and concentrations",
            "Joint rate/schedule history association",
        ),
        (
            full - {"distinct_products", "hour_concentration", "weekday_concentration"},
            "Full minus diversity and concentrations",
            "Existing cumulative/schedule matched control",
        ),
    ]
    definitions += [
        (
            full - {"recent_reorder_rate"},
            "Full minus recent",
            "Cached strongest R0 single-rate ablation at anchor k",
        ),
        (
            full - {"reorder_rate"},
            "Full minus reorder",
            "Cached alternate single-rate ablation at anchor k",
        ),
    ]
    result = [
        {
            "id": f"A{i:02d}",
            "name": name,
            "features": [f for f in FEATURES if f in selected],
            "question": question,
        }
        for i, (selected, name, question) in enumerate(definitions, 1)
    ]
    if len(result) > 20 or len({tuple(row["features"]) for row in result}) != len(result):
        raise ValueError("Adaptive candidates must be unique and stay within the twenty-set cap.")
    return result


def eligible(table: pd.DataFrame, anchor: int) -> pd.DataFrame:
    """Keep finite, converged fixed-k partitions with no empty clusters."""
    selected = table.loc[table.k.eq(anchor) & table.converged.eq(True)].copy()
    if "status" in selected:
        selected = selected.loc[selected.status.eq("complete")]
    selected = selected.loc[selected.min_cluster_pct_inner_screen.gt(0)]
    selected = selected.dropna(subset=list(OBJECTIVES))
    if len(selected):
        import numpy as np

        selected = selected.loc[np.isfinite(selected.loc[:, list(OBJECTIVES)]).all(axis=1)]
    return selected


def choose_representative(table: pd.DataFrame, anchor: int) -> pd.Series:
    """Choose the equal-group-reference challenger from the fixed-k Representative5 front."""
    selected = eligible(table.loc[table.stage.eq("B3_Representative5")], anchor)
    selected = selected.loc[pareto_mask(selected, OBJECTIVES)]
    return selected.sort_values(
        [
            "scoring_R1.silhouette_mean",
            "scoring_R0.silhouette_mean",
            "history_eta_squared_log1p_n_orders",
            "min_cluster_pct_inner_screen",
            "run_id",
        ],
        ascending=[False, False, True, False, True],
        kind="stable",
    ).iloc[0]


def choose_adaptive(table: pd.DataFrame, baseline: pd.Series, anchor: int) -> dict:
    """Resolve the adaptive role after screening without claiming statistical noninferiority."""
    selected = eligible(table, anchor)
    if selected.empty:
        raise ValueError("No eligible adaptive partition; review failed/undefined runs.")
    selected = selected.loc[pareto_mask(selected, OBJECTIVES)]
    q0, q1, history = (
        "scoring_R0.silhouette_mean",
        "scoring_R1.silhouette_mean",
        "history_eta_squared_log1p_n_orders",
    )
    dominates_baseline = (
        selected[q0].ge(baseline[q0] - EPSILON)
        & selected[q1].ge(baseline[q1] - EPSILON)
        & selected[history].le(baseline[history] + EPSILON)
        & (
            selected[q0].gt(baseline[q0] + EPSILON)
            | selected[q1].gt(baseline[q1] + EPSILON)
            | selected[history].lt(baseline[history] - EPSILON)
            | selected.feature_count.lt(baseline.feature_count)
        )
    )
    improved = selected.loc[dominates_baseline]
    if len(improved):
        chosen = improved.sort_values(
            ["feature_count", "min_cluster_pct_inner_screen", q0, q1, history, "alpha", "run_id"],
            ascending=[True, False, False, False, True, True, True],
            kind="stable",
        ).iloc[0]
        return {
            "adaptive_run_id": chosen.run_id,
            "observed_baseline_dominator": True,
            "primary_pair_input": "adaptive",
            "claim": "descriptive screening only",
        }
    chosen = selected.sort_values(
        [q0, q1, history, "feature_count", "min_cluster_pct_inner_screen", "alpha", "run_id"],
        ascending=[False, False, True, True, False, True, True],
        kind="stable",
    ).iloc[0]
    return {
        "adaptive_run_id": chosen.run_id,
        "observed_baseline_dominator": False,
        "primary_pair_input": "Full12_W0",
        "claim": "adaptive diagnostic; no superiority established",
    }
