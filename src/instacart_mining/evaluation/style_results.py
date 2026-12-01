"""Seed-paired feature ablations and descriptive initialization agreement."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


def _lookup(rows: list[dict], selected: dict, variant: str, seed: int) -> dict:
    matches = [
        r
        for r in rows
        if r["algorithm"] == selected["algorithm"]
        and r["k"] == selected["k"]
        and r["covariance_type"] == selected["covariance_type"]
        and r["variant"] == variant
        and r["seed"] == seed
    ]
    if len(matches) != 1 or matches[0]["status"] != "complete":
        raise ValueError("Each selected algorithm/variant/seed needs exactly one complete fit.")
    return matches[0]


def _agreement(labels: dict[str, np.ndarray], left: str, right: str) -> float:
    x, y = labels[left], labels[right]
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Paired labels must cover identical nonempty customer rows.")
    return float(adjusted_rand_score(x, y))


def summarize_ablations(rows: list[dict], labels: dict, chosen: dict) -> pd.DataFrame:
    """Compare each removal to the full model with exactly matching algorithm/k/cov/seed."""
    result = []
    for algorithm, selected in chosen.items():
        for variant in ("no_distinct", "no_concentration"):
            for seed in (42, 43, 44):
                baseline = _lookup(rows, selected, "full", seed)
                ablated = _lookup(rows, selected, variant, seed)
                key = f"silhouette_{variant}"
                left, right = baseline.get(key), ablated.get(key)
                result.append(
                    {
                        "algorithm": algorithm,
                        "variant": variant,
                        "seed": seed,
                        "k": selected["k"],
                        "covariance_type": selected["covariance_type"],
                        "baseline_id": baseline["id"],
                        "ablation_id": ablated["id"],
                        "common_reference_columns": 11 if variant == "no_distinct" else 10,
                        "baseline_silhouette": left,
                        "ablation_silhouette": right,
                        "delta_silhouette": right - left
                        if left is not None and right is not None
                        else None,
                        "ari_to_full": _agreement(labels, baseline["id"], ablated["id"]),
                        "baseline_eta_squared": baseline["history_eta_squared"],
                        "ablation_eta_squared": ablated["history_eta_squared"],
                        "delta_eta_squared": ablated["history_eta_squared"]
                        - baseline["history_eta_squared"],
                        "baseline_min_cluster_pct": baseline["min_cluster_pct"],
                        "ablation_min_cluster_pct": ablated["min_cluster_pct"],
                        "baseline_converged": baseline["converged"],
                        "ablation_converged": ablated["converged"],
                    }
                )
    return pd.DataFrame(result)


def summarize_initialization(rows: list[dict], labels: dict, chosen: dict) -> pd.DataFrame:
    """Return three pairwise ARIs per algorithm/variant; these pairs are dependent."""
    result = []
    for algorithm, selected in chosen.items():
        for variant in ("full", "no_distinct", "no_concentration"):
            for left, right in combinations((42, 43, 44), 2):
                first = _lookup(rows, selected, variant, left)
                second = _lookup(rows, selected, variant, right)
                result.append(
                    {
                        "algorithm": algorithm,
                        "variant": variant,
                        "seed_left": left,
                        "seed_right": right,
                        "ari": _agreement(labels, first["id"], second["id"]),
                        "left_converged": first["converged"],
                        "right_converged": second["converged"],
                    }
                )
    return pd.DataFrame(result)


def profile_style_run(raw: pd.DataFrame, labels: np.ndarray, row: dict) -> pd.DataFrame:
    """Describe all original-unit input, profiling and context values by validation cluster."""
    if len(raw) != len(labels) or not raw.index.is_unique:
        raise ValueError("Profile rows must align with the saved validation labels.")
    g = raw.groupby(labels)
    parts = []
    for cluster in range(row["k"]):
        n = int(np.sum(labels == cluster))
        if n:
            group = g.get_group(cluster)
            stats = group.quantile([0.25, 0.5, 0.75]).T
            mean = group.mean()
        else:
            stats = pd.DataFrame(np.nan, index=raw.columns, columns=[0.25, 0.5, 0.75])
            mean = pd.Series(np.nan, index=raw.columns)
        for name in raw:
            parts.append(
                {
                    "run_id": row["id"],
                    "algorithm": row["algorithm"],
                    "variant": row["variant"],
                    "seed": row["seed"],
                    "k": row["k"],
                    "cluster": cluster,
                    "feature": name,
                    "is_input": name in row["features"],
                    "n_customers": n,
                    "share_pct": 100 * n / len(labels),
                    "mean": mean[name],
                    "q1": stats.loc[name, 0.25],
                    "median": stats.loc[name, 0.5],
                    "q3": stats.loc[name, 0.75],
                }
            )
    return pd.DataFrame(parts)
