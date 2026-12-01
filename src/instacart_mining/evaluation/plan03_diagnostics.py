"""Fit-free Compact Plan 03 diagnostics on explicitly aligned validation rows."""

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, pairwise_distances

from instacart_mining.evaluation.gmm_comparison import posterior_diagnostics


def _aligned(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, labels = np.asarray(x, dtype=float), np.asarray(labels)
    if x.ndim != 2 or len(x) != len(labels) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite matrix aligned with labels.")
    return x, labels


def silhouette_diagnostics(
    x: np.ndarray, labels: np.ndarray, user_ids: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute exact a/b, singleton flags, summaries and row-normalized overlap."""
    x, labels = _aligned(x, labels)
    unique, counts = np.unique(labels, return_counts=True)
    ids = np.arange(len(x)) if user_ids is None else np.asarray(user_ids)
    if len(ids) != len(x) or len(np.unique(ids)) != len(ids):
        raise ValueError("IDs must be distinct and aligned.")
    samples = pd.DataFrame({"user_id": ids, "cluster": labels})
    samples["singleton"] = np.isin(labels, unique[counts == 1])
    samples[["a", "b", "silhouette"]] = np.nan
    samples["nearest_other_cluster"] = None
    valid = 1 < len(unique) < len(x)
    if valid:
        distance = pairwise_distances(x)
        np.fill_diagonal(distance, 0)
        for i, label in enumerate(labels):
            same = labels == label
            a = distance[i, same].sum() / (same.sum() - 1) if same.sum() > 1 else 0
            others = [(distance[i, labels == c].mean(), c) for c in unique if c != label]
            b, other = min(others, key=lambda item: item[0])
            score = (b - a) / max(a, b) if max(a, b) > 0 and same.sum() > 1 else 0
            samples.loc[i, ["a", "b", "silhouette", "nearest_other_cluster"]] = (
                a, b, score, other,
            )
    summaries = []
    for label, group in samples.groupby("cluster", sort=True):
        s = group.silhouette
        summaries.append({
            "cluster": label, "n": len(group), "mean": s.mean(), "median": s.median(),
            "q1": s.quantile(.25), "q3": s.quantile(.75),
            "iqr": s.quantile(.75) - s.quantile(.25),
            "negative_pct": 100 * (s < 0).mean() if valid else np.nan,
            "zero_to_point_one_pct": 100 * s.between(0, .1).mean() if valid else np.nan,
            "overall_mean": samples.silhouette.mean(),
        })
    overlap = []
    if valid:
        for label, group in samples.groupby("cluster", sort=True):
            for other in unique:
                n = int((group.nearest_other_cluster == other).sum())
                overlap.append({"cluster": label, "nearest_other_cluster": other, "n": n,
                                "row_fraction": n / len(group),
                                "negative_pct": 100 * (group.silhouette < 0).mean()})
    return samples, pd.DataFrame(summaries), pd.DataFrame(overlap)


def feature_discrimination(
    x: np.ndarray, labels: np.ndarray, feature_names: list[str],
    groups: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Return descriptive per-feature BSS/TSS, eta squared and group BSS shares."""
    x, labels = _aligned(x, labels)
    if len(feature_names) != x.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names must uniquely describe ordered columns.")
    mean = x.mean(axis=0)
    tss = np.square(x - mean).sum(axis=0)
    bss = sum((labels == c).sum() * np.square(x[labels == c].mean(axis=0) - mean)
              for c in np.unique(labels))
    eta = np.divide(bss, tss, out=np.full_like(tss, np.nan), where=tss > 0)
    share = bss / bss.sum() if bss.sum() > 0 else np.full_like(bss, np.nan)
    result = pd.DataFrame({"feature": feature_names, "bss": bss, "tss": tss,
                           "eta_squared": eta, "bss_share": share})
    result["group"] = [groups.get(f, "ungrouped") if groups else "ungrouped"
                       for f in feature_names]
    result["group_bss_share"] = result.groupby("group").bss_share.transform(
        lambda values: values.sum(min_count=1)
    )
    return result


def history_eta_squared(n_orders: np.ndarray, labels: np.ndarray) -> float:
    """Return log1p history eta squared; constant histories remain undefined."""
    orders = np.asarray(n_orders, dtype=float)
    if (orders < 0).any():
        raise ValueError("Order counts cannot be negative.")
    return float(feature_discrimination(np.log1p(orders)[:, None], labels, ["history"])
                 .eta_squared.iloc[0])


def posterior_summary(posterior: np.ndarray) -> dict[str, float]:
    """Summarize confidence, normalized entropy and first/second probability margin."""
    diagnostics = posterior_diagnostics(posterior)
    sorted_p = np.sort(posterior, axis=1)
    diagnostics["probability_margin"] = sorted_p[:, -1] - sorted_p[:, -2]
    result = {f"{name}_{stat}": float(operation(values))
              for name, values in diagnostics.items()
              for stat, operation in (("mean", np.mean), ("median", np.median),
                                      ("q1", lambda v: np.quantile(v, .25)),
                                      ("q3", lambda v: np.quantile(v, .75)))}
    result.update({f"max_probability_below_{threshold}_pct":
                   float(100 * (diagnostics["max_probability"] < threshold).mean())
                   for threshold in (.6, .8)})
    return result


def covariance_diagnostics(model: Any, posterior: np.ndarray | None = None) -> pd.DataFrame:
    """Expand all sklearn covariance geometries and report eigenvalue validity."""
    k, dimensions = model.means_.shape
    rows = []
    weights_valid = bool(np.isfinite(model.weights_).all()
                         and (model.weights_ >= 0).all() and np.isclose(model.weights_.sum(), 1))
    if posterior is not None:
        posterior_diagnostics(posterior)
        if posterior.shape[1] != k:
            raise ValueError("Posterior width differs from fitted component count.")
    for component in range(k):
        cov = model.covariances_
        if model.covariance_type == "spherical":
            matrix = np.eye(dimensions) * cov[component]
        elif model.covariance_type == "diag":
            matrix = np.diag(cov[component])
        elif model.covariance_type == "tied":
            matrix = cov
        elif model.covariance_type == "full":
            matrix = cov[component]
        else:
            raise ValueError("Unknown covariance geometry.")
        finite = bool(np.isfinite(matrix).all())
        eig = np.linalg.eigvalsh(matrix) if finite else np.full(dimensions, np.nan)
        minimum, maximum = float(eig.min()), float(eig.max())
        valid = finite and np.allclose(matrix, matrix.T) and minimum > 0
        rows.append({"component": component, "weight": float(model.weights_[component]),
                     "weights_valid": weights_valid, "covariance_valid": bool(valid),
                     "min_eigenvalue": minimum, "max_eigenvalue": maximum,
                     "condition_number": maximum / minimum if minimum > 0 else np.inf,
                     "effective_size": float(posterior[:, component].sum())
                     if posterior is not None else np.nan,
                     "converged": bool(model.converged_),
                     "finite_lower_bound": bool(np.isfinite(model.lower_bound_)),
                     "pass": bool(valid and weights_valid and model.converged_
                                  and np.isfinite(model.lower_bound_))})
    return pd.DataFrame(rows)


def hyperparameter_sensitivity(
    grid: pd.DataFrame, model_ids: list[str] | None = None,
    labels: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Read adjacent k and same-k covariance comparisons; never fit new models."""
    rows = []
    for left, right in combinations(grid.to_dict("records"), 2):
        if model_ids and left["model_id"] not in model_ids and right["model_id"] not in model_ids:
            continue
        if left["rep_id"] != right["rep_id"] or left["algorithm"] != right["algorithm"]:
            continue
        same_cov = left.get("covariance_type") == right.get("covariance_type")
        if not ((same_cov and abs(left["k"] - right["k"]) == 1)
                or (not same_cov and left["k"] == right["k"])):
            continue
        row = {"model_id": left["model_id"], "comparison_id": right["model_id"],
               "rep_id": left["rep_id"], "k": left["k"], "comparison_k": right["k"]}
        for metric in ("silhouette_reference", "history_eta_squared", "min_cluster_pct",
                       "train_bic"):
            a, b = left.get(metric), right.get(metric)
            row[f"delta_{metric}"] = float(b - a) if a is not None and b is not None else None
        if labels and left["model_id"] in labels and right["model_id"] in labels:
            row["ari"] = adjusted_rand_score(labels[left["model_id"]], labels[right["model_id"]])
        rows.append(row)
    return pd.DataFrame(rows)


def validate_shortlist(
    shortlist: dict, grid: pd.DataFrame, baseline_rep_id: str,
) -> list[dict]:
    """Require an explicit reviewed <=3-model shortlist including the baseline."""
    models = shortlist.get("models", [])
    if shortlist.get("approved") is not True or not 1 <= len(models) <= 3:
        raise ValueError("An approved shortlist of one to three models is required.")
    records = {row["model_id"]: row for row in grid.to_dict("records")}
    if len({m["model_id"] for m in models}) != len(models):
        raise ValueError("Duplicate shortlist models.")
    selected = []
    for model in models:
        record = records.get(model["model_id"])
        if not record or record.get("status") != "complete" or not record.get("converged"):
            raise ValueError("Shortlist refers to missing, failed or unconverged model.")
        if not model.get("rationale") or "caveats" not in model:
            raise ValueError("Shortlist requires rationale and caveats.")
        selected.append({**record, **model})
    if baseline_rep_id not in {record["rep_id"] for record in selected}:
        raise ValueError("Shortlist must include the official baseline representation.")
    return selected


def generate_report(grid: pd.DataFrame, shortlist: dict | None = None) -> str:
    """Render factual results, retaining failures and undefined scores."""
    columns = [c for c in ("model_id", "rep_id", "algorithm", "k", "covariance_type",
                           "status", "converged", "silhouette_reference",
                           "history_eta_squared", "min_cluster_pct", "train_bic")
               if c in grid]
    lines = ["# Plan 03 — Algorithm grid", "", f"Recorded runs: {len(grid)}.", "",
             "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for record in grid[columns].to_dict("records"):
        lines.append("| " + " | ".join(str(record[c]).replace("|", "\\|") for c in columns) + " |")
    lines += ["", "Validation is used for model selection. Test data remain locked.",
              "Native metrics are specific to each representation geometry.",
              "AIC/BIC comparisons apply only within the same representation and likelihood."]
    if shortlist:
        lines += ["", f"Shortlist approval: {shortlist.get('approved', False)}."]
    return "\n".join(lines) + "\n"


def centroid_margin(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return second-minus-first nearest centroid distance, not a general boundary distance."""
    x = np.asarray(x, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if (x.ndim != 2 or centers.ndim != 2 or centers.shape[0] < 2
            or x.shape[1] != centers.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(centers).all()):
        raise ValueError("Finite aligned data and at least two centers are required.")
    distances = np.sort(pairwise_distances(x, centers), axis=1)
    return distances[:, 1] - distances[:, 0]


def pareto_candidates(
    grid: pd.DataFrame, objectives: dict[str, str],
) -> pd.DataFrame:
    """Flag nondominated rows using explicitly named comparable metric objectives."""
    if not objectives or any(direction not in {"min", "max"} for direction in objectives.values()):
        raise ValueError("Provide explicit min/max objectives in compatible reference spaces.")
    values = grid[list(objectives)].to_numpy(dtype=float)
    signs = np.array([1 if direction == "min" else -1 for direction in objectives.values()])
    values = values * signs
    finite = np.isfinite(values).all(axis=1)
    flags = np.zeros(len(grid), dtype=bool)
    for i in np.flatnonzero(finite):
        dominance = np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        flags[i] = not np.any(dominance & finite)
    result = grid.copy()
    result["pareto_eligible"] = finite
    result["pareto_nondominated"] = flags
    return result
