"""Complete selection measurements from Tier1 artifacts without new clustering fits."""

from __future__ import annotations

import gc
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

import run_full12_weighting_pilot as pilot
from full12_tier1_engine import load_completed, load_context, read_json
from full12_weighting_io import checksum, read_train_features
from full12_weighting_runtime import ProcessTreePeak
from instacart_mining.weighting.feature_spaces import (
    FEATURE_GROUPS,
    FEATURES,
    transform_raw_features,
)
from instacart_mining.weighting.selection import (
    centered_ranks,
    group_pca,
    pareto_mask,
    rank_correlation,
    variance_partition,
)
from style_experiment_io import code_checksum, save_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/full12_feature_weighting/selection"
OBJECTIVES = {
    "scoring_R0.silhouette_mean": "max",
    "scoring_R1.silhouette_mean": "max",
    "history_eta_squared_log1p_n_orders": "min",
    "feature_count": "min",
    "min_cluster_pct_inner_screen": "max",
}


def correlations_and_pca(context: dict, raw: pd.DataFrame) -> None:
    """Measure correlations and PCA only on the frozen inner-fit customers."""
    fit_raw = raw.loc[context["ids"]["fit"]].drop(columns="split")
    transformed = transform_raw_features(fit_raw)
    frames = {"raw": fit_raw, "E3": transformed.join(fit_raw.drop(columns=list(FEATURES)))}
    for name, table in frames.items():
        for method in ("pearson", "spearman"):
            table.corr(method=method).to_csv(OUTPUT / f"correlation_{name}_{method}.csv")
    scaled = pd.DataFrame(context["matrices"]["fit"], columns=FEATURES)
    variance, loadings = [], []
    for group, features in FEATURE_GROUPS.items():
        ratios, coefficients = group_pca(scaled.loc[:, features], group)
        variance.append(ratios)
        loadings.append(coefficients)
    pd.concat(variance).to_csv(OUTPUT / "intragroup_pca_variance.csv", index=False)
    pd.concat(loadings).to_csv(OUTPUT / "intragroup_pca_loadings.csv", index=False)


def group_measurements(context: dict, rows: dict, labels: dict) -> None:
    """Measure all 25 subsets against their own full group on all fixed sample pairs."""
    geometry_rows, result = [], []
    sample = context["matrices"]["sample"]
    positions = context["positions"]
    for group, names in FEATURE_GROUPS.items():
        full_values = sample[:, [FEATURES.index(f) for f in names]]
        full_ranks = centered_ranks(pdist(full_values))
        full_baselines = {
            spec["k"]: spec
            for spec in context["runs"]
            if spec["stage"] == "A3" and spec["features"] == list(names)
        }
        specs = [
            spec
            for spec in context["runs"]
            if spec["stage"] == "A3" and set(spec["features"]).issubset(names)
        ]
        unique = {spec["feature_set_id"]: spec for spec in specs}
        for subset in unique.values():
            values = sample[:, [FEATURES.index(f) for f in subset["features"]]]
            correlation = (
                1.0
                if subset["features"] == list(names)
                else rank_correlation(full_ranks, centered_ranks(pdist(values)))
            )
            geometry_rows.append(
                {
                    "group": group,
                    "feature_set_id": subset["feature_set_id"],
                    "features": ";".join(subset["features"]),
                    "distance_spearman": correlation,
                    "n_customers": len(sample),
                    "n_pairs": len(sample) * (len(sample) - 1) // 2,
                    "singleton_group": len(names) == 1,
                }
            )
        del full_ranks
        with TemporaryDirectory(prefix="group-", dir=OUTPUT) as temporary:
            path = Path(temporary) / "distance.npy"
            pilot._write_distance_matrix(path, full_values)
            distance = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                for spec in specs:
                    lab = labels[spec["run_id"]]
                    base = labels[full_baselines[spec["k"]]["run_id"]]
                    measured = pilot._silhouette_values(distance, lab[positions])
                    base_s = rows[full_baselines[spec["k"]]["run_id"]]["native"]["silhouette_mean"]
                    result.append(
                        {
                            "group": group,
                            "run_id": spec["run_id"],
                            "feature_set_id": spec["feature_set_id"],
                            "k": spec["k"],
                            "features": ";".join(spec["features"]),
                            "full_group_silhouette": measured["silhouette_mean"],
                            "delta_silhouette_to_full_group": measured["silhouette_mean"] - base_s,
                            "DBI_full_group": pilot._davies_bouldin(full_values, lab[positions]),
                            "ARI_full_group": adjusted_rand_score(base, lab),
                            "eta_history": rows[spec["run_id"]][
                                "history_eta_squared_log1p_n_orders"
                            ],
                        }
                    )
            finally:
                distance._mmap.close()
        print(f"Measured group {group}: {len(unique)} subsets, {len(specs)} partitions", flush=True)
        gc.collect()
    pd.DataFrame(geometry_rows).to_csv(OUTPUT / "intragroup_geometry.csv", index=False)
    pd.DataFrame(result).to_csv(OUTPUT / "intragroup_metrics.csv", index=False)


def common_pair_measurements(context: dict, rows: dict, labels: dict) -> None:
    """Evaluate each Full12 baseline on the exact W0 columns of its paired ablation."""
    specs = [
        spec
        for spec in context["runs"]
        if spec["stage"] in {"B2_LOFO", "B2_LOGO", "B2_extra", "B2_GMM_global"}
    ]
    result = []
    baselines = {
        (spec["algorithm"], spec["k"], spec["covariance_type"]): spec
        for spec in context["runs"]
        if spec["label"] == "Full12_W0"
    }
    for number, feature_set in enumerate(sorted({spec["feature_set_id"] for spec in specs}), 1):
        group = [spec for spec in specs if spec["feature_set_id"] == feature_set]
        sample = context["matrices"]["sample"][:, [FEATURES.index(f) for f in group[0]["features"]]]
        with TemporaryDirectory(prefix="common-", dir=OUTPUT) as temporary:
            path = Path(temporary) / "distance.npy"
            pilot._write_distance_matrix(path, sample)
            distance = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                for spec in group:
                    base = baselines[spec["algorithm"], spec["k"], spec["covariance_type"]]
                    a, b = rows[spec["run_id"]], rows[base["run_id"]]
                    base_labels = labels[base["run_id"]][context["positions"]]
                    base_s = pilot._silhouette_values(distance, base_labels)["silhouette_mean"]
                    result.append(
                        {
                            "run_id": spec["run_id"],
                            "baseline_id": base["run_id"],
                            "label": spec["label"],
                            "algorithm": spec["algorithm"],
                            "k": spec["k"],
                            "covariance_type": spec["covariance_type"],
                            "common_features": ";".join(spec["features"]),
                            "baseline_s_common": base_s,
                            "ablation_s_common": a["native"]["silhouette_mean"],
                            "delta_s_common": a["native"]["silhouette_mean"] - base_s,
                            "delta_DBI_common": a["DBI_native"]
                            - pilot._davies_bouldin(sample, base_labels),
                            "delta_s_R0": a["scoring_R0"]["silhouette_mean"]
                            - b["scoring_R0"]["silhouette_mean"],
                            "delta_s_R1": a["scoring_R1"]["silhouette_mean"]
                            - b["scoring_R1"]["silhouette_mean"],
                            "delta_eta_history": a["history_eta_squared_log1p_n_orders"]
                            - b["history_eta_squared_log1p_n_orders"],
                            "ARI_to_same_k_baseline": adjusted_rand_score(
                                labels[spec["run_id"]], labels[base["run_id"]]
                            ),
                        }
                    )
            finally:
                distance._mmap.close()
        print(f"Measured common-pair space {number}/18", flush=True)
    pd.DataFrame(result).to_csv(OUTPUT / "feature_ablation_pairs.csv", index=False)


def profiles_and_fronts(context: dict, raw: pd.DataFrame, rows: dict, labels: dict) -> None:
    """Describe fixed-k global partitions and save separate same-k Pareto fronts."""
    table = pd.json_normalize(list(rows.values()))
    global_km = table.loc[table.algorithm.eq("KMeans") & ~table.stage.eq("A3")].copy()
    fronts = []
    for k, group in global_km.groupby("k"):
        group = group.copy()
        group["pareto"] = pareto_mask(group, OBJECTIVES)
        fronts.append(group)
    pd.concat(fronts).to_csv(OUTPUT / "global_pareto.csv", index=False)
    baseline = (
        global_km.loc[global_km.label.eq("Full12_W0")]
        .sort_values(
            ["scoring_R0.silhouette_mean", "scoring_R1.silhouette_mean", "k"],
            ascending=[False, False, True],
            kind="stable",
        )
        .iloc[0]
    )
    anchor = int(baseline.k)
    source = ROOT / "artifacts/customer_style_profiles.csv"
    feature_manifest = read_json(ROOT / "artifacts/customer_style_features_manifest.json")
    if checksum(source) != feature_manifest["outputs"][source.name]:
        raise ValueError("Profiling cache hash changed.")
    frames = []
    screen_ids = context["ids"]["screen"]
    for chunk in pd.read_csv(source, chunksize=50_000, float_precision="round_trip"):
        frames.append(chunk.loc[chunk.user_id.isin(screen_ids)])
    shares = pd.concat(frames).set_index("user_id").loc[screen_ids].drop(columns="split")
    original = raw.loc[screen_ids].drop(columns="split").join(shares)
    if not np.isfinite(original.to_numpy()).all():
        raise ValueError("Profiling data must be finite; no imputation is authorized.")
    reference = pd.DataFrame(context["matrices"]["screen"], index=screen_ids, columns=FEATURES)
    contribution, profile_rows = [], []
    for spec in context["runs"]:
        if spec["k"] != anchor or spec["stage"] == "A3":
            continue
        lab = labels[spec["run_id"]]
        bss = variance_partition(reference, lab)
        bss["run_id"] = spec["run_id"]
        contribution.append(bss)
        grouped = original.groupby(lab)
        quantiles = grouped.quantile([0.25, 0.5, 0.75])
        for cluster in np.unique(lab):
            summary = quantiles.loc[cluster]
            for name in original.columns:
                profile_rows.append(
                    {
                        "run_id": spec["run_id"],
                        "cluster": int(cluster),
                        "feature": name,
                        "is_input": name in spec["features"],
                        "n": int(np.sum(lab == cluster)),
                        "q1": summary.loc[0.25, name],
                        "median": summary.loc[0.5, name],
                        "q3": summary.loc[0.75, name],
                    }
                )
    pd.concat(contribution).to_csv(OUTPUT / "feature_contribution.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(OUTPUT / "cluster_profiles.csv", index=False)
    save_json(
        OUTPUT / "anchor.json",
        {
            "k": anchor,
            "baseline_run_id": baseline.run_id,
            "rule": (
                "Full12 W0 max inner-screen S_R0, tie S_R1 then smaller k; exploratory anchor only"
            ),
            "selection_scope": "inner_screen",
            "business_min_cluster_threshold": None,
        },
    )


def main() -> None:
    """Run all remaining measurements with both clustering fit methods forbidden."""
    started = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    monitor = ProcessTreePeak()
    monitor.start()
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(1, user_api="blas"))
        stack.enter_context(threadpool_limits(4, user_api="openmp"))
        stack.enter_context(
            patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError("No fits"))
        )
        stack.enter_context(
            patch("sklearn.mixture.GaussianMixture.fit", side_effect=AssertionError("No fits"))
        )
        context = load_context(ROOT)
        audit = read_json(context["output"] / "pilot_compatibility.json")
        rows, labels = {}, {}
        for spec in context["runs"]:
            row, lab = load_completed(context, spec, audit)
            rows[spec["run_id"]], labels[spec["run_id"]] = row, lab
        train_ids = context["ids"]["fit"].append(context["ids"]["screen"])
        raw = read_train_features(ROOT / "artifacts/customer_style_features.csv", train_ids)
        correlations_and_pca(context, raw)
        group_measurements(context, rows, labels)
        common_pair_measurements(context, rows, labels)
        profiles_and_fronts(context, raw, rows, labels)
    resources = monitor.stop()
    save_json(
        OUTPUT / "measurement_manifest.json",
        {
            "status": "complete",
            "new_clustering_fits": 0,
            "PCA_group_fits": 5,
            "clustering_fit_methods_forbidden": True,
            "validation_evaluated": False,
            "test_evaluated": False,
            "tier2_started": False,
            "source_signature": context["signature"],
            "elapsed_seconds": perf_counter() - started,
            "process_tree_memory": resources,
            "geometry_pairs": "all unordered pairs of the fixed 5000 inner-screen scoring IDs",
            "code_hash": code_checksum(
                [
                    Path(__file__),
                    ROOT / "src/instacart_mining/weighting/selection.py",
                ]
            ),
            "outputs": {path.name: checksum(path) for path in OUTPUT.glob("*.csv")},
        },
    )
    print(f"Selection measurements complete in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
