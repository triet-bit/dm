"""Check whether the four-feature K-means baseline is reproduced by PC1 thresholds."""

import json
import tomllib
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

from eda_customers import load_prior_profiles
from instacart_mining.evaluation.engagement_diagnostics import (
    fit_pca_tables,
    partition_agreement,
    pc_between_cluster_shares,
    threshold_partition,
)
from instacart_mining.evaluation.kmeans_diagnostics import summarize_cluster_profiles
from instacart_mining.features.customer_scaling import scale_customer_features
from instacart_mining.visualization.engagement_diagnostics import plot_engagement_diagnostics

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Export train PCA and validation diagnostics without evaluating the test split."""
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    artifacts = ROOT / config["paths"]["artifacts_dir"]
    docs = ROOT / config["paths"]["docs_dir"]
    run_path = artifacts / "kmeans_search.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    source = ROOT / run["input"]
    features, seed = run["features"], run["seed"]
    with source.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != run["input_sha256"]:
            raise ValueError("Scaled features differ from the saved baseline.")
        handle.seek(0)
        table = pd.read_csv(handle, usecols=["user_id", "split", *features],
                            index_col="user_id", float_precision="round_trip")
    if not table.index.is_unique:
        raise ValueError("Customer IDs must be unique.")
    train = table.loc[table["split"].eq("train"), features]
    validation = table.loc[table["split"].eq("validation"), features]
    pca, coefficients, loadings, variance = fit_pca_tables(train)
    train_scores, validation_scores = pca.transform(train), pca.transform(validation)
    positions = np.random.RandomState(seed).permutation(len(validation))[
        :run["silhouette"]["sample_size"]
    ]
    sample = validation.iloc[positions]
    assignments = pd.DataFrame(validation_scores, index=validation.index, columns=loadings.columns)
    silhouette_data = pd.DataFrame(index=sample.index)
    labels_by_k, comparisons, standard_profiles = {}, [], []
    reference = {result["k"]: result for result in run["results"]}
    for k in (2, 3):
        model = KMeans(n_clusters=k, random_state=seed, **run["kmeans"]).fit(train)
        labels = model.predict(validation)
        if np.bincount(labels, minlength=k).tolist() != reference[k]["validation_cluster_counts"]:
            raise ValueError("Cluster counts differ from the saved baseline.")
        one_d, boundaries, centers = threshold_partition(
            train_scores[:, 0], validation_scores[:, 0], k, seed, run["kmeans"]["n_init"]
        )
        labels_by_k[k] = pd.Series(labels, index=validation.index, name="cluster")
        assignments[f"k{k}_cluster"] = labels
        assignments[f"k{k}_pc1_bin"] = one_d
        full_sil = silhouette_samples(sample, labels[positions])
        score_sil = silhouette_samples(sample, one_d[positions])
        if not np.isclose(full_sil.mean(), reference[k]["silhouette"], rtol=0, atol=1e-12):
            raise ValueError("Silhouette differs from the saved baseline.")
        silhouette_data[f"k{k}_full"] = full_sil
        silhouette_data[f"k{k}_pc1_bins"] = score_sil
        comparisons.append({
            "k": k, **partition_agreement(labels, one_d),
            "pc1_thresholds": boundaries.tolist(), "pc1_train_centers": centers.tolist(),
            "pc1_bin_counts": np.bincount(one_d, minlength=k).tolist(),
            "silhouette_full_4d": float(full_sil.mean()),
            "silhouette_pc1_bins_in_4d": float(score_sil.mean()),
            "paired_silhouette_delta_median": float(np.median(score_sil - full_sil)),
            "paired_silhouette_delta_q1_q3": np.quantile(score_sil - full_sil, [.25, .75]).tolist(),
            "train_between_cluster_ss_share_by_pc": pc_between_cluster_shares(
                train_scores, model.labels_
            ).tolist(),
        })
        for cluster in range(k):
            group = validation.loc[labels == cluster]
            for feature in features:
                q = group[feature].quantile([.25, .5, .75]).to_numpy()
                standard_profiles.append({"k": k, "cluster": cluster, "feature": feature,
                                          "q1": q[0], "median": q[1], "q3": q[2]})
    print("Baseline counts and Silhouette matched; loading prior-history profiles.", flush=True)
    data = ROOT / config["paths"]["data_dir"]
    orders = data / config["data"]["orders_file"]
    items = data / config["data"]["prior_items_file"]
    raw = load_prior_profiles(orders, items, include_order_count=True)
    rescaled = scale_customer_features(raw[features], train.index, run["log1p_features"])
    used_ids = train.index.union(validation.index)
    np.testing.assert_allclose(rescaled.loc[used_ids], table.loc[used_ids, features], atol=1e-12)
    profiles = pd.concat([
        summarize_cluster_profiles(raw, labels_by_k[k], k) for k in (2, 3)
    ])
    previous = pd.read_csv(artifacts / "kmeans_cluster_profiles.csv").set_index(["k", "cluster"])
    pd.testing.assert_frame_equal(
        profiles, previous, check_index_type=False, check_exact=False, rtol=1e-12, atol=1e-12
    )
    # Spearman is a descriptive association on the fixed validation cohort, not a latent test.
    correlations = raw.loc[validation.index, [*features, "n_orders"]].join(
        assignments[["PC1", "PC2"]]
    ).corr(method="spearman")
    standard_profiles = pd.DataFrame(standard_profiles)
    outputs = {
        "engagement_pca_coefficients.csv": coefficients,
        "engagement_pca_loadings.csv": loadings,
        "engagement_pca_variance.csv": variance,
        "engagement_cluster_profiles.csv": profiles,
        "engagement_standardized_profiles.csv": standard_profiles,
        "engagement_validation_assignments.csv": assignments,
        "engagement_silhouette_samples.csv": silhouette_data,
        "engagement_spearman.csv": correlations,
    }
    for name, frame in outputs.items():
        frame.to_csv(artifacts / name, index=name != "engagement_standardized_profiles.csv")
    figure_name = "fig_customer_engagement_diagnostics"
    fig = plot_engagement_diagnostics(loadings, variance, standard_profiles)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(docs / "figures" / f"{figure_name}.pdf")
    fig.savefig(docs / "figures" / f"{figure_name}.png", dpi=300)
    plt.close(fig)
    summary = {
        "inputs": [str(path.relative_to(ROOT)) for path in (run_path, source, orders, items)],
        "scaled_input_sha256": run["input_sha256"], "features": features,
        "log1p_features": run["log1p_features"], "scaler_fit_split": "train",
        "fit_customers": len(train), "evaluation_split": "validation",
        "evaluation_customers": len(validation), "test_evaluated": False,
        "silhouette_sample_customers": len(sample), "silhouette_space": "four scaled features",
        "seed": seed, "kmeans": run["kmeans"], "pca_solver": "full",
        "pca_mean": pca.mean_.tolist(),
        "pca_variance_ratio": variance["ratio"].tolist(),
        "loading_definition": "corr(training scaled feature, training PC score)",
        "coefficient_definition": "PC score = (scaled features - train PCA mean) @ coefficients",
        "pc_sign": "largest absolute coefficient is positive",
        "score_comparator": "PC1, with midpoint thresholds from 1D KMeans fit on train only",
        "inference": "Descriptive fixed-cohort diagnostics; no latent-factor hypothesis test",
        "comparisons": comparisons,
        "figure": {"name": figure_name, "width_mm": 183, "height_mm": 69,
                   "panels_per_row": 4, "png_dpi": 300,
                   "question": "Do PC1 threshold bins reproduce four-feature K-means partitions?"},
        "outputs": list(outputs),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
    }
    (docs / "customer_engagement_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
