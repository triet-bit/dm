"""Run the GMM grid and K-means reference on identical prior-history features."""

import json
import platform
import tomllib
from datetime import datetime
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from eda_customers import load_prior_profiles
from instacart_mining.evaluation.gmm_comparison import choose_gmm, fit_gmm, partition_metrics
from instacart_mining.evaluation.kmeans_diagnostics import summarize_cluster_profiles

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Save all runs, the two GMM selections, shared plot data and validation profiles."""
    start = perf_counter()
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    artifacts = ROOT / config["paths"]["artifacts_dir"]
    reference = json.loads((artifacts / "kmeans_search.json").read_text(encoding="utf-8"))
    source = ROOT / reference["input"]
    with source.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
        if digest != reference["input_sha256"]:
            raise ValueError("Feature checksum differs from the K-means reference.")
        handle.seek(0)
        table = pd.read_csv(handle, index_col="user_id", float_precision="round_trip")
    if not table.index.is_unique:
        raise ValueError("Customer IDs must be unique.")
    features = reference["features"]
    train = table.loc[table["split"].eq("train"), features]
    validation = table.loc[table["split"].eq("validation"), features]
    seed = reference["seed"]
    sample_size = reference["silhouette"]["sample_size"]
    positions = np.random.RandomState(seed).permutation(len(validation))[:sample_size]
    sample = validation.iloc[positions]
    settings = config["clustering"]["gmm"]
    summary = {
        "started_at": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
        "input": reference["input"], "input_sha256": digest, "features": features,
        "log1p_features": reference["log1p_features"], "scaler": "StandardScaler",
        "fit_split": "train", "fit_customers": len(train),
        "evaluation_split": "validation", "evaluation_customers": len(validation),
        "test_used": False, "seed": seed,
        "sample": {"size": sample_size, "seed": seed, "unit": "user_id"},
        "partition_metric_scope": "same 5000 validation customers; four scaled features",
        "information_criterion_scope": "train only; GMM only",
        "gmm_settings": settings, "kmeans_settings": reference["kmeans"],
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "platform": platform.platform(), "cpu": platform.processor(),
        "results": [],
    }
    payloads = {}
    for original in reference["results"]:
        k = original["k"]
        t0 = perf_counter()
        model = KMeans(n_clusters=k, random_state=seed, **reference["kmeans"]).fit(train)
        elapsed = perf_counter() - t0
        labels = model.predict(validation)
        metrics, scores = partition_metrics(sample, labels[positions])
        np.testing.assert_allclose(metrics["silhouette"], original["silhouette"], atol=1e-12)
        counts = np.bincount(labels, minlength=k).tolist()
        if counts != original["validation_cluster_counts"]:
            raise ValueError("K-means counts differ from the saved reference.")
        row = {
            "id": f"kmeans_k{k}", "algorithm": "K-means", "k": k,
            "covariance_type": None, **metrics, "fit_seconds": elapsed,
            "validation_cluster_counts": counts,
            "min_cluster_pct": 100 * min(counts) / len(validation),
        }
        summary["results"].append(row)
        payloads[row["id"]] = (model, labels, scores, {})
        print(f"{row['id']}: silhouette={row['silhouette']:.4f}, fit={elapsed:.2f}s", flush=True)
    for covariance in settings["covariance_types"]:
        for k in settings["k_values"]:
            model, row, labels, scores, posterior = fit_gmm(
                train, validation, positions, k=k, covariance_type=covariance,
                n_init=settings["n_init"], seed=seed, max_iter=settings["max_iter"],
                tol=settings["tol"], reg_covar=settings["reg_covar"],
            )
            summary["results"].append(row)
            payloads[row["id"]] = (model, labels, scores, posterior)
            (artifacts / "gmm_comparison_progress.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            print(
                f"{row['id']}: silhouette={row['silhouette']}, BIC={row['train_bic']:.1f}, "
                f"converged={row['converged']}, iter={row['n_iter']}, "
                f"fit={row['fit_seconds']:.2f}s", flush=True,
            )
    mixtures = [r for r in summary["results"] if r["algorithm"] == "GMM"]
    km = max(summary["results"][:len(reference["results"])], key=lambda r: r["silhouette"])
    selected = {
        "kmeans": km["id"], "gmm_silhouette": choose_gmm(mixtures, "silhouette")["id"],
        "gmm_bic": choose_gmm(mixtures, "train_bic")["id"],
    }
    summary["selected"] = selected
    pca = PCA(n_components=2, svd_solver="full").fit(train)
    summary["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.tolist()
    plot_data = pd.DataFrame(pca.transform(sample), index=sample.index, columns=["pc1", "pc2"])
    assignments = pd.DataFrame(index=validation.index)
    for alias, model_id in selected.items():
        model, labels, scores, posterior = payloads[model_id]
        assignments[f"{alias}_cluster"] = labels
        plot_data[f"{alias}_cluster"] = labels[positions]
        plot_data[f"{alias}_silhouette"] = scores
        for name, values in posterior.items():
            assignments[f"{alias}_{name}"] = values
            plot_data[f"{alias}_{name}"] = values[positions]
        joblib.dump(model, artifacts / f"{alias}_exploratory.joblib")
    summary["ari_validation"] = {
        alias: float(adjusted_rand_score(payloads[km["id"]][1], payloads[mid][1]))
        for alias, mid in selected.items() if alias != "kmeans"
    }
    print(f"Selected {selected}. Loading prior profiles ...", flush=True)
    data = ROOT / config["paths"]["data_dir"]
    raw = load_prior_profiles(
        data / config["data"]["orders_file"], data / config["data"]["prior_items_file"],
        include_order_count=True,
    )
    profile_parts = []
    for alias, mid in selected.items():
        model, labels, *_ = payloads[mid]
        k = model.n_clusters if alias == "kmeans" else model.n_components
        profiles = summarize_cluster_profiles(raw, pd.Series(labels, index=validation.index), k)
        profile_parts.append(profiles.reset_index().assign(selection=alias, model_id=mid))
    pd.concat(profile_parts, ignore_index=True).to_csv(
        artifacts / "gmm_cluster_profiles.csv", index=False,
    )
    assignments.to_csv(artifacts / "gmm_validation_assignments.csv")
    plot_data.to_csv(artifacts / "gmm_comparison_plot_data.csv")
    summary["total_seconds"] = perf_counter() - start
    (artifacts / "gmm_comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    flat = [{k: v for k, v in row.items() if not isinstance(v, list)} for row in summary["results"]]
    pd.DataFrame(flat).to_csv(artifacts / "gmm_comparison_metrics.csv", index=False)
    print(f"Saved comparison in {summary['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
