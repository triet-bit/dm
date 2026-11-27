"""Reproduce K-means k=2 and k=3 diagnostics from the saved validation split."""

import json
import tomllib
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

from eda_customers import load_prior_profiles
from instacart_mining.evaluation.kmeans_diagnostics import K_VALUES, summarize_cluster_profiles
from instacart_mining.visualization.kmeans_diagnostics import plot_cluster_pca, plot_silhouettes

ROOT = Path(__file__).resolve().parents[1]
PLOT_DATA = "kmeans_plot_data.csv"
PROFILES = "kmeans_cluster_profiles.csv"
SUMMARY = "kmeans_diagnostics_summary.json"


def _evaluate(
    train: pd.DataFrame, validation: pd.DataFrame, run: dict
) -> tuple[pd.DataFrame, dict[int, pd.Series], np.ndarray]:
    seed = run["seed"]
    sample_size = run["silhouette"]["sample_size"]
    positions = np.random.RandomState(seed).permutation(len(validation))[:sample_size]
    sample = validation.iloc[positions]
    pca = PCA(n_components=2, svd_solver="full").fit(train)
    plot_data = pd.DataFrame(pca.transform(sample), index=sample.index, columns=["pc1", "pc2"])
    reference = {result["k"]: result for result in run["results"]}
    cluster_labels = {}
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=seed, **run["kmeans"]).fit(train)
        labels = model.predict(validation)
        sample_labels = labels[positions]
        scores = silhouette_samples(sample, sample_labels, metric=run["silhouette"]["metric"])
        if np.bincount(labels, minlength=k).tolist() != reference[k]["validation_cluster_counts"]:
            raise ValueError(f"K-means k={k} counts differ from the saved search result.")
        if not np.isclose(scores.mean(), reference[k]["silhouette"], rtol=0, atol=1e-12):
            raise ValueError(f"K-means k={k} Silhouette differs from the saved search result.")
        cluster_labels[k] = pd.Series(labels, index=validation.index, name="cluster")
        plot_data[f"k{k}_cluster"] = sample_labels
        plot_data[f"k{k}_silhouette"] = scores
    return plot_data, cluster_labels, pca.explained_variance_ratio_


def main() -> None:
    """Export two figures, plot data, and original-unit profiles for both settings."""
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    paths = config["paths"]
    artifacts = ROOT / paths["artifacts_dir"]
    docs = ROOT / paths["docs_dir"]
    search_path = artifacts / "kmeans_search.json"
    run = json.loads(search_path.read_text(encoding="utf-8"))
    scaled_path = ROOT / run["input"]
    features = run["features"]
    with scaled_path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != run["input_sha256"]:
            raise ValueError("The scaled customer table does not match the saved K-means search.")
        handle.seek(0)
        customers = pd.read_csv(
            handle, usecols=["user_id", "split", *features], index_col="user_id",
            float_precision="round_trip",
        )
    if not customers.index.is_unique:
        raise ValueError("Each customer must have a unique ID in the scaled table.")
    train = customers.loc[customers["split"].eq("train"), features]
    validation = customers.loc[customers["split"].eq("validation"), features]
    plot_data, labels, variance_ratio = _evaluate(train, validation, run)
    print("Matched the saved search results. Loading prior history for profiles ...", flush=True)

    data = ROOT / paths["data_dir"]
    orders = data / config["data"]["orders_file"]
    items = data / config["data"]["prior_items_file"]
    raw = load_prior_profiles(orders, items, include_order_count=True)
    profiles = pd.concat([summarize_cluster_profiles(raw, labels[k], k) for k in K_VALUES])

    inputs = (search_path, scaled_path, orders, items)
    summary = {
        "inputs": [str(path.relative_to(ROOT)) for path in inputs],
        "scaled_input_sha256": run["input_sha256"],
        "features": features,
        "log1p_features": run["log1p_features"],
        "fit_split": "train",
        "fit_customers": len(train),
        "profile_split": "validation",
        "profile_customers_per_k": len(validation),
        "plot_split": "validation",
        "plot_customers_per_k": len(plot_data),
        "seed": run["seed"],
        "k_values": K_VALUES,
        "kmeans": run["kmeans"],
        "silhouette": {
            "metric": run["silhouette"]["metric"],
            "mean_by_k": {k: float(plot_data[f"k{k}_silhouette"].mean()) for k in K_VALUES},
            "negative_by_k": {k: int(plot_data[f"k{k}_silhouette"].lt(0).sum()) for k in K_VALUES},
        },
        "pca": {"svd_solver": "full", "explained_variance_ratio": variance_ratio.tolist()},
        "versions": {
            name: version(name) for name in ("numpy", "pandas", "matplotlib", "scikit-learn")
        },
    }
    figure_dir = docs / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temporary_dir:
        temporary = Path(temporary_dir)
        plot_data.to_csv(temporary / PLOT_DATA)
        profiles.to_csv(temporary / PROFILES)
        (temporary / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        figures = (
            (plot_silhouettes(plot_data), "fig_kmeans_silhouette"),
            (plot_cluster_pca(plot_data, variance_ratio), "fig_kmeans_pca"),
        )
        for fig, name in figures:
            with plt.rc_context({"pdf.fonttype": 42}):
                fig.savefig(temporary / f"{name}.pdf")
            fig.savefig(temporary / f"{name}.png", dpi=300)
            plt.close(fig)
        for path in temporary.iterdir():
            destination = docs if path.name == SUMMARY else artifacts
            if path.suffix in {".pdf", ".png"}:
                destination = figure_dir
            path.replace(destination / path.name)
    print(f"Wrote two figures and {len(profiles)} profiles ({len(validation):,} customers per k).")


if __name__ == "__main__":
    main()
