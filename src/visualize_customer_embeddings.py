"""Plot the same training customers with PCA, t-SNE, UMAP, and two original features."""

import argparse
import json
import tomllib
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from eda_customers import LOG_FEATURES, PCA_FEATURES
from eda_customers import load_prior_profiles as _load_profiles
from eda_products import PRIMARY, _panel
from instacart_mining.evaluation.customer_split import split_customer_ids
from instacart_mining.visualization.customer_embeddings import (
    TSNE_ITERATIONS,
    TSNE_PERPLEXITY,
    UMAP_MIN_DIST,
    UMAP_NEIGHBORS,
    embed_customers,
    prepare_training_sample,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_NAME = "fig_customer_embeddings"


def _plot(
    profiles: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    pca_ratios: np.ndarray,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 50 / 25.4), layout="constrained")
    axis_labels = {
        "PCA": (f"PC1 ({pca_ratios[0]:.1%})", f"PC2 ({pca_ratios[1]:.1%})"),
        "t-SNE": ("Trục 1", "Trục 2"),
        "UMAP": ("Trục 1", "Trục 2"),
        "Chỉ số gốc": ("Khoảng cách TB (ngày)", "Tỷ lệ mua lại (%)"),
    }
    original = profiles[["mean_gap", "reorder_rate"]].to_numpy().copy()
    original[:, 1] *= 100
    coordinates = {**embeddings, "Chỉ số gốc": original}
    for ax, letter, (method, xy) in zip(axes, "ABCD", coordinates.items(), strict=True):
        ax.scatter(xy[:, 0], xy[:, 1], s=2.5, alpha=0.33, color=PRIMARY, linewidths=0)
        ax.set(xlabel=axis_labels[method][0], ylabel=axis_labels[method][1])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        _panel(ax, f"{letter}  {method}")
    return fig


def main() -> None:
    """Read prior history and write the figure, split manifest, and run metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, required=True)
    args = parser.parse_args()
    minimum = max(TSNE_PERPLEXITY, UMAP_NEIGHBORS)
    if args.sample_size <= minimum:
        parser.error(f"--sample-size must exceed {minimum}")

    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    paths = config["paths"]
    seed = config["reproducibility"]["random_seed"]
    sample_seed = seed + 1
    orders_path = ROOT / paths["data_dir"] / config["data"]["orders_file"]
    items_path = ROOT / paths["data_dir"] / config["data"]["prior_items_file"]

    print("Building customer profiles from prior orders ...", flush=True)
    profiles = _load_profiles(orders_path, items_path)
    splits = split_customer_ids(profiles.index, seed)
    sample_profiles, sample = prepare_training_sample(
        profiles, splits, LOG_FEATURES, args.sample_size, sample_seed
    )
    print(f"Computing PCA, t-SNE, and UMAP for {len(sample):,} training customers ...", flush=True)
    embeddings, pca_ratios = embed_customers(sample, seed)

    docs = ROOT / paths["docs_dir"]
    figures = docs / "figures"
    artifacts = ROOT / paths["artifacts_dir"]
    figures.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    fig = _plot(sample_profiles, embeddings, pca_ratios)
    fig.savefig(figures / f"{FIG_NAME}.pdf")
    fig.savefig(figures / f"{FIG_NAME}.png", dpi=300)
    plt.close(fig)

    splits.to_csv(artifacts / "customer_split.csv")
    coordinates = sample_profiles.copy()
    for method, xy in zip(("pca", "tsne", "umap"), embeddings.values(), strict=True):
        coordinates[[f"{method}_1", f"{method}_2"]] = xy
    coordinates.to_csv(artifacts / "customer_embeddings.csv")

    summary = {
        "sources": [str(orders_path.relative_to(ROOT)), str(items_path.relative_to(ROOT))],
        "eval_set": "prior",
        "features": PCA_FEATURES,
        "log1p_features": LOG_FEATURES,
        "scaling_fit_split": "train",
        "split_unit": "user_id",
        "split_counts": {
            role: int(splits.eq(role).sum()) for role in ("train", "validation", "test")
        },
        "seed": seed,
        "sample_split": "train",
        "sample_seed": sample_seed,
        "sample_size": len(sample),
        "pca": {"explained_variance_ratio": pca_ratios.tolist()},
        "original_panel": {
            "mean_gap_equal_30_days_count": int(sample_profiles["mean_gap"].eq(30).sum()),
            "zero_reorder_rate_count": int(sample_profiles["reorder_rate"].eq(0).sum()),
        },
        "tsne": {"perplexity": TSNE_PERPLEXITY, "max_iter": TSNE_ITERATIONS, "init": "pca"},
        "umap": {
            "n_neighbors": UMAP_NEIGHBORS,
            "min_dist": UMAP_MIN_DIST,
            "metric": "euclidean",
            "compatibility_layout": True,
        },
        "versions": {
            name: version(name) for name in ("numpy", "pandas", "scikit-learn", "umap-learn")
        },
    }
    (docs / "customer_embeddings_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {FIG_NAME}.pdf and {FIG_NAME}.png to {figures}")


if __name__ == "__main__":
    main()
