"""Export descriptive plots for the training sample used in the embedding figure."""

import json
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from instacart_mining.visualization.customer_feature_distributions import (
    FEATURES,
    HISTOGRAM_BINS,
    WHISKER_IQR,
    plot_feature_distributions,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_NAME = "fig_customer_clustering_feature_distributions"


def main() -> None:
    """Verify the saved sample against the split manifest, then export the figure and stats."""
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    docs = ROOT / config["paths"]["docs_dir"]
    artifacts = ROOT / config["paths"]["artifacts_dir"]
    sample_path = artifacts / "customer_embeddings.csv"
    split_path = artifacts / "customer_split.csv"
    metadata_path = docs / "customer_embeddings_summary.json"
    sample_info = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_names = [feature[0] for feature in FEATURES]
    sample = pd.read_csv(sample_path, usecols=["user_id", *feature_names], index_col="user_id")
    splits = pd.read_csv(split_path, usecols=["user_id", "split"], index_col="user_id")["split"]

    if not sample.index.is_unique or not splits.index.is_unique:
        raise ValueError("Every customer must occur once in the sample and split manifest.")
    if not splits.reindex(sample.index).eq("train").all():
        raise ValueError("The plotted sample must belong entirely to the training split.")
    if len(sample) != sample_info["sample_size"] or sample_info["sample_split"] != "train":
        raise ValueError("The plotted sample must match the embedding run metadata.")

    fig, summaries = plot_feature_distributions(sample)
    figure_dir = docs / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(figure_dir / f"{FIG_NAME}.pdf")
    fig.savefig(figure_dir / f"{FIG_NAME}.png", dpi=300)
    plt.close(fig)

    summary = {
        "inputs": [
            str(path.relative_to(ROOT)) for path in (sample_path, split_path, metadata_path)
        ],
        "sample_size": len(sample),
        "sample_split": "train",
        "sample_seed": sample_info["sample_seed"],
        "histogram_bins": HISTOGRAM_BINS,
        "whisker_iqr": WHISKER_IQR,
        "features": summaries,
    }
    (docs / "customer_feature_distributions_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {FIG_NAME}.pdf and {FIG_NAME}.png for {len(sample):,} training customers.")


if __name__ == "__main__":
    main()
