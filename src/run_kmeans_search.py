"""Search the configured K-means cluster counts using the exported customer table."""

import json
import tomllib
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from instacart_mining.evaluation.kmeans_search import search_kmeans

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["mean_gap", "mean_basket", "distinct_products", "reorder_rate"]


def main() -> None:
    """Read the cached features and write the K-means search results with their settings."""
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    clustering = config["clustering"]
    settings = clustering["kmeans"]
    seed = config["reproducibility"]["random_seed"]
    artifacts = ROOT / config["paths"]["artifacts_dir"]
    source = artifacts / "customer_clustering_features_scaled.csv"
    with source.open("rb") as handle:
        source_hash = file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        customers = pd.read_csv(handle, usecols=["split", *FEATURES], float_precision="round_trip")
    train = customers.loc[customers["split"].eq("train"), FEATURES]
    validation = customers.loc[customers["split"].eq("validation"), FEATURES]

    results = search_kmeans(
        train,
        validation,
        settings["k_values"],
        n_init=settings["n_init"],
        seed=seed,
        sample_size=settings["silhouette_sample_size"],
    )
    summary = {
        "input": str(source.relative_to(ROOT)),
        "input_sha256": source_hash,
        "features": FEATURES,
        "log1p_features": clustering["log1p_features"],
        "scaler": "StandardScaler",
        "fit_split": "train",
        "fit_customers": len(train),
        "evaluation_split": "validation",
        "evaluation_customers": len(validation),
        "seed": seed,
        "kmeans": {"init": "k-means++", "algorithm": "lloyd", "n_init": settings["n_init"]},
        "silhouette": {"metric": "euclidean", "sample_size": settings["silhouette_sample_size"]},
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "results": [asdict(result) for result in results],
    }
    output = artifacts / "kmeans_search.json"
    with TemporaryDirectory(dir=artifacts) as temporary_dir:
        temporary_path = Path(temporary_dir) / output.name
        temporary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(output)
    for result in results:
        print(
            f"k={result.k}, silhouette={result.silhouette}, "
            f"counts={result.validation_cluster_counts}"
        )
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
