"""Export the standardized customer table for clustering."""

import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from eda_customers import load_prior_profiles
from instacart_mining.evaluation.customer_split import split_customer_ids
from instacart_mining.features.customer_scaling import scale_customer_features

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Build prior profiles, fit scaling on training customers, and export all splits."""
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    paths = config["paths"]
    data = ROOT / paths["data_dir"]
    profiles = load_prior_profiles(
        data / config["data"]["orders_file"], data / config["data"]["prior_items_file"]
    )
    splits = split_customer_ids(profiles.index, config["reproducibility"]["random_seed"])
    train_ids = splits.index[splits.eq("train")]
    log_features = config["clustering"]["log1p_features"]
    scaled = scale_customer_features(profiles, train_ids, log_features)
    table = splits.to_frame().join(scaled)

    output = ROOT / paths["artifacts_dir"] / "customer_clustering_features_scaled.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / output.name
        table.to_csv(temporary_path)
        temporary_path.replace(output)
    print(f"Wrote {len(table):,} customers to {output.relative_to(ROOT)}")
    print(table["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
