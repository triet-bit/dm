"""Export train-fitted preprocessing and fixed reference distances before any model fit."""

import argparse
import json
import platform
import time
import tomllib
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from instacart_mining.models.style_preprocessing import (
    LOG_FEATURES,
    TREND,
    VARIANTS,
    prepare_style_matrix,
)
from style_experiment_io import checksum, code_checksum, save_json, validated_manifest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
PREPARED_FILES = (
    {"scaler.joblib", "customers.csv", "sample_validation_ids.csv", "preprocessing_stats.csv"}
    | {f"{variant}_{split}.npy" for variant in VARIANTS for split in SPLITS}
    | {f"{variant}_scaled.csv" for variant in VARIANTS}
    | {f"reference_{variant}.npy" for variant in VARIANTS}
    | {f"{split}_ids.csv" for split in SPLITS}
)


def prepare_cache(
    root: Path,
    artifacts: Path,
    sample_size: int = 5000,
    seed: int = 42,
    force: bool = False,
) -> dict:
    """Save scaled variants, split-aligned matrices and three common distance references."""
    start = time.perf_counter()
    source = artifacts / "customer_style_features.csv"
    split_file = artifacts / "customer_split.csv"
    raw_manifest = artifacts / "customer_style_features_manifest.json"
    raw = json.loads(raw_manifest.read_text())
    if (
        raw.get("status") != "complete"
        or raw["outputs"].get(source.name) != checksum(source)
        or raw["signature"]["settings"]["recent_order_window"] != 5
    ):
        raise ValueError("The prior feature cache must be complete and use W=5.")
    versions = {n: version(n) for n in ("numpy", "pandas", "scikit-learn", "joblib")}
    signature = {
        "sources": {
            str(p.relative_to(root)): checksum(p) for p in (source, split_file, raw_manifest)
        },
        "variants": VARIANTS,
        "log1p_features": LOG_FEATURES,
        "signed_log1p_features": [TREND],
        "scaler": "StandardScaler",
        "sample_size": sample_size,
        "sample_seed": seed,
        "versions": versions,
        "code_hash": code_checksum(
            [
                Path(__file__),
                ROOT / "src/style_experiment_io.py",
                ROOT / "src/instacart_mining/models/style_preprocessing.py",
            ]
        ),
    }
    # JSON-normalize tuples before comparing persisted signatures.
    signature = json.loads(json.dumps(signature))
    output = artifacts / "style_clustering/prepared"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not force:
        saved = validated_manifest(manifest_path, PREPARED_FILES)
        if saved["signature"] != signature:
            raise ValueError("Prepared cache differs from inputs/config/code; rebuild explicitly.")
        return saved
    table = pd.read_csv(source, index_col="user_id", float_precision="round_trip")
    splits = pd.read_csv(split_file, index_col="user_id")
    if not table.index.equals(splits.index) or not table["split"].equals(splits["split"]):
        raise ValueError("Saved customer IDs/split disagree.")
    if len(table) != raw["customers"] or set(table["split"]) != set(SPLITS):
        raise ValueError("Expected complete customer counts and all three splits.")
    scaled, scaler = prepare_style_matrix(table)
    validation = table.index[table["split"].eq("validation")]
    if sample_size > len(validation) or sample_size < 3:
        raise ValueError("Requested validation sample must be available, with at least three IDs.")
    positions = np.random.RandomState(seed).permutation(len(validation))[:sample_size]
    sample_ids = validation[positions]
    with TemporaryDirectory(prefix="prepare-", dir=output) as directory:
        tmp = Path(directory)
        table[["split"]].to_csv(tmp / "customers.csv")
        pd.Series(sample_ids, name="user_id").to_csv(tmp / "sample_validation_ids.csv", index=False)
        for split in SPLITS:
            ids = table.index[table["split"].eq(split)]
            pd.Series(ids, name="user_id").to_csv(tmp / f"{split}_ids.csv", index=False)
        for variant, names in VARIANTS.items():
            frame = scaled[names]
            table[["split"]].join(frame).to_csv(tmp / f"{variant}_scaled.csv")
            for split in SPLITS:
                matrix = np.ascontiguousarray(frame.loc[table["split"].eq(split)].to_numpy())
                np.save(tmp / f"{variant}_{split}.npy", matrix, allow_pickle=False)
            x = np.ascontiguousarray(frame.loc[sample_ids].to_numpy())
            distance = pairwise_distances(x, metric="euclidean")
            np.fill_diagonal(distance, 0.0)
            np.save(tmp / f"reference_{variant}.npy", distance, allow_pickle=False)
            print(
                f"Prepared {variant}: {len(names)} columns; {sample_size} reference IDs", flush=True
            )
        train_scaled = scaled.loc[table["split"].eq("train")]
        pd.DataFrame(
            {
                "feature": scaled.columns,
                "transformed_train_mean": scaler.mean_,
                "transformed_train_std": scaler.scale_,
                "scaled_train_mean": train_scaled.mean().to_numpy(),
                "scaled_train_std_ddof0": train_scaled.std(ddof=0).to_numpy(),
            }
        ).to_csv(
            tmp / "preprocessing_stats.csv",
            index=False,
        )
        joblib.dump(scaler, tmp / "scaler.joblib")
        manifest = {
            "status": "complete",
            "signature": signature,
            "split_rows": {s: int(table["split"].eq(s).sum()) for s in SPLITS},
            "fit_split": "train",
            "test_evaluated": False,
            "sample_order": "RandomState(seed).permutation(validation order)[:n]",
            "platform": platform.platform(),
            "outputs": {n: checksum(tmp / n) for n in sorted(PREPARED_FILES)},
            "elapsed_seconds": time.perf_counter() - start,
        }
        for name in PREPARED_FILES:
            (tmp / name).replace(output / name)
        save_json(manifest_path, manifest)
    return manifest


def main() -> None:
    """Create or integrity-check the reusable local preprocessing cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config/project.toml").read_text())
    manifest = prepare_cache(ROOT, ROOT / config["paths"]["artifacts_dir"], force=args.rebuild)
    print(
        json.dumps({k: manifest[k] for k in ("status", "split_rows", "elapsed_seconds")}, indent=2)
    )


if __name__ == "__main__":
    main()
