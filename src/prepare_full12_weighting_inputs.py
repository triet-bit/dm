"""Lock inner split, create an inner-fit scaler cache, and build reliability prefixes."""

from __future__ import annotations

import argparse
import json
import tomllib
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from full12_weighting_io import (
    build_truncated_history_cache,
    checksum,
    hash_ids,
    hash_membership,
    read_order_cache,
    read_split,
    read_train_features,
)
from full12_weighting_runtime import ProcessTreePeak
from instacart_mining.weighting.feature_spaces import FEATURES, fit_inner_scaler
from instacart_mining.weighting.truncated_history import (
    create_inner_split,
    create_scoring_sample,
)
from style_experiment_io import code_checksum, save_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_RELATIVE = Path("full12_feature_weighting/pilot")


def _checked_sources(root: Path, artifacts: Path) -> dict[str, str]:
    """Verify the prior feature cache manifest against its declared sources and outputs."""
    raw_manifest_path = artifacts / "customer_style_features_manifest.json"
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if raw_manifest.get("status") != "complete" or raw_manifest.get("feature_count") != 12:
        raise ValueError("A complete twelve-feature prior cache is required.")
    settings = raw_manifest["signature"]["settings"]
    if (
        settings.get("recent_order_window") != 5
        or settings.get("quantile_interpolation") != "linear"
    ):
        raise ValueError("Prior cache W/quantile policy differs from the locked specification.")
    if raw_manifest["signature"].get("log1p_features") != [
        "mean_basket",
        "distinct_products",
    ]:
        raise ValueError("Prior feature producer transform signature changed unexpectedly.")
    for name in (
        "customer_style_features.csv",
        "customer_prior_order_features.csv",
        "customer_style_profiles.csv",
        "customer_style_features_schema.json",
    ):
        expected = raw_manifest["outputs"].get(name)
        if expected is None or checksum(artifacts / name) != expected:
            raise ValueError(f"Prior feature artifact hash mismatch: {name}")

    hashes: dict[str, str] = {}
    for relative, expected in raw_manifest["signature"]["sources"].items():
        path = root / relative
        actual = checksum(path)
        if actual != expected:
            raise ValueError(f"Prior cache source changed since export: {relative}")
        hashes[relative] = actual
    split_path = artifacts / "customer_split.csv"
    split_hash = checksum(split_path)
    if split_hash != raw_manifest["signature"]["sources"].get("artifacts/customer_split.csv"):
        raise ValueError("Saved split does not match the prior feature-cache provenance.")
    hashes["artifacts/customer_split.csv"] = split_hash
    hashes["artifacts/customer_style_features_manifest.json"] = checksum(raw_manifest_path)
    hashes["artifacts/customer_style_features.csv"] = checksum(
        artifacts / "customer_style_features.csv"
    )
    hashes["artifacts/customer_prior_order_features.csv"] = checksum(
        artifacts / "customer_prior_order_features.csv"
    )
    return hashes


def prepare_inputs(root: Path = ROOT) -> dict:
    """Persist exact inner IDs/scaler, then build the train-only prefix reliability cache."""
    started = perf_counter()
    monitor = ProcessTreePeak()
    monitor.start()
    config = tomllib.loads((root / "config/project.toml").read_text(encoding="utf-8"))
    artifacts = root / config["paths"]["artifacts_dir"]
    output = artifacts / OUTPUT_RELATIVE
    output.mkdir(parents=True, exist_ok=True)
    hash_started = perf_counter()
    source_hashes = _checked_sources(root, artifacts)
    input_hash_seconds = perf_counter() - hash_started

    split_started = perf_counter()
    split = read_split(artifacts / "customer_split.csv")
    official_split_read_seconds = perf_counter() - split_started
    official_train_ids = split.index[split.eq("train")].sort_values()
    feature_load_started = perf_counter()
    train = read_train_features(artifacts / "customer_style_features.csv", official_train_ids)
    train_feature_load_seconds = perf_counter() - feature_load_started
    if not train["split"].eq("train").all():
        raise ValueError("Only official train feature rows may enter the inner split.")

    seed = 42
    fit_ids, screen_ids = create_inner_split(official_train_ids, seed=seed, fit_percent=80)
    scoring_ids = create_scoring_sample(screen_ids, seed=seed, size=5000)
    membership = pd.Series("inner_fit", index=official_train_ids, name="inner_membership")
    membership.loc[screen_ids] = "inner_screen"
    if not scoring_ids.isin(screen_ids).all() or scoring_ids.intersection(fit_ids).size:
        raise ValueError("The fixed scoring sample must belong only to inner-screen.")
    if (len(fit_ids), len(screen_ids), len(scoring_ids)) != (115476, 28870, 5000):
        raise ValueError("Inner split counts differ from the required 80/20 train split.")

    # Write membership IDs before expensive work so the preflight split is auditable.
    pd.Series(fit_ids, name="user_id").to_csv(output / "inner_fit_ids.csv", index=False)
    pd.Series(screen_ids, name="user_id").to_csv(output / "inner_screen_ids.csv", index=False)
    pd.Series(scoring_ids, name="user_id").to_csv(
        output / "inner_screen_sample_ids.csv", index=False
    )
    membership.rename_axis("user_id").reset_index().to_csv(
        output / "inner_membership.csv", index=False
    )

    preprocess_started = perf_counter()
    scaled, scaler = fit_inner_scaler(train, fit_ids)
    matrix_paths = {
        "inner_fit_full12.npy": scaled.loc[fit_ids, FEATURES].to_numpy(dtype="float64"),
        "inner_screen_full12.npy": scaled.loc[screen_ids, FEATURES].to_numpy(dtype="float64"),
        "inner_screen_sample_full12.npy": scaled.loc[scoring_ids, FEATURES].to_numpy(
            dtype="float64"
        ),
    }
    for name, values in matrix_paths.items():
        if values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError("Inner cached matrices must be finite float64 arrays.")
        np.save(output / name, values, allow_pickle=False)
    joblib.dump(scaler, output / "inner_scaler.joblib")
    inner_preprocessing_seconds = perf_counter() - preprocess_started

    code_paths = [
        Path(__file__),
        root / "src/full12_weighting_io.py",
        root / "src/style_experiment_io.py",
        root / "src/instacart_mining/weighting/feature_spaces.py",
        root / "src/instacart_mining/weighting/truncated_history.py",
        root / "src/full12_weighting_runtime.py",
    ]
    code_hash = code_checksum(code_paths)
    for name in (
        "inner_fit_ids.csv",
        "inner_screen_ids.csv",
        "inner_screen_sample_ids.csv",
        "inner_membership.csv",
        "inner_fit_full12.npy",
        "inner_screen_full12.npy",
        "inner_screen_sample_full12.npy",
        "inner_scaler.joblib",
    ):
        source_hashes[f"artifacts/{OUTPUT_RELATIVE.as_posix()}/{name}"] = checksum(output / name)
    split_manifest = {
        "status": "complete",
        "official_split_counts": split.value_counts().sort_index().astype(int).to_dict(),
        "official_train_customers": len(official_train_ids),
        "inner_fit_customers": len(fit_ids),
        "inner_screen_customers": len(screen_ids),
        "scoring_sample_customers": len(scoring_ids),
        "seed": seed,
        "permutation": "numpy.default_rng(42).permutation(sorted official train user_id)",
        "rounding": "inner_fit_count=floor(n_train*80/100); remaining IDs inner_screen",
        "membership": "first 80 percent inner_fit; remainder inner_screen",
        "sample_order": (
            "numpy.RandomState(42).permutation(inner_screen IDs in permutation order)[:5000]"
        ),
        "fit_ids_sha256": hash_ids(fit_ids),
        "screen_ids_sha256": hash_ids(screen_ids),
        "sample_ids_sha256": hash_ids(scoring_ids),
        "membership_sha256": hash_membership(membership),
        "feature_order": list(FEATURES),
        "transforms": {
            "log1p": ["mean_basket", "distinct_products", "basket_iqr"],
            "signed_log1p": ["basket_size_trend"],
            "scaler": "StandardScaler fit on inner_fit only; no scaling after group weights",
        },
        "versions": {
            name: version(name) for name in ("numpy", "pandas", "scikit-learn", "pyarrow", "joblib")
        },
        "code_hash": code_hash,
        "source_hashes": source_hashes,
        "outputs": {
            name: checksum(output / name)
            for name in (
                "inner_fit_ids.csv",
                "inner_screen_ids.csv",
                "inner_screen_sample_ids.csv",
                "inner_membership.csv",
                "inner_fit_full12.npy",
                "inner_screen_full12.npy",
                "inner_screen_sample_full12.npy",
                "inner_scaler.joblib",
            )
        },
        "preprocessing_seconds": perf_counter() - preprocess_started,
    }
    save_json(output / "preflight_manifest.json", split_manifest)

    cohort_ids = train.index[train["n_orders"].ge(20)]
    order_cache_started = perf_counter()
    order_cache = read_order_cache(artifacts / "customer_prior_order_features.csv", cohort_ids)
    order_cache_read_seconds = perf_counter() - order_cache_started
    prefix_build_started = perf_counter()
    cache_result = build_truncated_history_cache(
        train,
        order_cache,
        membership,
        root / config["paths"]["data_dir"] / config["data"]["prior_items_file"],
        output / "truncated_history_features.parquet",
        output / "truncated_history_manifest.json",
        source_hashes,
        code_hash,
        seed=seed,
        chunksize=config["customer_features"]["item_chunksize"],
        partitions=config["customer_features"]["user_partitions"],
    )
    prefix_build_seconds = perf_counter() - prefix_build_started
    monitor_result = monitor.stop()
    split_manifest["stage_timings_seconds"] = {
        "input_hash_validation": input_hash_seconds,
        "official_split_read": official_split_read_seconds,
        "train_feature_load": train_feature_load_seconds,
        "inner_preprocessing_and_matrix_writes": inner_preprocessing_seconds,
        "order_cache_read": order_cache_read_seconds,
        "prefix_build_including_prior_items_scan": prefix_build_seconds,
        "prior_items_csv_parse": cache_result["manifest"]["distinct_scan"]["elapsed_seconds"],
        "parquet_write": cache_result["manifest"]["parquet_write_seconds"],
        "total_preflight": perf_counter() - started,
    }
    split_manifest["process_tree_memory"] = monitor_result
    save_json(output / "preflight_manifest.json", split_manifest)
    return {
        "output": output,
        "split_manifest": split_manifest,
        "prefix_manifest": cache_result["manifest"],
        "reliability": cache_result["reliability"],
    }


def main() -> None:
    """Run preflight and emit the required reliability prefix cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = prepare_inputs()
    print(
        json.dumps(
            {
                "status": report["prefix_manifest"]["status"],
                "inner_fit": report["split_manifest"]["inner_fit_customers"],
                "inner_screen": report["split_manifest"]["inner_screen_customers"],
                "reliability_cohort": report["prefix_manifest"]["cohort"]["customers"],
                "prefix_cache_rows": report["prefix_manifest"]["checks"]["rows"],
                "distinct_scan": report["prefix_manifest"]["distinct_scan"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
