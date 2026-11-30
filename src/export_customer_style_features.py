"""Build reusable prior-only shopping-style tables with bounded-memory item scans."""

import argparse
import json
import time
import tomllib
from contextlib import ExitStack
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from instacart_mining.features.customer import (
    BASELINE,
    CLUSTERING_CANDIDATES,
    CONTEXT,
    PROFILING_ONLY,
    assemble_customer_features,
)
from instacart_mining.features.customer_orders import (
    aggregate_order_features,
    validate_prior_orders,
)
from instacart_mining.features.customer_products import (
    mean_adjacent_basket_jaccard,
    summarize_product_partition,
)
from instacart_mining.features.customer_scaling import scale_customer_features

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "customer_style_features_manifest.json"
OUTPUT_NAMES = {
    "customer_style_features.csv",
    "customer_style_profiles.csv",
    "customer_prior_order_features.csv",
    "customer_style_features_schema.json",
}
ORDER_DTYPES = {
    "order_id": "int32",
    "user_id": "int32",
    "eval_set": "category",
    "order_number": "int16",
    "order_dow": "int8",
    "order_hour_of_day": "int8",
    "days_since_prior_order": "float32",
}


def digest(path: Path) -> str:
    """Return a file's SHA-256 without loading it into memory."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _scan_items(
    orders: pd.DataFrame,
    source: Path,
    temporary: Path,
    settings: dict,
) -> tuple[np.ndarray, np.ndarray, int]:
    maximum = int(orders.index.max())
    users = np.zeros(maximum + 1, dtype=np.int32)
    users[orders.index.to_numpy()] = orders["user_id"]
    sizes = np.zeros(maximum + 1, dtype=np.int64)
    reorders = np.zeros(maximum + 1, dtype=np.int64)
    partitions = settings["user_partitions"]
    total = 0
    with ExitStack() as stack:
        handles = [
            stack.enter_context((temporary / f"events_{p}.bin").open("wb"))
            for p in range(partitions)
        ]
        chunks = pd.read_csv(
            source,
            usecols=["order_id", "product_id", "reordered"],
            dtype={"order_id": "int32", "product_id": "int32", "reordered": "int8"},
            chunksize=settings["item_chunksize"],
        )
        for chunk_number, chunk in enumerate(chunks, 1):
            oid = chunk["order_id"].to_numpy()
            product = chunk["product_id"].to_numpy()
            reordered = chunk["reordered"].to_numpy()
            if oid.min() < 1 or oid.max() > maximum or (users[oid] == 0).any():
                raise ValueError("Items contain an order outside prior.")
            if (product <= 0).any() or not np.isin(reordered, [0, 1]).all():
                raise ValueError("Invalid product IDs or reordered flags.")
            np.add.at(sizes, oid, 1)
            np.add.at(reorders, oid, reordered)
            bucket = users[oid] % partitions
            permutation = np.argsort(bucket, kind="stable")
            sorted_bucket = bucket[permutation]
            events = np.column_stack([oid, product]).astype("<u4")[permutation]
            boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_bucket)) + 1, len(events)]
            for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
                events[start:end].tofile(handles[int(sorted_bucket[start])])
            total += len(chunk)
            if chunk_number % 5 == 0:
                print(f"Scanned {total:,} prior item rows", flush=True)
    return sizes, reorders, total


def run_export(root: Path, config: dict, force: bool = False) -> dict:
    """Read local sources and atomically publish hash-validated candidate/profile tables."""
    started = time.perf_counter()
    settings = config["customer_features"]
    for key in ("recent_order_window", "item_chunksize", "user_partitions"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    data = root / config["paths"]["data_dir"]
    artifacts = root / config["paths"]["artifacts_dir"]
    artifacts.mkdir(parents=True, exist_ok=True)
    orders_path = data / config["data"]["orders_file"]
    items_path = data / config["data"]["prior_items_file"]
    baseline_path = artifacts / "customer_clustering_features_scaled.csv"
    split_path = artifacts / "customer_split.csv"
    source_hashes = {
        str(p.relative_to(root)): digest(p)
        for p in (orders_path, items_path, baseline_path, split_path)
    }
    code_files = [Path(__file__), *sorted((ROOT / "src/instacart_mining/features").glob("*.py"))]
    code_hash = sha256("".join(digest(p) for p in code_files).encode()).hexdigest()
    signature = {
        "sources": source_hashes,
        "settings": settings,
        "code_hash": code_hash,
        "log1p_features": config["clustering"]["log1p_features"],
    }
    manifest_path = artifacts / MANIFEST
    if manifest_path.exists() and not force:
        saved = json.loads(manifest_path.read_text())
        if (
            saved.get("status") != "complete"
            or saved.get("signature") != signature
            or not isinstance(saved.get("outputs"), dict)
            or set(saved["outputs"]) != OUTPUT_NAMES
            or any(
                not (artifacts / name).exists() or digest(artifacts / name) != checksum
                for name, checksum in saved["outputs"].items()
            )
        ):
            raise ValueError("The cache differs from inputs/code/config; rebuild explicitly.")
        return saved
    orders = validate_prior_orders(
        pd.read_csv(
            orders_path,
            usecols=list(ORDER_DTYPES),
            dtype=ORDER_DTYPES,
        )
    )
    with TemporaryDirectory(prefix="style-build-", dir=artifacts) as temporary_dir:
        temporary = Path(temporary_dir)
        sizes, reorders, total_rows = _scan_items(orders, items_path, temporary, settings)
        ids = orders.index.to_numpy()
        orders["basket_size"] = sizes[ids]
        orders["reordered_items"] = reorders[ids]
        if orders["basket_size"].le(0).any():
            raise ValueError("Every prior basket must contain items.")
        distinct_parts = []
        overlap = pd.Series(0, index=orders.index, name="previous_overlap", dtype="int64")
        bucket = orders["user_id"] % settings["user_partitions"]
        for partition in range(settings["user_partitions"]):
            events = np.fromfile(temporary / f"events_{partition}.bin", dtype="<u4").reshape(-1, 2)
            if not len(events):
                continue
            part_orders = orders.loc[bucket.eq(partition)]
            d, intersection = summarize_product_partition(
                pd.DataFrame(events, columns=["order_id", "product_id"]),
                part_orders,
            )
            distinct_parts.append(d)
            overlap.loc[intersection.index] = intersection
        orders["previous_overlap"] = overlap
        jaccard = mean_adjacent_basket_jaccard(orders, overlap)
        summary = aggregate_order_features(
            orders,
            settings["recent_order_window"],
            settings["quantile_interpolation"],
        )
        splits = pd.read_csv(split_path, index_col="user_id")["split"]
        candidates, profiles = assemble_customer_features(
            summary,
            pd.concat(distinct_parts),
            jaccard,
            splits,
        )
        # Widen the computed float32 values before CSV repr, preserving their exact value.
        candidates["mean_gap"] = candidates["mean_gap"].astype("float64")
        old = pd.read_csv(baseline_path, index_col="user_id", float_precision="round_trip")
        if not candidates.index.equals(old.index) or not candidates["split"].equals(old["split"]):
            raise ValueError("The saved baseline IDs/split differ.")
        scaled = scale_customer_features(
            candidates[list(BASELINE)],
            candidates.index[candidates["split"].eq("train")],
            config["clustering"]["log1p_features"],
        )
        difference = np.abs(scaled.to_numpy() - old[list(BASELINE)].to_numpy())
        np.testing.assert_allclose(scaled, old[list(BASELINE)], rtol=0, atol=1e-12)
        frames = {
            "customer_style_features.csv": candidates,
            "customer_style_profiles.csv": profiles,
            "customer_prior_order_features.csv": orders,
        }
        for name, frame in frames.items():
            frame.to_csv(temporary / name)
        persisted = pd.read_csv(
            temporary / "customer_style_features.csv",
            index_col="user_id",
            float_precision="round_trip",
        )
        persisted_scaled = scale_customer_features(
            persisted[list(BASELINE)],
            persisted.index[persisted["split"].eq("train")],
            config["clustering"]["log1p_features"],
        )
        difference = np.abs(persisted_scaled.to_numpy() - old[list(BASELINE)].to_numpy())
        np.testing.assert_allclose(persisted_scaled, old[list(BASELINE)], rtol=0, atol=1e-12)
        specs = {
            "mean_gap": ("recorded days", "mean non-first prior gap; float32 mean widened for CSV"),
            "gap_iqr": ("recorded days", "Q75-Q25 of non-first prior gaps; linear interpolation"),
            "mean_basket": ("products/order", "all prior item rows / all prior orders"),
            "basket_iqr": ("products/order", "Q75-Q25 of prior basket_size; linear interpolation"),
            "basket_size_trend": ("products/order step", "OLS slope basket_size on order_number"),
            "distinct_products": ("products", "unique product_id over all prior orders"),
            "reorder_rate": ("fraction", "pooled reordered/items over prior order_number>=2"),
            "recent_reorder_rate": (
                "fraction",
                "pooled reordered/items over last min(W,Neligible) "
                "prior orders with order_number>=2; W from config",
            ),
            "basket_jaccard_mean": (
                "fraction",
                "unweighted mean adjacent-basket intersection/union",
            ),
            "daytime_order_share": ("fraction", "count prior orders with hour in [9,16] / Norders"),
            "hour_concentration": ("fraction", "max hourly order count over 0..23 / Norders"),
            "weekday_concentration": ("fraction", "max day-code order count over 0..6 / Norders"),
        }
        schema = {
            "clustering_candidates": CLUSTERING_CANDIDATES,
            "profiling_only": PROFILING_ONLY,
            "context": CONTEXT,
            "recent_order_window": settings["recent_order_window"],
            "quantile_interpolation": settings["quantile_interpolation"],
            "roles": {
                "user_id": "identifier",
                "split": "saved_customer_split",
                **dict.fromkeys(CLUSTERING_CANDIDATES, "clustering_candidate"),
                **dict.fromkeys(PROFILING_ONLY, "profiling_only"),
                **dict.fromkeys(CONTEXT, "context"),
            },
            "feature_specs": {
                name: {"unit": unit, "definition": definition, "source": "prior only"}
                for name, (unit, definition) in specs.items()
            },
            "profiling_specs": {
                "order_hour_share_h": {
                    "columns": PROFILING_ONLY[:24],
                    "unit": "fraction",
                    "definition": "prior order count in hour h / Norders",
                },
                "order_dow_share_j": {
                    "columns": PROFILING_ONLY[24:],
                    "unit": "fraction",
                    "definition": "prior order count in day code j / Norders",
                },
            },
            "context_specs": {
                "n_orders": "count all prior orders",
                "n_items": "count all prior product rows",
                "n_gap_observations": "count non-first prior gaps",
                "n_recent_orders": "min(W, n_orders-1); count eligible recent orders",
            },
            "groups": {
                "rhythm": ["mean_gap", "gap_iqr"],
                "basket_size": ["mean_basket", "basket_iqr", "basket_size_trend"],
                "diversity": ["distinct_products"],
                "repeat": ["reorder_rate", "recent_reorder_rate", "basket_jaccard_mean"],
                "timing": ["daytime_order_share", "hour_concentration", "weekday_concentration"],
            },
            "definitions": {
                "basket_size_trend": "OLS basket_size against order_number; items per order step",
                "basket_jaccard_mean": "unweighted mean intersection/union of adjacent baskets",
                "recent_reorder_rate": "pooled reordered/items over up to W last prior orders >=2",
                "rates": "fraction in [0,1]; hour/day shares count orders, not item rows",
                "missing": "only first-order gap is structurally absent; no feature imputation",
            },
            "dtypes": {
                "user_id": str(candidates.index.dtype),
                **{name: str(dtype) for name, dtype in candidates.dtypes.items()},
                **{name: str(dtype) for name, dtype in profiles.dtypes.items()},
            },
        }
        schema_name = "customer_style_features_schema.json"
        (temporary / schema_name).write_text(json.dumps(schema, indent=2) + "\n")
        names = [*frames, schema_name]
        manifest = {
            "status": "complete",
            "signature": signature,
            "customers": len(candidates),
            "prior_orders": len(orders),
            "prior_item_rows": total_rows,
            "splits": candidates["split"].value_counts().to_dict(),
            "baseline_max_abs_error": float(difference.max()),
            "feature_count": len(CLUSTERING_CANDIDATES),
            "profiling_count": len(PROFILING_ONLY),
            "outputs": {name: digest(temporary / name) for name in names},
            "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
            "elapsed_seconds": time.perf_counter() - started,
        }
        for name in names:
            (temporary / name).replace(artifacts / name)
        (temporary / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
        (temporary / MANIFEST).replace(manifest_path)
    print(f"Published {len(candidates):,} customers; baseline matched.", flush=True)
    return manifest


def main() -> None:
    """Build the local feature cache, or verify/reuse its completed manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config/project.toml").read_text(encoding="utf-8"))
    result = run_export(ROOT, config, force=args.rebuild)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
