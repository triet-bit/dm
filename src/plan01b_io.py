"""Isolated cache construction and immutable manifests for exploratory Plan01B."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from full12_weighting_io import checksum
from instacart_mining.features.history_adjusted import (
    H1,
    H2,
    NEW,
    brute_force_distinct,
    diversity_features,
    timing_features,
)
from style_experiment_io import save_json

BASE = Path("artifacts/full12_feature_weighting")
OUT = Path("artifacts/plan01b_history_adjusted")


def read(path: Path) -> dict:
    """Read a JSON source artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def ids(root: Path, scope: str, role: str) -> pd.Index:
    """Read the frozen ordered customer IDs for an existing scope."""
    return pd.Index(
        pd.read_csv(root / BASE / "tier2/prepared" / scope / f"{role}_ids.csv").user_id,
        name="user_id",
    )


def inventory(directory: Path) -> dict:
    """Validate all payload hashes for a completed cache or checkpoint."""
    meta = read(directory / "manifest.json")
    if meta["status"] != "complete":
        raise ValueError("Incomplete artifact.")
    for name, value in meta["outputs"].items():
        if checksum(directory / name) != value:
            raise ValueError(f"Corrupt payload: {directory / name}")
    return meta


def finish(directory: Path, metadata: dict) -> dict:
    """Write a completion marker last, binding every payload."""
    metadata = {
        **metadata,
        "status": "complete",
        "outputs": {
            p.name: checksum(p)
            for p in directory.iterdir()
            if p.is_file() and p.name != "manifest.json"
        },
    }
    save_json(directory / "manifest.json", metadata)
    return metadata


def make_schedule(adaptive: list[dict]) -> list[dict]:
    """Enumerate exactly14 canonical screenings, attaching only exact semantic reuse candidates."""
    schedule = []
    for name, features in [("H1", H1), ("H2", H2)]:
        for k in range(2, 9):
            matches = [
                s
                for s in adaptive
                if s["features"] == list(features)
                and s["algorithm"] == "KMeans"
                and s["k"] == k
                and s["seed"] == 42
                and s["alpha"] == 0
                and all(w == 1 for w in s["weights"].values())
                and s["model_params"]
                == {
                    "init": "k-means++",
                    "algorithm": "lloyd",
                    "n_init": 10,
                    "max_iter": 300,
                    "tol": 0.0001,
                }
            ]
            if len(matches) > 1:
                raise ValueError("Ambiguous reuse candidate.")
            schedule.append(
                {
                    "representation": name,
                    "features": list(features),
                    "k": k,
                    "seed": 42,
                    "scope": "inner",
                    "weighting": "W0",
                    "reuse_candidate": matches[0] if matches else None,
                }
            )
    return schedule


def preflight(root: Path) -> dict:
    """Build a read-only-source manifest; no feature aggregation or model fitting."""
    paths = [
        "data/order_products__prior.csv",
        "artifacts/customer_prior_order_features.csv",
        "artifacts/customer_style_features.csv",
        "artifacts/customer_split.csv",
        str(BASE / "pilot/truncated_history_features.parquet"),
        str(BASE / "selection/adaptive_manifest.json"),
        str(BASE / "tier2/shortlist_binding.json"),
    ]
    schedule = make_schedule(read(root / BASE / "selection/adaptive_manifest.json")["runs"])
    snapshot = {
        str(p.relative_to(root)): checksum(p)
        for p in (root / BASE).rglob("*")
        if p.is_file() and p.suffix in (".json", ".csv", ".joblib", ".npy", ".parquet")
    }
    return {
        "stage": "Plan01B exploratory after Plan01",
        "screening": schedule,
        "sources": {p: checksum(root / p) for p in paths},
        "code": {
            str(p.relative_to(root)): checksum(p)
            for p in [
                root / "src/plan01b_io.py",
                root / "src/run_plan01b.py",
                root / "src/instacart_mining/features/history_adjusted.py",
            ]
        },
        "protected_plan01": snapshot,
        "canonical_screenings": 14,
        "screening_reuse_candidates": sum(s["reuse_candidate"] is not None for s in schedule),
        "max_new_screening_fits": 14,
        "max_new_confirmation_fits": 3,
        "confirmation": {
            "max_candidates": 1,
            "seeds": [42, 43, 44],
            "selection": "explicit candidate and k required after screening",
        },
        "test_used": False,
        "cache": {
            "order_cache": "reuse order IDs, customer IDs, sequence, hour and day",
            "distinct_prefix_counts": "insufficient: per-product order incidence required",
            "prior_items_passes": 1,
            "partition_count": 64,
            "source_columns": ["order_id", "product_id"],
            "temporary_partition_storage": "/tmp",
            "feature_cost": "O(prior item rows + retained incidence aggregation); no fits",
            "numeric_time_estimate_seconds": None,
            "timing_status": "unmeasured; obtain cache timing and one-H2-fit pilot before batch",
        },
        "budget": {
            "initial_seconds": 3600,
            "distance_cache_bytes": 2 * 1024**3,
            "peak_ram_fraction": 0.60,
            "deadline": "not provided; Luna must check",
        },
    }


def assert_sources(root: Path, manifest: dict) -> None:
    """Reject changed source inputs or implementations before resuming."""
    for group in ("sources", "code"):
        for path, expected in manifest[group].items():
            if checksum(root / path) != expected:
                raise ValueError(f"Source/code changed: {path}")


def build_features(root: Path, manifest: dict, check=lambda: None) -> dict:
    """Scan prior-items once into bounded partitions, aggregate full histories and C20 prefixes."""
    directory = root / OUT / "features"
    if (directory / "manifest.json").exists():
        return inventory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    split = pd.read_csv(root / "artifacts/customer_split.csv").set_index("user_id")["split"]
    allowed = split.index[split.isin(["train", "validation"])]
    raw = pd.read_csv(root / "artifacts/customer_style_features.csv", float_precision="round_trip")
    raw = raw.set_index("user_id").loc[allowed]
    if raw.n_orders.lt(3).any():
        raise ValueError("n<3 encountered; stop, do not silently impute rarefaction.")
    prefix = pd.read_parquet(root / BASE / "pilot/truncated_history_features.parquet")
    cohort = pd.Index(prefix.user_id.unique())
    if not split.loc[cohort].eq("train").all():
        raise ValueError("C20 must contain train customers only.")
    frames = []
    for chunk in pd.read_csv(
        root / "artifacts/customer_prior_order_features.csv",
        usecols=["order_id", "user_id", "order_number", "order_hour_of_day", "order_dow"],
        chunksize=250_000,
    ):
        frames.append(chunk[chunk.user_id.isin(allowed)])
    orders = pd.concat(frames, ignore_index=True)
    if orders.order_id.duplicated().any():
        raise ValueError("Duplicate prior order cache ID.")
    counts = orders.groupby("user_id").size().reindex(raw.index)
    np.testing.assert_array_equal(counts, raw.n_orders)
    order_index = orders.set_index("order_id")
    full_parts, prefix_parts, checks = [], [], []
    scanned, retained, peak_disk = 0, 0, 0
    with TemporaryDirectory(prefix="plan01b-items-", dir="/tmp") as temporary:
        temp = Path(temporary)
        for number, chunk in enumerate(
            pd.read_csv(
                root / "data/order_products__prior.csv",
                usecols=["order_id", "product_id"],
                dtype={"order_id": "int32", "product_id": "int32"},
                chunksize=1_000_000,
            )
        ):
            check()
            scanned += len(chunk)
            chunk = chunk[chunk.order_id.isin(order_index.index)].copy()
            retained += len(chunk)
            partition = chunk.order_id.map(order_index.user_id).to_numpy() % 64
            for p in np.unique(partition):
                folder = temp / str(int(p))
                folder.mkdir(exist_ok=True)
                chunk.loc[partition == p].to_parquet(folder / f"{number}.parquet", index=False)
        peak_disk = sum(p.stat().st_size for p in temp.rglob("*.parquet"))
        for partition in sorted(temp.iterdir()):
            check()
            local_items = pd.concat([pd.read_parquet(p) for p in partition.glob("*.parquet")])
            local_orders = orders.loc[orders.user_id.mod(64).eq(int(partition.name))]
            diversity = diversity_features(local_items, local_orders)
            full_parts.append(timing_features(local_orders).join(diversity))
            for window in (5, 10, 20):
                subset = local_orders[
                    local_orders.user_id.isin(cohort) & local_orders.order_number.le(window)
                ]
                if subset.empty:
                    continue
                adjusted = timing_features(subset).join(diversity_features(local_items, subset))
                adjusted["prefix_orders"] = window
                prefix_parts.append(adjusted.reset_index())
            # Deterministic small-customer check in each partition, at most128 customers.
            small = local_orders.groupby("user_id").size()
            for user in sorted(small.index[small.between(3, 8)])[:2]:
                selected = local_orders.loc[local_orders.user_id.eq(user), "order_id"].tolist()
                exact = float(diversity.loc[user])
                brute = brute_force_distinct(local_items, selected)
                np.testing.assert_allclose(exact, brute, rtol=1e-12, atol=1e-12)
                checks.append(
                    {
                        "user_id": int(user),
                        "n_orders": len(selected),
                        "formula": exact,
                        "brute_force": brute,
                    }
                )
            for p in partition.glob("*.parquet"):
                p.unlink()  # disposable Plan01B temporary input only
            partition.rmdir()
    adjusted = pd.concat(full_parts).reindex(raw.index)
    if adjusted[list(NEW)].isna().any().any():
        raise ValueError("Missing adjusted feature; no implicit imputation.")
    raw.join(adjusted).to_parquet(directory / "customer_features.parquet")
    prefix_adjusted = pd.concat(prefix_parts, ignore_index=True)
    merged = prefix.merge(prefix_adjusted, on=["user_id", "prefix_orders"], validate="one_to_one")
    if len(merged) != len(prefix):
        raise ValueError("C20 prefix membership changed.")
    merged.to_parquet(directory / "truncated_history_features.parquet", index=False)
    save_json(directory / "brute_force_checks.json", {"checks": checks})
    return finish(
        directory,
        {
            "seconds": perf_counter() - started,
            "scanned_item_rows": scanned,
            "retained_item_rows": retained,
            "peak_partition_bytes": peak_disk,
            "sources": manifest["sources"],
        },
    )
