"""Local file readers, Parquet publishing and bounded prior-item reduction for the pilot CLI."""

from __future__ import annotations

import json
import tempfile
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from instacart_mining.weighting.feature_spaces import FEATURES
from instacart_mining.weighting.truncated_history import (
    CONTEXT,
    FEATURE_UNITS,
    PREFIXES,
    aggregate_prefix_orders,
    slow_prefix_row,
    summarize_reliability,
)

ORDER_COLUMNS = (
    "order_id",
    "user_id",
    "order_number",
    "order_dow",
    "order_hour_of_day",
    "days_since_prior_order",
    "basket_size",
    "reordered_items",
    "previous_overlap",
)


def checksum(path: Path) -> str:
    """Hash a file without loading its full contents into memory."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def hash_ids(ids: pd.Index) -> str:
    """Hash integer IDs in their persisted order."""
    return sha256("\n".join(str(value) for value in ids).encode()).hexdigest()


def hash_membership(membership: pd.Series) -> str:
    """Hash aligned user IDs and inner-fold labels in index order."""
    payload = "\n".join(f"{user_id},{fold}" for user_id, fold in membership.items())
    return sha256(payload.encode()).hexdigest()


def read_split(path: Path) -> pd.Series:
    """Read and validate the official saved customer split."""
    table = pd.read_csv(path, index_col="user_id", dtype={"user_id": "int32", "split": "string"})
    split = table["split"]
    counts = split.value_counts().to_dict()
    expected = {"train": 144346, "validation": 30931, "test": 30932}
    if counts != expected or not table.index.is_unique:
        raise ValueError(f"Official split differs from saved specification: {counts}")
    return split


def read_train_features(path: Path, train_ids: pd.Index) -> pd.DataFrame:
    """Read only declared Full12/context fields for official train customers."""
    columns = ["user_id", "split", *FEATURES, *CONTEXT]
    frames = []
    for chunk in pd.read_csv(
        path,
        usecols=columns,
        dtype={"user_id": "int32", "split": "string"},
        chunksize=50_000,
        float_precision="round_trip",
    ):
        train_part = chunk.loc[chunk["user_id"].isin(train_ids)]
        if not train_part.empty:
            frames.append(train_part)
    if not frames:
        raise ValueError("No official train feature rows were found.")
    result = pd.concat(frames, ignore_index=True).set_index("user_id").sort_index()
    if len(result) != len(train_ids) or not result.index.equals(train_ids.sort_values()):
        raise ValueError("Raw Full12 table does not exactly cover official train IDs.")
    if not result["split"].eq("train").all() or not np.isfinite(
        result.loc[:, FEATURES + CONTEXT].to_numpy(dtype="float64")
    ).all():
        raise ValueError("Train Full12 features must be finite and carry the saved train label.")
    return result


def read_order_cache(path: Path, cohort: pd.Index) -> pd.DataFrame:
    """Read only first20 prior-order rows for the declared reliability cohort."""
    frames = []
    dtype = {
        "order_id": "int32",
        "user_id": "int32",
        "order_number": "int16",
        "order_dow": "int8",
        "order_hour_of_day": "int8",
        "days_since_prior_order": "float64",
        "basket_size": "int16",
        "reordered_items": "int16",
        "previous_overlap": "int16",
    }
    for chunk in pd.read_csv(path, usecols=list(ORDER_COLUMNS), dtype=dtype, chunksize=250_000):
        subset = chunk.loc[chunk["user_id"].isin(cohort) & chunk["order_number"].le(20)]
        if not subset.empty:
            frames.append(subset)
    if not frames:
        raise ValueError("Prior order cache has no rows for the reliability cohort.")
    result = pd.concat(frames, ignore_index=True)
    result["days_since_prior_order"] = result["days_since_prior_order"].astype("float32")
    if result["order_id"].duplicated().any():
        raise ValueError("Cached prior order IDs must be unique.")
    return result


def stream_prefix_distinct(
    items_path: Path,
    order_lookup: pd.DataFrame,
    users: pd.Index,
    work_dir: Path,
    chunksize: int = 1_000_000,
    partitions: int = 64,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Scan prior items once and reduce first occurrences one user partition at a time."""
    if chunksize <= 0 or partitions <= 0 or not order_lookup.index.is_unique:
        raise ValueError("Positive chunking and unique prefix order IDs are required.")
    user_set = set(users.to_numpy().tolist())
    lookup = order_lookup.loc[order_lookup["user_id"].isin(user_set)]
    if lookup.empty or lookup["user_id"].nunique() != len(users):
        raise ValueError("Prefix order lookup must cover every cohort user.")

    started = perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    paths = [work_dir / f"first_occurrence_part_{i:02d}.csv" for i in range(partitions)]
    handles: list[Any] = []
    try:
        handles = [path.open("w", encoding="utf-8", newline="") for path in paths]
        chunks_seen = 0
        source_rows = 0
        matched_rows = 0
        for chunk in pd.read_csv(
            items_path,
            usecols=["order_id", "product_id"],
            dtype={"order_id": "int32", "product_id": "int32"},
            chunksize=chunksize,
        ):
            chunks_seen += 1
            source_rows += len(chunk)
            linked = chunk.loc[chunk["order_id"].isin(lookup.index)]
            if linked.empty:
                continue
            matched_rows += len(linked)
            linked = linked.join(lookup, on="order_id", how="inner", validate="many_to_one")
            partial = linked.groupby(["user_id", "product_id"], sort=False, as_index=False)[
                "order_number"
            ].min()
            partial = partial.rename(columns={"order_number": "first_order_number"})
            partial["partition"] = partial["user_id"].mod(partitions)
            for partition, rows in partial.groupby("partition", sort=False):
                rows.loc[:, ["user_id", "product_id", "first_order_number"]].to_csv(
                    handles[int(partition)], index=False, header=False
                )
    finally:
        for handle in handles:
            handle.close()

    # User hashing keeps every product for a user in one partition; release product keys
    # before reading the next partition so memory is bounded by the largest partition.
    count_parts: list[pd.DataFrame] = []
    max_candidate_rows = 0
    unique_pair_count = 0
    for path in paths:
        if path.stat().st_size == 0:
            continue
        partial = pd.read_csv(
            path,
            header=None,
            names=["user_id", "product_id", "first_order_number"],
            dtype={"user_id": "int32", "product_id": "int32", "first_order_number": "int16"},
        )
        max_candidate_rows = max(max_candidate_rows, len(partial))
        first = partial.groupby(["user_id", "product_id"], sort=False)[
            "first_order_number"
        ].min()
        unique_pair_count += len(first)
        rows: dict[str, pd.Series] = {}
        first_frame = first.reset_index()
        for prefix in PREFIXES:
            present = first_frame.loc[first_frame["first_order_number"].le(prefix)]
            rows[f"distinct_products_{prefix}"] = present.groupby("user_id").size()
        count_parts.append(pd.DataFrame(rows).rename_axis("user_id").reset_index())
        del partial, first, first_frame
    if not count_parts:
        raise ValueError("No prior item rows matched the reliability cohort.")
    counts = pd.concat(count_parts, ignore_index=True).set_index("user_id").sort_index()
    if counts.index.has_duplicates or not counts.index.equals(users.sort_values()):
        raise ValueError("Partition reduction did not return one count row per cohort user.")
    counts = counts.fillna(0).astype("int32")
    if counts.le(0).any().any():
        raise ValueError("Every cohort prefix must contain at least one product.")
    if not (
        counts["distinct_products_5"].le(counts["distinct_products_10"]).all()
        and counts["distinct_products_10"].le(counts["distinct_products_20"]).all()
    ):
        raise ValueError("Cumulative distinct counts must not decrease with prefix.")
    stats = {
        "chunks_seen": chunks_seen,
        "source_rows_scanned": source_rows,
        "matched_prefix20_item_rows": matched_rows,
        "first_user_product_rows": unique_pair_count,
        "partition_count": partitions,
        "maximum_partition_candidate_rows": max_candidate_rows,
        "elapsed_seconds": perf_counter() - started,
    }
    return counts, stats


def build_truncated_history_cache(
    raw_train: pd.DataFrame,
    order_cache: pd.DataFrame,
    inner_membership: pd.Series,
    items_path: Path,
    output_path: Path,
    manifest_path: Path,
    source_hashes: dict[str, str],
    code_hash: str,
    seed: int = 42,
    chunksize: int = 1_000_000,
    partitions: int = 64,
) -> dict[str, Any]:
    """Read, validate, serialize and hash the required prefix feature cache."""
    if not raw_train.index.is_unique or not order_cache["order_id"].is_unique:
        raise ValueError("Raw customer and order cache keys must be unique.")
    if not raw_train.index.equals(inner_membership.index):
        raise ValueError("Inner membership must align with official train feature rows.")
    if not set(inner_membership.dropna().unique()).issubset({"inner_fit", "inner_screen"}):
        raise ValueError("Inner membership contains an invalid or missing split label.")
    cohort = raw_train.index[raw_train["n_orders"].ge(20)]
    orders20 = order_cache.loc[
        order_cache["user_id"].isin(cohort) & order_cache["order_number"].le(20),
        list(ORDER_COLUMNS),
    ].copy()
    counts = orders20.groupby("user_id").size().reindex(cohort)
    if counts.isna().any() or not counts.eq(20).all():
        raise ValueError("Every train cohort user with n_orders>=20 needs cached orders1..20.")
    sequence_ok = orders20.groupby("user_id")["order_number"].apply(
        lambda values: np.array_equal(np.sort(values.to_numpy()), np.arange(1, 21))
    )
    if not sequence_ok.all():
        raise ValueError("Prefix order numbers must be consecutive1..20.")

    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="prefix-distinct-") as temp_name:
        lookup = orders20.set_index("order_id")[["user_id", "order_number"]]
        distinct, distinct_stats = stream_prefix_distinct(
            items_path, lookup, cohort, Path(temp_name), chunksize, partitions
        )

    prefixes: list[pd.DataFrame] = []
    for prefix in PREFIXES:
        aggregate = aggregate_prefix_orders(orders20, prefix)
        aggregate["distinct_products"] = distinct[f"distinct_products_{prefix}"].reindex(
            aggregate.index
        )
        aggregate["split"] = "train"
        aggregate["inner_membership"] = inner_membership.reindex(aggregate.index)
        aggregate["prefix_orders"] = prefix
        aggregate.index.name = "user_id"
        prefixes.append(aggregate.reset_index())
    result = pd.concat(prefixes, ignore_index=True).sort_values(
        ["user_id", "prefix_orders"], kind="mergesort"
    )
    _validate_prefix_cache(result, cohort)
    sample_ids, sample_checks = _validate_scalar_sample(result, orders20, distinct, cohort, seed)
    exact20_ids, max_abs_error = _validate_full_history_overlap(raw_train, result)
    reliability = summarize_reliability(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_start = perf_counter()
    result.to_parquet(output_path, index=False, engine="pyarrow")
    parquet_seconds = perf_counter() - parquet_start
    readback = pd.read_parquet(output_path, engine="pyarrow")
    if not readback.equals(result.reset_index(drop=True)):
        raise ValueError("Parquet round trip changed values, dtypes or row order.")
    reliability_path = output_path.parent / "feature_reliability.csv"
    reliability.to_csv(reliability_path, index=False, float_format="%.17g")
    manifest = {
        "status": "complete",
        "source_hashes": source_hashes,
        "code_hash": code_hash,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": __import__("pyarrow").__version__,
        },
        "cohort": {
            "split": "official_train",
            "eligibility": "n_orders>=20",
            "customers": int(len(cohort)),
            "user_ids_sha256": hash_ids(cohort),
            "inner_membership_sha256": hash_membership(inner_membership.reindex(cohort)),
            "inner_fit_customers": int(inner_membership.reindex(cohort).eq("inner_fit").sum()),
            "inner_screen_customers": int(
                inner_membership.reindex(cohort).eq("inner_screen").sum()
            ),
        },
        "prefix_orders": list(PREFIXES),
        "features": list(FEATURES),
        "context": list(CONTEXT),
        "units": FEATURE_UNITS,
        "formula": {
            "order_history": "prior order_number 1..L only",
            "recent_order_window": 5,
            "recent_eligibility": "order_number>=2; last min(5, eligible orders) pooled rows",
            "recent_orders_per_prefix": {"5": 4, "10": 5, "20": 5},
            "reorder_rate": "sum(reordered_items)/sum(basket_size) for order_number>=2",
            "gap": "first-order structural missing excluded; 0 and capped30 retained",
            "quantile_interpolation": "linear",
            "basket_trend": "OLS slope on order_number using integer sufficient statistics",
            "jaccard": "unweighted mean adjacent intersection/union for pairs2..L",
            "distinct_products": "one prior-items scan; min first_order_number per user/product",
            "distinct_prefix_count": "count first occurrences with first_order_number<=L",
            "daytime_hours_inclusive": [9, 16],
            "gap_mean_dtype": "float32 aggregate semantics, widened to float64 before persistence",
            "persisted_numeric_dtype": "float64 features; integer context and keys",
            "undefined_values": "fail; no imputation or cohort exclusion",
        },
        "checks": {
            "rows": int(len(result)),
            "rows_per_customer": 3,
            "unique_customer_prefix_keys": True,
            "n_orders_matches_prefix": True,
            "gap_and_jaccard_counts_match_prefix_minus1": True,
            "recent_order_count_4_5_5": True,
            "distinct_monotonic": True,
            "scalar_hand_check_users": int(len(sample_ids)),
            "scalar_checks": sample_checks,
            "prefix20_exactly20_order_users": int(len(exact20_ids)),
            "prefix20_max_abs_error_non_distinct": max_abs_error,
            "parquet_round_trip_equal": True,
        },
        "distinct_scan": distinct_stats,
        "output": {
            "truncated_history_features.parquet": {
                "bytes": int(output_path.stat().st_size),
                "sha256": checksum(output_path),
            },
            "feature_reliability.csv": {
                "bytes": int(reliability_path.stat().st_size),
                "sha256": checksum(reliability_path),
            },
        },
        "parquet_write_seconds": parquet_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {"table": result, "reliability": reliability, "manifest": manifest}


def _validate_prefix_cache(result: pd.DataFrame, cohort: pd.Index) -> None:
    """Check uniqueness, coverage, counts and monotone distinct values."""
    if result.duplicated(["user_id", "prefix_orders"]).any():
        raise ValueError("Prefix cache key (user_id,prefix_orders) must be unique.")
    if len(result) != 3 * len(cohort) or not result.groupby("user_id").size().eq(3).all():
        raise ValueError("Each cohort user must have exactly three prefix rows.")
    if not result.groupby("prefix_orders")["user_id"].nunique().eq(len(cohort)).all():
        raise ValueError("Each prefix must contain the same reliability cohort.")
    for prefix, group in result.groupby("prefix_orders", sort=True):
        recent_count = {5: 4, 10: 5, 20: 5}[int(prefix)]
        if not group["n_orders"].eq(prefix).all():
            raise ValueError("Stored order counts disagree with prefix_orders.")
        if not group["n_gap_observations"].eq(prefix - 1).all():
            raise ValueError("Gap observations disagree with prefix_orders.")
        if not group["n_recent_orders"].eq(recent_count).all():
            raise ValueError("Recent order counts must be4/5/5.")
    distinct = result.pivot(index="user_id", columns="prefix_orders", values="distinct_products")
    if not (distinct[5].le(distinct[10]).all() and distinct[10].le(distinct[20]).all()):
        raise ValueError("Cumulative distinct counts must not decrease.")


def _validate_scalar_sample(
    result: pd.DataFrame,
    orders20: pd.DataFrame,
    distinct: pd.DataFrame,
    cohort: pd.Index,
    seed: int,
) -> tuple[pd.Index, dict[str, int]]:
    """Compare a fixed100-customer sample with independent scalar calculations."""
    sample = pd.Index(
        np.random.RandomState(seed).permutation(cohort.to_numpy())[: min(100, len(cohort))],
        name="user_id",
    )
    cached = result.loc[result["user_id"].isin(sample)].set_index(["user_id", "prefix_orders"])
    checks = 0
    for user_id in sample:
        rows = orders20.loc[orders20["user_id"].eq(user_id)]
        for prefix in PREFIXES:
            observed = cached.loc[(user_id, prefix)]
            expected = slow_prefix_row(
                rows,
                prefix,
                int(distinct.loc[user_id, f"distinct_products_{prefix}"]),
            )
            for feature, expected_value in expected.items():
                if not np.isclose(observed[feature], expected_value, rtol=0, atol=1e-12):
                    raise ValueError(
                        f"Locked scalar-check sample differs: {user_id=} {prefix=} {feature=}"
                    )
                checks += 1
    return sample, {"values_compared": checks, "prefixes_per_user": len(PREFIXES)}


def _validate_full_history_overlap(
    raw_train: pd.DataFrame, result: pd.DataFrame
) -> tuple[pd.Index, float]:
    """Compare prefix20 against full history only where total history is exactly20 orders."""
    exact_ids = raw_train.index[raw_train["n_orders"].eq(20)]
    prefix20 = result.loc[
        result["prefix_orders"].eq(20) & result["user_id"].isin(exact_ids)
    ].set_index("user_id")
    compared = [name for name in FEATURES if name != "distinct_products"]
    maximum = 0.0
    if len(exact_ids):
        reference = raw_train.loc[exact_ids, compared].astype("float64")
        actual = prefix20.loc[exact_ids, compared].astype("float64")
        difference = np.abs(actual.to_numpy() - reference.to_numpy())
        maximum = float(difference.max(initial=0.0))
        if not np.allclose(actual, reference, rtol=0, atol=1e-12):
            summary = pd.DataFrame(difference, index=exact_ids, columns=compared)
            raise ValueError(
                "Prefix20 differs for exactly20-order users: "
                f"{summary.max().sort_values(ascending=False).head().to_dict()}"
            )
        actual_distinct = prefix20["distinct_products"].reindex(exact_ids).astype("int64")
        expected_distinct = raw_train.loc[exact_ids, "distinct_products"].astype("int64")
        if not actual_distinct.equals(expected_distinct):
            raise ValueError("Prefix20 distinct differs for exactly20-order users.")
    return exact_ids, maximum
