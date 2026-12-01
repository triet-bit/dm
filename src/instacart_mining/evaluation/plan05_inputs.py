"""Chunked, split-filtered source adapter for Plan 05 train/validation preparation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

ORDER_COLUMNS = [
    "order_id",
    "user_id",
    "eval_set",
    "order_number",
    "order_dow",
    "order_hour_of_day",
    "days_since_prior_order",
]


def _checksum(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _filtered(
    path: Path, columns: list[str], key: str, allowed: set, chunksize: int
) -> pd.DataFrame:
    parts = []
    for frame in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        selected = frame.loc[frame[key].isin(allowed), columns]
        if not selected.empty:
            parts.append(selected)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def read_scoped_table(
    path: Path, columns: list[str], key: str, allowed: set, chunksize: int = 100000
) -> pd.DataFrame:
    """Read selected columns and authorized rows before exposing basket data to callers."""
    path = Path(path)
    if path.suffix not in (".csv", ".parquet"):
        raise ValueError(f"Unsupported scoped input format: {path.suffix}")
    if key not in columns or chunksize < 1:
        raise ValueError("Filter key must be selected and chunksize must be positive")
    if not allowed:
        return pd.DataFrame(columns=columns)
    if path.suffix == ".csv":
        return _filtered(path, columns, key, allowed, chunksize)
    return pd.read_parquet(path, columns=columns, filters=[(key, "in", list(allowed))])


def _prior_profiles(
    orders: pd.DataFrame, items: pd.DataFrame, products: pd.DataFrame, users: pd.Index
) -> pd.DataFrame:
    prior = orders.loc[orders.eval_set.eq("prior")]
    if prior.empty or set(prior.user_id) != set(users):
        raise ValueError("Each authorized user requires prior orders")
    if prior.order_id.duplicated().any() or items.duplicated(["order_id", "product_id"]).any():
        raise ValueError("Duplicate prior order/product lines")
    if set(items.order_id) != set(prior.order_id):
        raise ValueError("Missing prior item baskets")
    for column, upper in [("order_dow", 6), ("order_hour_of_day", 23)]:
        if prior[column].isna().any() or not prior[column].between(0, upper).all():
            raise ValueError(f"Invalid prior metadata {column}")
    lines = items.merge(prior[["order_id", "user_id"]], on="order_id", validate="many_to_one")
    lines = lines.merge(products, on="product_id", validate="many_to_one")
    result = pd.DataFrame(index=users)
    result["prior_order_count"] = prior.groupby("user_id").size().reindex(users)
    result["prior_item_lines"] = lines.groupby("user_id").size().reindex(users)
    for column, name, categories in [
        ("order_dow", "day", range(7)),
        ("order_hour_of_day", "hour", range(24)),
    ]:
        counts = pd.crosstab(prior.user_id, prior[column]).reindex(
            index=users, columns=list(categories), fill_value=0
        )
        shares = counts.div(result.prior_order_count, axis=0)
        shares.columns = [f"{name}_share_{int(x)}" for x in shares.columns]
        result = result.join(shares)
    for category in ("department", "aisle"):
        counts = pd.crosstab(lines.user_id, lines[f"{category}_id"]).reindex(users, fill_value=0)
        shares = counts.div(result.prior_item_lines, axis=0)
        shares.columns = [f"prior_{category}_share_{x}" for x in shares.columns]
        result = result.join(shares)
    return result.rename_axis("user_id").reset_index()


def prepare_inputs(
    ids_path: Path,
    orders_path: Path,
    prior_items_path: Path,
    final_items_path: Path,
    products_path: Path,
    output: Path,
    split: str = "validation",
    chunksize: int = 100000,
    source_access_lock: Path | None = None,
) -> dict:
    """Prepare authorized aggregate inputs atomically; resume only matching complete artifacts.

    The split gate runs before all I/O. CSV source rows are filtered by authorized IDs
    before joins, data-quality validation or basket values are inspected. Source byte
    checksums identify input files without interpreting unauthorized customers' outcomes.
    Output is a new owned directory; no existing file or upstream source is overwritten.
    """
    if split == "test":
        from instacart_mining.evaluation.final_stage_gate import verify_source_lock

        if source_access_lock is None:
            raise ValueError(
                "Only train/validation without source access lock; test requires approval"
            )
        record = verify_source_lock(source_access_lock)
        authorized = pd.read_csv(record["research_split_path"])
        expected = set(authorized.loc[authorized["split"].eq("test"), "user_id"])
        requested = pd.read_csv(ids_path)
        if set(requested.user_id) != expected or not requested.user_id.is_unique:
            raise ValueError("Research test ID authorization mismatch")
        for source in (orders_path, prior_items_path, final_items_path, products_path):
            if str(Path(source).resolve()) not in record["files"]:
                raise ValueError("Unbound test source")
    if split not in ("train", "validation", "test"):
        raise ValueError("Only train/validation split preparation is permitted")
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    paths = {
        name: Path(path).resolve()
        for name, path in dict(
            ids=ids_path,
            orders=orders_path,
            prior_items=prior_items_path,
            final_items=final_items_path,
            products=products_path,
        ).items()
    }
    output = Path(output).resolve()
    if any(output == path or output in path.parents for path in paths.values()):
        raise ValueError("Output directory contains a source; refusing overwrite")
    sources = {key: {"path": str(path), "sha256": _checksum(path)} for key, path in paths.items()}
    if output.exists():
        manifest_path = output / "inputs_manifest.json"
        if not manifest_path.exists():
            raise FileExistsError(f"Existing unowned or incomplete output: {output}")
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("status") != "complete"
            or manifest.get("sources") != sources
            or manifest.get("split") != split
        ):
            raise ValueError("Source checksum/split mutation prevents resume")
        for filename, expected in manifest["outputs"].items():
            if not (output / filename).is_file() or _checksum(output / filename) != expected:
                raise ValueError(f"Output checksum mismatch: {filename}")
        return manifest
    ids_frame = pd.read_csv(paths["ids"])
    if "user_id" not in ids_frame or ids_frame.user_id.isna().any():
        raise ValueError("IDs require nonmissing user_id")
    if ids_frame.empty or ids_frame.user_id.duplicated().any():
        raise ValueError("IDs must be nonempty and unique")
    if "split" in ids_frame and not ids_frame.split.eq(split).all():
        raise ValueError("IDs split does not match authorized split")
    users = pd.Index(ids_frame.user_id, name="user_id")
    orders = _filtered(paths["orders"], ORDER_COLUMNS, "user_id", set(users), chunksize)
    if set(orders.user_id) != set(users):
        raise ValueError("Missing authorized users in orders")
    if orders.order_id.duplicated().any() or orders.duplicated(["user_id", "order_number"]).any():
        raise ValueError("Duplicate authorized orders")
    if not orders.eval_set.isin(["prior", "train", "test"]).all():
        raise ValueError("Unknown authorized eval_set")
    prior_order_ids = set(orders.loc[orders.eval_set.eq("prior"), "order_id"])
    final_order_ids = set(orders.loc[orders.eval_set.eq("train"), "order_id"])
    prior_items = _filtered(
        paths["prior_items"], ["order_id", "product_id"], "order_id", prior_order_ids, chunksize
    )
    final_items = _filtered(
        paths["final_items"],
        ["order_id", "product_id", "reordered"],
        "order_id",
        final_order_ids,
        chunksize,
    )
    needed_products = set(prior_items.product_id) | set(final_items.product_id)
    products = _filtered(
        paths["products"],
        ["product_id", "aisle_id", "department_id"],
        "product_id",
        needed_products,
        chunksize,
    )
    if (
        set(products.product_id) != needed_products
        or products.product_id.duplicated().any()
        or products.isna().any().any()
    ):
        raise ValueError("Incomplete or duplicate product metadata")
    profiles = _prior_profiles(orders, prior_items, products, users)
    tables = dict(
        orders=orders,
        prior_items=prior_items,
        final_items=final_items,
        products=products,
        prior_shares=profiles,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        for name, table in tables.items():
            table.to_parquet(temporary / f"{name}.parquet", index=False)
        manifest = dict(
            schema_version=1,
            status="complete",
            split=split,
            sources=sources,
            new_clustering_fits=0,
            users=len(users),
            ordered_ids_hash=hashlib.sha256(
                json.dumps([int(x) for x in users]).encode()
            ).hexdigest(),
            rows={name: len(table) for name, table in tables.items()},
            outputs={
                f"{name}.parquet": _checksum(temporary / f"{name}.parquet") for name in tables
            },
            timing_denominator="prior orders per user",
            category_denominator="prior item lines per user",
            pooled_weights=dict(timing="prior_order_count", categories="prior_item_lines"),
        )
        # Detect concurrent source mutation before publishing a complete snapshot.
        if any(_checksum(path) != sources[name]["sha256"] for name, path in paths.items()):
            raise ValueError("Source checksum changed during preparation")
        (temporary / "inputs_manifest.json").write_text(json.dumps(manifest, indent=2))
        if output.exists():
            raise FileExistsError(output)
        os.rename(temporary, output)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
