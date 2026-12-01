"""Build validation C20 H2 history cache with bounded raw CSV ingestion and audit."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from instacart_mining.evaluation.compact_models import atomic_json, load_bundle
from instacart_mining.features.h2_prefix import adjusted_prefix_views
from instacart_mining.features.history_adjusted import H2
from prepare_h2_history import checksum

ROOT = Path(__file__).resolve().parents[1]


def prepare(manifest: Path, output: Path) -> dict:
    """Scope raw prior records, build all views and independently audit nine features."""
    start = time.perf_counter()
    bundle = load_bundle(manifest)
    cohort = bundle["validation"].loc[lambda f: f.n_orders.ge(20)]
    source_paths = [ROOT / "data/orders.csv", ROOT / "data/order_products__prior.csv", manifest]
    binding = {str(p.resolve()): checksum(p) for p in source_paths}
    marker = output / "manifest.json"
    if marker.exists():
        meta = json.loads(marker.read_text())
        if meta["binding"] != binding:
            raise ValueError("History binding changed")
        for p, h in meta["checksums"].items():
            if checksum(output / p) != h:
                raise ValueError("History cache changed")
        return meta
    orders = pd.read_csv(source_paths[0])
    orders = orders.loc[orders.user_id.isin(cohort.index) & orders.eval_set.eq("prior")].copy()
    counts = orders.groupby("user_id").size().reindex(cohort.index)
    np.testing.assert_array_equal(counts, cohort.n_orders)
    orders["split"] = "validation"
    chunks = []
    for chunk in pd.read_csv(
        source_paths[1],
        usecols=["order_id", "product_id"],
        dtype={"order_id": "int32", "product_id": "int32"},
        chunksize=1000000,
    ):
        chunks.append(chunk.loc[chunk.order_id.isin(orders.order_id)])
    items = pd.concat(chunks, ignore_index=True)
    views = adjusted_prefix_views(orders, items)
    for window, frame in views.items():
        if set(frame.index) != set(cohort.index):
            raise ValueError("C20 coverage mismatch")
    np.testing.assert_allclose(
        views["full"].loc[cohort.index, list(H2)], cohort[list(H2)], rtol=1e-10, atol=1e-10
    )
    # Independent scalar incidence, pair enumeration and NumPy linear quantiles.
    selected = np.random.default_rng(4200).choice(cohort.index, 20, replace=False)
    small_orders = orders.loc[orders.user_id.isin(selected)]
    baskets = {
        oid: set(g.product_id)
        for oid, g in items.loc[items.order_id.isin(small_orders.order_id)].groupby("order_id")
    }
    for uid in selected:
        history = small_orders.loc[small_orders.user_id.eq(uid)].sort_values("order_number")
        for window in views:
            rows = history if window == "full" else history.iloc[: int(window)]
            n = len(rows)
            bs = [baskets[o] for o in rows.order_id]
            gap = rows.days_since_prior_order.to_numpy()[1:]
            sizes = np.array([len(b) for b in bs])
            incidence = Counter(p for b in bs for p in b)
            expected = dict(
                mean_gap=float(np.float32(gap.mean())),
                gap_iqr=np.diff(np.quantile(gap, [0.25, 0.75]))[0],
                mean_basket=sizes.mean(),
                basket_iqr=np.diff(np.quantile(sizes, [0.25, 0.75]))[0],
                expected_distinct_3_orders=sum(
                    1 - (comb(n - d, 3) if n - d >= 3 else 0) / comb(n, 3)
                    for d in incidence.values()
                ),
                basket_jaccard_mean=np.mean(
                    [len(a & b) / len(a | b) for a, b in zip(bs[:-1], bs[1:], strict=True)]
                ),
                daytime_order_share=sum(9 <= h <= 16 for h in rows.order_hour_of_day) / n,
            )
            for column, name in [("order_hour_of_day", "hour"), ("order_dow", "weekday")]:
                values = rows[column].tolist()
                expected[name + "_pairwise_concentration"] = sum(
                    values[i] == values[j] for i in range(n) for j in range(i + 1, n)
                ) / comb(n, 2)
            np.testing.assert_allclose(
                views[window].loc[uid, list(H2)], [expected[f] for f in H2], rtol=1e-10, atol=1e-10
            )
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for w, f in views.items():
        path = output / f"h2_prefix_{w}.parquet"
        f.loc[cohort.index].reset_index().to_parquet(path, index=False)
        paths[w] = path.name
    meta = dict(
        status="complete",
        schema_version=1,
        split="validation",
        policy="prefix_from_first_prior",
        source_hash=bundle["manifest"]["source_hash"],
        history_count_column="n_orders",
        raw_verification_passed=True,
        binding=binding,
        verification_evidence=dict(
            users_checked=20,
            seed=4200,
            features=list(H2),
            method="Independent scalar incidence/combinatorics/pairs/linear quantiles",
            full_history_equivalence=True,
            rtol=1e-10,
            atol=1e-10,
        ),
        representations={
            "H2": dict(
                feature_definition_hash=checksum(
                    ROOT / "src/instacart_mining/features/history_adjusted.py"
                ),
                views=paths,
            )
        },
        checksums={p: checksum(output / p) for p in paths.values()},
        cohort_n=len(cohort),
        seconds=time.perf_counter() - start,
        test_access=False,
    )
    atomic_json(marker, meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    result = prepare(a.manifest, a.output)
    print(json.dumps({k: result[k] for k in ("status", "cohort_n", "seconds")}))
