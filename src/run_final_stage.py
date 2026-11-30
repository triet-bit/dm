"""Two-stage final authorization, deterministic preparation and one-shot evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from threadpoolctl import threadpool_limits

from instacart_mining.evaluation.compact_models import (
    canonical_key,
    digest,
    load_bundle,
    load_checkpoint,
)
from instacart_mining.evaluation.final_stage_gate import (
    create_source_lock,
    evaluation_lock,
    verify_source_lock,
)
from instacart_mining.evaluation.plan05_inputs import prepare_inputs
from instacart_mining.evaluation.plan05_runner import _context, run_final_test
from instacart_mining.features.h2_prefix import adjusted_prefix_views
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/single/final_stage_v1"
VAL = ROOT / "artifacts/single/plan05/h2_business_validation_v2/validation_final"
EXP = VAL.parent / "experiment.json"
MID = "7160953fa21a872f5bd7fd01c002308f73c335adb406ea7a3cd8b8f139575bd7"


def write(path: Path, value: dict) -> None:
    """Publish metadata with explicit directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def lock_sources() -> None:
    """Authorize exact frozen model/raw-source inputs, no test feature access."""
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "final_model_source_lock.json"
    if target.exists():
        verify_source_lock(target)
        return
    validation = json.loads((VAL / "plan05_manifest.json").read_text())
    for n, h in validation["artifact_hashes"].items():
        if checksum(VAL / n) != h:
            raise ValueError("Validation checksum mismatch")
    recommendation = json.loads((VAL / "validation_model_recommendation.json").read_text())
    if checksum(VAL / "plan05_manifest.json") != recommendation["validation_manifest_sha256"]:
        raise ValueError("Recommendation binding mismatch")
    model = next(m for m in validation["models"] if m["model_id"] == MID)
    files = [
        ROOT / "data" / n
        for n in (
            "orders.csv",
            "order_products__prior.csv",
            "order_products__train.csv",
            "products.csv",
        )
    ]
    files += [
        ROOT / "artifacts/customer_split.csv",
        Path(model["run_path"]),
        VAL / "plan05_manifest.json",
        EXP,
        ROOT / "artifacts/single/plan03a/bound/upstream.json",
    ]
    files += [
        ROOT / "src/run_final_stage.py",
        ROOT / "src/instacart_mining/evaluation/final_stage_gate.py",
        ROOT / "src/instacart_mining/evaluation/plan05_inputs.py",
        ROOT / "src/instacart_mining/features/h2_prefix.py",
    ]
    bundle = load_bundle(ROOT / "artifacts/single/plan03a/bound/upstream.json")
    files += [
        ROOT / "artifacts/single/plan03a/bound" / n
        for n in ("train.parquet", "validation.parquet", "sample.parquet")
    ]
    files += [ROOT / "src/instacart_mining/evaluation/plan05_runner.py"]
    saved = load_checkpoint(
        Path(model["run_path"]),
        canonical_key(bundle, bundle["representations"][0], model["config"]),
    )
    if saved["config"] != dict(algorithm="gmm", k=2, seed=42, covariance_type="tied"):
        raise ValueError("Final model mismatch")
    payload = dict(
        schema_version="final-source-lock-v1",
        owner_approved=True,
        approved_by="Project owner; explicit two-stage authorization",
        timestamp=datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(),
        model_id=MID,
        configuration=saved["config"],
        representation=saved["pipeline"].spec,
        checkpoint=str(Path(model["run_path"]).resolve()),
        research_split_path=str((ROOT / "artifacts/customer_split.csv").resolve()),
        files={str(p.resolve()): checksum(p) for p in files},
        validation_rationale=recommendation,
        access_scope=("Deterministic preparation only; prediction/scoring require evaluation lock"),
        test_protocol=dict(
            metric_sample_n=5000,
            metric_sample_seed=5400,
            bootstrap_repetitions=500,
            bootstrap_seed=5100,
            contrast="cluster0-minus-cluster1",
            cohorts=["3–5", "6–10", "11–20", "21–50", "51–99"],
            outcomes=[
                "next_basket_size",
                "next_reorder_rate",
                "next_new_product_count",
                "next_gap",
            ],
            eligibility="Research-test users with observed released final baskets; no imputation",
            preprocessing_refit=False,
            clustering_refit=False,
        ),
    )
    create_source_lock(target, payload)
    print("Source-access lock enforced; test content not accessed")


def prepare_test() -> None:
    """Read test history only after verified source lock; no model inference/outcome scoring."""
    lock = OUT / "final_model_source_lock.json"
    verify_source_lock(lock)
    marker = OUT / "test_preparation.json"
    if marker.exists():
        m = json.loads(marker.read_text())
        for n, h in m["files"].items():
            if checksum(Path(n)) != h:
                raise ValueError("Prepared test checksum mismatch")
        return
    split = pd.read_csv(ROOT / "artifacts/customer_split.csv")
    ids = split.loc[split["split"].eq("test"), "user_id"].sort_values().reset_index(drop=True)
    if len(ids) != 30932:
        raise ValueError("Test population mismatch")
    pd.DataFrame(dict(user_id=ids, split="test")).to_csv(OUT / "test_ids.csv", index=False)
    scoped = OUT / "test_inputs"
    prepare_inputs(
        OUT / "test_ids.csv",
        ROOT / "data/orders.csv",
        ROOT / "data/order_products__prior.csv",
        ROOT / "data/order_products__train.csv",
        ROOT / "data/products.csv",
        scoped,
        split="test",
        source_access_lock=lock,
    )
    orders = pd.read_parquet(scoped / "orders.parquet")
    prior = orders.loc[orders.eval_set.eq("prior")].copy()
    items = pd.read_parquet(scoped / "prior_items.parquet")
    features = adjusted_prefix_views(prior, items, minimum_history=3, windows=("full",))["full"]
    features["n_orders"] = prior.groupby("user_id").size()
    features = features.loc[ids].reset_index()
    features["split"] = "test"
    features.to_parquet(OUT / "test_features.parquet", index=False)
    prepared = [OUT / "test_features.parquet", *scoped.glob("*.parquet")]
    write(
        marker,
        dict(
            status="complete",
            ids_hash=digest(ids.tolist()),
            source_lock_id=json.loads(lock.read_text())["lock_id"],
            files={str(p.resolve()): checksum(p) for p in prepared},
            model_predictions_created=False,
            outcome_metrics_created=False,
        ),
    )
    print("Test inputs prepared; no predictions/outcome scoring")


def bind_evaluation() -> None:
    """Preserve validation artifacts; extend metadata and use official exclusive lock."""
    verify_source_lock(OUT / "final_model_source_lock.json")
    prep = json.loads((OUT / "test_preparation.json").read_text())
    for n, h in prep["files"].items():
        if checksum(Path(n)) != h:
            raise ValueError("Materialized test inputs changed")
    target = OUT / "final_model_lock.json"
    if target.exists():
        return
    spec = json.loads(EXP.read_text())
    for key in ("upstream_manifest", "shortlist"):
        spec[key] = str((EXP.parent / spec[key]).resolve())
    for key in ("validation_path", "prior_shares_path"):
        spec["profiles"][key] = str((EXP.parent / spec["profiles"][key]).resolve())
    spec["sources"]["validation"] = {
        k: str((EXP.parent / v).resolve()) for k, v in spec["sources"]["validation"].items()
    }
    spec["provenance_files"] = [
        str((EXP.parent / p).resolve()) for p in spec.get("provenance_files", [])
    ]
    paths = {
        k: str((OUT / "test_inputs" / v).resolve())
        for k, v in dict(
            orders_path="orders.parquet",
            prior_items_path="prior_items.parquet",
            final_items_path="final_items.parquet",
            products_path="products.parquet",
        ).items()
    }
    spec["test_spec"] = dict(
        locked=True,
        features_path=str(OUT / "test_features.parquet"),
        profiles_path=str(OUT / "test_features.parquet"),
        prior_shares_path=str(OUT / "test_inputs/prior_shares.parquet"),
        ids_hash=prep["ids_hash"],
        sources=paths,
        file_hashes=prep["files"],
        scoring_sample_seed=5400,
        scoring_sample_n=5000,
        bootstrap_seed=5100,
    )
    write(OUT / "experiment.json", spec)
    context = _context(OUT / "experiment.json")
    dest = OUT / "validation_binding"
    dest.mkdir(exist_ok=True)
    original = json.loads((VAL / "plan05_manifest.json").read_text())
    for name in original["artifact_hashes"]:
        shutil.copyfile(VAL / name, dest / name)
    extended = dict(
        original,
        input_hash=context["input_hash"],
        input_files=context["files"],
        test_spec=spec["test_spec"],
        provenance_extension=dict(
            original_validation_manifest_sha256=checksum(VAL / "plan05_manifest.json"),
            source_lock=checksum(OUT / "final_model_source_lock.json"),
            explanation="Metadata-only extension; validation results not recomputed",
        ),
    )
    write(dest / "plan05_manifest.json", extended)
    selection = dict(
        model_ids=[MID],
        rationale="Owner selected GMM tied2 after Plan01–05 review; "
        + "quality, stability and conditional behavior; imbalance/history caveats retained",
        test_approved=True,
        approved_by="Project owner explicit final and two-stage approval",
        approved_at=datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(),
        cluster_names={MID: {"0": "Variety-oriented Shoppers", "1": "Routine-oriented Shoppers"}},
    )
    evaluation_lock(target, extended, selection, OUT / "final_model_source_lock.json")
    print("Official evaluation lock created; no test prediction/outcome scoring")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["source-lock", "prepare", "evaluation-lock", "evaluate"])
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage == "source-lock":
            lock_sources()
        elif a.stage == "prepare":
            prepare_test()
        elif a.stage == "evaluation-lock":
            bind_evaluation()
        else:
            verify_source_lock(OUT / "final_model_source_lock.json")
            run_final_test(
                OUT / "experiment.json",
                OUT / "validation_binding",
                OUT / "final_model_lock.json",
                OUT / "test_results",
            )
