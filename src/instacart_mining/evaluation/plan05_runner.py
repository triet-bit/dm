"""Fit-free Plan05 orchestration with content-bound checkpoints and a test gate."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from instacart_mining.evaluation.compact_models import (
    atomic_json,
    canonical_key,
    digest,
    load_bundle,
    load_checkpoint,
    read_table,
)
from instacart_mining.evaluation.plan03_diagnostics import (
    history_eta_squared,
    silhouette_diagnostics,
)
from instacart_mining.evaluation.plan05_inputs import ORDER_COLUMNS, read_scoped_table
from instacart_mining.evaluation.plan05_outcomes import build_future_outcomes, summarize_future
from instacart_mining.evaluation.plan05_profiles import profile_customers
from instacart_mining.evaluation.plan05_publication import generate_report, validate_final_lock

OUTCOMES = {
    "next_basket_size": "Distinct product IDs; duplicate order/product lines rejected",
    "next_reorder_rate": "Sum binary reordered flags / final item lines; prior union checked",
    "next_new_product_count": "Distinct final product IDs absent from union of prior products",
    "next_gap": "Final days_since_prior_order; zero valid; 30 is capped",
    "category_shares": "Per-user final item line shares; pooled reported separately",
}


def file_hash(path: Path) -> str:
    """Hash a file without loading its full contents into RAM."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _path(base: Path, value: str) -> Path:
    return (base / value).resolve()


def _atomic_table(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False)
    else:
        frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _frame(path: Path, ids: pd.Index) -> pd.DataFrame:
    frame = read_table(path).set_index("user_id")
    if not frame.index.is_unique or frame.index.hasnans or set(frame.index) != set(ids):
        raise ValueError("Aggregate profile IDs must equal the authorized split IDs")
    return frame.loc[ids]


def _context(path: Path) -> dict:
    path = path.resolve()
    spec = _json(path)
    if spec.get("schema_version") != 1:
        raise ValueError("Expected Plan05 schema_version 1")
    upstream = _path(path.parent, spec["upstream_manifest"])
    shortlist = _path(path.parent, spec["shortlist"])
    bundle = load_bundle(upstream)
    selected = _json(shortlist)
    if selected.get("status") != "complete" or selected.get("approved") is not True:
        raise ValueError("Dependency gate: complete approved Plan04 shortlist required")
    models = selected.get("models", [])
    reps = {r["id"]: r for r in bundle["representations"]}
    if not 1 <= len(models) <= 3 or len({m["model_id"] for m in models}) != len(models):
        raise ValueError("Require one to three distinct finalist models")
    selected_rep_ids = {m["rep_id"] for m in models}
    if len(selected_rep_ids) != 1:
        raise ValueError("Plan05 finalists must use one frozen representation")
    files = {
        str(path): file_hash(path),
        str(upstream): file_hash(upstream),
        str(shortlist): file_hash(shortlist),
    }
    for key in ("train_path", "validation_path", "sample_ids_path"):
        p = _path(upstream.parent, bundle["manifest"][key])
        files[str(p)] = file_hash(p)
    for m in models:
        if m["config"]["algorithm"] not in ("kmeans", "gmm"):
            raise ValueError("Only K-means/GMM allowed")
        p = _path(shortlist.parent, m["run_path"])
        m["run_path"] = str(p)
        files[str(p)] = file_hash(p)
        key = canonical_key(bundle, reps[m["rep_id"]], m["config"])
        if m.get("fit_key", key) != key:
            raise ValueError("Declared fit identity differs from full-train protocol")
        m["fit_key"] = key
        m["run_sha256"] = files[str(p)]
    profile_path = _path(path.parent, spec["profiles"]["validation_path"])
    files[str(profile_path)] = file_hash(profile_path)
    if spec["profiles"].get("prior_shares_path"):
        p = _path(path.parent, spec["profiles"]["prior_shares_path"])
        files[str(p)] = file_hash(p)
    for value in spec["sources"]["validation"].values():
        p = _path(path.parent, value)
        files[str(p)] = file_hash(p)
    for name in ("evidence_tables",):
        for value in spec.get(name, {}).values():
            p = _path(path.parent, value)
            files[str(p)] = file_hash(p)
    for value in spec.get("provenance_files", []):
        p = _path(path.parent, value)
        files[str(p)] = file_hash(p)
    code_files = [
        *Path(__file__).parent.glob("plan05_*.py"),
        Path(__file__).parent / "compact_models.py",
        Path(__file__).parent / "plan03_diagnostics.py",
        Path(__file__).parents[1] / "visualization" / "plan05_profiles.py",
    ]
    for code in code_files:
        files[str(code.resolve())] = file_hash(code)
    bootstrap = spec.get("bootstrap", {"replicates": 500, "seed": 5100})
    if bootstrap != {"replicates": 500, "seed": 5100}:
        raise ValueError("Locked bootstrap requires replicates=500, seed=5100")
    hashes = {split: digest(bundle[split].index.tolist()) for split in ("train", "validation")}
    return dict(
        spec=spec,
        path=path,
        bundle=bundle,
        models=models,
        files=files,
        input_hash=digest(files),
        split_hashes=hashes,
        representation_id=next(iter(selected_rep_ids)),
    )


def preflight(manifest: Path) -> dict:
    """Validate dependencies without unpickling models, predicting, or reading test."""
    context = _context(manifest)
    return dict(
        status="READY_TO_RUN",
        phase="preflight",
        new_fits_required=0,
        models=len(context["models"]),
        input_hash=context["input_hash"],
        test_accessed=False,
        input_files=context["files"],
    )


def _load_models(context: dict) -> dict:
    bundle = context["bundle"]
    results = {}
    for m in context["models"]:
        result = load_checkpoint(Path(m["run_path"]), m["fit_key"])
        if not isinstance(result["model"], (KMeans, GaussianMixture)):
            raise ValueError("Frozen estimator is not K-means/GMM")
        if not np.array_equal(result["train_ids"], bundle["train"].index) or not np.array_equal(
            result["validation_ids"], bundle["validation"].index
        ):
            raise ValueError("Frozen model train/validation IDs differ")
        rep = next(r for r in bundle["representations"] if r["id"] == m["rep_id"])
        if result["pipeline"].spec != rep:
            raise ValueError("Frozen representation specification differs")
        if result.get("config") != m["config"] or result.get("rep_id") != m["rep_id"]:
            raise ValueError("Frozen model config differs from shortlisted specification")
        results[m["model_id"]] = result
    return results


def _outcomes(context: dict, split: str, ids: pd.Index) -> tuple[pd.DataFrame, dict]:
    """Read only authorized rows before joins so unrelated baskets stay unread.

    Orders are filtered by authorized user IDs first; item tables are then filtered
    by the resulting prior/observed-final order IDs and products by the needed IDs.
    This prevents loading the full prior-item table or inspecting unauthorized
    customers' baskets during validation and final test.
    """
    base = context["path"].parent
    paths = {key: _path(base, value) for key, value in context["spec"]["sources"][split].items()}
    orders = read_scoped_table(paths["orders_path"], ORDER_COLUMNS, "user_id", set(ids.tolist()))
    prior_ids = set(orders.loc[orders.eval_set.eq("prior"), "order_id"])
    final_ids = set(orders.loc[orders.eval_set.eq("train"), "order_id"])
    prior_items = read_scoped_table(
        paths["prior_items_path"], ["order_id", "product_id"], "order_id", prior_ids
    )
    final_items = read_scoped_table(
        paths["final_items_path"], ["order_id", "product_id", "reordered"], "order_id", final_ids
    )
    needed_products = set(prior_items.product_id) | set(final_items.product_id)
    products = read_scoped_table(
        paths["products_path"],
        ["product_id", "aisle_id", "department_id"],
        "product_id",
        needed_products,
    )
    return build_future_outcomes(ids.tolist(), orders, prior_items, final_items, products)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _supplement_raw(
    context: dict, raw: pd.DataFrame, shares_path: str | None = None
) -> pd.DataFrame:
    spec = context["spec"]["profiles"]
    path = shares_path if shares_path is not None else spec.get("prior_shares_path")
    if not path:
        return raw
    shares = _frame(_path(context["path"].parent, path), raw.index)
    overlap = set(raw).intersection(shares)
    if overlap:
        raise ValueError("Prior shares duplicate upstream raw columns; supply disjoint tables")
    timing = [c for c in shares if c.startswith(("hour_share_", "day_share_"))]
    categories = [
        c for c in shares if c.startswith(("prior_department_share_", "prior_aisle_share_"))
    ]
    spec["timing_columns"] = list(dict.fromkeys(spec.get("timing_columns", []) + timing))
    spec["category_columns"] = list(dict.fromkeys(spec.get("category_columns", []) + categories))
    spec["pooled_denominators"] = {
        **spec.get("pooled_denominators", {}),
        **dict.fromkeys(timing, "prior_order_count"),
        **dict.fromkeys(categories, "prior_item_lines"),
    }
    return raw.join(shares)


def _selection_and_pooled(
    directory: Path,
    model_id: str,
    raw: pd.DataFrame,
    outcomes: pd.DataFrame,
    labels: pd.Series,
    spec: dict,
) -> None:
    bias, pooled = [], []
    for cluster in labels.unique():
        ids = labels.index[labels.eq(cluster)]
        for cohort, subset in [
            ("all", ids),
            ("observed", ids[ids.isin(outcomes.index)]),
            ("missing", ids[~ids.isin(outcomes.index)]),
        ]:
            for feature in spec["scalar_columns"] + spec.get("context_columns", []):
                values = raw.loc[subset, feature]
                bias.append(
                    dict(
                        model_id=model_id,
                        cluster=cluster,
                        cohort=cohort,
                        feature=feature,
                        n=len(values),
                        n_valid=int(values.notna().sum()),
                        mean=values.mean(),
                        median=values.median(),
                    )
                )
        for feature, denominator in spec.get("pooled_denominators", {}).items():
            weights = raw.loc[ids, denominator].to_numpy(float)
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("Pooled denominators must be finite positive counts")
            values = raw.loc[ids, feature].to_numpy(float)
            pooled.append(
                dict(
                    model_id=model_id,
                    cluster=cluster,
                    feature=feature,
                    denominator=denominator,
                    per_user_mean=values.mean(),
                    pooled_share=np.average(values, weights=weights),
                    n=len(ids),
                    denominator_sum=weights.sum(),
                )
            )
    _atomic_table(directory / "profile_selection_bias.csv", pd.DataFrame(bias))
    _atomic_table(
        directory / "pooled_shares.csv",
        pd.DataFrame(
            pooled,
            columns=[
                "model_id",
                "cluster",
                "feature",
                "denominator",
                "per_user_mean",
                "pooled_share",
                "n",
                "denominator_sum",
            ],
        ),
    )


def _stage(
    context: dict,
    output: Path,
    split: str,
    frame: pd.DataFrame,
    raw: pd.DataFrame,
    outcomes: pd.DataFrame,
    models: dict,
) -> None:
    profile_spec = context["spec"]["profiles"]
    for m in context["models"]:
        start = time.perf_counter()
        model_id = m["model_id"]
        directory = output / ("model_" + digest(model_id)[:20])
        directory.mkdir(exist_ok=True)
        marker = directory / "checkpoint.json"
        if marker.exists():
            check = _json(marker)
            valid = check.get("input_hash") == context["input_hash"]
            valid &= all(
                (directory / name).exists() and file_hash(directory / name) == sha
                for name, sha in check.get("files", {}).items()
            )
            if valid:
                continue
            raise ValueError("Checkpoint checksum/identity mismatch; use a new output directory")
        result = models[model_id]
        predict_start = time.perf_counter()
        labels = pd.Series(
            result["model"].predict(result["pipeline"].transform(frame)),
            index=frame.index,
            name="cluster",
        )
        if hasattr(result["model"], "predict_proba"):
            from instacart_mining.evaluation.plan03_diagnostics import posterior_summary

            posterior = result["model"].predict_proba(result["pipeline"].transform(frame))
            prediction = frame[result["pipeline"].spec["features"]].copy()
            prediction["n_orders"] = frame[context["bundle"]["manifest"]["history_column"]]
            prediction["cluster_id"] = labels
            for component in range(posterior.shape[1]):
                prediction[f"posterior_{component}"] = posterior[:, component]
            prediction["max_posterior"] = posterior.max(axis=1)
            prediction["normalized_entropy"] = -(
                posterior * np.log(np.maximum(posterior, 1e-300))
            ).sum(axis=1) / np.log(posterior.shape[1])
            prediction.rename_axis("customer_id").reset_index().to_parquet(
                directory / "predictions.parquet", index=False
            )
            _atomic_table(
                directory / "posterior_diagnostics.csv",
                pd.DataFrame([dict(model_id=model_id, **posterior_summary(posterior))]),
            )
        predict_seconds = time.perf_counter() - predict_start
        score_start = time.perf_counter()
        if split == "validation" and not np.array_equal(labels, result["validation_labels"]):
            raise ValueError("Frozen validation predictions differ from upstream labels")
        scalar = profile_spec["scalar_columns"] + profile_spec.get("context_columns", [])
        profile = profile_customers(
            raw,
            labels,
            scalar,
            profile_spec["history_column"],
            profile_spec.get("timing_columns", []),
            profile_spec.get("category_columns", []),
            result["pipeline"].spec["features"],
        )
        profile["profiles"]["unit"] = (
            profile["profiles"]
            .feature.map(profile_spec.get("units", {}))
            .fillna("upstream raw units")
        )
        if scalar:
            from instacart_mining.visualization.plan05_profiles import plot_profiles

            plot_profiles(profile["profiles"][profile["profiles"].feature.isin(scalar)], directory)
        for name, key in [
            ("customer_profiles", "profiles"),
            ("conditional_profiles", "conditional"),
            ("cluster_sizes", "sizes"),
            ("standardized_profiles", "standardized"),
            ("profile_effects", "effects"),
        ]:
            _atomic_table(directory / f"{name}.csv", profile[key].assign(model_id=model_id))
        (directory / "cluster_profile_cards.md").write_text(
            f"# Model {model_id}\n\n" + profile["cards"], encoding="utf-8"
        )
        future = summarize_future(
            outcomes, labels, raw[profile_spec["history_column"]], bootstrap=500, seed=5100
        )
        for name, table in future.items():
            if isinstance(table, pd.DataFrame):
                _atomic_table(directory / f"future_{name}.csv", table.assign(model_id=model_id))
        _atomic_table(directory / "labels.csv", labels.rename_axis("user_id").reset_index())
        native = result["pipeline"].transform(frame)
        if split == "test":
            sample = np.sort(
                np.random.default_rng(5400).choice(len(frame), min(5000, len(frame)), replace=False)
            )
        else:
            sample = context["bundle"]["sample_indices"]
        from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

        scores = {}
        # This is the frozen candidate's native geometry. Historical R0/R1
        # references are not supplied by the single-H2 upstream binding.
        for space, values in [("native_H2", native)]:
            samples, _, _ = silhouette_diagnostics(
                values[sample], labels.to_numpy()[sample], frame.index[sample].to_numpy()
            )
            valid = 1 < labels.iloc[sample].nunique() < len(sample)
            scores[f"silhouette_{space}"] = samples.silhouette.mean() if valid else None
            scores[f"negative_pct_{space}"] = (
                100 * (samples.silhouette < 0).mean() if valid else None
            )
            scores[f"davies_bouldin_{space}"] = (
                float(davies_bouldin_score(values[sample], labels.iloc[sample])) if valid else None
            )
            scores[f"calinski_harabasz_{space}"] = (
                float(calinski_harabasz_score(values[sample], labels.iloc[sample]))
                if valid
                else None
            )
            scores[f"metric_status_{space}"] = "complete" if valid else "undefined"
            _atomic_table(directory / f"silhouette_samples_{space}.csv", samples)
        scores.update(
            history_eta_squared=history_eta_squared(
                raw[profile_spec["history_column"]].to_numpy(), labels.to_numpy()
            ),
            n=len(frame),
            sample_n=len(sample),
            sample_ids_hash=digest(frame.index[sample].tolist()),
            model_id=model_id,
            split=split,
        )
        _atomic_table(directory / "internal_metrics.csv", pd.DataFrame([scores]))
        _selection_and_pooled(directory, model_id, raw, outcomes, labels, profile_spec)
        _atomic_table(
            directory / "resource_log.csv",
            pd.DataFrame(
                [
                    dict(
                        model_id=model_id,
                        split=split,
                        stage_seconds=time.perf_counter() - start,
                        predict_seconds=predict_seconds,
                        score_io_seconds=time.perf_counter() - score_start,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        new_fits=0,
                    )
                ]
            ),
        )
        atomic_json(
            marker,
            dict(
                status="complete",
                input_hash=context["input_hash"],
                files={
                    p.name: file_hash(p)
                    for p in directory.iterdir()
                    if p.is_file() and p.name != marker.name
                },
            ),
        )


def _collect(output: Path) -> None:
    directories = sorted(output.glob("model_*"))
    for name in (
        "customer_profiles",
        "conditional_profiles",
        "cluster_sizes",
        "standardized_profiles",
        "profile_effects",
        "internal_metrics",
        "resource_log",
        "profile_selection_bias",
        "pooled_shares",
    ):
        tables = [_read_csv(d / f"{name}.csv") for d in directories]
        frame = pd.concat(tables, ignore_index=True)
        _atomic_table(output / f"{name}.csv", frame)
        if name == "customer_profiles":
            _atomic_table(output / "customer_profiles.parquet", frame)
    names = set(p.name for d in directories for p in d.glob("future_*.csv"))
    for name in names:
        _atomic_table(
            output / name, pd.concat([_read_csv(d / name) for d in directories], ignore_index=True)
        )
    (output / "cluster_profile_cards.md").write_text(
        "\n".join((d / "cluster_profile_cards.md").read_text() for d in directories),
        encoding="utf-8",
    )


def _verify_artifacts(output: Path, manifest: dict) -> None:
    for name, sha in manifest.get("artifact_hashes", {}).items():
        if not (output / name).exists() or file_hash(output / name) != sha:
            raise ValueError("Published validation artifact checksum mismatch")


def run_validation(manifest: Path, output: Path) -> dict:
    """Run authorized validation profiling only; reuse frozen train models, never fit."""
    context = _context(manifest)
    output = output.resolve()
    # Refuse any upstream directory, including an ancestor of an input artifact.
    if any(output == Path(p).parent or output in Path(p).parents for p in context["files"]):
        raise ValueError("Output must be separate from upstream inputs")
    marker = output / "plan05_manifest.json"
    if (output / "final_lock.json").exists() or (output / "test_access_claim.json").exists():
        frozen = _json(marker)
        if frozen["input_hash"] != context["input_hash"]:
            raise ValueError("Locked validation dependencies changed")
        _verify_artifacts(output, frozen)
        return frozen
    if marker.exists() and _json(marker).get("input_hash") != context["input_hash"]:
        raise ValueError("Output belongs to another experiment")
    if output.exists() and any(output.iterdir()) and not marker.exists():
        raise ValueError("Nonempty output has no Plan05 ownership marker")
    output.mkdir(parents=True, exist_ok=True)
    spec, bundle = context["spec"], context["bundle"]
    models = _load_models(context)
    frame = bundle["validation"]
    raw = _frame(_path(context["path"].parent, spec["profiles"]["validation_path"]), frame.index)
    raw = _supplement_raw(context, raw)
    outcomes, audit = _outcomes(context, "validation", frame.index)
    meta = dict(
        status="partial",
        phase="validation",
        input_hash=context["input_hash"],
        input_files=context["files"],
        source_manifest=str(manifest.resolve()),
        representation_id=context["representation_id"],
        models=context["models"],
        split_hashes=context["split_hashes"],
        test_spec=spec.get("test_spec", {}),
        protocol=dict(
            representations=bundle["representations"],
            prediction_policy="frozen full-train pipeline; no refit",
            scoring_geometry="native frozen H2; historical R0/R1 unavailable",
            sample_seed=5400,
            code_hashes={p.name: file_hash(p) for p in Path(__file__).parent.glob("plan05_*.py")},
        ),
        bootstrap=dict(
            replicates=500,
            seed=5100,
            unit="user",
            paired=True,
            interval="percentile 2.5/97.5; fixed model",
        ),
        outcome_definitions=OUTCOMES,
        test_accessed=False,
        new_fits_required=0,
        limitations=[
            "Validation used for model selection; descriptive inference.",
            "Same-dataset test is not external validation.",
        ],
    )
    atomic_json(marker, meta)
    atomic_json(output / "future_cohort_manifest.json", audit)
    _stage(context, output, "validation", frame, raw, outcomes, models)
    _collect(output)
    _atomic_table(output / "validation_metrics.csv", pd.read_csv(output / "internal_metrics.csv"))
    # Stable aliases are part of the public handoff contract.
    aliases = {
        "future_by_cluster.csv": "future_outcomes_by_cluster.csv",
        "future_metrics.csv": "future_behavior_metrics.csv",
        "future_conditional.csv": "future_conditional_metrics.csv",
        "future_eligibility.csv": "cohort_eligibility.csv",
    }
    for src, dst in aliases.items():
        if (output / src).exists():
            _atomic_table(output / dst, pd.read_csv(output / src))
    decision = []
    for m in context["models"]:
        m["cluster_ids"] = sorted(np.unique(models[m["model_id"]]["validation_labels"]).tolist())
        decision.append(
            dict(
                model_id=m["model_id"],
                rep_id=m["rep_id"],
                algorithm=m["config"]["algorithm"],
                k=m["config"]["k"],
                representation_id=m["rep_id"],
                validation_metrics=json.dumps(models[m["model_id"]]["metrics"]),
                rationale=m.get("rationale", ""),
                caveats=str(m.get("caveats", [])),
            )
        )
    _atomic_table(output / "decision_table.csv", pd.DataFrame(decision))
    for name, value in spec.get("evidence_tables", {}).items():
        if not name.replace("_", "").isalnum():
            raise ValueError("Evidence table name must contain alphanumerics/underscores")
        _atomic_table(
            output / f"upstream_{name}.csv", read_table(_path(context["path"].parent, value))
        )
    if any(file_hash(Path(p)) != sha for p, sha in context["files"].items()):
        raise ValueError("Dependency changed during validation; publication aborted")
    meta["artifact_hashes"] = {
        p.name: file_hash(p)
        for p in output.iterdir()
        if p.is_file() and p.name not in (marker.name, "summary.md")
    }
    meta["status"] = "complete"
    atomic_json(marker, meta)
    generate_report(output, meta)
    return meta


def run_final_test(manifest: Path, validation_output: Path, lock_path: Path, output: Path) -> dict:
    """Evaluate an approved immutable selection once; an interrupted claim needs audit."""
    validation_output = Path(validation_output).resolve()
    output = Path(output).resolve()
    validation = _json(validation_output / "plan05_manifest.json")
    lock = _json(lock_path)
    # Metadata-only gates run before the one-shot claim or any held-out read.
    validate_final_lock(lock, validation)
    _verify_artifacts(validation_output, validation)
    context = _context(manifest)
    if context["input_hash"] != validation["input_hash"]:
        raise ValueError("Validation dependencies changed since lock")
    test = context["spec"].get("test_spec", {})
    if test != validation.get("test_spec"):
        raise ValueError("Test specification changed since validation lock")
    if test.get("locked") is not True:
        raise ValueError("Explicit locked test specification required")
    validation_shares = context["spec"]["profiles"].get("prior_shares_path")
    test_shares = test.get("prior_shares_path")
    if validation_shares and not test_shares:
        raise ValueError("Test requires its own prior share table")
    if (
        validation_shares
        and test_shares
        and (
            _path(context["path"].parent, test_shares)
            == _path(context["path"].parent, validation_shares)
        )
    ):
        raise ValueError("Test prior shares must be a separate checksum-bound table")
    needed = [test["features_path"], test["profiles_path"], *test["sources"].values()]
    if test_shares:
        needed.append(test_shares)
    if not set(needed).issubset(test["file_hashes"]):
        raise ValueError("Every test file must be bound to lock by checksum")
    # Load and verify frozen upstream models before claiming held-out access.
    all_models = _load_models(context)
    ids = lock["selection"]["model_ids"]
    context["models"] = [m for m in context["models"] if m["model_id"] in ids]
    context["spec"]["sources"]["test"] = test["sources"]
    # Validate the destination before claiming the one-shot test access.
    if output == validation_output or validation_output in output.parents:
        raise ValueError("Test output must be separate from validation output")
    if any(output == Path(p).parent or output in Path(p).parents for p in context["files"]):
        raise ValueError("Output must be separate from upstream inputs")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Test output must be new and empty")
    # Claim before opening any test input. Do not retry a partially viewed test silently.
    claim = validation_output / "test_access_claim.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump({"lock_id": lock["lock_id"], "status": "claimed"}, stream)
    for value, sha in test["file_hashes"].items():
        if file_hash(_path(context["path"].parent, value)) != sha:
            raise ValueError("Test artifact checksum mismatch")
    frame = read_table(_path(context["path"].parent, test["features_path"])).set_index("user_id")
    if not frame.index.is_unique or frame.index.hasnans or frame.empty:
        raise ValueError("Invalid test IDs")
    if digest(frame.index.tolist()) != test["ids_hash"]:
        raise ValueError("Test IDs hash mismatch")
    for split in ("train", "validation"):
        if not frame.index.intersection(context["bundle"][split].index).empty:
            raise ValueError("Test split overlaps training/validation")
    if "split" in frame and not frame["split"].eq("test").all():
        raise ValueError("Unexpected test split labels")
    raw = _frame(_path(context["path"].parent, test["profiles_path"]), frame.index)
    raw = _supplement_raw(context, raw, test_shares)
    outcomes, audit = _outcomes(context, "test", frame.index)
    output.mkdir(parents=True, exist_ok=True)
    _stage(context, output, "test", frame, raw, outcomes, all_models)
    _collect(output)
    _atomic_table(output / "final_test_metrics.csv", pd.read_csv(output / "internal_metrics.csv"))
    _atomic_table(output / "test_profiles.csv", pd.read_csv(output / "customer_profiles.csv"))
    atomic_json(output / "future_cohort_manifest.json", audit)
    for src, dst in [
        ("future_by_cluster.csv", "future_outcomes_by_cluster.csv"),
        ("future_metrics.csv", "future_behavior_metrics.csv"),
        ("future_conditional.csv", "future_conditional_metrics.csv"),
        ("future_eligibility.csv", "cohort_eligibility.csv"),
    ]:
        _atomic_table(output / dst, pd.read_csv(output / src))
    _atomic_table(
        output / "validation_metrics.csv", pd.read_csv(validation_output / "validation_metrics.csv")
    )
    test_files = {
        str(_path(context["path"].parent, path)): sha for path, sha in test["file_hashes"].items()
    }
    meta = dict(
        status="partial",
        phase="test",
        test_accessed=True,
        test_approved=True,
        final_lock_id=lock["lock_id"],
        dependency_input_hash=context["input_hash"],
        dependency_files=context["files"],
        test_files=test_files,
        test_ids_hash=test["ids_hash"],
        test_sources=test["sources"],
        models=context["models"],
        split_hashes=context["split_hashes"],
        protocol=validation["protocol"],
        bootstrap=validation["bootstrap"],
        outcome_definitions=validation["outcome_definitions"],
        representation_id=validation["representation_id"],
        limitations=validation["limitations"],
        validation_provenance=dict(
            validation_manifest_hash=lock["validation_manifest_hash"],
            validation_output=str(validation_output),
            validation_input_hash=validation["input_hash"],
            validation_artifacts=validation.get("artifact_hashes", {}),
        ),
    )
    meta["artifact_hashes"] = {
        p.name: file_hash(p)
        for p in output.iterdir()
        if p.is_file() and p.name not in ("plan05_manifest.json", "summary.md")
    }
    meta["status"] = "complete"
    atomic_json(output / "plan05_manifest.json", meta)
    generate_report(output, meta)
    atomic_json(
        claim, {"lock_id": lock["lock_id"], "status": "complete", "output": str(output.resolve())}
    )
    return meta
