"""Compact Plan 04 stability, fixed-history predictions and gated orchestration."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def atomic_json(path: Path, value: dict) -> None:
    """Publish a JSON artifact atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def compare_partitions(reference: np.ndarray, labels: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Compare aligned partitions; retain unmatched clusters in rectangular matching."""
    reference, labels = np.asarray(reference), np.asarray(labels)
    if reference.shape != labels.shape or reference.ndim != 1 or not len(reference):
        raise ValueError("Partitions must be nonempty, aligned vectors")
    a, b = np.unique(reference), np.unique(labels)
    counts = np.array([[np.sum((reference == x) & (labels == y)) for y in b] for x in a])
    row, col = linear_sum_assignment(-counts)
    matches = dict(zip(row, col, strict=True))
    rows = []
    for i, x in enumerate(a):
        j = matches.get(i)
        n_ref = int(np.sum(reference == x))
        n_new = int(np.sum(labels == b[j])) if j is not None else 0
        overlap = int(counts[i, j]) if j is not None else 0
        rows.append(
            {
                "reference_cluster": x,
                "cluster": b[j] if j is not None else None,
                "n_reference": n_ref,
                "n_cluster": n_new,
                "overlap": overlap,
                "jaccard": overlap / (n_ref + n_new - overlap),
                "retention": overlap / n_ref,
                "size_change": n_new - n_ref,
            }
        )
    for j, y in enumerate(b):
        if j not in col:
            rows.append(
                {
                    "reference_cluster": None,
                    "cluster": y,
                    "n_reference": 0,
                    "n_cluster": int(np.sum(labels == y)),
                    "overlap": 0,
                    "jaccard": 0.0,
                    "retention": None,
                }
            )
    matched = pd.DataFrame(rows)
    ref = matched[matched.n_reference > 0]
    summary = {
        "ari": adjusted_rand_score(reference, labels),
        "nmi": normalized_mutual_info_score(reference, labels, average_method="arithmetic"),
        "jaccard_macro": float(ref.jaccard.mean()),
        "jaccard_weighted": float(np.average(ref.jaccard, weights=ref.n_reference)),
        "jaccard_min": float(ref.jaccard.min()),
        "matched_agreement": float(ref.overlap.sum() / len(reference)),
    }
    return summary, matched


def resample_indices(ids: np.ndarray, seed: int) -> np.ndarray:
    """Select exactly floor(80% customers), ordered by user ID, without replacement."""
    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate training IDs")
    selected = np.random.default_rng(seed).choice(len(ids), int(0.8 * len(ids)), replace=False)
    return selected[np.argsort(ids[selected])]


def raw_transitions(reference: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Return transitions with original labels; history must never be matched."""
    table = pd.crosstab(
        pd.Series(reference, name="reference_cluster"), pd.Series(labels, name="cluster")
    )
    out = table.stack().rename("n").reset_index()
    out["fraction"] = out.n / out.groupby("reference_cluster").n.transform("sum")
    return out


def history_predictions(
    pipeline: Any, model: Any, views: dict[str, pd.DataFrame], cohort_ids: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict four aligned histories with the fixed full-training pipeline/model."""
    if set(views) != {"5", "10", "20", "full"} or not len(cohort_ids):
        raise ValueError("History requires a nonempty C20 cohort and 5/10/20/full views")
    predictions, posteriors, rows = {}, {}, []
    for window, frame in views.items():
        if not frame.index.is_unique or set(frame.index) != set(cohort_ids):
            raise ValueError("History view cohort differs from held-out C20")
        values = pipeline.transform(frame.loc[cohort_ids])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite history values: no imputation or customer deletion allowed")
        labels = model.predict(values)
        predictions[window] = labels
        posterior = model.predict_proba(values) if hasattr(model, "predict_proba") else None
        posteriors[window] = posterior
        for i, uid in enumerate(cohort_ids):
            rows.append(
                {
                    "user_id": uid,
                    "window": window,
                    "label": labels[i],
                    "posterior": posterior[i].tolist() if posterior is not None else None,
                    "confidence": float(posterior[i].max()) if posterior is not None else None,
                    "entropy": float(
                        -(posterior[i] * np.log(np.maximum(posterior[i], 1e-300))).sum()
                        / np.log(posterior.shape[1])
                    )
                    if posterior is not None
                    else None,
                }
            )
    summaries, transitions = [], []
    for source, target in [
        ("5", "20"),
        ("10", "20"),
        ("5", "full"),
        ("10", "full"),
        ("20", "full"),
    ]:
        a, b = predictions[target], predictions[source]
        summary = {
            "window": source,
            "reference_window": target,
            "n": len(a),
            "exact_agreement": float(np.mean(a == b)),
            "switch_rate": float(np.mean(a != b)),
            "ari": adjusted_rand_score(a, b),
            "nmi": normalized_mutual_info_score(a, b, average_method="arithmetic"),
            "invalid_fraction": 0.0,
        }
        if posteriors[source] is not None:
            summary["posterior_mean_l1_shift"] = float(
                np.abs(posteriors[source] - posteriors[target]).sum(axis=1).mean()
            )
        summaries.append(summary)
        transitions.append(raw_transitions(a, b).assign(window=source, reference_window=target))
        per_cluster = []
        for cluster in np.union1d(a, b):
            overlap = int(np.sum((a == cluster) & (b == cluster)))
            nref, nnew = int(np.sum(a == cluster)), int(np.sum(b == cluster))
            per_cluster.append(
                dict(
                    reference_cluster=int(cluster),
                    n_reference=nref,
                    n_cluster=nnew,
                    retention=overlap / nref if nref else None,
                    jaccard=overlap / (nref + nnew - overlap) if nref + nnew - overlap else None,
                )
            )
        transitions[-1] = transitions[-1].merge(
            pd.DataFrame(per_cluster), on="reference_cluster", how="left"
        )
    return pd.DataFrame(rows), pd.DataFrame(summaries), pd.concat(transitions, ignore_index=True)


def summarize_runs(frame: pd.DataFrame) -> pd.DataFrame:
    """Descriptive replicate summaries, without independent-pair inference."""
    return frame.groupby("model_id")[["ari", "nmi", "jaccard_min"]].agg(
        ["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75), "min", "max"]
    )


def _dump(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    joblib.dump(value, temporary)
    os.replace(temporary, path)


def validate_history(bundle: dict, path: Path | None) -> dict | None:
    """Check all history cohorts, definitions and verification evidence before fitting."""
    if path is None:
        return None
    meta = json.loads(path.read_text())
    for name, expected_hash in meta.get("checksums", {}).items():
        if hashlib.sha256((path.parent / name).read_bytes()).hexdigest() != expected_hash:
            raise ValueError("History cache checksum mismatch")
    if (
        meta.get("status") != "complete"
        or meta.get("split") != "validation"
        or not meta.get("raw_verification_passed")
        or meta.get("policy") != "prefix_from_first_prior"
        or not meta.get("source_hash")
        or not meta.get("verification_evidence")
    ):
        raise ValueError("History cache provenance/raw verification gate failed")
    if meta["verification_evidence"].get("users_checked", 0) < 20:
        raise ValueError("History requires raw verification on 20 sampled customers")
    if meta["source_hash"] != bundle["manifest"]["source_hash"]:
        raise ValueError("History source hash mismatch")
    cohort = (
        bundle["validation"]
        .index[bundle["validation"][meta["history_count_column"]].ge(20)]
        .to_numpy()
    )
    if not len(cohort):
        raise ValueError("Empty validation C20 history cohort")
    for rep in bundle["representations"]:
        if rep["id"] not in meta["representations"]:
            continue
        entry = meta["representations"][rep["id"]]
        if not entry.get("feature_definition_hash"):
            raise ValueError("Missing history feature definition hash")
        expected = rep.get("feature_definition_hash")
        if expected and entry["feature_definition_hash"] != expected:
            raise ValueError("History feature definition hash mismatch")
        if set(entry["views"]) != {"5", "10", "20", "full"}:
            raise ValueError("Missing history view")
        for file in entry["views"].values():
            frame = pd.read_parquet(path.parent / file).set_index("user_id")
            if not frame.index.is_unique:
                raise ValueError("Duplicate history IDs")
            if set(frame.index) != set(cohort):
                raise ValueError("History cohort mismatch")
            if file == entry["views"]["full"]:
                np.testing.assert_allclose(
                    frame.loc[cohort, rep["features"]],
                    bundle["validation"].loc[cohort, rep["features"]],
                    rtol=1e-10,
                    atol=1e-10,
                )
            if not np.isfinite(frame[rep["features"]].to_numpy(float)).all():
                raise ValueError("Nonfinite history cache")
    return meta


def run_stability(
    manifest: Path,
    shortlist: Path,
    output: Path,
    *,
    execute: bool = False,
    history_manifest: Path | None = None,
) -> dict:
    """Validate upstream gates, enumerate budget, then run only explicitly enabled jobs."""
    from instacart_mining.evaluation.compact_models import (
        canonical_key,
        fit_candidate,
        load_bundle,
        load_checkpoint,
        save_checkpoint,
    )

    bundle = load_bundle(manifest)
    selection = json.loads(shortlist.read_text())
    models = selection["models"]
    if selection.get("status") != "complete" or not selection.get("approved"):
        raise ValueError("Plan03 shortlist review approval is required")
    if not 1 <= len(models) <= 3:
        raise ValueError("Expected 1..3 full-training models")
    reps = {r["id"]: r for r in bundle["representations"]}
    if not any(reps[m["rep_id"]].get("baseline", False) for m in models):
        raise ValueError("Shortlist must retain the upstream-declared baseline")
    for spec in models:
        spec["run_path"] = str((shortlist.parent / spec["run_path"]).resolve())
        if spec["rep_id"] not in reps or not Path(spec["run_path"]).is_file():
            raise ValueError("Missing reference run or representation")
        if spec["config"].get("seed", 42) != 42:
            raise ValueError("Main stability requires the full-train seed42 reference")
        reference = load_checkpoint(
            Path(spec["run_path"]), canonical_key(bundle, reps[spec["rep_id"]], spec["config"])
        )
        if not np.array_equal(reference["validation_ids"], bundle["validation"].index):
            raise ValueError("Reference validation IDs/order mismatch")
    plan = {
        "status": "ready",
        "models": len(models),
        "maximum_new_fits": 7 * len(models),
        "initialization_seeds": [42, 43, 44],
        "resample_seeds": list(range(4100, 4105)),
        "test_accessed": False,
        "history_gate": str(history_manifest),
        "history_required_for_completion": history_manifest is None,
    }
    history_meta = validate_history(bundle, history_manifest)
    if history_meta and any(m["rep_id"] not in history_meta["representations"] for m in models):
        raise ValueError("History cache missing shortlisted representation")
    remaining = 0
    for spec in models:
        for stage, seeds in [("initialization", [43, 44]), ("resampling", range(4100, 4105))]:
            for seed in seeds:
                config = {**spec["config"], "seed": seed if stage == "initialization" else 42}
                indices = (
                    resample_indices(bundle["train"].index.to_numpy(), seed)
                    if stage == "resampling"
                    else None
                )
                path = output / f"{spec['model_id']}_{stage}_{seed}.joblib"
                if path.exists():
                    load_checkpoint(
                        path, canonical_key(bundle, reps[spec["rep_id"]], config, indices)
                    )
                else:
                    remaining += 1
    plan["new_fits_required"] = remaining
    if not execute:
        return plan
    output.mkdir(parents=True, exist_ok=True)
    history_bytes = history_manifest.read_bytes() if history_manifest else b""
    identity = hashlib.sha256(
        manifest.read_bytes() + shortlist.read_bytes() + history_bytes
    ).hexdigest()
    checkpoint = output / "plan04_manifest.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()).get("input_hash") != identity:
        raise ValueError("Output belongs to another protocol; choose a new directory")
    plan.update(status="partial", input_hash=identity)
    atomic_json(checkpoint, plan)
    initialization, resampling, matching, pairwise, resource, id_rows = [], [], [], [], [], []
    history_rows, history_scores, history_trans = [], [], []
    train = bundle["train"]
    subsets = {seed: resample_indices(train.index.to_numpy(), seed) for seed in range(4100, 4105)}
    for seed, positions in subsets.items():
        id_rows.extend({"seed": seed, "user_id": uid} for uid in train.index[positions])
    for spec in models:
        model_id = spec["model_id"]
        reference = load_checkpoint(
            Path(spec["run_path"]), canonical_key(bundle, reps[spec["rep_id"]], spec["config"])
        )
        ref_labels = np.asarray(reference["validation_labels"])
        if not np.array_equal(reference["validation_ids"], bundle["validation"].index):
            raise ValueError("Reference validation IDs/order mismatch")
        for stage, seeds in [
            ("initialization", [42, 43, 44]),
            ("resampling", list(range(4100, 4105))),
        ]:
            labels_by_seed = {}
            for seed in seeds:
                run_id = f"{model_id}_{stage}_{seed}"
                path = output / f"{run_id}.joblib"
                if stage == "initialization" and seed == 42:
                    result = reference
                else:
                    config = dict(spec["config"])
                    config["seed"] = seed if stage == "initialization" else 42
                    indices = subsets[seed] if stage == "resampling" else None
                    key = canonical_key(bundle, reps[spec["rep_id"]], config, indices)
                    result = load_checkpoint(path, key) if path.exists() else None
                    if result is None:
                        result = fit_candidate(
                            bundle, reps[spec["rep_id"]], config, train_indices=indices
                        )
                        save_checkpoint(path, result)
                labels = np.asarray(result["validation_labels"])
                labels_by_seed[seed] = labels
                score, clusters = compare_partitions(ref_labels, labels)
                score.update(model_id=model_id, seed=seed, **result.get("metrics", {}))
                (initialization if stage == "initialization" else resampling).append(score)
                features = reps[spec["rep_id"]]["features"]
                raw = bundle["validation"][features]
                for cluster_row in clusters.to_dict("records"):
                    c, d = cluster_row["reference_cluster"], cluster_row["cluster"]
                    if pd.notna(c) and pd.notna(d):
                        base = raw.loc[ref_labels == c]
                        other = raw.loc[labels == d]
                        cluster_row["raw_centroid_shift_l2"] = float(
                            np.linalg.norm(other.mean().to_numpy() - base.mean().to_numpy())
                        )
                        cluster_row["raw_profile_medians"] = json.dumps(other.median().to_dict())
                    matching.append(
                        pd.DataFrame(
                            [{**cluster_row, "model_id": model_id, "stage": stage, "seed": seed}]
                        )
                    )
                resource.append(
                    {
                        "model_id": model_id,
                        "stage": stage,
                        "seed": seed,
                        **{
                            k: v
                            for k, v in result.get("metrics", {}).items()
                            if k.endswith("_seconds")
                        },
                    }
                )
            for a, b in itertools.combinations(seeds, 2):
                score, paired_clusters = compare_partitions(labels_by_seed[a], labels_by_seed[b])
                matching.append(
                    paired_clusters.assign(
                        model_id=model_id, stage=stage + "_pairwise", seed_a=a, seed_b=b
                    )
                )
                pairwise.append(
                    {"model_id": model_id, "stage": stage, "seed_a": a, "seed_b": b, **score}
                )
        if history_manifest:
            meta = history_meta
            if (
                meta.get("status") != "complete"
                or meta.get("split") != "validation"
                or not meta.get("raw_verification_passed")
                or meta.get("policy") != "prefix_from_first_prior"
            ):
                raise ValueError("History cache provenance/raw verification gate failed")
            entry = meta["representations"][spec["rep_id"]]
            views = {
                k: pd.read_parquet(history_manifest.parent / v).set_index("user_id")
                for k, v in entry["views"].items()
            }
            cohort = (
                bundle["validation"]
                .index[bundle["validation"][meta["history_count_column"]].ge(20)]
                .to_numpy()
            )
            pred, scores, trans = history_predictions(
                reference["pipeline"], reference["model"], views, cohort
            )
            train_values = reference["pipeline"].transform(bundle["train"])
            lower, upper = train_values.min(axis=0), train_values.max(axis=0)
            center, scale = train_values.mean(axis=0), train_values.std(axis=0)
            drift = {}
            for window, frame in views.items():
                values = reference["pipeline"].transform(frame.loc[cohort])
                outside = np.maximum(lower - values, 0) + np.maximum(values - upper, 0)
                drift[window] = {
                    "outside_train_range_fraction": float(np.any(outside > 0, axis=1).mean()),
                    "mean_distance_to_train_box": float(np.linalg.norm(outside, axis=1).mean()),
                    "mean_standardized_drift_l2": float(
                        np.linalg.norm(
                            np.divide(
                                values.mean(axis=0) - center,
                                scale,
                                out=np.zeros_like(center),
                                where=scale > 0,
                            )
                        )
                    ),
                }
            for key in next(iter(drift.values())):
                scores[key] = scores.window.map(lambda w: drift[w][key])
            history_rows.append(pred.assign(model_id=model_id))
            history_scores.append(scores.assign(model_id=model_id))
            history_trans.append(trans.assign(model_id=model_id))
    for name, rows in [
        ("initialization_stability", initialization),
        ("resampling_stability", resampling),
        ("pairwise_stability", pairwise),
        ("resource_log", resource),
    ]:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    pd.concat(matching, ignore_index=True).to_csv(output / "cluster_matching.csv", index=False)
    pd.DataFrame(id_rows).to_parquet(output / "resample_ids.parquet", index=False)
    if history_rows:
        atomic_json(output / "history_feature_cache_manifest.json", history_meta)
        pd.concat(history_rows).to_parquet(output / "history_predictions.parquet", index=False)
        pd.concat(history_scores).to_csv(output / "history_stability.csv", index=False)
        pd.concat(history_trans).to_csv(output / "history_transitions.csv", index=False)
    plan["new_fits_required"] = 0
    plan["status"] = "complete" if history_rows else "partial"
    plan["limitations"] = (
        [] if history_rows else ["History cache unavailable; finalist gate closed"]
    )
    atomic_json(checkpoint, plan)
    summary = summarize_runs(pd.DataFrame(resampling))
    (output / "summary.md").write_text(
        "# Plan 04 stability\n\nStatus: "
        + plan["status"]
        + "\n\n"
        + summary.to_csv()
        + "\nPairwise observations share fits; no independent-pair inference.\n",
        encoding="utf-8",
    )
    atomic_json(
        output / "plan05_finalist_shortlist.json",
        {
            "status": "pending_review",
            "models": models,
            "evidence": str(checkpoint),
            "history_complete": bool(history_rows),
            "test_accessed": False,
        },
    )
    return plan
