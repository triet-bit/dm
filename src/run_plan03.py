"""Dependency-gated Plan03 grid, exact reuse, diagnostics and review handoff."""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from instacart_mining.evaluation.compact_models import (
    RepresentationPipeline,
    atomic_json,
    canonical_key,
    digest,
    fit_candidate,
    load_bundle,
    load_checkpoint,
    save_checkpoint,
    score_candidate,
)
from instacart_mining.evaluation.plan03_diagnostics import (
    centroid_margin,
    covariance_diagnostics,
    feature_discrimination,
    generate_report,
    hyperparameter_sensitivity,
    posterior_summary,
    silhouette_diagnostics,
    validate_shortlist,
)


def schedule(bundle: dict) -> list[dict]:
    """Enumerate exactly 35 clustering fits per approved representation."""
    return [
        dict(rep_id=rep["id"], config=config)
        for rep in bundle["representations"]
        for k in range(2, 9)
        for config in [
            dict(algorithm="kmeans", k=k, seed=42),
            *[
                dict(algorithm="gmm", k=k, seed=42, covariance_type=cov)
                for cov in ("spherical", "diag", "tied", "full")
            ],
        ]
    ]


def execute(
    manifest: Path, output: Path, approved: bool = False, shortlist_path: Path | None = None
) -> dict:
    """Preflight first; fit only with explicit resource approval flag."""
    bundle = load_bundle(manifest)
    output.mkdir(parents=True, exist_ok=True)
    identity = digest(bundle["manifest"])
    marker = output / "plan03_manifest.json"
    if marker.exists() and json.loads(marker.read_text())["input_hash"] != identity:
        raise ValueError("Output belongs to a different experiment")
    reuse = bundle["manifest"].get("reuse", {})
    jobs = []
    for job in schedule(bundle):
        rep = next(r for r in bundle["representations"] if r["id"] == job["rep_id"])
        key = canonical_key(bundle, rep, job["config"])
        path = output / "runs" / f"{key}.joblib"
        if key in reuse and not path.exists():
            path = manifest.resolve().parent / reuse[key]
        reusable = path.exists()
        source_path = path
        rescore = False
        if reusable:
            cached = load_checkpoint(path, key)
            if (
                cached.get("evaluation_hash") != bundle["manifest"]["_evaluation_hash"]
                or cached.get("sample_hash") != bundle["manifest"]["_sample_hash"]
            ):
                rescore = True
                path = output / "runs" / f"{key}.joblib"
                if path.exists():
                    raise ValueError(
                        "Local checkpoint scoring mismatch; use a fresh output directory"
                    )
        jobs.append(
            {
                **job,
                "key": key,
                "path": str(path.resolve()),
                "source_path": str(source_path.resolve()),
                "reuse": reusable,
                "rescore": rescore,
            }
        )
    meta = dict(
        status="ready",
        input_hash=identity,
        upstream=str(manifest.resolve()),
        nominal_fits=len(jobs),
        new_fits=sum(not j["reuse"] for j in jobs),
        jobs=jobs,
    )
    atomic_json(marker, meta)
    if not approved:
        return meta
    (output / "runs").mkdir(exist_ok=True)
    rows, results = [], {}
    batch_started = time.monotonic()
    for job in jobs:
        if (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 5 * 1024**3
            or time.monotonic() - batch_started > 14400
        ):
            raise RuntimeError("Production resource ceiling exceeded; resume after review")
        rep = next(r for r in bundle["representations"] if r["id"] == job["rep_id"])
        try:
            result = (
                load_checkpoint(Path(job["source_path"]), job["key"])
                if job["reuse"]
                else fit_candidate(bundle, rep, job["config"])
            )
            if job["rescore"]:
                result = score_candidate(bundle, result)
            if not job["reuse"] or job["rescore"]:
                save_checkpoint(Path(job["path"]), result)
            if not np.array_equal(result["validation_ids"], bundle["validation"].index):
                raise ValueError("Reused evaluation IDs differ")
            results[job["key"]] = result
            rows.append(
                dict(
                    model_id=job["key"],
                    rep_id=rep["id"],
                    **job["config"],
                    status="complete",
                    run_path=job["path"],
                    **result["metrics"],
                )
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            rows.append(
                dict(
                    model_id=job["key"],
                    rep_id=rep["id"],
                    **job["config"],
                    status="failed",
                    error=str(error),
                )
            )
        pd.DataFrame(rows).to_parquet(output / "algorithm_grid.parquet", index=False)
    grid = pd.DataFrame(rows)
    if bundle["manifest"].get("representation_mode") == "single_h2":
        grid["silhouette_reference"] = grid["silhouette_H2"]
    for alias, original in {
        "silhouette_reference": "silhouette_R0",
        "min_cluster_pct": "min_cluster_share",
        "train_bic": "bic",
    }.items():
        if original in grid:
            grid[alias] = grid[original] * (100 if alias == "min_cluster_pct" else 1)
    grid.to_parquet(output / "algorithm_grid.parquet", index=False)
    hyperparameter_sensitivity(
        grid, labels={key: result["validation_labels"] for key, result in results.items()}
    ).to_csv(output / "hyperparameter_sensitivity.csv", index=False)
    grid[[c for c in grid if c.endswith("_seconds") or c == "model_id"]].to_csv(
        output / "resource_log.csv", index=False
    )
    covariance, posterior, margins = [], [], []
    for model_id, result in results.items():
        if result["config"]["algorithm"] == "kmeans":
            values = result["pipeline"].transform(bundle["validation"])
            margins.append(
                pd.DataFrame(
                    {
                        "model_id": model_id,
                        "user_id": result["validation_ids"],
                        "nearest_centroid_margin": centroid_margin(
                            values, result["model"].cluster_centers_
                        ),
                    }
                )
            )
        if result["posterior"] is not None:
            covariance.append(
                covariance_diagnostics(result["model"], result["posterior"]).assign(
                    model_id=model_id
                )
            )
            posterior.append(dict(model_id=model_id, **posterior_summary(result["posterior"])))
        pd.DataFrame(
            dict(user_id=result["validation_ids"], label=result["validation_labels"])
        ).to_parquet(output / "runs" / f"{model_id}_validation_labels.parquet", index=False)
        pd.DataFrame(dict(user_id=result["train_ids"], label=result["train_labels"])).to_parquet(
            output / "runs" / f"{model_id}_train_labels.parquet", index=False
        )
    (pd.concat(covariance) if covariance else pd.DataFrame()).to_csv(
        output / "gmm_covariance_diagnostics.csv", index=False
    )
    pd.DataFrame(posterior).to_csv(output / "gmm_posterior_summary.csv", index=False)
    if margins:
        pd.concat(margins, ignore_index=True).to_parquet(
            output / "kmeans_centroid_margins.parquet", index=False
        )
    selected = None
    if shortlist_path:
        shortlist = json.loads(shortlist_path.read_text())
        baseline = next(r["id"] for r in bundle["representations"] if r["baseline"])
        selected = validate_shortlist(shortlist, grid, baseline)
        if bundle["manifest"].get("representation_mode") == "single_h2":
            families = [item["algorithm"] for item in selected]
            if len(selected) > 2 or len(set(families)) != len(families):
                raise ValueError("Select at most one K-means and one GMM candidate")
        selected = [
            {
                **{k: item[k] for k in ("model_id", "rationale", "caveats")},
                "rep_id": results[item["model_id"]]["rep_id"],
                "config": results[item["model_id"]]["config"],
                "run_path": next(j["path"] for j in jobs if j["key"] == item["model_id"]),
            }
            for item in selected
        ]
        conditional_profiles = []
        accum = {
            name: []
            for name in (
                "silhouette_samples",
                "silhouette_by_cluster",
                "nearest_other_cluster",
                "feature_discrimination",
            )
        }
        reference = RepresentationPipeline(dict(bundle["representations"][0], pca=None)).fit(
            bundle["train"]
        )
        for item in selected:
            result = results[item["model_id"]]
            raw_profile = bundle["validation"][bundle["representations"][0]["features"]].copy()
            raw_profile["cluster"] = result["validation_labels"]
            raw_profile["history_cohort"] = pd.cut(
                bundle["validation"][bundle["manifest"]["history_column"]],
                bins=[2, 5, 10, 20, 50, 99, float("inf")],
                labels=["3-5", "6-10", "11-20", "21-50", "51-99", "100+"],
            )
            conditional_profiles.append(
                raw_profile.groupby(["history_cohort", "cluster"], observed=True)
                .agg(["count", "mean", "median"])
                .assign(model_id=item["model_id"])
            )
            native = result["pipeline"].transform(bundle["validation"])
            for space, values in [
                ("native", native),
                (
                    (
                        "H2"
                        if bundle["manifest"].get("representation_mode") == "single_h2"
                        else "R0"
                    ),
                    reference.transform(bundle["validation"]),
                ),
            ]:
                sample = bundle["sample_indices"]
                frames = silhouette_diagnostics(
                    values[sample],
                    result["validation_labels"][sample],
                    bundle["validation"].index[sample],
                )
                for name, frame in zip(list(accum)[:3], frames, strict=True):
                    accum[name].append(frame.assign(model_id=item["model_id"], space=space))
                pipeline = result["pipeline"] if space == "native" else reference
                names = (
                    pipeline.spec["features"]
                    if not pipeline.spec.get("pca")
                    else [f"PC{j + 1}" for j in range(values.shape[1])]
                )
                accum["feature_discrimination"].append(
                    feature_discrimination(
                        values,
                        result["validation_labels"],
                        names,
                        pipeline.spec.get("groups") if not pipeline.spec.get("pca") else None,
                    ).assign(model_id=item["model_id"], space=space)
                )
        pd.concat(conditional_profiles).to_csv(output / "conditional_history_profiles.csv")
        for name, frames in accum.items():
            table = pd.concat(frames, ignore_index=True)
            if name == "silhouette_samples":
                table.to_parquet(output / f"{name}.parquet", index=False)
            else:
                table.to_csv(output / f"{name}.csv", index=False)
        atomic_json(
            output / "plan04_model_shortlist.json",
            {
                **shortlist,
                "status": "complete",
                "approved": True,
                "upstream_manifest": str(manifest.resolve()),
                "models": selected,
            },
        )
    report_shortlist = {"approved": True, "models": selected} if selected else None
    (output / "summary.md").write_text(generate_report(grid, report_shortlist), encoding="utf-8")
    meta["status"] = "complete" if len(results) == len(jobs) else "partial"
    meta["review_gate"] = "approved shortlist required before Plan04"
    atomic_json(marker, meta)
    return meta


def verify_execution_manifest(path: Path, manifest: Path, output: Path) -> None:
    """Check the frozen handoff and pilot payloads without repeating production audit."""
    from style_experiment_io import checksum

    lock = json.loads(path.read_text())
    root = Path(__file__).resolve().parents[1]
    if (
        lock.get("status") != "READY_TO_RUN"
        or checksum(manifest) != lock["upstream"]["sha256"]
        or output.resolve() != Path(lock["output"])
    ):
        raise ValueError("Execution manifest binding mismatch")
    for name, expected in lock["code_hashes"].items():
        if checksum(root / name) != expected:
            raise ValueError("Execution source signature mismatch: " + name)
    for job in lock["jobs"]:
        if job.get("sha256") and checksum(Path(job["path"])) != job["sha256"]:
            raise ValueError("Checkpoint signature mismatch")


def main() -> None:
    """Expose preflight and explicitly approved batch execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approve-batch", action="store_true")
    parser.add_argument("--shortlist", type=Path)
    parser.add_argument("--execution-manifest", type=Path)
    args = parser.parse_args()
    if args.execution_manifest:
        verify_execution_manifest(args.execution_manifest, args.manifest, args.output)
    print(
        json.dumps(
            execute(args.manifest, args.output, args.approve_batch, args.shortlist), indent=2
        )
    )


if __name__ == "__main__":
    main()
