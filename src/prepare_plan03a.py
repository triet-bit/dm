"""Bind and benchmark at most two production grid fits for Plan03A, never the grid."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from instacart_mining.evaluation.compact_models import (
    atomic_json,
    canonical_key,
    fit_candidate,
    load_bundle,
    load_checkpoint,
    model_parameters,
    save_checkpoint,
)
from run_plan03 import execute
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]


def prepare(manifest: Path, output: Path, pilot: bool = False) -> dict:
    """Validate the fixed production contract and checkpoint up to two pilot jobs."""
    bundle = load_bundle(manifest)
    rep = bundle["representations"][0]
    if (
        len(bundle["representations"]) != 1
        or rep["id"] != "H2"
        or rep.get("pca")
        or not rep.get("frozen_state")
        or len(bundle["train"]) != 144346
        or len(bundle["validation"]) != 30931
        or len(bundle["sample_indices"]) != 5000
    ):
        raise ValueError("Official native H2 population and frozen state required")
    meta = execute(manifest, output)
    for config in [
        dict(algorithm="kmeans", k=2, seed=42),
        dict(algorithm="gmm", k=2, seed=42, covariance_type="full"),
    ]:
        key = canonical_key(bundle, rep, config)
        path = output / "runs" / f"{key}.joblib"
        if not path.exists() and not pilot:
            continue
        started = time.perf_counter()
        with threadpool_limits(1):
            result = (
                load_checkpoint(path, key) if path.exists() else fit_candidate(bundle, rep, config)
            )
            if not path.exists():
                save_checkpoint(path, result)
            for scope, label in [("train", "train_labels"), ("validation", "validation_labels")]:
                np.testing.assert_array_equal(
                    result["model"].predict(result["pipeline"].transform(bundle[scope])),
                    result[label],
                )
        atomic_json(
            output / f"pilot_{config['algorithm']}.json",
            dict(
                status="complete",
                key=key,
                checkpoint_sha256=checksum(path),
                prediction_equivalence=True,
                metrics=result["metrics"],
                verification_seconds=time.perf_counter() - started,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
    meta = execute(manifest, output)
    records = []
    for job in meta["jobs"]:
        path = Path(job["path"])
        is_pilot = any(
            (output / f"pilot_{family}.json").exists()
            and json.loads((output / f"pilot_{family}.json").read_text())["key"] == job["key"]
            for family in ("kmeans", "gmm")
        )
        records.append(
            dict(
                job,
                state="PILOT_COMPLETED"
                if is_pilot
                else ("REUSE" if job["reuse"] else "FIT_REQUIRED"),
                parameters=model_parameters(job["config"]),
                sha256=checksum(path) if path.exists() else None,
            )
        )
    policy = dict(
        maximum_candidates=2,
        per_family=1,
        eligibility=(
            "Complete, converged, finite H2 Silhouette/DB/history; "
            "all requested labels present; warnings reviewed; covariance valid"
        ),
        ordering=[
            "Pareto frontier: maximize H2 Silhouette and min share; minimize DB and history eta2",
            "Among nondominated eligible models: highest H2 Silhouette",
            "Exact ties: lower history eta2, lower DB, fewer clusters, lexicographic covariance",
        ],
        caveats=(
            "No forced GMM; input discrimination is descriptive; "
            "no natural-cluster claim; k2 not forced by Gap"
        ),
        gmm_density=(
            "Report train AIC/BIC and validation likelihood separately; do not compare to K-means"
        ),
    )
    result = dict(
        status="READY_TO_RUN"
        if all((output / f"pilot_{f}.json").exists() for f in ("kmeans", "gmm"))
        else "PREFLIGHT_ONLY",
        upstream=dict(path=str(manifest.resolve()), sha256=checksum(manifest)),
        representation=rep,
        input_hashes=bundle["manifest"]["output_hashes"],
        input_root=str(manifest.resolve().parent),
        jobs=records,
        remaining_fits=meta["new_fits"],
        nominal_fits=35,
        selection_protocol=policy,
        output=str(output.resolve()),
        evaluation=dict(
            space="H2",
            sample_n=5000,
            test_access=False,
            profiling="raw-unit and conditional n_orders; descriptive input profiling",
        ),
        reuse_policy="Plan02 NPZ not converted; seven K-means require downstream-compatible fits",
        resources=dict(threads=1, rss_ceiling_bytes=5 * 1024**3, time_ceiling_seconds=14400),
        code_hashes={
            str(p.relative_to(ROOT)): checksum(p)
            for p in [
                ROOT / "src/run_plan03.py",
                ROOT / "src/prepare_plan03a.py",
                *sorted((ROOT / "src/instacart_mining/evaluation").glob("compact_models.py")),
                ROOT / "src/instacart_mining/evaluation/plan03_diagnostics.py",
            ]
        },
    )
    atomic_json(output / "plan03_execution_manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    result = prepare(args.manifest, args.output, args.pilot)
    print(json.dumps({k: result[k] for k in ("status", "remaining_fits", "nominal_fits")}))
