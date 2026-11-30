"""Verify two Plan04 candidates, convert exact confirmation checkpoints, no fits."""

from __future__ import annotations

import argparse
import json
import resource
import time
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from instacart_mining.evaluation.compact_models import (
    atomic_json,
    canonical_key,
    load_bundle,
    load_checkpoint,
    model_parameters,
    save_checkpoint,
    score_candidate,
)
from instacart_mining.evaluation.plan04_stability import resample_indices, run_stability
from plan01b_io import inventory
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]


def prepare(manifest: Path, shortlist: Path, history: Path, output: Path) -> dict:
    """Audit frozen predictions and enumerate twelve remaining clustering jobs."""
    start = time.perf_counter()
    bundle = load_bundle(manifest)
    selection = json.loads(shortlist.read_text())
    expected = {("kmeans", 2, None), ("gmm", 2, "tied")}
    actual = {
        (m["config"]["algorithm"], m["config"]["k"], m["config"].get("covariance_type"))
        for m in selection["models"]
    }
    if actual != expected or len(selection["models"]) != 2:
        raise ValueError("Only reviewed KM2 and GMM tied2 are allowed")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with threadpool_limits(1):
        for spec in selection["models"]:
            rep = bundle["representations"][0]
            config = spec["config"]
            reference_path = (shortlist.parent / spec["run_path"]).resolve()
            ref = load_checkpoint(reference_path, canonical_key(bundle, rep, config))
            for scope, labels in [("train", "train_labels"), ("validation", "validation_labels")]:
                np.testing.assert_array_equal(ref[scope + "_ids"], bundle[scope].index)
                np.testing.assert_array_equal(
                    ref["model"].predict(ref["pipeline"].transform(bundle[scope])), ref[labels]
                )
            for stage, seeds in [("initialization", [43, 44]), ("resampling", range(4100, 4105))]:
                for seed in seeds:
                    cfg = dict(config, seed=seed if stage == "initialization" else 42)
                    indices = (
                        resample_indices(bundle["train"].index.to_numpy(), seed)
                        if stage == "resampling"
                        else None
                    )
                    key = canonical_key(bundle, rep, cfg, indices)
                    path = output / f"{spec['model_id']}_{stage}_{seed}.joblib"
                    if (
                        stage == "initialization"
                        and cfg["algorithm"] == "kmeans"
                        and not path.exists()
                    ):
                        old = (
                            ROOT
                            / f"artifacts/plan01b_history_adjusted/runs/full_train_H2_k2_seed{seed}"
                        )
                        meta = inventory(old)
                        model = joblib.load(old / "model.joblib")
                        if any(
                            model.get_params().get(k) != v for k, v in model_parameters(cfg).items()
                        ):
                            raise ValueError("Confirmation estimator signature mismatch")
                        if meta["spec"]["scope"] != "full_train":
                            raise ValueError("Confirmation scope mismatch")
                        # Both producers use the exact frozen H2 matrices, official IDs and seed.
                        prepared = (
                            ROOT / "artifacts/plan01b_history_adjusted/prepared/full_train/H2"
                        )
                        inventory(prepared)
                        for scope, name in [("train", "fit"), ("validation", "evaluation")]:
                            np.testing.assert_allclose(
                                ref["pipeline"].transform(bundle[scope]),
                                np.load(prepared / f"{name}.npy"),
                                rtol=0,
                                atol=0,
                            )
                        converted = deepcopy(ref)
                        converted.update(
                            model=model,
                            config=cfg,
                            fit_key=key,
                            train_labels=model.predict(ref["pipeline"].transform(bundle["train"])),
                        )
                        converted = score_candidate(bundle, converted)
                        converted["metrics"].update(
                            inertia_train=float(model.inertia_),
                            n_iter=int(model.n_iter_),
                            converged=model.n_iter_ < 300,
                        )
                        np.testing.assert_array_equal(
                            converted["validation_labels"], np.load(old / "labels.npy")
                        )
                        converted["metrics"]["fit_seconds"] = json.loads(
                            (old / "metrics.json").read_text()
                        )["fit_seconds"]
                        save_checkpoint(path, converted)
                    if path.exists():
                        cached = load_checkpoint(path, key)
                        np.testing.assert_array_equal(
                            cached["model"].predict(
                                cached["pipeline"].transform(bundle["validation"])
                            ),
                            cached["validation_labels"],
                        )
                    records.append(
                        dict(
                            model_id=spec["model_id"],
                            stage=stage,
                            seed=seed,
                            parameters=model_parameters(cfg),
                            key=key,
                            path=str(path.resolve()),
                            state="REUSE" if path.exists() else "FIT_REQUIRED",
                            sha256=checksum(path) if path.exists() else None,
                        )
                    )
    plan = run_stability(manifest, shortlist, output, history_manifest=history)
    result = dict(
        status="READY_TO_RUN",
        jobs=records,
        preflight=plan,
        remaining_fits=sum(r["state"] == "FIT_REQUIRED" for r in records),
        files={str(p.resolve()): checksum(p) for p in [manifest, shortlist, history]},
        code={
            str(p.resolve()): checksum(p)
            for p in [
                Path(__file__),
                ROOT / "src/run_plan04.py",
                ROOT / "src/instacart_mining/evaluation/plan04_stability.py",
                ROOT / "src/instacart_mining/evaluation/compact_models.py",
            ]
        },
        decision_protocol=dict(
            hard_failures=[
                "hash mismatch",
                "leakage",
                "nonfinite predictions",
                "cluster collapse",
                "estimator nonconvergence",
            ],
            stability=(
                "No new numerical cutoff. ARI/NMI/Jaccard/retention are trade-offs; "
                "report minority cluster explicitly."
            ),
            advancement=(
                "Both technically eligible candidates advance to Plan05; "
                "failed candidate requires review, never silently dropped. "
                "Neither eligible: blocker; no expanded search."
            ),
            final_model_locked=False,
        ),
        benchmark=dict(
            preflight_seconds=time.perf_counter() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            new_clustering_fits=0,
        ),
        test_access=False,
    )
    for spec in selection["models"]:
        path = (shortlist.parent / spec["run_path"]).resolve()
        result["files"][str(path)] = checksum(path)
    history_meta = json.loads(history.read_text())
    for name, expected in history_meta["checksums"].items():
        result["files"][str((history.parent / name).resolve())] = expected
    atomic_json(output / "plan04_execution_manifest.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("manifest", "shortlist", "history", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    a = p.parse_args()
    r = prepare(a.manifest, a.shortlist, a.history, a.output)
    print(json.dumps({"status": r["status"], "remaining_fits": r["remaining_fits"]}))
