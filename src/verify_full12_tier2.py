"""Independently replay all Tier2 predictions and audit fit/evaluation membership."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from full12_weighting_io import checksum
from instacart_mining.weighting.feature_spaces import FEATURES
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "artifacts/full12_feature_weighting/tier2"


def read(path: Path) -> dict:
    """Read a JSON artifact without importing the producer's execution engine."""
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def audit_scopes() -> dict:
    """Check every learned scaler and cached matrix against independent raw E3 calculations."""
    split = pd.read_csv(ROOT / "artifacts/customer_split.csv", index_col="user_id")["split"]
    train_ids, validation_ids = split.index[split.eq("train")], split.index[split.eq("validation")]
    raw = pd.read_csv(
        ROOT / "artifacts/customer_style_features.csv",
        usecols=["user_id", *FEATURES],
        float_precision="round_trip",
    ).set_index("user_id")
    # No test-customer row is used in any statistic or prediction.
    raw = raw.loc[train_ids.append(validation_ids)]
    transformed = raw.loc[:, FEATURES].to_numpy(dtype="float64", copy=True)
    log_indices = [FEATURES.index(f) for f in ("mean_basket", "basket_iqr", "distinct_products")]
    transformed[:, log_indices] = np.log1p(transformed[:, log_indices])
    trend = FEATURES.index("basket_size_trend")
    transformed[:, trend] = np.sign(transformed[:, trend]) * np.log1p(np.abs(transformed[:, trend]))
    transformed = pd.DataFrame(transformed, index=raw.index, columns=FEATURES)
    frozen_sample = pd.read_csv(
        ROOT / "artifacts/style_clustering/prepared/sample_validation_ids.csv"
    )["user_id"].to_numpy()
    result = {}
    for directory in (DIRECTORY / "prepared").iterdir():
        if not directory.is_dir() or not (directory / "manifest.json").exists():
            continue
        meta = read(directory / "manifest.json")
        for name, expected in meta["outputs"].items():
            if checksum(directory / name) != expected:
                raise ValueError(f"Prepared payload hash mismatch: {directory / name}")
        fit_ids = pd.Index(pd.read_csv(directory / "fit_ids.csv")["user_id"])
        eval_ids = pd.Index(pd.read_csv(directory / "evaluation_ids.csv")["user_id"])
        sample_ids = pd.Index(pd.read_csv(directory / "sample_ids.csv")["user_id"])
        if len(fit_ids.intersection(eval_ids)) or not fit_ids.is_unique or not eval_ids.is_unique:
            raise ValueError("Scope has overlapping/nonunique customer IDs.")
        if not split.loc[fit_ids].eq("train").all():
            raise ValueError("A non-train customer entered scaler/model fitting.")
        if directory.name == "inner":
            frozen = ROOT / "artifacts/full12_feature_weighting/pilot"
            for actual, file in (
                (fit_ids, "inner_fit_ids.csv"),
                (eval_ids, "inner_screen_ids.csv"),
                (sample_ids, "inner_screen_sample_ids.csv"),
            ):
                np.testing.assert_array_equal(actual, pd.read_csv(frozen / file)["user_id"])
        else:
            np.testing.assert_array_equal(eval_ids, validation_ids)
            np.testing.assert_array_equal(sample_ids, frozen_sample)
            if directory.name.startswith("resample_"):
                seed = int(directory.name.removeprefix("resample_"))
                expected = np.random.default_rng(seed).permutation(np.sort(train_ids))[:115476]
                np.testing.assert_array_equal(fit_ids, expected)
            else:
                np.testing.assert_array_equal(fit_ids, train_ids)
        scaler = joblib.load(directory / "scaler.joblib")
        values = transformed.loc[fit_ids].to_numpy()
        np.testing.assert_allclose(scaler.mean_, values.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaler.var_, values.var(axis=0), rtol=1e-12, atol=1e-12)
        if int(scaler.n_samples_seen_) != len(fit_ids):
            raise ValueError("Scaler fit row count differs from membership.")
        for file, ids in (
            ("fit.npy", fit_ids),
            ("evaluation.npy", eval_ids),
            ("sample.npy", sample_ids),
        ):
            expected = (transformed.loc[ids].to_numpy() - scaler.mean_) / scaler.scale_
            np.testing.assert_allclose(
                np.load(directory / file, mmap_mode="r"), expected, rtol=1e-12, atol=1e-12
            )
        result[directory.name] = {
            "fit": len(fit_ids),
            "evaluation": len(eval_ids),
            "scoring": len(sample_ids),
            "scaler_and_matrices_verified": True,
        }
    if len(result) != 12:
        raise ValueError(f"Expected inner/fulltrain/ten resamples; found {len(result)}.")
    return result


def main() -> None:
    """Verify source hashes, all345 outcome artifacts and every saved-model prediction."""
    adaptive = read(ROOT / "artifacts/full12_feature_weighting/selection/adaptive_manifest.json")[
        "runs"
    ]
    official = read(DIRECTORY / "official_manifest.json")["runs"]
    if len(adaptive) != 280 or len(official) != 65:
        raise ValueError("Expected280 adaptive and65 official configurations.")
    tier1 = read(ROOT / "artifacts/full12_feature_weighting/tier1/experiment_manifest.json")
    legacy = {s["run_id"]: ROOT / s["artifact_directory"] for s in tier1["runs"]}
    new_count, reused_count, verified = 0, 0, []
    with threadpool_limits(1, user_api="blas"), threadpool_limits(4, user_api="openmp"):
        with patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError("Audit must not fit")):
            with patch(
                "sklearn.mixture.GaussianMixture.fit",
                side_effect=AssertionError("Audit must not fit"),
            ):
                scopes = audit_scopes()
                for spec in [*adaptive, *official]:
                    reused = bool(spec.get("source_tier1_run_id"))
                    directory = (
                        legacy[spec["run_id"]] if reused else DIRECTORY / "runs" / spec["run_id"]
                    )
                    checkpoint = read(directory / "checkpoint.json")
                    if set(checkpoint["outputs"]) != {"model.joblib", "labels.npy", "metrics.json"}:
                        raise ValueError("Checkpoint output inventory differs.")
                    if (
                        checkpoint["status"] != "complete"
                        or checkpoint["canonical_key_sha256"] != spec["canonical_key_sha256"]
                    ):
                        raise ValueError("Checkpoint identity/completion differs.")
                    for name, expected in checkpoint["outputs"].items():
                        if checksum(directory / name) != expected:
                            raise ValueError(f"Model payload hash mismatch: {directory / name}")
                    row = read(directory / "metrics.json")
                    for field in (
                        "features",
                        "weights",
                        "alpha",
                        "algorithm",
                        "k",
                        "covariance_type",
                        "model_params",
                        "seed",
                    ):
                        if row[field] != spec[field]:
                            raise ValueError(f"Checkpoint configuration differs: {field}")
                    if not row["converged"]:
                        raise ValueError("Nonconverged model in the completion set.")
                    model = joblib.load(directory / "model.joblib")
                    expected_class = KMeans if spec["algorithm"] == "KMeans" else GaussianMixture
                    if type(model) is not expected_class or model.n_features_in_ != len(
                        spec["features"]
                    ):
                        raise ValueError("Estimator class/feature count differs.")
                    for name, value in spec["model_params"].items():
                        if model.get_params()[name] != value:
                            raise ValueError(f"Estimator parameter differs: {name}")
                    if model.random_state != spec["seed"]:
                        raise ValueError("Model initialization seed differs.")
                    if spec.get("phase") == "resampling" and model.random_state != 42:
                        raise ValueError(
                            "A resample used its sampling seed for model initialization."
                        )
                    scope = spec.get("scope", "inner")
                    source = DIRECTORY / "prepared" / scope
                    values = np.load(source / "evaluation.npy", mmap_mode="r", allow_pickle=False)
                    weights = np.asarray([spec["weights"][f] for f in spec["features"]])
                    inputs = np.ascontiguousarray(
                        values[:, [FEATURES.index(f) for f in spec["features"]]] * weights
                    )
                    labels = np.load(directory / "labels.npy", allow_pickle=False)
                    np.testing.assert_array_equal(model.predict(inputs), labels)
                    np.testing.assert_array_equal(
                        np.bincount(labels, minlength=spec["k"]), row["cluster_counts_inner_screen"]
                    )
                    cluster_count = (
                        model.n_clusters if isinstance(model, KMeans) else model.n_components
                    )
                    if len(labels) != scopes[scope]["evaluation"] or cluster_count != spec["k"]:
                        raise ValueError("Prediction/cluster count differs.")
                    new_count += not reused
                    reused_count += reused
                    verified.append(spec["run_id"])
                    if len(verified) % 50 == 0:
                        print(f"Independently verified{len(verified)}/345 predictions", flush=True)
    actual = {p.parent.name for p in (DIRECTORY / "runs").glob("*/checkpoint.json")}
    expected = {s["run_id"] for s in [*adaptive, *official] if not s.get("source_tier1_run_id")}
    if actual != expected or new_count != 317 or reused_count != 28:
        raise ValueError("Physical new checkpoint count/origins differ from the exact ledger.")
    save_json(
        DIRECTORY / "independent_completion_audit.json",
        {
            "status": "passed",
            "predictions_replayed": len(verified),
            "new_checkpoints": new_count,
            "tier1_reused": reused_count,
            "clustering_fit_calls": 0,
            "fit_methods_forbidden": True,
            "scope_checks": scopes,
            "all_estimator_parameters_verified": True,
            "all_payload_hashes_verified": True,
            "test_evaluated": False,
        },
    )
    print("Independent Tier2 completion audit passed; no clustering model fitted.")


if __name__ == "__main__":
    main()
